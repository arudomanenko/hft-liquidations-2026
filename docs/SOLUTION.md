# Техническое описание решения

## 1. Что построено

Решение оценивает adverse selection каждой Binance taker trade с точки зрения
мейкера. CatBoost-регрессор предсказывает величину `badness = -maker_pnl`.
Сделки с наибольшим предсказанным badness фильтруются, сделки с наименьшим
остаются.

Финальный путь состоит только из трёх entrypoint:

1. `compute_features.py` читает train-данные часовыми чанками, считает общий
   каузальный feature path и пишет компактный weighted CatBoost pool.
2. `train_from_disk.py` обучает три tiny-ranker, валидирует их на
   детерминированной выборке полного февральского интервала, выбирает
   инструментальные пороги и публикует submission bundle.
3. `inference.py` загружает bundle, повторяет тот же feature path и возвращает
   `{30, 120, 300: int8 mask}` в исходном порядке сделок.

Связь компонентов:

```text
raw parquet
    │
    ├── hourly loader + 301s causal context
    │       │
    │       ├── build_feature_specs(horizon) ─────────────┐
    │       ├── exact markout/weights                     │
    │       └── deterministic 1/1024 sampling             │
    │                                                     │
    └── compute_features.py → disk pool → CatBoost model  │
                                                          │ same specs,
validation parquet → 1/128 prediction/rank curves         │ same validator
                         │                                │
                         └── selected policy → manifest ──┤
                                                          │
four input frames → inference.py → per-symbol ranking → aligned 0/1 masks
```

## 2. Контракт данных и точная целевая функция

Единственная временная ось — `timestamp: int64`, микросекунды Unix UTC.
Поддерживаются только:

- Binance: `perp:btcusdt`, `perp:ethusdt`;
- Bybit: `btcusdt`, `ethusdt`.

Сторона сделки — сторона тейкера:

- `buy`: тейкер купил, мейкер продал, `s_i = +1`;
- `sell`: тейкер продал, мейкер купил, `s_i = -1`.

Для горизонта `τ` используется Binance BBO mid, forward-filled на
`t_i + τ`: последняя BBO-запись с timestamp не позже целевого времени. Сделка
исключается из конкретного горизонта, если `t_i + τ` позже последней доступной
BBO-записи.

Реализованная формула полностью совпадает с ТЗ:

```text
pnl_i(τ) = -s_i × (mid(t_i + τ) - price_i) / price_i × 10,000 + 0.5
w_i      = min(price_i × amount_i, 100,000)
target_i = -pnl_i(τ)
```

CatBoost получает `w_i` как sample weight. Метрики используют те же веса:

```text
PnL_all  = Σ w_i pnl_i / Σ w_i
PnL_kept = Σ (1-f_i) w_i pnl_i / Σ (1-f_i) w_i
Score    = PnL_kept - PnL_all
```

Значение маски строго соответствует ТЗ: `0` — оставить, `1` — отфильтровать.

## 3. Результаты аудита исходного кода

Перед обучением старым результатам и старым pool schema не доверяли. Были
проверены формулы, timestamp joins, реальный состав parquet и совпадение
train/inference. Найденные проблемы и исправления:

| Проблема | Риск | Исправление |
|---|---|---|
| Исходный dirty worktree не был сохранён | Потеря чужой работы | Всё закоммичено в `backup/pre-liquidation-filter-20260724`, commit `acdd740`, и отправлено в origin до начала изменений |
| Train фактически был ориентирован на BTC | Hidden universe включает BTC+ETH | Один joint pool и одна модель на ranker horizon обучаются на обоих инструментах; добавлен `instrument_id` |
| В Bybit parquet встречался локально нарушенный порядок timestamp | `np.searchsorted` давал неверные окна | Каждый загруженный parquet slice стабильно сортируется по timestamp |
| +200 ms Bybit мог потеряться между экспериментами | Cross-exchange look-ahead | Delay хранится в единственном `build_feature_specs`; отдельный тест проверяет границу 199/200 ms |
| Старые train и inference собирали фичи разными путями | Schema drift и неправильные модели | `RegressionPipeline.compute_feature_matrix` — единственный путь для pool, validation и inference |
| Старая realized-volatility применяла медианный floor всего часового чанка | Значение строки зависело от будущих строк чанка | Волатильность переписана как чистая rolling сумма квадратов только прошлых BBO returns |
| Trade-flow features обрезались границей часового чанка | Train/inference mismatch и нестабильные окна | Эти признаки и их код удалены |
| Старый OFI не имел стабильного масштаба | Сильный scale drift между BTC/ETH и режимами | Cont-style OFI нормализован текущей top depth и ограничен `[-50, 50]` |
| Validation ограничивала filter fraction значением 50% | Скрывала основной хвост adverse selection | Кривая расширена до 99% с шагом 0.5%; единственный жёсткий лимит — turnover |
| 120/300 модели могли читаться с несовместимой feature schema | Тихо неверный inference | Manifest хранит имена фичей, schema SHA-256 и model SHA-256; несовпадение завершает вызов ошибкой |
| Полные train pools содержали порядка 600 млн валидных строк на горизонт | OOM/зависание | До построения фичей выбирается 1/1024 валидных trade rows; source context остаётся полным |
| Validation накапливала и сортировала до 317 млн строк одного инструмента | Многогигабайтные массивы, зависание рабочего стола и падение процесса | Каждая 128-я trade row выбирается до feature construction/inference; веса умножаются на 128 для unbiased turnover |
| CatBoost по умолчанию имел 800 деревьев depth 6 и три потока | Избыточная модель для 16 сильных табличных признаков | 64 дерева depth 3, один поток, 32 borders и L2=20 |
| Старые альтернативные модели, analyzers, prune и entrypoint оставались доступными | Неясно, какой путь является правильным | Удалены `train.py`, `main.py`, `prune_pool_features.py`, analyzers, старые feature modules и compatibility branches |

## 4. Временная причинность

### 4.1. Окна ликвидаций

Для сделки во время `t` liquidation window содержит события с эффективным
timestamp в `[t-window, t]`. Для Binance эффективный timestamp равен исходному.
Для Bybit:

```text
effective_timestamp = raw_timestamp + 200,000 μs
```

Сначала выполняется сдвиг, затем `searchsorted`. Поэтому событие Bybit с raw
timestamp `t-100 ms` имеет effective timestamp `t+100 ms` и ещё недоступно.

Каждая liquidation feature возвращает `max_used_ts`: timestamp последнего
реально использованного события или timestamp самой сделки, если окно пусто.

### 4.2. BBO

Текущее состояние книги — последняя запись `timestamp <= t`.
Состояние начала окна — последняя запись `timestamp <= t-window`.
Никакая BBO-запись после сделки не участвует в фичах. Lookahead BBO загружается
только для построения train/validation markout target.

### 4.3. Автоматический invariant

Каждая колонка проходит общий validator до объединения в матрицу:

- нет NaN;
- нет infinity;
- feature timestamp точно совпадает с trade timestamp;
- `max_used_ts <= trade timestamp`.

Если хотя бы одна колонка нарушает invariant, pool generation, validation и
inference завершаются ошибкой.

## 5. Полный набор фичей

Для каждого ranker используется ровно 16 float32-колонок. Обозначения:

- `q = +1` для taker buy и `-1` для taker sell;
- `B_w` — notional liquidation buy в окне;
- `S_w` — notional liquidation sell в окне;
- `C_w` — число liquidation events;
- `M_t` — forward-filled BBO mid на момент сделки;
- `D_t = bid_amount_t + ask_amount_t`.

Умножение directional feature на `q` переводит рыночное направление в
координаты конкретной мейкерской сделки. Положительное значение обычно
означает, что наблюдаемое давление совпадает с taker side и потенциально
опаснее для мейкера.

### 5.1. Окна

| Ranker | Binance fast | Binance long | Bybit fast | Bybit long | BBO fast | BBO long |
|---:|---:|---:|---:|---:|---:|---:|
| 30s | 5s | 30s | 10s | 30s | 5s | 30s |
| 120s | 15s | 120s | 30s | 120s | 15s | 120s |
| 300s | 30s | 300s | 60s | 300s | 30s | 300s |

Bybit fast window шире соответствующего Binance fast window: cross-venue
события приходят с обязательным 200ms delay и их эффект может быть растянут.

### 5.2. Колонки 1–2: контекст сделки

1. `instrument_id`

   ```text
   BTC = 0, ETH = 1
   ```

   Позволяет одной joint-модели учитывать разный масштаб и базовый режим двух
   инструментов, не создавая отдельных моделей и pool.

2. `trade_side`

   ```text
   +1 for taker buy, -1 for taker sell
   ```

   Нужен и как самостоятельный режим, и как базовая ориентация всех
   trade-side features.

### 5.3. Колонки 3–7: Binance liquidations

3. `binance_trade_side_liquidation_strength_{long}s`

   ```text
   q × sign(B_long - S_long) × log(1 + |B_long - S_long|)
   ```

   Долгий signed magnitude принудительного потока.

4. `binance_trade_side_liquidation_imbalance_{long}s`

   ```text
   q × (B_long - S_long) / (B_long + S_long)
   ```

   Нормированный direction, равный нулю при пустом окне. В отличие от strength
   отделяет чистоту направления от абсолютного размера кластера.

5. `binance_trade_side_liquidation_strength_{fast}s`

   Та же формула strength на 5/15/30s. Выделяет свежий импульс внутри длинного
   liquidation regime.

6. `binance_liquidation_total_notional_log_{long}s`

   ```text
   log(1 + B_long + S_long)
   ```

   Общая интенсивность кластера независимо от направления.

7. `binance_liquidation_count_log_{long}s`

   ```text
   log(1 + C_long)
   ```

   Частота событий. Count и total notional не дублируют друг друга: один
   крупный liquidation и серия мелких liquidation имеют одинаковый notional,
   но различную структуру.

### 5.4. Колонки 8–11: Bybit liquidations

Все четыре признака используют `raw_timestamp + 200 ms`.

8. `bybit_trade_side_liquidation_strength_{fast}s`

   ```text
   q × sign(B_fast - S_fast) × log(1 + |B_fast - S_fast|)
   ```

   Свежий cross-venue signed magnitude.

9. `bybit_trade_side_liquidation_imbalance_{fast}s`

   ```text
   q × (B_fast - S_fast) / (B_fast + S_fast)
   ```

   Cross-venue direction, нормированный на размер.

10. `bybit_liquidation_total_notional_log_{long}s`

    ```text
    log(1 + B_long + S_long)
    ```

    Долгий Bybit liquidation regime.

11. `bybit_liquidation_recency_decay_{fast}s`

    Для последнего доступного события:

    ```text
    age       = t_trade - effective_timestamp_latest
    decay_scale = max(window / 4, 100 ms)
    value       = exp(-age / decay_scale)
    ```

    При пустом окне значение равно нулю. Признак различает только что
    появившийся импульс и старое событие при одинаковых aggregate totals.

### 5.5. Колонки 12–16: Binance BBO

12. `trade_side_queue_imbalance`

    ```text
    q × (bid_amount_t - ask_amount_t) / (bid_amount_t + ask_amount_t)
    ```

    Использует текущий forward-filled top of book. Даёт локальную асимметрию
    очередей в координатах стороны сделки.

13. `trade_side_bbo_ofi_depth_norm_{fast}s`

    Для каждого BBO event рассчитывается Cont-style top-of-book OFI. Bid
    contribution:

    ```text
    +new_bid_amount                 if bid_price rises
    +(new_bid_amount-old_bid_amount) if bid_price unchanged
    -old_bid_amount                 if bid_price falls
    ```

    Ask contribution строится симметрично и вычитается. Event OFI суммируется
    на `(t-fast, t]`, делится на текущую `bid_amount + ask_amount`, ограничивается
    диапазоном `[-50, 50]` и умножается на `q`.

14. `trade_side_bbo_mid_delta_{fast}s`

    ```text
    q × (M_t - M_{t-fast}) / M_{t-fast} × 10,000
    ```

    Краткосрочный price impulse.

15. `trade_side_bbo_mid_delta_{long}s`

    Та же формула на полном ranker horizon. Даёт направление уже реализованного
    движения в liquidation regime.

16. `bbo_realized_volatility_log_{long}s`

    Для последовательных BBO mid:

    ```text
    r_j   = log(M_j) - log(M_{j-1})
    RV    = sqrt(Σ r_j²), j in (t-long, t]
    value = log(1 + 10,000 × RV)
    ```

    Здесь нет median floor, нормализации по будущим строкам или статистики
    целого чанка. Значение каждой сделки зависит только от BBO до неё.

## 6. Почему набор оставлен именно таким

Исходный package экспортировал десятки экспериментальных вариантов:
microprice, VPIN/BVC, trade-flow toxicity, несколько ненормированных OFI,
time-of-day, spread/depth transforms и liquidation-to-trade-flow ratios.
Большинство не входило в единый воспроизводимый путь, а часть зависела от
неполного trade history внутри чанка.

Финальная селекция применяет три фильтра:

1. строгая причинность и одинаковая семантика в train/inference;
2. понятная экономическая роль без прямого дублирования;
3. ненулевая CatBoost importance на всех или целевых горизонтах.

Полный leave-one-feature-out на сотнях миллионов validation rows для каждой из
16 колонок не запускался: он потребовал бы повторной материализации schema и
десятков проходов, что противоречит memory/time ограничениям задачи. Вместо
этого выполнена структурная абляция старых семейств и проверена importance
tiny-моделей. Набор не расширялся: все признаки используют уже необходимые
trades/BBO/liquidation sources.

## 7. Pool и модель

### 7.1. Материализация

Для каждого инструмента и часа:

1. loader добавляет 301s lookback для BBO и liquidations;
2. BBO дополнительно получает 300s lookahead только для markout target;
3. exact target и clipped weight строятся на trade rows чанка;
4. невалидные terminal markouts удаляются;
5. отдельно внутри каждого инструмента выбирается каждая 1024-я валидная строка;
6. только для выбранных trade rows `RegressionPipeline` строит 16 колонок и
   валидирует причинность, используя полный BBO/liquidation context;
7. строки дописываются в `train.csv.partial`.

Только clean close атомарно переименовывает partial file в `train.csv`.
Существующий completed pool не перезаписывается.

### 7.2. CatBoost

Используется один weighted regression model на ranker horizon, совместный для
BTC и ETH:

```text
loss_function = RMSE
iterations    = 64
depth         = 3
learning_rate = 0.08
l2_leaf_reg   = 20
bootstrap     = Bernoulli
subsample     = 0.8
random_seed   = 42
border_count  = 32
thread_count  = 1
```

CatBoost pool квантуется один раз. Если `train.quantized` существует, повторный
запуск читает `quantized://...`. Модель checkpointed до validation, поэтому
сбой длинного evaluation не уничтожает обучение.

### 7.3. Ограниченная по памяти validation

Для каждого инструмента ведётся глобальный индекс trade rows. При дефолтном
`validation_sample_every=128` в каждом часовом чанке сначала выбираются строки
`row_index % 128 == 0`, и только затем для них считаются фичи, prediction и
markout. BBO и liquidation frames не прореживаются, поэтому causal context
выбранных сделок полностью совпадает с обычным inference.

Sample weights умножаются на 128. Это Horvitz–Thompson scaling с вероятностью
включения `1/128`: weighted PnL ratios не меняются, а turnover оценивается в
масштабе полного потока. Для аудита или более дорогой точной проверки CLI
поддерживает `--validation-sample-every 1`.

В измеренном прогоне один месячный `instrument × horizon` давал максимум около
2.48 млн sampled rows вместо 316.9 млн. Массивы score/PnL/weight и sort index
поэтому ограничены сотнями мегабайт; оставшийся пик RSS задаётся часовым
parquet/BBO-чанком и не растёт с числом обработанных дней.

## 8. Постпроцессинг и финальная политика

Модель предсказывает `badness`: чем значение выше, тем хуже ожидаемый maker
PnL. Для каждого инструмента отдельно:

1. score сортируется по возрастанию;
2. фиксированная нижняя доля `keep_fraction` остаётся с маской `0`;
3. остальной верхний хвост получает маску `1`;
4. если выбранная доля не обеспечивает turnover floor, оставляется больше
   сделок с наименьшим badness.

Раздельное ранжирование защищает от различной шкалы предсказаний BTC и ETH.
Порог задаётся долей строк, а не абсолютным prediction threshold, поэтому
устойчив к монотонному scale drift модели.

Финальная политика:

| Target | Instrument | Используемый ranker | Filter | Keep |
|---:|---|---:|---:|---:|
| 30s | BTC | 30s | 97.0% | 3.0% |
| 30s | ETH | 30s | 89.5% | 10.5% |
| 120s | BTC | 120s | 94.0% | 6.0% |
| 120s | ETH | 120s | 86.0% | 14.0% |
| 300s | BTC | 300s | 92.0% | 8.0% |
| 300s | ETH | 300s | 71.5% | 28.5% |

Каждый target теперь использует собственный tiny-ranker. Это удаляет прежнюю
cross-horizon зависимость BTC/300s и исключает дополнительный validation pass.

## 9. Inference contract

`liquidation_filter`:

- принимает Polars или pandas DataFrame;
- добавляет внутренний row id до сортировки;
- делит данные по BTC/ETH;
- сортирует каждый источник по timestamp;
- считает predictions часовыми чанками с 301s context;
- применяет policy из manifest;
- записывает маски обратно по исходному row id;
- возвращает `np.int8`, только `0/1`.

Bundle загружается через LRU cache, поэтому модели не перечитываются при каждом
повторном вызове процесса.

## 10. Ограничения и осознанные компромиссы

- Postprocessing использует percentile относительно всего переданного batch.
  Он не использует будущий PnL, но маска является batch-relative, а не
  streaming fixed-threshold policy.
- Для интервалов короче суток turnover guard консервативно считает минимум
  одни сутки. Это может оставить больше сделок, но не нарушить constraint.
- Validation использует systematic sample 1/128, а не все строки месяца.
  Inverse-probability scaling делает turnover несмещённым в ожидании, но
  метрики остаются оценкой с sampling error.
- Политика выбрана на одном публичном месяце. Инструментальная настройка и
  выбор средней зоны 2–3 bps вместо максимума 6–18 bps уменьшают, но не
  устраняют regime-shift risk скрытого периода.
- Поддерживается только заданный universe. Неизвестный ticker вызывает явную
  ошибку вместо невалидной экстраполяции.
- Inference требует CatBoost и три CBM-файла. SHA/schema checks intentionally
  запрещают молча подменять модель или порядок колонок.
