# Runbook воспроизведения и эксплуатации

## 1. Проверенная среда

Финальный прогон выполнен с:

```text
Python      3.12.3
catboost   1.2.10
numpy      1.26.4
polars     1.41.1
pyarrow    24.0.0
matplotlib 3.6.3
pandas     3.0.2
```

Установка:

```bash
python3 -m pip install -r requirements.txt
```

`pandas` нужен только для опционального pandas-входа submission API. Внутренний
pipeline работает на Polars/NumPy.

## 2. Размещение данных

`resolve_data_root()` последовательно ищет:

1. `./liquidation_task/data`;
2. `./data`;
3. `../liquidation_task/data`;
4. `../data`.

Ожидаемые файлы:

```text
binance_booktickers/perp_btcusdt.parquet
binance_booktickers/perp_ethusdt.parquet
binance_trades/perp_btcusdt.parquet
binance_trades/perp_ethusdt.parquet
binance_liquidations/perp_btcusdt.parquet
binance_liquidations/perp_ethusdt.parquet
bybit_liquidations/btcusdt.parquet
bybit_liquidations/ethusdt.parquet
```

Timestamp должен быть в микросекундах UTC. Loader сам стабильно сортирует
каждый прочитанный slice, но schema колонок должна соответствовать ТЗ.

## 3. Быстрая проверка кода

До тяжёлого запуска:

```bash
python3 -m unittest discover -v

python3 -m compileall -q \
  compute_features.py \
  inference.py \
  train_from_disk.py \
  liquidation_task_tools \
  tests
```

Ожидаемый unit-test итог финальной версии: `Ran 27 tests ... OK`.

Полезно проверить доступное место:

```bash
du -sh liquidation_task/data
df -h .
```

Финальные sampled CSV + quantized pools занимают примерно 285 MiB суммарно.
Raw parquet и временная память сюда не входят.

## 4. Материализация pool

### 4.1. Полный запуск

```bash
mkdir -p artifacts/logs

python3 compute_features.py 2>&1 \
  | tee artifacts/logs/final_lite_v2_compute_features.log
```

Default параметры:

```text
experiment    final_lite_v2
horizons      30, 120, 300
train start   2025-12-01
train end     2026-02-01 (exclusive)
chunk         1 hour
sample_every  1024
pools root    artifacts/pools
```

### 4.2. Безопасный staged запуск

Горизонты независимы и пишутся в разные директории:

```bash
python3 compute_features.py --horizon 30
python3 compute_features.py --horizon 120
python3 compute_features.py --horizon 300
```

Можно повторить `--horizon`. Если `meta.json` и `train.csv` уже существуют,
горизонт будет пропущен. Это основной resume boundary.

### 4.3. Состав pool

Для `artifacts/pools/final_lite_v2_30s/`:

```text
train.csv          completed weighted pool
train.cd           CatBoost column description
train.quantized    появляется при первом train
meta.json          schema, counts, dates, sampling, delay, fingerprint
```

Во время записи данные идут в `train.csv.partial`. Только успешный выход из
`PoolWriter` делает atomic rename в `train.csv`.

### 4.4. Поведение при сбое

Если процесс погиб посередине горизонта, директория останется неполной, а
следующий запуск намеренно завершится `FileExistsError`. Код не удаляет и не
перезаписывает подозрительный pool.

Безопасное восстановление — сначала сохранить incomplete directory:

```bash
mv artifacts/pools/final_lite_v2_120s \
  artifacts/pools/final_lite_v2_120s_incomplete_20260725

python3 compute_features.py --horizon 120
```

Внутри одного горизонта row-level resume не реализован: это осознанный выбор,
чтобы не склеить pool с различным offset sampling или schema. Resume выполняется
с границы завершённого горизонта.

## 5. Обучение и стандартная validation

### 5.1. Полный запуск

```bash
python3 train_from_disk.py \
  --run-dir artifacts/regression/final_lite_v2_reproduction \
  --publish-dir artifacts/final 2>&1 \
  | tee artifacts/logs/final_lite_v2_train_and_validation.log
```

`--publish-dir` разрешён только при всех трёх горизонтах и включённой
validation.

Lightweight-дефолты:

```text
validation sample  1/128 до feature construction
iterations         64
depth              3
learning rate      0.08
L2                 20
borders            32
threads            1
```

Для точного, но существенно более дорогого full-row evaluation передайте
`--validation-sample-every 1`.

### 5.2. Отдельное обучение горизонтов

Если нужно сначала быстро checkpoint модели без полного февраля:

```bash
python3 train_from_disk.py \
  --horizon 30 \
  --run-dir artifacts/regression/final_lite_v2_reproduction \
  --skip-validation

python3 train_from_disk.py \
  --horizon 120 \
  --run-dir artifacts/regression/final_lite_v2_reproduction \
  --skip-validation

python3 train_from_disk.py \
  --horizon 300 \
  --run-dir artifacts/regression/final_lite_v2_reproduction \
  --skip-validation
```

После этого один общий вызов переиспользует все CBM и запускает validation:

```bash
python3 train_from_disk.py \
  --run-dir artifacts/regression/final_lite_v2_reproduction \
  --publish-dir artifacts/final
```

Если CBM и его metadata уже существуют, параметры текущего вызова сравниваются
с сохранёнными. Несовпадение запрещает resume, чтобы metadata не описывала
другую модель.

### 5.3. Checkpoint boundaries

Порядок для каждого горизонта:

1. validate pool feature names и schema SHA;
2. reuse или создание `train.quantized`;
3. обучение;
4. немедленное сохранение `.cbm`;
5. feature importance CSV/PNG;
6. sequential monthly validation BTC, затем ETH, с sampling 1/128 до фичей;
7. сохранение combined и per-instrument curves;
8. JSON metadata.

При повторном вызове:

- существующая CBM загружается;
- существующая пара validation CSV переиспользуется;
- policy metrics и manifest пересобираются быстро.

## 6. Выбор финальной политики

`liquidation_task_tools/training/policy.py` является единственным source of
truth для route и row fractions:

```text
30s:  BTC ranker30 filter97.0%;  ETH ranker30 filter89.5%
120s: BTC ranker120 filter94.0%; ETH ranker120 filter86.0%
300s: BTC ranker300 filter92.0%; ETH ranker300 filter71.5%
```

`train_from_disk.py` проверяет:

- наличие строки нужной fraction в сохранённой grid;
- individual score каждого сегмента в диапазоне 2–3 bps;
- individual turnover constraint;
- combined score каждого горизонта в диапазоне 2–3 bps;
- combined turnover constraint.

Каждый target использует свой ranker, поэтому дополнительных cross-horizon
проходов нет.

## 7. Публикуемый bundle

`artifacts/final/` — единственная artifact directory, разрешённая `.gitignore`
для коммита. Pool, quantized data, logs и полные рабочие run directories
остаются локальными.

Состав:

```text
manifest.json
ranker_30s.cbm
ranker_120s.cbm
ranker_300s.cbm
pool_metadata_30s.json
pool_metadata_120s.json
pool_metadata_300s.json
selected_policy_validation.csv
selected_policy_validation_by_instrument.csv
feature_importance_30s.csv
feature_importance_120s.csv
feature_importance_300s.csv
validation_30s.csv
validation_120s.csv
validation_300s.csv
validation_30s_by_instrument.csv
validation_120s_by_instrument.csv
validation_300s_by_instrument.csv
```

Manifest format version 2 содержит:

- SHA-256 каждой CBM;
- ordered feature names и SHA-256 schema;
- route target → instrument → ranker;
- filter/keep fractions;
- individual и combined validation metrics;
- train/validation window;
- model params и sampling;
- Bybit delay, rebate и notional cap.

`inference.py` не доверяет bundle: он пересчитывает checksum и live feature
schema перед загрузкой.

## 8. Использование submission API

```python
import numpy as np
from inference import liquidation_filter

result = liquidation_filter(
    trades=trades,
    bbo=bbo,
    liq_binance=liq_binance,
    liq_bybit=liq_bybit,
)

for horizon in (30, 120, 300):
    mask = result[horizon]
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == np.int8
    assert mask.shape == (len(trades),)
    assert set(np.unique(mask)).issubset({0, 1})
```

Можно передать альтернативный bundle:

```python
result = liquidation_filter(
    trades,
    bbo,
    liq_binance,
    liq_bybit,
    bundle_dir="artifacts/final",
)
```

Alias `predict_masks` указывает на ту же функцию.

### Обязательные колонки

```text
trades:
  timestamp, ticker, side, price, amount

bbo:
  timestamp, ticker,
  bid_price, bid_amount, ask_price, ask_amount

liq_binance / liq_bybit:
  timestamp, ticker, side, price, amount
```

Вход может быть Polars или pandas. Порядок строк `trades` может быть
несортированным: внутренний row id восстанавливает исходное выравнивание.

### Пустой и ошибочный вход

- Пустой `trades` возвращает три пустых `np.int8` массива.
- Неизвестный ticker вызывает `ValueError`.
- Отсутствующая колонка вызывает `ValueError` с её именем.
- Отсутствующая/изменённая модель вызывает `FileNotFoundError` или checksum
  `ValueError`.
- Невалидная сторона `side` вызывает `ValueError`.

## 9. Memory и CPU profile по конструкции

### Pool generation

- Один час одного инструмента находится в памяти.
- Rolling source context ограничен 301 секундами.
- Все intermediate feature columns — float32 на выходе.
- Exact target/validity считается на trade rows чанка.
- Только 1/1024 валидных train rows проходит feature construction и пишется на
  диск; BBO/liquidation context остаётся полным.
- Горизонты обрабатываются последовательно.

### CatBoost

- Один thread, depth 3 и 64 trees.
- Три CBM вместе занимают меньше 60 KiB.
- Disk pool квантуется и переиспользуется.

### Validation

- В каждый момент обрабатывается один `instrument × horizon`.
- До feature construction выбирается каждая 128-я trade row.
- В памяти сохраняются три sampled float32-вектора: score, PnL и weight.
- Weight умножается на 128 для inverse-probability turnover scaling.
- `ranked_fraction_sums` создаёт одну sort index и обрабатывает только
  необходимые prefix segments.
- Полные массивы на сотни миллионов строк не создаются.
- После каждого инструмента массивы удаляются и вызывается GC.

### Inference

- Feature matrix считается часовыми чанками.
- Prediction vector хранится на весь текущий инструмент, поскольку policy
  использует batch percentile.
- Модели кешируются на уровне процесса.

Измеренный train всех трёх моделей: 27.05s wall, 637 MiB peak RSS, swap 0.
Месячные validation проходы: 5m59s–6m18s на горизонт, peak RSS
7.13–7.18 GiB, swap 0. Пик задавался часовым source chunk и не рос по мере
прохождения месяца.

## 10. Логи и диагностика

Рекомендуемый шаблон:

```bash
python3 compute_features.py 2>&1 \
  | tee artifacts/logs/$(date -u +%Y%m%dT%H%M%SZ)_features.log
```

Не направляйте разные параллельные процессы в один pool/run directory.

Основные признаки корректного окончания:

- pool: строка `Done <horizon>s`;
- train: `Checkpointed model: ...`;
- validation: `eligible rows: ...; ranking...`;
- policy: таблица `Selected robust policy`;
- bundle: `Published submission bundle: .../manifest.json`;
- весь run: `Completed run: ...`.

## 11. Git и восстановление исходного состояния

До работы весь исходный dirty worktree был сохранён:

```text
branch  backup/pre-liquidation-filter-20260724
commit  acdd740 chore: preserve liquidation pipeline work in progress
remote  origin/backup/pre-liquidation-filter-20260724
```

Финальная ветка:

```text
codex/liquidation-filter-20260724
```

Это позволяет сравнить или восстановить любой удалённый экспериментальный код,
не возвращая его в финальный runtime path.

## 12. Финальный checklist

Перед передачей/hidden evaluation:

1. `git status` не содержит случайных pool/log файлов.
2. `python3 -m unittest discover -v` проходит.
3. `compileall` проходит.
4. `artifacts/final/manifest.json` существует.
5. Все три `.cbm` существуют и checksum принимается `inference.py`.
6. `selected_policy_validation.csv` содержит три строки с score 2–3.
7. Все шесть segment rows имеют `turnover_constraint_met=true`.
8. Реальный smoke возвращает три aligned binary `np.int8` массива.
