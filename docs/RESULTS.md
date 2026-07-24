# Результаты и проверка качества

## 1. Протокол оценки

Все приведённые итоговые метрики рассчитаны на полном публичном validation
интервале `[2026-02-01 00:00:00, 2026-03-01 00:00:00)` UTC.

Оценка не использует sampled validation:

| Horizon | BTC eligible rows | ETH eligible rows | Всего |
|---:|---:|---:|---:|
| 30s | 190,512,160 | 316,896,841 | 507,409,001 |
| 120s | 190,510,074 | 316,891,654 | 507,401,728 |
| 300s | 190,505,062 | 316,883,547 | 507,388,609 |

Для каждого `instrument × ranker × target` сохранены predictions, maker PnL и
clipped weights только валидных строк. Верхний хвост prediction фильтруется по
сетке `0%, 0.5%, …, 99%`. Все averages и turnover повторно агрегируются из
взвешенных сумм, а не как среднее инструментальных метрик.

## 2. Выбранный результат

Выбранная политика намеренно находится около середины целевого диапазона,
вместо максимизации последней точки validation curve.

| Horizon | Score, bps | PnL all, bps | PnL kept, bps | PnL filtered, bps | Kept turnover/day | Constraint reserve |
|---:|---:|---:|---:|---:|---:|---:|
| 30s | **2.594195** | -0.046409 | 2.547786 | -0.244874 | $1,930,791,387 | 3,862× |
| 120s | **2.560983** | -0.032564 | 2.528418 | -0.585495 | $4,824,246,880 | 9,648× |
| 300s | **2.507252** | 0.024612 | 2.531864 | -0.307225 | $3,175,410,294 | 6,351× |

`Constraint reserve` — отношение к требуемым $500,000/day. Точные
машиночитаемые значения:

- `artifacts/final/selected_policy_validation.csv`;
- `artifacts/final/manifest.json`.

## 3. Робастность по инструментам

Главный критерий выбора — не только агрегатные 2–3 bps, но и попадание каждого
отдельного BTC/ETH-сегмента в тот же диапазон:

| Target | Instrument | Ranker | Filter | Score, bps | PnL all | PnL kept | PnL filtered | Kept turnover/day |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 30s | BTC | 30s | 97.5% | **2.529000** | -0.187706 | 2.341294 | -0.298523 | $615,159,601 |
| 30s | ETH | 30s | 93.5% | **2.525298** | 0.119039 | 2.644337 | -0.177621 | $1,315,631,786 |
| 120s | BTC | 120s | 96.0% | **2.445632** | -0.174254 | 2.271378 | -0.327192 | $862,450,696 |
| 120s | ETH | 120s | 75.0% | **2.451028** | 0.133346 | 2.584374 | -1.002007 | $3,961,796,184 |
| 300s | BTC | 30s | 94.0% | **2.478554** | -0.155563 | 2.322991 | -0.416399 | $1,395,261,125 |
| 300s | ETH | 300s | 88.5% | **2.459991** | 0.235586 | 2.695577 | -0.172378 | $1,780,149,169 |

Полный CSV:
`artifacts/final/selected_policy_validation_by_instrument.csv`.

## 4. Почему не выбран абсолютный максимум

Если просто взять точку 99% отдельно обученной модели на каждом горизонте,
агрегат выглядит намного выше:

| Horizon | Filter | Aggregate Score, bps | Kept turnover/day |
|---:|---:|---:|---:|
| 30s | 99% | 4.953680 | $500,816,636 |
| 120s | 99% | 19.224723 | $426,086,316 |
| 300s | 99% | 9.071071 | $409,629,035 |

Constraint всё ещё выполнен, но инструментальный разрез показывает сильную
неустойчивость:

| Horizon | BTC Score at 99% | ETH Score at 99% |
|---:|---:|---:|
| 30s | 4.399777 | 5.504253 |
| 120s | 8.533068 | 30.878799 |
| 300s | **-0.116220** | 18.442492 |

Особенно опасна агрегатная 300s-точка: положительный итог целиком создаёт ETH,
тогда как BTC отрицателен. Поэтому 99% curve сохранена как диагностический
артефакт, но не используется submission policy.

## 5. Cross-horizon проверка BTC/300s

Dedicated 300s ranker на BTC почти не ранжировал 300s adverse selection:

| Ranker | Target | Filter | Score, bps | Kept turnover/day |
|---:|---:|---:|---:|---:|
| 300s | BTC/300s | 63.0% — его лучший grid point | 0.024516 | $6,117,303,323 |
| 300s | BTC/300s | 94.0% | -0.716332 | $1,118,325,012 |
| 30s | BTC/300s | 93.0% | 2.103891 | $1,625,530,296 |
| 30s | BTC/300s | **94.0%** | **2.478554** | **$1,395,261,125** |
| 30s | BTC/300s | 95.0% | 2.930926 | $1,172,261,567 |

30s ranker был обучен только на декабре–январе с 30s target. Во время этой
проверки модель не дообучалась: её predictions сравнивались с 300s markout на
точно тех же 190,505,062 BTC-строках. Результат означает, что короткий
liquidation/BBO impulse лучше переносится на длинный BTC adverse-selection
хвост, чем dedicated long-horizon regressor.

Полная cross curve публикуется как
`artifacts/final/validation_300s_btcusdt_ranker_30s.csv`.

## 6. Train pool statistics

Перед sampling полностью обработано около 600 млн валидных train-строк на
горизонт:

| Horizon | BTC valid | ETH valid | Valid total | Sampled 1/128 | CSV size | Quantized size |
|---:|---:|---:|---:|---:|---:|---:|
| 30s | 211,386,657 | 388,974,479 | 600,361,136 | 4,690,323 | 543 MiB | 108 MiB |
| 120s | 211,380,825 | 388,964,828 | 600,345,653 | 4,690,201 | 600 MiB | 108 MiB |
| 300s | 211,361,585 | 388,941,156 | 600,302,741 | 4,689,866 | 646 MiB | 108 MiB |

Разница valid rows объясняется только terminal markout: чем длиннее горизонт,
тем больше сделок в конце окна не имеет доступного `t+τ` BBO.

Sampled row count соответствует отдельному systematic sampling каждого
инструмента. Полный исходный поток используется для rolling features до
sampling; история не прореживается до расчёта фичей.

Точные исходные metadata опубликованы в
`artifacts/final/pool_metadata_{30,120,300}s.json`.

## 7. Параметры и размер моделей

Все три модели имеют одинаковую конфигурацию: 800 trees, depth 6,
learning rate 0.035, L2 10, Bernoulli subsample 0.8, 64 borders, seed 42 и не
более трёх CPU threads.

| Ranker | CBM size | Train wall time из CatBoost log |
|---:|---:|---:|
| 30s | 883,680 bytes | 1m 55s |
| 120s | 884,400 bytes | 1m 58s |
| 300s | 884,200 bytes | 2m 01s |

Quantization выполнялась отдельно и кешируется. Модели checkpointed до
validation. Полный стандартный февральский evaluation всех шести
instrument/horizon сегментов завершился без OOM; проходы выполнялись строго
последовательно.

## 8. Feature importance

Значения ниже — CatBoost `PredictionValuesChange`, в процентах; каждая колонка
модели суммируется примерно до 100. Это диагностическая importance, а не
доказательство причинности.

| Feature family | 30s | 120s | 300s |
|---|---:|---:|---:|
| instrument id | 3.091 | 2.293 | 1.636 |
| trade side | 5.114 | 5.686 | 4.020 |
| Binance long liquidation strength | 7.326 | 6.114 | 8.925 |
| Binance long liquidation imbalance | 8.956 | 10.387 | 11.938 |
| Binance fast liquidation strength | 7.089 | 4.244 | 5.293 |
| Binance long total notional | 8.452 | 8.155 | 5.495 |
| Binance long liquidation count | **13.814** | 11.697 | **12.146** |
| Bybit fast liquidation strength | 9.064 | 9.752 | 8.650 |
| Bybit fast liquidation imbalance | 6.082 | 7.111 | 4.150 |
| Bybit long total notional | 11.178 | 6.549 | 9.996 |
| Bybit fast recency | 3.944 | 4.054 | 4.024 |
| trade-side queue imbalance | 1.138 | 0.528 | 0.412 |
| trade-side normalized OFI | 1.884 | 2.319 | 2.687 |
| trade-side fast mid delta | 5.215 | 2.693 | 3.218 |
| trade-side long mid delta | 3.556 | 3.004 | 7.741 |
| causal realized volatility | 4.098 | **15.414** | 9.670 |

Наблюдения:

- liquidation count/imbalance устойчиво входят в верхнюю группу;
- Bybit после честного +200ms delay остаётся существенным источником сигнала;
- 120s модель особенно зависит от volatility regime;
- длинный mid delta становится заметно важнее на 300s;
- queue imbalance — стабильно последняя, но ненулевая и почти бесплатная по
  вычислению;
- importance распределена между источниками, модель не свелась к одному
  leakage-подобному признаку.

Исходные CSV лежат в
`artifacts/final/feature_importance_{30,120,300}s.csv`.

## 9. Проверки корректности

### Unit/functional

`python3 -m unittest discover -v`:

- 23 теста;
- formula, forward-fill, rebate и clipped weights;
- semantics `1=filter`, `0=keep`;
- invalid terminal target;
- точная Bybit граница +200ms;
- BBO causality и отсутствие cross-row volatility floor;
- parquet sorting;
- atomic weighted pool;
- quantized pool resume;
- deterministic sampling;
- одинаковый prediction feature path;
- aggressive worst-first postprocessing;
- submission alignment и binary dtype.

`compileall` также проходит.

### Реальный submission smoke

Публичный API был вызван через опубликованный manifest и настоящие parquet за
один час 2026-02-03:

```text
trades        559,888
BBO           104,756
Binance liq       160
Bybit liq          73
```

Фактические доли:

| Horizon | BTC filtered/kept | ETH filtered/kept |
|---:|---:|---:|
| 30s | 97.5003% / 2.4997% | 93.5000% / 6.5000% |
| 120s | 96.0001% / 3.9999% | 75.0001% / 24.9999% |
| 300s | 94.0001% / 5.9999% | 88.5001% / 11.4999% |

Все три результата имели длину 559,888, dtype `np.int8` и множество значений
`{0,1}`. Небольшое отличие от десятичной доли — неизбежное целочисленное
округление количества строк.

## 10. Что эти цифры не утверждают

- Это public validation, не hidden-test результат.
- Высокие 99% tail scores не заявлены как ожидаемая hidden performance; именно
  поэтому они не выбраны.
- Feature importance не является причинным эффектом.
- Не выполнялся полный combinatorial/leave-one-out sweep всех 16 колонок:
  выполнены code/causality ablation старых семейств и итоговый importance audit.
