# Результаты и проверка lightweight-решения

## 1. Протокол оценки

Train window полностью соответствует ТЗ:
`[2025-12-01 00:00:00, 2026-02-01 00:00:00)` UTC. Validation покрывает весь
публичный февраль:
`[2026-02-01 00:00:00, 2026-03-01 00:00:00)` UTC.

После падений тяжёлой итерации месячная validation намеренно переведена на
детерминированную systematic sample `1/128` до построения фичей и inference:

| Horizon | BTC sampled rows | ETH sampled rows | Всего |
|---:|---:|---:|---:|
| 30s | 1,488,377 | 2,475,757 | 3,964,134 |
| 120s | 1,488,360 | 2,475,717 | 3,964,077 |
| 300s | 1,488,321 | 2,475,655 | 3,963,976 |

BBO и liquidation context не прореживаются. Вес каждой выбранной строки
умножается на 128, поэтому weighted PnL ratios считаются на sample, а turnover
масштабируется inverse inclusion probability. Значения ниже — статистические
оценки полного февраля, а не заявление о побитовом full-row evaluation. Для
дорогой точной проверки остаётся флаг `--validation-sample-every 1`.

## 2. Выбранный результат

Политика выбиралась около середины требуемого диапазона, а не в максимуме
validation tail:

| Horizon | Score, bps | PnL all, bps | PnL kept, bps | PnL filtered, bps | Kept turnover/day | Запас к constraint |
|---:|---:|---:|---:|---:|---:|---:|
| 30s | **2.545710** | -0.046598 | 2.499112 | -0.343123 | $2,834,638,999 | 5,669× |
| 120s | **2.552450** | 0.003508 | 2.555958 | -0.445649 | $4,065,680,437 | 8,131× |
| 300s | **2.603467** | 0.042577 | 2.646043 | -0.687728 | $5,951,749,058 | 11,903× |

Constraint `KeptTurnoverPerDay >= $500,000` выполнен с большим запасом.
Машиночитаемые значения находятся в:

- `artifacts/final/selected_policy_validation.csv`;
- `artifacts/final/manifest.json`.

## 3. Робастность по инструментам

Каждый BTC/ETH-сегмент отдельно остаётся в диапазоне 2–3 bps:

| Target | Instrument | Ranker | Filter | Score, bps | PnL all | PnL kept | PnL filtered | Kept turnover/day |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 30s | BTC | 30s | 97.0% | **2.537981** | -0.152190 | 2.385791 | -0.297415 | $795,162,508 |
| 30s | ETH | 30s | 89.5% | **2.465578** | 0.077716 | 2.543294 | -0.403967 | $2,039,476,492 |
| 120s | BTC | 120s | 94.0% | **2.482709** | -0.107995 | 2.374714 | -0.376417 | $1,433,403,944 |
| 120s | ETH | 120s | 86.0% | **2.519872** | 0.134782 | 2.654654 | -0.538868 | $2,632,276,492 |
| 300s | BTC | 300s | 92.0% | **2.513324** | -0.159948 | 2.353376 | -0.473275 | $1,628,425,205 |
| 300s | ETH | 300s | 71.5% | **2.475275** | 0.281004 | 2.756279 | -1.031219 | $4,323,323,853 |

В отличие от тяжёлой v1, dedicated tiny 300s-ranker достаточно хорошо работает
и на BTC. Поэтому cross-horizon route удалён: target 30/120/300 использует
ranker 30/120/300 соответственно.

## 4. Почему не выбран максимум

При 99% фильтрации sampled aggregate curve даёт:

| Horizon | Score, bps | Kept turnover/day |
|---:|---:|---:|
| 30s | 5.794516 | $543,101,988 |
| 120s | 15.064070 | $521,618,563 |
| 300s | 17.835848 | $495,875,993 |

Это гораздо выше целевых 2–3 bps, но такая крайняя точка сильнее зависит от
тонкого хвоста, sampling noise и смены режима. Финальная политика оставляет
больше turnover и требует, чтобы оба инструмента отдельно находились около
2.5 bps.

## 5. Train pool statistics

До sampling target/validity проверяются на полном train-потоке. Фичи строятся
только для каждой 1024-й валидной строки:

| Horizon | Valid rows total | Sampled 1/1024 | CSV | Quantized |
|---:|---:|---:|---:|---:|
| 30s | 600,361,136 | 586,291 | 67.82 MiB | 13.42 MiB |
| 120s | 600,345,653 | 586,276 | 74.97 MiB | 13.42 MiB |
| 300s | 600,302,741 | 586,234 | 80.73 MiB | 13.42 MiB |

Для сравнения, v1 хранила примерно 4.69 млн строк на горизонт, CSV размером
543–646 MiB и quantized pool около 108 MiB. Новый train dataset меньше примерно
в восемь раз.

30s pool этой итерации построен из raw parquet новым code path. Полученный CSV
побайтово совпал с выбором каждой восьмой строки старого корректного pool
`1/128`, то есть с systematic sample `1/1024`. После этой проверки 120/300 pools
были получены тем же детерминированным thinning без ещё двух тяжёлых проходов
raw parquet. Их metadata честно содержит `derived_from_pool` и
`deterministic_thinning_factor`.

## 6. Размер и стоимость моделей

Все три модели используют:

```text
iterations     64
depth          3
learning_rate  0.08
l2_leaf_reg    20
border_count   32
thread_count   1
subsample      0.8
seed           42
```

| Ranker | CBM size | CatBoost fit time |
|---:|---:|---:|
| 30s | 19,808 bytes | 5.62s |
| 120s | 19,888 bytes | 4.99s |
| 300s | 19,888 bytes | 5.08s |

Контрольный вызов, включающий quantization/reuse, обучение трёх моделей,
importance и запись metadata, завершился за 27.05s. Пик RSS — 652,320 KiB
(637 MiB), swap — 0.

Сравнение с v1:

- model files стали примерно в 44 раза меньше;
- число потенциальных leaf values уменьшилось со
  `800 × 2^6 = 51,200` до `64 × 2^3 = 512`, то есть в 100 раз;
- CPU threads уменьшены с трёх до одного;
- все модели checkpointed до месячной validation.

Старая публикация не потеряна: локальная копия находится в
`artifacts/regression/final_v1_published_backup_2026-07-25`, а исходные файлы
также восстановимы из commit `96c0a11`.

## 7. Профиль памяти и устойчивость

Измерения сделаны через `/usr/bin/time -v` на машине с 62 GiB RAM и 2 GiB swap:

| Этап | Wall time | Max RSS | Swap |
|---|---:|---:|---:|
| raw 30s pool, полный train interval | 19m 38s | 7,272,056 KiB | 0 |
| train всех трёх ranker | 27.05s | 652,320 KiB | 0 |
| 30s, полный февральский интервал | 5m 59s | 7,523,048 KiB | 0 |
| 120s, полный февральский интервал | 6m 18s | 7,528,580 KiB | 0 |
| 300s, полный февральский интервал | 6m 12s | 7,478,624 KiB | 0 |

Validation RSS определяется самым плотным часовым ETH parquet/BBO chunk, а не
числом уже обработанных дней. Между днями память не накапливалась. Месячные
score/PnL/weight arrays содержали максимум 2.48 млн строк одного инструмента
вместо 316.9 млн.

## 8. Feature importance tiny-моделей

Три наиболее важные колонки по CatBoost `PredictionValuesChange`:

| Horizon | #1 | #2 | #3 |
|---:|---|---|---|
| 30s | Binance liquidation count 27.60% | Binance long strength 9.52% | Bybit recency 9.03% |
| 120s | long BBO mid delta 18.72% | Bybit strength 13.18% | Bybit recency 11.92% |
| 300s | Bybit strength 21.44% | fast BBO mid delta 11.59% | realized volatility 9.96% |

Полные 16-строчные таблицы опубликованы в
`artifacts/final/feature_importance_{30,120,300}s.csv`. Bybit остаётся важным
после обязательного causal shift `+200 ms`; модели не свелись к одному
инструментальному id или одному источнику.

## 9. Проверки корректности

`python3 -m unittest discover -v` запускает 27 тестов, включая:

- maker PnL, forward-fill, rebate и clipped weights;
- семантику маски `1=filter`, `0=keep`;
- terminal markout validity;
- точную границу Bybit `+200 ms`;
- BBO causality;
- parquet sorting;
- atomic weighted pool и quantized resume;
- стабильный train sampling;
- sampling validation до вызова model prediction;
- inverse-probability scaling weight;
- общий train/inference feature path;
- aggressive worst-first postprocessing;
- submission alignment и binary dtype.

`compileall` и `git diff --check` также проходят.

## 10. Реальный submission smoke

Опубликованный manifest и новые CBM вызваны на реальных parquet за час
2026-02-03:

```text
trades        559,888
BBO           104,756
Binance liq       160
Bybit liq          73
```

Фактические доли:

| Horizon | BTC filtered/kept | ETH filtered/kept |
|---:|---:|---:|
| 30s | 97.000050% / 2.999950% | 89.500111% / 10.499889% |
| 120s | 94.000101% / 5.999899% | 86.000236% / 13.999764% |
| 300s | 92.000134% / 7.999866% | 71.500190% / 28.499810% |

Все три результата имеют длину 559,888, dtype `np.int8` и значения `{0,1}`.
Smoke завершился за 8.88s с пиком RSS 523,336 KiB.

## 11. Что эти цифры не утверждают

- Это public validation, а не hidden-test result.
- Validation использует 1/128 sample; последние знаки метрик не являются
  точностью full-row evaluation.
- Высокие 99% tail scores не заявлены как ожидаемая hidden performance.
- Feature importance не доказывает причинность.
- Полный combinatorial/leave-one-out sweep 16 колонок не выполнялся.
