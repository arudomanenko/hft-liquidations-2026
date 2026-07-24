# Binance liquidation maker filter

Финальное решение строит каузальный фильтр мейкерских исполнений Binance по
Binance/Bybit liquidations и состоянию Binance BBO для горизонтов
`30 / 120 / 300` секунд. Публичный submission API находится в
[`inference.py`](inference.py), готовые маленькие модели и их checksummed
manifest — в [`artifacts/final/`](artifacts/final/).

На полном out-of-sample феврале 2026 года выбрана не максимальная хвостовая
точка, а робастная политика, которая даёт около 2.5 bps на каждом горизонте и
отдельно держит каждый BTC/ETH-сегмент в диапазоне 2–3 bps:

| Horizon | Score, bps | PnL all, bps | PnL kept, bps | Kept turnover/day |
|---:|---:|---:|---:|---:|
| 30s | 2.5942 | -0.0464 | 2.5478 | $1.931 млрд |
| 120s | 2.5610 | -0.0326 | 2.5284 | $4.824 млрд |
| 300s | 2.5073 | 0.0246 | 2.5319 | $3.175 млрд |

Во всех случаях ограничение `KeptTurnoverPerDay >= $500,000` выполнено с
большим запасом. Точные агрегатные и инструментальные метрики лежат в
[`selected_policy_validation.csv`](artifacts/final/selected_policy_validation.csv)
и
[`selected_policy_validation_by_instrument.csv`](artifacts/final/selected_policy_validation_by_instrument.csv).

## Submission API

```python
from inference import liquidation_filter

masks = liquidation_filter(
    trades,
    bbo,
    liq_binance,
    liq_bybit,
)

assert masks.keys() == {30, 120, 300}
# masks[tau] — np.ndarray[int8], 0 = оставить, 1 = отфильтровать.
```

Функция принимает Polars или pandas DataFrame, сохраняет исходный порядок
`trades`, отдельно калибрует BTC и ETH и возвращает бинарный массив той же
длины для каждого горизонта. Перед инференсом она проверяет:

- наличие обязательных колонок и допустимых тикеров;
- SHA-256 каждой CatBoost-модели;
- точное совпадение feature schema с кодом;
- согласованность `filter_fraction + keep_fraction = 1`;
- наличие политики для каждого `instrument × horizon`.

Bybit liquidation становится доступной только в `timestamp + 200 ms`. Все BBO
и liquidation features используют события не позже времени сделки. Маска
ранжирует сделки внутри каждого инструмента по предсказанной adverse selection:
высокий score фильтруется, низкий оставляется.

## Воспроизведение

Проверенная среда — Python 3.12.3. Установка:

```bash
python3 -m pip install -r requirements.txt
```

Данные должны находиться в `liquidation_task/data/` или `data/`. Полный
memory-safe цикл:

```bash
python3 compute_features.py 2>&1 \
  | tee artifacts/logs/final_v1_compute_features.log

python3 train_from_disk.py \
  --run-dir artifacts/regression/final_v1_reproduction \
  --publish-dir artifacts/final 2>&1 \
  | tee artifacts/logs/final_v1_train_and_validation.log
```

По умолчанию:

- train: `[2025-12-01, 2026-02-01)` UTC;
- validation: `[2026-02-01, 2026-03-01)` UTC;
- чтение и расчёт фичей: часовые чанки с 301s lookback;
- deterministic sampling: каждая 128-я валидная строка отдельно для BTC/ETH;
- 16 float32-фичей;
- CatBoost: 800 trees, depth 6, `thread_count=3`, Bernoulli subsample 0.8;
- threshold grid: от 0 до 99% фильтрации с шагом 0.5%.

Пулы атомарны: до успешного закрытия существует только
`train.csv.partial`. Завершённый горизонт не перезаписывается. Quantized pool
переиспользуется, модель сохраняется до полной валидации, а готовые validation
CSV переиспользуются при resume.

Тесты:

```bash
python3 -m unittest discover -v
python3 -m compileall -q compute_features.py inference.py \
  train_from_disk.py liquidation_task_tools tests
```

## Документация

- [`docs/SOLUTION.md`](docs/SOLUTION.md) — архитектура, найденные ошибки,
  формулы всех 16 фичей, no-leak инварианты и логика моделей/порогов.
- [`docs/RESULTS.md`](docs/RESULTS.md) — полные результаты, BTC/ETH-разрез,
  pool statistics, importance, cross-horizon эксперимент и проверки.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — пошаговый runbook,
  resume/failure semantics, структура артефактов и операционная диагностика.

Исходное незакоммиченное состояние репозитория сохранено и отправлено в ветку
`backup/pre-liquidation-filter-20260724` (commit `acdd740`). Финальная работа
выполнена в дочерней ветке `codex/liquidation-filter-20260724`.
