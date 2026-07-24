from __future__ import annotations

"""
Submission API.

`liquidation_filter(trades, bbo, liq_binance, liq_bybit)` returns one aligned
int8 0/1 filter mask for every required horizon.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.training.experiment import (
    HORIZONS_SEC,
    INSTRUMENT_BY_TICKER,
    MAX_FEATURE_LOOKBACK_SEC,
    MIN_TURNOVER_PER_DAY,
    build_feature_specs,
    feature_names,
    schema_fingerprint,
)
from liquidation_task_tools.training.model_pipeline import RegressionPipeline
from liquidation_task_tools.training.models import CatBoostDiskRegressor

DEFAULT_BUNDLE_DIR = Path(__file__).resolve().parent / "artifacts" / "final"
INFERENCE_CHUNK_SEC = 3600
DAY_US = 86_400 * SECOND


def _as_polars(frame: Any, name: str) -> pl.DataFrame:
    if isinstance(frame, pl.DataFrame):
        return frame
    try:
        return pl.from_pandas(frame)
    except Exception as exc:
        raise TypeError(f"{name} must be a Polars or pandas DataFrame") from exc


def _require_columns(frame: pl.DataFrame, name: str, columns: set[str]) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _load_bundle(
    bundle_dir_text: str,
) -> tuple[dict[int, dict], dict[int, CatBoostDiskRegressor]]:
    bundle_dir = Path(bundle_dir_text)
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"final model manifest not found: {manifest_path}; "
            "run train_from_disk.py and publish the selected run"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format_version") != 2:
        raise ValueError(f"unsupported manifest format: {manifest_path}")

    entries: dict[int, dict] = {}
    models: dict[int, CatBoostDiskRegressor] = {}
    for ranker_horizon_text, raw_entry in manifest.get("models", {}).items():
        ranker_horizon_sec = int(ranker_horizon_text)
        if ranker_horizon_sec not in HORIZONS_SEC:
            raise ValueError(
                f"manifest contains unsupported ranker: {ranker_horizon_sec}s"
            )
        if int(raw_entry.get("ranker_horizon_sec", -1)) != ranker_horizon_sec:
            raise ValueError(
                f"manifest ranker key/metadata mismatch: {ranker_horizon_sec}s"
            )
        model_path = bundle_dir / raw_entry["model_file"]
        if not model_path.is_file():
            raise FileNotFoundError(f"model file not found: {model_path}")
        if _sha256(model_path) != raw_entry["model_sha256"]:
            raise ValueError(f"model checksum mismatch: {model_path}")
        expected_names = feature_names(
            build_feature_specs(ranker_horizon_sec)
        )
        if raw_entry["feature_names"] != expected_names:
            raise ValueError(
                f"{ranker_horizon_sec}s model feature schema mismatch"
            )
        if raw_entry["feature_schema_sha256"] != schema_fingerprint(expected_names):
            raise ValueError(
                f"{ranker_horizon_sec}s feature fingerprint mismatch"
            )
        models[ranker_horizon_sec] = CatBoostDiskRegressor.load(model_path)

    for target_horizon_sec in HORIZONS_SEC:
        try:
            raw_entry = manifest["horizons"][str(target_horizon_sec)]
        except KeyError as exc:
            raise ValueError(
                f"manifest has no {target_horizon_sec}s policy: {manifest_path}"
            ) from exc
        policies = raw_entry.get("instruments", {})
        for instrument_name in ("btcusdt", "ethusdt"):
            try:
                policy = policies[instrument_name]
            except KeyError as exc:
                raise ValueError(
                    f"manifest has no {instrument_name}/{target_horizon_sec}s "
                    "policy"
                ) from exc
            ranker_horizon_sec = int(policy["ranker_horizon_sec"])
            if ranker_horizon_sec not in models:
                raise ValueError(
                    f"policy references missing {ranker_horizon_sec}s ranker"
                )
            keep_fraction = float(policy["keep_fraction"])
            filter_fraction = float(policy["filter_fraction"])
            if not 0.0 < keep_fraction <= 1.0:
                raise ValueError(
                    f"invalid keep_fraction for "
                    f"{instrument_name}/{target_horizon_sec}s"
                )
            if abs(keep_fraction + filter_fraction - 1.0) > 1e-12:
                raise ValueError(
                    f"inconsistent fractions for "
                    f"{instrument_name}/{target_horizon_sec}s"
                )
        entries[target_horizon_sec] = raw_entry
    return entries, models


def _sorted_symbol_frame(
    frame: pl.DataFrame,
    tickers: tuple[str, ...],
) -> pl.DataFrame:
    return frame.filter(pl.col("ticker").is_in(tickers)).sort("timestamp")


def _time_slice(
    frame: pl.DataFrame,
    timestamps: np.ndarray,
    start_us: int,
    end_us: int,
) -> pl.DataFrame:
    left = int(np.searchsorted(timestamps, start_us, side="left"))
    right = int(np.searchsorted(timestamps, end_us, side="left"))
    return frame.slice(left, right - left)


def _score_symbol(
    *,
    trades: pl.DataFrame,
    bbo: pl.DataFrame,
    liq_binance: pl.DataFrame,
    liq_bybit: pl.DataFrame,
    models: dict[int, CatBoostDiskRegressor],
) -> dict[int, np.ndarray]:
    ticker = str(trades["ticker"][0])
    instrument = INSTRUMENT_BY_TICKER[ticker]
    generic_keys = {
        "trades": "trades",
        "bbo": "bbo",
        "binance_liq": "binance_liq",
        "bybit_liq": "bybit_liq",
    }
    pipelines = {
        ranker_horizon_sec: RegressionPipeline(
            model=model,
            feature_specs=build_feature_specs(
                ranker_horizon_sec,
                trades_key=generic_keys["trades"],
                bbo_key=generic_keys["bbo"],
                binance_liq_key=generic_keys["binance_liq"],
                bybit_liq_key=generic_keys["bybit_liq"],
            ),
            target_builder=None,
            sample_weight_builder=None,
        )
        for ranker_horizon_sec, model in models.items()
    }
    output = {
        ranker_horizon_sec: np.empty(trades.height, dtype=np.float32)
        for ranker_horizon_sec in models
    }

    trade_ts = trades["timestamp"].to_numpy()
    bbo_ts = bbo["timestamp"].to_numpy()
    binance_ts = liq_binance["timestamp"].to_numpy()
    bybit_ts = liq_bybit["timestamp"].to_numpy()
    chunk_us = INFERENCE_CHUNK_SEC * SECOND
    context_us = MAX_FEATURE_LOOKBACK_SEC * SECOND
    first_chunk_start = int(trade_ts[0] // chunk_us * chunk_us)
    final_ts = int(trade_ts[-1])
    write_offset = 0
    chunk_start = first_chunk_start
    while chunk_start <= final_ts:
        chunk_end = chunk_start + chunk_us
        trade_chunk = _time_slice(trades, trade_ts, chunk_start, chunk_end)
        if trade_chunk.height:
            chunk = {
                generic_keys["trades"]: trade_chunk,
                generic_keys["bbo"]: _time_slice(
                    bbo, bbo_ts, chunk_start - context_us, chunk_end
                ),
                generic_keys["binance_liq"]: _time_slice(
                    liq_binance,
                    binance_ts,
                    chunk_start - context_us,
                    chunk_end,
                ),
                generic_keys["bybit_liq"]: _time_slice(
                    liq_bybit,
                    bybit_ts,
                    chunk_start - context_us,
                    chunk_end,
                ),
            }
            stop = write_offset + trade_chunk.height
            for ranker_horizon_sec, pipeline in pipelines.items():
                output[ranker_horizon_sec][write_offset:stop] = (
                    pipeline.predict_chunk(chunk)
                )
            write_offset = stop
        chunk_start = chunk_end
    if write_offset != trades.height:
        raise RuntimeError(
            f"internal scoring alignment error for {instrument.ticker}: "
            f"{write_offset} != {trades.height}"
        )
    return output


def _filter_mask_with_turnover_floor(
    scores: np.ndarray,
    notionals: np.ndarray,
    timestamps: np.ndarray,
    keep_fraction: float,
) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    notionals = np.asarray(notionals, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if scores.ndim != 1 or notionals.shape != scores.shape:
        raise ValueError("scores and notionals must be aligned 1D arrays")
    if timestamps.shape != scores.shape or scores.size == 0:
        raise ValueError("timestamps must be a non-empty aligned 1D array")
    if not np.isfinite(scores).all():
        raise ValueError("model produced non-finite scores")
    if not np.isfinite(notionals).all() or np.any(notionals < 0):
        raise ValueError("trade notionals must be finite and non-negative")

    # Validation uses the same explicit sort algorithm.  This keeps the exact
    # boundary deterministic even when a tree model produces tied predictions.
    order = np.argsort(scores, kind="quicksort")
    requested_count = max(1, int(np.floor(scores.size * keep_fraction)))
    duration_days = max(
        1.0,
        (float(timestamps[-1]) - float(timestamps[0]) + 1.0) / DAY_US,
    )
    required_turnover = MIN_TURNOVER_PER_DAY * duration_days
    ordered_weights = notionals[order]
    cumulative = np.cumsum(ordered_weights, dtype=np.float64)
    turnover_count = int(np.searchsorted(cumulative, required_turnover, side="left")) + 1
    keep_count = min(scores.size, max(requested_count, turnover_count))
    mask = np.ones(scores.size, dtype=np.int8)
    mask[order[:keep_count]] = 0
    return mask


def liquidation_filter(
    trades,
    bbo,
    liq_binance,
    liq_bybit,
    *,
    bundle_dir: str | Path | None = None,
) -> dict[int, np.ndarray]:
    """
    Return `{30: mask, 120: mask, 300: mask}` aligned to the input trades.

    Mask semantics follow the task exactly: 1 filters a maker fill, 0 keeps it.
    Ranking is performed separately per instrument to avoid BTC/ETH calibration
    shifts, and the clipped-turnover floor is enforced on every returned mask.
    """
    trades = _as_polars(trades, "trades")
    bbo = _as_polars(bbo, "bbo")
    liq_binance = _as_polars(liq_binance, "liq_binance")
    liq_bybit = _as_polars(liq_bybit, "liq_bybit")
    _require_columns(
        trades,
        "trades",
        {"timestamp", "ticker", "side", "price", "amount"},
    )
    _require_columns(
        bbo,
        "bbo",
        {
            "timestamp",
            "ticker",
            "bid_price",
            "bid_amount",
            "ask_price",
            "ask_amount",
        },
    )
    _require_columns(
        liq_binance,
        "liq_binance",
        {"timestamp", "ticker", "side", "price", "amount"},
    )
    _require_columns(
        liq_bybit,
        "liq_bybit",
        {"timestamp", "ticker", "side", "price", "amount"},
    )
    if trades.is_empty():
        return {horizon_sec: np.empty(0, dtype=np.int8) for horizon_sec in HORIZONS_SEC}

    bundle_path = Path(bundle_dir) if bundle_dir is not None else DEFAULT_BUNDLE_DIR
    entries, models = _load_bundle(str(bundle_path.resolve()))
    result = {
        horizon_sec: np.ones(trades.height, dtype=np.int8)
        for horizon_sec in HORIZONS_SEC
    }
    indexed_trades = trades.with_row_index("__row_id")
    present_tickers = set(indexed_trades["ticker"].to_list())
    unknown = sorted(present_tickers - INSTRUMENT_BY_TICKER.keys())
    if unknown:
        raise ValueError(f"unsupported trade ticker(s): {unknown}")

    for ticker in sorted(present_tickers):
        instrument = INSTRUMENT_BY_TICKER[ticker]
        symbol_trades = (
            indexed_trades.filter(pl.col("ticker") == ticker).sort("timestamp")
        )
        symbol_bbo = _sorted_symbol_frame(
            bbo, (instrument.ticker, instrument.name)
        )
        symbol_binance_liq = _sorted_symbol_frame(
            liq_binance, (instrument.ticker, instrument.name)
        )
        symbol_bybit_liq = _sorted_symbol_frame(
            liq_bybit, (instrument.name, instrument.ticker)
        )
        required_rankers = {
            int(
                entries[target_horizon_sec]["instruments"][instrument.name][
                    "ranker_horizon_sec"
                ]
            )
            for target_horizon_sec in HORIZONS_SEC
        }
        scores = _score_symbol(
            trades=symbol_trades.drop("__row_id"),
            bbo=symbol_bbo,
            liq_binance=symbol_binance_liq,
            liq_bybit=symbol_bybit_liq,
            models={
                ranker_horizon_sec: models[ranker_horizon_sec]
                for ranker_horizon_sec in required_rankers
            },
        )
        prices = symbol_trades["price"].to_numpy().astype(np.float64)
        amounts = symbol_trades["amount"].to_numpy().astype(np.float64)
        notionals = np.minimum(prices * amounts, 100_000.0)
        timestamps = symbol_trades["timestamp"].to_numpy()
        original_rows = symbol_trades["__row_id"].to_numpy()
        for horizon_sec in HORIZONS_SEC:
            policy = entries[horizon_sec]["instruments"][instrument.name]
            ranker_horizon_sec = int(policy["ranker_horizon_sec"])
            symbol_mask = _filter_mask_with_turnover_floor(
                scores[ranker_horizon_sec],
                notionals,
                timestamps,
                float(policy["keep_fraction"]),
            )
            result[horizon_sec][original_rows] = symbol_mask

    return result


# A short, discoverable alias for evaluators that expect a generic name.
predict_masks = liquidation_filter


__all__ = ["liquidation_filter", "predict_masks"]
