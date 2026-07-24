from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from liquidation_task_tools.labeling import calculate_model_pnl
from liquidation_task_tools.loaders import ParquetDataLoader

from .experiment import build_sample_weights
from .model_pipeline import RegressionPipeline


def collect_eligible_predictions(
    pipeline: RegressionPipeline,
    loader: ParquetDataLoader,
    *,
    trades_key: str,
    bbo_key: str,
    horizon_sec: int,
    sample_every: int = 1,
    on_chunk: Callable[[int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Collect scored rows with an available horizon markout.

    When ``sample_every`` is greater than one, trade rows are sampled before
    feature construction and inference.  Source BBO/liquidation context stays
    intact, and sampled weights are expanded by the inverse inclusion
    probability for unbiased turnover estimates.
    """
    if sample_every <= 0:
        raise ValueError("sample_every must be positive")
    score_parts: list[np.ndarray] = []
    pnl_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    raw_offset = 0
    loader.reset()
    try:
        for chunk_idx, chunk in enumerate(loader, start=1):
            trades = chunk[trades_key]
            if sample_every > 1:
                sample_start = (-raw_offset) % sample_every
                selected_positions = np.arange(
                    sample_start,
                    trades.height,
                    sample_every,
                    dtype=np.int64,
                )
                raw_offset += trades.height
                if not selected_positions.size:
                    if on_chunk is not None:
                        on_chunk(chunk_idx)
                    continue
                sampled_chunk = dict(chunk)
                sampled_chunk[trades_key] = trades[selected_positions]
            else:
                sampled_chunk = chunk
            scores = pipeline.predict_chunk(sampled_chunk)
            stats = calculate_model_pnl(
                sampled_chunk[trades_key],
                sampled_chunk[bbo_key],
                horizons_sec=(horizon_sec,),
            )
            valid = np.asarray(stats["valid_mask"][:, 0], dtype=bool)
            score_parts.append(scores[valid].astype(np.float32, copy=False))
            pnl_parts.append(
                np.asarray(stats["trade_pnl"][:, 0], dtype=np.float32)[valid]
            )
            weights = build_sample_weights(
                sampled_chunk,
                trades_key=trades_key,
            )
            weight_parts.append(
                (
                    weights[valid].astype(np.float32, copy=False)
                    * float(sample_every)
                )
            )
            if on_chunk is not None:
                on_chunk(chunk_idx)
    finally:
        loader.reset()

    if not score_parts:
        raise ValueError(f"no valid evaluation rows for {horizon_sec}s")
    return (
        np.concatenate(score_parts),
        np.concatenate(pnl_parts),
        np.concatenate(weight_parts),
    )


def fraction_grid(
    *,
    max_filter_fraction: float = 0.99,
    step: float = 0.005,
) -> np.ndarray:
    if not 0.0 <= max_filter_fraction < 1.0:
        raise ValueError("max_filter_fraction must be in [0, 1)")
    if not 0.0 < step <= 1.0:
        raise ValueError("step must be in (0, 1]")
    values = np.arange(0.0, max_filter_fraction + step / 2.0, step)
    values = np.clip(values, 0.0, max_filter_fraction)
    return np.unique(np.r_[values, max_filter_fraction])


def ranked_fraction_sums(
    scores: np.ndarray,
    pnl: np.ndarray,
    weights: np.ndarray,
    fractions: Sequence[float],
) -> dict[str, np.ndarray | float | int]:
    """
    Aggregate worst-first prefixes at selected fractions.

    Only the sort index and two sorted float32 arrays are materialized. Full
    float64 cumulative arrays are intentionally avoided for 3e8-row validation.
    """
    scores = np.asarray(scores, dtype=np.float32)
    pnl = np.asarray(pnl, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    if scores.ndim != 1 or pnl.shape != scores.shape or weights.shape != scores.shape:
        raise ValueError("scores, pnl, and weights must be equal one-dimensional arrays")
    if not np.isfinite(scores).all() or not np.isfinite(pnl).all():
        raise ValueError("scores and pnl must be finite")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("weights must be finite and positive")

    fractions_array = np.asarray(fractions, dtype=np.float64)
    cutpoints = np.floor(scores.size * fractions_array).astype(np.int64)
    order = np.argsort(scores, kind="quicksort")[::-1]
    sorted_weights = weights[order]
    sorted_pnl = pnl[order]
    del order

    filtered_weight = np.zeros(fractions_array.size, dtype=np.float64)
    filtered_weighted_pnl = np.zeros(fractions_array.size, dtype=np.float64)
    cursor = 0
    cumulative_weight = 0.0
    cumulative_weighted_pnl = 0.0
    for index, stop in enumerate(cutpoints):
        stop_int = int(stop)
        if stop_int < cursor:
            raise ValueError("fractions must be sorted ascending")
        if stop_int > cursor:
            segment_w = sorted_weights[cursor:stop_int]
            segment_pnl = sorted_pnl[cursor:stop_int]
            cumulative_weight += float(segment_w.sum(dtype=np.float64))
            cumulative_weighted_pnl += float(
                (segment_w * segment_pnl).sum(dtype=np.float64)
            )
            cursor = stop_int
        filtered_weight[index] = cumulative_weight
        filtered_weighted_pnl[index] = cumulative_weighted_pnl

    remaining_w = sorted_weights[cursor:]
    remaining_pnl = sorted_pnl[cursor:]
    total_weight = cumulative_weight + float(
        remaining_w.sum(dtype=np.float64)
    )
    total_weighted_pnl = cumulative_weighted_pnl + float(
        (remaining_w * remaining_pnl).sum(dtype=np.float64)
    )
    return {
        "filtered_weight": filtered_weight,
        "filtered_weighted_pnl": filtered_weighted_pnl,
        "total_weight": total_weight,
        "total_weighted_pnl": total_weighted_pnl,
    }
