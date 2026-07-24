from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl

from .experiment import MIN_TURNOVER_PER_DAY


def combine_instrument_sums(
    *,
    experiment_name: str,
    horizon_sec: int,
    fractions: Sequence[float],
    evaluation_days: float,
    sums_by_instrument: Mapping[str, Mapping[str, np.ndarray | float | int]],
) -> pl.DataFrame:
    fractions_array = np.asarray(fractions, dtype=np.float64)
    total_weight = sum(float(item["total_weight"]) for item in sums_by_instrument.values())
    total_weighted_pnl = sum(
        float(item["total_weighted_pnl"]) for item in sums_by_instrument.values()
    )
    filtered_weight = sum(
        np.asarray(item["filtered_weight"], dtype=np.float64)
        for item in sums_by_instrument.values()
    )
    filtered_weighted_pnl = sum(
        np.asarray(item["filtered_weighted_pnl"], dtype=np.float64)
        for item in sums_by_instrument.values()
    )
    kept_weight = total_weight - filtered_weight
    kept_weighted_pnl = total_weighted_pnl - filtered_weighted_pnl
    pnl_all = total_weighted_pnl / total_weight
    pnl_kept = np.divide(
        kept_weighted_pnl,
        kept_weight,
        out=np.full_like(kept_weight, np.nan),
        where=kept_weight > 0,
    )
    pnl_filtered = np.divide(
        filtered_weighted_pnl,
        filtered_weight,
        out=np.full_like(filtered_weight, np.nan),
        where=filtered_weight > 0,
    )

    result = pl.DataFrame(
        {
            "experiment": [experiment_name] * fractions_array.size,
            "horizon_sec": [horizon_sec] * fractions_array.size,
            "filter_fraction": fractions_array,
            "keep_fraction": 1.0 - fractions_array,
            "score_bps": pnl_kept - pnl_all,
            "pnl_all_bps": [pnl_all] * fractions_array.size,
            "pnl_kept_bps": pnl_kept,
            "pnl_filtered_bps": pnl_filtered,
            "filtered_turnover_per_day": filtered_weight / evaluation_days,
            "kept_turnover_per_day": kept_weight / evaluation_days,
        }
    )
    return result.with_columns(
        (pl.col("kept_turnover_per_day") >= MIN_TURNOVER_PER_DAY).alias(
            "turnover_constraint_met"
        )
    )


def best_valid_row(curve: pl.DataFrame) -> dict | None:
    valid = curve.filter(pl.col("turnover_constraint_met"))
    if valid.is_empty():
        return None
    return valid.sort("score_bps", descending=True).row(0, named=True)
