from __future__ import annotations

import numpy as np

from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.features.trade import trade_side_sign


def calculate_model_pnl(
    trades,
    bbo,
    filter_mask=None,
    horizons_sec=(30, 120, 300),
    rebate_bps: float = 0.5,
):
    """Compute the task's weighted-maker markout ingredients exactly in bps."""
    trade_ts = trades["timestamp"].to_numpy().astype(np.int64, copy=False)
    price = trades["price"].to_numpy().astype(np.float64)
    if np.any(price <= 0):
        raise ValueError("trade prices must be positive")
    sign = trade_side_sign(trades)

    bbo_ts = bbo["timestamp"].to_numpy().astype(np.int64, copy=False)
    if trade_ts.size and np.any(trade_ts[1:] < trade_ts[:-1]):
        raise ValueError("trades must be sorted by timestamp")
    if bbo_ts.size and np.any(bbo_ts[1:] < bbo_ts[:-1]):
        raise ValueError("bbo must be sorted by timestamp")

    pnl = np.full((trade_ts.size, len(horizons_sec)), np.nan, dtype=np.float64)
    valid = np.zeros(pnl.shape, dtype=bool)
    if bbo_ts.size:
        bid = bbo["bid_price"].to_numpy().astype(np.float64)
        ask = bbo["ask_price"].to_numpy().astype(np.float64)
        mid = 0.5 * (bid + ask)
        for column, horizon_sec in enumerate(horizons_sec):
            target_ts = trade_ts + int(horizon_sec) * SECOND
            index = np.searchsorted(bbo_ts, target_ts, side="right") - 1
            current_valid = (index >= 0) & (target_ts <= bbo_ts[-1])
            valid[:, column] = current_valid
            exit_mid = mid[index[current_valid]]
            pnl[current_valid, column] = (
                -sign[current_valid]
                * (exit_mid - price[current_valid])
                / price[current_valid]
                * 10_000.0
                + rebate_bps
            )

    if filter_mask is None:
        filter_mask = np.zeros(pnl.shape, dtype=bool)
    filter_mask = np.asarray(filter_mask, dtype=bool)
    if filter_mask.shape != pnl.shape:
        raise ValueError(
            f"filter_mask must have shape {pnl.shape}, got {filter_mask.shape}"
        )

    amount = trades["amount"].to_numpy().astype(np.float64)
    weights = np.minimum(price * amount, 100_000.0)[:, None]

    def weighted_average(mask: np.ndarray) -> np.ndarray:
        active = valid & mask
        active_weight = np.where(active, weights, 0.0)
        denominator = active_weight.sum(axis=0, dtype=np.float64)
        numerator = (
            active_weight * np.where(active, pnl, 0.0)
        ).sum(axis=0, dtype=np.float64)
        return np.divide(
            numerator,
            denominator,
            out=np.full(len(horizons_sec), np.nan, dtype=np.float64),
            where=denominator > 0,
        )

    pnl_all = weighted_average(np.ones(pnl.shape, dtype=bool))
    pnl_kept = weighted_average(~filter_mask)
    pnl_filtered = weighted_average(filter_mask)
    return {
        "trade_pnl": pnl,
        "valid_mask": valid,
        "pnl_all": pnl_all,
        "pnl_kept": pnl_kept,
        "pnl_filtered": pnl_filtered,
        "score": pnl_kept - pnl_all,
    }
