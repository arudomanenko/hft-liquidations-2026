from __future__ import annotations

from typing import Tuple

import numpy as np

from liquidation_task_tools.base import Feature

from .trade import trade_side_sign


class BboFeature(Feature):
    """Base for features that use only BBO events available by trade time."""

    def _context(self, **data) -> dict[str, np.ndarray]:
        bbo = data["bbo"]
        trades = data["trades"]
        window_us = int(data["window_us"])
        if window_us <= 0:
            raise ValueError("window_us must be positive")

        bbo_ts = bbo["timestamp"].to_numpy().astype(np.int64, copy=False)
        trades_ts = trades["timestamp"].to_numpy().astype(np.int64, copy=False)
        if bbo_ts.size and np.any(bbo_ts[1:] < bbo_ts[:-1]):
            raise ValueError("bbo must be sorted by timestamp")
        if trades_ts.size and np.any(trades_ts[1:] < trades_ts[:-1]):
            raise ValueError("trades must be sorted by timestamp")

        bid_price = bbo["bid_price"].to_numpy().astype(np.float64)
        ask_price = bbo["ask_price"].to_numpy().astype(np.float64)
        bid_amount = bbo["bid_amount"].to_numpy().astype(np.float64)
        ask_amount = bbo["ask_amount"].to_numpy().astype(np.float64)
        if np.any(bid_price <= 0) or np.any(ask_price <= 0):
            raise ValueError("BBO prices must be positive")

        right = np.searchsorted(bbo_ts, trades_ts, side="right")
        snapshot_idx = right - 1
        valid = snapshot_idx >= 0
        start_right = np.searchsorted(bbo_ts, trades_ts - window_us, side="right")
        past_idx = start_right - 1

        return {
            "bbo_ts": bbo_ts,
            "trades_ts": trades_ts,
            "bid_price": bid_price,
            "ask_price": ask_price,
            "bid_amount": bid_amount,
            "ask_amount": ask_amount,
            "mid": 0.5 * (bid_price + ask_price),
            "right": right,
            "start_right": start_right,
            "snapshot_idx": snapshot_idx,
            "past_idx": past_idx,
            "valid": valid,
        }

    @staticmethod
    def _max_used_ts(ctx: dict[str, np.ndarray]) -> np.ndarray:
        result = ctx["trades_ts"].copy()
        valid = ctx["valid"]
        result[valid] = ctx["bbo_ts"][ctx["snapshot_idx"][valid]]
        return result

    def _finish(
        self,
        values: np.ndarray,
        ctx: dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(values, dtype=np.float32).reshape(-1, 1),
            ctx["trades_ts"],
            self._max_used_ts(ctx),
        )

class TradeSideQueueImbalance(BboFeature):
    def __init__(self, name: str = "trade_side_queue_imbalance") -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._context(**data)
        values = np.zeros(ctx["trades_ts"].shape, dtype=np.float64)
        valid = ctx["valid"]
        if np.any(valid):
            idx = ctx["snapshot_idx"][valid]
            bid = ctx["bid_amount"][idx]
            ask = ctx["ask_amount"][idx]
            total = bid + ask
            values[valid] = np.divide(
                bid - ask,
                total,
                out=np.zeros_like(total),
                where=total > 0,
            )
        values *= trade_side_sign(data["trades"])
        return self._finish(values, ctx)


class TradeSideBboOrderFlowImbalance(BboFeature):
    """Cont-style top-of-book OFI, normalized by current top depth."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._context(**data)
        n_bbo = ctx["bbo_ts"].size
        event_ofi = np.zeros(n_bbo, dtype=np.float64)
        if n_bbo:
            event_ofi[0] = ctx["bid_amount"][0] - ctx["ask_amount"][0]
        if n_bbo > 1:
            bp = ctx["bid_price"]
            ap = ctx["ask_price"]
            ba = ctx["bid_amount"]
            aa = ctx["ask_amount"]
            event_ofi[1:] += np.where(
                bp[1:] > bp[:-1],
                ba[1:],
                np.where(bp[1:] == bp[:-1], ba[1:] - ba[:-1], -ba[:-1]),
            )
            event_ofi[1:] -= np.where(
                ap[1:] < ap[:-1],
                aa[1:],
                np.where(ap[1:] == ap[:-1], aa[1:] - aa[:-1], -aa[:-1]),
            )

        cumulative = np.r_[0.0, np.cumsum(event_ofi, dtype=np.float64)]
        window_ofi = cumulative[ctx["right"]] - cumulative[ctx["start_right"]]
        values = np.zeros(ctx["trades_ts"].shape, dtype=np.float64)
        valid = ctx["valid"]
        if np.any(valid):
            idx = ctx["snapshot_idx"][valid]
            depth = ctx["bid_amount"][idx] + ctx["ask_amount"][idx]
            values[valid] = np.divide(
                window_ofi[valid],
                depth,
                out=np.zeros_like(depth),
                where=depth > 0,
            )
        values = np.clip(values, -50.0, 50.0)
        values *= trade_side_sign(data["trades"])
        return self._finish(values, ctx)


class TradeSideBboMidDeltaBps(BboFeature):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._context(**data)
        values = np.zeros(ctx["trades_ts"].shape, dtype=np.float64)
        valid = ctx["valid"] & (ctx["past_idx"] >= 0)
        if np.any(valid):
            now = ctx["mid"][ctx["snapshot_idx"][valid]]
            past = ctx["mid"][ctx["past_idx"][valid]]
            values[valid] = (now - past) / past * 10_000.0
        values *= trade_side_sign(data["trades"])
        return self._finish(values, ctx)


class BboRealizedVolatilityBpsLog(BboFeature):
    """log1p(sqrt(sum of squared causal mid log-returns)) in bps."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._context(**data)
        log_mid = np.log(ctx["mid"])
        returns_sq = np.zeros(log_mid.shape, dtype=np.float64)
        if log_mid.size > 1:
            returns_sq[1:] = np.diff(log_mid) ** 2
        cumulative = np.r_[0.0, np.cumsum(returns_sq, dtype=np.float64)]
        realized = np.sqrt(
            np.maximum(
                cumulative[ctx["right"]] - cumulative[ctx["start_right"]],
                0.0,
            )
        )
        values = np.log1p(realized * 10_000.0)
        return self._finish(values, ctx)
