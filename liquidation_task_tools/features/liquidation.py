from __future__ import annotations

from typing import Tuple

import numpy as np

from liquidation_task_tools.base import Feature

from .trade import trade_side_sign


class LiquidationFeature(Feature):
    """Base for causal rolling liquidation features."""

    def _window_context(self, **data) -> dict[str, np.ndarray]:
        liquidations = data["liquidations"]
        trades = data["trades"]
        window_us = int(data["window_us"])
        timestamp_shift_us = int(data.get("timestamp_shift_us", 0))

        if window_us <= 0:
            raise ValueError("window_us must be positive")

        liq_ts = liquidations["timestamp"].to_numpy().astype(np.int64, copy=False)
        if timestamp_shift_us:
            liq_ts = liq_ts + timestamp_shift_us
        trades_ts = trades["timestamp"].to_numpy().astype(np.int64, copy=False)

        if liq_ts.size and np.any(liq_ts[1:] < liq_ts[:-1]):
            raise ValueError("liquidations must be sorted by timestamp")
        if trades_ts.size and np.any(trades_ts[1:] < trades_ts[:-1]):
            raise ValueError("trades must be sorted by timestamp")

        notionals = (
            liquidations["price"].to_numpy().astype(np.float64)
            * liquidations["amount"].to_numpy().astype(np.float64)
        )
        side = liquidations["side"].to_numpy()
        if side.size and not np.isin(side, ("buy", "sell")).all():
            raise ValueError("liquidations['side'] must contain only 'buy'/'sell'")

        buy_cum = np.r_[
            0.0,
            np.cumsum(np.where(side == "buy", notionals, 0.0), dtype=np.float64),
        ]
        sell_cum = np.r_[
            0.0,
            np.cumsum(np.where(side == "sell", notionals, 0.0), dtype=np.float64),
        ]

        left = np.searchsorted(liq_ts, trades_ts - window_us, side="left")
        right = np.searchsorted(liq_ts, trades_ts, side="right")
        return {
            "trades_ts": trades_ts,
            "liq_ts": liq_ts,
            "left": left,
            "right": right,
            "buy_notional": buy_cum[right] - buy_cum[left],
            "sell_notional": sell_cum[right] - sell_cum[left],
        }

    def calculate_max_used_ts(self, **data) -> np.ndarray:
        trades_ts = data["trades_ts"]
        liq_ts = data["liq_ts"]
        right = data["right"]
        left = data["left"]
        result = trades_ts.copy()
        has_event = right > left
        result[has_event] = liq_ts[right[has_event] - 1]
        return result

    def _finish(
        self,
        values: np.ndarray,
        ctx: dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        max_used_ts = self.calculate_max_used_ts(**ctx)
        return (
            np.asarray(values, dtype=np.float32).reshape(-1, 1),
            ctx["trades_ts"],
            max_used_ts,
        )


class LiquidationTotalNotionalLog(LiquidationFeature):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._window_context(**data)
        return self._finish(
            np.log1p(ctx["buy_notional"] + ctx["sell_notional"]),
            ctx,
        )


class LiquidationCountLog(LiquidationFeature):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._window_context(**data)
        return self._finish(np.log1p(ctx["right"] - ctx["left"]), ctx)


class TradeSideLiquidationImbalance(LiquidationFeature):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._window_context(**data)
        total = ctx["buy_notional"] + ctx["sell_notional"]
        imbalance = np.divide(
            ctx["buy_notional"] - ctx["sell_notional"],
            total,
            out=np.zeros_like(total),
            where=total > 0,
        )
        return self._finish(trade_side_sign(data["trades"]) * imbalance, ctx)


class TradeSideLiquidationStrength(LiquidationFeature):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._window_context(**data)
        delta = ctx["buy_notional"] - ctx["sell_notional"]
        signed_log = np.sign(delta) * np.log1p(np.abs(delta))
        return self._finish(trade_side_sign(data["trades"]) * signed_log, ctx)


class LiquidationRecencyDecay(LiquidationFeature):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def calculate(self, **data):
        ctx = self._window_context(**data)
        window_us = int(data["window_us"])
        values = np.zeros(ctx["trades_ts"].shape, dtype=np.float64)
        has_event = ctx["right"] > ctx["left"]
        if np.any(has_event):
            latest = ctx["liq_ts"][ctx["right"][has_event] - 1]
            age_us = ctx["trades_ts"][has_event] - latest
            decay_scale_us = max(window_us / 4.0, 100_000.0)
            values[has_event] = np.exp(-age_us / decay_scale_us)
        return self._finish(values, ctx)
