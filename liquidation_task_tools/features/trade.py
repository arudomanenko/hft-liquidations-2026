from __future__ import annotations

from typing import Tuple

import numpy as np

from liquidation_task_tools.base import Feature


def trade_side_sign(trades) -> np.ndarray:
    """Return +1 for taker buys and -1 for taker sells."""
    side = trades["side"].to_numpy()
    if side.dtype.kind in "OUS":
        valid = np.isin(side, ("buy", "sell"))
        if not valid.all():
            raise ValueError("trades['side'] must contain only 'buy'/'sell'")
        return np.where(side == "buy", 1.0, -1.0)

    numeric = side.astype(np.float64)
    if not np.isin(numeric, (-1.0, 1.0)).all():
        raise ValueError("numeric trades['side'] must contain only -1/+1")
    return numeric


class TradeFeature(Feature):
    pass


class InstrumentId(TradeFeature):
    """Stable numeric identifier for the fixed BTC/ETH task universe."""

    _IDS = {
        "perp:btcusdt": 0.0,
        "btcusdt": 0.0,
        "perp:ethusdt": 1.0,
        "ethusdt": 1.0,
    }

    def __init__(self) -> None:
        super().__init__("instrument_id")

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        trades_ts = trades["timestamp"].to_numpy()
        tickers = trades["ticker"].to_numpy()
        unknown = sorted(set(tickers) - self._IDS.keys())
        if unknown:
            raise ValueError(f"unsupported ticker(s): {unknown}")
        values = np.fromiter(
            (self._IDS[ticker] for ticker in tickers),
            dtype=np.float32,
            count=len(tickers),
        )
        return values[:, None], trades_ts, trades_ts.copy()


class TradeSide(TradeFeature):
    def __init__(self) -> None:
        super().__init__("trade_side")

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        trades_ts = trades["timestamp"].to_numpy()
        values = trade_side_sign(trades).astype(np.float32)
        return values[:, None], trades_ts, trades_ts.copy()
