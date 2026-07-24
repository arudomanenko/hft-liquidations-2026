import unittest

import numpy as np
import polars as pl

from liquidation_task_tools.constants import MILLISECOND, SECOND
from liquidation_task_tools.features import (
    LiquidationCountLog,
    LiquidationTotalNotionalLog,
    TradeSideLiquidationImbalance,
    TradeSideLiquidationStrength,
)


class TestLiquidationFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.liquidations = pl.DataFrame(
            {
                "timestamp": [SECOND],
                "ticker": ["btcusdt"],
                "side": ["buy"],
                "price": [10.0],
                "amount": [2.0],
            }
        )
        self.trades = pl.DataFrame(
            {
                "timestamp": [
                    SECOND + 100 * MILLISECOND,
                    SECOND + 200 * MILLISECOND,
                ],
                "ticker": ["perp:btcusdt"] * 2,
                "side": ["buy", "buy"],
                "price": [10.0, 10.0],
                "amount": [1.0, 1.0],
            }
        )
        self.kwargs = {
            "liquidations": self.liquidations,
            "trades": self.trades,
            "window_us": SECOND,
            "timestamp_shift_us": 200 * MILLISECOND,
        }

    def test_bybit_event_is_unavailable_before_200ms(self):
        values, _, max_used = TradeSideLiquidationStrength("strength").calculate(
            **self.kwargs
        )
        np.testing.assert_allclose(values[:, 0], [0.0, np.log1p(20.0)])
        self.assertEqual(int(max_used[1]), SECOND + 200 * MILLISECOND)
        self.assertTrue(np.all(max_used <= self.trades["timestamp"].to_numpy()))

    def test_compact_liquidation_family(self):
        imbalance = TradeSideLiquidationImbalance("imb").calculate(
            **self.kwargs
        )[0][:, 0]
        total = LiquidationTotalNotionalLog("total").calculate(
            **self.kwargs
        )[0][:, 0]
        count = LiquidationCountLog("count").calculate(**self.kwargs)[0][:, 0]
        np.testing.assert_allclose(imbalance, [0.0, 1.0])
        np.testing.assert_allclose(total, [0.0, np.log1p(20.0)])
        np.testing.assert_allclose(count, [0.0, np.log(2.0)])


if __name__ == "__main__":
    unittest.main()
