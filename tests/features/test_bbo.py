import unittest

import numpy as np
import polars as pl

from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.features import (
    BboRealizedVolatilityBpsLog,
    TradeSideBboMidDeltaBps,
    TradeSideQueueImbalance,
)


class TestBboFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.bbo = pl.DataFrame(
            {
                "timestamp": np.array([0, 1, 2], dtype=np.int64) * SECOND,
                "ticker": ["perp:btcusdt"] * 3,
                "bid_price": [99.0, 100.0, 101.0],
                "bid_amount": [4.0, 5.0, 8.0],
                "ask_price": [101.0, 102.0, 103.0],
                "ask_amount": [4.0, 5.0, 2.0],
            }
        )
        self.trades = pl.DataFrame(
            {
                "timestamp": [2 * SECOND],
                "ticker": ["perp:btcusdt"],
                "side": ["buy"],
                "price": [103.0],
                "amount": [1.0],
            }
        )

    def test_queue_imbalance_is_in_trade_coordinates(self):
        values, feature_ts, max_used_ts = TradeSideQueueImbalance().calculate(
            bbo=self.bbo,
            trades=self.trades,
            window_us=2 * SECOND,
        )
        np.testing.assert_allclose(values[:, 0], [0.6])
        np.testing.assert_array_equal(feature_ts, [2 * SECOND])
        np.testing.assert_array_equal(max_used_ts, [2 * SECOND])

    def test_mid_delta_uses_only_ffilled_past_and_present(self):
        values, _, max_used_ts = TradeSideBboMidDeltaBps("momentum").calculate(
            bbo=self.bbo,
            trades=self.trades,
            window_us=2 * SECOND,
        )
        np.testing.assert_allclose(values[:, 0], [200.0])
        self.assertLessEqual(int(max_used_ts[0]), 2 * SECOND)

    def test_realized_volatility_has_no_cross_row_floor(self):
        values, _, max_used_ts = BboRealizedVolatilityBpsLog("vol").calculate(
            bbo=self.bbo,
            trades=self.trades,
            window_us=2 * SECOND,
        )
        expected_rv = np.sqrt(np.log(101 / 100) ** 2 + np.log(102 / 101) ** 2)
        np.testing.assert_allclose(values[:, 0], np.log1p(expected_rv * 10_000))
        self.assertLessEqual(int(max_used_ts[0]), 2 * SECOND)


if __name__ == "__main__":
    unittest.main()
