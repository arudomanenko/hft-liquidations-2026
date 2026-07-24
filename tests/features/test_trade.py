import unittest

import numpy as np
import polars as pl

from liquidation_task_tools.features import InstrumentId, TradeSide


class TestTradeFeatures(unittest.TestCase):
    def test_trade_side_and_instrument_id(self):
        trades = pl.DataFrame(
            {
                "timestamp": [100, 200],
                "ticker": ["perp:btcusdt", "perp:ethusdt"],
                "side": ["buy", "sell"],
                "price": [1.0, 1.0],
                "amount": [1.0, 1.0],
            }
        )
        side, feature_ts, max_used_ts = TradeSide().calculate(trades=trades)
        instrument, _, _ = InstrumentId().calculate(trades=trades)
        np.testing.assert_array_equal(side[:, 0], [1.0, -1.0])
        np.testing.assert_array_equal(instrument[:, 0], [0.0, 1.0])
        np.testing.assert_array_equal(feature_ts, trades["timestamp"].to_numpy())
        np.testing.assert_array_equal(max_used_ts, feature_ts)

    def test_unknown_instrument_fails_closed(self):
        trades = pl.DataFrame(
            {
                "timestamp": [1],
                "ticker": ["perp:solusdt"],
                "side": ["buy"],
                "price": [1.0],
                "amount": [1.0],
            }
        )
        with self.assertRaises(ValueError):
            InstrumentId().calculate(trades=trades)


if __name__ == "__main__":
    unittest.main()
