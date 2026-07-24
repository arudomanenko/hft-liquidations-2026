import unittest

import numpy as np
import polars as pl

from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.labeling import calculate_model_pnl


def trades():
    return pl.DataFrame(
        {
            "timestamp": [0, 10 * SECOND],
            "ticker": ["perp:btcusdt"] * 2,
            "side": ["buy", "sell"],
            "price": [100.0, 100.0],
            "amount": [2_000.0, 1.0],
        }
    )


def bbo():
    return pl.DataFrame(
        {
            "timestamp": [30 * SECOND, 40 * SECOND],
            "ticker": ["perp:btcusdt"] * 2,
            "bid_price": [109.0, 89.0],
            "bid_amount": [1.0, 1.0],
            "ask_price": [111.0, 91.0],
            "ask_amount": [1.0, 1.0],
        }
    )


class TestCalculateModelPnl(unittest.TestCase):
    def test_formula_ffill_rebate_and_clipped_weights(self):
        stats = calculate_model_pnl(trades(), bbo(), horizons_sec=(30,))
        # buy at t=0 exits at mid=110; sell at t=10 exits at mid=90.
        np.testing.assert_allclose(stats["trade_pnl"][:, 0], [-999.5, -999.5])
        np.testing.assert_array_equal(stats["valid_mask"][:, 0], [True, True])
        self.assertAlmostEqual(float(stats["pnl_all"][0]), -999.5)

    def test_mask_semantics_one_filters_zero_keeps(self):
        mask = np.array([[1], [0]], dtype=np.int8)
        stats = calculate_model_pnl(
            trades(), bbo(), filter_mask=mask, horizons_sec=(30,)
        )
        self.assertAlmostEqual(float(stats["pnl_filtered"][0]), -999.5)
        self.assertAlmostEqual(float(stats["pnl_kept"][0]), -999.5)

    def test_target_after_available_bbo_is_invalid(self):
        stats = calculate_model_pnl(trades(), bbo(), horizons_sec=(300,))
        self.assertFalse(stats["valid_mask"].any())
        self.assertTrue(np.isnan(stats["trade_pnl"]).all())


if __name__ == "__main__":
    unittest.main()
