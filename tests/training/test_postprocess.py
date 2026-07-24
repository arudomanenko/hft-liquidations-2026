import unittest

import numpy as np

from liquidation_task_tools.training.metrics import combine_instrument_sums
from liquidation_task_tools.training.postprocess import ranked_fraction_sums


class TestPostprocess(unittest.TestCase):
    def test_aggressive_worst_first_curve(self):
        scores = np.array([4, 3, 2, 1], dtype=np.float32)
        pnl = np.array([-4, -2, 1, 3], dtype=np.float32)
        weights = np.ones(4, dtype=np.float32)
        fractions = np.array([0.0, 0.5, 0.75])
        sums = ranked_fraction_sums(scores, pnl, weights, fractions)
        curve = combine_instrument_sums(
            experiment_name="test",
            horizon_sec=30,
            fractions=fractions,
            evaluation_days=1.0,
            sums_by_instrument={"btc": sums},
        )
        rows = curve.to_dicts()
        self.assertEqual(rows[0]["score_bps"], 0.0)
        self.assertAlmostEqual(rows[1]["pnl_kept_bps"], 2.0)
        self.assertAlmostEqual(rows[2]["pnl_kept_bps"], 3.0)
        self.assertGreater(rows[2]["score_bps"], rows[1]["score_bps"])


if __name__ == "__main__":
    unittest.main()
