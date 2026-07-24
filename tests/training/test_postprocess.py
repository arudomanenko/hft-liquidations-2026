import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

from liquidation_task_tools.training.metrics import combine_instrument_sums
from liquidation_task_tools.training.postprocess import (
    collect_eligible_predictions,
    ranked_fraction_sums,
)


class StaticLoader:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self._index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._index >= len(self._chunks):
            raise StopIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def reset(self):
        self._index = 0


class RecordingPipeline:
    def __init__(self):
        self.batch_sizes = []

    def predict_chunk(self, chunk):
        trades = chunk["trades"]
        self.batch_sizes.append(trades.height)
        return trades["timestamp"].to_numpy().astype(np.float32)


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

    def test_validation_sampling_happens_before_prediction(self):
        chunks = [
            {
                "trades": pl.DataFrame(
                    {
                        "timestamp": [0, 1, 2, 3],
                        "price": [10.0] * 4,
                        "amount": [2.0] * 4,
                    }
                ),
                "bbo": pl.DataFrame(),
            },
            {
                "trades": pl.DataFrame(
                    {
                        "timestamp": [4, 5, 6, 7],
                        "price": [10.0] * 4,
                        "amount": [2.0] * 4,
                    }
                ),
                "bbo": pl.DataFrame(),
            },
        ]
        loader = StaticLoader(chunks)
        pipeline = RecordingPipeline()

        def fake_pnl(trades, _bbo, *, horizons_sec):
            size = trades.height
            return {
                "valid_mask": np.ones((size, 1), dtype=bool),
                "trade_pnl": np.arange(size, dtype=np.float32)[:, None],
            }

        with patch(
            "liquidation_task_tools.training.postprocess.calculate_model_pnl",
            side_effect=fake_pnl,
        ):
            scores, _pnl, weights = collect_eligible_predictions(
                pipeline,
                loader,
                trades_key="trades",
                bbo_key="bbo",
                horizon_sec=30,
                sample_every=3,
            )

        self.assertEqual(pipeline.batch_sizes, [2, 1])
        np.testing.assert_array_equal(scores, [0.0, 3.0, 6.0])
        np.testing.assert_array_equal(weights, [60.0, 60.0, 60.0])

    def test_validation_sampling_rejects_non_positive_stride(self):
        with self.assertRaisesRegex(ValueError, "sample_every"):
            collect_eligible_predictions(
                RecordingPipeline(),
                StaticLoader([]),
                trades_key="trades",
                bbo_key="bbo",
                horizon_sec=30,
                sample_every=0,
            )


if __name__ == "__main__":
    unittest.main()
