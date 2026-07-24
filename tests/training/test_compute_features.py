import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from compute_features import DEFAULT_SAMPLE_EVERY, materialize_horizon
from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.training.experiment import (
    INSTRUMENTS,
    build_feature_specs,
    build_regression_target_builder,
    build_sample_weights,
)
from liquidation_task_tools.training.model_pipeline import RegressionPipeline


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


def market_chunk(instrument, trade_times_sec):
    trade_times = np.asarray(trade_times_sec, dtype=np.int64) * SECOND
    trades = pl.DataFrame(
        {
            "timestamp": trade_times,
            "ticker": [instrument.ticker] * len(trade_times),
            "side": ["buy", "sell"][: len(trade_times)],
            "price": [100.0, 101.0][: len(trade_times)],
            "amount": [2.0, 3.0][: len(trade_times)],
        }
    )
    bbo_times = np.asarray(
        [0, 5, 10, 20, 30, 40, 70, 160, 340],
        dtype=np.int64,
    ) * SECOND
    bbo = pl.DataFrame(
        {
            "timestamp": bbo_times,
            "ticker": [instrument.ticker] * len(bbo_times),
            "bid_price": np.linspace(99.0, 103.0, len(bbo_times)),
            "bid_amount": np.linspace(2.0, 3.0, len(bbo_times)),
            "ask_price": np.linspace(101.0, 105.0, len(bbo_times)),
            "ask_amount": np.linspace(3.0, 2.0, len(bbo_times)),
        }
    )
    binance_liq = pl.DataFrame(
        {
            "timestamp": [9 * SECOND, 29 * SECOND],
            "ticker": [instrument.ticker] * 2,
            "side": ["buy", "sell"],
            "price": [100.0, 102.0],
            "amount": [1.0, 2.0],
        }
    )
    bybit_liq = binance_liq.with_columns(
        pl.lit(instrument.name).alias("ticker")
    )
    return {
        instrument.trades_key: trades,
        instrument.bbo_key: bbo,
        instrument.binance_liquidations_key: binance_liq,
        instrument.bybit_liquidations_key: bybit_liq,
    }


class TestComputeFeatures(unittest.TestCase):
    def test_default_train_sample_is_strictly_lightweight(self):
        self.assertEqual(DEFAULT_SAMPLE_EVERY, 1024)

    def test_live_materializer_uses_shared_features_and_stable_sampling(self):
        instrument = INSTRUMENTS[0]
        chunks = [
            market_chunk(instrument, [10, 20]),
            market_chunk(instrument, [30, 40]),
        ]
        loader = StaticLoader(chunks)
        specs = build_feature_specs(
            30,
            trades_key=instrument.trades_key,
            bbo_key=instrument.bbo_key,
            binance_liq_key=instrument.binance_liquidations_key,
            bybit_liq_key=instrument.bybit_liquidations_key,
        )
        pipeline = RegressionPipeline(
            model=None,
            feature_specs=specs,
            target_builder=build_regression_target_builder(
                30,
                trades_key=instrument.trades_key,
                bbo_key=instrument.bbo_key,
            ),
            sample_weight_builder=lambda chunk: build_sample_weights(
                chunk,
                trades_key=instrument.trades_key,
            ),
        )
        expected_features = np.vstack(
            [pipeline.build_training_batch(chunk)[0][0] for chunk in chunks]
        )
        feature_batch_sizes = []
        original_compute = RegressionPipeline.compute_feature_matrix

        def record_feature_batch(pipeline_self, chunk):
            feature_batch_sizes.append(chunk[instrument.trades_key].height)
            return original_compute(pipeline_self, chunk)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            with (
                patch("compute_features.INSTRUMENTS", (instrument,)),
                patch(
                    "compute_features.make_instrument_loader",
                    return_value=loader,
                ),
                patch.object(
                    RegressionPipeline,
                    "compute_feature_matrix",
                    new=record_feature_batch,
                ),
            ):
                pool_dir = materialize_horizon(
                    horizon_sec=30,
                    experiment="unit",
                    pools_root=tmp,
                    sample_every=2,
                    chunk_sec=3600,
                    train_start_ts_sec=0,
                    train_end_ts_sec=400,
                    data_root=tmp,
                )
                with self.assertRaisesRegex(
                    ValueError,
                    "completed pool configuration differs",
                ):
                    materialize_horizon(
                        horizon_sec=30,
                        experiment="unit",
                        pools_root=tmp,
                        sample_every=3,
                        chunk_sec=3600,
                        train_start_ts_sec=0,
                        train_end_ts_sec=400,
                        data_root=tmp,
                    )

            rows = np.loadtxt(pool_dir / "train.csv", delimiter=",")
            metadata = json.loads((pool_dir / "meta.json").read_text())

        self.assertEqual(rows.shape, (2, 18))
        np.testing.assert_allclose(
            rows[:, 2:],
            expected_features,
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertEqual(metadata["sample_every"], 2)
        self.assertEqual(metadata["valid_rows_before_sampling"], 4)
        self.assertEqual(metadata["sampled_rows"], 2)
        self.assertEqual(metadata["n_features"], 16)
        self.assertEqual(metadata["bybit_latency_ms"], 200)
        self.assertEqual(feature_batch_sizes, [1, 1])


if __name__ == "__main__":
    unittest.main()
