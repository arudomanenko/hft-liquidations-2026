import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from liquidation_task_tools.base import Feature
from liquidation_task_tools.constants import SECOND
from liquidation_task_tools.loaders import ParquetDataLoader
from liquidation_task_tools.training.disk_dataset import TRAIN_CSV
from liquidation_task_tools.training.model_pipeline import FeatureSpec, RegressionPipeline


class IdentityNotionalFeature(Feature):
    def __init__(self) -> None:
        super().__init__(name="identity_notional")

    def calculate(self, **data):
        trades = data["trades"]
        notional = (trades["price"] * trades["amount"]).to_numpy().reshape(-1, 1)
        ts = trades["timestamp"].to_numpy()
        return notional, ts, ts

    def calculate_max_used_ts(self, **data):
        return data["trades"]["timestamp"].to_numpy()


def make_trades_parquet(path: Path, timestamps_sec, prices, amounts):
    df = pl.DataFrame(
        {
            "timestamp": np.asarray(timestamps_sec, dtype=np.int64) * SECOND,
            "ticker": ["perp:btcusdt"] * len(timestamps_sec),
            "side": ["buy"] * len(timestamps_sec),
            "price": np.asarray(prices, dtype=np.float64),
            "amount": np.asarray(amounts, dtype=np.float64),
        }
    )
    df.write_parquet(path)
    return df


class TestComputeFeatures(unittest.TestCase):
    def test_materialize_pool_matches_parquet(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            parquet_path = tmp / "trades.parquet"
            source = make_trades_parquet(
                parquet_path,
                timestamps_sec=[0, 1, 2, 3],
                prices=[100.0, 101.0, 102.0, 103.0],
                amounts=[1.0, 2.0, 3.0, 4.0],
            )
            expected = (source["price"] * source["amount"]).to_numpy()

            datafiles = [ParquetDataLoader.Datafile("trades", str(parquet_path))]
            loader = ParquetDataLoader(
                datafiles,
                window=1,
                timescale=ParquetDataLoader.InputTimeScale.sec,
            )
            pipeline = RegressionPipeline(
                model=object(),
                feature_specs=[FeatureSpec(IdentityNotionalFeature(), {"trades": "trades"})],
                data_loader=loader,
                target_builder=lambda chunk: np.ones(chunk["trades"].height, dtype=np.float32),
                sample_weight_builder=lambda chunk: np.ones(chunk["trades"].height, dtype=np.float32),
            )

            pool_dir = tmp / "pool"
            pipeline.materialize_pool(pool_dir, log_i_chunk=None)

            rows = np.loadtxt(pool_dir / TRAIN_CSV, delimiter=",")
            self.assertEqual(rows.shape[0], len(expected))
            np.testing.assert_allclose(rows[:, 2], expected, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
