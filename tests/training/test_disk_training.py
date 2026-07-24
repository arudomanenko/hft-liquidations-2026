import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from liquidation_task_tools.base import Feature
from liquidation_task_tools.training.disk_dataset import TRAIN_CSV, append_training_rows, write_column_description
from liquidation_task_tools.training.model_pipeline import FeatureSpec, RegressionPipeline


class IdentityTradeValueFeature(Feature):
    def __init__(self) -> None:
        super().__init__(name="identity_trade_value")

    def calculate(self, **data):
        trades = data["trades"]
        feature_values = trades["value"].to_numpy().reshape(-1, 1)
        feature_ts = trades["timestamp"].to_numpy()
        max_used_ts = feature_ts
        return feature_values, feature_ts, max_used_ts

    def calculate_max_used_ts(self, **data):
        return data["trades"]["timestamp"].to_numpy()


class DummyDiskRegressor:
    def __init__(self) -> None:
        self.fit_from_pool_calls = 0
        self.last_pool_path = None
        self.last_cd_path = None
        self.last_use_quantized = None
        self._prediction = 0.0
        self._model = self

    def fit_from_pool(self, pool_path, column_description_path, *, use_quantized=True, delimiter=None):
        self.fit_from_pool_calls += 1
        self.last_pool_path = Path(pool_path)
        self.last_cd_path = Path(column_description_path)
        self.last_use_quantized = use_quantized
        if delimiter is None:
            delimiter = "," if Path(pool_path).suffix.lower() == ".csv" else "\t"
        rows = np.loadtxt(pool_path, delimiter=delimiter)
        self._prediction = float(np.mean(rows[:, 0]))
        return self

    def predict(self, X):
        return np.full(X.shape[0], self._prediction, dtype=np.float32)

    def get_feature_importance(self, type="FeatureImportance"):
        return np.array([1.0], dtype=np.float64)


class StaticChunkLoader:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self._idx = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._idx >= len(self._chunks):
            raise StopIteration
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk

    def reset(self):
        self._idx = 0


def make_chunk(timestamps, values):
    return {
        "trades": pl.DataFrame(
            {
                "timestamp": np.asarray(timestamps, dtype=np.int64),
                "value": np.asarray(values, dtype=np.float32),
            }
        )
    }


def build_regression_target(chunk):
    values = chunk["trades"]["value"].to_numpy()
    return values * 0.5 + 1.0


def build_feature_specs():
    return [
        FeatureSpec(
            feature=IdentityTradeValueFeature(),
            source_map={"trades": "trades"},
        )
    ]


class TestDiskDataset(unittest.TestCase):
    def test_write_column_description_with_weight(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cd_path = Path(tmp_dir) / "train.cd"
            write_column_description(cd_path, ["f1", "f2"], has_weight=True)
            content = cd_path.read_text()
            self.assertIn("0\tLabel", content)
            self.assertIn("1\tWeight", content)
            self.assertIn("2\tNum\tf1", content)
            self.assertIn("3\tNum\tf2", content)

    def test_append_training_rows(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / TRAIN_CSV
            X = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            y = np.array([0.5, 1.5], dtype=np.float32)
            w = np.array([0.1, 0.2], dtype=np.float32)

            with open(csv_path, "wb") as f:
                append_training_rows(f, X, y, w)

            rows = np.loadtxt(csv_path, delimiter=",")
            self.assertEqual(rows.shape, (2, 4))
            np.testing.assert_allclose(rows[:, 0], y)
            np.testing.assert_allclose(rows[:, 1], w)
            np.testing.assert_allclose(rows[:, 2:], X)


class TestDiskRegressionPipeline(unittest.TestCase):
    def test_fit_materializes_pool_and_trains_from_disk(self):
        first_chunk = make_chunk([100, 200], [1.0, 2.0])
        second_chunk = make_chunk([300, 400], [3.0, 4.0])
        loader = StaticChunkLoader([first_chunk, second_chunk])
        model = DummyDiskRegressor()

        with tempfile.TemporaryDirectory() as tmp_dir:
            pool_dir = Path(tmp_dir) / "pool"
            pipeline = RegressionPipeline(
                model=model,
                feature_specs=build_feature_specs(),
                data_loader=loader,
                target_builder=build_regression_target,
                sample_weight_builder=lambda c: np.ones(c["trades"].height, dtype=np.float32),
            )

            with patch("builtins.print"):
                pipeline.fit(log_i_chunk=None, pool_dir=pool_dir, use_quantized_pool=False)

            self.assertEqual(model.fit_from_pool_calls, 1)
            self.assertFalse(model.last_use_quantized)
            self.assertTrue((pool_dir / TRAIN_CSV).exists())
            self.assertTrue((pool_dir / "train.cd").exists())

    def test_fit_filters_nan_targets_before_materialization(self):
        chunk = make_chunk([100, 200, 300], [1.0, 2.0, 3.0])
        loader = StaticChunkLoader([chunk])
        model = DummyDiskRegressor()

        def target_with_nan(c):
            values = build_regression_target(c)
            values[1] = np.nan
            return values

        with tempfile.TemporaryDirectory() as tmp_dir:
            pool_dir = Path(tmp_dir) / "pool"
            pipeline = RegressionPipeline(
                model=model,
                feature_specs=build_feature_specs(),
                data_loader=loader,
                target_builder=target_with_nan,
                sample_weight_builder=lambda c: np.ones(c["trades"].height, dtype=np.float32),
            )

            with patch("builtins.print"):
                pipeline.fit(log_i_chunk=None, pool_dir=pool_dir, use_quantized_pool=False)

            rows = np.loadtxt(pool_dir / TRAIN_CSV, delimiter=",")
            self.assertEqual(rows.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
