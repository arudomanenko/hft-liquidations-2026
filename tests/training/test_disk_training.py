import tempfile
import unittest
from pathlib import Path

import numpy as np

from liquidation_task_tools.training.disk_dataset import (
    PoolWriter,
    parse_column_description,
)
from liquidation_task_tools.training.models import CatBoostDiskRegressor
from train_from_disk import (
    DEFAULT_BORDER_COUNT,
    DEFAULT_DEPTH,
    DEFAULT_ITERATIONS,
    DEFAULT_THREAD_COUNT,
    DEFAULT_VALIDATION_SAMPLE_EVERY,
)


class TestDiskTraining(unittest.TestCase):
    def test_training_defaults_are_strictly_lightweight(self):
        self.assertEqual(DEFAULT_ITERATIONS, 64)
        self.assertEqual(DEFAULT_DEPTH, 3)
        self.assertEqual(DEFAULT_THREAD_COUNT, 1)
        self.assertEqual(DEFAULT_BORDER_COUNT, 32)
        self.assertEqual(DEFAULT_VALIDATION_SAMPLE_EVERY, 128)

    def test_pool_writer_is_atomic_and_weighted(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            with PoolWriter(pool_dir, ["x"]) as writer:
                writer.append(
                    np.array([[1.0], [2.0]], dtype=np.float32),
                    np.array([2.0, 4.0], dtype=np.float32),
                    np.array([3.0, 5.0], dtype=np.float32),
                )
                self.assertFalse((pool_dir / "train.csv").exists())
            self.assertTrue((pool_dir / "train.csv").exists())
            has_weight, names = parse_column_description(pool_dir / "train.cd")
            self.assertTrue(has_weight)
            self.assertEqual(names, ["x"])

    def test_pool_writer_preserves_an_incomplete_pool_for_inspection(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir()
            partial = pool_dir / "train.csv.partial"
            partial.write_text("unfinished\n")

            with self.assertRaises(FileExistsError):
                with PoolWriter(pool_dir, ["x"]):
                    pass

            self.assertEqual(partial.read_text(), "unfinished\n")

    def test_catboost_quantized_pool_can_be_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            x = np.linspace(-1, 1, 100, dtype=np.float32)[:, None]
            with PoolWriter(pool_dir, ["x"]) as writer:
                writer.append(x, x[:, 0] ** 2, np.ones(100, dtype=np.float32))
            params = {
                "iterations": 3,
                "depth": 2,
                "thread_count": 1,
                "border_count": 8,
                "allow_writing_files": False,
                "verbose": False,
            }
            first = CatBoostDiskRegressor(**params).fit_from_pool(
                pool_dir / "train.csv", pool_dir / "train.cd"
            )
            self.assertTrue((pool_dir / "train.quantized").exists())
            second = CatBoostDiskRegressor(**params).fit_from_pool(
                pool_dir / "train.csv",
                pool_dir / "train.cd",
                reuse_quantized=True,
            )
            self.assertEqual(first.predict(x).shape, second.predict(x).shape)


if __name__ == "__main__":
    unittest.main()
