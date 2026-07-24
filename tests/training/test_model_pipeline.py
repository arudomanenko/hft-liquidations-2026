import unittest

import numpy as np
import polars as pl

from liquidation_task_tools.base import Feature
from liquidation_task_tools.training.model_pipeline import FeatureSpec, RegressionPipeline


class IdentityFeature(Feature):
    def __init__(self) -> None:
        super().__init__("identity")

    def calculate(self, **data):
        trades = data["trades"]
        ts = trades["timestamp"].to_numpy()
        return trades["value"].to_numpy()[:, None], ts, ts

class SumModel:
    def predict(self, X):
        return X.sum(axis=1)


def chunk(values):
    return {
        "trades": pl.DataFrame(
            {
                "timestamp": np.arange(len(values), dtype=np.int64),
                "value": np.asarray(values, dtype=np.float32),
            }
        )
    }


class TestRegressionPipeline(unittest.TestCase):
    def test_training_batch_filters_invalid_targets(self):
        pipeline = RegressionPipeline(
            model=SumModel(),
            feature_specs=[FeatureSpec(IdentityFeature(), {"trades": "trades"})],
            target_builder=lambda _: np.array([1.0, np.nan, 3.0]),
            sample_weight_builder=lambda _: np.ones(3),
        )
        X, y, weights = pipeline.build_training_batch(chunk([1, 2, 3]))
        np.testing.assert_array_equal(X[:, 0], [1, 3])
        np.testing.assert_array_equal(y, [1, 3])
        np.testing.assert_array_equal(weights, [1, 1])

    def test_prediction_uses_the_same_feature_path(self):
        pipeline = RegressionPipeline(
            model=SumModel(),
            feature_specs=[FeatureSpec(IdentityFeature(), {"trades": "trades"})],
            target_builder=None,
            sample_weight_builder=None,
        )
        np.testing.assert_array_equal(
            pipeline.predict_chunk(chunk([2, 4])),
            [2, 4],
        )

if __name__ == "__main__":
    unittest.main()
