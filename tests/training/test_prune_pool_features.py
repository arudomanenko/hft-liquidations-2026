import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from liquidation_task_tools.training.disk_dataset import (
    DEPRECATED_TRAIN_CD,
    DEPRECATED_TRAIN_CSV,
    LEGACY_DEPRECATED_TRAIN_TSV,
    TRAIN_CSV,
    append_training_rows,
    load_feature_importance,
    parse_column_description,
    prune_training_pool,
    select_top_features,
    write_column_description,
)
from liquidation_task_tools.training.experiment import (
    build_feature_specs,
    filter_feature_specs,
    load_pool_feature_specs,
)


class PrunePoolFeaturesTest(unittest.TestCase):
    def test_select_top_features_skips_missing(self) -> None:
        importance = [
            ("missing_a", 10.0),
            ("keep_b", 9.0),
            ("missing_c", 8.0),
            ("keep_d", 7.0),
            ("keep_e", 6.0),
        ]
        selected, skipped = select_top_features(importance, {"keep_b", "keep_d", "keep_e"}, top_n=3)
        self.assertEqual(selected, ["keep_b", "keep_d", "keep_e"])
        self.assertEqual(skipped, ["missing_a", "missing_c"])

    def test_prune_training_pool_renames_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pool_dir = Path(tmp_dir)
            feature_names = ["feat_a", "feat_b", "feat_c"]
            X = np.array(
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                ]
            )
            y = np.array([0.1, 0.2])
            weights = np.array([1.0, 2.0])

            write_column_description(pool_dir / "train.cd", feature_names, has_weight=True)
            with open(pool_dir / TRAIN_CSV, "wb") as handle:
                append_training_rows(handle, X, y, weights)

            (pool_dir / "meta.json").write_text(
                json.dumps({"feature_names": feature_names, "n_rows": 2}) + "\n"
            )

            result = prune_training_pool(pool_dir, ["feat_c", "feat_a"])

            self.assertTrue((pool_dir / DEPRECATED_TRAIN_CSV).exists())
            self.assertTrue((pool_dir / DEPRECATED_TRAIN_CD).exists())
            self.assertEqual(result["n_rows"], 2)

            rows = np.loadtxt(pool_dir / TRAIN_CSV, delimiter=",")
            self.assertEqual(rows.shape, (2, 4))

            has_weight, kept_features = parse_column_description(pool_dir / "train.cd")
            self.assertTrue(has_weight)
            self.assertEqual(kept_features, ["feat_c", "feat_a"])

            meta = json.loads((pool_dir / "meta.json").read_text())
            self.assertEqual(meta["feature_names"], ["feat_c", "feat_a"])
            self.assertEqual(meta["n_features"], 2)
            self.assertIn("train_csv", meta)

    def test_prune_legacy_tsv_pool_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pool_dir = Path(tmp_dir)
            feature_names = ["feat_a", "feat_b"]
            X = np.array([[1.0, 2.0], [3.0, 4.0]])
            y = np.array([0.1, 0.2])
            weights = np.array([1.0, 2.0])

            write_column_description(pool_dir / "train.cd", feature_names, has_weight=True)
            with open(pool_dir / "train.tsv", "wb") as handle:
                append_training_rows(handle, X, y, weights, delimiter="\t")

            prune_training_pool(pool_dir, ["feat_b"])

            self.assertTrue((pool_dir / LEGACY_DEPRECATED_TRAIN_TSV).exists())
            self.assertTrue((pool_dir / TRAIN_CSV).exists())
            rows = np.loadtxt(pool_dir / TRAIN_CSV, delimiter=",")
            self.assertEqual(rows.shape, (2, 3))

    def test_load_feature_importance_sorts_descending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "importance.csv"
            csv_path.write_text(
                "feature_name,importance\n"
                "low,1.0\n"
                "high,9.0\n"
                "mid,5.0\n"
            )
            importance = load_feature_importance(csv_path)
            self.assertEqual([name for name, _ in importance], ["high", "mid", "low"])

    def test_filter_feature_specs_preserves_pool_order(self) -> None:
        specs = build_feature_specs(30)
        selected = filter_feature_specs(
            specs,
            [
                "binance_trade_side_liquidation_strength_30s",
                "trade_side",
                "bybit_liquidation_total_notional_log_30s",
            ],
        )
        self.assertEqual(
            [spec.feature.name for spec in selected],
            [
                "binance_trade_side_liquidation_strength_30s",
                "trade_side",
                "bybit_liquidation_total_notional_log_30s",
            ],
        )

    def test_load_pool_feature_specs_reads_train_cd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pool_dir = Path(tmp_dir)
            feature_names = [
                "trade_side",
                "binance_trade_side_liquidation_strength_30s",
            ]
            write_column_description(pool_dir / "train.cd", feature_names, has_weight=True)

            specs = load_pool_feature_specs(pool_dir, 30)
            self.assertEqual([spec.feature.name for spec in specs], feature_names)


if __name__ == "__main__":
    unittest.main()
