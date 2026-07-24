import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

import inference
from liquidation_task_tools.training.experiment import HORIZONS_SEC


class SideScoreModel:
    def predict(self, X):
        # Feature 1 is trade_side in the final schema.
        return X[:, 1]


class OppositeSideScoreModel:
    def predict(self, X):
        return -X[:, 1]


def trades():
    return pl.DataFrame(
        {
            "timestamp": [3_000_000, 1_000_000, 2_000_000, 4_000_000],
            "ticker": ["perp:btcusdt"] * 4,
            "side": ["buy", "sell", "buy", "sell"],
            "price": [100.0] * 4,
            "amount": [10_000.0] * 4,
        }
    )


def bbo():
    return pl.DataFrame(
        {
            "timestamp": [0, 1_000_000, 2_000_000, 3_000_000, 4_000_000],
            "ticker": ["perp:btcusdt"] * 5,
            "bid_price": [99.0] * 5,
            "bid_amount": [1.0] * 5,
            "ask_price": [101.0] * 5,
            "ask_amount": [1.0] * 5,
        }
    )


def empty_liquidations(ticker):
    return pl.DataFrame(
        schema={
            "timestamp": pl.Int64,
            "ticker": pl.String,
            "side": pl.String,
            "price": pl.Float64,
            "amount": pl.Float64,
        }
    ).with_columns(pl.lit(ticker).cast(pl.String).alias("ticker")).head(0)


class TestInference(unittest.TestCase):
    def test_masks_are_binary_and_aligned_to_original_trade_order(self):
        entries = {
            h: {
                "instruments": {
                    "btcusdt": {
                        "keep_fraction": 0.5,
                        "ranker_horizon_sec": h,
                    }
                }
            }
            for h in HORIZONS_SEC
        }
        models = {h: SideScoreModel() for h in HORIZONS_SEC}
        with (
            patch("inference._load_bundle", return_value=(entries, models)),
            patch("inference.MIN_TURNOVER_PER_DAY", 0.0),
        ):
            masks = inference.liquidation_filter(
                trades(),
                bbo(),
                empty_liquidations("perp:btcusdt"),
                empty_liquidations("btcusdt"),
                bundle_dir="/unused",
            )
        for horizon_sec in HORIZONS_SEC:
            self.assertEqual(masks[horizon_sec].dtype, np.int8)
            np.testing.assert_array_equal(masks[horizon_sec], [1, 0, 1, 0])

    def test_target_can_route_to_a_cross_horizon_ranker(self):
        entries = {
            30: {
                "instruments": {
                    "btcusdt": {
                        "keep_fraction": 0.5,
                        "ranker_horizon_sec": 30,
                    }
                }
            },
            120: {
                "instruments": {
                    "btcusdt": {
                        "keep_fraction": 0.5,
                        "ranker_horizon_sec": 120,
                    }
                }
            },
            300: {
                "instruments": {
                    "btcusdt": {
                        "keep_fraction": 0.5,
                        "ranker_horizon_sec": 30,
                    }
                }
            },
        }
        models = {
            30: SideScoreModel(),
            120: OppositeSideScoreModel(),
            300: OppositeSideScoreModel(),
        }
        with (
            patch("inference._load_bundle", return_value=(entries, models)),
            patch("inference.MIN_TURNOVER_PER_DAY", 0.0),
        ):
            masks = inference.liquidation_filter(
                trades(),
                bbo(),
                empty_liquidations("perp:btcusdt"),
                empty_liquidations("btcusdt"),
                bundle_dir="/unused",
            )

        np.testing.assert_array_equal(masks[30], [1, 0, 1, 0])
        np.testing.assert_array_equal(masks[120], [0, 1, 0, 1])
        np.testing.assert_array_equal(masks[300], masks[30])


if __name__ == "__main__":
    unittest.main()
