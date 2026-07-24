from __future__ import annotations

"""
Train CatBoost regression from disk pools built by compute_features.py.

Uses the same curated liquidation-cascade feature set as inference.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from inference import evaluate
from liquidation_task_tools.training import FeatureSpec, RegressionPipeline, build_model
from liquidation_task_tools.training.artifacts import ARTIFACTS_ROOT, make_run_dir
from liquidation_task_tools.training.feature_importance import save_feature_importance
from liquidation_task_tools.training.disk_dataset import pool_train_data_path
from liquidation_task_tools.training.experiment import (
    HORIZONS_SEC,
    MIN_TURNOVER_PER_DAY,
    build_regression_target_builder,
    load_pool_feature_specs,
    build_sample_weights,
    format_utc,
    make_datafiles,
    make_loader,
    resolve_data_root,
    to_utc_ts_sec,
)

TRAIN_UNTIL = "2026-02-01"
TRAIN_DAYS = 62
VAL_DAYS = 28
VAL_CHUNK_HOURS = 1
MAX_FILTER_FRACTION = 0.50
EXPERIMENT = "core"
MODEL_TYPE = "catboost_disk"
POOLS_ROOT = Path("artifacts/pools")

ITERATIONS = 300
DEPTH = 5
LEARNING_RATE = 0.01
LOSS_FUNCTION = "RMSE"
RANDOM_SEED = 42
THREAD_COUNT = 3
L2_LEAF_REG = None


def build_model_params(args: argparse.Namespace) -> dict:
    params = {
        "loss_function": LOSS_FUNCTION,
        "iterations": args.iterations,
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "random_seed": RANDOM_SEED,
        "allow_writing_files": False,
        "thread_count": args.thread_count,
        "verbose": False,
    }
    if args.l2_leaf_reg is not None:
        params["l2_leaf_reg"] = args.l2_leaf_reg
    return params


def _save_pipeline_artifacts(
    output_dir: Path,
    experiment_name: str,
    horizon_sec: int,
    feature_specs: list[FeatureSpec],
    val_result: pl.DataFrame,
    model_path: Path,
    feature_importance_path: Path,
    feature_importance_plot_path: Path,
    pool_dir: Path,
    train_start_ts_us: int,
    train_end_ts_us: int,
    val_start_ts_us: int,
    val_end_ts_us: int,
    model_params: dict,
) -> tuple[Path, Path]:
    val_results_path = output_dir / f"{experiment_name}_{horizon_sec}s_val.csv"
    metadata_path = output_dir / f"{experiment_name}_{horizon_sec}s.json"

    val_result.write_csv(val_results_path)

    best_row = (
        val_result
        .filter(pl.col("kept_turnover_per_day") >= MIN_TURNOVER_PER_DAY)
        .sort("score_bps", descending=True)
        .head(1)
    )
    best_summary = best_row.to_dicts()[0] if best_row.height > 0 else None

    metadata = {
        "experiment": experiment_name,
        "horizon_sec": horizon_sec,
        "model_type": MODEL_TYPE,
        "model_path": str(model_path),
        "pool_dir": str(pool_dir),
        "val_results_path": str(val_results_path),
        "feature_importance_path": str(feature_importance_path),
        "feature_importance_plot_path": str(feature_importance_plot_path),
        "train_window": {
            "start": format_utc(train_start_ts_us),
            "end": format_utc(train_end_ts_us),
        },
        "validation_window": {
            "start": format_utc(val_start_ts_us),
            "end": format_utc(val_end_ts_us),
        },
        "feature_names": [spec.feature.name for spec in feature_specs],
        "n_features": len(feature_specs),
        "model_params": model_params,
        "best_summary": best_summary,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return val_results_path, metadata_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CatBoost regression models from disk pools."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        action="append",
        choices=list(HORIZONS_SEC),
        metavar="SEC",
        help=(
            "Train only selected horizon(s) in seconds. "
            f"Can be repeated. Default: all ({', '.join(map(str, HORIZONS_SEC))})."
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Reuse an existing run directory instead of creating a new one",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=ITERATIONS,
        help=f"CatBoost iterations (default: {ITERATIONS})",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=DEPTH,
        help=f"CatBoost tree depth (default: {DEPTH})",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
        help=f"CatBoost learning rate (default: {LEARNING_RATE})",
    )
    parser.add_argument(
        "--l2-leaf-reg",
        type=float,
        default=L2_LEAF_REG,
        help="CatBoost L2 leaf regularization (default: CatBoost default)",
    )
    parser.add_argument(
        "--thread-count",
        type=int,
        default=THREAD_COUNT,
        help=f"CatBoost thread count (default: {THREAD_COUNT})",
    )
    return parser.parse_args()


def resolve_horizons(horizons: list[int] | None) -> list[int]:
    if not horizons:
        return list(HORIZONS_SEC)
    return list(dict.fromkeys(horizons))


def resolve_run_dir(run_dir: Path | None) -> Path:
    if run_dir is None:
        return make_run_dir(ARTIFACTS_ROOT, experiment_name=EXPERIMENT)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    args = parse_args()
    horizons_sec = resolve_horizons(args.horizon)
    model_params = build_model_params(args)

    train_until_ts_sec = to_utc_ts_sec(TRAIN_UNTIL)
    train_from_ts_sec = train_until_ts_sec - TRAIN_DAYS * 24 * 60 * 60
    valid_from_ts_sec = train_until_ts_sec
    valid_until_ts_sec = valid_from_ts_sec + VAL_DAYS * 24 * 60 * 60
    val_chunk_sec = VAL_CHUNK_HOURS * 60 * 60

    datafiles = make_datafiles(resolve_data_root())
    run_dir = resolve_run_dir(args.run_dir)
    print(f"Run directory: {run_dir}")
    print("Horizons:", ", ".join(f"{h}s" for h in horizons_sec))

    all_results: list[pl.DataFrame] = []

    for horizon_sec in horizons_sec:
        pool_dir = POOLS_ROOT / f"{EXPERIMENT}_{horizon_sec}s"
        train_loader = make_loader(datafiles, val_chunk_sec, train_from_ts_sec, train_until_ts_sec)
        val_loader = make_loader(datafiles, val_chunk_sec, valid_from_ts_sec, valid_until_ts_sec)
        feature_specs = load_pool_feature_specs(pool_dir, horizon_sec)

        print(f"\n=== Experiment={EXPERIMENT} horizon={horizon_sec}s ===")
        print("Pool:", pool_dir)
        print("Pool features:", len(feature_specs))
        print("Validation:", format_utc(val_loader.data_start_ts), "->", format_utc(val_loader.data_end_ts))

        model = build_model(MODEL_TYPE, "regression", model_params)
        print("Training CatBoost from disk pool...")
        model.fit_from_pool(pool_train_data_path(pool_dir), pool_dir / "train.cd")

        pipeline = RegressionPipeline(
            model=model,
            feature_specs=feature_specs,
            data_loader=val_loader,
            target_builder=build_regression_target_builder(horizon_sec),
            sample_weight_builder=build_sample_weights,
        )
        val_result = evaluate(
            pipeline, val_loader,
            chunk_sec=val_chunk_sec,
            horizon_sec=horizon_sec,
            experiment_name=EXPERIMENT,
            max_filter_fraction=MAX_FILTER_FRACTION,
            progress_label=f"Val {EXPERIMENT}/{horizon_sec}s",
        )
        all_results.append(val_result)

        model_path = run_dir / f"{EXPERIMENT}_{horizon_sec}s.cbm"
        model._model.save_model(str(model_path))

        feature_importance_path, feature_importance_plot_path = save_feature_importance(
            pipeline, feature_specs, run_dir, EXPERIMENT, horizon_sec
        )
        val_results_path, metadata_path = _save_pipeline_artifacts(
            run_dir, EXPERIMENT, horizon_sec, feature_specs, val_result,
            model_path, feature_importance_path, feature_importance_plot_path,
            pool_dir,
            train_loader.data_start_ts, train_loader.data_end_ts,
            val_loader.data_start_ts, val_loader.data_end_ts,
            model_params,
        )

        print(f"\nSaved model to: {model_path}")
        print(f"Saved validation results to: {val_results_path}")
        print(f"Saved feature importance to: {feature_importance_path}")
        print(f"Saved pipeline metadata to: {metadata_path}")

    if all_results:
        summary = (
            pl.concat(all_results)
            .filter(pl.col("kept_turnover_per_day") >= MIN_TURNOVER_PER_DAY)
            .sort(["horizon_sec", "score_bps"], descending=[False, True])
        )
        summary_path = run_dir / "summary.csv"
        summary.write_csv(summary_path)
        print(f"\nSaved summary to: {summary_path} ({summary.height} rows)")

    run_metadata = {
        "experiment": EXPERIMENT,
        "model_type": MODEL_TYPE,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "run_dir": str(run_dir),
        "pools_root": str(POOLS_ROOT),
        "train_until": TRAIN_UNTIL,
        "train_days": TRAIN_DAYS,
        "val_days": VAL_DAYS,
        "horizons_sec": horizons_sec,
        "model_params": model_params,
    }
    (run_dir / "run.json").write_text(json.dumps(run_metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
