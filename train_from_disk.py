from __future__ import annotations

"""Train and validate the three final CatBoost rankers from sampled pools."""

import argparse
import gc
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import polars as pl

from liquidation_task_tools.constants import BYBIT_LIQUIDATION_DELAY_US
from liquidation_task_tools.training.artifacts import ARTIFACTS_ROOT, make_run_dir
from liquidation_task_tools.training.disk_dataset import (
    parse_column_description,
    pool_train_data_path,
)
from liquidation_task_tools.training.experiment import (
    HORIZONS_SEC,
    INSTRUMENTS,
    Instrument,
    MIN_TURNOVER_PER_DAY,
    VALIDATION_END,
    VALIDATION_START,
    build_feature_specs,
    feature_names,
    format_utc,
    make_instrument_loader,
    resolve_data_root,
    schema_fingerprint,
    to_utc_ts_sec,
)
from liquidation_task_tools.training.feature_importance import save_feature_importance
from liquidation_task_tools.training.metrics import (
    best_valid_row,
    combine_instrument_sums,
)
from liquidation_task_tools.training.model_pipeline import RegressionPipeline
from liquidation_task_tools.training.models import CatBoostDiskRegressor
from liquidation_task_tools.training.policy import FINAL_POLICY
from liquidation_task_tools.training.postprocess import (
    collect_eligible_predictions,
    fraction_grid,
    ranked_fraction_sums,
)

DEFAULT_EXPERIMENT = "final_v1"
DEFAULT_POOLS_ROOT = Path("artifacts/pools")
DEFAULT_CHUNK_HOURS = 1
DEFAULT_ITERATIONS = 800
DEFAULT_DEPTH = 6
DEFAULT_LEARNING_RATE = 0.035
DEFAULT_L2_LEAF_REG = 10.0
DEFAULT_THREAD_COUNT = 3
DEFAULT_BORDER_COUNT = 64
DEFAULT_MAX_FILTER_FRACTION = 0.99
DEFAULT_FRACTION_STEP = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train from compact disk pools and evaluate worst-first filtering "
            "jointly on BTC+ETH."
        )
    )
    parser.add_argument(
        "--horizon",
        type=int,
        action="append",
        choices=HORIZONS_SEC,
        help="Horizon to train; repeat for several. Default: all.",
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--pools-root", type=Path, default=DEFAULT_POOLS_ROOT)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--chunk-hours", type=int, default=DEFAULT_CHUNK_HOURS)
    parser.add_argument("--validation-start", default=VALIDATION_START)
    parser.add_argument("--validation-end", default=VALIDATION_END)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--l2-leaf-reg", type=float, default=DEFAULT_L2_LEAF_REG)
    parser.add_argument("--thread-count", type=int, default=DEFAULT_THREAD_COUNT)
    parser.add_argument("--border-count", type=int, default=DEFAULT_BORDER_COUNT)
    parser.add_argument(
        "--max-filter-fraction",
        type=float,
        default=DEFAULT_MAX_FILTER_FRACTION,
    )
    parser.add_argument(
        "--fraction-step",
        type=float,
        default=DEFAULT_FRACTION_STEP,
    )
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument(
        "--publish-dir",
        type=Path,
        help=(
            "Publish the validated compact submission bundle here. Requires "
            "all three horizons and validation."
        ),
    )
    return parser.parse_args()


def resolve_horizons(values: list[int] | None) -> list[int]:
    return list(dict.fromkeys(values or HORIZONS_SEC))


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def model_params(args: argparse.Namespace) -> dict:
    return {
        "loss_function": "RMSE",
        "iterations": args.iterations,
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "l2_leaf_reg": args.l2_leaf_reg,
        "random_seed": 42,
        "thread_count": args.thread_count,
        "border_count": args.border_count,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.8,
        "random_strength": 1.0,
        "allow_writing_files": False,
        "verbose": 100,
    }


def validate_pool_schema(pool_dir: Path, horizon_sec: int) -> tuple[dict, list]:
    meta_path = pool_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"pool metadata not found: {meta_path}")
    metadata = json.loads(meta_path.read_text())
    has_weight, names_from_cd = parse_column_description(pool_dir / "train.cd")
    expected_specs = build_feature_specs(horizon_sec)
    expected_names = feature_names(expected_specs)
    if not has_weight:
        raise ValueError(f"pool has no Weight column: {pool_dir}")
    if names_from_cd != expected_names:
        raise ValueError(
            f"pool feature schema differs from live inference for {horizon_sec}s"
        )
    if metadata.get("feature_schema_sha256") != schema_fingerprint(expected_names):
        raise ValueError(f"pool schema fingerprint mismatch: {pool_dir}")
    return metadata, expected_specs


def validate_model(
    *,
    model: CatBoostDiskRegressor,
    target_horizon_sec: int,
    ranker_horizon_sec: int,
    experiment: str,
    data_root: Path,
    validation_start_ts_sec: int,
    validation_end_ts_sec: int,
    chunk_sec: int,
    fractions,
    run_dir: Path,
    instruments: Sequence[Instrument] = INSTRUMENTS,
    output_stem: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    evaluation_days = (
        validation_end_ts_sec - validation_start_ts_sec
    ) / 86_400.0
    sums_by_instrument = {}
    per_instrument_curves: list[pl.DataFrame] = []

    for instrument in instruments:
        print(
            f"\nValidation {instrument.ticker}: "
            f"target={target_horizon_sec}s, ranker={ranker_horizon_sec}s"
        )
        loader = make_instrument_loader(
            data_root,
            instrument,
            chunk_sec,
            validation_start_ts_sec,
            validation_end_ts_sec,
        )
        specs = build_feature_specs(
            ranker_horizon_sec,
            trades_key=instrument.trades_key,
            bbo_key=instrument.bbo_key,
            binance_liq_key=instrument.binance_liquidations_key,
            bybit_liq_key=instrument.bybit_liquidations_key,
        )
        pipeline = RegressionPipeline(
            model=model,
            feature_specs=specs,
            target_builder=None,
            sample_weight_builder=None,
        )

        def progress(chunk_idx: int) -> None:
            if chunk_idx % 24 == 0:
                print(
                    f"  {instrument.name}: day={chunk_idx // 24:02d}",
                    flush=True,
                )

        scores, pnl, weights = collect_eligible_predictions(
            pipeline,
            loader,
            trades_key=instrument.trades_key,
            bbo_key=instrument.bbo_key,
            horizon_sec=target_horizon_sec,
            on_chunk=progress,
        )
        print(f"  eligible rows: {scores.size:,}; ranking...", flush=True)
        instrument_sums = ranked_fraction_sums(scores, pnl, weights, fractions)
        sums_by_instrument[instrument.name] = instrument_sums
        per_instrument_curves.append(
            combine_instrument_sums(
                experiment_name=f"{experiment}:{instrument.name}",
                horizon_sec=target_horizon_sec,
                fractions=fractions,
                evaluation_days=evaluation_days,
                sums_by_instrument={instrument.name: instrument_sums},
            ).with_columns(pl.lit(instrument.ticker).alias("instrument"))
        )
        del scores, pnl, weights
        gc.collect()

    combined = combine_instrument_sums(
        experiment_name=experiment,
        horizon_sec=target_horizon_sec,
        fractions=fractions,
        evaluation_days=evaluation_days,
        sums_by_instrument=sums_by_instrument,
    )
    per_instrument = pl.concat(per_instrument_curves)
    if output_stem is not None:
        combined.write_csv(run_dir / f"{output_stem}_validation.csv")
        per_instrument.write_csv(
            run_dir / f"{output_stem}_validation_by_instrument.csv"
        )
    return combined, per_instrument


def _row_at_fraction(curve: pl.DataFrame, fraction: float) -> dict:
    row = curve.filter(
        (pl.col("filter_fraction") - float(fraction)).abs() < 1e-12
    )
    if row.height != 1:
        raise ValueError(
            f"expected one validation row at filter_fraction={fraction}, "
            f"found {row.height}"
        )
    return row.row(0, named=True)


def _cross_validation_stem(
    experiment: str,
    target_horizon_sec: int,
    instrument_name: str,
    ranker_horizon_sec: int,
) -> str:
    short_name = instrument_name.removesuffix("usdt")
    return (
        f"{experiment}_{target_horizon_sec}s_{short_name}_"
        f"ranker_{ranker_horizon_sec}s"
    )


def evaluate_final_policy(
    *,
    models: dict[int, CatBoostDiskRegressor],
    experiment: str,
    run_dir: Path,
    data_root: Path,
    validation_start_ts_sec: int,
    validation_end_ts_sec: int,
    chunk_sec: int,
    fractions,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Validate the selected instrument-specific policy and persist exact metrics.

    Standard target/ranker pairs reuse the full per-instrument curves.  Any
    cross-horizon pair is evaluated once and checkpointed as its own curve.
    """
    instruments_by_name = {instrument.name: instrument for instrument in INSTRUMENTS}
    standard_curves = {
        horizon_sec: pl.read_csv(
            run_dir
            / f"{experiment}_{horizon_sec}s_validation_by_instrument.csv"
        )
        for horizon_sec in HORIZONS_SEC
    }
    cross_curves: dict[tuple[int, str, int], pl.DataFrame] = {}

    for target_horizon_sec, by_instrument in FINAL_POLICY.items():
        for instrument_name, rule in by_instrument.items():
            if rule.ranker_horizon_sec == target_horizon_sec:
                continue
            key = (
                target_horizon_sec,
                instrument_name,
                rule.ranker_horizon_sec,
            )
            stem = _cross_validation_stem(
                experiment,
                target_horizon_sec,
                instrument_name,
                rule.ranker_horizon_sec,
            )
            curve_path = run_dir / f"{stem}_validation.csv"
            if curve_path.is_file():
                print(f"Reuse completed cross-horizon validation: {curve_path}")
                curve = pl.read_csv(curve_path)
            else:
                curve, _ = validate_model(
                    model=models[rule.ranker_horizon_sec],
                    target_horizon_sec=target_horizon_sec,
                    ranker_horizon_sec=rule.ranker_horizon_sec,
                    experiment=(
                        f"{experiment}:{instrument_name}:"
                        f"target_{target_horizon_sec}s:"
                        f"ranker_{rule.ranker_horizon_sec}s"
                    ),
                    data_root=data_root,
                    validation_start_ts_sec=validation_start_ts_sec,
                    validation_end_ts_sec=validation_end_ts_sec,
                    chunk_sec=chunk_sec,
                    fractions=fractions,
                    run_dir=run_dir,
                    instruments=(instruments_by_name[instrument_name],),
                    output_stem=stem,
                )
            cross_curves[key] = curve

    segment_rows: list[dict] = []
    metric_columns = (
        "score_bps",
        "pnl_all_bps",
        "pnl_kept_bps",
        "pnl_filtered_bps",
        "filtered_turnover_per_day",
        "kept_turnover_per_day",
        "turnover_constraint_met",
    )
    for target_horizon_sec, by_instrument in FINAL_POLICY.items():
        for instrument_name, rule in by_instrument.items():
            instrument = instruments_by_name[instrument_name]
            if rule.ranker_horizon_sec == target_horizon_sec:
                curve = standard_curves[target_horizon_sec].filter(
                    pl.col("instrument") == instrument.ticker
                )
            else:
                curve = cross_curves[
                    (
                        target_horizon_sec,
                        instrument_name,
                        rule.ranker_horizon_sec,
                    )
                ]
            source = _row_at_fraction(curve, rule.filter_fraction)
            record = {
                "target_horizon_sec": target_horizon_sec,
                "instrument": instrument.ticker,
                "instrument_name": instrument_name,
                "ranker_horizon_sec": rule.ranker_horizon_sec,
                "filter_fraction": rule.filter_fraction,
                "keep_fraction": rule.keep_fraction,
            }
            record.update({column: source[column] for column in metric_columns})
            if not 2.0 <= float(record["score_bps"]) <= 3.0:
                raise ValueError(
                    "selected policy left the target range for "
                    f"{instrument_name}/{target_horizon_sec}s: "
                    f"{record['score_bps']} bps"
                )
            if not bool(record["turnover_constraint_met"]):
                raise ValueError(
                    "selected policy violates turnover for "
                    f"{instrument_name}/{target_horizon_sec}s"
                )
            segment_rows.append(record)

    segment_metrics = pl.DataFrame(segment_rows).sort(
        ["target_horizon_sec", "instrument_name"]
    )
    combined_rows: list[dict] = []
    for target_horizon_sec in HORIZONS_SEC:
        rows = [
            row
            for row in segment_rows
            if row["target_horizon_sec"] == target_horizon_sec
        ]
        total_turnover = sum(
            float(row["filtered_turnover_per_day"])
            + float(row["kept_turnover_per_day"])
            for row in rows
        )
        filtered_turnover = sum(
            float(row["filtered_turnover_per_day"]) for row in rows
        )
        kept_turnover = sum(
            float(row["kept_turnover_per_day"]) for row in rows
        )
        pnl_all = sum(
            float(row["pnl_all_bps"])
            * (
                float(row["filtered_turnover_per_day"])
                + float(row["kept_turnover_per_day"])
            )
            for row in rows
        ) / total_turnover
        pnl_kept = sum(
            float(row["pnl_kept_bps"])
            * float(row["kept_turnover_per_day"])
            for row in rows
        ) / kept_turnover
        pnl_filtered = sum(
            float(row["pnl_filtered_bps"])
            * float(row["filtered_turnover_per_day"])
            for row in rows
        ) / filtered_turnover
        combined_rows.append(
            {
                "target_horizon_sec": target_horizon_sec,
                "score_bps": pnl_kept - pnl_all,
                "pnl_all_bps": pnl_all,
                "pnl_kept_bps": pnl_kept,
                "pnl_filtered_bps": pnl_filtered,
                "filtered_turnover_per_day": filtered_turnover,
                "kept_turnover_per_day": kept_turnover,
                "turnover_constraint_met": (
                    kept_turnover >= MIN_TURNOVER_PER_DAY
                ),
            }
        )

    combined_metrics = pl.DataFrame(combined_rows).sort("target_horizon_sec")
    if not combined_metrics["score_bps"].is_between(2.0, 3.0).all():
        raise ValueError("combined selected-policy score is outside 2--3 bps")
    if not combined_metrics["turnover_constraint_met"].all():
        raise ValueError("combined selected policy violates turnover")
    combined_metrics.write_csv(run_dir / "selected_policy_validation.csv")
    segment_metrics.write_csv(
        run_dir / "selected_policy_validation_by_instrument.csv"
    )
    return combined_metrics, segment_metrics


def publish_submission_bundle(
    *,
    bundle_dir: Path,
    run_dir: Path,
    experiment: str,
    horizon_metadata: dict[str, dict],
    combined_metrics: pl.DataFrame,
    segment_metrics: pl.DataFrame,
) -> Path:
    """Publish small, checksummed models and metrics consumed by inference.py."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    used_rankers = sorted(
        {
            rule.ranker_horizon_sec
            for by_instrument in FINAL_POLICY.values()
            for rule in by_instrument.values()
        }
    )
    model_entries: dict[str, dict] = {}
    pool_entries: dict[str, dict] = {}
    for ranker_horizon_sec in used_rankers:
        source = run_dir / f"{experiment}_{ranker_horizon_sec}s.cbm"
        destination = bundle_dir / f"ranker_{ranker_horizon_sec}s.cbm"
        shutil.copy2(source, destination)
        names = feature_names(build_feature_specs(ranker_horizon_sec))
        model_entries[str(ranker_horizon_sec)] = {
            "model_file": destination.name,
            "model_sha256": sha256_file(destination),
            "ranker_horizon_sec": ranker_horizon_sec,
            "feature_names": names,
            "feature_schema_sha256": schema_fingerprint(names),
        }
        pool_metadata = horizon_metadata[str(ranker_horizon_sec)][
            "pool_metadata"
        ]
        pool_metadata_file = (
            bundle_dir / f"pool_metadata_{ranker_horizon_sec}s.json"
        )
        pool_metadata_file.write_text(
            json.dumps(pool_metadata, indent=2, sort_keys=True) + "\n"
        )
        pool_entries[str(ranker_horizon_sec)] = {
            "metadata_file": pool_metadata_file.name,
            "valid_rows_before_sampling": pool_metadata[
                "valid_rows_before_sampling"
            ],
            "sampled_rows": pool_metadata["sampled_rows"],
            "feature_schema_sha256": pool_metadata[
                "feature_schema_sha256"
            ],
        }

    combined_lookup = {
        int(row["target_horizon_sec"]): row
        for row in combined_metrics.to_dicts()
    }
    segment_lookup = {
        (int(row["target_horizon_sec"]), str(row["instrument_name"])): row
        for row in segment_metrics.to_dicts()
    }
    horizon_entries: dict[str, dict] = {}
    for target_horizon_sec, by_instrument in FINAL_POLICY.items():
        instrument_entries = {}
        for instrument_name, rule in by_instrument.items():
            metrics = segment_lookup[(target_horizon_sec, instrument_name)]
            instrument_entries[instrument_name] = {
                "ranker_horizon_sec": rule.ranker_horizon_sec,
                "filter_fraction": rule.filter_fraction,
                "keep_fraction": rule.keep_fraction,
                "validation": {
                    key: metrics[key]
                    for key in (
                        "score_bps",
                        "pnl_all_bps",
                        "pnl_kept_bps",
                        "pnl_filtered_bps",
                        "filtered_turnover_per_day",
                        "kept_turnover_per_day",
                        "turnover_constraint_met",
                    )
                },
            }
        aggregate = combined_lookup[target_horizon_sec]
        horizon_entries[str(target_horizon_sec)] = {
            "instruments": instrument_entries,
            "validation_combined": {
                key: aggregate[key]
                for key in (
                    "score_bps",
                    "pnl_all_bps",
                    "pnl_kept_bps",
                    "pnl_filtered_bps",
                    "filtered_turnover_per_day",
                    "kept_turnover_per_day",
                    "turnover_constraint_met",
                )
            },
        }

    copied_metrics = {
        "selected_policy_validation.csv": run_dir
        / "selected_policy_validation.csv",
        "selected_policy_validation_by_instrument.csv": run_dir
        / "selected_policy_validation_by_instrument.csv",
    }
    for horizon_sec in HORIZONS_SEC:
        copied_metrics[f"feature_importance_{horizon_sec}s.csv"] = (
            run_dir / f"{experiment}_{horizon_sec}s_feature_importance.csv"
        )
        copied_metrics[f"validation_{horizon_sec}s.csv"] = (
            run_dir / f"{experiment}_{horizon_sec}s_validation.csv"
        )
        copied_metrics[f"validation_{horizon_sec}s_by_instrument.csv"] = (
            run_dir
            / f"{experiment}_{horizon_sec}s_validation_by_instrument.csv"
        )
    for target_horizon_sec, by_instrument in FINAL_POLICY.items():
        for instrument_name, rule in by_instrument.items():
            if rule.ranker_horizon_sec == target_horizon_sec:
                continue
            stem = _cross_validation_stem(
                experiment,
                target_horizon_sec,
                instrument_name,
                rule.ranker_horizon_sec,
            )
            destination_name = (
                f"validation_{target_horizon_sec}s_"
                f"{instrument_name}_ranker_{rule.ranker_horizon_sec}s.csv"
            )
            copied_metrics[destination_name] = (
                run_dir / f"{stem}_validation.csv"
            )
    for destination_name, source in copied_metrics.items():
        destination = bundle_dir / destination_name
        if destination_name.startswith("validation_"):
            curve = pl.read_csv(source)
            obsolete_columns = [
                column
                for column in (
                    "weighted_rmse_badness_bps",
                    "weighted_mae_badness_bps",
                )
                if column in curve.columns
            ]
            curve.drop(obsolete_columns).write_csv(destination)
        else:
            shutil.copy2(source, destination)

    manifest = {
        "format_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "source_run_dir": str(run_dir),
        "models": model_entries,
        "horizons": horizon_entries,
        "selection": {
            "method": "worst-first rank within each instrument",
            "objective": (
                "stable 2--3 bps on every public BTC/ETH segment, "
                "not the maximum aggregate validation tail"
            ),
            "turnover_floor_usd_per_day": MIN_TURNOVER_PER_DAY,
        },
        "data_contract": {
            "timestamp_unit": "microseconds since Unix epoch UTC",
            "bybit_liquidation_delay_us": BYBIT_LIQUIDATION_DELAY_US,
            "maker_rebate_bps": 0.5,
            "notional_weight_cap_usd": 100_000.0,
        },
        "training": {
            "window": horizon_metadata[str(HORIZONS_SEC[0])][
                "pool_metadata"
            ]["train_window"],
            "sample_every": horizon_metadata[str(HORIZONS_SEC[0])][
                "pool_metadata"
            ]["sample_every"],
            "model_params": horizon_metadata[str(HORIZONS_SEC[0])][
                "model_params"
            ],
            "pools": pool_entries,
        },
        "validation": {
            "window": horizon_metadata[str(HORIZONS_SEC[0])][
                "validation_window"
            ],
            "combined_metrics_file": "selected_policy_validation.csv",
            "segment_metrics_file": (
                "selected_policy_validation_by_instrument.csv"
            ),
        },
    }
    manifest_path = bundle_dir / "manifest.json"
    partial_path = bundle_dir / "manifest.json.partial"
    partial_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    partial_path.replace(manifest_path)
    return manifest_path


def main() -> None:
    args = parse_args()
    if args.thread_count <= 0 or args.thread_count > 3:
        raise ValueError("thread-count must be between 1 and 3")
    if args.chunk_hours <= 0:
        raise ValueError("chunk-hours must be positive")

    horizons = resolve_horizons(args.horizon)
    if args.publish_dir is not None:
        if set(horizons) != set(HORIZONS_SEC):
            raise ValueError("--publish-dir requires all three horizons")
        if args.skip_validation:
            raise ValueError("--publish-dir cannot be used with --skip-validation")
    run_dir = args.run_dir or make_run_dir(
        ARTIFACTS_ROOT, experiment_name=args.experiment
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = resolve_data_root()
    validation_start = to_utc_ts_sec(args.validation_start)
    validation_end = to_utc_ts_sec(args.validation_end)
    if validation_end <= validation_start:
        raise ValueError("validation-end must be after validation-start")
    fractions = fraction_grid(
        max_filter_fraction=args.max_filter_fraction,
        step=args.fraction_step,
    )
    params = model_params(args)
    print("Run directory:", run_dir)
    print("Horizons:", horizons)
    print("Model params:", params)

    all_curves: list[pl.DataFrame] = []
    horizon_metadata: dict[str, dict] = {}
    trained_models: dict[int, CatBoostDiskRegressor] = {}
    for horizon_sec in horizons:
        pool_dir = args.pools_root / f"{args.experiment}_{horizon_sec}s"
        pool_meta, specs = validate_pool_schema(pool_dir, horizon_sec)
        model_path = run_dir / f"{args.experiment}_{horizon_sec}s.cbm"
        metadata_path = run_dir / f"{args.experiment}_{horizon_sec}s.json"
        if model_path.is_file():
            print(f"\nResume with existing model: {model_path}")
            if metadata_path.is_file():
                previous_metadata = json.loads(metadata_path.read_text())
                previous_params = previous_metadata.get("model_params")
                if previous_params is not None and previous_params != params:
                    raise ValueError(
                        f"existing {horizon_sec}s model parameters differ "
                        "from this invocation"
                    )
            model = CatBoostDiskRegressor.load(model_path)
        else:
            print(f"\n=== Train {args.experiment}/{horizon_sec}s ===")
            print(
                f"Pool: {pool_dir} "
                f"({pool_meta['sampled_rows']:,} sampled rows)"
            )
            model = CatBoostDiskRegressor(**params)
            model.fit_from_pool(
                pool_train_data_path(pool_dir),
                pool_dir / "train.cd",
                reuse_quantized=True,
            )
            model.save_model(model_path)
            print("Checkpointed model:", model_path)
        trained_models[horizon_sec] = model

        fi_csv, fi_plot = save_feature_importance(
            model,
            specs,
            run_dir,
            args.experiment,
            horizon_sec,
        )

        best = None
        if not args.skip_validation:
            validation_path = (
                run_dir / f"{args.experiment}_{horizon_sec}s_validation.csv"
            )
            by_instrument_path = (
                run_dir
                / f"{args.experiment}_{horizon_sec}s_validation_by_instrument.csv"
            )
            if validation_path.is_file() and by_instrument_path.is_file():
                print(f"Reuse completed validation: {validation_path}")
                curve = pl.read_csv(validation_path)
            else:
                curve, _ = validate_model(
                    model=model,
                    target_horizon_sec=horizon_sec,
                    ranker_horizon_sec=horizon_sec,
                    experiment=args.experiment,
                    data_root=data_root,
                    validation_start_ts_sec=validation_start,
                    validation_end_ts_sec=validation_end,
                    chunk_sec=args.chunk_hours * 3600,
                    fractions=fractions,
                    run_dir=run_dir,
                    output_stem=f"{args.experiment}_{horizon_sec}s",
                )
            all_curves.append(curve)
            best = best_valid_row(curve)
            print(f"Best {horizon_sec}s:", best)

        metadata = {
            "format_version": 1,
            "experiment": args.experiment,
            "horizon_sec": horizon_sec,
            "model_path": str(model_path),
            "model_sha256": sha256_file(model_path),
            "pool_dir": str(pool_dir),
            "pool_metadata": pool_meta,
            "feature_names": feature_names(specs),
            "feature_schema_sha256": schema_fingerprint(feature_names(specs)),
            "model_params": params,
            "feature_importance_csv": str(fi_csv),
            "feature_importance_plot": str(fi_plot),
            "validation_window": {
                "start": format_utc(validation_start * 1_000_000),
                "end": format_utc(validation_end * 1_000_000),
            },
            "best_validation_row": best,
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
        horizon_metadata[str(horizon_sec)] = metadata

    if all_curves:
        summary = pl.concat(all_curves).sort(
            ["horizon_sec", "filter_fraction"]
        )
        summary.write_csv(run_dir / "summary.csv")
        best_summary = (
            summary.filter(pl.col("turnover_constraint_met"))
            .sort(["horizon_sec", "score_bps"], descending=[False, True])
            .group_by("horizon_sec", maintain_order=True)
            .first()
        )
        best_summary.write_csv(run_dir / "best_summary.csv")

    selected_combined = None
    selected_segments = None
    if set(horizons) == set(HORIZONS_SEC) and not args.skip_validation:
        selected_combined, selected_segments = evaluate_final_policy(
            models=trained_models,
            experiment=args.experiment,
            run_dir=run_dir,
            data_root=data_root,
            validation_start_ts_sec=validation_start,
            validation_end_ts_sec=validation_end,
            chunk_sec=args.chunk_hours * 3600,
            fractions=fractions,
        )
        print("\nSelected robust policy:")
        print(selected_combined)

    run_metadata = {
        "format_version": 1,
        "experiment": args.experiment,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "horizons": horizon_metadata,
        "selected_policy_validation": (
            selected_combined.to_dicts()
            if selected_combined is not None
            else None
        ),
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n"
    )
    if args.publish_dir is not None:
        manifest_path = publish_submission_bundle(
            bundle_dir=args.publish_dir,
            run_dir=run_dir,
            experiment=args.experiment,
            horizon_metadata=horizon_metadata,
            combined_metrics=selected_combined,
            segment_metrics=selected_segments,
        )
        print("Published submission bundle:", manifest_path)
    print("\nCompleted run:", run_dir)


if __name__ == "__main__":
    main()
