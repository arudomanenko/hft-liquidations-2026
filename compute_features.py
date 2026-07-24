from __future__ import annotations

"""
Materialize the curated 12-feature pool for horizons 30s / 120s / 300s.

The pool is liquidation-cascade centered, with three BBO microstructure signals
for immediate book pressure.
"""

import json
import argparse
from pathlib import Path

from liquidation_task_tools.training.experiment import (
    HORIZONS_SEC,
    TimeProgressBar,
    build_feature_specs,
    build_regression_target_builder,
    build_sample_weights,
    format_utc,
    make_datafiles,
    make_loader,
    resolve_data_root,
    to_utc_ts_sec,
)
from liquidation_task_tools.training.model_pipeline import RegressionPipeline

TRAIN_UNTIL = "2026-02-01"
TRAIN_DAYS = 62
TRAIN_CHUNK_HOURS = 1
EXPERIMENT = "core"
POOLS_ROOT = Path("artifacts/pools")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize feature pools for selected horizons."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        action="append",
        choices=list(HORIZONS_SEC),
        metavar="SEC",
        help=(
            "Materialize only selected horizon(s) in seconds. "
            f"Can be repeated. Default: all ({', '.join(map(str, HORIZONS_SEC))})."
        ),
    )
    return parser.parse_args()


def resolve_horizons(horizons: list[int] | None) -> list[int]:
    if not horizons:
        return list(HORIZONS_SEC)
    return list(dict.fromkeys(horizons))


def materialize_horizon(
    horizon_sec: int,
    datafiles,
    train_from_ts_sec: int,
    train_until_ts_sec: int,
    train_chunk_sec: int,
) -> Path:
    loader = make_loader(datafiles, train_chunk_sec, train_from_ts_sec, train_until_ts_sec)
    feature_specs = build_feature_specs(horizon_sec)
    pool_dir = POOLS_ROOT / f"{EXPERIMENT}_{horizon_sec}s"

    pipeline = RegressionPipeline(
        model=object(),
        feature_specs=feature_specs,
        data_loader=loader,
        target_builder=build_regression_target_builder(horizon_sec),
        sample_weight_builder=build_sample_weights,
    )

    print(f"\n=== Materialize {EXPERIMENT}/{horizon_sec}s ===")
    print("Window:", format_utc(loader.data_start_ts), "->", format_utc(loader.data_end_ts))
    print("Pool:", pool_dir)

    progress = TimeProgressBar(
        label=f"Features {EXPERIMENT}/{horizon_sec}s",
        start_ts_us=loader.data_start_ts,
        end_ts_us=loader.data_end_ts,
        chunk_sec=train_chunk_sec,
    )
    progress.start()
    try:
        tsv_path, cd_path, n_chunks, n_rows = pipeline.materialize_pool(
            pool_dir, log_i_chunk=None, on_chunk=progress.update
        )
    finally:
        progress.finish()

    meta = {
        "experiment": EXPERIMENT,
        "horizon_sec": horizon_sec,
        "pool_dir": str(pool_dir),
        "train_csv": str(tsv_path),
        "train_cd": str(cd_path),
        "n_chunks": n_chunks,
        "n_rows": n_rows,
        "feature_names": [spec.feature.name for spec in feature_specs],
        "train_window": {
            "start": format_utc(loader.data_start_ts),
            "end": format_utc(loader.data_end_ts),
        },
    }
    (pool_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done: chunks={n_chunks} rows={n_rows}")
    return pool_dir


def main() -> None:
    args = parse_args()
    horizons_sec = resolve_horizons(args.horizon)

    train_until_ts_sec = to_utc_ts_sec(TRAIN_UNTIL)
    train_from_ts_sec = train_until_ts_sec - TRAIN_DAYS * 24 * 60 * 60
    train_chunk_sec = TRAIN_CHUNK_HOURS * 60 * 60
    datafiles = make_datafiles(resolve_data_root())
    POOLS_ROOT.mkdir(parents=True, exist_ok=True)

    for horizon_sec in horizons_sec:
        materialize_horizon(
            horizon_sec, datafiles, train_from_ts_sec, train_until_ts_sec, train_chunk_sec
        )


if __name__ == "__main__":
    main()
