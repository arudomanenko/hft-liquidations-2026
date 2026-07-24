from __future__ import annotations

"""Build compact, deterministic, disk-backed training pools."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from liquidation_task_tools.training.disk_dataset import PoolWriter
from liquidation_task_tools.training.experiment import (
    HORIZONS_SEC,
    INSTRUMENTS,
    TRAIN_END,
    TRAIN_START,
    build_feature_specs,
    build_regression_target_builder,
    build_sample_weights,
    feature_names,
    format_utc,
    make_instrument_loader,
    resolve_data_root,
    schema_fingerprint,
    to_utc_ts_sec,
)
from liquidation_task_tools.training.model_pipeline import RegressionPipeline

DEFAULT_EXPERIMENT = "final_lite_v2"
DEFAULT_POOLS_ROOT = Path("artifacts/pools")
DEFAULT_CHUNK_HOURS = 1
DEFAULT_SAMPLE_EVERY = 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize sampled BTC+ETH CatBoost pools. Completed pools are "
            "never overwritten; rerun a missing --horizon to resume."
        )
    )
    parser.add_argument(
        "--horizon",
        type=int,
        action="append",
        choices=HORIZONS_SEC,
        help="Horizon to build; repeat for several. Default: all.",
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--pools-root", type=Path, default=DEFAULT_POOLS_ROOT)
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY)
    parser.add_argument("--chunk-hours", type=int, default=DEFAULT_CHUNK_HOURS)
    parser.add_argument("--train-start", default=TRAIN_START)
    parser.add_argument("--train-end", default=TRAIN_END)
    return parser.parse_args()


def resolve_horizons(values: list[int] | None) -> list[int]:
    return list(dict.fromkeys(values or HORIZONS_SEC))


def materialize_horizon(
    *,
    horizon_sec: int,
    experiment: str,
    pools_root: Path,
    sample_every: int,
    chunk_sec: int,
    train_start_ts_sec: int,
    train_end_ts_sec: int,
    data_root: Path,
) -> Path:
    if sample_every <= 0:
        raise ValueError("sample_every must be positive")
    pool_dir = pools_root / f"{experiment}_{horizon_sec}s"
    meta_path = pool_dir / "meta.json"
    reference_specs = build_feature_specs(horizon_sec)
    names = feature_names(reference_specs)
    if meta_path.is_file() and (pool_dir / "train.csv").is_file():
        existing = json.loads(meta_path.read_text())
        expected = {
            "experiment": experiment,
            "horizon_sec": horizon_sec,
            "sample_every": sample_every,
            "chunk_sec": chunk_sec,
            "feature_schema_sha256": schema_fingerprint(names),
            "train_window": {
                "start": format_utc(train_start_ts_sec * 1_000_000),
                "end": format_utc(train_end_ts_sec * 1_000_000),
            },
        }
        mismatched = [
            key for key, value in expected.items() if existing.get(key) != value
        ]
        if mismatched:
            raise ValueError(
                f"completed pool configuration differs for {pool_dir}: "
                + ", ".join(mismatched)
            )
        print(f"Skip completed pool: {pool_dir}")
        return pool_dir
    if pool_dir.exists() and any(pool_dir.iterdir()):
        raise FileExistsError(
            f"incomplete/non-empty pool exists: {pool_dir}; inspect it before retrying"
        )

    per_instrument: dict[str, dict[str, int]] = {}
    total_valid_rows = 0

    print(f"\n=== Build {experiment}/{horizon_sec}s ===")
    print("Instruments:", ", ".join(i.ticker for i in INSTRUMENTS))
    print(f"Sampling: one of every {sample_every} valid rows")
    print("Pool:", pool_dir)

    with PoolWriter(pool_dir, names) as writer:
        for instrument in INSTRUMENTS:
            loader = make_instrument_loader(
                data_root,
                instrument,
                chunk_sec,
                train_start_ts_sec,
                train_end_ts_sec,
            )
            specs = build_feature_specs(
                horizon_sec,
                trades_key=instrument.trades_key,
                bbo_key=instrument.bbo_key,
                binance_liq_key=instrument.binance_liquidations_key,
                bybit_liq_key=instrument.bybit_liquidations_key,
            )
            if feature_names(specs) != names:
                raise ValueError("instrument feature schemas differ")
            target_builder = build_regression_target_builder(
                horizon_sec,
                trades_key=instrument.trades_key,
                bbo_key=instrument.bbo_key,
            )
            pipeline = RegressionPipeline(
                model=None,
                feature_specs=specs,
                target_builder=None,
                sample_weight_builder=None,
            )

            valid_offset = 0
            sampled_before = writer.n_rows
            raw_rows = 0
            loader.reset()
            try:
                for chunk_idx, chunk in enumerate(loader, start=1):
                    trades = chunk[instrument.trades_key]
                    raw_rows += trades.height
                    y = np.asarray(target_builder(chunk), dtype=np.float32)
                    weights = build_sample_weights(
                        chunk,
                        trades_key=instrument.trades_key,
                    )
                    valid_positions = np.flatnonzero(
                        np.isfinite(y) & np.isfinite(weights) & (weights > 0)
                    )
                    sample_start = (-valid_offset) % sample_every
                    sampled_positions = valid_positions[
                        sample_start::sample_every
                    ]
                    valid_offset += valid_positions.size
                    if sampled_positions.size:
                        sampled_chunk = dict(chunk)
                        sampled_chunk[instrument.trades_key] = trades[
                            sampled_positions
                        ]
                        X = pipeline.compute_feature_matrix(sampled_chunk)
                        writer.append(
                            X,
                            y[sampled_positions],
                            weights[sampled_positions],
                        )
                    if chunk_idx % 24 == 0:
                        day = chunk_idx // 24
                        print(
                            f"{instrument.name}/{horizon_sec}s: day={day:02d} "
                            f"sampled={writer.n_rows - sampled_before:,}",
                            flush=True,
                        )
            finally:
                loader.reset()

            per_instrument[instrument.name] = {
                "raw_rows": raw_rows,
                "valid_rows": valid_offset,
                "sampled_rows": writer.n_rows - sampled_before,
            }
            total_valid_rows += valid_offset

    metadata = {
        "format_version": 1,
        "experiment": experiment,
        "horizon_sec": horizon_sec,
        "pool_dir": str(pool_dir),
        "train_csv": str(pool_dir / "train.csv"),
        "train_cd": str(pool_dir / "train.cd"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_names": names,
        "feature_schema_sha256": schema_fingerprint(names),
        "n_features": len(names),
        "sample_every": sample_every,
        "valid_rows_before_sampling": total_valid_rows,
        "sampled_rows": sum(x["sampled_rows"] for x in per_instrument.values()),
        "instruments": per_instrument,
        "train_window": {
            "start": format_utc(train_start_ts_sec * 1_000_000),
            "end": format_utc(train_end_ts_sec * 1_000_000),
        },
        "bybit_latency_ms": 200,
        "chunk_sec": chunk_sec,
    }
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(
        f"Done {horizon_sec}s: sampled_rows={metadata['sampled_rows']:,}, "
        f"features={len(names)}"
    )
    return pool_dir


def main() -> None:
    args = parse_args()
    data_root = resolve_data_root()
    args.pools_root.mkdir(parents=True, exist_ok=True)
    start = to_utc_ts_sec(args.train_start)
    end = to_utc_ts_sec(args.train_end)
    if end <= start:
        raise ValueError("train-end must be after train-start")
    if args.chunk_hours <= 0:
        raise ValueError("chunk-hours must be positive")

    for horizon_sec in resolve_horizons(args.horizon):
        materialize_horizon(
            horizon_sec=horizon_sec,
            experiment=args.experiment,
            pools_root=args.pools_root,
            sample_every=args.sample_every,
            chunk_sec=args.chunk_hours * 3600,
            train_start_ts_sec=start,
            train_end_ts_sec=end,
            data_root=data_root,
        )


if __name__ == "__main__":
    main()
