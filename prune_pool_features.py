from __future__ import annotations

import argparse
import json
from pathlib import Path

from liquidation_task_tools.training.disk_dataset import (
    LEGACY_TRAIN_TSV,
    TRAIN_CSV,
    load_feature_importance,
    parse_column_description,
    pool_train_data_path,
    prune_training_pool,
    select_top_features,
)

DEFAULT_POOLS_ROOT = Path("artifacts/pools")
DEFAULT_REGRESSION_ROOT = Path("artifacts/regression")


def resolve_importance_path(regression_root: Path, pool_name: str) -> Path:
    metadata_path = regression_root / f"{pool_name}.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        importance_path = Path(metadata["feature_importance_path"])
        if not importance_path.is_absolute():
            importance_path = Path.cwd() / importance_path
        if importance_path.exists():
            return importance_path

    csv_path = regression_root / f"{pool_name}_feature_importance.csv"
    if csv_path.exists():
        return csv_path

    parquet_path = regression_root / f"{pool_name}_feature_importance.parquet"
    if parquet_path.exists():
        import polars as pl

        csv_path = regression_root / f"{pool_name}_feature_importance.csv"
        pl.read_parquet(parquet_path).write_csv(csv_path)
        return csv_path

    raise FileNotFoundError(
        f"No feature importance file found for pool '{pool_name}' under {regression_root}"
    )


def discover_pool_dirs(pools_root: Path, pool_names: list[str] | None) -> list[Path]:
    if pool_names:
        return [pools_root / name for name in pool_names]

    if not pools_root.exists():
        raise FileNotFoundError(f"Pools directory not found: {pools_root}")

    return sorted(
        path for path in pools_root.iterdir()
        if path.is_dir()
        and (path / "train.cd").exists()
        and ((path / TRAIN_CSV).exists() or (path / LEGACY_TRAIN_TSV).exists())
    )


def prune_pool(
    pool_dir: Path,
    regression_root: Path,
    top_n: int,
    *,
    dry_run: bool,
) -> dict:
    importance_path = resolve_importance_path(regression_root, pool_dir.name)
    importance = load_feature_importance(importance_path)
    _, pool_features = parse_column_description(pool_dir / "train.cd")
    available = set(pool_features)

    selected, skipped = select_top_features(importance, available, top_n)
    if not selected:
        raise ValueError(
            f"No overlap between top feature importance and pool columns for {pool_dir.name}. "
            f"Top importance features: {[name for name, _ in importance[:5]]}. "
            f"Pool features sample: {pool_features[:5]}"
        )

    result = prune_training_pool(pool_dir, selected, dry_run=dry_run)
    result["importance_path"] = str(importance_path)
    result["skipped_top_features"] = skipped[: max(0, top_n - len(selected))]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Keep only the top-N most important features in disk training pools. "
            "Renames the original train.csv/train.cd to train_deprecated.*"
        )
    )
    parser.add_argument(
        "--pools-root",
        type=Path,
        default=DEFAULT_POOLS_ROOT,
        help=f"Directory with pool folders (default: {DEFAULT_POOLS_ROOT})",
    )
    parser.add_argument(
        "--regression-root",
        type=Path,
        default=DEFAULT_REGRESSION_ROOT,
        help=f"Directory with feature importance artifacts (default: {DEFAULT_REGRESSION_ROOT})",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of features to keep by model importance (default: 5)",
    )
    parser.add_argument(
        "--pool",
        action="append",
        dest="pools",
        help="Pool directory name to process (default: all pools under --pools-root)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print selected features without rewriting pool files",
    )
    args = parser.parse_args()

    if args.top_n < 1:
        raise SystemExit("--top-n must be >= 1")

    pool_dirs = discover_pool_dirs(args.pools_root, args.pools)
    if not pool_dirs:
        raise SystemExit(f"No pools found under {args.pools_root}")

    for pool_dir in pool_dirs:
        print(f"\n=== {pool_dir.name} ===")
        result = prune_pool(pool_dir, args.regression_root, args.top_n, dry_run=args.dry_run)
        print("Importance:", result["importance_path"])
        print(
            f"Features: {result['n_features_before']} -> {result['n_features_after']}"
        )
        print("Selected:", ", ".join(result["selected_features"]))
        skipped = result.get("skipped_top_features") or []
        if skipped:
            print(
                "Warning: top-ranked features missing from pool and skipped:",
                ", ".join(skipped[:10]),
            )
        if args.dry_run:
            print("Dry run: no files were changed")
        else:
            print("Deprecated:", result.get("deprecated_train_csv", result.get("deprecated_tsv")))
            print("Rows:", result["n_rows"])


if __name__ == "__main__":
    main()
