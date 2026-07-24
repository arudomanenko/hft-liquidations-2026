from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import BinaryIO, Sequence, TextIO

import numpy as np

POOL_CSV_DELIMITER = ","
TRAIN_CSV = "train.csv"
DEPRECATED_TRAIN_CSV = "train_deprecated.csv"
DEPRECATED_TRAIN_CD = "train_deprecated.cd"
LEGACY_TRAIN_TSV = "train.tsv"
LEGACY_DEPRECATED_TRAIN_TSV = "train_deprecated.tsv"


def pool_data_delimiter(path: Path) -> str:
    return POOL_CSV_DELIMITER if path.suffix.lower() == ".csv" else "\t"


def pool_train_data_path(pool_dir: Path) -> Path:
    pool_dir = Path(pool_dir)
    for name in (TRAIN_CSV, LEGACY_TRAIN_TSV):
        path = pool_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Pool is missing {TRAIN_CSV} (or legacy {LEGACY_TRAIN_TSV}): {pool_dir}"
    )


def parse_column_description(path: Path) -> tuple[bool, list[str]]:
    has_weight = False
    feature_names: list[str] = []
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        if parts[0] == "1" and parts[1] == "Weight":
            has_weight = True
            continue
        if len(parts) >= 3 and parts[1] == "Num":
            feature_names.append(parts[2])
    return has_weight, feature_names


def load_feature_importance(path: Path) -> list[tuple[str, float]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in feature importance file: {path}")
    if "feature_name" not in rows[0] or "importance" not in rows[0]:
        raise ValueError(
            f"{path}: expected columns 'feature_name' and 'importance', got {rows[0].keys()}"
        )
    importance = [(row["feature_name"], float(row["importance"])) for row in rows]
    importance.sort(key=lambda item: item[1], reverse=True)
    return importance


def select_top_features(
    importance: Sequence[tuple[str, float]],
    available_features: set[str],
    top_n: int,
) -> tuple[list[str], list[str]]:
    selected: list[str] = []
    skipped: list[str] = []
    for name, _ in importance:
        if name in available_features:
            selected.append(name)
            if len(selected) >= top_n:
                break
        else:
            skipped.append(name)
    return selected, skipped


def filter_training_data_columns(
    src_path: Path,
    dst_path: Path,
    column_indices: Sequence[int],
    *,
    delimiter: str = POOL_CSV_DELIMITER,
    src_delimiter: str | None = None,
) -> int:
    src_delim = (src_delimiter or delimiter).encode()
    out_delim = delimiter.encode()
    n_rows = 0
    with src_path.open("rb") as src, dst_path.open("wb") as dst:
        for line in src:
            parts = line.rstrip(b"\n").split(src_delim)
            if len(parts) <= max(column_indices):
                raise ValueError(
                    f"{src_path}: row has {len(parts)} columns, "
                    f"but index {max(column_indices)} was requested"
                )
            dst.write(out_delim.join(parts[i] for i in column_indices) + b"\n")
            n_rows += 1
    return n_rows


def write_column_description(
    path: Path,
    feature_names: Sequence[str],
    *,
    has_weight: bool = True,
) -> None:
    lines = ["0\tLabel"]
    if has_weight:
        lines.append("1\tWeight")
    feature_offset = 2 if has_weight else 1
    for idx, name in enumerate(feature_names, start=feature_offset):
        lines.append(f"{idx}\tNum\t{name}")
    path.write_text("\n".join(lines) + "\n")


def append_training_rows(
    file_handle: TextIO | BinaryIO,
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    delimiter: str = POOL_CSV_DELIMITER,
) -> int:
    if y.shape[0] == 0:
        return 0
    if X.shape[0] != y.shape[0] or sample_weight.shape[0] != y.shape[0]:
        raise ValueError("X, y, and sample_weight must have the same number of rows")
    block = np.column_stack(
        [
            y.reshape(-1, 1),
            sample_weight.reshape(-1, 1),
            X,
        ]
    )
    np.savetxt(file_handle, block, delimiter=delimiter, fmt="%.9g")
    return block.shape[0]


def prune_training_pool(
    pool_dir: Path,
    selected_features: Sequence[str],
    *,
    dry_run: bool = False,
) -> dict:
    pool_dir = Path(pool_dir)
    train_data = pool_train_data_path(pool_dir)
    train_cd = pool_dir / "train.cd"
    if train_data.suffix.lower() == ".csv":
        deprecated_data = pool_dir / DEPRECATED_TRAIN_CSV
    else:
        deprecated_data = pool_dir / LEGACY_DEPRECATED_TRAIN_TSV
    deprecated_cd = pool_dir / "train_deprecated.cd"
    meta_path = pool_dir / "meta.json"
    data_delimiter = pool_data_delimiter(train_data)

    if not train_cd.exists():
        raise FileNotFoundError(f"Pool is missing train.cd: {pool_dir}")

    has_weight, pool_features = parse_column_description(train_cd)
    if not has_weight:
        raise ValueError(f"Expected sample weights in column description: {train_cd}")

    feature_to_index = {name: idx for idx, name in enumerate(pool_features)}
    missing = [name for name in selected_features if name not in feature_to_index]
    if missing:
        raise ValueError(
            f"Selected features are missing from {train_cd}: {missing}"
        )

    column_indices = [0, 1] + [feature_to_index[name] + 2 for name in selected_features]
    result = {
        "pool_dir": str(pool_dir),
        "selected_features": list(selected_features),
        "n_features_before": len(pool_features),
        "n_features_after": len(selected_features),
        "column_indices": column_indices,
    }

    if dry_run:
        result["dry_run"] = True
        return result

    if deprecated_data.exists() or deprecated_cd.exists():
        raise FileExistsError(
            f"Deprecated pool files already exist in {pool_dir}; "
            "remove or rename them before pruning again"
        )

    shutil.move(train_data, deprecated_data)
    shutil.move(train_cd, deprecated_cd)

    new_train_data = pool_dir / TRAIN_CSV
    new_train_cd = pool_dir / "train.cd"
    try:
        n_rows = filter_training_data_columns(
            deprecated_data,
            new_train_data,
            column_indices,
            delimiter=POOL_CSV_DELIMITER,
            src_delimiter=pool_data_delimiter(deprecated_data),
        )
        write_column_description(new_train_cd, selected_features, has_weight=True)
    except Exception:
        if new_train_data.exists():
            new_train_data.unlink()
        if new_train_cd.exists():
            new_train_cd.unlink()
        shutil.move(deprecated_data, train_data)
        shutil.move(deprecated_cd, train_cd)
        raise

    result["n_rows"] = n_rows
    result["deprecated_train_csv"] = str(deprecated_data)
    result["deprecated_train_cd"] = str(deprecated_cd)

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["feature_names"] = list(selected_features)
        meta["n_features"] = len(selected_features)
        meta["train_csv"] = str(new_train_data)
        meta["train_cd"] = str(new_train_cd)
        meta["deprecated_train_csv"] = str(deprecated_data)
        meta["deprecated_train_cd"] = str(deprecated_cd)
        meta.pop("train_tsv", None)
        meta.pop("deprecated_train_tsv", None)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        result["meta_path"] = str(meta_path)

    return result
