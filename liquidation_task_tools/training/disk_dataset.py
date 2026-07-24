from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np

TRAIN_CSV = "train.csv"
TRAIN_CD = "train.cd"


def pool_train_data_path(pool_dir: Path) -> Path:
    path = Path(pool_dir) / TRAIN_CSV
    if not path.is_file():
        raise FileNotFoundError(f"pool data not found: {path}")
    return path


def parse_column_description(path: Path) -> tuple[bool, list[str]]:
    has_weight = False
    features: list[str] = []
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0] == "1" and parts[1] == "Weight":
            has_weight = True
        if len(parts) >= 3 and parts[1] == "Num":
            features.append(parts[2])
    return has_weight, features


def write_column_description(
    path: Path,
    feature_names: Sequence[str],
    *,
    has_weight: bool = True,
) -> None:
    lines = ["0\tLabel"]
    if has_weight:
        lines.append("1\tWeight")
    offset = 2 if has_weight else 1
    lines.extend(
        f"{column}\tNum\t{name}"
        for column, name in enumerate(feature_names, start=offset)
    )
    path.write_text("\n".join(lines) + "\n")


def append_training_rows(
    file_handle: BinaryIO,
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
) -> int:
    if X.shape[0] != y.size or y.size != sample_weight.size:
        raise ValueError("X, y, and sample_weight must have equal row counts")
    if y.size == 0:
        return 0
    block = np.column_stack((y, sample_weight, X))
    np.savetxt(file_handle, block, delimiter=",", fmt="%.9g")
    return int(y.size)


class PoolWriter:
    """Append-only writer that leaves a completed pool only after clean close."""

    def __init__(self, pool_dir: Path, feature_names: Sequence[str]) -> None:
        self.pool_dir = Path(pool_dir)
        self.feature_names = list(feature_names)
        self.data_path = self.pool_dir / TRAIN_CSV
        self.cd_path = self.pool_dir / TRAIN_CD
        self.partial_path = self.pool_dir / f"{TRAIN_CSV}.partial"
        self._handle: BinaryIO | None = None
        self.n_rows = 0

    def __enter__(self) -> "PoolWriter":
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        if self.data_path.exists():
            raise FileExistsError(
                f"refusing to overwrite completed pool: {self.data_path}"
            )
        if self.partial_path.exists() or self.cd_path.exists():
            raise FileExistsError(
                f"refusing to overwrite incomplete pool: {self.pool_dir}"
            )
        write_column_description(self.cd_path, self.feature_names, has_weight=True)
        self._handle = self.partial_path.open("wb")
        return self

    def append(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
    ) -> None:
        if self._handle is None:
            raise RuntimeError("PoolWriter is not open")
        self.n_rows += append_training_rows(self._handle, X, y, sample_weight)

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if exc_type is None:
            self.partial_path.replace(self.data_path)
