from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

ARTIFACTS_ROOT = Path("artifacts/regression")


def make_run_dir(
    base: Path = ARTIFACTS_ROOT,
    *,
    experiment_name: str | None = None,
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    dir_name = f"{experiment_name}_{stamp}" if experiment_name else stamp
    run_dir = base / dir_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
