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


def resolve_latest_run_dir(base: Path = ARTIFACTS_ROOT) -> Path:
    if not base.exists():
        raise FileNotFoundError(f"Artifacts directory not found: {base}")

    run_dirs = [path for path in base.iterdir() if path.is_dir()]
    if not run_dirs:
        raise FileNotFoundError(f"No experiment runs found in {base}")

    return max(run_dirs, key=lambda path: path.name)
