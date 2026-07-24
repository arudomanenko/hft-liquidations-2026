import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from liquidation_task_tools.training.artifacts import make_run_dir, resolve_latest_run_dir


class TestArtifacts(unittest.TestCase):
    def test_make_run_dir_includes_experiment_and_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            with patch(
                "liquidation_task_tools.training.artifacts.datetime",
                wraps=datetime,
            ) as mock_datetime:
                mock_datetime.now.return_value = datetime(2026, 6, 27, 15, 30, 45, tzinfo=timezone.utc)
                run_dir = make_run_dir(base, experiment_name="core")

            self.assertEqual(run_dir.parent, base)
            self.assertEqual(run_dir.name, "core_2026-06-27_15-30-45")
            self.assertTrue(run_dir.is_dir())

    def test_resolve_latest_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            older = base / "core_2026-06-27_10-00-00"
            newer = base / "core_2026-06-27_15-00-00"
            older.mkdir()
            newer.mkdir()

            self.assertEqual(resolve_latest_run_dir(base), newer)
