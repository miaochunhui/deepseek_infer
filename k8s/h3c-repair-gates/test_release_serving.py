"""Test closure checks without cluster reads or recovery mutations."""

import datetime as dt
import subprocess
import unittest
from unittest.mock import patch

import release_serving as release


class ClosureTests(unittest.TestCase):
    def window(self):
        return {
            "at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "verdict": "NO_CLEANUP_IN_FLIGHT",
            "cleanup_window": "CLOSED_BY_CHAIRMAN",
            "cleanup_pids": [],
            "new_apply_allowed": False,
        }

    @patch.object(release.subprocess, "run")
    def test_idle_checks_processes(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, "", "")
        release.cleanup_idle(self.window())
        self.assertEqual(run.call_count, 1)
        self.assertIn("residue", run.call_args.args[0][-1])

    @patch.object(release.subprocess, "run")
    def test_active_process_blocks(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, "123\n", "")
        with self.assertRaisesRegex(ValueError, "process present"):
            release.cleanup_idle(self.window())

    @patch.object(release.subprocess, "run")
    def test_failed_process_query_blocks(self, run):
        run.return_value = subprocess.CompletedProcess([], 2, "", "query failed")
        with self.assertRaises(ValueError):
            release.cleanup_idle(self.window())

    @patch.object(release.subprocess, "run")
    def test_reopened_window_blocks_before_query(self, run):
        value = self.window()
        value["new_apply_allowed"] = True
        with self.assertRaisesRegex(ValueError, "not explicitly closed"):
            release.cleanup_idle(value)
        run.assert_not_called()

    @patch.object(release.subprocess, "run")
    def test_stale_closure_blocks_before_query(self, run):
        value = self.window()
        value["at"] = (dt.datetime.now(dt.timezone.utc)
                       - dt.timedelta(minutes=16)).isoformat()
        with self.assertRaisesRegex(ValueError, "stale"):
            release.cleanup_idle(value)
        run.assert_not_called()

    def test_unzoned_closure_blocks(self):
        value = self.window()
        value["at"] = "2026-10-10T15:00:00"
        with self.assertRaisesRegex(ValueError, "timezone"):
            release.cleanup_idle(value)


if __name__ == "__main__":
    unittest.main()
