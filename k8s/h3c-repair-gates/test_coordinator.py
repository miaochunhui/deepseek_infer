"""Negative controls for the read-only repair snapshot writer."""

import importlib.util
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    "coordinator", Path(__file__).with_name("coordinator.py")
)
coordinator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coordinator)


class SnapshotWriterTests(unittest.TestCase):
    def test_null_endpoints_are_an_empty_backend_not_an_error(self):
        self.assertEqual(coordinator.endpoints({"endpoints": None}), [])

    def test_malformed_endpoints_fail_loud(self):
        with self.assertRaises(ValueError):
            coordinator.endpoints({"endpoints": "invalid"})

    def test_missing_endpoints_are_not_an_observed_empty_backend(self):
        with self.assertRaisesRegex(ValueError, "not collected"):
            coordinator.endpoints({})

    def test_root_is_canonical(self):
        self.assertEqual(coordinator.EVIDENCE_ROOT, coordinator.EVIDENCE_ROOT.resolve())

    def test_write_readback(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "snapshot.json"
            coordinator.atomic_write(target, b'{"schema":1}\n')
            self.assertEqual(target.read_bytes(), b'{"schema":1}\n')
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_existing_evidence_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "snapshot.json"
            coordinator.atomic_write(target, b"original")
            with self.assertRaises(FileExistsError):
                coordinator.atomic_write(target, b"replacement")
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual(list(Path(directory).iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
