"""Exercise the real chairman receipt reader without production mutations."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import release_cleanup as release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.directory = self.root / "s4" / "plan"
        self.directory.mkdir(parents=True)
        self.patch = patch.object(release, "EVIDENCE_ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.plan = {
            "schema": 1, "cluster_uid": "cluster", "protected_count": 1,
            "delete": [{"namespace": "experiment", "name": "old", "uid": "old",
                        "eligible": True}],
            "files": {},
        }
        self.protected = [{"uid": "running"}]

    def save(self):
        raw = json.dumps(self.protected).encode()
        (self.directory / "protected-pods.json").write_bytes(raw)
        self.plan["files"]["protected-pods.json"] = hashlib.sha256(raw).hexdigest()
        raw = json.dumps(self.plan).encode()
        (self.directory / "plan.json").write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def test_real_reader(self):
        digest = self.save()
        plan, observed = release.reviewed_plan(self.directory, digest)
        self.assertEqual(plan, self.plan)
        self.assertEqual(observed, digest)
        self.assertEqual(len(list(self.directory.iterdir())), 2)

    def test_digest_drift(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "digest changed"):
            release.reviewed_plan(self.directory, "wrong")

    def test_empty_targets(self):
        self.plan["delete"] = []
        digest = self.save()
        with self.assertRaises(ValueError):
            release.reviewed_plan(self.directory, digest)

    def test_retention_protected(self):
        self.plan["delete"][0]["name"] = "gpu-fe-retention-old"
        digest = self.save()
        with self.assertRaisesRegex(ValueError, "retention"):
            release.reviewed_plan(self.directory, digest)

    def test_ineligible_protected(self):
        self.plan["delete"][0]["eligible"] = False
        digest = self.save()
        with self.assertRaises(ValueError):
            release.reviewed_plan(self.directory, digest)

    def test_duplicate_uid(self):
        self.plan["delete"].append(dict(self.plan["delete"][0]))
        digest = self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            release.reviewed_plan(self.directory, digest)

    def test_protection_overlap(self):
        self.protected[0]["uid"] = "old"
        digest = self.save()
        with self.assertRaisesRegex(ValueError, "overlap"):
            release.reviewed_plan(self.directory, digest)

    def test_protection_count_drift(self):
        self.plan["protected_count"] = 2
        digest = self.save()
        with self.assertRaisesRegex(ValueError, "whitelist mismatch"):
            release.reviewed_plan(self.directory, digest)

    def test_archive_drift(self):
        digest = self.save()
        (self.directory / "protected-pods.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "archive drift"):
            release.reviewed_plan(self.directory, digest)

    def test_archive_escape(self):
        self.plan["files"]["../outside"] = "wrong"
        digest = self.save()
        with self.assertRaisesRegex(ValueError, "unsafe"):
            release.reviewed_plan(self.directory, digest)

    def test_archive_symlink_escape(self):
        outside = self.root / "outside"
        outside.write_bytes(b"outside")
        (self.directory / "escape").symlink_to(outside)
        self.plan["files"]["escape"] = hashlib.sha256(b"outside").hexdigest()
        digest = self.save()
        with self.assertRaisesRegex(ValueError, "unsafe"):
            release.reviewed_plan(self.directory, digest)


if __name__ == "__main__":
    unittest.main()
