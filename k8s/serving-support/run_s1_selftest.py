#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_s1_selftest.py -- run the archived S1 executor unit tests with an isolated evidence ROOT.

The archived tests are the reviewed ones (k8s/serving/test_serving_repair.py). They use
TemporaryDirectory(dir=serving_repair.ROOT); serving_repair.ROOT is hard-coded to the S1
evidence root. This harness only redirects ROOT to a NEW subdirectory of that root
(selftest-<utcstamp>) so the run leaves its own evidence and touches nothing else. Test
code and criteria are unchanged (CPU + fake API; no cluster mutation).

Run as infra:
  sudo -n -u infra python3 -B k8s/serving-support/run_s1_selftest.py [--executor-dir k8s/serving]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import io
import os
import pathlib
import pwd
import sys
import unittest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--executor-dir", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[1] / "serving")
    args = ap.parse_args()
    if os.getuid() != pwd.getpwnam("infra").pw_uid:
        print("SERVING_SELFTEST verdict=INVALID reason=must_run_as_infra")
        return 2
    executor = args.executor_dir.resolve()
    if not (executor / "serving_repair.py").is_file():
        print(f"SERVING_SELFTEST verdict=INVALID reason=executor_dir_missing {executor}")
        return 2
    sys.path.insert(0, str(executor))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    repair = importlib.import_module("serving_repair")
    default_root = pathlib.Path(repair.ROOT)
    new_root = default_root / ("selftest-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if new_root.exists():
        print(f"SERVING_SELFTEST verdict=INVALID reason=selftest_root_exists {new_root}")
        return 2
    new_root.mkdir(parents=True, mode=0o755)
    repair.ROOT = new_root
    tests = importlib.import_module("test_serving_repair")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(tests.ServingTests)
    buffer = io.StringIO()
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    text = buffer.getvalue()
    (new_root / "unittest.log").write_text(text)
    verdict = "PASS" if result.wasSuccessful() else "FAIL"
    print("SERVING_SELFTEST verdict={} captured_at={} tests={} failures={} errors={} skipped={} evidence_root={}".format(
        verdict, repair.now(), result.testsRun, len(result.failures), len(result.errors),
        len(result.skipped), new_root))
    if result.wasSuccessful():
        print("SELFTEST_SCOPE CPU+fake API unit tests of the archived executor; live cluster NOT exercised")
    else:
        for case, detail in (result.failures + result.errors)[:3]:
            print("SELFTEST_FAIL case={} detail_tail={}".format(case, detail.strip().splitlines()[-1][:200]))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
