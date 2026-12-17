#!/usr/bin/env python3
"""P2-tail isolation verifier (reads only; no NPU; no production writes).

Checks:
  1. Experimental copy exists outside production repo, gate5 lives only in EXP and has pinned sha.
  2. Import resolution under env_exp.sh points deepinfer/deep_cluster/deep_select/_config to EXP
     and deep_ep to the selected fork; no production path is on sys.path/PYTHONPATH.
  3. deepinfer._C resolves through EXP/deepinfer/_so -> EXP/build/... .so.
  4. Optional: production manifest/links unchanged vs prep baseline; cache counts unchanged;
     production ub950-api.service active/ready.
"""
import argparse
import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import time

DEFAULT_EXP_ROOT = "/home/mch/dev/bench-noub/perf-curve-20261215/p2-tail-isolation"
DEFAULT_PROD = "/home/mch/dev/DeepInfer"
DEFAULT_FORK = "/home/mch/dev/bench-noub/DeepEP-Ascend-ub950-capfix-c2b-cap768c-p1b"
DEFAULT_GATE5_SHA = "28234031d8d7c0c3db8a04c8c11b9596c84c375e782d58280f119688cc9c11fe"
DEFAULT_OFFICIAL_SHA = "d7393b48183e880c444aea628da597ffa3e170bec5894c67f8d2036a1c735b10"
GATE5_REL = "examples/experiments_pcie_metrics_gate5.py"
OFFICIAL_REL = "examples/experiments_pcie_metrics.py"

MANIFEST_CMD = r"find . \( -path ./export_only_prof_dir -o -path ./extra-info -o -path ./.git -o -name __pycache__ \) -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --"
LINKS_CMD = r"""find . \( -path ./export_only_prof_dir -o -path ./extra-info -o -path ./.git -o -name __pycache__ \) -prune -o -type l -printf '%p -> %l\n' | LC_ALL=C sort"""

PROBE_CODE = r'''
import importlib.util, json, os, sys
exp = os.path.realpath(os.environ["EXP"])
res = {}
for name in ("deepinfer", "deep_cluster", "deep_select", "deep_ep"):
    try:
        spec = importlib.util.find_spec(name)
        res[name] = os.path.realpath(spec.origin) if (spec and spec.origin) else None
    except Exception as exc:
        res[name] = "ERROR:%s:%s" % (type(exc).__name__, exc)
sys.path.insert(0, os.path.join(exp, "examples"))
try:
    spec = importlib.util.find_spec("_config")
    res["_config"] = os.path.realpath(spec.origin) if (spec and spec.origin) else None
except Exception as exc:
    res["_config"] = "ERROR:%s:%s" % (type(exc).__name__, exc)
res["sys_path_head"] = sys.path[:10]
res["pythonpath"] = os.environ.get("PYTHONPATH", "")
res["python"] = sys.executable
print("IMPORT_PROBE " + json.dumps(res, sort_keys=True))
'''


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_capture(argv, cwd=None, env=None, timeout=180):
    return subprocess.run(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout, check=False,
    )


def is_under(path, root):
    try:
        return os.path.commonpath([os.path.realpath(path), os.path.realpath(root)]) == os.path.realpath(root)
    except ValueError:
        return False


def count_dirs(path):
    if not os.path.isdir(path):
        return 0
    return sum(1 for entry in os.scandir(path) if entry.is_dir(follow_symlinks=False))


def count_files(path):
    if not os.path.isdir(path):
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                if stat.S_ISREG(os.lstat(os.path.join(root, name)).st_mode):
                    total += 1
            except OSError:
                pass
    return total


def cache_counts():
    return {
        "dj_cache_dirs": count_dirs("/home/mch/.dj/cache"),
        "dj_tmp_dirs": count_dirs("/home/mch/.dj/tmp"),
        "tilelang_files": count_files("/home/mch/.tilelang"),
        "warm_deep_gemm_dirs": count_dirs("/home/mch/dev/jit-warmup-v1/deep_gemm/cache"),
        "warm_tilelang_files": count_files("/home/mch/dev/jit-warmup-v1/tilelang"),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", default=DEFAULT_EXP_ROOT)
    ap.add_argument("--exp-label", default="p2-tail")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--prod", default=DEFAULT_PROD)
    ap.add_argument("--fork", default=DEFAULT_FORK)
    ap.add_argument("--env-script", default=os.path.join(here, "env_exp.sh"))
    ap.add_argument("--meta", default=None)
    ap.add_argument("--gate5-sha", default=DEFAULT_GATE5_SHA)
    ap.add_argument("--official-sha", default=DEFAULT_OFFICIAL_SHA)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--check-service", action="store_true")
    ap.add_argument("--require-service-active", action="store_true")
    ap.add_argument("--check-caches", action="store_true")
    ap.add_argument("--skip-prod-manifest", action="store_true")
    ap.add_argument("--expect-shape-guard", choices=("0", "1"), default=None)
    args = ap.parse_args()

    errors = []
    warnings = []
    result = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "args": vars(args)}
    exp = os.path.realpath(args.exp or os.path.join(args.exp_root, "DeepInfer-exp-" + args.exp_label))
    prod = os.path.realpath(args.prod)
    fork = os.path.realpath(args.fork)
    meta = os.path.realpath(args.meta) if args.meta else None
    out_dir = os.path.join(meta, "verify-out") if meta else "/tmp/p2-tail-isolation-verify-out"

    def fail(msg):
        errors.append(msg)

    result["exp"] = exp
    result["prod"] = prod
    result["fork"] = fork

    if not os.path.isdir(exp):
        fail("EXP missing: " + exp)
    if not os.path.isdir(prod):
        fail("PROD missing: " + prod)
    if not os.path.isdir(fork):
        fail("FORK missing: " + fork)
    if is_under(exp, prod):
        fail("EXP must not be under production repo: " + exp)
    if args.exp_root and not is_under(exp, args.exp_root):
        fail("EXP must be under EXP_ROOT (%s): %s" % (args.exp_root, exp))
    if os.path.exists(os.path.join(prod, GATE5_REL)):
        fail("gate5 file must not exist in production repo: " + os.path.join(prod, GATE5_REL))

    # Gate5 harness identity and syntax.
    gate5 = os.path.join(exp, GATE5_REL)
    gate5_sha = None
    if not os.path.isfile(gate5):
        fail("gate5 missing in EXP: " + gate5)
    else:
        gate5_sha = sha256_file(gate5)
        if gate5_sha != args.gate5_sha:
            fail("gate5 sha mismatch got=%s expect=%s" % (gate5_sha, args.gate5_sha))
        try:
            with open(gate5, "r", encoding="utf-8") as fh:
                compile(fh.read(), gate5, "exec")
        except Exception as exc:
            fail("gate5 syntax/compile error: %r" % (exc,))
    result["gate5_path"] = gate5
    result["gate5_sha256"] = gate5_sha

    # Official metrics script should still match pinned production official version.
    for label, root in (("exp", exp), ("prod", prod)):
        p = os.path.join(root, OFFICIAL_REL)
        if not os.path.isfile(p):
            fail("%s official metrics missing: %s" % (label, p))
        else:
            got = sha256_file(p)
            result[label + "_official_sha256"] = got
            if got != args.official_sha:
                fail("%s official metrics sha mismatch got=%s expect=%s" % (label, got, args.official_sha))

    # _config.py REPO_ROOT logic must exist in EXP copy.
    cfg_path = os.path.join(exp, "examples/_config.py")
    if not os.path.isfile(cfg_path):
        fail("_config.py missing in EXP: " + cfg_path)
    else:
        cfg_text = open(cfg_path, "r", encoding="utf-8").read()
        if "REPO_ROOT = Path(__file__).resolve().parent.parent" not in cfg_text:
            fail("_config.py REPO_ROOT anchor not found")
        if "sys.path.insert(0, str(REPO_ROOT))" not in cfg_text:
            fail("_config.py sys.path.insert anchor not found")

    # _C extension symlink must stay inside EXP/build.
    so_candidates = []
    so_dir = os.path.join(exp, "deepinfer/_so/ascend-x86_64")
    if os.path.isdir(so_dir):
        for name in sorted(os.listdir(so_dir)):
            if name.startswith("_C") and name.endswith(".so"):
                so_candidates.append(os.path.join(so_dir, name))
    if not so_candidates:
        fail("deepinfer _C .so symlink missing under " + so_dir)
    else:
        so_link = so_candidates[0]
        so_real = os.path.realpath(so_link)
        result["so_link"] = so_link
        result["so_realpath"] = so_real
        if not os.path.isfile(so_real):
            fail("_C.so link target missing: " + so_real)
        if not is_under(so_real, os.path.join(exp, "build")):
            fail("_C.so target escapes EXP/build: " + so_real)
        if os.path.isfile(so_real):
            result["so_sha256"] = sha256_file(so_real)

    # Import probe under env_exp.sh (no torch/deepinfer import; find_spec only).
    probe = {"ok": False}
    env_script = os.path.abspath(args.env_script)
    env = os.environ.copy()
    env.update({
        "EXP": exp, "EXP_ROOT": os.path.realpath(args.exp_root), "EXP_LABEL": args.exp_label,
        "FORK": fork, "OUT": out_dir, "ENV_EXP_NO_MKDIR": "1", "PROD_DI": prod,
    })
    if not os.path.isfile(env_script):
        fail("env script missing: " + env_script)
    else:
        bash_cmd = "source %s >/dev/null 2>&1 && exec python3 -B -c %s" % (
            shlex.quote(env_script), shlex.quote(PROBE_CODE))
        proc = run_capture(["bash", "-c", bash_cmd], cwd=exp, env=env, timeout=60)
        probe_out = proc.stdout.decode("utf-8", "replace")
        probe_err = proc.stderr.decode("utf-8", "replace")
        result["probe_rc"] = proc.returncode
        if proc.returncode != 0:
            fail("import probe failed rc=%d stderr=%s" % (proc.returncode, probe_err.strip()[:500]))
        else:
            line = None
            for ln in probe_out.splitlines():
                if ln.startswith("IMPORT_PROBE "):
                    line = ln[len("IMPORT_PROBE "):]
                    break
            if line is None:
                fail("import probe produced no IMPORT_PROBE line")
            else:
                try:
                    data = json.loads(line)
                    probe = {"ok": True, **data}
                    result["import_probe"] = data
                except Exception as exc:
                    fail("import probe JSON parse failed: %r" % (exc,))

    if probe.get("ok"):
        expected = {
            "deepinfer": os.path.realpath(os.path.join(exp, "deepinfer/__init__.py")),
            "deep_cluster": os.path.realpath(os.path.join(exp, "deep_cluster/__init__.py")),
            "deep_select": os.path.realpath(os.path.join(exp, "vendor/DeepSelect/deep_select/__init__.py")),
            "deep_ep": os.path.realpath(os.path.join(fork, "deep_ep/__init__.py")),
            "_config": os.path.realpath(os.path.join(exp, "examples/_config.py")),
        }
        for name, want in expected.items():
            got = probe.get(name)
            result[name + "_origin"] = got
            if got != want:
                fail("%s origin mismatch got=%r want=%r" % (name, got, want))
        for elem in probe.get("sys_path_head", []):
            if not elem:
                continue
            ep = os.path.realpath(elem)
            if ep == prod or is_under(ep, prod):
                fail("production path leaked into sys.path: " + elem)
        for tok in probe.get("pythonpath", "").split(":"):
            if not tok:
                continue
            tp = os.path.realpath(tok)
            if tp == prod or is_under(tp, prod):
                fail("production path leaked into PYTHONPATH: " + tok)

    # Production manifest/link baseline comparison.
    if meta and not args.skip_prod_manifest:
        before_files = os.path.join(meta, "prod_before.sha256")
        before_links = os.path.join(meta, "prod_before.links")
        if not os.path.isfile(before_files):
            fail("missing production baseline: " + before_files)
        else:
            now = run_capture(["bash", "-c", MANIFEST_CMD], cwd=prod).stdout
            base = open(before_files, "rb").read()
            result["prod_files_unchanged"] = (now == base)
            result["prod_manifest_sha256"] = sha256_bytes(now)
            if now != base:
                fail("production file manifest changed vs baseline (now=%s)" % result["prod_manifest_sha256"])
        if not os.path.isfile(before_links):
            fail("missing production symlink baseline: " + before_links)
        else:
            now = run_capture(["bash", "-c", LINKS_CMD], cwd=prod).stdout
            base = open(before_links, "rb").read()
            result["prod_links_unchanged"] = (now == base)
            if now != base:
                fail("production symlink manifest changed vs baseline")

    # Cache counts (no writes) vs prep snapshot.
    if args.check_caches:
        meta_cache = os.path.join(meta, "cache_before.json") if meta else None
        if not meta_cache or not os.path.isfile(meta_cache):
            fail("missing cache baseline: %r" % (meta_cache,))
        else:
            base = json.load(open(meta_cache, "r", encoding="utf-8"))
            now = cache_counts()
            result["cache_before"] = base
            result["cache_now"] = now
            result["caches_unchanged"] = (base == now)
            if base != now:
                fail("production cache counts changed: before=%s now=%s" % (base, now))

    # Read-only service state check.
    if args.check_service or args.require_service_active:
        active = run_capture(["bash", "-c", "systemctl is-active ub950-api.service 2>/dev/null || true"]).stdout.decode().strip()
        mainpid = run_capture(["bash", "-c", "systemctl show -p MainPID --value ub950-api.service 2>/dev/null || true"]).stdout.decode().strip()
        nrestarts = run_capture(["bash", "-c", "systemctl show -p NRestarts --value ub950-api.service 2>/dev/null || true"]).stdout.decode().strip()
        health = run_capture(["bash", "-c", "curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true"]).stdout.decode().strip()
        ready = ('"engine":"ready"' in health.replace(" ", ""))
        svc = {"active": active, "mainpid": mainpid, "nrestarts": nrestarts, "healthz_ready": ready}
        result["service"] = svc
        print("SERVICE_STATE active=%s mainpid=%s nrestarts=%s healthz_ready=%s" % (active, mainpid, nrestarts, int(ready)))
        if args.require_service_active:
            if active != "active" or not ready:
                fail("production service not active/ready: %s" % svc)

    if args.expect_shape_guard is not None:
        raw_sg = os.environ.get("DEEPINFER_PCIE_ENGRAM_SHAPE_GUARD")
        on_sg = str(raw_sg or "").strip().lower() in ("1", "true", "yes", "on")
        want_sg = args.expect_shape_guard == "1"
        result["shape_guard_env"] = raw_sg
        if on_sg != want_sg:
            fail("shape_guard_env mismatch: raw=%r want=%s" % (raw_sg, args.expect_shape_guard))
    result["errors"] = errors
    result["warnings"] = warnings
    result["verdict"] = "PASS" if not errors else "FAIL"
    if args.out_json:
        parent = os.path.dirname(os.path.abspath(args.out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2, sort_keys=True)

    for msg in errors:
        print("ISOLATION_ERROR " + msg)
    summary_bits = [
        "verdict=" + result["verdict"],
        "exp=" + exp,
        "gate5_sha=" + str(result.get("gate5_sha256")),
        "deepinfer_origin=" + str(result.get("deepinfer_origin")),
        "deep_select_origin=" + str(result.get("deep_select_origin")),
        "deep_ep_origin=" + str(result.get("deep_ep_origin")),
    ]
    if "prod_files_unchanged" in result:
        summary_bits.append("prod_unchanged=" + str(int(result["prod_files_unchanged"] and result.get("prod_links_unchanged", True))))
    if "caches_unchanged" in result:
        summary_bits.append("caches_unchanged=" + str(int(result["caches_unchanged"])))
    if "service" in result:
        summary_bits.append("service=%s/ready=%d" % (result["service"]["active"], int(result["service"]["healthz_ready"])))
    summary_bits.append("errors=%d" % len(errors))
    print("ISOLATION_VERIFY " + " ".join(summary_bits))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
