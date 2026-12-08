#!/usr/bin/env python3
"""Execute actual retained Python patch payloads in an isolated CPU process.

The backend is an explicit miniature fixture, not SGLang/CUDA. This verifies
loader/install/trim/error propagation and file patch readback, NOT image runtime
or weights load. All generated fixtures and process logs stay in S1 evidence.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

import runtime_launcher as launcher
import serving_repair as repair


BACKEND = """class DeepseekV4AttnBackend:
    def _low_ratio_in_prefill_graph(self):
        return False
    def forward_low_ratio_sources(self, **kwargs):
        return {key: list(kwargs[key]) for key in (\"x\", \"q_lora\", \"positions\")}

def dsa_use_prefill_cp(batch):
    return False
"""


def child(root):
    launcher.vocab_patch(root / "vocab.py")
    repair.require(launcher.VOCAB_NEW in (root / "vocab.py").read_text(), "vocab patch did not execute")
    loader = launcher.arm_trim_loader(root / "payload")
    loader._selftest()
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    import dsv41_eager_trim_patch as patch
    class Mode:
        def is_extend(self):
            return True
    class Batch:
        forward_mode = Mode()
        num_token_non_padded_cpu = 3
        extend_seq_lens_cpu = [1, 2]
    class Tensor(list):
        @property
        def shape(self):
            return (len(self),)
    batch = Batch()
    result = DeepseekV4AttnBackend().forward_low_ratio_sources(forward_batch=batch, x=Tensor(range(4)), q_lora=Tensor(range(4)), positions=Tensor(range(4)))
    repair.require(all(value == [0, 1, 2] for value in result.values()), "actual trim payload failed padded3-of4 fixture")
    batch.num_token_non_padded_cpu = 2
    try:
        DeepseekV4AttnBackend().forward_low_ratio_sources(forward_batch=batch, x=Tensor(range(4)), q_lora=Tensor(range(4)), positions=Tensor(range(4)))
    except patch.Dsv41EagerTrimError:
        pass
    else:
        raise repair.Invalid("actual trim payload swallowed unknown shape mutation")
    print("PATCH_ASSEMBLY_CHILD verdict=PASS installed=true trim=true mutation_rejected=true backend=CPU_FIXTURE gpu_runtime=NOT_RUN")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    repair.require(args.out.resolve().is_relative_to(repair.ROOT.resolve()), "S1 output required")
    if args.child:
        child(args.out)
        return 0
    repair.require(not args.out.exists(), "new output required")
    args.out.mkdir(parents=True)
    report = {"captured_at": repair.now(), "owner": "S1", "verdict": "FAIL", "production_changed": False, "gpu_runtime": "NOT_RUN", "backend": "CPU_FIXTURE"}
    try:
        cm = yaml.safe_load(Path("/data/dev/infra/ops/deepseek-v41-flash-serving/manifests/04-entrypoint-cm.yaml").read_text())
        payload = args.out / "payload"
        payload.mkdir()
        report["payload_sha256"] = {}
        for name in ("sitecustomize.py", "dsv41_eager_trim_patch.py"):
            raw = cm["data"][name]
            (payload / name).write_text(raw)
            report["payload_sha256"][name] = hashlib.sha256(raw.encode()).hexdigest()
        package = payload / "sglang/srt/layers/attention"
        package.mkdir(parents=True)
        for part in (payload / "sglang", payload / "sglang/srt", payload / "sglang/srt/layers", package):
            (part / "__init__.py").write_text("")
        (package / "deepseek_v4_backend.py").write_text(BACKEND)
        (args.out / "vocab.py").write_text("# explicit isolated guard fixture\n" + launcher.VOCAB_OLD + "\n    pass\n")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child", "--out", str(args.out.resolve())], cwd=args.out, env=env, capture_output=True, text=True, check=False)
        (args.out / "child.log").write_text(result.stdout + result.stderr)
        report["child_rc"] = result.returncode
        repair.require(result.returncode == 0 and "PATCH_ASSEMBLY_CHILD verdict=PASS" in result.stdout, "isolated patch assembly failed; see child.log")
        report["verdict"] = "PATCH_ASSEMBLY_PASS_GPU_RUNTIME_NOT_RUN"
        rc = 0
    except (repair.Invalid, OSError, ValueError, KeyError) as exc:
        report["first_cause"] = str(exc)
        rc = 2
    repair.local_write(args.out / "assembly.json", report)
    line = "PATCH_ASSEMBLY verdict={} captured_at={} rc={} production_changed=false report={}".format(report["verdict"], report["captured_at"], rc, args.out / "assembly.json")
    (args.out / "run.log").write_text(line + "\n")
    print(line)
    return rc


if __name__ == "__main__":
    sys.exit(main())
