#!/usr/bin/env python3
"""File-based Python equivalent of the retained V4.1 shell entrypoint.

No package install, inline interpreter program or shell execution. This version
requires real weights and the pinned four-by-six layout. It is not runtime
validated until the approved group loads and serves real requests.
"""

import importlib
import json
import os
from pathlib import Path
import sys


MODEL_PATH = "/3fs/research3fs/data/deepseek-v41-flash-serving/weights"
MODEL_NAME = "deepseek-v4.1-flash"
VOCAB_FILE = Path("/sgl-workspace/sglang/python/sglang/srt/layers/vocab_parallel_embedding.py")
VOCAB_OLD = "if (\n            _is_cpu\n            and pad_vocab_size(self.org_vocab_size, padding_size) % self.tp_size != 0\n        ):"
VOCAB_NEW = "if (\n            True  # patched: GPU vocab requires TP-aligned padding\n            and pad_vocab_size(self.org_vocab_size, padding_size) % self.tp_size != 0\n        ):"


def require(condition, cause):
    if not condition:
        raise RuntimeError(cause)


def rank_contract(env):
    required = ("LWS_GROUP_SIZE", "LWS_WORKER_INDEX", "LWS_LEADER_ADDRESS", "V41F_ROLE")
    require(all(env.get(key) for key in required), "LWS injected rank contract missing")
    require(env["LWS_GROUP_SIZE"] == env.get("V41F_GROUP_SIZE") == "4", "only four-by-six group approved")
    raw = env["LWS_WORKER_INDEX"]
    require(raw.isascii() and raw.isdigit() and 0 <= int(raw) < 4, "rank outside 0..3")
    require(env["V41F_ROLE"] == ("leader" if int(raw) == 0 else "worker"), "rank/role mismatch")
    require(env.get("MODEL_PATH") == MODEL_PATH, "model path differs from retained weights")
    require(env.get("ENGRAM_HOST_TABLE") == "1" and env.get("ATTN_DP_SIZE") == "3", "host-table/attention shape differs")
    require(env.get("CHUNKED_PREFILL") == "6144", "prefill shape differs")
    require(env.get("FAIL_LINGER") == "0", "failure-linger prohibited")
    require(env.get("LOAD_FORMAT", "auto") == "auto", "dummy weights cannot restore serving")
    require(env.get("DRY_RUN", "0") == "0" and env.get("DSPARK", "0") == "0", "rehearsal/speculation not approved")
    require(env.get("TP_SIZE", "24") == env.get("EP_SIZE", "24") == "24", "TP/EP must be 24")
    require(env.get("V41F_TRIM_PATCH", "1") == env.get("V41F_VOCAB_PAD_PATCH", "1") == "1", "required runtime patches disabled")
    require(env.get("SGLANG_FP8_PAGED_MQA_LOGITS_TORCH") == "0" and env.get("SGLANG_SM120_FLASHMLA_BACKEND") == "triton", "pinned backend override missing")
    return int(raw)


def weights_present(root):
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
        require((root / name).is_file() and (root / name).stat().st_size > 0, "model file absent/empty: " + name)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    require(isinstance(index.get("weight_map"), dict) and index["weight_map"], "weight map absent")
    shards = set(index["weight_map"].values())
    require(len(shards) == 48, "expected 48 real weight shards")
    for name in shards:
        require(isinstance(name, str) and Path(name).name == name and name.endswith(".safetensors"), "unsafe shard path")
        require((root / name).is_file() and (root / name).stat().st_size > 0, "weight shard absent/empty: " + name)


def vocab_patch(path):
    original = path.read_text()
    require(original.count(VOCAB_OLD) == 1, "pinned vocab guard not found exactly once")
    replacement = original.replace(VOCAB_OLD, VOCAB_NEW, 1)
    path.write_text(replacement)
    require(path.read_text() == replacement, "container-local vocab patch readback mismatch")


def ib_device(root):
    for interface in sorted(root.glob("ibs*")):
        if (interface / "operstate").read_text().strip() != "up":
            continue
        hcas = sorted((interface / "device/infiniband").glob("*"))
        require(hcas, "active IB interface has no HCA: " + interface.name)
        return interface.name, hcas[0].name
    raise RuntimeError("no active ibs* interface")


def launch_args(env, rank):
    return [sys.executable, "-B", "-m", "sglang.launch_server",
            "--model-path", MODEL_PATH, "--served-model-name", MODEL_NAME,
            "--trust-remote-code", "--tp-size", "24", "--ep-size", "24",
            "--nnodes", "4", "--node-rank", str(rank),
            "--dist-init-addr", env["LWS_LEADER_ADDRESS"] + ":" + env["DIST_PORT"],
            "--mem-fraction-static", env.get("MEM_FRACTION", "0.80"),
            "--context-length", env.get("CONTEXT_LENGTH", "131072"),
            "--cuda-graph-max-bs-decode", env.get("CG_MAX_BS", "64"),
            "--reasoning-parser", "auto", "--tool-call-parser", "auto",
            "--load-format", "auto", "--enable-dp-attention", "--dp-size", "3",
            "--chunked-prefill-size", "6144", "--host", "0.0.0.0",
            "--port", env["HTTP_PORT"]]


def arm_trim_loader(path):
    sys.path.insert(0, str(path))
    # CPython may have imported the image-provided module before our path exists.
    sys.modules.pop("sitecustomize", None)
    loader = importlib.import_module("sitecustomize")
    require(getattr(loader, "_TAG", "") == "[dsv41-eager-trim]" and loader._hook_installed(), "retained trim loader not armed")
    return loader


def main():
    rank = rank_contract(os.environ)
    require(os.environ.get("DIST_PORT") == "20000" and os.environ.get("HTTP_PORT") == "30000", "unexpected rendezvous/HTTP ports")
    weights_present(Path(MODEL_PATH))
    vocab_patch(VOCAB_FILE)
    interface, hca = ib_device(Path("/sys/class/net"))
    os.environ.update({
        "NCCL_SOCKET_IFNAME": interface, "GLOO_SOCKET_IFNAME": interface,
        "NCCL_IB_HCA": "=" + hca, "NCCL_IB_DISABLE": "0",
        "NCCL_IB_TIMEOUT": os.environ.get("NCCL_IB_TIMEOUT", "22"),
        "NCCL_P2P_DISABLE": "1", "NCCL_NET_GDR_LEVEL": "LOC",
        "NCCL_ASYNC_ERROR_HANDLING": "1", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "8"),
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "private",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "/opt/v41f" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    })
    arm_trim_loader(Path("/opt/v41f"))
    args = launch_args(os.environ, rank)
    print(f"V41F_LAUNCH rank={rank} group=4 tp=24 ep=24 model={MODEL_NAME} ib={interface} hca={hca} runtime_acceptance=NOT_YET", flush=True)
    os.execvpe(args[0], args, os.environ)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"V41F_LAUNCH FATAL first_cause={exc}", file=sys.stderr, flush=True)
        sys.exit(64)
