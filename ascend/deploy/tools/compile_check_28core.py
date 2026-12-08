#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Offline device-compile check for the patched MegaMoE JIT kernel (NO GPU needed).
#
# Runs the exact bisheng + ld.lld invocation that deep_jit uses on the Ascend host
# (flags copied verbatim from a cached /home/mch/.dj/cache/*/meta.json), for the two
# P1 configurations specialized on the physical core count (28). This is the CI /
# reproducibility entry point for the 28-core + CANN-9.2.1 patch set.
#
# Requirements: patched vendor/DeepGEMM-Ascend source tree, CANN 9.2.1 with
# $ASCEND_HOME_PATH set (on this host: /home/mch/dev/cann-x86, whose aarch64-linux
# symlink points at x86_64-linux). No NPU, no HCCL, no torch import is used.
#
# Usage (on the GPU host):
#   source /home/mch/dev/deepinfer-env.sh
#   python3 compile_check_28core.py --repo /home/mch/dev/vendor-kernel-20261103/DeepGEMM-Ascend
#
# Pass criterion: both kernels compile and link, kernel.o exists and is non-empty;
# exit code 0. Prints a single verdict line for scripts:
#   COMPILE_CHECK_28CORE verdict=PASS small=53432 overlap=61624
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# (ranks, experts, shared, capacity, topk, hidden, intermediate, cores)
CONFIGS = {
    'small': (1, 8, 0, 2048, 2, 1024, 512, 28),
    'overlap': (1, 8, 0, 1024, 8, 7168, 512, 28),
}

# deep_jit Ascend backend defaults (third-party/deep-jit options.hpp) + deep_gemm extras
BISHENG_FLAGS = [
    '-O2', '--npu-arch=dav-3510', '--cce-aicore-only',
    '-mllvm', '-enable-hiipu-vf-loop-unroll',
    '-mllvm', '-cce-aicore-dcpreload-args=false',
    '--cce-disable-vf-stack-reserved-ubuf', '-std=c++20',
]
LINKER_FLAGS = ['-m', 'aicorelinux', '-Ttext', '0', '--no-mmap-output-file']


def kernel_source(cfg):
    args = ', '.join(str(v) for v in cfg)
    head = '\n#include <deep_gemm/mega_moe.hpp>\n\nstatic void __instantiate() {\n'
    body = '    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<'
    return head + body + args + '>);\n}\n'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default='/home/mch/dev/vendor-kernel-20261103/DeepGEMM-Ascend')
    parser.add_argument('--out', default='/home/mch/dev/bench-noub/vendor-kernel/compile_check')
    parser.add_argument('--ascend-home', default=os.environ.get('ASCEND_HOME_PATH'))
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    assert (repo / 'deep_gemm/include/deep_gemm/mega_moe.hpp').is_file(), 'not a repo: %s' % repo
    assert args.ascend_home, 'ASCEND_HOME_PATH must be set (source deepinfer-env.sh)'
    ascend_home = Path(args.ascend_home)
    bisheng = ascend_home / 'bin/bisheng'
    ld_lld = ascend_home / 'bin/ld.lld'
    adv_api = ascend_home / 'aarch64-linux/asc/include/adv_api'
    include = repo / 'deep_gemm/include'
    for path in (bisheng, ld_lld, adv_api, include):
        assert path.exists(), 'missing build dependency: %s' % path

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for tag, cfg in CONFIGS.items():
        case_dir = out / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        asc = case_dir / 'kernel.asc'
        asc.write_text(kernel_source(cfg), encoding='utf-8')
        log_path = case_dir / 'bisheng.log'
        with open(log_path, 'w', encoding='utf-8') as log:
            compile_cmd = ([str(bisheng)] + BISHENG_FLAGS +
                           ['-I' + str(include), '-I' + str(adv_api), str(asc),
                            '-o', str(case_dir / 'kernel.rel.o')])
            rc = subprocess.call(compile_cmd, stdout=log, stderr=subprocess.STDOUT)
            if rc == 0:
                link_cmd = ([str(ld_lld)] + LINKER_FLAGS +
                            [str(case_dir / 'kernel.rel.o'), '-o', str(case_dir / 'kernel.o')])
                rc = subprocess.call(link_cmd, stdout=log, stderr=subprocess.STDOUT)
        kernel = case_dir / 'kernel.o'
        ok = rc == 0 and kernel.is_file() and kernel.stat().st_size > 0
        results[tag] = {
            'config': list(cfg),
            'verdict': 'PASS' if ok else 'FAIL',
            'rc': rc,
            'kernel_bytes': kernel.stat().st_size if kernel.is_file() else 0,
            'kernel_sha256': sha256(kernel) if ok else None,
            'source_sha256': sha256(asc),
            'log': str(log_path),
        }
        if not ok:
            print('COMPILE_CHECK_FAIL tag=%s cfg=%s rc=%d' % (tag, cfg, rc))
            print(open(log_path, encoding='utf-8', errors='replace').read()[-4000:])

    ok = all(v['verdict'] == 'PASS' for v in results.values())
    payload = {'repo': str(repo), 'include': str(include), 'ascend_home': str(ascend_home),
               'flags': BISHENG_FLAGS, 'results': results, 'verdict': 'PASS' if ok else 'FAIL'}
    (out / 'compile_check.json').write_text(json.dumps(payload, indent=1), encoding='utf-8')
    sizes = ' '.join('%s=%d' % (k, v['kernel_bytes']) for k, v in results.items())
    print('COMPILE_CHECK_28CORE verdict=%s %s' % ('PASS' if ok else 'FAIL', sizes))
    print('COMPILE_CHECK_JSON %s' % (out / 'compile_check.json'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
