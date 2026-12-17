#!/usr/bin/env python3
import hashlib, pathlib, subprocess, sys

TASK = pathlib.Path(__file__).resolve().parents[1]
ROOT = TASK
STUBS = ROOT / 'host_stubs'
INCLUDE = ROOT / 'prototype' / 'deep_ep' / 'include'
PROTO = ROOT / 'prototype'
MACROS = [
    ('UB_IMPL_TN_DIRECT_DISP_SENDER', 'ub_tn_direct_dispatch_sender_kernel', 'ub_tn_direct_dispatch_sender'),
    ('UB_IMPL_TN_DIRECT_DISP_EXPAND', 'ub_tn_direct_dispatch_expand_kernel', 'ub_tn_direct_dispatch_expand'),
    ('UB_IMPL_T1_DIRECT_DISP_EXT', 'ub_t1_direct_dispatch_ext_kernel', 'ub_t1_direct_dispatch_ext'),
    ('UB_IMPL_T1_DIRECT_TWIN_NEED', 'ub_t1_direct_twin_need_kernel', 'ub_t1_direct_twin_need'),
    ('UB_IMPL_DIRECT_BACK_META', 'ub_direct_back_meta_kernel', 'ub_direct_back_meta'),
    ('UB_IMPL_TN_COMB_DIRECT', 'ub_tn_combine_direct_kernel', 'ub_tn_combine_direct'),
    ('UB_IMPL_TN_RELAY_REDUCE', 'ub_tn_relay_reduce_kernel', 'ub_tn_relay_reduce'),
    ('UB_IMPL_TN_COMB_FINAL_DIRECT', 'ub_tn_combine_final_direct_kernel', 'ub_tn_combine_final_direct'),
    ('UB_IMPL_DIRECT_ERROR_SCAN', 'ub_direct_error_scan_kernel', 'ub_direct_error_scan'),
]

def run(cmd, cwd=TASK):
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    if p.returncode != 0:
        print('FAIL:', ' '.join(map(str, cmd)))
        print(p.stdout)
        print(p.stderr)
        sys.exit(1)
    return p

log = []
# 1) layout host test
run(['g++', '-std=gnu++17', '-O2', '-Wno-unused-parameter', f'-I{INCLUDE}',
     str(ROOT / 'host_checks' / 'layout_test.cpp'), '-o', str(ROOT / 'host_checks' / 'layout_test')])
p = run([str(ROOT / 'host_checks' / 'layout_test')])
log.append(p.stdout.strip())

# 2) syntax + symbol instantiation per JIT unit
gen = ROOT / 'host_checks' / 'generated'
gen.mkdir(exist_ok=True)
for macro, kernel, name in MACROS:
    tu = gen / f'{name}.cpp'
    tu.write_text(
        f'#define {macro}\n'
        '#include <deep_ep/impls/comm/ub_ep_direct.hpp>\n'
        'static void __instantiate_kernel() {\n'
        f'    auto ptr = reinterpret_cast<void*>(&{kernel});\n'
        '    (void)ptr;\n'
        '}\n')
    p = run(['g++', '-std=gnu++17', '-fsyntax-only', '-Wall', '-Wextra',
             '-Wno-unused-parameter', f'-I{STUBS}', f'-I{INCLUDE}', str(tu)])
    log.append(f'SYNTAX_OK {name} macro={macro} kernel={kernel}')

# 3) old kernel headers untouched (sha256 against code-map manifests)
pins = {
    'ub_ep_tn.hpp': '98fc93ee0a663c6f784caa9492de6058ae2eb08d4917f0c8829c5ada53b04ad5',
    'ub_ep_t1.hpp': '0d3579337fa26cae66a7f1eb6c7eedeaacf8b698e987df6283c9cdfc23e7c766',
}
for f, h in pins.items():
    got = hashlib.sha256((PROTO / 'deep_ep' / 'include' / 'deep_ep' / 'impls' / 'comm' / f).read_bytes()).hexdigest()
    if got != h:
        print('FAIL baseline pin', f, got, h); sys.exit(1)
log.append('OLD_HEADERS_SHA_PIN OK ub_ep_tn.hpp=98fc93ee ub_ep_t1.hpp=0d357933')

base_py = ROOT / 'baseline' / 'deep_ep' / 'buffers' / 'ub_ep.py'
got = hashlib.sha256(base_py.read_bytes()).hexdigest()
if got != '1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63':
    print('FAIL baseline ub_ep.py pin', got); sys.exit(1)
log.append('BASELINE_UB_EP_PY_SHA_PIN OK 1cfafbd9')

# 4) default-off flag check
src = (PROTO / 'deep_ep' / 'buffers' / 'ub_ep.py').read_text()
assert "_UB950_EP_COMBINE_DIRECT_ENV = 'UB950_EP_COMBINE_DIRECT'" in src
assert 'return _env_flag_enabled(_UB950_EP_COMBINE_DIRECT_ENV, False)' in src
assert 't1_deferred' in src
probe_src = (PROTO / 'csrc' / 'ub_ep_probe.hpp').read_text()
assert 'ub_ep_env_flag_enabled("UB950_EP_COMBINE_DIRECT")' in probe_src
assert 'ub_ep_prewarm_direct' in probe_src
log.append('FLAG_DEFAULT_OFF OK UB950_EP_COMBINE_DIRECT default=False t1_deferred=YES prewarm_env_gated=YES')

# 5) 3-line bisheng fix present in active kernel header
hdr = (PROTO / 'deep_ep' / 'include' / 'deep_ep' / 'impls' / 'comm' / 'ub_ep_direct.hpp').read_text()
assert 'slot_stride(H)' not in hdr
assert hdr.count('const int64_t stride = H * 2 + kMetaBytes;') >= 3
log.append('BISHENG_3LINE_FIX_OK stride=H*2+kMetaBytes occurrences>=3')

# 6) twin_need coverage scan anchors
assert 'exp_remote != need' in hdr and 'current_kind2' in hdr and 'recv_idx' in hdr
log.append('TWIN_NEED_COVERAGE_SCAN_PRESENT OK')

out = '\n'.join(log) + '\n'
(ROOT / 'logs' / 'kernel_host_checks.log').write_text(out)
print(out, end='')
print(f'KERNEL_HOST_CHECKS_PASS units={len(MACROS)}')
