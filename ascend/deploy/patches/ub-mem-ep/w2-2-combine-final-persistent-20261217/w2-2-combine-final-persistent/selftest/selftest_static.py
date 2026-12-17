#!/usr/bin/env python3
import hashlib, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORK = ROOT / 'work-deepep-direct-visfix2'
BASE = FORK / 'deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp'
NEW = FORK / 'deep_ep/include/deep_ep/impls/comm/ub_ep_combine_final_persistent.hpp'
PROBE = FORK / 'csrc/ub_ep_probe.hpp'
PY = FORK / 'deep_ep/buffers/ub_ep.py'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def args_of(text, symbol):
    m = re.search(r'void\s+' + re.escape(symbol) + r'\s*\((.*?)\)\s*\{', text, re.S)
    assert m, f'missing {symbol}'
    s = re.sub(r'\s+', ' ', m.group(1)).strip()
    items = []
    for part in s.split(','):
        part = part.strip()
        # drop parameter name, keep type
        toks = part.replace('*', ' * ').split()
        typ = ' '.join(tokens for tokens in toks[:-1]) if len(toks) > 1 else part
        items.append(typ)
    return items

checks = []
def ck(name, cond, detail=''):
    checks.append((name, bool(cond), detail))

base = BASE.read_text()
new = NEW.read_text()
probe = PROBE.read_text()
py = PY.read_text()

# 1 ABI / signature equality (types only)
ba = args_of(base, 'ub_tn_combine_final_direct_kernel')
na = args_of(new, 'ub_tn_combine_final_direct_persistent_kernel')
ck('abi_param_count', len(ba) == len(na) == 12, f'base={len(ba)} new={len(na)}')
ck('abi_param_types_equal', ba == na, f'{ba} vs {na}')
ck('no_new_py_binding', 'ub_tn_combine_final_direct_persistent' not in probe.split('register_ub_ep_host_apis')[1] if 'register_ub_ep_host_apis' in probe else True)

# 2 numerical contract text/symbols
for s in ['asc_float2bfloat16_rn', 'asc_add(a0, a0, f0, m32)', 'asc_add(a1, a1, f1, m32)',
          'asc_loadalign(r0, remote)', 'asc_loadalign(r1, remote + 64)']:
    ck('new_has_' + re.sub(r'\W+', '_', s)[:24], s in new)
ck('single_rne_two_halves', new.count('asc_float2bfloat16_rn(b0') == 1 and new.count('asc_float2bfloat16_rn(b1') == 1)
ck('local_k_ascending', 'for (int64_t k = 0; k < K; ++k)' in new and 'local_rids[cnt++] = rid' in new)
ck('remote_after_local_in_vf', new.index('if (has_remote)') < new.index('if (has_bias)') if 'if (has_remote)' in new else False)
ck('bias_last_single_rne', 'if (has_bias)' in new and 'asc_float2bfloat16_rn(b1, a1' in new)
ck('error_zero_semantics', 'if (err)' in new and 'err ? 1 : 0' in new)
ck('token_err_once_tile0', 'if (tile0 == 0)' in new and 'wr32(token_err + t * 4' in new)
ck('no_cross_layer_state', all(x not in new for x in ['CombinePending', 'defer_final', 'materialize', 'mhc_post']))
ck('ddr_barrier_end', 'DataSyncBarrier<AscendC::MemDsbT::DDR>()' in new)
ck('no_host_sync', not re.search(r'std::|printf|\.wait\(', new))

# 3 grid / resource budget
ck('grid_cap_56', 'if (persistent && launch_blocks > 56)' in probe and 'launch_blocks = 56;' in probe)
ck('grid_partition_contiguous', 'bid * total_tasks / num_blocks' in new and '(bid + 1) * total_tasks / num_blocks' in new)
ck('preload_once_per_token_segment', 'while (task < end)' in new and 'const int64_t t = task / ntiles;' in new and 'task < token_end' in new)
ub_rows = 128 * 128 * 2
ub_remote = 128 * 4
ub_bias = 128 * 2
ub_out = 128 * 2
ub_total = ub_rows + ub_remote + ub_bias + ub_out
ck('ub_budget_le_64k', ub_total <= 64 * 1024, f'ub_total={ub_total}')
ck('ub_declared_arrays_match', 'bfloat16_t ub_rows[kMaxK * kTile]' in new and 'float ub_remote[kTile]' in new)

# 4 probe wiring
ck('compile_fn_added', 'compile_ub_tn_combine_final_direct_persistent' in probe)
ck('prewarm_added', '(void)compile_ub_tn_combine_final_direct_persistent();' in probe)
ck('env_flag', 'UB950_EP_COMB_FINAL_PERSISTENT' in probe)
ck('baseline_launcher_preserved', 'static void launch_ub_tn_combine_final_direct(' in probe and 'compile_ub_tn_combine_final_direct()' in probe)
ck('no_python_change', sha(PY) == 'e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf', sha(PY))

# 5 visfix2 pins preserved
pins = {
    'deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp': '0cd33bcd3269607daf84cb9d70a3b86da28593dae96897704f54e8d10f5ac4a2',
    'deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp': 'd7380ce84191e45c0dec66873b1f26361742023c821b2090bd35d69c796ce929',
    'deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp': 'e17a23d883eb944a4ea4e392155670bbefe24594a81d60257a0b2f5b9f106ca0',
    'deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp': '6f5d785521d980f1115a17c778ecb141f00f2df2376e98f3bfabe1f50b60a48b',
    'deep_ep/buffers/ub_ep.py': 'e70aff8a6ff30445a9645c2896442d66b8e03315be9a62e7c70032bbdc0fbecf',
}
for rel, want in pins.items():
    ck('pin_' + rel.split('/')[-1], sha(FORK / rel) == want, sha(FORK / rel))
ck('probe_changed', sha(PROBE) != '847c84e711e53ec6993279088397392878bc6dd0fc55b0faaf70f6a5f2f9985b', sha(PROBE))

# 6 compile logs
for tag in ['persistent', 'baseline']:
    log = ROOT / 'logs' / f'gxx_{tag}.log'
    ck('gxx_' + tag, log.exists() and log.stat().st_size == 0)

failed = 0
for name, ok, detail in checks:
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f' {detail}' if detail and not ok else ''))
    failed += 0 if ok else 1
print(f"STATIC_SELFTEST checks={len(checks)} failed={failed} verdict={'PASS' if failed == 0 else 'FAIL'}")
print(f"UB_BUDGET rows={ub_rows} remote={ub_remote} bias={ub_bias} out={ub_out} total={ub_total} limit={64*1024}")
sys.exit(1 if failed else 0)
