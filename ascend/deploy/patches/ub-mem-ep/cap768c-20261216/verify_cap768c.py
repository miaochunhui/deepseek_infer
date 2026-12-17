#!/usr/bin/env python3
import ast, math, pathlib, re, subprocess, sys, tempfile
HERE = pathlib.Path('/data/dev/tmp/perf-curve-20261215/p2/p2-cap768c-impl')
def stat_capacity(num_rows, num_buckets, sigma=6.0, margin=16):
    if num_rows <= 0: return 1
    p = 1.0 / num_buckets; mean = num_rows * p; std = math.sqrt(num_rows * p * (1.0 - p))
    return int(min(num_rows, max(1, math.ceil(mean + sigma * std) + margin)))
text = (HERE / 'ub_ep.py').read_text()
tree = ast.parse(text); tiers = None
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_CAP_POLICY_TIERS' for t in node.targets):
        tiers = ast.literal_eval(node.value)
print('TIERS', tiers)
assert tiers == ((4, 6.0, 16, 'cap6'), (8, 8.0, 32, 'default'), (16, 8.0, 40, 'default40'), (32, 8.0, 124, 'margin124')), tiers
for T in (4, 8, 9, 16, 17, 24, 32):
    for tmax, sg, mg, nm in tiers:
        if T <= tmax: break
    n = T * 6; C = stat_capacity(2 * n, 2 * 4, sg, mg); mr = 4 * C
    print('T=%2d n=%3d tier=%-9s sigma=%.1f margin=%3d C=%3d m_recv=%3d guard=%s' % (T, n, nm, sg, mg, C, mr, mr <= 896))
    assert mr <= 896
assert 4 * stat_capacity(2*8*6, 8, 8.0, 32) == 280
assert 4 * stat_capacity(2*16*6, 8, 8.0, 40) == 404
assert 4 * stat_capacity(2*32*6, 8, 8.0, 124) == 896
assert 'm_recv <= 896' in text and 'assert c["m_recv"] <= 896' in text
TEMPLATE = '''
#include <cstdint>
#include <cstdio>
namespace deep_ep_tn {
{consts}
{meta}
{struct}
static_assert(kMaxRecv % 4 == 0);
static_assert(sizeof(TnRecvWorkUB) + kRecvMetaOutPackBytes <= kTnRecvStaticUbBudget, "ub budget");
static_assert(32 + 4 * align32_c(kMaxT * 4) + 3 * align32_c(kMaxRecv * 4) + align32_c(kMaxN * 4) <= 16 * 1024, "pack_ub");
static_assert(kMaxRecv + ((kMaxRecv + 31) / 32) * kMaxE <= 8 * kMaxRecv);
static_assert(kMaxRecv + ((kMaxRecv + 31) / 32) * kMaxS <= 8 * kMaxRecv);
static_assert((kMaxRecv + 31) / 32 <= 160);
static_assert(kRecvMetaRawBytes <= kRecvMetaOutPackBytes && kRecvMetaOutPackBytes % 32 == 0);
}
int main() {
  printf("LAYOUT {name} sizeof=%zu out_pack=%lld total=%lld raw=%lld pack_ub=%lld budget_slack=%lld\\n", sizeof(deep_ep_tn::TnRecvWorkUB), (long long)deep_ep_tn::kRecvMetaOutPackBytes, (long long)(sizeof(deep_ep_tn::TnRecvWorkUB) + deep_ep_tn::kRecvMetaOutPackBytes), (long long)deep_ep_tn::kRecvMetaRawBytes, (long long)(32 + 4 * deep_ep_tn::align32_c(deep_ep_tn::kMaxT * 4) + 3 * deep_ep_tn::align32_c(deep_ep_tn::kMaxRecv * 4) + deep_ep_tn::align32_c(deep_ep_tn::kMaxN * 4)), (long long)(deep_ep_tn::kTnRecvStaticUbBudget - (sizeof(deep_ep_tn::TnRecvWorkUB) + deep_ep_tn::kRecvMetaOutPackBytes)));
  return 0;
}
'''
for name in ('ub_ep_tn.c2-cap768c.hpp', 'ub_ep_tn.c2b-cap768c.hpp'):
    h = (HERE / name).read_text()
    assert re.search(r'constexpr int64_t kMaxRecv = 896;', h), name
    assert 'kRecvMetaOutPackBytes' in h and 'kTnRecvStaticUbBudget = 160 * 1024;' in h, name
    def grab(pat):
        m = re.search(pat, h, re.S); assert m, (name, pat); return m.group(0)
    consts = grab(r'constexpr int64_t kMaxT = 64;.*?constexpr int64_t kCopyChunk = 32768;')
    meta = grab(r'constexpr int64_t align32_c\(int64_t v\) \{.*?constexpr int64_t kTnRecvStaticUbBudget = 160 \* 1024;')
    struct = grab(r'struct alignas\(32\) TnRecvWorkUB \{.*?\n\};')
    cpp = TEMPLATE.replace('{consts}', consts).replace('{meta}', meta).replace('{struct}', struct).replace('{name}', name)
    with tempfile.NamedTemporaryFile('w', suffix='.cpp', delete=False) as f:
        f.write(cpp); path = f.name
    r = subprocess.run(['g++', '-std=c++17', '-O0', path, '-o', path + '.out'], capture_output=True, text=True)
    if r.returncode != 0: print('CXX_FAIL', name, r.stderr[:3000]); sys.exit(1)
    rr = subprocess.run([path + '.out'], capture_output=True, text=True)
    print(rr.stdout.strip()); print(rr.stderr.strip())
    assert rr.returncode == 0
print('CAP768C_STATIC_CHECK PASS')
