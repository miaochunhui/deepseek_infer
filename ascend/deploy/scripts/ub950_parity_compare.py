#!/usr/bin/env python3
"""Compare PARITY_SAMPLE lines from ub950-parity-pcie.log vs ub950-parity-ubmem.log."""
import ast
import re
import sys


def parse(path):
    out = {}
    for line in open(path, encoding='utf-8', errors='replace'):
        if 'PARITY_SAMPLE ' not in line:
            continue
        m = re.search(r'dp=(\d+) sample=(\d+) n=(\d+) ', line)
        if not m:
            continue
        rest = line[m.end():].strip()
        # fields in order: ids=... lps=... top_ids=... top_lps=...
        keys = ['ids', 'lps', 'top_ids', 'top_lps']
        vals = {}
        for i, k in enumerate(keys):
            prefix = k + '='
            start = rest.index(prefix) + len(prefix)
            if i + 1 < len(keys):
                end = rest.index(' ' + keys[i + 1] + '=', start)
            else:
                end = len(rest)
            vals[k] = ast.literal_eval(rest[start:end].strip())
        out[(int(m.group(1)), int(m.group(2)))] = vals
    return out


def compare(pa, pb, label):
    keys = sorted(set(pa) & set(pb))
    lp_diff = []
    shared_lp_diff = []
    top1 = 0
    top3 = 0
    pos = 0
    for k in keys:
        for x, y in zip(pa[k]['lps'], pb[k]['lps']):
            if x > -9000 and y > -9000:
                lp_diff.append(abs(x - y))
        for ta, tb, la, lb in zip(pa[k]['top_ids'], pb[k]['top_ids'], pa[k]['top_lps'], pb[k]['top_lps']):
            pos += 1
            if ta and tb and ta[0] == tb[0]:
                top1 += 1
            top3 += len(set(ta[:3]) & set(tb[:3]))
            for i in range(min(3, len(ta), len(tb))):
                if ta[i] == tb[i]:
                    shared_lp_diff.append(abs(la[i] - lb[i]))
    print("%-28s keys=%d pos=%d | lp max/mean=%.3f/%.3f | matched-rank lp max/mean=%.3f/%.3f | "
          "top1=%d/%d (%.1f%%) top3=%.2f/3" % (
              label, len(keys), pos, max(lp_diff, default=0), sum(lp_diff) / max(1, len(lp_diff)),
              max(shared_lp_diff, default=0), sum(shared_lp_diff) / max(1, len(shared_lp_diff)),
              top1, pos, 100.0 * top1 / max(1, pos), top3 / max(1, pos)))


def cross_rank(d, label):
    dps = sorted({dp for dp, s in d})
    samples = sorted({s for dp, s in d})
    if len(dps) < 2:
        return
    all1 = all3 = allpos = 0
    for s in samples:
        base = d[(dps[0], s)]
        for dp in dps[1:]:
            other = d[(dp, s)]
            for ta, tb in zip(base['top_ids'], other['top_ids']):
                allpos += 1
                if ta and tb and ta[0] == tb[0]:
                    all1 += 1
                all3 += len(set(ta[:3]) & set(tb[:3]))
    print("%-28s cross-rank top1=%.1f%% top3=%.2f/3 (n=%d)" % (
        label, 100.0 * all1 / max(1, allpos), all3 / max(1, allpos), allpos))


if __name__ == '__main__':
    a, b = parse(sys.argv[1]), parse(sys.argv[2])
    print('parsed pcie=%d ubmem=%d' % (len(a), len(b)))
    compare(a, b, 'pcie_vs_ubmem')
    cross_rank(a, 'pcie_cross_rank')
    cross_rank(b, 'ubmem_cross_rank')
