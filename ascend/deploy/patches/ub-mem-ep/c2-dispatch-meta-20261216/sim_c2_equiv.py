#!/usr/bin/env python3
# Host-sim equivalence: scalar reference (old ub_tn_dispatch_meta_kernel) vs C2 chunked SIMT algorithm.
import random, json, sys

def scalar_ref(two_n, n, S, E_r, C, lexs, old_cap, old_bad):
    dst = [-1] * two_n
    counts = [0] * S
    bad = 0
    for r in range(two_n):
        lex = lexs[r]
        ok = lex >= 0
        d = (lex // E_r) if ok else -1
        if ok and (d < 0 or d >= S):
            bad += 1; d = -1
        dst[r] = d
        if d >= 0: counts[d] += 1
    excess = 0
    for d in range(S):
        e = counts[d] - C
        if e > excess: excess = e
    cap_over = excess if excess > old_cap else old_cap
    bad_meta = old_bad + (bad if bad > 0 else 0)
    # old writes counts_dst etc. after bad meta; order irrelevant
    out_idx = 0; cum = [0] * S; rows_order = [-1] * two_n
    for d in range(S):
        cum[d] = out_idx
        for r in range(two_n):
            if dst[r] >= 0 and dst[r] == d:
                rows_order[out_idx] = r; out_idx += 1
    return rows_order, counts, cum, cap_over, bad_meta

def c2_simt(two_n, n, S, E_r, C, lexs, old_cap, old_bad, threads=160, chunk=32):
    # model the C2 kernel: slots hold two_n rows; threads classify; chunk histogram; prefix; scatter.
    dst = [-1] * two_n
    counts = [0] * S
    bad_total = 0
    nb = (two_n + chunk - 1) // chunk
    for tid in range(threads):
        r = tid
        local_bad = 0
        while r < two_n:
            lex = lexs[r]
            ok = lex >= 0
            d = -1
            if ok:
                dd = lex // E_r
                if dd < 0 or dd >= S:
                    local_bad += 1; d = -1
                else:
                    d = dd
            dst[r] = d
            if d >= 0: counts[d] += 1
            r += threads
        bad_total += local_bad
    # chunk counts (thread tid<nb)
    chunk_counts = [[0] * S for _ in range(nb)]
    for c in range(min(nb, threads)):
        for r in range(c * chunk, min((c + 1) * chunk, two_n)):
            d = dst[r]
            if d >= 0: chunk_counts[c][d] += 1
    chunk_base = [[0] * S for _ in range(nb)]
    for d in range(S):
        off = 0
        if d < threads:  # threads tid<S compute chunk_base for dest tid
            for c in range(nb):
                chunk_base[c][d] = off
                off += chunk_counts[c][d]
    off = 0; cum = [0] * S
    if threads > 0:  # tid==0 computes cum
        for d in range(S):
            cum[d] = off; off += counts[d]
    total = off
    rows_order = [-1] * two_n
    for c in range(min(nb, threads)):
        r0 = c * chunk; r1 = min(r0 + chunk, two_n)
        pos_base = [cum[d] + chunk_base[c][d] for d in range(S)]
        for r in range(r0, r1):
            d = dst[r]
            if d >= 0:
                pos = pos_base[d]; pos_base[d] += 1
                rows_order[pos] = r
    for i in range(two_n):
        if i >= total: rows_order[i] = -1
    excess = 0
    for d in range(S):
        e = counts[d] - C
        if e > excess: excess = e
    cap_over = excess if excess > old_cap else old_cap
    bad_meta = old_bad + bad_total
    return rows_order, counts, cum, cap_over, bad_meta

def gen_case(rng):
    S = rng.choice([1,2,4,8])
    E_r = rng.choice([1,2,3,4,7,16,52,64,128])
    n = rng.choice([1,2,3,4,5,8,13,16,17,31,32,33,64,96,128,191,192])
    two_n = 2*n if rng.random() < 0.9 else max(1, rng.randint(1, max(1, 2*n)))
    C = rng.choice([0, 1, 4, 16, 40, 180, n*2, n*2+7])
    lexs = []
    for i in range(two_n):
        kind = rng.randrange(9)
        if kind == 0: lexs.append(-1)
        elif kind == 1: lexs.append(rng.randint(-1000, -2))
        elif kind == 2: lexs.append(rng.randrange(S*E_r))
        elif kind == 3: lexs.append(rng.choice([0, E_r-1, E_r, (S-1)*E_r, S*E_r-1, S*E_r]))
        elif kind == 4: lexs.append(rng.randint(S*E_r, S*E_r+1000))
        elif kind == 5: lexs.append(2**31 - 1)
        elif kind == 6: lexs.append(rng.randint(0, max(0, S*E_r-1)))
        elif kind == 7: lexs.append(E_r * rng.randrange(max(1,S)) + rng.randrange(E_r))
        else: lexs.append(rng.randint(0, 4096))
    return S, E_r, n, two_n, C, lexs

def main():
    rng = random.Random(20261216)
    total = 3000; mismatches = 0; err = 0; edge = 0
    for i in range(total):
        S, E_r, n, two_n, C, lexs = gen_case(rng)
        old_cap = rng.choice([0, 1, 5, 100])
        old_bad = rng.choice([0, 1, 7])
        a = scalar_ref(two_n, n, S, E_r, C, lexs, old_cap, old_bad)
        b = c2_simt(two_n, n, S, E_r, C, lexs, old_cap, old_bad)
        if two_n != 2*n: edge += 1
        if a != b:
            mismatches += 1
            if mismatches <= 3: print('MISMATCH case', i, S, E_r, n, two_n, C, a[1:], b[1:])
    # explicit max-boundary cases
    for S in [1,2,4,8]:
        for E_r in [1,52,128]:
            for n in [1,4,16,32,64,128,192]:
                lexs = [((r*7) % (S*E_r)) if r % 5 else -1 for r in range(2*n)]
                a = scalar_ref(2*n, n, S, E_r, 180, lexs, 0, 0)
                b = c2_simt(2*n, n, S, E_r, 180, lexs, 0, 0)
                if a != b: mismatches += 1
    print(json.dumps({'cases': total + 4*3*7, 'mismatches': mismatches, 'two_n_not_2n_cases': edge, 'verdict': 'PASS' if mismatches==0 else 'FAIL'}))
    return 0 if mismatches == 0 else 1

if __name__ == '__main__':
    sys.exit(main())