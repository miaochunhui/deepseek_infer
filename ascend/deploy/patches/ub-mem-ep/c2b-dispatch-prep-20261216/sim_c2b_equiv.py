#!/usr/bin/env python3
# Host-sim equivalence: old dispatch_prep (block0 writes all slots + strided payload copy)
# vs C2b (each block writes its strided rows' slots + payload). Ref checks coverage and slot values.
import random, json, sys
def slots(r, tok, K, E, E_r, E_half, board, S, v, wv):
    valid = (v >= 0) and (v < E)
    safe = v if valid else 0
    dest_rank = safe // E_r
    dest_board = dest_rank // S
    is_own = valid and dest_board == board
    is_rem = valid and dest_board != board
    hand = [r, (safe % E_half) if is_rem else -1, wv if is_rem else 0, 1]
    own  = [tok, (safe % E_half) if is_own else -1, wv if is_own else 0, 0]
    return hand, own, (1 if is_rem else 0), tok
def run(rng):
    K=6; E=416; E_r=52; E_half=208; S=4; board=rng.choice([0,1,2,3]); num_blocks=56
    for n in [6,12,24,48,96,192,191,1,55,56,57,112,168]:
        v=[rng.choice([-1,-2,0,1,415,416,rng.randrange(416)]) for _ in range(n)]
        w=[rng.randrange(2**32) for _ in range(n)]
        old_hand={}; old_own={}; old_rv={}; old_rt={}
        # old: block0 writes all slots
        for r in range(n):
            tok=r//K; h,o,rv,rt=slots(r,tok,K,E,E_r,E_half,board,S,v[r],w[r])
            old_hand[r]=h; old_own[r]=o; old_rv[r]=rv; old_rt[r]=rt
        # old payload copies: r=block_idx; r<n; r+=num_blocks
        old_cov=sorted([r for b in range(num_blocks) for r in range(b,n,num_blocks)])
        # new: each block does slots+payload for its r stride
        new_hand={}; new_own={}; new_rv={}; new_rt={}; new_cov=[]
        for b in range(num_blocks):
            for r in range(b,n,num_blocks):
                tok=r//K; h,o,rv,rt=slots(r,tok,K,E,E_r,E_half,board,S,v[r],w[r])
                new_hand[r]=h; new_own[r]=o; new_rv[r]=rv; new_rt[r]=rt; new_cov.append(r)
        new_cov.sort()
        if old_cov != new_cov or old_cov != list(range(n)): return False, ('coverage', n)
        if any(old_hand[r]!=new_hand[r] or old_own[r]!=new_own[r] or old_rv[r]!=new_rv[r] or old_rt[r]!=new_rt[r] for r in range(n)): return False, ('value', n)
    return True, 'ok'
def main():
    rng=random.Random(20261216); bad=0
    for i in range(200):
        ok, why = run(rng)
        if not ok: bad+=1; print('FAIL', why)
    print(json.dumps({'runs':200,'cases_per_run':13,'mismatches':bad,'verdict':'PASS' if bad==0 else 'FAIL'}))
    sys.exit(0 if bad==0 else 1)
if __name__=='__main__': main()