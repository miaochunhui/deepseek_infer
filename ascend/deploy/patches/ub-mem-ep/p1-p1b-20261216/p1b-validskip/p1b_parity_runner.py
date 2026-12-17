#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1b device parity: combine_pack valid-only skip, gather skip(perm<0), recv_meta perm invalid=-1."""
import argparse, hashlib, json, os, platform, socket, sys, time
import numpy as np

H, E, E_r, E_half, S, brank, align, m_pad_max, M = 5120, 416, 52, 208, 4, 1, 64, 3328, 5376
CASES = [
    ('T32_C224', 32, 224, 896, 192, 7101),
    ('T16_C101', 16, 101, 404, 96, 7102),
]


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def list_cache(root):
    cd = os.path.join(root, 'cache'); return sorted(os.listdir(cd)) if os.path.isdir(cd) else []
def prod_snap():
    root = os.path.join(os.environ.get('HOME', '/home/mch'), '.dj', 'cache')
    return sorted(os.listdir(root)) if os.path.isdir(root) else []
def fail(msg, mp, man):
    man['verdict'] = 'FAIL'; man['error'] = str(msg); man['ts_end'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    json.dump(man, open(mp, 'w'), indent=2, ensure_ascii=False)
    print('P1B_PARITY_ARM verdict=FAIL reason=' + json.dumps(str(msg), ensure_ascii=False), flush=True); sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['old', 'new'])
    ap.add_argument('--label', required=True); ap.add_argument('--fork', required=True)
    ap.add_argument('--expect-hpp-sha', required=True); ap.add_argument('--expect-t1-sha', required=True); ap.add_argument('--expect-py-sha', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--device', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, 'manifest.json')
    man = dict(schema='p1b-valid-only-parity-v1', mode=a.mode, label=a.label, ts_start=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               host=socket.gethostname(), platform=platform.platform(), argv=sys.argv, cases=[], verdict='FAIL')
    json.dump(man, open(mp, 'w'), indent=2)
    ec = os.environ.get('EP_JIT_CACHE_DIR', '')
    if not ec or ':' in ec: fail('EP_JIT_CACHE_DIR must be one isolated root', mp, man)
    cr = os.path.realpath(ec)
    if cr == '/home/mch/.dj' or cr.startswith('/home/mch/.dj/'): fail('cache must not be prod', mp, man)
    before = list_cache(cr)
    if before: fail('EP_JIT_CACHE_DIR must be fresh empty', mp, man)
    pb = prod_snap()
    import torch, torch_npu  # noqa
    torch.npu.set_device(a.device)
    import deep_ep
    from deep_ep import _C
    fork = os.path.realpath(a.fork); ff = os.path.realpath(deep_ep.__file__)
    if not ff.startswith(fork + os.sep): fail('deep_ep not from fork', mp, man)
    pkg = os.path.dirname(ff)
    hpp = os.path.join(pkg, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_tn.hpp')
    t1p = os.path.join(pkg, 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_t1.hpp')
    py = os.path.join(pkg, 'buffers', 'ub_ep.py')
    hs, ts, ps = sha_file(hpp), sha_file(t1p), sha_file(py)
    if hs != a.expect_hpp_sha: fail('tn hpp sha mismatch %s' % hs, mp, man)
    if ts != a.expect_t1_sha: fail('t1 hpp sha mismatch %s' % ts, mp, man)
    if ps != a.expect_py_sha: fail('py sha mismatch %s' % ps, mp, man)
    man.update(dict(fork=fork, deep_ep_file=ff, tn_hpp_sha=hs, t1_hpp_sha=ts, py_sha=ps))
    dev = torch.device('npu', a.device)

    def raw(t):
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.uint8)
        return t.numpy().tobytes()

    def b(t): return raw(t)

    for name, T, C, m_recv, n, seed in CASES:
        rng = np.random.default_rng(seed)
        # ---------- recv_meta: synthetic recv_pad slots + meta_buf counts ----------
        counts_src = [min(C, max(4, C // 2 + (i - 1) * 3)) for i in range(S)]
        recv_np = rng.integers(0, 256, size=(m_recv, M * 2), dtype=np.uint8)
        slots = np.zeros((m_recv, 40), dtype=np.uint8)  # offset H*2 == 10240; we write via row slices below
        valid_meta = np.zeros(m_recv, dtype=bool)
        for r in range(m_recv):
            src = r // C; inb = r % C
            # mixed valid/invalid lex; within counts some invalid lex
            if inb < counts_src[src] and (r % 7) != 0:
                lex = int(rng.integers(0, E_half)); valid_meta[r] = True
            else:
                lex = -1 if (r % 2) == 0 else E_half + 3
            s0 = r; w = (r * 17 + 5) & 0xffffffff; org = (r + src) & 1
            arr = np.array([s0, lex, w, org], dtype=np.int32)
            # ensure slot layout matches slot_ptr(row,H): 16 bytes at H*2
            recv_np[r, H * 2:H * 2 + 16] = np.frombuffer(arr.tobytes(), dtype=np.uint8)
        v_total = int(valid_meta.sum())
        meta_buf = np.zeros((S, 8), dtype=np.int64)
        for s in range(S):
            meta_buf[s, brank] = counts_src[s]
        recv_d = torch.from_numpy(recv_np).to(dev).contiguous()
        meta_buf_d = torch.from_numpy(meta_buf).to(dev).contiguous()
        meta_out_d = torch.zeros((45056,), dtype=torch.uint8, device=dev)
        rw_d = torch.zeros((m_pad_max + 1,), dtype=torch.float32, device=dev)
        pad_over_d = torch.zeros((4,), dtype=torch.int32, device=dev)
        _C.ub_tn_recv_meta(int(recv_d.data_ptr()), int(meta_buf_d.data_ptr()), int(meta_out_d.data_ptr()),
                           int(rw_d.data_ptr()), int(pad_over_d.data_ptr()),
                           m_recv, S, C, E_r, E_half, brank, align, m_pad_max, H, M)
        torch.npu.synchronize()
        mo = b(meta_out_d)
        perm_np = np.frombuffer(mo[:m_recv * 8], dtype=np.int64).copy()
        invalid_perm_all_minus1 = bool(np.all(perm_np[v_total:] == -1)) if v_total < m_recv else True
        rm_outs = dict(rm_valid_perm=mo[:v_total * 8], rm_after_perm=mo[m_recv * 8:],
                       rm_rw=b(rw_d), rm_pad_over=b(pad_over_d))

        # ---------- gather_rows ----------
        perm_valid = rng.integers(0, m_recv, size=v_total, dtype=np.int64)
        perm = np.zeros(m_recv, dtype=np.int64)
        perm[:v_total] = perm_valid
        if a.mode == 'new':
            perm[v_total:] = -1
        else:
            perm[v_total:] = np.arange(v_total, m_recv, dtype=np.int64)
        perm_d = torch.from_numpy(perm).to(dev).contiguous()
        out_d = torch.zeros((m_recv, H), dtype=torch.bfloat16, device=dev)
        _C.ub_t1_gather_rows(int(recv_d.data_ptr()), int(perm_d.data_ptr()), int(out_d.data_ptr()), m_recv, H, M)
        torch.npu.synchronize()
        gather_valid = raw(out_d)[:v_total * H * 2]

        # ---------- combine_pack + combine_prep ----------
        m_rows_x = max(8, 2 * n)
        x_np = rng.integers(0, 256, size=(m_rows_x, H * 2), dtype=np.uint8)
        x_d = torch.from_numpy(x_np).to(dev).contiguous()
        comb_idx = rng.integers(0, m_rows_x, size=m_recv, dtype=np.int64)
        rs_back = np.zeros((m_recv, 4), dtype=np.int32)
        rs_back[:, 0] = rng.integers(0, n, size=m_recv, dtype=np.int32)
        rs_back[:, 1] = rng.integers(-1, E_half, size=m_recv, dtype=np.int32)
        rs_back[:, 2] = rng.integers(0, 1 << 30, size=m_recv, dtype=np.int32)
        rs_back[:, 3] = rng.integers(0, 2, size=m_recv, dtype=np.int32)
        vmask = (rng.random(m_recv) < 0.35)
        comb_idx_d = torch.from_numpy(comb_idx).to(dev).contiguous()
        rs_d = torch.from_numpy(rs_back).to(dev).contiguous()
        vmask_d = torch.from_numpy(vmask.astype(np.uint8)).to(dev).contiguous()
        back_d = torch.zeros((m_recv, M), dtype=torch.bfloat16, device=dev)
        _C.ub_t1_combine_pack(int(x_d.data_ptr()), int(comb_idx_d.data_ptr()), int(rs_d.data_ptr()),
                              int(vmask_d.data_ptr()), int(back_d.data_ptr()), m_recv, H, M)
        torch.npu.synchronize()
        back_np = np.frombuffer(raw(back_d), dtype=np.uint8).reshape(m_recv, M * 2).copy()
        cp_slots = back_np[:, H * 2:H * 2 + 16].copy().tobytes()
        cp_valid_payload = back_np[vmask][:, :H * 2].copy().tobytes()
        # combine_prep on back_d: read slots only; rem arrays deterministic
        rem_valid = torch.from_numpy((rng.random(n) < 0.6)).to(dev).contiguous()
        rem_tok = torch.from_numpy(rng.integers(0, T, size=n, dtype=np.int64)).to(dev).contiguous()
        out_pack = torch.zeros((45056,), dtype=torch.uint8, device=dev)
        bad_meta = torch.zeros((1,), dtype=torch.int64, device=dev)
        _C.ub_tn_combine_prep(int(back_d.data_ptr()), int(out_pack.data_ptr()), int(rem_valid.data_ptr()),
                              int(rem_tok.data_ptr()), int(bad_meta.data_ptr()), m_recv, T, n, H, M)
        torch.npu.synchronize()
        cp_outs = dict(cp_slots=cp_slots, cp_valid_payload=cp_valid_payload,
                       cp_prep_out=b(out_pack), cp_bad_meta=b(bad_meta))

        ins = dict(recv_pad=recv_np.tobytes(), meta_buf=meta_buf.tobytes(), perm_valid=perm_valid.tobytes(),
                   x=x_np.tobytes(), comb_idx=comb_idx.tobytes(), rs_back=rs_back.tobytes(), vmask=vmask.tobytes())
        outb = dict(rm_outs, gather_valid=gather_valid, **cp_outs)
        files = {}; shas = {}
        for k, v in outb.items():
            fn = '%s.%s.bin' % (name, k); open(os.path.join(a.out, fn), 'wb').write(v)
            files[k] = fn; shas[k] = sha_bytes(v)
        man['cases'].append(dict(name=name, params=dict(T=T, C=C, m_recv=m_recv, n=n, v_total=v_total),
                                 input_sha256={k: sha_bytes(v) for k, v in ins.items()},
                                 files=files, output_sha256=shas,
                                 recvmeta_invalid_perm_all_minus1=invalid_perm_all_minus1))
        json.dump(man, open(mp, 'w'), indent=2)
        print('[%s] %s v_total=%d' % (a.label, name, v_total), flush=True)
        del recv_d, meta_buf_d, meta_out_d, rw_d, pad_over_d, perm_d, out_d, x_d, comb_idx_d, rs_d, vmask_d, back_d, out_pack, bad_meta
    after = list_cache(cr); new = [e for e in after if e not in set(before)]
    pa = prod_snap(); pnew = [e for e in pa if e not in set(pb)]
    if pnew: fail('production ~/.dj changed', mp, man)
    need = ('ub_tn_recv_meta.', 'ub_t1_gather_rows.', 'ub_t1_combine_pack.', 'ub_tn_combine_prep.')
    missing = [p for p in need if not any(e.startswith(p) for e in new)]
    if missing: fail('missing compiled cache entries %r in %r' % (missing, new), mp, man)
    man.update(dict(ts_end=time.strftime('%Y-%m-%dT%H:%M:%S%z'), verdict='PASS', cache_new_entries=new, prod_dj_new=pnew))
    json.dump(man, open(mp, 'w'), indent=2, ensure_ascii=False)
    print('P1B_PARITY_ARM label=%s mode=%s verdict=PASS cases=%d' % (a.label, a.mode, len(man['cases'])), flush=True)


if __name__ == '__main__':
    main()
