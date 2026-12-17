#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-only static/runtime checks for the W1 direct-combine Python prototype (no torch, no NPU)."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import sys
import textwrap
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, 'baseline', 'deep_ep', 'buffers', 'ub_ep.py')
NEW = os.path.join(ROOT, 'prototype', 'deep_ep', 'buffers', 'ub_ep.py')
PINNED_BASE_SHA = '1cfafbd97a742c4ec54c79fcb318ab02eba299a10c9060c9111b0d5324357c63'
CHECKS = []


def check(name, cond, detail=''):
    CHECKS.append((name, bool(cond), detail))
    print('%s %s%s' % ('PASS' if cond else 'FAIL', name, (': ' + detail) if detail else ''))
    if not cond:
        raise AssertionError(name + (': ' + detail if detail else ''))


# --------------------------------------------------------------------------- fake torch / package stubs
class _TensorBase:
    pass


class _DType:
    def __init__(self, name, size):
        self.name = name
        self.size = size
    def __repr__(self):
        return 'torch.' + self.name


ACTIVE_LOG = []


class FakeTensor(_TensorBase):
    _next_ptr = 0x10000000

    def __init__(self, shape=(), dtype=None, ptr=None, device='npu'):
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = tuple(shape)
        self.dtype = dtype if dtype is not None else TORCH.float32
        if ptr is None:
            ptr = FakeTensor._next_ptr
            FakeTensor._next_ptr += 0x10000
        self._ptr = int(ptr)
        self.device = device

    def data_ptr(self):
        return self._ptr

    def is_contiguous(self):
        return True

    @property
    def ndim(self):
        return len(self.shape)

    def __len__(self):
        return self.shape[0] if self.shape else 0

    def __getitem__(self, key):
        if isinstance(key, int):
            if self.ndim == 0:
                return FakeTensor((), dtype=self.dtype, ptr=self._ptr)
            row = 0x1000
            return FakeTensor(self.shape[1:], dtype=self.dtype, ptr=self._ptr + key * row)
        if isinstance(key, slice):
            n = len(range(*key.indices(self.shape[0]))) if self.shape else 0
            return FakeTensor((n,) + self.shape[1:], dtype=self.dtype, ptr=self._ptr)
        return FakeTensor(self.shape, dtype=self.dtype, ptr=self._ptr)

    def view(self, dtype):
        shape = list(self.shape)
        if dtype is TORCH.int64 and self.dtype is TORCH.float32:
            shape[-1] = shape[-1] // 2
        elif dtype is TORCH.int32 and self.dtype is TORCH.bfloat16:
            shape[-1] = shape[-1] * 2
        return FakeTensor(tuple(shape), dtype=dtype, ptr=self._ptr)

    def zero_(self):
        return self

    def __int__(self):
        return 0


TORCH = types.ModuleType('torch')
TORCH.Tensor = _TensorBase
TORCH.bfloat16 = _DType('bfloat16', 2)
TORCH.float32 = _DType('float32', 4)
TORCH.int32 = _DType('int32', 4)
TORCH.int64 = _DType('int64', 8)
TORCH.uint8 = _DType('uint8', 1)
TORCH.bool = _DType('bool', 1)


def _zeros(shape, dtype=None, device=None):
    return FakeTensor(shape, dtype=dtype or TORCH.float32)


def _empty(shape, dtype=None, device=None):
    return FakeTensor(shape, dtype=dtype or TORCH.float32)


def _full(shape, fill, dtype=None, device=None):
    return FakeTensor(shape, dtype=dtype or TORCH.float32)


def _tensor(data, dtype=None, device=None):
    return FakeTensor((len(data) if isinstance(data, (list, tuple)) else 1,), dtype=dtype or TORCH.int64)


def _arange(n, dtype=None, device=None):
    return FakeTensor((int(n),), dtype=dtype or TORCH.int64)


TORCH.zeros = _zeros
TORCH.empty = _empty
TORCH.full = _full
TORCH.tensor = _tensor
TORCH.arange = _arange
TORCH.device = lambda d: d


class FakeEvent:
    _n = 0

    def __init__(self, name=None):
        if name is None:
            name = 'ev%d' % FakeEvent._n
            FakeEvent._n += 1
        self.name = name

    def record(self, stream=None):
        ACTIVE_LOG.append(('event.record', self.name, getattr(stream, 'name', None)))


class FakeStream:
    def __init__(self, name='stream'):
        self.name = name

    def wait_event(self, ev):
        ACTIVE_LOG.append(('stream.wait_event', self.name, ev.name))


class _StreamCtx:
    def __init__(self, stream):
        self.stream = stream
    def __enter__(self):
        return self.stream
    def __exit__(self, *a):
        return False


CURRENT_MAIN = FakeStream('main')


class _Npu:
    Event = FakeEvent
    Stream = FakeStream
    @staticmethod
    def synchronize():
        ACTIVE_LOG.append(('npu.synchronize',))
    @staticmethod
    def current_stream():
        return CURRENT_MAIN
    @staticmethod
    def stream(s):
        return _StreamCtx(s)


TORCH.npu = _Npu()

DIST = types.ModuleType('torch.distributed')


class FakeGroup:
    def __init__(self, ident='grp'):
        self.ident = ident


def _all_to_all_single(output, inp, output_split_sizes=None, input_split_sizes=None, group=None, **kw):
    ACTIVE_LOG.append(('all_to_all_single', output.data_ptr(), inp.data_ptr(),
                       tuple(output_split_sizes or ()), tuple(input_split_sizes or ()),
                       getattr(group, 'ident', None)))


DIST.all_to_all_single = _all_to_all_single
TORCH.distributed = DIST
sys.modules['torch'] = TORCH
sys.modules['torch.distributed'] = DIST

DEEP_EP = types.ModuleType('deep_ep')
DEEP_EP.__path__ = []
DEEP_EP._C = None
sys.modules['deep_ep'] = DEEP_EP


def _make_c(names, log):
    c = types.SimpleNamespace()
    for name in names:
        def fn(*args, _name=name, **kwargs):
            log.append((_name, args, tuple(sorted(kwargs.items()))))
            return None
        setattr(c, name, fn)
    return c


def load_mod(path, root):
    for pkg in (root, root + '.buffers', root + '.utils'):
        m = types.ModuleType(pkg)
        m.__path__ = []
        sys.modules[pkg] = m
    ep = types.ModuleType(root + '.buffers.ep')
    class EPBuffer:
        pass
    class EPHandle:
        pass
    ep.EPBuffer = EPBuffer
    ep.EPHandle = EPHandle
    sys.modules[root + '.buffers.ep'] = ep
    sys.modules[root + '.buffers'].ep = ep
    ev = types.ModuleType(root + '.utils.event')
    class EventOverlap:
        def __init__(self, event=None):
            self.event = event
    class EventHandle:
        pass
    ev.EventOverlap = EventOverlap
    ev.EventHandle = EventHandle
    sys.modules[root + '.utils.event'] = ev
    sys.modules[root + '.utils'].event = ev
    spec = importlib.util.spec_from_file_location(root + '.buffers.ub_ep', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[root + '.buffers.ub_ep'] = mod
    spec.loader.exec_module(mod)
    return mod


BASE_MOD = load_mod(BASE, 'deep_ep_base')
NEW_MOD = load_mod(NEW, 'deep_ep_new')


# --------------------------------------------------------------------------- layout math
def test_layout():
    sha = hashlib.sha256(open(BASE, 'rb').read()).hexdigest()
    check('baseline_sha_pin', sha == PINNED_BASE_SHA, sha)
    mlp_sha = hashlib.sha256(open(os.path.join(ROOT, 'baseline', 'deep_ep', 'buffers', 'mlp.py'), 'rb').read()).hexdigest()
    check('mlp_sha_pin_unchanged', mlp_sha == '861699c6d807a1d021fa319872e38d8f07186fbb022c0ae44a35108612d29a8a' and not os.path.exists(os.path.join(ROOT, 'prototype', 'deep_ep', 'buffers', 'mlp.py')), mlp_sha)
    prod = NEW_MOD._direct_sym_layout(5120, 8 * 2048 * 6, 2 * 2048 * 6)
    check('prod_row_len', prod['M'] == 5376 and prod['row_bytes'] == 10752, repr((prod['M'], prod['row_bytes'])))
    check('prod_slot_stride', prod['slot_stride'] == 10304, str(prod['slot_stride']))
    check('prod_direct_base', prod['direct_base'] == 1321291776, str(prod['direct_base']))
    check('prod_direct_rows', prod['direct_rows'] == 368 and prod['direct_bytes'] == 3956736, repr((prod['direct_rows'], prod['direct_bytes'])))
    check('prod_local_off', prod['local_off'] == 1321291776, str(prod['local_off']))
    check('prod_relay_off', prod['relay_off'] == 1323270144, str(prod['relay_off']))
    check('prod_total_bytes', prod['total_bytes'] == 1325248512 and prod['new_rows'] == 123256, repr((prod['total_bytes'], prod['new_rows'])))
    flags_off = (8 * 2048 * 6 + 2 * 2048 * 6) * 10752
    meta_off = flags_off + 64 * 4
    check('prod_flags_meta_unchanged', prod['direct_base'] == flags_off + 8 * 10752 == meta_off + 86016 - 256, repr((flags_off, meta_off)))
    tight = NEW_MOD._direct_sym_layout(5120, 8 * 96 * 6, 2 * 96 * 6)
    check('tight_direct_base', tight['direct_base'] == 62017536, str(tight['direct_base']))
    check('tight_old_rows_5768', tight['old_rows'] == 5768 and tight['new_rows'] == 6136, repr((tight['old_rows'], tight['new_rows'])))
    check('tight_total_bytes', tight['total_bytes'] == 65974272, str(tight['total_bytes']))
    ext = NEW_MOD._direct_sym_layout(5120, 1, 1)
    check('ext_offset_layout', ext['ext_off'] == 10272 and ext['ext_end'] == 10336 and ext['ext_off'] % 32 == 0 and ext['ext_end'] <= 10752, repr((ext['ext_off'], ext['ext_end'])))
    # relay_part / remote_part / status byte sizes
    for T, want in ((1, 40960), (32, 675840)):
        got = (T + 1) * 5120 * 4
        check('relay_part_bytes_T%d' % T, got == want, str(got))


# --------------------------------------------------------------------------- guards
def test_guards():
    G = NEW_MOD.UBMemEPBuffer._direct_cache_guard
    ok, why = G(32, 6, 5120, 5376, 192, 896, 52, 4)
    check('cache_guard_prod', ok and why == '', why)
    ok, why = G(1, 6, 5120, 5376, 6, 48, 52, 4)
    check('cache_guard_t1_fallback', (not ok) and why == 't1_deferred', why)
    ok, why = G(64, 4, 5120, 5376, 256, 896, 52, 4)
    check('cache_guard_n_limit', (not ok) and why == 'n>direct_slots', why)
    ok, why = G(32, 6, 5040, 5376, 192, 896, 52, 4)
    check('cache_guard_h_align', (not ok) and why == 'H%128!=0', why)
    ok, why = G(32, 6, 5120, 5376, 192, 900, 52, 4)
    check('cache_guard_mrecv', (not ok) and why == 'm_recv_out_of_range', why)
    ok, why = G(32, 6, 5120, 5376, 192, 896, 129, 4)
    check('cache_guard_er', (not ok) and why == 'E_r_out_of_range', why)


def test_env():
    old = os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
    try:
        check('env_default_off', NEW_MOD._combine_direct_env_enabled() is False)
        for val, want in (('1', True), ('true', True), ('on', True), ('0', False), ('off', False), ('', False)):
            os.environ['UB950_EP_COMBINE_DIRECT'] = val
            check('env_value_' + (val or 'empty'), NEW_MOD._combine_direct_env_enabled() is want, val)
    finally:
        if old is None:
            os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
        else:
            os.environ['UB950_EP_COMBINE_DIRECT'] = old


def test_plan():
    obj = object.__new__(NEW_MOD.UBMemEPBuffer)
    obj.num_ranks = 8; obj.board_size = 4; obj.num_boards = 2
    obj.num_max_tokens_per_rank = 2048; obj.num_topk = 6; obj.hidden = 5120
    old = DEEP_EP._C
    plan_c = _make_c(NEW_MOD._DIRECT_TN_KERNELS, [])
    DEEP_EP._C = plan_c
    try:
        plan = obj._plan_direct_sym(5120)
        check('plan_ok', plan.get('ok') is True and plan['direct_base'] == 1321291776, repr(plan.get('reason')))
        check('plan_bytes', plan['direct_bytes'] == 3956736 and plan['total_bytes'] == 1325248512, str(plan['direct_bytes']))
        DEEP_EP._C = _make_c(NEW_MOD._DIRECT_TN_KERNELS[:-1], [])
        plan2 = obj._plan_direct_sym(5120)
        check('plan_missing_kernel_fallback', plan2.get('ok') is False and 'missing_C_kernels' in plan2['reason'], plan2['reason'])
    finally:
        DEEP_EP._C = old


# --------------------------------------------------------------------------- overflow compatibility
class FakeScalar:
    def __init__(self, v=0):
        self.v = v
    def item(self):
        return self.v
    def zero_(self):
        self.v = 0


def test_overflow():
    obj = object.__new__(NEW_MOD.UBMemEPBuffer)
    obj._cap_over = FakeScalar(0); obj._pad_over = FakeScalar(0); obj._bad_meta = FakeScalar(0)
    obj._bad_combine = FakeScalar(0); obj._bad_wait = FakeScalar(0)
    info = obj.check_capacity_overflow()
    check('overflow_keys_legacy_and_new',
          info == {'capacity': 0, 'pad': 0, 'bad_meta': 0, 'bad_combine': 0, 'bad_wait': 0}, repr(info))
    obj._bad_combine.v = 2; obj._bad_wait.v = 3
    info = obj.check_capacity_overflow()
    check('overflow_reads_new', info['bad_combine'] == 2 and info['bad_wait'] == 3 and info['capacity'] == 0, repr(info))
    try:
        obj.check_capacity_overflow(raise_on_overflow=True)
        raised = False
    except RuntimeError as e:
        raised = 'bad_combine' in str(e) and 'bad_wait' in str(e)
    check('overflow_raise_on_new', raised)
    info = obj.check_capacity_overflow(reset=True)
    check('overflow_reset_returns_prior', info['bad_combine'] == 2 and info['bad_wait'] == 3, repr(info))
    info2 = obj.check_capacity_overflow()
    check('overflow_reset_zeroes_new', info2['bad_combine'] == 0 and info2['bad_wait'] == 0, repr(info2))
    obj2 = object.__new__(NEW_MOD.UBMemEPBuffer)
    obj2._cap_over = FakeScalar(1); obj2._pad_over = FakeScalar(0); obj2._bad_meta = FakeScalar(0)
    obj2._bad_combine = None; obj2._bad_wait = None
    info3 = obj2.check_capacity_overflow()
    check('overflow_direct_off_compat', info3['capacity'] == 1 and info3['bad_combine'] == 0 and info3['bad_wait'] == 0, repr(info3))
    try:
        obj2.check_capacity_overflow(raise_on_overflow=True)
        raised = False
    except RuntimeError:
        raised = True
    check('overflow_raise_legacy', raised)


# --------------------------------------------------------------------------- direct cache setup
def test_direct_cache_setup():
    obj = object.__new__(NEW_MOD.UBMemEPBuffer)
    obj._direct_alloc = True; obj._direct_slot_stride = 10304; obj._direct_n_max = 192
    obj._direct_local_off = 1321291776; obj._direct_relay_off = 1323270144; obj._direct_ext_off = 10272
    obj.board_size = 4; obj.hidden = 5120; obj.rank_idx = 0; obj.twin_rank = 4; obj.num_ranks = 8
    obj._bad_combine = FakeTensor((), dtype=TORCH.int64, ptr=0x500100)
    obj._bad_wait = FakeTensor((), dtype=TORCH.int64, ptr=0x500200)
    c = dict(fast_tn=True, T=32, K=6, H=5120, M=5376, n=192, m_recv=896, E_r=52, S=4)
    old = os.environ.get('UB950_EP_COMBINE_DIRECT')
    os.environ['UB950_EP_COMBINE_DIRECT'] = '1'
    try:
        obj._attach_direct_cache('npu', c)
        check('direct_cache_ready', c.get('direct_ready') is True, c.get('direct_guard_reason', ''))
        check('direct_relay_remote_shape', c['relay_part'].shape == (33, 5120) and c['remote_part'].shape == (33, 5120)
              and c['relay_part'].dtype is TORCH.float32, repr((c['relay_part'].shape, c['relay_part'].dtype)))
        check('direct_status_view', c['status'].shape == (32,) and c['remote_status'].shape == (32,),
              repr((c['status'].shape, c['status'].dtype)))
        check('direct_meta_buffers', c['route_kind'].shape == (192,) and c['twin_need'].shape == (192,)
              and c['rid_back'].shape == (896,) and c['kind_back'].shape == (896,)
              and c['rid_back'].dtype is TORCH.int32 and c['kind_back'].dtype is TORCH.int32)
        check('direct_token_bad_buffers', c['token_err'].shape == (32,) and c['bad_route'].shape == (896,)
              and c['bad_route'].dtype is TORCH.int32 and c['relay_err'].shape == (32,)
              and c['relay_err'].dtype is TORCH.int32)
        check('direct_bad_alias', c['bad_combine'] is obj._bad_combine and c['bad_wait'] is obj._bad_wait)
        check('direct_splits_static', c['direct_splits'] == [0, 0, 0, 0, 33, 0, 0, 0], repr(c['direct_splits']))
        c1 = dict(fast_t1=True, T=1, K=6, H=5120, M=5376, n=6, m_recv=48, E_r=52, S=4)
        obj._attach_direct_cache('npu', c1)
        check('t1_cache_no_direct_keys', 'direct_ready' not in c1 and 'relay_part' not in c1, repr(sorted(c1)))
    finally:
        if old is None:
            os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
        else:
            os.environ['UB950_EP_COMBINE_DIRECT'] = old


# --------------------------------------------------------------------------- allocation arithmetic
def _alloc_obj(mod):
    obj = object.__new__(mod.UBMemEPBuffer)
    obj.board_size = 4; obj.num_ranks = 8; obj.num_boards = 2
    obj.num_max_tokens_per_rank = 2048; obj.num_topk = 6
    obj.rank_idx = 0; obj.brank = 0
    obj._board_comm_name = 'comm'; obj._sym_tag_base = 'tag'; obj._tag_seq = 0
    obj._sym_ptr = 0
    return obj


def test_alloc_old_path():
    log_b, log_n = [], []
    old_c, old_save = DEEP_EP._C, DEEP_EP._C

    def make_alloc_c(log):
        state = {'ptr': 0x20000000, 'n': 0}
        c = types.SimpleNamespace()
        def alloc(nbytes, zero):
            log.append(('ub_ep_alloc', int(nbytes), bool(zero)))
            state['ptr'] += 0x10000000
            return state['ptr']
        def acquire(comm, ptr, nbytes, brank, S, tag, rebuild):
            log.append(('ub_ep_acquire', int(nbytes), int(S)))
            return [state['ptr'] + i * 0x1000 for i in range(int(S))]
        def rec(name):
            def fn(*a, **k):
                log.append((name,))
                return None
            return fn
        c.ub_ep_alloc = alloc; c.ub_ep_acquire = acquire
        c.ub_ep_prewarm = rec('ub_ep_prewarm'); c.ub_ep_prewarm_tn = rec('ub_ep_prewarm_tn')
        return c

    old_env = os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
    os.environ.pop('UB_EP_DEBUG', None)
    try:
        DEEP_EP._C = make_alloc_c(log_b)
        b = _alloc_obj(BASE_MOD)
        BASE_MOD.UBMemEPBuffer._alloc_sym(b, 5120, 'npu')
        DEEP_EP._C = make_alloc_c(log_n)
        n = _alloc_obj(NEW_MOD)
        NEW_MOD.UBMemEPBuffer._alloc_sym(n, 5120, 'npu')
        check('alloc_old_calls_identical', log_b == log_n, repr((log_b, log_n)))
        check('alloc_old_offsets_identical',
              (b._capA, b._capB, b._flags_off, b._meta_off) == (n._capA, n._capB, n._flags_off, n._meta_off),
              repr((b._flags_off, n._flags_off)))
        check('alloc_patched_extra_attrs_zero', n._direct_base == 0 and n._direct_bytes == 0
              and n._sym_bytes == n._sym_base_bytes == (n._capA + n._capB + 8) * n._sym_M * 2, str(n._sym_bytes))
        # direct layout allocation: extra bytes go after old tail; old offsets unchanged
        log_d = []
        DEEP_EP._C = make_alloc_c(log_d)
        for _kname in NEW_MOD._DIRECT_TN_KERNELS:
            setattr(DEEP_EP._C, _kname, lambda *a, **k: None)
        d = _alloc_obj(NEW_MOD)
        plan = d._plan_direct_sym(5120)
        NEW_MOD.UBMemEPBuffer._alloc_sym(d, 5120, 'npu', extra_bytes=plan['direct_bytes'])
        NEW_MOD.UBMemEPBuffer._enable_direct_sym(d, 'npu', plan)
        check('alloc_direct_total', log_d[0] == ('ub_ep_alloc', 1325248512, True) and log_d[1] == ('ub_ep_acquire', 1325248512, 4), repr(log_d))
        check('alloc_direct_base', d._direct_base == 1321291776 and d._direct_bytes == 3956736, repr((d._direct_base, d._direct_bytes)))
        check('alloc_direct_offsets_preserved',
              (d._capA, d._capB, d._flags_off, d._meta_off) == (b._capA, b._capB, b._flags_off, b._meta_off),
              repr((d._flags_off, d._meta_off)))
        check('alloc_direct_scalars', d._direct_alloc and d._bad_combine is not None and d._bad_wait is not None)
    finally:
        DEEP_EP._C = old_save
        if old_env is not None:
            os.environ['UB950_EP_COMBINE_DIRECT'] = old_env


# --------------------------------------------------------------------------- fake buffer + call sequence
def _fixed_tensor(ptr, shape=(), dtype=None):
    return FakeTensor(shape, dtype=dtype or TORCH.float32, ptr=ptr)


def _old_cache(T=32, H=5120, M=5376, n=192, m_recv=896, ptr_base=0x30000000):
    p = ptr_base
    def nt(shape=(), dtype=None):
        nonlocal p
        t = _fixed_tensor(p, shape, dtype)
        p += 0x1000
        return t
    return dict(
        T=T, H=H, M=M, n=n, m_recv=m_recv, m_rows=3329, C=224, E=416, S=4, E_r=52, E_half=208, q=0,
        comb_idx=nt((m_recv,), TORCH.int64), rs_back=nt((m_recv, 4), TORCH.int32),
        valid_back=nt((m_recv,), TORCH.bool), back_pad=nt((m_recv, M), TORCH.bfloat16),
        rem_valid=nt((n,), TORCH.bool), rem_tok=nt((n,), TORCH.int64), comb_pack=nt((4096,), TORCH.uint8),
        comb_src_row=nt((4,), TORCH.int64), seg_dst_rank=nt((4,), TORCH.int64),
        comb_dst_row=nt((4,), TORCH.int64), comb_rows=nt((4,), TORCH.int64),
        comb_counts=nt((8,), TORCH.int32), comb_own_counts=nt((T,), TORCH.int32),
        comb_own_offs=nt((T,), TORCH.int32), comb_own_rows=nt((m_recv,), TORCH.int32),
        comb_back_tw_rows=nt((m_recv,), TORCH.int32), comb_back_tw_j=nt((m_recv,), TORCH.int32),
        comb_twin_counts=nt((T,), TORCH.int32), comb_twin_offs=nt((T,), TORCH.int32),
        comb_twin_j=nt((n,), TORCH.int32),
        back_recv=nt((m_recv, M), TORCH.bfloat16), twin_in=nt((n, H), TORCH.bfloat16),
        tw_out=nt((n, H), TORCH.bfloat16), y_out=nt((T, H), TORCH.bfloat16),
        splits=[0, 0, 0, 0, n, 0, 0, 0],
    )


def _full_cache(ptr_base=0x30000000):
    c = _old_cache(ptr_base=ptr_base)
    p = ptr_base + 0x400000
    def nt(shape=(), dtype=None):
        nonlocal p
        t = _fixed_tensor(p, shape, dtype)
        p += 0x10000
        return t
    c.update(
        relay_part=nt((33, 5120), TORCH.float32),
        remote_part=nt((33, 5120), TORCH.float32),
        route_kind=nt((192,), TORCH.uint8),
        twin_need=nt((192,), TORCH.uint8),
        rid_back=nt((896,), TORCH.int32),
        kind_back=nt((896,), TORCH.int32),
        token_err=nt((32,), TORCH.int32),
        relay_err=nt((32,), TORCH.int32),
        bad_route=nt((896,), TORCH.int32),
        recv_idx_view=nt((192,), TORCH.int64),
        direct_splits=[0, 0, 0, 0, 33, 0, 0, 0],
        direct_ready=True,
    )
    return c


def _make_obj(mod, c, log, with_direct=True):
    obj = object.__new__(mod.UBMemEPBuffer)
    obj._NBLOCKS = 56
    obj.board_size = 4; obj.num_ranks = 8; obj.num_boards = 2
    obj.brank = 0; obj.twin_rank = 4; obj.board = 0
    obj._overlap_enabled = True; obj._ev_pos = 0
    obj._ev_routed_pool = [FakeEvent('r%d' % i) for i in range(256)]
    obj._ev_comb_pool = [FakeEvent('c%d' % i) for i in range(256)]
    obj._side_stream = FakeStream('side')
    obj._sym_ptr = 0x100000; obj._flags_off = 0x80000; obj._capA = 98304
    obj._meta_off = 0x80000 + 64 * 4
    obj._peer_ptrs_dev = _fixed_tensor(0x700000, (4,), TORCH.int64)
    obj._epoch = _fixed_tensor(0x600000, (1,), TORCH.int64)
    obj._bad_meta = _fixed_tensor(0x500000, (), TORCH.int64)
    obj._bad_combine = _fixed_tensor(0x500100, (), TORCH.int64)
    obj._bad_wait = _fixed_tensor(0x500200, (), TORCH.int64)
    obj._direct_alloc = bool(with_direct)
    obj._direct_local_off = 0x1000000; obj._direct_relay_off = 0x2000000
    obj._direct_slot_stride = 10304; obj._direct_n_max = 192; obj._direct_ext_off = 10272
    obj._sym_bytes = 0x4000000; obj._rank_idx = 0
    obj.group = FakeGroup('grp')
    return obj


OLD_C_NAMES = ('ub_t1_combine_pack', 'ub_copy_segments', 'ub_signal_auto', 'ub_wait_auto',
               'ub_ep_d2d_copy_async', 'ub_tn_combine_prep', 'ub_t1_combine_twin',
               'ub_tn_combine_final')
DIRECT_C_NAMES = ('ub_tn_combine_direct', 'ub_signal_auto', 'ub_tn_relay_reduce',
                  'ub_tn_combine_final_direct', 'ub_direct_error_scan')


def _meta(c, direct=False):
    m = dict(static=True, fast_tn=True, cache=c, pos_pad=_fixed_tensor(0x900000, (3329, 5120), TORCH.bfloat16),
             order_back=c['comb_idx'], comb_idx=c['comb_idx'], rs_back=c['rs_back'],
             valid_back=c['valid_back'], rem_valid_pad=_fixed_tensor(0x900100, (192,), TORCH.bool),
             rem_tok_pad=_fixed_tensor(0x900200, (192,), TORCH.int64),
             T=32, K=6, n=192, H=5120, M=5376)
    if direct:
        m['direct'] = True
    return m


class _Handle:
    def __init__(self, meta):
        self.meta = meta


def test_direct_sequence():
    c = _full_cache()
    log = ACTIVE_LOG
    log.clear()
    DEEP_EP._C = _make_c(DIRECT_C_NAMES, log)
    obj = _make_obj(NEW_MOD, c, log, with_direct=True)
    meta = _meta(c, direct=True)
    x = _fixed_tensor(0x40000000, (3329, 5120), TORCH.bfloat16)
    old_env = os.environ.get('UB950_EP_COMBINE_DIRECT')
    os.environ['UB950_EP_COMBINE_DIRECT'] = '1'
    try:
        state = obj.combine_begin(x, _Handle(meta))
        names = [e[0] for e in log]
        check('begin_direct_kind', state is not None and state.get('kind') == 'tn' and state.get('direct') is True, repr(state.get('kind') if state else None))
        check('begin_direct_order', names == ['event.record', 'stream.wait_event', 'ub_tn_combine_direct',
              'ub_signal_auto', 'ub_tn_relay_reduce', 'all_to_all_single', 'event.record'], repr(names))
        cd = log[2][1]
        check('combine_direct_args', len(cd) == 19,
              'len=%d %r' % (len(cd), cd))
        check('combine_direct_arg_values',
              cd[0] == x.data_ptr() and cd[1] == c['comb_idx'].data_ptr()
              and cd[2] == c['valid_back'].data_ptr() and cd[3] == c['rid_back'].data_ptr()
              and cd[4] == c['kind_back'].data_ptr() and cd[5] == obj._peer_ptrs_dev.data_ptr()
              and cd[6] == obj._direct_local_off and cd[7] == obj._direct_relay_off
              and cd[8:16] == (896, 192, 5120, 5376, 224, 3329, 0, 4)
              and cd[16] == c['bad_route'].data_ptr() and cd[17] == obj._epoch.data_ptr()
              and cd[18] == 56, repr(cd))
        sig = log[3][1]
        check('signal_auto_args', sig == (obj._peer_ptrs_dev.data_ptr(), obj._flags_off, 0, 4, obj._epoch.data_ptr()), repr(sig))
        rr = log[4][1]
        check('relay_reduce_args', len(rr) == 16, 'len=%d %r' % (len(rr), rr))
        check('relay_reduce_arg_values',
              rr[0] == obj._sym_ptr + obj._direct_relay_off and rr[1] == c['twin_need'].data_ptr()
              and rr[2] == c['recv_idx_view'].data_ptr()
              and rr[3] == obj._sym_ptr + obj._flags_off and rr[4] == obj._epoch.data_ptr()
              and rr[5] == c['relay_part'].data_ptr() and rr[6] == c['relay_err'].data_ptr()
              and rr[7:] == (32, 6, 192, 5120, 4, 416, 52, 1, NEW_MOD._DIRECT_WAIT_MAX_SPINS), repr(rr))
        a2a = log[5]
        check('direct_a2a_args',
              a2a[1] == c['remote_part'].data_ptr() and a2a[2] == c['relay_part'].data_ptr()
              and a2a[3] == (0, 0, 0, 0, 33, 0, 0, 0) and a2a[4] == a2a[3] and a2a[5] == 'grp', repr(a2a))
        log.clear()
        out = obj.combine_end(state, None)
        names = [e[0] for e in log]
        check('end_direct_order', names == ['stream.wait_event', 'ub_tn_combine_final_direct',
              'ub_direct_error_scan'], repr(names))
        fd = log[1][1]
        check('final_direct_args', len(fd) == 13, 'len=%d %r' % (len(fd), fd))
        check('final_direct_arg_values',
              fd[0] == obj._sym_ptr + obj._direct_local_off and fd[1] == c['route_kind'].data_ptr()
              and fd[2] == c['remote_part'].data_ptr() and fd[3] == 0
              and fd[4] == c['y_out'].data_ptr() and fd[5] == obj._epoch.data_ptr()
              and fd[6] == c['token_err'].data_ptr()
              and fd[7:] == (32, 6, 192, 5120, 0, 1280), repr(fd))
        es = log[2][1]
        check('error_scan_args',
              es == (c['token_err'].data_ptr(), c['relay_err'].data_ptr(), 32, obj._bad_combine.data_ptr(),
                     c['bad_route'].data_ptr(), 896),
              repr(es))
        # non-overlapped combine() direct path
        log.clear()
        out2 = obj.combine(x, _Handle(meta), bias=None)
        names = [e[0] for e in log]
        check('combine_direct_order', names == ['ub_tn_combine_direct', 'ub_signal_auto', 'ub_tn_relay_reduce',
              'all_to_all_single', 'ub_tn_combine_final_direct', 'ub_direct_error_scan'], repr(names))
    finally:
        if old_env is None:
            os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
        else:
            os.environ['UB950_EP_COMBINE_DIRECT'] = old_env


def _run_old_flow(mod, env_val, direct_meta=False, direct_cache=False):
    c = _full_cache() if direct_cache else _old_cache()
    log = ACTIVE_LOG
    log.clear()
    DEEP_EP._C = _make_c(OLD_C_NAMES + DIRECT_C_NAMES, log)
    obj = _make_obj(mod, c, log, with_direct=True)
    meta = _meta(c, direct=direct_meta)
    x = _fixed_tensor(0x40000000, (3329, 5120), TORCH.bfloat16)
    handle = _Handle(meta)
    old_env = os.environ.get('UB950_EP_COMBINE_DIRECT')
    if env_val is None:
        os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
    else:
        os.environ['UB950_EP_COMBINE_DIRECT'] = env_val
    try:
        state = obj.combine_begin(x, handle)
        out = obj.combine_end(state, None)
        obj2 = _make_obj(mod, c, log, with_direct=True)
        out2 = obj2.combine(x, handle, bias=None)
    finally:
        if old_env is None:
            os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
        else:
            os.environ['UB950_EP_COMBINE_DIRECT'] = old_env
    return list(log), state


def test_old_path_equivalence():
    log_b, st_b = _run_old_flow(BASE_MOD, None)
    log_n, st_n = _run_old_flow(NEW_MOD, None)
    check('old_path_trace_identical_env_unset', log_b == log_n, 'baseline_len=%d patched_len=%d' % (len(log_b), len(log_n)))
    check('old_path_state_identical', set(st_b) == set(st_n) and st_b.get('kind') == st_n.get('kind') and 'direct' not in st_n, repr((sorted(st_b), sorted(st_n))))
    log_b0, _ = _run_old_flow(BASE_MOD, '0')
    log_n0, _ = _run_old_flow(NEW_MOD, '0')
    check('old_path_trace_identical_env0', log_b0 == log_n0, 'baseline_len=%d patched_len=%d' % (len(log_b0), len(log_n0)))
    # env=1 but meta without direct / cache without direct_ready -> old path fallback
    log_fb, st_fb = _run_old_flow(NEW_MOD, '1', direct_meta=False, direct_cache=False)
    check('fallback_no_meta_direct', log_fb == log_b and 'direct' not in st_fb, 'fallback_len=%d' % len(log_fb))
    # env toggled on but dispatch meta lacks direct flag, even with a direct-capable cache
    log_fb2, st_fb2 = _run_old_flow(NEW_MOD, '1', direct_meta=False, direct_cache=True)
    check('fallback_meta_flag_missing', log_fb2[:len(log_b)] == log_b and 'direct' not in st_fb2, 'fallback2_len=%d' % len(log_fb2))


# --------------------------------------------------------------------------- dispatch metadata sequence
DISPATCH_C_NAMES = ('ub_tn_dispatch_prep', 'ub_tn_dispatch_meta', 'ub_t1_dispatch_copy',
                    'ub_t1_dispatch_push', 'ub_signal_auto', 'ub_wait_auto', 'ub_ep_d2d_copy_async',
                    'ub_tn_recv_meta', 'ub_tn_direct_dispatch_sender', 'ub_tn_direct_dispatch_expand',
                    'ub_direct_back_meta', 'ub_t1_gather_rows', 'ub_t1_scatter_rows')


def _dispatch_cache(direct=False, ptr_base=0x30000000):
    p = ptr_base
    def nt(shape=(), dtype=None):
        nonlocal p
        t = _fixed_tensor(p, shape, dtype)
        p += 0x1000
        return t
    T, K, H, M, n, m_recv = 32, 6, 5120, 5376, 192, 896
    m_pad_max = 52 * 64
    c = dict(fast_tn=True, T=T, K=K, H=H, M=M, n=n, m_recv=m_recv, m_rows=m_pad_max + 1,
             C=224, S=4, E_r=52, E_half=208, align=64, m_pad_max=m_pad_max, cap_tier='margin124')
    c.update(
        hand_compact=nt((4096,), TORCH.int32), own=nt((n, M), TORCH.bfloat16),
        rem_valid=nt((n,), TORCH.bool), rem_tok=nt((n,), TORCH.int64),
        recv_compact=nt((4096,), TORCH.int32), compact_splits=[0, 0, 0, 0, 4096, 0, 0, 0],
        recv_x_view=nt((T, H), TORCH.bfloat16), recv_idx_view=nt((n,), TORCH.int64),
        recv_w_view=nt((n,), TORCH.float32), recv_hand=nt((n, M), TORCH.bfloat16),
        rows_order=nt((2 * n,), TORCH.int32), cum_fast=nt((4,), TORCH.int64),
        counts_dst=nt((4,), TORCH.int64), rows_sorted=nt((2 * n, M), TORCH.bfloat16),
        recv_pad=nt((m_recv, M), TORCH.bfloat16), meta_buf=nt((4, 8), TORCH.int64),
        meta_pack=nt((4096,), TORCH.uint8), rw_pad=nt((m_pad_max + 1,), TORCH.float32),
        perm=nt((m_recv,), TORCH.int64), gathered=nt((m_recv, H), TORCH.bfloat16),
        pos_pad=nt((m_recv,), TORCH.int64), psum=nt((52,), TORCH.int32),
        counts=nt((52,), TORCH.int32),
        order_back=nt((m_recv,), TORCH.int64), comb_idx=nt((m_recv,), TORCH.int64),
        rs_back=nt((m_recv, 4), TORCH.int32), valid_back=nt((m_recv,), TORCH.bool),
    )
    if direct:
        c.update(route_kind=nt((n,), TORCH.uint8), twin_need=nt((n,), TORCH.uint8),
                 rid_back=nt((m_recv,), TORCH.int32), kind_back=nt((m_recv,), TORCH.int32),
                 direct_ready=True)
    return c


def _run_dispatch(mod, env_val, direct=False):
    FakeTensor._next_ptr = 0x60000000
    c = _dispatch_cache(direct=direct)
    log = ACTIVE_LOG
    log.clear()
    DEEP_EP._C = _make_c(DISPATCH_C_NAMES, log)
    obj = _make_obj(mod, c, log, with_direct=True)
    obj._sym_M = 5376
    obj.use_fp8_dispatch = False
    obj._pad_over = _fixed_tensor(0x510000, (), TORCH.int32)
    obj._cap_over = _fixed_tensor(0x510100, (), TORCH.int64)
    obj._bad_meta = _fixed_tensor(0x510200, (), TORCH.int64)
    obj._get_static_cache = lambda *a: c
    x = _fixed_tensor(0x40000000, (32, 5120), TORCH.bfloat16)
    ti = _fixed_tensor(0x400100, (32, 6), TORCH.int64)
    tw = _fixed_tensor(0x400200, (32, 6), TORCH.float32)
    old_env = os.environ.get('UB950_EP_COMBINE_DIRECT')
    if env_val is None:
        os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
    else:
        os.environ['UB950_EP_COMBINE_DIRECT'] = env_val
    try:
        ov = obj._dispatch_static_tn(x, ti, tw, None, 416, 64, 0)
        res = ov.current_stream_wait()
        meta = res[3].meta
    finally:
        if old_env is None:
            os.environ.pop('UB950_EP_COMBINE_DIRECT', None)
        else:
            os.environ['UB950_EP_COMBINE_DIRECT'] = old_env
    return list(log), meta, c


def test_dispatch_sequence():
    log_b, meta_b, _cb = _run_dispatch(BASE_MOD, None)
    log_n, meta_n, _cn = _run_dispatch(NEW_MOD, None)
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(log_b, log_n)) if a != b]
    check('dispatch_old_trace_identical', log_b == log_n, 'baseline_len=%d patched_len=%d diff=%r' % (len(log_b), len(log_n), diff[:2]))
    check('dispatch_old_meta_no_direct_key', 'direct' not in meta_b and 'direct' not in meta_n,
          repr((sorted(meta_b), sorted(meta_n))))
    names_b = [e[0] for e in log_b]
    check('dispatch_old_order', names_b == ['ub_tn_dispatch_prep', 'all_to_all_single', 'ub_tn_dispatch_prep',
          'ub_tn_dispatch_meta', 'ub_t1_dispatch_copy', 'ub_t1_dispatch_push', 'ub_signal_auto',
          'ub_wait_auto', 'ub_ep_d2d_copy_async', 'ub_ep_d2d_copy_async', 'ub_tn_recv_meta',
          'ub_t1_gather_rows', 'ub_t1_scatter_rows'], repr(names_b))
    log_d, meta_d, c = _run_dispatch(NEW_MOD, '1', direct=True)
    names_d = [e[0] for e in log_d]
    check('dispatch_direct_order', names_d == ['ub_tn_dispatch_prep', 'ub_tn_direct_dispatch_sender',
          'all_to_all_single', 'ub_tn_dispatch_prep', 'ub_tn_direct_dispatch_expand',
          'ub_tn_dispatch_meta', 'ub_t1_dispatch_copy', 'ub_t1_dispatch_push', 'ub_signal_auto',
          'ub_wait_auto', 'ub_ep_d2d_copy_async', 'ub_ep_d2d_copy_async', 'ub_tn_recv_meta',
          'ub_direct_back_meta', 'ub_t1_gather_rows', 'ub_t1_scatter_rows'], repr(names_d))
    dp1 = log_d[0][1]
    dp2 = log_d[3][1]
    check('dispatch_old_prep_contract_kept', len(dp1) == 18 and len(dp2) == 18, repr((len(dp1), len(dp2))))
    ds = log_d[1][1]
    check('dispatch_direct_sender_args',
          len(ds) == 13 and ds[0] == _fixed_tensor(0x400100, (32, 6), TORCH.int64).data_ptr()
          and ds[1] == c['own'].data_ptr() and ds[2] == c['route_kind'].data_ptr()
          and ds[3:] == (192, 6, 32, 5120, 5376, 416, 52, 0, 4, 56), repr(ds))
    de = log_d[4][1]
    check('dispatch_direct_expand_args',
          len(de) == 13 and de[0] == c['recv_idx_view'].data_ptr()
          and de[1] == c['recv_hand'].data_ptr() and de[2] == c['twin_need'].data_ptr()
          and de[3:] == (192, 6, 32, 5120, 5376, 416, 52, -2, 4, 56), repr(de))
    rmd = log_d[13][1]
    check('direct_back_meta_args',
          len(rmd) == 10 and rmd[0] == c['recv_pad'].data_ptr() and rmd[1] == c['perm'].data_ptr()
          and rmd[2] == c['order_back'].data_ptr() and rmd[3] == c['valid_back'].data_ptr()
          and rmd[4] == c['rid_back'].data_ptr() and rmd[5] == c['kind_back'].data_ptr()
          and rmd[6:] == (896, 192, 5120, 5376), repr(rmd))
    check('dispatch_direct_meta_flag', meta_d.get('direct') is True, repr(sorted(meta_d)))


# --------------------------------------------------------------------------- AST old-path audit
def _methods(path):
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'UBMemEPBuffer':
            for n in node.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    seg = ast.get_source_segment(src, n)
                    out[n.name] = textwrap.dedent(seg).strip()
    return out


def test_ast_audit():
    bm = _methods(BASE)
    nm = _methods(NEW)
    allowed_changed = {
        '__init__', 'destroy', '_alloc_sym', '_get_static_cache', 'check_capacity_overflow',
        'capacity_report', 'combine', '_dispatch_static_tn', 'combine_begin', 'combine_end',
    }
    unexpected = [k for k in bm if k in nm and bm[k] != nm[k] and k not in allowed_changed]
    check('ast_no_unexpected_changed_methods', not unexpected, repr(unexpected))
    check('ast_new_direct_methods_added',
          all(k in nm for k in ('_plan_direct_sym', '_enable_direct_sym', '_direct_cache_guard',
                                '_attach_direct_cache', '_direct_meta_ready', '_direct_combine_ready',
                                '_combine_side_direct_tn', '_combine_final_direct_tn', '_combine_direct_tn')))
    unchanged_heavy = [k for k in ('_fence', '_combine_side_tn', '_combine_side_t1', '_combine_final_tn',
                                   '_combine_final_t1', '_combine_static_t1', '_combine_static_tn',
                                   '_combine_static', '_dispatch_static', '_dispatch_static_t1',
                                   '_dispatch_dynamic', '_combine_side_dyn', '_combine_final_dyn',
                                   '_row_len', '_twin_splits', '_seg_copy', '_copy_segments_raw') if k in bm]
    check('ast_heavy_old_methods_byte_identical', all(bm[k] == nm[k] for k in unchanged_heavy),
          'checked=%d' % len(unchanged_heavy))
    # old call statements retained verbatim (line-wise subsequence) in changed old-path methods
    def lines(s):
        return [x.strip() for x in s.splitlines() if x.strip()]
    must_keep = {
        '_alloc_sym': ['num_bytes = num_rows * M * 2',
                       'sym_ptr = int(_C.ub_ep_alloc(num_bytes, True))',
                       'self._flags_off = (capA + capB) * M * 2',
                       'self._meta_off = self._flags_off + 64 * self.board_size',
                       'self._peer_ptrs_dev = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)',
                       '_C.ub_ep_prewarm()'],
        'combine': ['return self._combine_static_tn(x, meta, bias)'],
        'combine_begin': ['self._combine_side_tn(x, meta)', 'self._combine_side_t1(x, meta)',
                          'ev_routed.record(main)', 'self._side_stream.wait_event(ev_routed)',
                          'ev_comb.record(self._side_stream)', 'return state'],
        'combine_end': ['return self._combine_final_tn(state["meta"], bias)',
                        'return self._combine_final_t1(state["meta"], bias)'],
        '_dispatch_static_tn': ['n, K, T, H, M, E, E_r, E_half, self.board, S, min(self._NBLOCKS, n))',
                               'm_recv, S, C, E_r, E_half, self.brank, align, m_pad_max, H, M)'],
        'check_capacity_overflow': ["info = {'capacity': 0, 'pad': 0, 'bad_meta': 0, 'bad_combine': 0, 'bad_wait': 0}",
                                   "raise RuntimeError('UBMemEPBuffer capacity/pad/metadata overflow: %s' % info)",
                                   'self._cap_over.zero_()', 'self._bad_meta.zero_()'],
        '_get_static_cache': ['self._maybe_attach_direct_cache(dev, c)'],
    }
    ok = True
    missing = []
    for name, needles in must_keep.items():
        src = '\n'.join(lines(nm[name]))
        for needle in needles:
            if needle not in src:
                ok = False
                missing.append((name, needle))
    check('ast_old_call_statements_preserved', ok, repr(missing))
    # direct calls appear only in direct-gated methods
    direct_markers = ('_combine_side_direct_tn', '_combine_final_direct_tn', '_combine_direct_tn',
                      'ub_tn_combine_direct', 'ub_tn_relay_reduce', 'ub_tn_combine_final_direct',
                      'ub_direct_back_meta', 'ub_tn_direct_dispatch_sender',
                      'ub_tn_direct_dispatch_expand', 'ub_direct_error_scan',
                      '_attach_direct_cache')
    allowed_direct = {'__init__', 'destroy', '_alloc_sym', '_get_static_cache', 'capacity_report',
                      'combine', '_dispatch_static_tn', 'combine_begin', 'combine_end',
                      '_plan_direct_sym', '_enable_direct_sym', '_direct_cache_guard',
                      '_attach_direct_cache', '_maybe_attach_direct_cache', '_direct_meta_ready',
                      '_direct_combine_ready', '_combine_side_direct_tn', '_combine_final_direct_tn',
                      '_combine_direct_tn'}
    bad = [k for k in nm if k not in allowed_direct and any(x in nm[k] for x in direct_markers)]
    check('ast_direct_markers_only_in_new_paths', not bad, repr(bad))


def main():
    test_layout()
    test_guards()
    test_env()
    test_plan()
    test_overflow()
    test_direct_cache_setup()
    test_alloc_old_path()
    test_direct_sequence()
    test_old_path_equivalence()
    test_dispatch_sequence()
    test_ast_audit()
    print('HOST_CHECKS verdict=PASS total=%d failed=0' % len(CHECKS))


if __name__ == '__main__':
    main()
