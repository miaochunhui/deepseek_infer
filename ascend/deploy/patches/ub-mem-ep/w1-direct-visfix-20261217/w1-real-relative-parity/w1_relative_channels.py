#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-safe channel/overflow readers shared by the W1 relative parity worker and selftest.

Reads UBMemEPBuffer._static_cache per-cache token_err/relay_err/bad_route tensors and
validates check_capacity_overflow payloads (bad_combine/bad_wait included).
No torch import at module import time; eager reads only after caller synchronizes."""
from __future__ import annotations
CACHE_CHANNEL_FIELDS = ('token_err', 'relay_err', 'bad_route')


def static_cache_entries(buf):
    if buf is None:
        return []
    for attr in ('_static_cache', 'static_cache'):
        try:
            sc = getattr(buf, attr, None)
        except Exception:
            sc = None
        if isinstance(sc, dict):
            out = []
            for k, v in sc.items():
                if isinstance(v, dict):
                    out.append((attr, k, v))
            return out
    return []


def _has_channel_fields(c):
    return isinstance(c, dict) and any(c.get(n) is not None for n in CACHE_CHANNEL_FIELDS)


def _cache_label(key, idx):
    if isinstance(key, (tuple, list)) and len(key) >= 5:
        return 'T%s_K%s_E%s_H%s' % (key[1], key[2], key[3], key[5] if len(key) > 5 else '?')
    return 'cache%d' % idx


def _tensor_meta(t):
    out = {'present': t is not None}
    if t is None:
        return out
    dt = getattr(t, 'dtype', None)
    if dt is not None:
        out['dtype'] = str(dt)
    sh = getattr(t, 'shape', None)
    if sh is not None:
        try:
            out['shape'] = [int(x) for x in sh]
        except Exception:
            out['shape'] = str(sh)
    return out


def _find_field(buf, cache, field):
    for n in (field, '_' + field):
        if isinstance(cache, dict) and cache.get(n) is not None:
            return cache.get(n), 'cache.%s' % n
    if buf is not None:
        for n in (field, '_' + field):
            try:
                t = getattr(buf, n, None)
            except Exception:
                t = None
            if t is not None:
                return t, 'buffer.%s' % n
    return None, None


def channel_tensor_read(t, field, mode='eager'):
    rec = _tensor_meta(t)
    rec.update({'field': field, 'unavailable': t is None, 'sync_skipped': False, 'available': False})
    if t is None:
        return rec
    if mode != 'eager':
        rec.update({'sync_skipped': True, 'available': True, 'nonzero': None,
                    'indices': None, 'sum': None, 'values': None})
        return rec
    try:
        x = t.detach() if hasattr(t, 'detach') else t
        x = x.cpu() if hasattr(x, 'cpu') else x
        vals = [int(v) for v in (x.tolist() if hasattr(x, 'tolist') else list(x))]
    except Exception as exc:
        rec.update({'unavailable': True, 'error': repr(exc)})
        return rec
    nz = [i for i, v in enumerate(vals) if v != 0]
    rec.update({'available': True, 'nonzero': len(nz), 'indices': nz[:16],
                'indices_truncated': len(nz) > 16, 'len': len(vals), 'sum': int(sum(vals))})
    if field in ('token_err', 'relay_err'):
        rec['values'] = vals
    return rec


def probe_cache_channels(buf, mode='eager'):
    entries = static_cache_entries(buf)
    caches = []
    present_any = {f: False for f in CACHE_CHANNEL_FIELDS}
    nonzero_any = {f: 0 for f in CACHE_CHANNEL_FIELDS}
    sync_skipped = False
    for idx, (attr, key, c) in enumerate(entries):
        rec = {'cache_index': idx, 'cache_attr': attr,
               'cache_key': [str(x) for x in key] if isinstance(key, (tuple, list)) else str(key),
               'label': _cache_label(key, idx), 'T': c.get('T'), 'K': c.get('K'),
               'E': c.get('E'), 'H': c.get('H'), 'm_recv': c.get('m_recv'), 'n': c.get('n'),
               'direct_ready': bool(c.get('direct_ready', False)),
               'direct_guard_reason': str(c.get('direct_guard_reason', '') or ''),
               'fields': {}, 'unavailable': [], 'sync_skipped': False}
        avail = 0
        for field in CACHE_CHANNEL_FIELDS:
            t, src = _find_field(buf, c, field)
            fr = channel_tensor_read(t, field, mode)
            if src is not None and fr.get('present'):
                fr['source'] = src
            if fr.get('present'):
                present_any[field] = True
            else:
                rec['unavailable'].append(field)
            if fr.get('sync_skipped'):
                rec['sync_skipped'] = True
                sync_skipped = True
            if fr.get('available'):
                avail += 1
            if isinstance(fr.get('nonzero'), int):
                nonzero_any[field] = max(nonzero_any[field], int(fr['nonzero']))
            rec['fields'][field] = fr
        rec['breakdown_available'] = (avail == len(CACHE_CHANNEL_FIELDS) and not rec['unavailable'])
        caches.append(rec)
    summary = {'cache_count': len(caches), 'mode': mode,
               'unavailable_all': [f for f in CACHE_CHANNEL_FIELDS if not present_any[f]],
               'present_fields': {f: bool(present_any[f]) for f in CACHE_CHANNEL_FIELDS},
               'nonzero_by_field': {f: int(nonzero_any[f]) for f in CACHE_CHANNEL_FIELDS},
               'direct_caches': [c['label'] for c in caches if c.get('direct_ready')],
               'sync_skipped': bool(sync_skipped)}
    direct = [c for c in caches if c.get('direct_ready')]
    breakdown_available = all(c.get('breakdown_available') for c in direct) if direct else any(c.get('breakdown_available') for c in caches)
    return {'mode': mode, 'cache_count': len(caches), 'caches': caches, 'summary': summary,
            'breakdown_available': bool(breakdown_available),
            'unavailable_all': summary['unavailable_all'], 'sync_skipped': bool(sync_skipped)}


def validate_channels(arm, cc):
    """Return (ok, summary, errors). arm is 'old' or 'direct'."""
    errs = []
    if not isinstance(cc, dict):
        return False, {}, ['cache_channels missing']
    summary = cc.get('summary') or {}
    caches = cc.get('caches') or []
    if not caches:
        errs.append('cache_channels.caches empty')
    direct = [c for c in caches if c.get('direct_ready')]
    if arm == 'direct':
        if not direct:
            errs.append('direct arm has no direct_ready cache')
        for c in direct:
            for f in CACHE_CHANNEL_FIELDS:
                fr = (c.get('fields') or {}).get(f) or {}
                if not fr.get('present') or not fr.get('available'):
                    errs.append('direct cache %s missing/unavailable %s' % (c.get('label'), f))
                elif not isinstance(fr.get('nonzero'), int):
                    errs.append('direct cache %s %s nonzero not int' % (c.get('label'), f))
                elif fr.get('nonzero') != 0:
                    errs.append('direct cache %s %s nonzero=%r' % (c.get('label'), f, fr.get('nonzero')))
            if c.get('direct_guard_reason'):
                errs.append('direct cache %s guard_reason=%r' % (c.get('label'), c.get('direct_guard_reason')))
            if cc.get('sync_skipped') or c.get('sync_skipped'):
                errs.append('direct cache %s sync_skipped in eager read' % c.get('label'))
    else:
        for c in caches:
            for f in CACHE_CHANNEL_FIELDS:
                fr = (c.get('fields') or {}).get(f) or {}
                if isinstance(fr.get('nonzero'), int) and fr.get('nonzero') != 0:
                    errs.append('old cache %s %s nonzero=%r' % (c.get('label'), f, fr.get('nonzero')))
        if direct:
            errs.append('old arm unexpectedly has direct_ready cache')
    nz = summary.get('nonzero_by_field') or {}
    out = {'cache_count': len(caches), 'direct_caches': summary.get('direct_caches') or [],
           'present_fields': summary.get('present_fields') or {},
           'unavailable_all': summary.get('unavailable_all') or [],
           'token_err_nonzero': nz.get('token_err'), 'relay_err_nonzero': nz.get('relay_err'),
           'bad_route_nonzero': nz.get('bad_route'), 'sync_skipped': bool(cc.get('sync_skipped')),
           'ok': not errs, 'errors': errs}
    return (not errs), out, errs


def validate_overflow_payload(infos, errors, n_buffers, arm):
    errs = list(errors or [])
    if n_buffers <= 0:
        errs.append('no UBMemEPBuffer found')
    if not infos:
        errs.append('no overflow readings')
    maxv = {'capacity': -1, 'pad': -1, 'bad_meta': -1, 'bad_combine': None, 'bad_wait': None}
    for i, info in enumerate(infos or []):
        if not isinstance(info, dict):
            errs.append('buffer%d overflow payload not dict: %r' % (i, info))
            continue
        if not all(k in info for k in ('capacity', 'pad', 'bad_meta')):
            errs.append('buffer%d overflow payload missing keys: %r' % (i, info))
            continue
        for k in ('capacity', 'pad', 'bad_meta'):
            try:
                v = int(info[k])
            except (TypeError, ValueError):
                errs.append('buffer%d non-int %s: %r' % (i, k, info[k]))
                continue
            if v < 0:
                errs.append('buffer%d negative %s: %r' % (i, k, v))
            maxv[k] = max(maxv[k], v)
        for k in ('bad_combine', 'bad_wait'):
            if k not in info or info.get(k) is None:
                if arm == 'direct':
                    errs.append('buffer%d missing %s (direct arm)' % (i, k))
                continue
            try:
                v = int(info[k])
            except (TypeError, ValueError):
                errs.append('buffer%d non-int %s: %r' % (i, k, info[k]))
                continue
            if v < 0:
                errs.append('buffer%d negative %s: %r' % (i, k, v))
            maxv[k] = v if maxv[k] is None else max(maxv[k], v)
    if n_buffers > 0 and not errs:
        for k in ('capacity', 'pad', 'bad_meta'):
            if maxv[k] < 0:
                errs.append('overflow maxima missing %s' % k)
    out = {'n_buffers': n_buffers, 'errors': errs, 'buffers': infos or []}
    out.update(maxv)
    return out
