#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2 error_scan v2 device runner (env=0 old scalar vs env=1 v2 MTE2+SIMT).

Runs on a real NPU host against the isolated fork rebuilt by
build_w2_error_scan_isolated.sh.  Covers:
  - env UB950_EP_ERROR_SCAN_V2=0/1 arm selection via the fork's own Python gate;
  - byte-safe kernel parity: all cases/steps, bad_combine init + monotonic
    accumulation, token_err/relay_err/bad_route channels, T/m_recv boundaries,
    zero-add no-write, consecutive multi-step, negative values / non-0/1 counts,
    negative T/m_recv, guard canaries around all in/out buffers and oracle match;
  - kernel-level benchmark: torch_npu profiler Text kernel_details.csv device
    duration (primary) + synchronized wall batch per launch (secondary).
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w2_error_scan_cases as C  # noqa: E402
import w2_error_scan_profiler as P  # noqa: E402

SCHEMA = 'w2-error-scan-device-runner-v1'
KERNEL_OLD = 'ub_direct_error_scan_kernel'
KERNEL_NEW = 'ub_direct_error_scan_v2_kernel'
API_OLD = 'ub_direct_error_scan'
API_NEW = 'ub_direct_error_scan_v2'
BENCH_GEOMS = (
    dict(name='model_T32_M896', T=32, m_recv=896, token='all_one', relay='all_one', route='all_one', seed=9001),
    dict(name='chunk_T2049_M2049', T=2049, m_recv=2049, token='sparse', relay='illegal', route='sparse', seed=9002),
    dict(name='large_T5000_M4099', T=5000, m_recv=4099, token='neg_mix', relay='sparse', route='illegal', seed=9003),
)
INT32_SENTINEL = -305419896  # -0x12345678
DEVICE_INDEX = 0
INT64_LEFT_SENTINEL = 1234567890123456789
INT64_RIGHT_SENTINEL = -1234567890123456789
GUARD = 8
BC_GUARD_LEFT = 2
BC_GUARD_RIGHT = 3


def truthy(v):
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


def fail(label, env, reason, rc=1):
    print('W2_ERROR_SCAN_ARM label=%s env=%s verdict=FAIL reason=%s' % (label, env, reason))
    return rc


def init_npu_context(torch, torch_npu):
    """Explicitly bind an ACL context to this thread before any _C/deep_jit call."""
    del torch_npu  # import side effect registers torch.npu
    if not hasattr(torch, 'npu') or not callable(getattr(torch.npu, 'set_device', None)):
        raise RuntimeError('torch.npu.set_device unavailable')
    torch.npu.set_device(DEVICE_INDEX)
    cur = DEVICE_INDEX
    cur_fn = getattr(torch.npu, 'current_device', None)
    if callable(cur_fn):
        cur = int(cur_fn())
        if cur != DEVICE_INDEX:
            raise RuntimeError('context device=%d want=%d' % (cur, DEVICE_INDEX))
    return dict(device=DEVICE_INDEX, method='torch.npu.set_device', current_device=cur, ok=True)


def check_env(env):
    raw = os.environ.get(C.ENV_VAR, '')
    if env == 0 and truthy(raw):
        return 'env0 requires %s off/0 (got %r)' % (C.ENV_VAR, raw)
    if env == 1 and not truthy(raw):
        return 'env1 requires %s=1 (got %r)' % (C.ENV_VAR, raw)
    direct = os.environ.get('UB950_EP_COMBINE_DIRECT', '')
    if not truthy(direct):
        return 'UB950_EP_COMBINE_DIRECT=1 required (got %r)' % direct
    return ''


def check_fork_pins(fork, pins_file):
    want = dict(
        py=C.CANDIDATE['py_sha'],
        direct=C.CANDIDATE['direct_sha'],
        probe=C.CANDIDATE['probe_sha'],
        tn=C.PIN_BASE['tn'],
        t1=C.PIN_BASE['t1'],
        layout=C.PIN_BASE['layout'],
        scatter=C.PIN_BASE['scatter'],
    )
    observed = {}
    for key, rel in C.REGISTRY_PATHS.items():
        p = os.path.join(fork, rel)
        if not os.path.isfile(p):
            return None, 'missing %s (%s)' % (key, p)
        got = C.sha256_file(p)
        observed[key] = got
        if got != want[key]:
            return None, 'pin mismatch %s got=%s want=%s' % (key, got, want[key])
    if not pins_file or not os.path.isfile(pins_file):
        return None, 'pins file missing: %s' % pins_file
    try:
        pins = json.load(open(pins_file, 'r', encoding='utf-8'))
    except Exception as exc:
        return None, 'pins parse error: %r' % (exc,)
    for key, jk in (('probe', 'probe_sha256'), ('direct', 'direct_sha256'),
                    ('py', 'py_sha256'), ('patch', 'patch_sha256')):
        if pins.get(jk) != (C.CANDIDATE['patch_sha'] if key == 'patch' else want[key]):
            return None, 'pins file %s=%r mismatch' % (jk, pins.get(jk))
    want_c = pins.get('c_so_sha256', '')
    if not want_c:
        return None, 'pins file missing c_so_sha256: %s' % pins_file
    c_files = []
    deep_ep_dir = os.path.join(fork, 'deep_ep')
    for name in sorted(os.listdir(deep_ep_dir)):
        if name.startswith('_C') and name.endswith('.so'):
            c_files.append(os.path.join(deep_ep_dir, name))
    if len(c_files) != 1:
        return None, 'expected exactly one _C*.so in fork deep_ep, got %d' % len(c_files)
    real = os.path.realpath(c_files[0])
    if not real.startswith(os.path.realpath(fork) + os.sep):
        return None, '_C.so resolves outside fork: %s' % real
    got_c = C.sha256_file(real)
    observed['c_so'] = got_c
    if got_c != want_c:
        return None, 'pin mismatch c_so got=%s want=%s' % (got_c, want_c)
    if pins.get('fork_path') and os.path.realpath(pins['fork_path']) != os.path.realpath(fork):
        return None, 'pins fork_path=%s != fork=%s' % (pins.get('fork_path'), fork)
    observed['patch'] = C.CANDIDATE['patch_sha']
    return observed, ''


def guarded_int32(arr, dev, torch):
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    full = np.full((GUARD + arr.size + GUARD,), INT32_SENTINEL, dtype=np.int32)
    full[GUARD:GUARD + arr.size] = arr
    t = torch.from_numpy(full).to(dev).contiguous()
    return t, int(t.data_ptr()) + GUARD * 4, arr


def bc_area_tensor(init, dev, torch):
    full = np.array([INT64_LEFT_SENTINEL, INT64_RIGHT_SENTINEL, int(init),
                     INT64_RIGHT_SENTINEL, INT64_LEFT_SENTINEL, INT64_RIGHT_SENTINEL], dtype=np.int64)
    t = torch.from_numpy(full).to(dev).contiguous()
    return t, int(t.data_ptr()) + BC_GUARD_LEFT * 8, full


def check_guarded_int32(t, arr, torch):
    full = t.detach().cpu().numpy()
    left = full[:GUARD]
    mid = full[GUARD:GUARD + arr.size]
    right = full[GUARD + arr.size:]
    ok = bool(np.all(left == INT32_SENTINEL) and np.all(right == INT32_SENTINEL))
    unchanged = bool(np.array_equal(mid, arr))
    return ok, unchanged


def kernel_bench(selected_api, scan_fn, env, label, out_dir, torch, args):
    """Profiled device kernel duration + synchronized wall batch per launch."""
    dev = torch.device('npu:0')
    bench_root = os.path.join(out_dir, 'bench')
    os.makedirs(bench_root, exist_ok=True)
    expected_kernel = KERNEL_NEW if env == 1 else KERNEL_OLD
    result = dict(schema='w2-error-scan-kernel-bench-v1', label=label, env=env,
                  selected_api=selected_api, expected_kernel=expected_kernel,
                  method='torch_npu.profiler Text kernel_details.csv Duration(us) primary; synchronized wall batch secondary',
                  profiler='CPU+NPU, Level1, AiCoreNone Text (fallback PipeUtilization), analyse_flag=True',
                  iters=int(args.bench_iters), batches=int(args.bench_batches),
                  warmup=int(args.bench_warmup), geometries=[], ok=True, errors=[])
    for g in BENCH_GEOMS:
        gres = dict(name=g['name'], T=g['T'], m_recv=g['m_recv'])
        try:
            token = C.make_values(g['token'], g['T'], g['seed'] + 11)
            relay = C.make_values(g['relay'], g['T'], g['seed'] + 23)
            route = C.make_values(g['route'], g['m_recv'], g['seed'] + 37)
            add = C.count_nonzero(token) + C.count_nonzero(relay) + C.count_nonzero(route)
            tok_d = torch.from_numpy(np.ascontiguousarray(token)).to(dev).contiguous()
            rel_d = torch.from_numpy(np.ascontiguousarray(relay)).to(dev).contiguous()
            rt_d = torch.from_numpy(np.ascontiguousarray(route)).to(dev).contiguous()
            bc_d = torch.zeros((1,), dtype=torch.int64, device=dev)
            tok_p, rel_p, rt_p, bc_p = int(tok_d.data_ptr()), int(rel_d.data_ptr()), int(rt_d.data_ptr()), int(bc_d.data_ptr())
            T, m_recv = int(g['T']), int(g['m_recv'])
            def launch():
                scan_fn(tok_p, rel_p, T, bc_p, rt_p, m_recv)
            # synchronized wall batch (includes host launch + sync overhead)
            for _ in range(args.bench_warmup):
                launch()
            torch.npu.synchronize()
            wall_vals = []
            for _ in range(args.bench_batches):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                for _ in range(args.bench_iters):
                    launch()
                torch.npu.synchronize()
                wall_vals.append((time.perf_counter() - t0) * 1e6 / args.bench_iters)
            wall_total = args.bench_warmup + args.bench_iters * args.bench_batches
            wall_actual = int(bc_d.item())
            wall_expected = add * wall_total
            gres['wall_sync_batch'] = dict(us_median=float(np.median(wall_vals)),
                                           us_min=float(min(wall_vals)),
                                           us_max=float(max(wall_vals)),
                                           values_us=wall_vals,
                                           total_launches=wall_total,
                                           actual_bad_combine=wall_actual,
                                           expected_bad_combine=wall_expected,
                                           parity_ok=bool(wall_actual == wall_expected),
                                           note='per launch, includes host launch + npu synchronize; secondary only')
            # profiled device kernel duration (primary)
            bc_d.zero_()
            torch.npu.synchronize()
            prof_dir = os.path.join(bench_root, 'prof_' + g['name'])
            if os.path.exists(prof_dir):
                shutil.rmtree(prof_dir)
            try:
                import torch_npu.profiler as npu_prof
                try:
                    exp = npu_prof._ExperimentalConfig(
                        export_type=[npu_prof.ExportType.Text],
                        profiler_level=npu_prof.ProfilerLevel.Level1,
                        aic_metrics=npu_prof.AiCMetrics.AiCoreNone,
                        l2_cache=False, mstx=False, op_attr=False,
                        data_simplification=True, record_op_args=False)
                    prof_kind = 'level1_aicnone_text'
                except Exception:
                    exp = npu_prof._ExperimentalConfig(
                        profiler_level=npu_prof.ProfilerLevel.Level1,
                        aic_metrics=npu_prof.AiCMetrics.PipeUtilization, l2_cache=False)
                    prof_kind = 'level1_pipeutilization_fallback'
                handler = npu_prof.tensorboard_trace_handler(str(prof_dir), worker_name='rank0',
                                                             analyse_flag=True, async_mode=False)
                prof = npu_prof.profile(
                    activities=[npu_prof.ProfilerActivity.CPU, npu_prof.ProfilerActivity.NPU],
                    on_trace_ready=handler, record_shapes=False, profile_memory=False,
                    with_stack=False, with_flops=False, with_modules=False,
                    experimental_config=exp)
                with prof:
                    for _ in range(args.bench_iters):
                        launch()
                    torch.npu.synchronize()
                prof_actual = int(bc_d.item())
                prof_expected = add * args.bench_iters
                stats = P.summarize_profile_dir(prof_dir, expected_kernel, expected_count=args.bench_iters)
                stats['profiler_config'] = prof_kind
                stats['actual_bad_combine'] = prof_actual
                stats['expected_bad_combine'] = prof_expected
                stats['parity_ok'] = bool(prof_actual == prof_expected)
                dst_csv = os.path.join(bench_root, g['name'] + '.kernel_details.csv')
                shutil.copyfile(stats['csv_path'], dst_csv)
                stats['saved_csv'] = os.path.abspath(dst_csv)
                gres['profiled'] = stats
                if not stats['parity_ok']:
                    result['ok'] = False
                    result['errors'].append('%s:profiled_parity' % g['name'])
            except Exception as exc:
                result['ok'] = False
                result['errors'].append('%s:profile_error:%s: %s' % (g['name'], type(exc).__name__, exc))
                gres['profiled'] = None
            if not gres['wall_sync_batch']['parity_ok']:
                result['ok'] = False
                result['errors'].append('%s:wall_parity' % g['name'])
        except Exception as exc:
            result['ok'] = False
            result['errors'].append('%s:setup_error:%s: %s' % (g['name'], type(exc).__name__, exc))
            gres['error'] = '%s: %s' % (type(exc).__name__, exc)
        result['geometries'].append(gres)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--env', type=int, choices=(0, 1))
    ap.add_argument('--label')
    ap.add_argument('--fork')
    ap.add_argument('--out')
    ap.add_argument('--pins-file', default=os.environ.get('W2_ERROR_SCAN_PINS_FILE', ''))
    ap.add_argument('--no-kernel-bench', dest='kernel_bench', action='store_false', default=True)
    ap.add_argument('--bench-iters', type=int, default=100)
    ap.add_argument('--bench-batches', type=int, default=5)
    ap.add_argument('--bench-warmup', type=int, default=20)
    args = ap.parse_args()

    if args.check_only:
        cov = C.matrix_coverage()
        errs = C.coverage_errors(cov)
        print('W2_ERROR_SCAN_RUNNER_CHECK_ONLY verdict=%s cases=%d steps=%d outputs=%d coverage_errors=%d' % (
              'PASS' if not errs else 'FAIL', cov['root_cases'], cov['steps'], cov['outputs'], len(errs)))
        return 0 if not errs else 1
    if args.env is None or not args.label or not args.fork or not args.out:
        ap.error('--env --label --fork --out are required unless --check-only')
    env, label = args.env, args.label
    bad = check_env(env)
    if bad:
        return fail(label, env, 'env:' + bad, 2)
    fork = os.path.realpath(args.fork)
    if not os.path.isdir(fork):
        return fail(label, env, 'fork_missing=' + fork, 2)
    pins, bad = check_fork_pins(fork, args.pins_file)
    if bad:
        return fail(label, env, 'pins:' + bad, 2)
    os.makedirs(args.out, exist_ok=True)
    cases_dir = os.path.join(args.out, 'cases')
    os.makedirs(cases_dir, exist_ok=True)

    import torch
    import torch_npu  # noqa: F401
    try:
        context = init_npu_context(torch, torch_npu)
    except Exception as exc:
        return fail(label, env, 'context_init:%s: %s' % (type(exc).__name__, exc), 2)
    print('W2_ERROR_SCAN_CONTEXT_INIT device=%d method=%s current_device=%d ok=1' % (
          context['device'], context['method'], context['current_device']))
    from deep_ep import _C
    if not os.path.realpath(_C.__file__).startswith(fork + os.sep):
        return fail(label, env, '_C_imported_outside_fork=%s' % _C.__file__, 2)
    if not hasattr(_C, API_OLD) or not hasattr(_C, API_NEW):
        return fail(label, env, 'missing_C_symbols old=%s new=%s' % (hasattr(_C, API_OLD), hasattr(_C, API_NEW)), 2)
    try:
        import deep_ep.buffers.ub_ep as ub_ep_mod
    except Exception as exc:
        return fail(label, env, 'ub_ep_import_failed=%r' % (exc,), 2)
    if getattr(ub_ep_mod, '_UB950_EP_ERROR_SCAN_V2_ENV', None) != C.ENV_VAR:
        return fail(label, env, 'py_env_name_mismatch', 2)
    if not callable(getattr(ub_ep_mod, '_error_scan_v2_env_enabled', None)):
        return fail(label, env, 'py_env_gate_missing', 2)
    env_on = bool(ub_ep_mod._error_scan_v2_env_enabled())
    if env_on != (env == 1):
        return fail(label, env, 'py_env_gate=%s want=%s' % (env_on, env == 1), 2)
    selected_api = API_NEW if env_on else API_OLD
    scan_fn = getattr(_C, selected_api)
    expected_kernel = KERNEL_NEW if env_on else KERNEL_OLD

    dev = torch.device('npu:0')
    prewarm_s = None
    prewarm_err = ''
    try:
        prewarm_fn = getattr(_C, 'ub_ep_prewarm_direct', None)
        if prewarm_fn is None:
            prewarm_err = 'missing _C.ub_ep_prewarm_direct'
        else:
            t0 = time.perf_counter()
            prewarm_fn()
            torch.npu.synchronize()
            prewarm_s = time.perf_counter() - t0
    except Exception as exc:
        prewarm_err = '%s: %s' % (type(exc).__name__, exc)
    if prewarm_err:
        return fail(label, env, 'prewarm:' + prewarm_err, 2)

    cases = C.case_matrix()
    entries = []
    failures = []
    total_outputs = 0
    for case in cases:
        odir = os.path.join(cases_dir, case['name'])
        os.makedirs(odir, exist_ok=True)
        oracle = C.oracle(case)
        init = int(case['init'])
        bc_t, bc_ptr, _ = bc_area_tensor(init, dev, torch)
        prev = init
        step_recs = []
        for si in range(len(case['steps'])):
            token, relay, route = C.make_step_arrays(case, si)
            tok_t, tok_p, tok_arr = guarded_int32(token, dev, torch)
            rel_t, rel_p, rel_arr = guarded_int32(relay, dev, torch)
            rt_t, rt_p, rt_arr = guarded_int32(route, dev, torch)
            torch.npu.synchronize()
            scan_fn(tok_p, rel_p, int(case['T']), bc_ptr, rt_p, int(case['m_recv']))
            torch.npu.synchronize()
            tok_ok, tok_unchanged = check_guarded_int32(tok_t, tok_arr, torch)
            rel_ok, rel_unchanged = check_guarded_int32(rel_t, rel_arr, torch)
            rt_ok, rt_unchanged = check_guarded_int32(rt_t, rt_arr, torch)
            bc_np = bc_t.detach().cpu().numpy()
            bc_ok = bool(np.all(bc_np[:BC_GUARD_LEFT] == np.array([INT64_LEFT_SENTINEL, INT64_RIGHT_SENTINEL], dtype=np.int64))
                         and np.all(bc_np[BC_GUARD_LEFT + 1:] == np.array([INT64_RIGHT_SENTINEL, INT64_LEFT_SENTINEL, INT64_RIGHT_SENTINEL], dtype=np.int64)))
            actual = int(bc_np[BC_GUARD_LEFT])
            expected = int(oracle['steps'][si]['expected'])
            add_expected = int(oracle['steps'][si]['add'])
            monotonic_ok = actual >= prev
            inputs_unchanged = bool(tok_unchanged and rel_unchanged and rt_unchanged)
            canaries_ok = bool(tok_ok and rel_ok and rt_ok and bc_ok)
            oracle_ok = bool(actual == expected and actual == prev + add_expected)
            prev = actual
            bc_bytes = np.int64(actual).tobytes()
            area_bytes = np.ascontiguousarray(bc_np, dtype='<i8').tobytes()
            f_bc = 'step_%02d_bad_combine.bin' % si
            f_area = 'step_%02d_bc_area.bin' % si
            with open(os.path.join(odir, f_bc), 'wb') as fh:
                fh.write(bc_bytes)
            with open(os.path.join(odir, f_area), 'wb') as fh:
                fh.write(area_bytes)
            total_outputs += 2
            rec = dict(step=si, expected=expected, expected_add=add_expected, actual=actual,
                       oracle_ok=oracle_ok, monotonic_ok=bool(monotonic_ok),
                       zero_no_write=bool(oracle['steps'][si]['zero_no_write'] and actual == oracle['steps'][si]['expected']),
                       canaries_ok=canaries_ok, inputs_unchanged=inputs_unchanged,
                       token_sha256=oracle['steps'][si]['token_sha256'],
                       relay_sha256=oracle['steps'][si]['relay_sha256'],
                       route_sha256=oracle['steps'][si]['route_sha256'],
                       bad_combine_sha256=C.sha256_bytes(bc_bytes),
                       bc_area_sha256=C.sha256_bytes(area_bytes),
                       files=[f_bc, f_area])
            step_recs.append(rec)
            if not (oracle_ok and monotonic_ok and canaries_ok and inputs_unchanged):
                failures.append('%s:step%d:oracle_ok=%s monotonic=%s canaries=%s inputs_unchanged=%s' % (
                                case['name'], si, oracle_ok, monotonic_ok, canaries_ok, inputs_unchanged))
        case_ok = all(r['oracle_ok'] and r['monotonic_ok'] and r['canaries_ok'] and r['inputs_unchanged'] for r in step_recs)
        entries.append(dict(name=case['name'], cls=case['cls'], tags=list(case['tags']),
                            T=int(case['T']), m_recv=int(case['m_recv']), init=init,
                            case_ok=case_ok, steps=step_recs,
                            trajectory=[r['actual'] for r in step_recs],
                            expected_trajectory=[r['expected'] for r in step_recs]))
        print('CASE name=%s env=%s steps=%d ok=%s' % (case['name'], env, len(step_recs), case_ok))

    bench = None
    if args.kernel_bench:
        bench = kernel_bench(selected_api, scan_fn, env, label, args.out, torch, args)
        if not bench.get('ok'):
            failures.append('kernel_bench:' + ','.join(bench.get('errors') or ['failed']))

    manifest = dict(schema=SCHEMA, label=label, env=env, fork=fork,
                    selected_api=selected_api, expected_kernel=expected_kernel,
                    host=os.uname().nodename, pins=pins, pins_file=args.pins_file,
                    env_vars=dict(UB950_EP_ERROR_SCAN_V2=os.environ.get(C.ENV_VAR, ''),
                                  UB950_EP_COMBINE_DIRECT=os.environ.get('UB950_EP_COMBINE_DIRECT', ''),
                                  EP_JIT_CACHE_DIR=os.environ.get('EP_JIT_CACHE_DIR', '')),
                    prewarm_s=prewarm_s, context_init=context, entries=entries, bench=bench,
                    counts=dict(root_cases=len(cases), steps=sum(len(c['steps']) for c in cases),
                                outputs=total_outputs),
                    failures=failures, verdict='PASS' if not failures else 'FAIL')
    with open(os.path.join(args.out, 'runner.json'), 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=2)
    if failures:
        print('W2_ERROR_SCAN_ARM label=%s env=%s verdict=FAIL reason=%s cases=%d steps=%d' % (
              label, env, ','.join(failures[:5]), len(cases), manifest['counts']['steps']))
        return 1
    bench_bits = ''
    if bench:
        by = {g['name']: g for g in bench['geometries']}
        model = by.get('model_T32_M896', {})
        prof = model.get('profiled') or {}
        wall = model.get('wall_sync_batch') or {}
        large = (by.get('large_T5000_M4099', {}).get('profiled') or {})
        bench_bits = ' kernel_bench=PASS bench_model_prof_us=%s bench_model_wall_us=%s bench_large_prof_us=%s' % (
            ('%.3f' % prof['median_us']) if prof.get('median_us') is not None else 'NA',
            ('%.3f' % wall['us_median']) if wall.get('us_median') is not None else 'NA',
            ('%.3f' % large['median_us']) if large.get('median_us') is not None else 'NA')
    print('W2_ERROR_SCAN_ARM label=%s env=%s verdict=PASS cases=%d steps=%d outputs=%d selected=%s prewarm_s=%.3f%s' % (
          label, env, len(cases), manifest['counts']['steps'], total_outputs,
          selected_api, prewarm_s if prewarm_s is not None else -1.0, bench_bits))
    return 0


if __name__ == '__main__':
    sys.exit(main())
