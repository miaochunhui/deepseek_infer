#!/usr/bin/env python3
"""Validate kernel header, _C binding and Python call sites against ABI_CONTRACT.json."""
import ast, json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTO = os.path.join(HERE, 'prototype')
PROBE = os.path.join(PROTO, 'csrc', 'ub_ep_probe.hpp')
DIRECT_HPP = os.path.join(PROTO, 'deep_ep', 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_direct.hpp')
UB_EP = os.path.join(PROTO, 'deep_ep', 'buffers', 'ub_ep.py')
contract = json.load(open(os.path.join(HERE, 'ABI_CONTRACT.json'), encoding='utf-8'))

errors = []
def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        errors.append(msg)

# ---- 1. pybind registrations from probe ----
probe = open(PROBE, encoding='utf-8').read()
defs = {}
for m in re.finditer(r'm\.def\(\s*"([A-Za-z0-9_]+)"\s*,\s*&([A-Za-z0-9_]+)(.*?)\)\s*;', probe, re.S):
    name, fn, rest = m.group(1), m.group(2), m.group(3)
    args = []
    defaults = {}
    for am in re.finditer(r'pybind11::arg\("([A-Za-z0-9_]+)"\)(?:\s*=\s*([^,\n\)]+))?', rest):
        an = am.group(1)
        args.append(an)
        if am.group(2):
            defaults[an] = am.group(2).strip()
    defs[name] = {'fn': fn, 'args': args, 'defaults': defaults}

# ---- 2. kernel signatures from direct header ----
hpp = open(DIRECT_HPP, encoding='utf-8').read()
def kernel_args(sym):
    m = re.search(r'void\s+' + re.escape(sym) + r'\s*\((.*?)\)\s*\{', hpp, re.S)
    if not m:
        return None
    body = m.group(1)
    out = []
    for seg in body.split(','):
        seg = ' '.join(seg.split())
        # drop default values if any
        seg = seg.split('=')[0].strip()
        toks = seg.split()
        if not toks:
            continue
        out.append(toks[-1].lstrip('*'))
    return out

# ---- 3. Python AST call arities ----
src = open(UB_EP, encoding='utf-8').read()
tree = ast.parse(src)
C = ast.parse('')  # placeholder
class_methods = {}
calls = []
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef) and node.name == 'UBMemEPBuffer':
        for n in node.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                class_methods[n.name] = n
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and isinstance(node.func.value, ast.Name) and node.func.value.id == '_C':
        calls.append((node.func.attr, len(node.args), bool(node.keywords)))

call_index = {}
for name, arity, kw in calls:
    call_index.setdefault(name, []).append((arity, kw))

# _DIRECT_TN_KERNELS tuple
direct_tuple = None
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
            and node.targets[0].id == '_DIRECT_TN_KERNELS':
        direct_tuple = [elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)]
check(direct_tuple is not None, 'python _DIRECT_TN_KERNELS present')
if direct_tuple is not None:
    check(set(direct_tuple) == set(contract['active_tn_call_names']),
          'python _DIRECT_TN_KERNELS matches active_tn_call_names: %r' % (direct_tuple,))

for name, e in contract['interfaces'].items():
    status = e['status']
    if name in ('ub_ep_prewarm_direct',):
        check(name in defs and defs[name]['args'] == [], 'pybind prewarm direct present with 0 args')
        continue
    check(name in defs, 'pybind def present: %s' % name)
    if name in defs:
        check(defs[name]['args'] == e['pybind_args'],
              '%s pybind args match contract: %r' % (name, defs[name]['args']))
        want_defaults = set(e.get('pybind_defaults', {}).keys())
        check(set(defs[name]['defaults'].keys()) == want_defaults,
              '%s pybind defaults keys match contract: %r' % (name, sorted(defs[name]['defaults'].keys())))
        for k, v in e.get('pybind_defaults', {}).items():
            got = defs[name]['defaults'].get(k, '')
            got_norm = got.replace('LL', '').replace(' ', '')
            check(got_norm == str(v), '%s pybind default %s=%s (got %r)' % (name, k, v, got))
    kargs = kernel_args(e['kernel'])
    check(kargs == e['kernel_args'], '%s kernel args match contract: %r' % (name, kargs))
    if status in ('active_tn', 'active_prewarm'):
        want_calls = call_index.get(name, [])
        if e['python_method']:
            check(len(want_calls) == 1, '%s called exactly once in python: %r' % (name, want_calls))
            if want_calls:
                arity, kw = want_calls[0]
                check(arity == e['python_call_arity'],
                      '%s python call arity=%d (contract %d)' % (name, arity, e['python_call_arity']))
                # ensure the call is inside declared method
                found_in = []
                for mname, fn in class_methods.items():
                    for n in ast.walk(fn):
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                                and isinstance(n.func.value, ast.Name) and n.func.value.id == '_C' \
                                and n.func.attr == name:
                            found_in.append(mname)
                check(found_in == [e['python_method']],
                      '%s python call located in %s: %r' % (name, e['python_method'], found_in))
        else:
            check(not want_calls, '%s not called from python (status=%s): %r' % (name, status, want_calls))

check('ub_tn_recv_meta_direct' not in src, 'removed mismatched ub_tn_recv_meta_direct from python')
for b in contract['buffer_contract']:
    if b['name'] in ('kind_back', 'bad_route', 'relay_err'):
        pat = "c\['%s'\] = torch.zeros\(\(%s,\), dtype=torch\.%s" % (
            b['name'], 'm_recv' if b['shape'] == 'm_recv' else b['shape'], b['dtype'])
        check(re.search(pat, src) is not None, 'python buffer alloc matches contract: %s' % pat)

# ---- 3b. WARN closure: bad_route int32 write/read consistency + ext_off single pin ----
check(re.search(r'wr8\(bad_route', hpp) is None,
      'bad_route_no_byte_writes: kernel writes bad_route only as int32')
check(len(re.findall(r'wr32\(bad_route \+ r \* 4, [01]\)', hpp)) >= 3,
      'bad_route_int32_writes: combine_direct writes wr32(bad_route + r*4, 0/1)')
check(re.search(r'rd32\(bad_route \+ r \* 4\)', hpp) is not None
      and 'ub_direct_error_scan_kernel' in hpp,
      'bad_route_consumed_by_error_scan: error_scan reads int32 bad_route[m_recv]')
check('ub_direct_error_scan' in src and 'c["bad_route"].data_ptr()' in src,
      'bad_route_python_consumed: python passes bad_route to error_scan')

layout_hpp = os.path.join(PROTO, 'deep_ep', 'include', 'deep_ep', 'impls', 'comm', 'ub_ep_direct_layout.hpp')
lhpp = open(layout_hpp, encoding='utf-8').read()
m_off = re.search(r'constexpr int64_t kExtOff = (\d+);', lhpp)
m_bytes = re.search(r'constexpr int64_t kExtBytes = (\d+);', lhpp)
k_ext_off = int(m_off.group(1)) if m_off else None
k_ext_bytes = int(m_bytes.group(1)) if m_bytes else None
pins = contract.get('layout_pins', {})
H_prod = int(pins.get('H_prod', 0))
check(k_ext_off is not None and pins.get('ext_off') == H_prod * 2 + k_ext_off,
      'ext_off_contract_matches_kernel: contract=%r kernel=H*2+%r=%r' % (
          pins.get('ext_off'), k_ext_off, H_prod * 2 + (k_ext_off or 0)))
check(k_ext_bytes is not None and pins.get('ext_bytes') == k_ext_bytes,
      'ext_bytes_contract_matches_kernel: contract=%r kernel=%r' % (pins.get('ext_bytes'), k_ext_bytes))
m_py_off = re.search(r'_DIRECT_EXT_REL_OFF = (\d+)', src)
m_py_bytes = re.search(r'_DIRECT_EXT_BYTES = (\d+)', src)
check(m_py_off is not None and m_py_bytes is not None and int(m_py_off.group(1)) == k_ext_off
      and int(m_py_bytes.group(1)) == k_ext_bytes,
      'ext_off_python_constants_match_kernel: rel=%r bytes=%r' % (
          m_py_off.group(1) if m_py_off else None, m_py_bytes.group(1) if m_py_bytes else None))
check(src.count('ext_off = H * 2 + _DIRECT_EXT_REL_OFF') == 2
      and re.search(r"ext_off = \(\(H \* 2 \+ 16 \+ 63\) // 64\) \* 64", src) is None,
      'ext_off_python_formula_single_source: layout+guard derive H*2+_DIRECT_EXT_REL_OFF')
check("lay['ext_off'] % 32 != 0" in src and 'ext_off % 32 != 0' in src and "lay['ext_end'] > lay['row_bytes']" in src,
      'ext_off_guard_32b_aligned: Python guard matches kernel 32B alignment')
check(pins.get('ext_off') == 10272, 'ext_off_pin_value: product ext_off pin=10272')

# ---- 4. no stale 15/16-arg Python direct calls ----
for name in ('ub_tn_combine_direct', 'ub_tn_relay_reduce', 'ub_tn_combine_final_direct'):
    arities = [a for a, _ in call_index.get(name, [])]
    check(all(a == contract['interfaces'][name]['python_call_arity'] for a in arities),
          '%s has no stale arity: %r' % (name, arities))

print('ABI_CONTRACT_CHECK verdict=%s checks_failed=%d' % ('PASS' if not errors else 'FAIL', len(errors)))
sys.exit(0 if not errors else 1)
