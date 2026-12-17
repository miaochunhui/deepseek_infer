#!/usr/bin/env python3
import difflib, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
  'csrc/ub_ep_probe.hpp',
  'deep_ep/buffers/ub_ep.py',
  'deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp',
  'deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp',
]
def read(p):
    with open(p, 'r', encoding='utf-8', newline='') as f:
        return f.readlines()
def make(a_root, b_root, out, new_files=()):
    chunks = []
    for rel in FILES:
        a = os.path.join(HERE, a_root, os.path.basename(rel) if a_root == 'orig_prototype' else rel)
        b = os.path.join(HERE, b_root, rel)
        al, bl = read(a), read(b)
        if al == bl:
            continue
        d = list(difflib.unified_diff(al, bl, fromfile='a/' + rel, tofile='b/' + rel, n=3))
        chunks.append('diff --git a/%s b/%s\n' % (rel, rel))
        chunks.extend(d)
        if not chunks[-1].endswith('\n'):
            chunks[-1] += '\n'
    for rel in new_files:
        b = os.path.join(HERE, b_root, rel)
        al = []
        bl = read(b)
        d = list(difflib.unified_diff(al, bl, fromfile='a/' + rel, tofile='b/' + rel, n=3))
        chunks.append('diff --git a/%s b/%s\n' % (rel, rel))
        chunks.append('new file mode 100644\n')
        chunks.extend(d)
        if not chunks[-1].endswith('\n'):
            chunks[-1] += '\n'
    with open(out, 'w', encoding='utf-8', newline='') as f:
        f.write(''.join(chunks))
    print('PATCH_WRITTEN', out, 'bytes=%d' % os.path.getsize(out))
os.makedirs(os.path.join(HERE, 'PATCH'), exist_ok=True)
make('orig_prototype', 'prototype', os.path.join(HERE, 'PATCH', 'w1-fix-warns.patch'))
# cumulative: baseline -> fixed prototype; compare against baseline tree, preserving baseline files
def read_rel(root, rel):
    return read(os.path.join(HERE, root, rel))
chunks = []
NEW = ['deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp', 'deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp']
MOD = ['csrc/ub_ep_probe.hpp', 'deep_ep/buffers/ub_ep.py']
for rel in MOD:
    al, bl = read_rel('baseline', rel), read_rel('prototype', rel)
    d = list(difflib.unified_diff(al, bl, fromfile='a/' + rel, tofile='b/' + rel, n=3))
    chunks.append('diff --git a/%s b/%s\n' % (rel, rel))
    chunks.extend(d)
    if not chunks[-1].endswith('\n'): chunks[-1] += '\n'
for rel in NEW:
    bl = read_rel('prototype', rel)
    chunks.append('diff --git a/%s b/%s\n' % (rel, rel))
    chunks.append('new file mode 100644\n')
    chunks.append('--- /dev/null\n')
    chunks.append('+++ b/%s\n' % rel)
    chunks.append('@@ -0,0 +1,%d @@\n' % len(bl))
    chunks.extend('+' + line for line in bl)
    if not chunks[-1].endswith('\n'): chunks[-1] += '\n'
out = os.path.join(HERE, 'PATCH', 'w1-p1-unified-fixpins.patch')
with open(out, 'w', encoding='utf-8', newline='') as f:
    f.write(''.join(chunks))
print('PATCH_WRITTEN', out, 'bytes=%d' % os.path.getsize(out))