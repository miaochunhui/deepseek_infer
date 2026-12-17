#!/usr/bin/env python3
"""Generate unified patch (baseline -> prototype) without relying on git."""
import difflib, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES_MOD = ['csrc/ub_ep_probe.hpp', 'deep_ep/buffers/ub_ep.py']
FILES_NEW = ['deep_ep/include/deep_ep/impls/comm/ub_ep_direct.hpp',
             'deep_ep/include/deep_ep/impls/comm/ub_ep_direct_layout.hpp']
out = os.path.join(HERE, 'PATCH', 'w1-p1-unified.patch')
chunks = []

def read_lines(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return f.readlines()

for rel in FILES_MOD:
    a = os.path.join(HERE, 'baseline', rel)
    b = os.path.join(HERE, 'prototype', rel)
    al = read_lines(a)
    bl = read_lines(b)
    d = list(difflib.unified_diff(al, bl, fromfile='a/' + rel, tofile='b/' + rel, n=3))
    if d:
        chunks.append('diff --git a/%s b/%s\n' % (rel, rel))
        chunks.extend(d)
        if not chunks[-1].endswith('\n'):
            chunks[-1] += '\n'

for rel in FILES_NEW:
    b = os.path.join(HERE, 'prototype', rel)
    bl = read_lines(b)
    chunks.append('diff --git a/%s b/%s\n' % (rel, rel))
    chunks.append('new file mode 100644\n')
    chunks.append('--- /dev/null\n')
    chunks.append('+++ b/%s\n' % rel)
    chunks.append('@@ -0,0 +1,%d @@\n' % len(bl))
    chunks.extend('+' + line for line in bl)
    if not chunks[-1].endswith('\n'):
        chunks[-1] += '\n'

open(out, 'w', encoding='utf-8', newline='').write(''.join(chunks))
print('PATCH_WRITTEN', out, 'bytes=%d' % os.path.getsize(out))
