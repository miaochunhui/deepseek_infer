#!/usr/bin/env python3
"""Minimal unified-diff applier for remote hosts without patch/git (stdlib only)."""
import os, re, sys

def split_sections(text):
    parts = re.split(r'^diff --git a/(.+?) b/(.+?)\n', text, flags=re.M)
    # parts[0] preamble; then triplets (a,b,body)
    out = []
    for i in range(1, len(parts), 3):
        out.append((parts[i], parts[i+1], parts[i+2]))
    return out

def apply_section(root, a_path, b_path, body):
    lines = body.splitlines(keepends=True)
    # locate +++ / --- and hunks
    i = 0
    is_new = False
    target = b_path
    while i < len(lines):
        l = lines[i]
        if l.startswith('new file mode'):
            is_new = True
        if l.startswith('--- '):
            if l.strip() == '--- /dev/null':
                is_new = True
            i += 1
            continue
        if l.startswith('+++ '):
            target = l[4:].strip()
            if target.startswith('b/'):
                target = target[2:]
            i += 1
            break
        i += 1
    hunks = []
    cur = None
    while i < len(lines):
        l = lines[i]
        if l.startswith('@@'):
            m = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', l)
            if not m:
                raise RuntimeError('bad hunk header: ' + l)
            cur = {'old_start': int(m.group(1)), 'lines': []}
            hunks.append(cur)
        elif cur is not None:
            if l.startswith('+') or l.startswith('-') or l.startswith(' ') or l.startswith('\\'):
                cur['lines'].append(l)
        i += 1
    path = os.path.join(root, target)
    if is_new:
        content = ''.join(l[1:] for h in hunks for l in h['lines'] if l.startswith('+'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        print('APPLIED_NEW', target, len(content))
        return
    if not os.path.exists(path):
        raise RuntimeError('target missing: ' + path)
    with open(path, 'r', encoding='utf-8', newline='') as f:
        orig = f.readlines()
    out = []
    pos = 0
    for h in hunks:
        start = h['old_start'] - 1
        if start < pos:
            raise RuntimeError('overlapping hunks in ' + target)
        out.extend(orig[pos:start])
        pos = start
        for l in h['lines']:
            if l.startswith('\\'):
                continue
            tag, content = l[0], l[1:]
            if tag == ' ':
                if pos >= len(orig) or orig[pos] != content:
                    raise RuntimeError('context mismatch in %s at %d: %r != %r' % (target, pos + 1, orig[pos] if pos < len(orig) else None, content))
                out.append(orig[pos]); pos += 1
            elif tag == '-':
                if pos >= len(orig) or orig[pos] != content:
                    raise RuntimeError('delete mismatch in %s at %d: %r != %r' % (target, pos + 1, orig[pos] if pos < len(orig) else None, content))
                pos += 1
            elif tag == '+':
                out.append(content)
    out.extend(orig[pos:])
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.writelines(out)
    print('APPLIED_MOD', target, 'hunks=%d' % len(hunks))

def main():
    root = sys.argv[1]
    for p in sys.argv[2:]:
        text = open(p, 'r', encoding='utf-8', newline='').read()
        for a, b, body in split_sections(text):
            apply_section(root, a, b, body)
if __name__ == '__main__':
    main()
