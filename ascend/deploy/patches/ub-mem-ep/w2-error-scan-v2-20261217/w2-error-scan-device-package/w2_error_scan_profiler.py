#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure host helpers for Ascend torch_npu profiler Text-export kernel CSV files.

Profiler source: torch_npu.profiler with ExportType.Text, Level1 + AiCoreNone
(fallback Level1 + PipeUtilization) and analyse_flag=True, producing
kernel_details.csv.  Duration(us) is already device kernel duration (excludes
host launch overhead); units are microseconds.
"""
import csv
import hashlib
import os
import statistics


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_kernel_details(path):
    rows = []
    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        for raw in csv.DictReader(fh):
            try:
                dur = float(str(raw.get('Duration(us)', '')).strip())
                st = float(str(raw.get('Start Time(us)', '')).strip())
            except (TypeError, ValueError):
                continue
            name = (raw.get('Name') or raw.get('Kernel Name') or '').strip()
            rows.append(dict(name=name,
                             stream=(raw.get('Stream ID') or '').strip(),
                             start_us=st, dur_us=dur, end_us=st + dur))
    rows.sort(key=lambda x: (x['start_us'], x['stream'], x['name']))
    return rows


def match_name(name, expected):
    """Match exact or profiler-suffixed variant without confusing old vs _v2."""
    return name == expected or name.startswith(expected)


def find_kernel_rows(rows, expected):
    return [r for r in rows if match_name(r['name'], expected)]


def summarize_us(durs_us):
    vals = [float(x) for x in durs_us]
    if not vals:
        return dict(count=0, median_us=None, min_us=None, max_us=None, mean_us=None, total_us=0.0)
    return dict(count=len(vals), median_us=float(statistics.median(vals)),
                min_us=float(min(vals)), max_us=float(max(vals)),
                mean_us=float(sum(vals) / len(vals)), total_us=float(sum(vals)))


def find_unique_kernel_csv(root):
    hits = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if fn == 'kernel_details.csv':
                hits.append(os.path.join(dirpath, fn))
    hits.sort()
    if len(hits) != 1:
        raise ValueError('expected exactly one kernel_details.csv under %s, got %d: %r' % (root, len(hits), hits))
    return hits[0]


def summarize_profile_csv(csv_path, expected_kernel, expected_count=None):
    rows = parse_kernel_details(csv_path)
    matches = find_kernel_rows(rows, expected_kernel)
    if expected_count is not None and len(matches) != int(expected_count):
        raise ValueError('kernel %s count=%d want=%d in %s' % (
                         expected_kernel, len(matches), int(expected_count), csv_path))
    stats = summarize_us([r['dur_us'] for r in matches])
    stats.update(kernel=expected_kernel,
                 matched_names=sorted({r['name'] for r in matches}),
                 csv_path=os.path.abspath(csv_path),
                 csv_sha256=sha256_file(csv_path),
                 total_rows=len(rows))
    return stats


def summarize_profile_dir(prof_dir, expected_kernel, expected_count=None):
    csv_path = find_unique_kernel_csv(prof_dir)
    return summarize_profile_csv(csv_path, expected_kernel, expected_count)

