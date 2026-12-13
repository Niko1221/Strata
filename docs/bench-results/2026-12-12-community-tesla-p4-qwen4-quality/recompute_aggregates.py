#!/usr/bin/env python3
"""Recompute every README number from the shipped JSONL (PR validation anchor).
Usage: python3 recompute_aggregates.py   (run from the report folder)"""
import json, os, re, glob

BASE = os.path.dirname(os.path.abspath(__file__))
agg = {}

# --- official sanity: parse the SUMMARY lines from the four runner transcripts
san = {}
for f in sorted(glob.glob(os.path.join(BASE, 'official_sanity', 'official-q4-tango-*.txt'))):
    name = os.path.basename(f)[len('official-q4-tango-'):-len('.txt')]
    for line in open(f):
        m = re.match(r'SUMMARY: (\d+)/(\d+) \| instruction: (\d+)/(\d+) \| retrieval: (\d+)/(\d+) \| tool_call: (\d+)/(\d+)', line.strip())
        if m:
            g = list(map(int, m.groups()))
            san[name] = {'total': f'{g[0]}/{g[1]}', 'instruction': f'{g[2]}/{g[3]}',
                         'retrieval': f'{g[4]}/{g[5]}', 'tool_call': f'{g[6]}/{g[7]}'}
agg['official_sanity'] = san

# --- ladder + effort: per-run totals and per-tier, and per-case matrix
# labels name the template level SERVED (client words in parentheses where they differ)
runs = {'iq3s/high (default effort)': 'reasoning-q4-tango-iq3s-16384.jsonl',
        'iq3s/xhigh (genuine, temp 0)': 'reasoning-q4-tango-iq3s-xhigh0.jsonl',
        'iq3s/off': 'reasoning-q4-tango-iq3s-off16k.jsonl',
        'iq3s/low': 'reasoning-q4-tango-iq3s-low.jsonl',
        'iq3s/high (sent as medium)': 'reasoning-q4-tango-iq3s-medium.jsonl',
        'iq3s/t1-low (temp 1.0)': 'reasoning-q4-tango-iq3s-t1-low.jsonl',
        'iq3s/t1-high (sent as medium, temp 1.0)': 'reasoning-q4-tango-iq3s-t1-medium.jsonl',
        'iq3s/t1-xhigh (temp 1.0)': 'reasoning-q4-tango-iq3s-t1-xhigh.jsonl',
        'iq3xxs/high (default effort)': 'reasoning-q4-tango-iq3xxs-16384.jsonl'}
lad = {}
matrix = {}
for label, f in runs.items():
    rows = [json.loads(l) for l in open(os.path.join(BASE, 'ladder', f))]
    per = {}
    for r in rows:
        per.setdefault(r['tier'], [0, 0, 0.0])
        per[r['tier']][0] += int(bool(r.get('passed'))); per[r['tier']][1] += 1
        per[r['tier']][2] += r.get('wall_s', 0.0)
        matrix.setdefault(r['src_index'], {})[label] = 'P' if r.get('passed') else 'F'
    lad[label] = {'per_tier': {t: f'{p}/{n}' for t, (p, n, _) in sorted(per.items())},
                  'total': f"{sum(p for p, n, _ in per.values())}/{sum(n for _, n, _ in per.values())}",
                  'wall_s': round(sum(w for _, _, w in per.values()), 1),
                  'truncated': sum(1 for l in open(os.path.join(BASE, 'ladder', f))
                                   if json.loads(l).get('finish_reason') == 'length')}
agg['ladder_temp0_single_shot'] = {k: v for k, v in lad.items() if 't1-' not in k}
agg['ladder_temp1_vendor_sampling'] = {k: v for k, v in lad.items() if 't1-' in k}

# --- multi-seed repeats (temp 0.7, seeds 1..K)
ms = {}
for f in sorted(glob.glob(os.path.join(BASE, 'multi_seed', 'repeat-*.jsonl'))
                + glob.glob(os.path.join(BASE, 'multi_seed', 'aime-repeat-*.jsonl'))):
    name = os.path.basename(f)[:-len('.jsonl')]
    rows = [json.loads(l) for l in open(f)]
    per = {}
    for r in rows:
        per.setdefault(r['src_index'], [0, 0])
        per[r['src_index']][0] += int(bool(r.get('passed'))); per[r['src_index']][1] += 1
    ms[name] = {k: f'{p}/{n}' for k, (p, n) in sorted(per.items())}
agg['multi_seed_temp0p7'] = ms

# --- per-case verdict matrix across the ladder runs
agg['ladder_case_matrix'] = {k: matrix[k] for k in sorted(matrix,
    key=lambda s: (s.split('-')[0], int(s.split('-')[1])))}

with open(os.path.join(BASE, 'aggregates.json'), 'w') as out:
    json.dump(agg, out, indent=1)
print(json.dumps(agg['official_sanity'], indent=1))
print(json.dumps(agg['ladder_temp0_single_shot'], indent=1))
print(json.dumps(agg['multi_seed_temp0p7'], indent=1))
