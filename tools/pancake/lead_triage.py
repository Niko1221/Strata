#!/usr/bin/env python3
"""lead_triage.py SPEC_ID STDOUT [more STDOUT...]: classify the per-flag arms of one abtest screen (owner rule 2026-11-29).
POSITIVE: best case >= +0.2% and above the local base noise, run clean -> rescreen / next test (>= +2% = HIGH).
BAD: clean run, no case >= +0.2% (or every case below its local noise band on the negative side) -> screen run 1: no gain, not retested.
MUDDY: drift / regime pause / slow state / gain inside noise / mixed signs / INERT -> postponed, queued once at the end.
Output: tab separated rows (spec, arm, case deltas, class, reason) on stdout. Reads the screen verdict block of abtest.py."""
import re, sys
spec = sys.argv[1]
rows = []
regime = set()
for fn in sys.argv[2:]:
    txt = open(fn, encoding='utf-8', errors='replace').read().replace('\r', '')
    for m in re.finditer(r'^(?:REGIME-PAUSE|REGIME-RECOVERED|REGIME-STILL-SLOW|START-FAILED|SLOWLOAD-ABANDONED)\s+(\S+?):', txt, re.M):
        if not m.group(0).startswith('REGIME-RECOVERED'):
            regime.add(m.group(1))
    blk = txt.split('screen verdict', 1)
    if len(blk) < 2:
        continue
    for ln in blk[1].splitlines()[1:]:
        m = re.match(r'^\s{2}(\S+)\s+(.*?)\s+->\s+(.*)$', ln)
        if not m or m.group(1) == 'base':
            continue
        name = m.group(1)
        if name == 'base' or name.startswith('base') and name == 'base':
            continue
        d = {c: float(v) for c, v in re.findall(r'(\w+) ([+-][\d.]+)%', m.group(2))}
        rows.append((name, d, m.group(3)))
drift = {}
for fn in sys.argv[2:]:
    txt = open(fn, encoding='utf-8', errors='replace').read()
    m = re.search(r'base drift[^:]*:\s+(.*?)\s+->', txt)
    if m:
        drift = {c: float(v) for c, v in re.findall(r'(\w+) ([+-][\d.]+)%', m.group(1))}
idx_base = [i for i, r in enumerate(rows) if r[0].startswith('base')]
inert = set()
for fn in sys.argv[2:]:
    for m in re.finditer(r'^\s*(\S+)\s+(INERT|DECLINED|NO-REPORT)\b', open(fn, encoding='utf-8', errors='replace').read(), re.M):
        inert.add(m.group(1))
out = []
for i, (name, d, v) in enumerate(rows):
    if name.startswith('base'):
        continue
    prev = [j for j in idx_base if j < i]; nxt = [j for j in idx_base if j > i]
    nb = [rows[j][1] for j in ([prev[-1]] if prev else []) + ([nxt[0]] if nxt else [])]
    cases = list(d)
    local = {c: max([abs(b.get(c, 0.0)) for b in nb] + [0.0]) for c in cases}
    spread = {c: (abs(nb[0].get(c, 0) - nb[1].get(c, 0)) if len(nb) == 2 else 0.0) for c in cases}
    best_c = max(cases, key=lambda c: d[c]) if cases else None
    best = d[best_c] if best_c else 0.0
    reasons = []
    if name in regime: reasons.append('regime pause / slow state')
    if name in inert: reasons.append('INERT/DECLINED: path not exercised')
    if best_c and abs(drift.get(best_c, 0.0)) > 5.0: reasons.append(f'order effect: late vs early base drift {drift[best_c]:+.1f}% on {best_c}')
    if best_c and spread[best_c] > 5.0: reasons.append(f'base neighbours disagree {spread[best_c]:.1f}% on {best_c}')
    pos = [c for c in cases if d[c] >= 0.2 and d[c] > local[c]]
    if reasons:
        cls = 'MUDDY'
    elif pos:
        cls = 'POSITIVE'
        c = max(pos, key=lambda c: d[c])
        reasons.append(f'{c} {d[c]:+.1f}% above base noise {local[c]:.1f}%' + (' HIGH(>=2%)' if d[c] >= 2.0 else ''))
    elif best >= 0.2:
        cls = 'MUDDY'; reasons.append(f'best {best_c} {best:+.1f}% inside base noise {local[best_c]:.1f}%')
    elif all(d[c] < 0.2 for c in cases):
        if all(local[c] <= 5.0 for c in cases):
            cls = 'BAD'; reasons.append('no case >= +0.2%, clean run')
        elif all(d[c] < -local[c] for c in cases):
            cls = 'BAD'; reasons.append('every case negative beyond base noise')
        else:
            cls = 'MUDDY'; reasons.append('no gain but base noise > 5% on some case')
    else:
        cls = 'MUDDY'; reasons.append('mixed')
    out.append((spec, name, ' '.join(f'{c}{d[c]:+.1f}%' for c in cases), cls, '; '.join(reasons) + ('; drift ' + ' '.join(f'{c}{v:+.1f}%' for c, v in drift.items()) if drift else '')))
for r in out:
    print('\t'.join(r))
