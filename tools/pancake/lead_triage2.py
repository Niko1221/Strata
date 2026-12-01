#!/usr/bin/env python3
"""lead_triage2.py SPEC_ID STDOUT: like lead_triage.py but recomputed from the 'rep' rows of the abtest stdout, using for every arm
name the LAST row (a REGIME-PAUSE redo replaces the slow first start; the harness table still lists the slow first row).
Case metric ('short' = the mean of its two requests) (--prompt: the prompt tok/s of the long cases instead): decode tok/s of the last request of the case ('short a b' -> b; 'long64k 50.5/2669p 65198t' -> 50.5).
Delta of an arm = its metric over the mean of the nearest base rows before and after it, minus 1.  Classes as in lead_triage.py."""
import re, sys
PROMPT = '--prompt' in sys.argv
args = [a for a in sys.argv[1:] if a != '--prompt']
spec, fn = args[0], args[1]
txt = open(fn, encoding='utf-8', errors='replace').read().replace('\r', '')
rows = []  # (name, {case: val}, regime_flag)
regime = set(m.group(1) for m in re.finditer(r'^REGIME-(?:PAUSE|STILL-SLOW)\s+(\S+?):', txt, re.M))
recovered = set(m.group(1) for m in re.finditer(r'^REGIME-RECOVERED\s+(\S+?):', txt, re.M))
for m in re.finditer(r'^rep \d+ (\S+)\s+(.*?)(?:\s+foreign CPU|$)', txt, re.M):
    name, body = m.group(1), m.group(2)
    d = {}
    toks = body.split()
    i = 0
    while i < len(toks):
        c = toks[i]
        if i + 1 >= len(toks): break
        v = toks[i + 1]
        if '/' in v:
            d[c] = float(v.split('/')[1].rstrip('p')) if PROMPT else float(v.split('/')[0]); i += 3 if i + 2 < len(toks) and toks[i+2].endswith('t') else 2
        else:
            try:
                x = float(v)
            except ValueError:
                break
            # the two 'short' requests swap places with the slot in a spec (first low / second high early, the reverse later): use their mean
            d[c] = (d[c] + x) / 2 if c == 'short' and c in d else x
            i += 2
    rows.append((name, d))
# collapse to last row per consecutive arm name (redo after a regime pause)
col = []
for name, d in rows:
    if col and col[-1][0] == name: col[-1] = (name, d)
    else: col.append((name, d))
col = [r for r in col if r[0] != 'warmup']
isb = lambda n: n.startswith('base')
out = []
bases = [i for i, r in enumerate(col) if isb(r[0])]
def drift_cases():
    if len(bases) < 2: return {}
    a, b = col[bases[0]][1], col[bases[-1]][1]
    return {c: (b[c] / a[c] - 1) * 100 for c in a if c in b and a[c]}
drift = drift_cases()
for i, (name, d) in enumerate(col):
    if isb(name): continue
    pv = [j for j in bases if j < i]; nx = [j for j in bases if j > i]
    nb = [col[j][1] for j in ([pv[-1]] if pv else []) + ([nx[0]] if nx else [])]
    delta = {}; spread = {}
    for c, v in d.items():
        ref = [b[c] for b in nb if c in b]
        if not ref: continue
        mean = sum(ref) / len(ref)
        delta[c] = (v / mean - 1) * 100
        spread[c] = (abs(ref[0] / ref[1] - 1) * 100) if len(ref) == 2 else 0.0
    cases = list(delta)
    best_c = max(cases, key=lambda c: delta[c]); best = delta[best_c]
    why = []
    if name in regime and name not in recovered: why.append('regime slow state not recovered')
    if spread.get(best_c, 0) > 5: why.append(f'base neighbours disagree {spread[best_c]:.1f}% on {best_c}')
    if abs(drift.get(best_c, 0)) > 5: why.append(f'late vs early base drift {drift[best_c]:+.1f}% on {best_c}')
    pos = [c for c in cases if delta[c] >= 0.2 and delta[c] > spread[c]]
    if why: cls = 'MUDDY'
    elif pos:
        cls = 'POSITIVE'; c = max(pos, key=lambda c: delta[c])
        why.append(f'{c} {delta[c]:+.1f}% vs base neighbours (spread {spread[c]:.1f}%)' + (' HIGH(>=2%)' if delta[c] >= 2 else ''))
    elif best >= 0.2: cls = 'MUDDY'; why.append(f'best {best_c} {best:+.1f}% inside base spread {spread[best_c]:.1f}%')
    elif all(spread[c] <= 5 for c in cases): cls = 'BAD'; why.append('no case >= +0.2%, clean run')
    else: cls = 'MUDDY'; why.append('no gain but base neighbours disagree > 5%')
    if name in regime and name in recovered: why.append('regime pause redone (second start used)')
    out.append((spec, name, ' '.join(f'{c}{delta[c]:+.1f}%' for c in cases), cls, '; '.join(why) + '; drift ' + ' '.join(f'{c}{v:+.1f}%' for c, v in drift.items())))
for r in out: print('\t'.join(r))
