"""Sweep q38_rh_cuda_bench PQ2 configurations with paired repeats and exact Wilcoxon/Holm tests.

Each bench run prints one JSON line; pq2_p2_dp4a_us is the paired metric.
"""
import itertools
import json
import subprocess
import sys

import os
EXE = os.environ.get('PQ2_BENCH', r'C:\Users\downl\AppData\Local\Temp\opencode\h0127-build\q38_rh_cuda_bench.exe')
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 25
CONFIGS = list(itertools.product((2, 4, 8), (4, 8), (0, 1)))


def run(device, config):
    rows, warps, smem = config
    out = subprocess.run(
        [EXE, '--device', str(device), '--iters', str(ITERS),
         '--pq2-rows', str(rows), '--pq2-warps', str(warps), '--pq2-smem', str(smem)],
        capture_output=True, text=True, timeout=1800)
    lines = [l for l in out.stdout.splitlines() if l.startswith('{')]
    if not lines:
        raise SystemExit(f'no result for {config} device {device}: {out.stderr[-300:]}')
    record = json.loads(lines[-1])
    if out.returncode != 0:
        raise SystemExit(f'numerical check failed for {config}: err fields {record.get("pq2_err")} {record.get("pq2_dp4a_err")}')
    return record


def wilcoxon_exact(diffs):
    """Two-sided exact Wilcoxon signed-rank p for nonzero paired differences."""
    diffs = [d for d in diffs if d != 0]
    n = len(diffs)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:  # average ranks for ties
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    positive = sum(r for r, d in zip(ranks, diffs) if d > 0)
    total = sum(ranks)
    stats = []
    for mask in range(1 << n):  # exact null distribution of W+
        stats.append(sum(ranks[k] for k in range(n) if mask >> k & 1))
    hits = sum(1 for s in stats if s >= positive or s <= total - positive)
    observed = min(positive, total - positive)
    extreme = sum(1 for s in stats if min(s, total - s) <= observed)
    return extreme / len(stats)


def holm(pairs):
    ordered = sorted(pairs, key=lambda p: p[1])
    out, running = [], 1.0
    for i, (name, p) in enumerate(ordered):
        adjusted = min(running, p * (len(ordered) - i))
        running = adjusted
        out.append((name, p, adjusted))
    return out


samples = {}
failed = []
for config in CONFIGS:
    key = 'x'.join(map(str, config))
    try:
        for repeat in range(REPEATS):
            record = run(0, config)
            samples.setdefault(key, []).append(record['pq2_p2_dp4a_us'])
            print(f'{key} run {repeat}: {record["pq2_p2_dp4a_us"]:.3f} us', flush=True)
    except SystemExit as exc:
        failed.append(key)
        print(f'{key}: invalid configuration, skipped ({exc})', flush=True)

means = {k: sum(v) / len(v) for k, v in samples.items()}
best = min(means, key=means.get)
print(f'\nbest {best}: {means[best]:.3f} us  (all: ' +
      ', '.join(f'{k}={means[k]:.1f}' for k in sorted(means, key=means.get)) + ')')

tests = [(k, wilcoxon_exact([a - b for a, b in zip(samples[k], samples[best])]))
         for k in samples if k != best]
for name, raw, adjusted in holm(tests):
    verdict = 'significant' if adjusted < 0.05 else 'not significant'
    print(f'{best} vs {name}: raw p={raw:.4f} holm p={adjusted:.4f} {verdict}')

for device in (1,):
    stock = [run(device, (4, 4, 1))['pq2_p2_dp4a_us'] for _ in range(REPEATS)]
    tuned = [run(device, tuple(map(int, best.split('x'))))['pq2_p2_dp4a_us'] for _ in range(REPEATS)]
    p = wilcoxon_exact([a - b for a, b in zip(stock, tuned)])
    print(f'device {device}: stock {sum(stock)/len(stock):.3f} us, tuned {sum(tuned)/len(tuned):.3f} us, p={p:.4f}')
