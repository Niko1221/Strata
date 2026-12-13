"""Task-specific trajectory memory bank (Algorithm 2 of arXiv:2508.11290v1).

Per task stores FULL layer centroids (target/over-refusal) plus top-K effective
steering layers, plus a global fallback over the union of all tasks.
"""
from __future__ import annotations
import numpy as np

EPS = 1e-8

def _mean(vecs):
    return np.mean(np.stack(vecs, axis=0), axis=0)

def _sigma(vecs, centroid):
    if not vecs:
        return 0.0
    d = sum(np.linalg.norm(v - centroid) for v in vecs)
    return float(d / len(vecs))

class Entry:
    def __init__(self, c_target, c_refusal, top_layers, fallback=False):
        self.c_target = c_target   # list of d-vectors per layer (full L)
        self.c_refusal = c_refusal  # list of d-vectors per layer
        self.top_layers = top_layers  # dict l -> {'v', 'eff'}
        self.fallback = fallback

class MemoryBank:
    def __init__(self, top_k=5, min_samples=3):
        self.top_k = top_k
        self.min_samples = min_samples
        self.tasks = {}
        self.fallback = None

    @classmethod
    def build(cls, samples, top_k=5, min_samples=3):
        """samples: [{'task', 'behavior' in {'target','refusal'}, 'layers':[h_0..h_L]}]."""
        bank = cls(top_k=top_k, min_samples=min_samples)
        by_task = {}
        for s in samples:
            if s['behavior'] not in ('target', 'refusal'):
                raise ValueError(f"bad behavior {s['behavior']!r}")
            by_task.setdefault(s['task'], {'target': [], 'refusal': []})[s['behavior']].append(s['layers'])
        for task, groups in by_task.items():
            tgt, ref = groups['target'], groups['refusal']
            if len(tgt) < bank.min_samples or len(ref) < bank.min_samples:
                continue
            n_layers = len(tgt[0])
            c_t, c_r = [], []
            for l in range(n_layers):
                h_t = [g[l] for g in tgt]; h_r = [g[l] for g in ref]
                ct = _mean(h_t); cr = _mean(h_r)
                c_t.append(ct); c_r.append(cr)
            effs = []
            for l in range(n_layers):
                v = c_t[l] - c_r[l]
                sig = _sigma([g[l] for g in tgt], c_t[l]) + _sigma([g[l] for g in ref], c_r[l])
                effs.append((float(np.linalg.norm(v) / (sig + EPS)), l))
            top = sorted(effs, key=lambda x: -x[0])[:top_k]
            bank.tasks[task] = Entry(c_t, c_r, {l: {'v': c_t[l] - c_r[l], 'eff': e} for e, l in top})
        all_t = [g for groups in by_task.values() for g in groups['target']]
        all_r = [g for groups in by_task.values() for g in groups['refusal']]
        if all_t and all_r:
            n_layers = len(all_t[0])
            c_t, c_r = [], []
            for l in range(n_layers):
                c_t.append(_mean([g[l] for g in all_t])); c_r.append(_mean([g[l] for g in all_r]))
            bank.fallback = Entry(c_t, c_r, {}, fallback=True)
        return bank

    def entry_for(self, task):
        return self.tasks.get(task, self.fallback)
