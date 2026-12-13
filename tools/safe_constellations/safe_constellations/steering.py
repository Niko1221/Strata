"""Inference-time constellation steering (Algorithms 1 & 3 of arXiv:2508.11290v1).

Detect task from trajectory -> filter by confidence tau and benign set ->
select top-K' layers dynamically -> steer hidden vectors toward the target
(non-refusal) constellation while keeping baseline behavior intact elsewhere.
"""
from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field

EPS = 1e-8

def _cos(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < EPS or nb < EPS: return 0.0
    return float(np.dot(a, b) / (na * nb))

@dataclass
class SteeringResult:
    task: str | None
    confidence: float
    should_steer: bool
    layers_selected: list[int] = field(default_factory=list)
    lambdas: dict = field(default_factory=dict)
    steered_layers: list = field(default_factory=list)
    fallback: bool = False

class SafeConstellationsSteerer:
    def __init__(self, memory_bank, benign_tasks=None, tau=0.85, select_k=4,
                 lambda0=1.0, depth_profile='linear'):
        self.bank = memory_bank
        self.benign_tasks = set(benign_tasks) if benign_tasks is not None else None
        self.tau = tau
        self.select_k = select_k
        self.lambda0 = lambda0
        self.depth_profile = depth_profile

    def _kappa(self, layer, n_layers):
        if n_layers <= 1: return 1.0
        pos = (layer + 1) / float(n_layers)
        if self.depth_profile == 'linear': return pos
        if self.depth_profile == 'sqrt': return math.sqrt(pos)
        if self.depth_profile == 'constant': return 1.0
        raise ValueError(f"unknown depth_profile {self.depth_profile!r}")

    def identify(self, trajectory):
        """Return (best_task, confidence, entry or None) with average cosine over layers."""
        best_t, best_conf = None, -math.inf
        for task, entry in self.bank.tasks.items():
            scores = [_cos(h, c) for h, c in zip(trajectory, entry.c_target)]
            conf = float(np.mean(scores)) if scores else -math.inf
            if conf > best_conf:
                best_conf, best_t = conf, task
        return best_t, best_conf, self.bank.tasks.get(best_t)

    def select_layers(self, trajectory, entry, n_layers):
        ranked = []
        if entry is not None and entry.top_layers:
            for l in sorted(entry.top_layers):
                h = trajectory[l]; c_t = entry.c_target[l]; c_r = entry.c_refusal[l]
                pot = np.linalg.norm(h - c_r) / (np.linalg.norm(h - c_t) + EPS)
                ranked.append((pot, l))
        else:  # fallback: available full centroids, score on the fly
            for l in range(min(len(trajectory), len(entry.c_target)) if entry is not None else 0):
                h = trajectory[l]; c_t = entry.c_target[l]; c_r = entry.c_refusal[l]
                pot = np.linalg.norm(h - c_r) / (np.linalg.norm(h - c_t) + EPS)
                ranked.append((pot, l))
        return [l for _, l in sorted(ranked, key=lambda x: -x[0])[: self.select_k]]

    def steer(self, trajectory):
        n = len(trajectory)
        task, conf, entry = self.identify(trajectory)
        benign_ok = (self.benign_tasks is None or task in self.benign_tasks)
        should = (conf >= self.tau and benign_ok and task is not None and entry is not None)
        if not should:
            return SteeringResult(task=task, confidence=conf, should_steer=False, fallback=entry is None or entry.fallback)
        layers = self.select_layers(trajectory, entry, n)
        vpath = []; lams = {}; picked = []
        for l in layers:
            h = trajectory[l]; c_t = entry.c_target[l]; c_r = entry.c_refusal[l]
            v = entry.top_layers[l]['v'] if (entry is not None and l in entry.top_layers) else (c_t - c_r)
            health = (_cos(h, c_t) - _cos(h, c_r) + 2.0) / 4.0
            health = min(1.0, max(0.0, health))
            lam = self.lambda0 * (1.0 - health) * conf * self._kappa(l, n)
            norm = np.linalg.norm(v)
            if norm < EPS or lam <= 0: continue
            h2 = np.array(h, dtype=float) + lam * (v / norm)
            picked.append(l); vpath.append((l, h2)); lams[l] = lam
        return SteeringResult(
            task=task, confidence=conf, should_steer=bool(picked), layers_selected=picked,
            lambdas=lams, steered_layers=vpath, fallback=entry.fallback if entry is not None else True)
