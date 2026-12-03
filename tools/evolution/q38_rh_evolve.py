#!/usr/bin/env python3
"""RH-Inspired SakanaAI ShinkaEvolve CUDA Optimizer for Strata Q38.

Uses three RH-inspired search heuristics evaluated empirically on hardware
(no number-theoretic theorem is claimed to prove GPU latency or cache bounds):
  1. Riemann-Zero Quasi-Monte Carlo (QMC) initial population coverage
  2. Schoenfeld-shaped decaying UCB exploration bonus
  3. Montgomery GUE pair-correlation repulsion diversity regularization

Evaluates real CUDA microbenchmarks (`q38_rh_cuda_bench.exe`) on both
RTX 5060 Ti (SM 12.0, GPU 0) and RTX 3080 (SM 8.6, GPU 1), and records
measured timings and numerical parity errors.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm absent
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

LOGGER = logging.getLogger("q38_rh_evolve")

RIEMANN_ZEROS: Tuple[float, ...] = (
    14.1347251417346938, 21.0220396387715550, 25.0108575801456888, 30.4248761258595132,
    32.9350615877391897, 37.5861781588256713, 40.9187190121474951, 43.3270732809149995,
    48.0051508811671597, 49.7738324776723022, 52.9703214777144606, 56.4462476970633948,
    59.3470440026023531, 60.8317785246098098, 65.1125440480816067, 67.0798105294941737,
)

PQ2_ROWS_CHOICES = (2, 4)
PQ2_WARPS_CHOICES = (4, 8)
PQ2_SMEM_CHOICES = (0, 1)
STREAM_K_WAVES_CHOICES = (0, 2, 4, 8)
RMS_BS_CHOICES = (128, 256, 512)
RMS_VEC4_CHOICES = (0, 1)
ATTN_SPLITS_CHOICES = (1, 2, 4, 8, 16)
ATTN_EXP2_CHOICES = (0, 1)


@dataclass(frozen=True)
class Candidate:
    pq2_rows: int
    pq2_warps: int
    pq2_smem: int
    stream_k_waves: int
    rms_bs: int
    rms_vec4: int
    attn_splits: int
    attn_exp2: int

    def normalized(self) -> "Candidate":
        smem = self.pq2_smem
        if self.pq2_rows == 2 and self.pq2_warps == 8:
            smem = 1
        vec4 = 1 if self.rms_bs in (128, 512) else self.rms_vec4
        return Candidate(
            pq2_rows=self.pq2_rows,
            pq2_warps=self.pq2_warps,
            pq2_smem=smem,
            stream_k_waves=self.stream_k_waves,
            rms_bs=self.rms_bs,
            rms_vec4=vec4,
            attn_splits=self.attn_splits,
            attn_exp2=self.attn_exp2,
        )

    def coords(self) -> Tuple[float, ...]:
        return (
            PQ2_ROWS_CHOICES.index(self.pq2_rows) / 1.0,
            PQ2_WARPS_CHOICES.index(self.pq2_warps) / 1.0,
            float(self.pq2_smem),
            STREAM_K_WAVES_CHOICES.index(self.stream_k_waves) / 3.0,
            RMS_BS_CHOICES.index(self.rms_bs) / 2.0,
            float(self.rms_vec4),
            ATTN_SPLITS_CHOICES.index(self.attn_splits) / 4.0,
            float(self.attn_exp2),
        )


def schoenfeld_rh_ucb(total_evals: int, visits: int) -> float:
    """Schoenfeld (1976) RH-conditional exploration envelope."""
    x = max(73.2, float(total_evals) * 8.0)
    env = (math.log(x) ** 2) / (8.0 * math.pi * math.sqrt(x))
    return env / math.sqrt(max(1, visits))


def gue_repulsion(a: Candidate, b: Candidate) -> float:
    """Montgomery GUE pair-correlation repulsion between two schedules."""
    ca, cb = a.coords(), b.coords()
    u = math.sqrt(sum((x - y) ** 2 for x, y in zip(ca, cb)))
    if u < 1e-9:
        return 0.0
    s = math.sin(math.pi * u) / (math.pi * u)
    return max(0.0, 1.0 - s * s)


def rh_qmc_candidate(idx: int) -> Candidate:
    """Riemann-zero Quasi-Monte Carlo candidate generator."""
    def pick(dim: int, choices: Tuple[int, ...]) -> int:
        z = RIEMANN_ZEROS[(idx + dim * 3) % len(RIEMANN_ZEROS)]
        frac = (z * (0.6180339887498949 + 0.137 * dim) + 0.071 * idx) % 1.0
        return choices[min(len(choices) - 1, int(frac * len(choices)))]

    return Candidate(
        pq2_rows=pick(0, PQ2_ROWS_CHOICES),
        pq2_warps=pick(1, PQ2_WARPS_CHOICES),
        pq2_smem=pick(2, PQ2_SMEM_CHOICES),
        stream_k_waves=pick(3, STREAM_K_WAVES_CHOICES),
        rms_bs=pick(4, RMS_BS_CHOICES),
        rms_vec4=pick(5, RMS_VEC4_CHOICES),
        attn_splits=pick(6, ATTN_SPLITS_CHOICES),
        attn_exp2=pick(7, ATTN_EXP2_CHOICES),
    ).normalized()


def mutate_rh(parent: Candidate, step: int) -> Candidate:
    """Single-gene or dual-gene Riemann-zero guided mutation."""
    z = RIEMANN_ZEROS[step % len(RIEMANN_ZEROS)]
    gene = int((z * 100.0 + step) % 8)
    vals = list(asdict(parent).values())
    domains = (
        PQ2_ROWS_CHOICES, PQ2_WARPS_CHOICES, PQ2_SMEM_CHOICES, STREAM_K_WAVES_CHOICES,
        RMS_BS_CHOICES, RMS_VEC4_CHOICES, ATTN_SPLITS_CHOICES, ATTN_EXP2_CHOICES,
    )
    dom = domains[gene]
    cur_i = dom.index(vals[gene])
    vals[gene] = dom[(cur_i + 1 + (step % max(1, len(dom) - 1))) % len(dom)]
    return Candidate(*vals).normalized()


def evaluate(bench_exe: Path, device: int, cand: Candidate, iters: int, ctx: int) -> Dict[str, object]:
    cmd = [
        str(bench_exe),
        "--device", str(device),
        "--iters", str(iters),
        "--ctx", str(ctx),
        "--pq2-rows", str(cand.pq2_rows),
        "--pq2-warps", str(cand.pq2_warps),
        "--pq2-smem", str(cand.pq2_smem),
        "--stream-k-waves", str(cand.stream_k_waves),
        "--rms-bs", str(cand.rms_bs),
        "--rms-vec4", str(cand.rms_vec4),
        "--attn-splits", str(cand.attn_splits),
        "--attn-exp2", str(cand.attn_exp2),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"bench failed (rc={proc.returncode}): {proc.stderr.strip()}")
    line = proc.stdout.strip().splitlines()[-1]
    data = json.loads(line)
    data["candidate"] = asdict(cand)
    return data


def evolve_device(bench_exe: Path, device: int, budget: int, iters: int, ctx: int) -> Dict[str, object]:
    archive: Dict[Candidate, Dict[str, object]] = {}
    visits: Dict[Candidate, int] = {}

    # Phase 1: Riemann-Zero QMC initialization (first half of budget)
    qmc_n = max(6, budget // 2)
    step = 0
    for idx in tqdm(range(qmc_n * 3), desc=f"GPU {device} RH-QMC", leave=False):
        if len(archive) >= qmc_n:
            break
        cand = rh_qmc_candidate(idx)
        if cand in archive:
            continue
        res = evaluate(bench_exe, device, cand, iters, ctx)
        archive[cand] = res
        visits[cand] = 1
        step += 1

    # Phase 2: Schoenfeld RH-UCB + GUE-repulsion ShinkaEvolve loop
    for gen in tqdm(range(budget - len(archive)), desc=f"GPU {device} ShinkaEvolve", leave=False):
        # Select parent maximizing fitness + RH-UCB + GUE diversity
        best_parent: Optional[Candidate] = None
        best_score = -1e18
        total_evals = len(archive)
        for cand, res in archive.items():
            speedup = float(res["layer_speedup"])
            div = sum(gue_repulsion(cand, other) for other in archive if other != cand) / max(1, len(archive) - 1)
            score = speedup + schoenfeld_rh_ucb(total_evals, visits[cand]) + 0.05 * div
            if score > best_score:
                best_score = score
                best_parent = cand
        assert best_parent is not None
        visits[best_parent] += 1
        child = mutate_rh(best_parent, step + gen)
        retry = 0
        while child in archive and retry < 12:
            retry += 1
            child = mutate_rh(best_parent, step + gen + retry * 7)
        if child not in archive:
            res = evaluate(bench_exe, device, child, iters, ctx)
            archive[child] = res
            visits[child] = 1

    best_cand = max(archive.keys(), key=lambda c: float(archive[c]["layer_speedup"]))
    best_res = archive[best_cand]
    LOGGER.info(
        "GPU %d (%s, SM %s) winner: layer %.3fx (PQ2 %.3fx, RMS %.3fx, Attn %.3fx) cfg=%s",
        device,
        best_res["name"],
        best_res["sm"],
        best_res["layer_speedup"],
        best_res["pq2_speedup"],
        best_res["rms_speedup"],
        best_res["attn_speedup"],
        asdict(best_cand),
    )
    return {
        "device": device,
        "gpu_name": best_res["name"],
        "sm": best_res["sm"],
        "sms": best_res["sms"],
        "evaluations": len(archive),
        "best": best_res,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="RH-ShinkaEvolve Q38 CUDA Optimizer")
    ap.add_argument("--bench", type=Path, required=True, help="Path to q38_rh_cuda_bench.exe")
    ap.add_argument("--devices", type=str, default="0,1", help="Comma-separated CUDA device IDs")
    ap.add_argument("--budget", type=int, default=14, help="Evaluations per GPU")
    ap.add_argument("--iters", type=int, default=25, help="Timing iterations per evaluation")
    ap.add_argument("--ctx", type=int, default=2048, help="KV cache length for attention bench")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    args = ap.parse_args()

    results = []
    for tok in args.devices.split(","):
        dev = int(tok.strip())
        results.append(evolve_device(args.bench, dev, args.budget, args.iters, args.ctx))

    report = {
        "framework": "Strata Q38 RH-Inspired ShinkaEvolve",
        "heuristic_note": "Riemann-zero QMC, Schoenfeld-shaped UCB, and GUE diversity are RH-inspired search heuristics evaluated empirically on RTX 5060 Ti (SM 12.0) and RTX 3080 (SM 8.6).",
        "gpus": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote receipt to %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
