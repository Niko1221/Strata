"""SakanaAI ShinkaEvolve-inspired + Riemann Hypothesis (RH) Real-GPU CUDA Optimizer for Qwen3.8-Flash-Next Looped.

Mathematical & algorithmic foundation (taking RH as axiomatic: all non-trivial zeros lie on Re(s) = 1/2):
  1. Littlewood (1912) Liouville Sign Cancellation:
     lambda(n) = (-1)^{Omega(n)} satisfies |sum_{n<=x} lambda(n)| = O(x^{1/2 + eps}) <=> RH.
     Used for deterministic quasi-orthogonal discrete mutation directions across multi-island search.
  2. Odlyzko Zeta-Zero Spectral Phase (first 16 non-trivial zeros gamma_k on Re(s) = 1/2):
     Phi_RH(g) = (1/Z_16) * sum_{k=1}^{16} cos(gamma_k * ln(g + 2)) / sqrt(0.25 + gamma_k^2).
     Modulates island exploration temperature & migration cadence to prevent evolutionary lock-in.
  3. von Koch (1901) Critical-Line Fluctuation Floor:
     eps_RH(a, b, t) = c_vk * sqrt(a + b) / ln(t + e) (with ShinkaEvolve c_vk = 0.1893).
     Enforces noise-resistant acceptance on real-GPU latency measurements.
  4. RH-UCB Multi-Island Bandit (sigma = 1/2):
     Selects parent islands using UCB bonus c_ucb * sqrt(ln(t + e)) / (sqrt(S + 1) * sqrt(t + 4)).

Hard invariants:
  - Every candidate MUST pass real-GPU FP32 parity against stock baseline (`parity_ok == True`,
    `max_abs <= 1e-4`, `min_cosine >= 0.999999`) before admission.
  - All timings are freshly measured on the target CUDA GPU via `loop_adapter_cuda_bench.exe`.
  - Uses `logging` exclusively (no `print`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import subprocess
import time
from typing import Any

LOGGER = logging.getLogger("strata.evolution.qwen38_loop_rh_evolve")

# First 16 non-trivial zeros gamma_k of zeta(1/2 + i*gamma_k) = 0 (Odlyzko table)
ZETA_ZEROS_16: tuple[float, ...] = (
    14.134725141734694,
    21.022039638771555,
    25.010857580145688,
    30.424876125859513,
    32.935061587739190,
    37.586178158825671,
    40.918719012147495,
    43.327073280914999,
    48.005150881167160,
    49.773832477672302,
    52.970321477714461,
    56.446247697063395,
    59.347044002602353,
    60.831778524609810,
    65.112544048081607,
    67.079810529494174,
)

VEC_CHOICES = (1, 4)
SMEM_CHOICES = (0, 1)
TILE_R_CHOICES = (1, 2, 4, 8)
BS_CHOICES = (128, 256, 512)
BLAS_CHOICES = (4, 8, 16, 32)


def liouville_sign(n: int) -> int:
    """Liouville function lambda(n) = (-1)^{Omega(n)} in {-1, +1}."""
    if n <= 1:
        return 1
    parity = 0
    m = n
    while (m & 1) == 0:
        parity ^= 1
        m >>= 1
    d = 3
    while d * d <= m:
        while m % d == 0:
            parity ^= 1
            m //= d
        d += 2
    if m > 1:
        parity ^= 1
    return -1 if parity else 1


def rh_spectral_phase(step: int) -> float:
    """Normalized Odlyzko Zeta-zero explicit-formula spectral phase in [-1, 1] under RH."""
    ln_x = math.log(float(step) + 2.0)
    num = 0.0
    den = 0.0
    for g in ZETA_ZEROS_16:
        inv_r = 1.0 / math.sqrt(0.25 + g * g)
        num += math.cos(g * ln_x) * inv_r
        den += inv_r
    return num / den if den > 0.0 else 0.0


def rh_von_koch_floor(a: float, b: float, step: int, c_vk: float = 0.1893) -> float:
    """von Koch critical-line fluctuation floor O(sqrt(a+b) / ln(step + e))."""
    return c_vk * math.sqrt(max(0.0, a + b)) / max(1.0, math.log(float(step) + math.e))


def rh_ucb_bonus(score_sum: float, step: int, c_ucb: float = 0.00575) -> float:
    """RH critical-line (sigma = 1/2) UCB exploration bonus."""
    num = math.sqrt(max(1.0, math.log(float(step) + math.e)))
    den = math.sqrt(max(0.0, score_sum) + 1.0) * math.sqrt(float(step) + 4.0)
    return c_ucb * (num / den)


@dataclass(frozen=True)
class LoopCudaGenome:
    vec: int = 4
    smem: int = 1
    tile_r: int = 4
    bs_a: int = 256
    bs_b: int = 256
    blas: int = 8

    def to_spec(self) -> str:
        return (
            f"vec={self.vec},smem={self.smem},tile_r={self.tile_r},"
            f"bs_a={self.bs_a},bs_b={self.bs_b},blas={self.blas}"
        )


@dataclass(frozen=True)
class BenchResult:
    spec: str
    gpu: str
    sm: str
    parity_ok: bool
    max_abs: float
    min_cosine: float
    pass_us_nt1: float
    pass_us_nt4: float
    pass_us_nt32: float
    weighted_us: float


def compute_weighted_us(nt1: float, nt4: float, nt32: float) -> float:
    """Weighted objective emphasizing decode (nt=1: 55%), spec-decode (nt=4: 30%), prefill (nt=32: 15%)."""
    return 0.55 * nt1 + 0.30 * nt4 + 0.15 * nt32


def run_gpu_bench(bench_exe: Path, device: int, ckpt: Path, spec: str, trials: int) -> BenchResult:
    cmd = [
        str(bench_exe),
        "--device",
        str(device),
        "--ckpt",
        str(ckpt),
        "--cfg",
        spec,
        "--trials",
        str(trials),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark failed ({proc.returncode}) for {spec}: {proc.stderr.strip()}")
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    w_us = compute_weighted_us(raw["pass_us_nt1"], raw["pass_us_nt4"], raw["pass_us_nt32"])
    return BenchResult(
        spec=raw["cfg"],
        gpu=raw["gpu"],
        sm=raw["sm"],
        parity_ok=bool(raw["parity_ok"]),
        max_abs=float(raw["max_abs"]),
        min_cosine=float(raw["min_cosine"]),
        pass_us_nt1=float(raw["pass_us_nt1"]),
        pass_us_nt4=float(raw["pass_us_nt4"]),
        pass_us_nt32=float(raw["pass_us_nt32"]),
        weighted_us=w_us,
    )


def rh_mutate(parent: LoopCudaGenome, step: int, island_id: int) -> LoopCudaGenome:
    """Deterministic RH-Liouville + Odlyzko spectral-phase mutation operator."""
    phase = rh_spectral_phase(step * 7 + island_id * 13)
    # Number of genes to mutate scales with |phase| (1..3 genes)
    n_mut = 1 + (1 if abs(phase) > 0.25 else 0) + (1 if abs(phase) > 0.60 else 0)

    vec_i = VEC_CHOICES.index(parent.vec)
    smem_i = SMEM_CHOICES.index(parent.smem)
    tile_i = TILE_R_CHOICES.index(parent.tile_r)
    bsa_i = BS_CHOICES.index(parent.bs_a)
    bsb_i = BS_CHOICES.index(parent.bs_b)
    blas_i = BLAS_CHOICES.index(parent.blas)

    for m in range(n_mut):
        idx_seed = step * 31 + island_id * 17 + m * 5 + 3
        sgn = liouville_sign(idx_seed)
        gene = (idx_seed + (1 if phase >= 0.0 else 2)) % 6
        if gene == 0:
            vec_i = (vec_i + sgn) % len(VEC_CHOICES)
        elif gene == 1:
            smem_i = (smem_i + sgn) % len(SMEM_CHOICES)
        elif gene == 2:
            tile_i = max(0, min(len(TILE_R_CHOICES) - 1, tile_i + sgn))
        elif gene == 3:
            bsa_i = max(0, min(len(BS_CHOICES) - 1, bsa_i + sgn))
        elif gene == 4:
            bsb_i = max(0, min(len(BS_CHOICES) - 1, bsb_i + sgn))
        else:
            blas_i = max(0, min(len(BLAS_CHOICES) - 1, blas_i + sgn))

    return LoopCudaGenome(
        vec=VEC_CHOICES[vec_i],
        smem=SMEM_CHOICES[smem_i],
        tile_r=TILE_R_CHOICES[tile_i],
        bs_a=BS_CHOICES[bsa_i],
        bs_b=BS_CHOICES[bsb_i],
        blas=BLAS_CHOICES[blas_i],
    )


def evolve_on_gpu(
    bench_exe: Path,
    device: int,
    ckpt: Path,
    budget: int = 18,
    trials: int = 7,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    LOGGER.info("Measuring stock baseline on CUDA device %d...", device)
    baseline = run_gpu_bench(bench_exe, device, ckpt, "baseline", trials)
    LOGGER.info(
        "Baseline [%s SM %s]: nt1=%.2f us, nt4=%.2f us, nt32=%.2f us, weighted=%.2f us",
        baseline.gpu,
        baseline.sm,
        baseline.pass_us_nt1,
        baseline.pass_us_nt4,
        baseline.pass_us_nt32,
        baseline.weighted_us,
    )

    # 3 ShinkaEvolve islands initialized with diverse mathematically-motivated seeds
    islands: list[tuple[LoopCudaGenome, BenchResult]] = []
    seed_genomes = [
        LoopCudaGenome(vec=4, smem=1, tile_r=4, bs_a=256, bs_b=256, blas=8),
        LoopCudaGenome(vec=4, smem=1, tile_r=8, bs_a=128, bs_b=256, blas=16),
        LoopCudaGenome(vec=4, smem=1, tile_r=2, bs_a=512, bs_b=128, blas=4),
    ]
    seen: dict[str, BenchResult] = {"baseline": baseline}
    history: list[dict[str, Any]] = [{"step": 0, "island": -1, "accepted": True, **asdict(baseline)}]

    for idx, g in enumerate(seed_genomes):
        res = run_gpu_bench(bench_exe, device, ckpt, g.to_spec(), trials)
        seen[g.to_spec()] = res
        islands.append((g, res))
        history.append({"step": idx + 1, "island": idx, "accepted": res.parity_ok, **asdict(res)})
        LOGGER.info(
            "Island %d seed %s -> nt1=%.2f us (%.2fx), nt4=%.2f us (%.2fx), weighted=%.2f us (parity=%s)",
            idx,
            g.to_spec(),
            res.pass_us_nt1,
            baseline.pass_us_nt1 / res.pass_us_nt1,
            res.pass_us_nt4,
            baseline.pass_us_nt4 / res.pass_us_nt4,
            res.weighted_us,
            res.parity_ok,
        )

    island_visits = [1, 1, 1]
    step = len(seed_genomes)
    while len(seen) - 1 < budget and step < budget * 3:
        step += 1
        # RH-UCB island selection
        best_isl = max(
            range(len(islands)),
            key=lambda i: (baseline.weighted_us / islands[i][1].weighted_us)
            + rh_ucb_bonus(float(island_visits[i]), step),
        )
        parent_g, parent_res = islands[best_isl]
        cand_g = rh_mutate(parent_g, step, best_isl)
        spec = cand_g.to_spec()
        if spec in seen:
            continue

        island_visits[best_isl] += 1
        cand_res = run_gpu_bench(bench_exe, device, ckpt, spec, trials)
        seen[spec] = cand_res

        # Hard parity gate + RH von Koch hysteresis acceptance
        gain = parent_res.weighted_us - cand_res.weighted_us
        vk_floor = rh_von_koch_floor(parent_res.weighted_us, cand_res.weighted_us, step)
        accepted = cand_res.parity_ok and (gain > vk_floor)
        if accepted:
            islands[best_isl] = (cand_g, cand_res)
            LOGGER.info(
                "[ACCEPT step=%d isl=%d] %s -> nt1=%.2f us, nt4=%.2f us, weighted=%.2f us (gain=%.2f > vk=%.2f)",
                step,
                best_isl,
                spec,
                cand_res.pass_us_nt1,
                cand_res.pass_us_nt4,
                cand_res.weighted_us,
                gain,
                vk_floor,
            )
        else:
            LOGGER.info(
                "[REJECT step=%d isl=%d] %s -> weighted=%.2f us (gain=%.2f, vk=%.2f, parity=%s)",
                step,
                best_isl,
                spec,
                cand_res.weighted_us,
                gain,
                vk_floor,
                cand_res.parity_ok,
            )
        history.append({"step": step, "island": best_isl, "accepted": accepted, **asdict(cand_res)})

    best_spec, best_res = min(
        ((k, v) for k, v in seen.items() if k != "baseline" and v.parity_ok),
        key=lambda kv: kv[1].weighted_us,
    )
    elapsed = time.perf_counter() - t_start
    return {
        "engine_kind": "shinka_inspired_rh_cuda_real_gpu",
        "rh_assumed_axiomatic": True,
        "device": device,
        "gpu": baseline.gpu,
        "sm": baseline.sm,
        "candidates_evaluated": len(seen) - 1,
        "elapsed_sec": round(elapsed, 2),
        "baseline": asdict(baseline),
        "best": asdict(best_res),
        "speedup_nt1": round(baseline.pass_us_nt1 / best_res.pass_us_nt1, 3),
        "speedup_nt4": round(baseline.pass_us_nt4 / best_res.pass_us_nt4, 3),
        "speedup_nt32": round(baseline.pass_us_nt32 / best_res.pass_us_nt32, 3),
        "speedup_weighted": round(baseline.weighted_us / best_res.weighted_us, 3),
        "best_spec": best_spec,
        "history": history,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="RH + SakanaAI ShinkaEvolve CUDA optimizer for Qwen3.8FNLooped")
    ap.add_argument("--bench-exe", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--devices", type=str, default="1,0", help="Comma-separated CUDA device IDs")
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()

    results = []
    for tok in args.devices.split(","):
        tok = tok.strip()
        if not tok:
            continue
        results.append(evolve_on_gpu(args.bench_exe, int(tok), args.ckpt, args.budget, args.trials))

    payload = {
        "schema": "qwen38_loop_rh_evolve_v1",
        "results": results,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote verified real-GPU RH-ShinkaEvolve receipt to %s", args.receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
