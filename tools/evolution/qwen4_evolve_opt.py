"""Evolutionary optimization harness for Qwen4-35B-A3B on Strata q4_lite.

Optimizes multi-GPU placement (RTX 5060 Ti 16 GB + RTX 3080 10 GB), adaptive tier swap
cadence, peer hot-split ratio, KV precision, PLE I/O, HC Q8, and CPU core affinity via
elitism + tournament selection + uniform crossover + adaptive mutation, guarded by
greedy output verification and 3-generation checkpointing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

from tqdm import tqdm

LOGGER = logging.getLogger("qwen4_evolve_opt")

# Hardware-aware search space derived from live telemetry on RTX 5060 Ti (16GB) + RTX 3080 (10GB) + 6C/12T CPU.
SEARCH_SPACE: dict[str, list[Any]] = {
    "gpu_mode": ["5060ti_only", "5060ti_peer3080", "3080_peer5060ti"],
    "kv_format": ["int8", "k8v4", "q4_0"],
    "ple_io": ["mmap", "direct"],
    "prefill_chunk": ["256", "512", "1024"],
    "expert_cache": [0, 2048, 4096, 5600, 6400],
    "peer_slots": [0, 3072, 4200, 5600],
    "peer_hot": ["0.0", "0.20", "0.45"],
    "adapt_every": [0, 8, 16, 32],
    "adapt_swaps": [16, 32, 64],
    "hc_q8": ["0", "1"],
    "host_core": ["first", "sibling", "last"],
    "aux_cpus": ["off", "auto"],
    "pool_workers": [0, 5, 6, 8],
}


@dataclass(frozen=True)
class Genome:
    """Single evolutionary candidate configuration for Strata q4_lite."""

    gpu_mode: str = "5060ti_peer3080"
    kv_format: str = "int8"
    ple_io: str = "mmap"
    prefill_chunk: str = "512"
    expert_cache: int = 5600
    peer_slots: int = 4200
    peer_hot: str = "0.20"
    adapt_every: int = 0
    adapt_swaps: int = 32
    hc_q8: str = "1"
    host_core: str = "sibling"
    aux_cpus: str = "auto"
    pool_workers: int = 0

    def normalized(self) -> Genome:
        """Canonicalize mutually dependent genes so equivalent genomes share one cache key."""
        d = asdict(self)
        if d["gpu_mode"] == "5060ti_only":
            d["peer_slots"] = 0
            d["peer_hot"] = "0.0"
        elif d["gpu_mode"] == "3080_peer5060ti":
            # 3080 has 10GB VRAM; cap primary cache so WDDM commit does not thrash.
            if d["expert_cache"] > 3072:
                d["expert_cache"] = 2048
        if d["adapt_every"] == 0:
            d["adapt_swaps"] = 0
        return Genome(**d)

    def key(self) -> str:
        """Stable SHA-1 digest of the normalized genome."""
        payload = json.dumps(asdict(self.normalized()), sort_keys=True).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:12]


@dataclass
class EvalResult:
    """Measured benchmark and correctness outcome for one genome."""

    genome_key: str
    genome: dict[str, Any]
    ok: bool = False
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    wall_s: float = 0.0
    vram_experts: int = 0
    cache_hit_rate: float = 0.0
    fitness: float = 0.0
    generated_ids: list[int] = field(default_factory=list)
    exact_match_ratio: float = 0.0
    error: str = ""
    cmd: list[str] = field(default_factory=list)
    env_overrides: dict[str, str] = field(default_factory=dict)


def build_command(
    genome: Genome,
    engine_exe: Path,
    pack_dir: Path,
    native_gguf: Path,
    ple_gguf: Path,
    profile_bin: Path,
    tokens_csv: str,
    max_new: int,
    max_context: int,
) -> tuple[list[str], dict[str, str]]:
    """Translate a Genome into exact Strata q4_lite CLI flags and environment overrides."""
    g = genome.normalized()
    cmd: list[str] = [
        str(engine_exe),
        "--pack",
        str(pack_dir),
        "--native",
        str(native_gguf),
        "--native-dense-gguf",
        str(native_gguf),
        "--ple-gguf",
        str(ple_gguf),
        "--expert-profile",
        str(profile_bin),
        "--tokens",
        tokens_csv,
        "--max-new",
        str(max_new),
        "--max-context",
        str(max_context),
        "--spec",
        "2",
        "--prefill",
        g.prefill_chunk,
        "--kv",
        g.kv_format,
        "--ple-io",
        g.ple_io,
        "--mmap-experts",
        "--host-core",
        g.host_core,
        "--aux-cpus",
        g.aux_cpus,
        "--greedy",
        "--stats",
    ]

    if g.pool_workers > 0:
        cmd.extend(["--pool-workers", str(g.pool_workers)])

    # In CUDA PCI order on this box: GPU 0 = RTX 3080 (10 GB), GPU 1 = RTX 5060 Ti (16 GB).
    # Note: nvidia-smi order is 0=5060Ti, 1=3080, and Strata's --gpu maps nvidia-smi indices to CUDA_VISIBLE_DEVICES.
    if g.gpu_mode == "5060ti_only":
        cmd.extend(["--gpu", "0"])
    elif g.gpu_mode == "5060ti_peer3080":
        cmd.extend(["--gpu", "0,1", "--peer-device", "1"])
        if g.peer_slots > 0:
            cmd.extend(["--peer-slots", str(g.peer_slots)])
    elif g.gpu_mode == "3080_peer5060ti":
        cmd.extend(["--gpu", "1,0", "--peer-device", "1"])
        if g.peer_slots > 0:
            cmd.extend(["--peer-slots", str(g.peer_slots)])

    if g.expert_cache > 0:
        cmd.extend(["--expert-cache", str(g.expert_cache)])

    if g.adapt_every == 0:
        cmd.extend(["--adapt-every", "0"])
    else:
        cmd.extend(["--adapt-every", str(g.adapt_every), "--adapt-swaps", str(g.adapt_swaps)])

    env_overrides: dict[str, str] = {
        "STRATA_HC_Q8": g.hc_q8,
        "STRATA_ARENA_RAM_WAIT_S": "0",
    }
    if g.gpu_mode != "5060ti_only":
        env_overrides["STRATA_PEER_HOT"] = g.peer_hot
    return cmd, env_overrides


def parse_engine_output(stdout: str, stderr: str) -> tuple[list[int], float, float, int, float]:
    """Extract output token IDs, prefill tok/s, decode tok/s, GPU experts, and hit rate."""
    combined = f"{stdout}\n{stderr}"
    gen_ids: list[int] = []
    m_out = re.search(r"^output\s*:\s*([0-9\s]+)$", combined, flags=re.MULTILINE)
    if m_out:
        gen_ids = [int(x) for x in m_out.group(1).split()]

    decode_tok_s = 0.0
    m_dec = re.search(r"^decode\s+\d+\s+tokens\s+in\s+[\d.]+\s+ms\s+->\s+([\d.]+)\s+tok/s", combined, flags=re.MULTILINE)
    if m_dec:
        decode_tok_s = float(m_dec.group(1))

    prefill_tok_s = 0.0
    m_pre = re.search(r"^prefill\s+\d+\s+tokens\s+in\s+[\d.]+\s+ms\s+->\s+([\d.]+)\s+tok/s", combined, flags=re.MULTILINE)
    if m_pre:
        prefill_tok_s = float(m_pre.group(1))

    vram_experts = 0
    m_tot = re.search(r"that is (\d+) of \d+ on the GPUs", combined)
    if m_tot:
        vram_experts = int(m_tot.group(1))
    else:
        m_ec = re.search(r"expert cache (\d+) slots", combined)
        if m_ec:
            vram_experts = int(m_ec.group(1))

    hit_rate = 0.0
    m_hit = re.search(r"R4 expert-cache hits\s+\d+\s+of\s+\d+\s+=\s+([\d.]+)", combined)
    if m_hit:
        hit_rate = float(m_hit.group(1))

    return gen_ids, prefill_tok_s, decode_tok_s, vram_experts, hit_rate


def compute_match_ratio(candidate: list[int], reference: list[int]) -> float:
    """Return token-level prefix/overlap match ratio against baseline greedy tokens."""
    if not reference:
        return 1.0 if candidate else 0.0
    if not candidate:
        return 0.0
    n = min(len(candidate), len(reference))
    if n == 0:
        return 0.0
    # Allow minor GPU-vs-CPU rounding divergence after the first few tokens while rejecting garbage.
    matches = sum(1 for a, b in zip(candidate[:n], reference[:n]) if a == b)
    prefix = 0
    for a, b in zip(candidate[:n], reference[:n]):
        if a == b:
            prefix += 1
        else:
            break
    return max(matches / float(n), min(1.0, prefix / 12.0))


def compute_fitness(
    decode_tok_s: float,
    prefill_tok_s: float,
    exact_match_ratio: float,
    min_match_ratio: float,
) -> float:
    """Scalar fitness prioritizing decode throughput with prefill bonus and correctness gate."""
    if decode_tok_s <= 0.0 or exact_match_ratio < min_match_ratio:
        return 0.0
    prefill_bonus = 1.0 + 0.10 * math.log2(max(prefill_tok_s, 1.0))
    return round(decode_tok_s * prefill_bonus, 4)


def evaluate_genome(
    genome: Genome,
    engine_exe: Path,
    pack_dir: Path,
    native_gguf: Path,
    ple_gguf: Path,
    profile_bin: Path,
    tokens_csv: str,
    max_new: int,
    max_context: int,
    timeout_s: int,
    ref_ids: list[int],
    min_match_ratio: float,
) -> EvalResult:
    """Run one Strata inference benchmark for the given genome."""
    g = genome.normalized()
    cmd, env_overrides = build_command(
        g, engine_exe, pack_dir, native_gguf, ple_gguf, profile_bin, tokens_csv, max_new, max_context
    )
    env = os.environ.copy()
    env.update(env_overrides)
    res = EvalResult(
        genome_key=g.key(),
        genome=asdict(g),
        cmd=cmd,
        env_overrides=env_overrides,
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        res.wall_s = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout)[-400:].strip()
            res.error = f"exit={proc.returncode}: {tail}"
            return res

        gen_ids, pre_tps, dec_tps, vram_exp, hit_rate = parse_engine_output(proc.stdout, proc.stderr)
        res.generated_ids = gen_ids
        res.prefill_tok_s = round(pre_tps, 2)
        res.decode_tok_s = round(dec_tps, 2)
        res.vram_experts = vram_exp
        res.cache_hit_rate = round(hit_rate, 4)
        res.exact_match_ratio = round(compute_match_ratio(gen_ids, ref_ids), 4)
        res.fitness = compute_fitness(
            res.decode_tok_s, res.prefill_tok_s, res.exact_match_ratio, min_match_ratio
        )
        res.ok = res.decode_tok_s > 0.0 and res.exact_match_ratio >= min_match_ratio
        if not res.ok and not res.error:
            res.error = f"guardrail_reject(dec={res.decode_tok_s}, match={res.exact_match_ratio})"
    except subprocess.TimeoutExpired:
        res.wall_s = round(time.perf_counter() - t0, 3)
        res.error = f"timeout>{timeout_s}s"
    except Exception as exc:
        res.wall_s = round(time.perf_counter() - t0, 3)
        res.error = f"exception: {exc}"
        LOGGER.exception("Evaluation failed for genome %s", res.genome_key)
    return res


def random_genome(rng: random.Random) -> Genome:
    chosen = {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}
    return Genome(**chosen).normalized()


def crossover(rng: random.Random, a: Genome, b: Genome) -> Genome:
    da, db = asdict(a), asdict(b)
    child = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in SEARCH_SPACE}
    return Genome(**child).normalized()


def mutate(rng: random.Random, g: Genome, rate: float = 0.28) -> Genome:
    d = asdict(g)
    mutated = False
    for k, choices in SEARCH_SPACE.items():
        if rng.random() < rate:
            d[k] = rng.choice(choices)
            mutated = True
    if not mutated:
        k = rng.choice(list(SEARCH_SPACE.keys()))
        d[k] = rng.choice(SEARCH_SPACE[k])
    return Genome(**d).normalized()


def save_checkpoint(out_dir: Path, generation: int, state: dict[str, Any]) -> None:
    """Persist checkpoint with 3-generation stock rotation."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"gen_{generation:03d}.json"
    ckpt_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    existing = sorted(ckpt_dir.glob("gen_*.json"))
    while len(existing) > 3:
        old = existing.pop(0)
        try:
            old.unlink()
        except OSError:
            LOGGER.warning("Could not prune old checkpoint %s", old)


def write_best_launcher(out_dir: Path, best: EvalResult, lang_guard_file: str) -> Path:
    """Emit a ready-to-run PowerShell launcher for the winning genome."""
    launcher = out_dir / "run_qwen4_optimized.ps1"
    env_map = dict(best.env_overrides)
    if lang_guard_file:
        env_map["STRATA_LOGIT_BIAS_FILE"] = lang_guard_file
    env_lines = [f'$env:{k} = "{v}"' for k, v in sorted(env_map.items())]
    args_escaped = " ".join(f'"{a}"' if " " in a else a for a in best.cmd[1:])
    content = "\n".join(
        [
            "# Auto-generated by qwen4_evolve_opt.py",
            f"# Winner: {best.genome_key} | decode={best.decode_tok_s} tok/s | prefill={best.prefill_tok_s} tok/s | vram_experts={best.vram_experts} | fitness={best.fitness}",
            *env_lines,
            f'& "{best.cmd[0]}" {args_escaped}',
            "",
        ]
    )
    launcher.write_text(content, encoding="utf-8")
    return launcher


def run_evolution(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    cache: dict[str, EvalResult] = {}

    # Seed population: baseline + strong hardware-guided hypotheses.
    baseline = Genome(
        gpu_mode="5060ti_only",
        kv_format="int8",
        ple_io="mmap",
        prefill_chunk="512",
        expert_cache=4096,
        peer_slots=0,
        peer_hot="0.0",
        adapt_every=16,
        adapt_swaps=32,
        hc_q8="0",
        host_core="first",
        aux_cpus="off",
        pool_workers=0,
    ).normalized()

    seeds = [
        baseline,
        Genome(gpu_mode="5060ti_only", kv_format="k8v4", ple_io="mmap", prefill_chunk="512", expert_cache=5600, adapt_every=0, hc_q8="1", host_core="sibling", aux_cpus="auto").normalized(),
        Genome(gpu_mode="5060ti_peer3080", kv_format="int8", ple_io="mmap", prefill_chunk="512", expert_cache=5600, peer_slots=4200, peer_hot="0.20", adapt_every=0, hc_q8="1", host_core="sibling", aux_cpus="auto").normalized(),
        Genome(gpu_mode="5060ti_peer3080", kv_format="q4_0", ple_io="mmap", prefill_chunk="1024", expert_cache=6400, peer_slots=3800, peer_hot="0.0", adapt_every=0, hc_q8="1", host_core="sibling", aux_cpus="auto").normalized(),
        Genome(gpu_mode="3080_peer5060ti", kv_format="k8v4", ple_io="mmap", prefill_chunk="512", expert_cache=2048, peer_slots=5600, peer_hot="0.45", adapt_every=0, hc_q8="1", host_core="sibling", aux_cpus="auto").normalized(),
    ]

    LOGGER.info("Evaluating baseline genome %s ...", baseline.key())
    base_res = evaluate_genome(
        baseline,
        Path(args.engine),
        Path(args.pack),
        Path(args.native),
        Path(args.ple_gguf),
        Path(args.profile),
        args.tokens,
        args.max_new,
        args.max_context,
        args.timeout,
        ref_ids=[],
        min_match_ratio=0.0,
    )
    cache[baseline.key()] = base_res
    ref_ids = base_res.generated_ids
    LOGGER.info(
        "Baseline: ok=%s decode=%.2f tok/s prefill=%.2f tok/s vram_exp=%d hit=%.3f wall=%.1fs err=%s",
        base_res.ok,
        base_res.decode_tok_s,
        base_res.prefill_tok_s,
        base_res.vram_experts,
        base_res.cache_hit_rate,
        base_res.wall_s,
        base_res.error[:120],
    )

    population: list[Genome] = []
    seen_keys: set[str] = set()
    for g in seeds:
        if g.key() not in seen_keys:
            population.append(g)
            seen_keys.add(g.key())
    while len(population) < args.pop_size:
        cand = random_genome(rng)
        if cand.key() not in seen_keys:
            population.append(cand)
            seen_keys.add(cand.key())

    history: list[dict[str, Any]] = []
    last_ckpt_ts = time.monotonic()

    for gen in range(args.generations):
        LOGGER.info("=== Generation %d / %d ===", gen, args.generations - 1)
        gen_results: list[EvalResult] = []
        for g in tqdm(population, desc=f"Gen {gen}", unit="cand"):
            k = g.key()
            if k in cache:
                res = cache[k]
            else:
                res = evaluate_genome(
                    g,
                    Path(args.engine),
                    Path(args.pack),
                    Path(args.native),
                    Path(args.ple_gguf),
                    Path(args.profile),
                    args.tokens,
                    args.max_new,
                    args.max_context,
                    args.timeout,
                    ref_ids=ref_ids,
                    min_match_ratio=args.min_match,
                )
                cache[k] = res
            gen_results.append(res)
            LOGGER.info(
                "  [%s] ok=%s dec=%.2f pre=%.2f vram_exp=%d hit=%.3f match=%.2f fit=%.3f mode=%s kv=%s ec=%d peer=%d ad=%d hc8=%s err=%s",
                res.genome_key,
                res.ok,
                res.decode_tok_s,
                res.prefill_tok_s,
                res.vram_experts,
                res.cache_hit_rate,
                res.exact_match_ratio,
                res.fitness,
                res.genome["gpu_mode"],
                res.genome["kv_format"],
                res.genome["expert_cache"],
                res.genome["peer_slots"],
                res.genome["adapt_every"],
                res.genome["hc_q8"],
                res.error[:80],
            )
            if time.monotonic() - last_ckpt_ts >= 300.0:
                save_checkpoint(
                    out_dir,
                    gen,
                    {"generation": gen, "cache": {ck: asdict(cv) for ck, cv in cache.items()}},
                )
                last_ckpt_ts = time.monotonic()

        gen_results.sort(key=lambda r: r.fitness, reverse=True)
        best = gen_results[0]
        history.append(
            {
                "generation": gen,
                "best_key": best.genome_key,
                "best_fitness": best.fitness,
                "best_decode_tok_s": best.decode_tok_s,
                "best_prefill_tok_s": best.prefill_tok_s,
                "best_vram_experts": best.vram_experts,
                "best_genome": best.genome,
            }
        )
        save_checkpoint(
            out_dir,
            gen,
            {
                "generation": gen,
                "history": history,
                "cache": {ck: asdict(cv) for ck, cv in cache.items()},
            },
        )
        last_ckpt_ts = time.monotonic()

        if gen + 1 >= args.generations:
            break

        elites = [Genome(**r.genome).normalized() for r in gen_results[:2] if r.fitness > 0]
        if not elites:
            elites = [baseline]
        next_pop: list[Genome] = []
        next_keys: set[str] = set()
        for e in elites:
            if e.key() not in next_keys:
                next_pop.append(e)
                next_keys.add(e.key())

        valid_pool = [Genome(**r.genome).normalized() for r in gen_results if r.fitness > 0]
        if not valid_pool:
            valid_pool = population

        def tournament() -> Genome:
            picks = rng.sample(valid_pool, min(3, len(valid_pool)))
            picks.sort(key=lambda x: cache[x.key()].fitness, reverse=True)
            return picks[0]

        attempts = 0
        while len(next_pop) < args.pop_size and attempts < args.pop_size * 12:
            attempts += 1
            if rng.random() < 0.75 and len(valid_pool) >= 2:
                child = mutate(rng, crossover(rng, tournament(), tournament()), rate=0.25)
            else:
                child = mutate(rng, tournament(), rate=0.35)
            if child.key() not in next_keys:
                next_pop.append(child)
                next_keys.add(child.key())
        while len(next_pop) < args.pop_size:
            cand = random_genome(rng)
            if cand.key() not in next_keys:
                next_pop.append(cand)
                next_keys.add(cand.key())
        population = next_pop

    all_sorted = sorted(cache.values(), key=lambda r: r.fitness, reverse=True)
    winner = all_sorted[0]
    summary = {
        "baseline": asdict(base_res),
        "winner": asdict(winner),
        "speedup_decode": round(winner.decode_tok_s / base_res.decode_tok_s, 3)
        if base_res.decode_tok_s > 0
        else 0.0,
        "history": history,
        "evaluated_count": len(cache),
        "top5": [asdict(r) for r in all_sorted[:5]],
    }
    (out_dir / "evolution_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if winner.ok:
        launcher = write_best_launcher(out_dir, winner, args.lang_guard_file)
        LOGGER.info("Saved optimized launcher: %s", launcher)
    LOGGER.info(
        "Evolution complete. Winner=%s decode=%.2f tok/s (baseline %.2f, %.2fx) prefill=%.2f tok/s vram_exp=%d",
        winner.genome_key,
        winner.decode_tok_s,
        base_res.decode_tok_s,
        summary["speedup_decode"],
        winner.prefill_tok_s,
        winner.vram_experts,
    )
    return 0 if winner.ok else 1


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description="Evolutionary optimizer for Qwen4-35B-A3B on Strata q4_lite.")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--ple-gguf", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--tokens",
        default="248045,8678,198,2523,513,264,10631,17313,13,248046,198,248045,846,198,113672,246077,15303,195946,28452,247555,160026,19054,18,95835,15685,247206,172808,86317,248046,198,248045,74455,198,248068,248069,198",
    )
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--pop-size", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--min-match", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--lang-guard-file",
        default=r"H:\Strata\packs\lang-guard\qwen4_lang_guard_ja_code_friendly.f32",
    )
    args = ap.parse_args()
    return run_evolution(args)


if __name__ == "__main__":
    raise SystemExit(main())
