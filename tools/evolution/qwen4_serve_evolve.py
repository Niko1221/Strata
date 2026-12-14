"""Serve-protocol evolutionary optimizer for Qwen4-35B-A3B on Strata q4_lite (2GPU Layer Split + Language Guard).

Unlocks Strata's full 2-GPU layer-split (`--layer-split auto --trim-stage-weights --pipeline-windows`),
resident VRAM expert placement (~22 GiB across RTX 5060 Ti 16 GB + RTX 3080 10 GB),
router-residency algorithmic bias (`STRATA_ROUTE_RESIDENT`), speculative suffix drafting,
and zero-overhead GPU-kernel Language Guard (`--logit-bias-file`).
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

LOGGER = logging.getLogger("qwen4_serve_evolve")

SEARCH_SPACE: dict[str, list[Any]] = {
    "gpu_order": ["0,1", "1,0"],
    "layer_split": ["auto", "14", "15", "16", "18", "20", "22", "24"],
    "pipeline_windows": [0, 1, 2],
    "kv_format": ["int8", "k8v4", "q4_0"],
    "ple_io": ["mmap", "direct"],
    "prefill_chunk": ["1024", "2048", "4096", "auto"],
    "spec_window": [2, 4, 6],
    "hc_q8": ["0", "1"],
    "spec_cost": ["0", "1"],
    "small_unr": ["0", "3"],
    "fs_slots": ["0", "4", "8"],  # Speculating Experts (arXiv:2603.19289) ForesightSwap look-ahead
    "prefill_cpu_share": ["0", "auto"],
    "host_core": ["first", "sibling"],
    "aux_cpus": ["off", "auto"],
}


@dataclass(frozen=True)
class ServeGenome:
    gpu_order: str = "0,1"
    layer_split: str = "15"
    pipeline_windows: int = 2
    kv_format: str = "q4_0"
    ple_io: str = "mmap"
    prefill_chunk: str = "4096"
    spec_window: int = 4
    hc_q8: str = "1"
    spec_cost: str = "1"
    small_unr: str = "3"
    fs_slots: str = "4"
    prefill_cpu_share: str = "0"
    host_core: str = "sibling"
    aux_cpus: str = "auto"

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode("utf-8")).hexdigest()[:12]


def roofline_surrogate_score(
    g: ServeGenome,
    max_context: int,
    *,
    vram_gb: tuple[float, float] = (14.5, 9.6),
    bw_gbps: tuple[float, float] = (448.0, 760.0),
    n_layers: int = 40,
    expert_gb_total: float = 19.6,
    active_gb_per_tok: float = 1.85,
) -> float:
    """Analytical Roofline + Zipf residency surrogate for heterogeneous 2-GPU pre-screening.

    Models RTX 5060 Ti (16 GB, 448 GB/s, sm_120) + RTX 3080 (10 GB, 760 GB/s, sm_86)
    bandwidth asymmetry and expert residency fraction so clearly sub-optimal genomes are
    pruned in O(1) before paying 30-60s of real-hardware startup cost.
    """
    order = (0, 1) if g.gpu_order == "0,1" else (1, 0)
    v0, v1 = vram_gb[order[0]], vram_gb[order[1]]
    b0, b1 = bw_gbps[order[0]], bw_gbps[order[1]]
    kv_bytes_per_tok_layer = {"q4_0": 1800.0, "k8v4": 2400.0, "int8": 3200.0}.get(g.kv_format, 2400.0)
    kv_gb_total = (kv_bytes_per_tok_layer * max_context * 10) / (1024.0 ** 3)  # 10 full-attn layers in Qwen4-35B-A3B
    if g.layer_split == "auto":
        # Approximate optimal split proportional to usable VRAM
        k = max(1, min(n_layers - 1, round(n_layers * v0 / max(v0 + v1, 1e-6))))
    else:
        k = max(1, min(n_layers - 1, int(g.layer_split)))
    f0, f1 = k / n_layers, (n_layers - k) / n_layers
    # Available VRAM after dense weights (~2.2 GB total) and KV cache
    cap0 = max(0.0, v0 - (2.2 + kv_gb_total) * f0)
    cap1 = max(0.0, v1 - (2.2 + kv_gb_total) * f1)
    need0, need1 = expert_gb_total * f0, expert_gb_total * f1
    res0 = min(1.0, cap0 / max(need0, 1e-6))
    res1 = min(1.0, cap1 / max(need1, 1e-6))
    # Zipf s=1.2 hit probability mass approximation: h(r) = 1 - (1 - r)^1.6
    miss_prob = f0 * ((1.0 - res0) ** 1.6) + f1 * ((1.0 - res1) ** 1.6)
    # Per-token latency (ms): Roofline HBM read time + PCIe Gen3 miss penalty (~12 GB/s)
    t_hbm_ms = 1000.0 * active_gb_per_tok * (f0 / b0 + f1 / b1)
    t_miss_ms = 1000.0 * (active_gb_per_tok * miss_prob) / 10.0
    t_pipe_bonus = 0.94 if g.pipeline_windows >= 1 else 1.0
    t_spec_bonus = 0.95 if g.spec_cost == "1" else 1.0
    t_tok_ms = (t_hbm_ms + t_miss_ms) * t_pipe_bonus * t_spec_bonus
    pred_dec = 1000.0 / max(t_tok_ms, 0.5)
    prefill_mult = {"4096": 1.12, "2048": 1.05, "1024": 1.0, "auto": 1.02}.get(g.prefill_chunk, 1.0)
    return round(0.75 * pred_dec + 0.25 * (100.0 * prefill_mult), 4)



@dataclass
class ServeEval:
    genome_key: str
    genome: dict[str, Any]
    ok: bool = False
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    ttft_ms: float = 0.0
    load_s: float = 0.0
    fitness: float = 0.0
    generated_ids: list[int] = field(default_factory=list)
    non_jis_count: int = 0
    error: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


def build_serve_args(
    g: ServeGenome,
    pack_dir: Path,
    native_gguf: Path,
    ple_gguf: Path,
    profile_bin: Path,
    bias_file: Path | None,
    max_context: int,
) -> tuple[list[str], dict[str, str]]:
    args = [
        "--serve",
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
        "--gpu",
        g.gpu_order,
        "--layer-split",
        g.layer_split,
        "--trim-stage-weights",
        "--pipeline-windows",
        str(g.pipeline_windows),
        "--kv",
        g.kv_format,
        "--ple-io",
        g.ple_io,
        "--prefill",
        g.prefill_chunk,
        "--spec",
        str(g.spec_window),
        "--suffix-draft",
        "3",
        "--max-context",
        str(max_context),
        "--mmap-experts",
        "--host-core",
        g.host_core,
        "--aux-cpus",
        g.aux_cpus,
    ]
    if bias_file and bias_file.is_file():
        args.extend(["--logit-bias-file", str(bias_file)])

    env = {
        # CUDA may enumerate devices before the native --gpu parser runs.
        # Pass the same PCI order at process creation, scoped to this candidate.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": g.gpu_order,
        "STRATA_HC_Q8": g.hc_q8,
        "STRATA_SPEC_COST": g.spec_cost,
        "STRATA_SMALL_UNR": g.small_unr,
        "STRATA_EC_VMM_FALLBACK": "1",
        "STRATA_DMA_BATCH": "1",
        "STRATA_PHOTON_KV": "1",
        "STRATA_FS_SLOTS": g.fs_slots,
        "STRATA_FS_AHEAD": "1" if g.fs_slots != "0" else "0",
        "STRATA_PREFILL_CPU_SHARE": g.prefill_cpu_share,
        "STRATA_ARENA_RAM_WAIT_S": "0",
    }
    if bias_file and bias_file.is_file():
        env["STRATA_LOGIT_BIAS_FILE"] = str(bias_file)
    return args, env


def korobov_qmc_genomes(n: int) -> list[ServeGenome]:
    """Generate low-discrepancy Korobov lattice points using a prime modulus and primitive root.

    Covers the high-dimensional (NVMe/SSD/CPU/2GPU) search space with O((log N)^d / N)
    star discrepancy instead of O(N^-1/2) plain Monte Carlo sampling.
    """
    prime = 101
    prim_root = 2  # 2 is a primitive root mod 101
    keys = list(SEARCH_SPACE.keys())
    out: list[ServeGenome] = []
    seen: set[str] = set()
    for i in range(1, n * 3 + 1):
        g_dict: dict[str, Any] = {}
        pow_r = 1
        for k in keys:
            choices = SEARCH_SPACE[k]
            u = ((i * pow_r) % prime) / float(prime)
            idx = min(len(choices) - 1, int(u * len(choices)))
            g_dict[k] = choices[idx]
            pow_r = (pow_r * prim_root) % prime
        cand = ServeGenome(**g_dict)
        if cand.key() not in seen:
            out.append(cand)
            seen.add(cand.key())
        if len(out) >= n:
            break
    return out


def eval_serve_genome(
    g: ServeGenome,
    engine_exe: Path,
    pack_dir: Path,
    native_gguf: Path,
    ple_gguf: Path,
    profile_bin: Path,
    bias_file: Path | None,
    prompt_ids_csv: str,
    n_prompt: int,
    max_new: int,
    max_context: int,
    timeout_s: int,
) -> ServeEval:
    args, env_overrides = build_serve_args(
        g, pack_dir, native_gguf, ple_gguf, profile_bin, bias_file, max_context
    )
    res = ServeEval(genome_key=g.key(), genome=asdict(g), args=args, env=env_overrides)
    env = os.environ.copy()
    env.update(env_overrides)
    t0 = time.perf_counter()
    proc: subprocess.Popen[str] | None = None
    err_file = Path(os.environ.get("TEMP", ".")) / f"strata_serve_eval_{res.genome_key}.stderr.log"
    try:
        ef = open(err_file, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            [str(engine_exe), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=ef,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        ready = False
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if line.startswith("READY"):
                ready = True
                break
            if line.startswith("ERR "):
                res.error = line.strip()
                break
        res.load_s = round(time.perf_counter() - t0, 2)
        if not ready:
            ef.flush()
            stderr_tail = err_file.read_text(encoding="utf-8", errors="replace")[-400:].strip()
            res.error = res.error or f"not_ready(rc={proc.poll()}): {stderr_tail}"
            return res

        # Native GEN defaults to greedy. A positional zero would be an extra prompt ID.
        t_req = time.perf_counter()
        proc.stdin.write(f"GEN {max_new} {prompt_ids_csv}\n")
        proc.stdin.flush()

        gen_ids: list[int] = []
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            if s.startswith(("T ", "TOK ")):
                parts = s.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    gen_ids.append(int(parts[1]))
                    if len(gen_ids) == 1:
                        res.ttft_ms = (time.perf_counter() - t_req) * 1000
            elif s.startswith("DONE"):
                # DONE <n_gen> <n_prompt> <prefill_ms> <decode_ms> ...
                parts = s.split()
                if len(parts) >= 9:
                    n_gen = int(parts[1])
                    n_pr = int(parts[2])
                    pre_ms = float(parts[3])
                    dec_ms = float(parts[4])
                    if not (
                        n_pr == n_prompt
                        and 0 < n_gen == len(gen_ids) <= max_new
                        and (parts[5] == "stop" or (parts[5] == "length" and n_gen == max_new))
                        and parts[8] == "0"
                        and math.isfinite(pre_ms) and pre_ms > 0
                        and math.isfinite(dec_ms) and dec_ms > 0
                    ):
                        res.error = "invalid counts, finish, prefix reuse or timings in DONE"
                        break
                    res.prefill_tok_s = round(n_pr / max(pre_ms / 1000.0, 1e-6), 2)
                    res.decode_tok_s = round(n_gen / max(dec_ms / 1000.0, 1e-6), 2)
                res.generated_ids = gen_ids
                res.ok = res.decode_tok_s > 0.0
                if res.ok:
                    res.fitness = round(
                        0.75 * res.decode_tok_s + 0.25 * (res.prefill_tok_s / 7.0), 4
                    )
                else:
                    res.error = "incomplete DONE"
                break
            elif s.startswith("ERR "):
                res.error = s
                break

        if not res.ok and not res.error:
            res.error = "no completed generation"
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            pass
    except Exception as exc:
        res.error = f"exception: {exc}"
        LOGGER.exception("Serve eval error for %s", res.genome_key)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        try:
            ef.close()
        except Exception:
            pass
    return res


def run_serve_evolution(args: argparse.Namespace) -> int:
    from tqdm import tqdm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    n_prompt = len([x for x in args.tokens.split(",") if x.strip()])
    bias_file = Path(args.bias_file) if args.bias_file else None

    seeds = [
        ServeGenome(gpu_order="0,1", layer_split="15", pipeline_windows=2, kv_format="q4_0", ple_io="mmap", prefill_chunk="4096", spec_window=4, hc_q8="1", spec_cost="1", small_unr="3", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
        ServeGenome(gpu_order="1,0", layer_split="15", pipeline_windows=2, kv_format="q4_0", ple_io="mmap", prefill_chunk="4096", spec_window=4, hc_q8="1", spec_cost="1", small_unr="3", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
        ServeGenome(gpu_order="0,1", layer_split="auto", pipeline_windows=2, kv_format="q4_0", ple_io="mmap", prefill_chunk="4096", spec_window=4, hc_q8="1", spec_cost="1", small_unr="3", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
        ServeGenome(gpu_order="0,1", layer_split="16", pipeline_windows=2, kv_format="k8v4", ple_io="mmap", prefill_chunk="2048", spec_window=4, hc_q8="1", spec_cost="1", small_unr="3", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
    ]

    cache: dict[str, ServeEval] = {}
    pop = list(seeds)
    history: list[dict[str, Any]] = []

    for gen in range(args.generations):
        LOGGER.info("=== Serve Evolution Generation %d / %d ===", gen, args.generations - 1)
        results: list[ServeEval] = []
        for g in tqdm(pop, desc=f"ServeGen {gen}", unit="cand"):
            k = g.key()
            if k not in cache:
                cache[k] = eval_serve_genome(
                    g,
                    Path(args.engine),
                    Path(args.pack),
                    Path(args.native),
                    Path(args.ple_gguf),
                    Path(args.profile),
                    bias_file,
                    args.tokens,
                    n_prompt,
                    args.max_new,
                    args.max_context,
                    args.timeout,
                )
            r = cache[k]
            results.append(r)
            LOGGER.info(
                "  [%s] ok=%s dec=%.2f pre=%.2f ttft=%.0fms fit=%.3f gpu=%s split=%s pipe=%d kv=%s hc8=%s err=%s",
                r.genome_key,
                r.ok,
                r.decode_tok_s,
                r.prefill_tok_s,
                r.ttft_ms,
                r.fitness,
                r.genome["gpu_order"],
                r.genome["layer_split"],
                r.genome["pipeline_windows"],
                r.genome["kv_format"],
                r.genome["hc_q8"],
                r.error[:80],
            )
        results.sort(key=lambda x: x.fitness, reverse=True)
        best = results[0]
        history.append(
            {
                "generation": gen,
                "best_key": best.genome_key,
                "best_decode_tok_s": best.decode_tok_s,
                "best_prefill_tok_s": best.prefill_tok_s,
                "best_fitness": best.fitness,
                "best_genome": best.genome,
            }
        )
        # 3-generation checkpoint rotation
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / f"gen_{gen:03d}.json").write_text(
            json.dumps({"generation": gen, "history": history, "cache": {ck: asdict(cv) for ck, cv in cache.items()}}, indent=2),
            encoding="utf-8",
        )
        ckpts = sorted(ckpt_dir.glob("gen_*.json"))
        while len(ckpts) > 3:
            ckpts.pop(0).unlink(missing_ok=True)

        if gen + 1 >= args.generations:
            break
        elites = [ServeGenome(**r.genome) for r in results[:2] if r.fitness > 0] or [seeds[0]]
        next_pop = list(elites)
        seen = {g.key() for g in next_pop}
        valid = [ServeGenome(**r.genome) for r in results if r.fitness > 0] or pop
        # Generate a 4x candidate pool (crossover + mutation + Korobov QMC injection)
        # and pre-screen via the analytical Roofline surrogate to focus hardware budget on high-residency configs.
        pool: list[ServeGenome] = []
        pool_seen = set(seen)
        qmc_inject = korobov_qmc_genomes(max(4, args.pop_size))
        for qg in qmc_inject:
            if qg.key() not in pool_seen and qg.key() not in cache:
                pool.append(qg)
                pool_seen.add(qg.key())
        attempts = 0
        while len(pool) < args.pop_size * 4 and attempts < args.pop_size * 20:
            attempts += 1
            pa, pb = rng.choice(valid), rng.choice(valid)
            da, db = asdict(pa), asdict(pb)
            child_d = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in SEARCH_SPACE}
            mk = rng.choice(list(SEARCH_SPACE.keys()))
            child_d[mk] = rng.choice(SEARCH_SPACE[mk])
            child = ServeGenome(**child_d)
            if child.key() not in pool_seen and child.key() not in cache:
                pool.append(child)
                pool_seen.add(child.key())
        pool.sort(key=lambda g: roofline_surrogate_score(g, args.max_context), reverse=True)
        for child in pool:
            if len(next_pop) >= args.pop_size:
                break
            next_pop.append(child)
            seen.add(child.key())
        pop = next_pop

    all_sorted = sorted(cache.values(), key=lambda x: x.fitness, reverse=True)
    winner = all_sorted[0]
    (out_dir / "serve_evolution_summary.json").write_text(
        json.dumps({"winner": asdict(winner), "history": history, "top5": [asdict(r) for r in all_sorted[:5]]}, indent=2),
        encoding="utf-8",
    )
    LOGGER.info(
        "Serve evolution complete: winner=%s decode=%.2f tok/s prefill=%.2f tok/s fitness=%.3f",
        winner.genome_key,
        winner.decode_tok_s,
        winner.prefill_tok_s,
        winner.fitness,
    )
    return 0 if winner.ok else 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", stream=sys.stderr)
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--ple-gguf", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--bias-file", default=r"H:\Strata\packs\lang-guard\qwen4_lang_guard_ja_code_friendly.f32")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokens", default="248045,8678,198,2523,513,264,10631,17313,13,248046,198,248045,846,198,113672,246077,15303,195946,28452,247555,160026,19054,18,95835,15685,247206,172808,86317,248046,198,248045,74455,198,248068,248069,198")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--pop-size", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    return run_serve_evolution(args)


if __name__ == "__main__":
    raise SystemExit(main())


# --- Phase 2: Steady-State MAP-Elites + Bandit + Physics-Informed Residual Surrogate + In-Process Multi-Fidelity ---
STRUCTURED_OPS: tuple[str, ...] = (
    "mutate_gpu_residency",
    "mutate_pipeline_spec",
    "mutate_io_prefill",
    "mutate_cpu_affinity",
    "crossover_elites",
)
OP_GROUPS: dict[str, tuple[str, ...]] = {
    "mutate_gpu_residency": ("gpu_order", "layer_split", "kv_format"),
    "mutate_pipeline_spec": ("pipeline_windows", "spec_window", "spec_cost", "small_unr", "fs_slots"),
    "mutate_io_prefill": ("ple_io", "prefill_chunk", "prefill_cpu_share", "hc_q8"),
    "mutate_cpu_affinity": ("host_core", "aux_cpus"),
}
RESIDUAL_KNOBS: tuple[str, ...] = (
    "gpu_order", "kv_format", "ple_io", "spec_window",
    "hc_q8", "small_unr", "fs_slots", "prefill_cpu_share", "host_core", "aux_cpus",
)


def serve_behavior_descriptor(g: ServeGenome) -> tuple[str, str, str]:
    if g.layer_split == "auto":
        split_bin = "auto"
    else:
        k = int(g.layer_split)
        split_bin = "low" if k <= 16 else ("mid" if k <= 20 else "high")
    return (g.gpu_order, split_bin, g.kv_format)


def apply_structured_op(op_name: str, parent: ServeGenome, mate: ServeGenome, rng: random.Random) -> ServeGenome:
    d = asdict(parent)
    if op_name in OP_GROUPS:
        group = OP_GROUPS[op_name]
        k_mut = 1 if rng.random() < 0.70 else min(2, len(group))
        for field_name in rng.sample(group, k=k_mut):
            choices = [c for c in SEARCH_SPACE[field_name] if c != d[field_name]]
            if choices:
                d[field_name] = rng.choice(choices)
        return ServeGenome(**d)
    dm = asdict(mate)
    child_d = {k: (d[k] if rng.random() < 0.5 else dm[k]) for k in SEARCH_SPACE}
    mk = rng.choice(list(SEARCH_SPACE.keys()))
    choices = [c for c in SEARCH_SPACE[mk] if c != child_d[mk]]
    if choices:
        child_d[mk] = rng.choice(choices)
    return ServeGenome(**child_d)


class PhysicsInformedResidualSurrogate:
    """y_hat(g) = a * roofline_surrogate_score(g) + b + sum_{j in active(g)} w_j (L2 ridge residual)."""

    def __init__(self, max_context: int = 8192, reg: float = 3.5) -> None:
        self.max_context = max_context
        self.reg = reg
        self.feat_index: dict[tuple[str, Any], int] = {}
        idx = 0
        for k in RESIDUAL_KNOBS:
            for v in SEARCH_SPACE[k]:
                self.feat_index[(k, v)] = idx
                idx += 1
        self.dim = idx
        self.scale_a = 0.25
        self.bias_b = 0.0
        self.weights = [0.0] * self.dim
        self.obs: list[tuple[float, list[int], float]] = []

    def _active(self, g: ServeGenome) -> list[int]:
        d = asdict(g)
        return [self.feat_index[(k, d[k])] for k in RESIDUAL_KNOBS]

    def update(self, g: ServeGenome, observed_fitness: float) -> None:
        prior = roofline_surrogate_score(g, self.max_context)
        self.obs.append((prior, self._active(g), observed_fitness))
        n = len(self.obs)
        if n < 3:
            return
        xs = [o[0] for o in self.obs]
        ys = [o[2] for o in self.obs]
        mx, my = sum(xs) / n, sum(ys) / n
        var_x = sum((x - mx) ** 2 for x in xs)
        cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        self.scale_a = max(0.05, min(1.5, cov_xy / max(var_x, 1e-3)))
        self.bias_b = my - self.scale_a * mx
        resids = [y - (self.scale_a * x + self.bias_b) for x, _, y in self.obs]
        w = [0.0] * self.dim
        for _ in range(25):
            for j in range(self.dim):
                num, cnt = 0.0, 0
                for (_, idxs, _), r in zip(self.obs, resids):
                    if j in idxs:
                        num += r - sum(w[i] for i in idxs if i != j)
                        cnt += 1
                if cnt > 0:
                    w[j] = num / (cnt + self.reg)
        self.weights = w

    def predict(self, g: ServeGenome) -> float:
        prior = roofline_surrogate_score(g, self.max_context)
        if len(self.obs) < 3:
            return prior
        return self.scale_a * prior + self.bias_b + sum(self.weights[i] for i in self._active(g))


def run_steady_state_search(
    *,
    seeds: list[ServeGenome],
    eval_fn: Any,
    budget: int,
    max_context: int,
    seed: int = 42,
    bandit_kind: str = "thompson_sampling",
) -> dict[str, Any]:
    """Steady-State MAP-Elites + Bandit + PhysicsInformedResidualSurrogate optimizer (works with live or mock eval_fn)."""
    rng = random.Random(seed)
    try:
        from evolution.bandit import make_bandit  # type: ignore
    except Exception:
        from bandit import make_bandit  # type: ignore

    bandit = make_bandit(bandit_kind, list(STRUCTURED_OPS), seed=seed)
    surrogate = PhysicsInformedResidualSurrogate(max_context=max_context)
    archive: dict[tuple[str, str, str], tuple[ServeGenome, ServeEval]] = {}
    cache: dict[str, ServeEval] = {}
    history: list[dict[str, Any]] = []
    best_eval: ServeEval | None = None

    def record(g: ServeGenome, ev: ServeEval) -> None:
        nonlocal best_eval
        cache[g.key()] = ev
        if ev.ok and ev.fitness > 0.0:
            surrogate.update(g, ev.fitness)
            desc = serve_behavior_descriptor(g)
            if desc not in archive or ev.fitness > archive[desc][1].fitness:
                archive[desc] = (g, ev)
            if best_eval is None or ev.fitness > best_eval.fitness:
                best_eval = ev

    for sg in seeds:
        if len(cache) >= budget:
            break
        ev = eval_fn(sg)
        record(sg, ev)
        history.append({"step": len(cache), "key": sg.key(), "fitness": ev.fitness, "best": best_eval.fitness if best_eval else 0.0})

    step_idx = 0
    while len(cache) < budget:
        step_idx += 1
        op = bandit.select()
        elites = list(archive.values())
        if not elites:
            cand = korobov_qmc_genomes(1)[0]
        else:
            scores = [ev.fitness for _, ev in elites]
            lo, hi = min(scores), max(scores)
            span = max(1e-9, hi - lo)
            weights = [math.exp(((s - lo) / span) / 0.22) for s in scores]
            def pick_parent() -> ServeGenome:
                r = rng.random() * sum(weights)
                acc = 0.0
                for (eg, _), w in zip(elites, weights):
                    acc += w
                    if r <= acc:
                        return eg
                return elites[-1][0]
            pool: list[ServeGenome] = []
            seen_p = set(cache.keys())
            for _ in range(16):
                ch = apply_structured_op(op, pick_parent(), pick_parent(), rng)
                if ch.key() not in seen_p:
                    pool.append(ch)
                    seen_p.add(ch.key())
            if not pool:
                break
            pool.sort(key=surrogate.predict, reverse=True)
            # Every 8th step perform a random audit from ranks 2..6 to detect surrogate mis-ranking
            cand = rng.choice(pool[1:min(6, len(pool))]) if (step_idx % 8 == 0 and len(pool) > 2) else pool[0]
        prev_best = best_eval.fitness if best_eval else 0.0
        ev = eval_fn(cand)
        record(cand, ev)
        reward = 1.0 if (ev.ok and ev.fitness > prev_best) else (0.3 if (ev.ok and ev.fitness >= prev_best * 0.96) else 0.0)
        bandit.update(op, reward)
        history.append({"step": len(cache), "op": op, "key": cand.key(), "fitness": ev.fitness, "best": best_eval.fitness if best_eval else 0.0})

    return {
        "winner": asdict(best_eval) if best_eval else None,
        "archive_cells": len(archive),
        "evaluated": len(cache),
        "history": history,
    }


# ==============================================================================
# Sakana AI ShinkaEvolve (arXiv:2509.19349) Multi-Island Sample-Efficient Engine
#   1. Power-Law + Descendant-Penalty Parent Sampling
#   2. Normalized Parameter-Space Novelty Rejection Sampling
#   3. 3-Island Ring Migration + Meta-Scratchpad Reflexion Feedback
# ==============================================================================

class ShinkaMetaScratchpad:
    """Tracks which mutation operators and parameter deltas consistently yield positive gains."""
    def __init__(self) -> None:
        self.op_gains: dict[str, list[float]] = {}
        self.best_notes: list[str] = []

    def record(self, op_name: str, delta: float, summary: str) -> None:
        self.op_gains.setdefault(op_name, []).append(delta)
        if delta > 0.0:
            self.best_notes.append(f"+{delta:.2f} via {op_name}: {summary}")
            if len(self.best_notes) > 12:
                self.best_notes = self.best_notes[-12:]

    def op_weights(self, ops: list[str]) -> list[float]:
        weights = []
        for op in ops:
            hist = self.op_gains.get(op, [])
            if not hist:
                weights.append(1.5)  # optimistic exploration prior
            else:
                pos_rate = sum(1 for d in hist if d > 0.0) / len(hist)
                mean_gain = sum(max(0.0, d) for d in hist) / len(hist)
                weights.append(0.3 + 2.0 * pos_rate + 0.1 * mean_gain)
        return weights


class ShinkaIslandArchive:
    """Multi-island evolutionary archive with Power-Law parent selection and novelty rejection."""
    def __init__(self, n_islands: int = 3, power_alpha: float = 1.2, novelty_min_dist: float = 0.08) -> None:
        self.n_islands = max(1, n_islands)
        self.power_alpha = power_alpha
        self.novelty_min_dist = novelty_min_dist
        self.islands: list[list[dict]] = [[] for _ in range(self.n_islands)]
        self.all_vecs: list[list[float]] = []

    @staticmethod
    def _genome_vec(g: ServeGenome) -> list[float]:
        d = asdict(g)
        vec = []
        for k, choices in SEARCH_SPACE.items():
            idx = choices.index(d[k]) if d[k] in choices else 0
            vec.append(idx / max(1.0, float(len(choices) - 1)))
        return vec

    def is_novel(self, g: ServeGenome) -> bool:
        if not self.all_vecs:
            return True
        v = self._genome_vec(g)
        for u in self.all_vecs:
            d2 = sum((a - b) ** 2 for a, b in zip(v, u))
            if math.sqrt(d2 / len(v)) < self.novelty_min_dist:
                return False
        return True

    def add(self, island_idx: int, g: ServeGenome, fitness: float, metrics: dict) -> None:
        rec = {"genome": g, "fitness": fitness, "children": 0, "metrics": metrics}
        self.islands[island_idx % self.n_islands].append(rec)
        self.all_vecs.append(self._genome_vec(g))

    def select_parent(self, island_idx: int, rng: random.Random) -> ServeGenome:
        pop = self.islands[island_idx % self.n_islands]
        ranked = sorted(pop, key=lambda r: r["fitness"], reverse=True)
        weights = [
            ((rank + 1.0) ** (-self.power_alpha)) / (1.0 + 0.5 * rec["children"])
            for rank, rec in enumerate(ranked)
        ]
        tot = sum(weights)
        pick = rng.random() * tot
        acc = 0.0
        for rec, w in zip(ranked, weights):
            acc += w
            if acc >= pick:
                rec["children"] += 1
                return rec["genome"]
        ranked[0]["children"] += 1
        return ranked[0]["genome"]

    def ring_migrate(self) -> None:
        if self.n_islands < 2:
            return
        migrants = []
        for isl in self.islands:
            migrants.append(max(isl, key=lambda r: r["fitness"]) if isl else None)
        for i in range(self.n_islands):
            m = migrants[i]
            if m is not None:
                dst = (i + 1) % self.n_islands
                self.islands[dst].append({
                    "genome": m["genome"], "fitness": m["fitness"],
                    "children": 0, "metrics": dict(m["metrics"]),
                })

    def best(self) -> dict | None:
        best_rec = None
        for isl in self.islands:
            for r in isl:
                if best_rec is None or r["fitness"] > best_rec["fitness"]:
                    best_rec = r
        return best_rec


def run_shinka_evolve(
    eval_fn,
    budget: int = 24,
    n_islands: int = 3,
    migrate_every: int = 6,
    seed: int = 2026,
) -> dict:
    """Run Sakana AI ShinkaEvolve sample-efficient multi-island search over Strata ServeGenome."""
    rng = random.Random(seed)
    archive = ShinkaIslandArchive(n_islands=n_islands)
    scratchpad = ShinkaMetaScratchpad()
    ops = list(OP_GROUPS.keys()) + ["crossover"]
    init_genomes = korobov_qmc_genomes(max(n_islands * 2, min(6, budget)))

    evals = 0
    rejected_novelty = 0
    for idx, g in enumerate(init_genomes):
        if evals >= budget:
            break
        ev = eval_fn(g)
        archive.add(idx % n_islands, g, float(ev["fitness"]), ev)
        evals += 1

    while evals < budget:
        isl = evals % n_islands
        parent = archive.select_parent(isl, rng)
        mate = archive.select_parent((isl + 1) % n_islands, rng)
        op_w = scratchpad.op_weights(ops)
        op = rng.choices(ops, weights=op_w, k=1)[0]

        cand = parent
        for _ in range(8):
            trial = apply_structured_op(op, parent, mate, rng)
            if archive.is_novel(trial):
                cand = trial
                break
            rejected_novelty += 1
            cand = trial

        ev = eval_fn(cand)
        best_before = archive.best()["fitness"] if archive.best() else 0.0
        archive.add(isl, cand, float(ev["fitness"]), ev)
        scratchpad.record(op, float(ev["fitness"]) - best_before, f"split={cand.layer_split},kv={cand.kv_format},pf={cand.prefill_chunk},sw={cand.spec_window}")
        evals += 1
        if migrate_every > 0 and evals % migrate_every == 0:
            archive.ring_migrate()

    best_rec = archive.best()
    return {
        "best_genome": best_rec["genome"] if best_rec else None,
        "best_fitness": best_rec["fitness"] if best_rec else 0.0,
        "evaluations": evals,
        "novelty_rejections": rejected_novelty,
        "meta_notes": list(scratchpad.best_notes),
    }
