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

from tqdm import tqdm

LOGGER = logging.getLogger("qwen4_serve_evolve")

SEARCH_SPACE: dict[str, list[Any]] = {
    "gpu_order": ["0,1", "1,0"],
    "layer_split": ["auto", "22", "24", "26"],
    "pipeline_windows": [0, 1, 2],
    "kv_format": ["int8", "k8v4", "q4_0"],
    "ple_io": ["mmap", "direct"],
    "prefill_chunk": ["512", "1024", "2048", "auto"],
    "spec_window": [2, 4, 6],
    "hc_q8": ["0", "1"],
    "prefill_cpu_share": ["0", "auto"],
    "host_core": ["first", "sibling"],
    "aux_cpus": ["off", "auto"],
}


@dataclass(frozen=True)
class ServeGenome:
    gpu_order: str = "0,1"
    layer_split: str = "auto"
    pipeline_windows: int = 2
    kv_format: str = "q4_0"
    ple_io: str = "mmap"
    prefill_chunk: str = "1024"
    spec_window: int = 4
    hc_q8: str = "1"
    prefill_cpu_share: str = "0"
    host_core: str = "sibling"
    aux_cpus: str = "auto"

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode("utf-8")).hexdigest()[:12]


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
        "STRATA_HC_Q8": g.hc_q8,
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

        # Warmup + measured request through Strata's native GEN protocol.
        t_req = time.perf_counter()
        proc.stdin.write(f"GEN {max_new} 0 {prompt_ids_csv}\n")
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
            elif s.startswith("DONE"):
                # DONE <n_gen> <n_prompt> <prefill_ms> <decode_ms> ...
                parts = s.split()
                if len(parts) >= 5:
                    n_gen = int(parts[1])
                    n_pr = int(parts[2])
                    pre_ms = float(parts[3])
                    dec_ms = float(parts[4])
                    res.ttft_ms = round(pre_ms, 1)
                    res.prefill_tok_s = round(n_pr / max(pre_ms / 1000.0, 1e-6), 2)
                    res.decode_tok_s = round(n_gen / max(dec_ms / 1000.0, 1e-6), 2)
                res.generated_ids = gen_ids
                res.ok = res.decode_tok_s > 0.0
                if res.ok:
                    res.fitness = round(
                        0.75 * res.decode_tok_s + 0.25 * (res.prefill_tok_s / 7.0), 4
                    )
                break
            elif s.startswith("ERR "):
                res.error = s
                break

        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    n_prompt = len([x for x in args.tokens.split(",") if x.strip()])
    bias_file = Path(args.bias_file) if args.bias_file else None

    seeds = [
        ServeGenome(gpu_order="0,1", layer_split="auto", pipeline_windows=2, kv_format="q4_0", ple_io="mmap", prefill_chunk="1024", spec_window=4, hc_q8="1", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
        ServeGenome(gpu_order="1,0", layer_split="auto", pipeline_windows=2, kv_format="q4_0", ple_io="mmap", prefill_chunk="1024", spec_window=4, hc_q8="1", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
        ServeGenome(gpu_order="0,1", layer_split="24", pipeline_windows=2, kv_format="k8v4", ple_io="mmap", prefill_chunk="2048", spec_window=4, hc_q8="1", prefill_cpu_share="0", host_core="sibling", aux_cpus="auto"),
        ServeGenome(gpu_order="0,1", layer_split="auto", pipeline_windows=0, kv_format="int8", ple_io="mmap", prefill_chunk="512", spec_window=2, hc_q8="0", prefill_cpu_share="auto", host_core="first", aux_cpus="off"),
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
        while len(next_pop) < args.pop_size:
            pa, pb = rng.choice(valid), rng.choice(valid)
            da, db = asdict(pa), asdict(pb)
            child_d = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in SEARCH_SPACE}
            mk = rng.choice(list(SEARCH_SPACE.keys()))
            child_d[mk] = rng.choice(SEARCH_SPACE[mk])
            child = ServeGenome(**child_d)
            if child.key() not in seen:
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
