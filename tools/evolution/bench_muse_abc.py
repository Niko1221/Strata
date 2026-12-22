"""Strict A/B/C real-hardware benchmark for Muse-Glimmer 1.5 30B:
  - Arm A: HF-uploaded MoE4-Paired (4/4 experts, standalone GGUF)
  - Arm B: Baked CMoE Top-2 (2/4 experts, standalone GGUF)
  - Arm C: Baked CMoE Top-2 + DSV4.1 DSE1 N-gram mHC-Q8 standalone GGUF (--engram-corr)

Measures 512p/64d Prefill & Decode throughput, CUDA Graph replays, and Japanese math proof output.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("bench_muse_abc")

PI_305_PROMPT = (
    "円周率 π が 3.05 より大きいことを、日本語で数学的に証明してください。"
    "π の小数展開（3.1415…など）や、結論より強い既知の数値評価を前提にしてはいけません。"
)


def encode_pi_prompt(model_path: Path):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "terminal" / "tools"))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer

    meta = GGUFFile(model_path).metadata
    tk = Tokenizer.from_gguf(model_path)
    tmpl_src = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", meta["tokenizer.chat_template"])
    env = ImmutableSandboxedEnvironment()
    tmpl = env.from_string(tmpl_src)
    rendered = tmpl.render(
        bos_token="<|begin_of_text|>",
        messages=[{"role": "user", "content": PI_305_PROMPT}],
        reasoning_effort="low",
        add_generation_prompt=True,
    ) + " to=user<|message|>"
    ids = tk.encode(rendered, parse_special=True)
    stop_ids = {
        int(tk.special_ids["tokenizer.ggml.eos_token_id"]),
        int(tk.special_ids["tokenizer.ggml.eot_token_id"]),
    }
    return tk, ids, stop_ids


def run_arm(
    label: str,
    engine: Path,
    model: Path,
    extra_args: list[str],
    gpus: str,
    reserve_mib: int,
    ram_budget_mib: int,
    pi_ids: list[int],
    stop_ids: set[int],
    tk,
    out_dir: Path,
) -> dict:
    env = dict(os.environ)
    env.update({
        "STRATA_MUSE_DIRECT_LOAD": "1",
        "STRATA_MUSE_VRAM_ONLY": "0",
        "STRATA_MUSE_DSE1_2GRAM": "1",
        "STRATA_MUSE_NGRAM_OVERLAP": "1",
        "STRATA_MUSE_DSV41_SHARD3": r"C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf",
        "STRATA_MUSE_PREFILL_ROWS": "64",
        "STRATA_MUSE_Q4_TC32": "1",
        "STRATA_MUSE_GQA_ATTN": "1",
        "STRATA_MUSE_FUSED_OPS": "1",
        "STRATA_MUSE_PDL": "1",
        "STRATA_MUSE_ROOFLINE": "1",
    })
    for k in (
        "STRATA_MUSE_TOP_K",
        "STRATA_MUSE_ROUTER_FILE",
        "STRATA_MUSE_DOWN_OVERLAY",
        "STRATA_MUSE_ENGRAM_CORR_FILE",
        "STRATA_MUSE_Q4D4_MAP",
        "STRATA_MUSE_LOGIT_CORR_FILE",
        "STRATA_MUSE_DFLASH2_FILE",
    ):
        env.pop(k, None)

    cmd = [
        str(engine),
        "--model", str(model),
        "--gpus", gpus,
        "--serve",
        "--ctx", "2048",
        "--reserve-mib", str(reserve_mib),
        "--ram-budget-mib", str(ram_budget_mib),
    ] + extra_args

    LOG.info("=== [%s] Launching: %s ===", label, " ".join(cmd))
    stderr_path = out_dir / f"{label}.stderr.log"
    t0 = time.perf_counter()
    with stderr_path.open("wb") as err_f:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
            text=True, encoding="ascii", errors="strict", env=env,
        )
        assert proc.stdin and proc.stdout
        ready = proc.stdout.readline().strip()
        load_s = time.perf_counter() - t0
        LOG.info("[%s] Handshake (%.1fs): %s", label, load_s, ready)
        if not ready.startswith("READY "):
            proc.kill()
            raise RuntimeError(f"[{label}] Engine failed to start: {ready}")

        def run_gen(ids: list[int], max_new: int) -> dict:
            req = f"GEN {max_new} temperature=0 " + ",".join(map(str, ids)) + "\n"
            t_s = time.perf_counter()
            proc.stdin.write(req)
            proc.stdin.flush()
            out_ids: list[int] = []
            pp_ms = 0.0
            tg_ms = 0.0
            done_line = ""
            while True:
                ln = proc.stdout.readline()
                if not ln:
                    raise RuntimeError(f"[{label}] Engine exited prematurely")
                s = ln.strip()
                if s.startswith("T ") or s.startswith("TOK "):
                    out_ids.append(int(s.split()[1]))
                elif s.startswith("DONE "):
                    parts = s.split()
                    if len(parts) >= 5:
                        pp_ms = float(parts[3])
                        tg_ms = float(parts[4])
                    done_line = s
                    break
                elif s.startswith("ERR "):
                    raise RuntimeError(f"[{label}] Engine error: {s}")
            wall_s = time.perf_counter() - t_s
            pp_tps = len(ids) / max(pp_ms / 1000.0, 1e-6) if pp_ms > 0 else 0.0
            dec_n = max(len(out_ids) - 1, 0)
            tg_tps = dec_n / max(tg_ms / 1000.0, 1e-6) if tg_ms > 0 else 0.0
            return {
                "in_toks": len(ids),
                "out_toks": len(out_ids),
                "pp_ms": round(pp_ms, 2),
                "tg_ms": round(tg_ms, 2),
                "pp_tok_s": round(pp_tps, 2),
                "tg_tok_s": round(tg_tps, 2),
                "wall_s": round(wall_s, 3),
                "out_ids": out_ids,
                "done": done_line,
            }

        try:
            synth_ids = [100 + (i % 5000) for i in range(512)]
            r_512 = run_gen(synth_ids, 64)
            LOG.info(
                "[%s] 512p/64d | PP=%.1f ms (%.2f tok/s) | TG=%.1f ms (%.2f tok/s)",
                label, r_512["pp_ms"], r_512["pp_tok_s"], r_512["tg_ms"], r_512["tg_tok_s"],
            )
            r_pi = run_gen(pi_ids, 256)
            clean_ids = [i for i in r_pi["out_ids"] if i not in stop_ids]
            pi_text = tk.decode(clean_ids)
            (out_dir / f"{label}_pi305.txt").write_text(pi_text, encoding="utf-8")
            LOG.info(
                "[%s] pi>3.05 | out=%d tok | PP=%.2f tok/s | TG=%.2f tok/s | preview=%s",
                label, r_pi["out_toks"], r_pi["pp_tok_s"], r_pi["tg_tok_s"],
                pi_text[:120].replace("\n", " "),
            )
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait(timeout=60)

    err_txt = stderr_path.read_text(encoding="utf-8", errors="replace")
    highlights = [ln for ln in err_txt.splitlines() if any(k in ln for k in ("mHC-Q8", "graph", "Graph", "Top-K", "CUDA"))]
    return {
        "label": label,
        "model": str(model),
        "load_s": round(load_s, 2),
        "bench_512p_64d": {k: v for k, v in r_512.items() if k != "out_ids"},
        "bench_pi305": {k: v for k, v in r_pi.items() if k != "out_ids"},
        "pi305_first16_ids": r_pi["out_ids"][:16],
        "pi305_preview": pi_text[:240],
        "stderr_highlights": highlights[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", type=Path, default=Path(r"C:\Strata\Dev\output\muse-opt-build\strata-muse-glimmer.exe"))
    ap.add_argument("--arm-a", type=Path, default=Path(r"C:\Strata\models\muse-glimmer-moe4-blocks\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf"))
    ap.add_argument("--arm-b", type=Path, default=Path(r"D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf"))
    ap.add_argument("--engram-corr", type=Path, default=Path(r"D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf"))
    ap.add_argument("--dsv41-shard3", type=Path, default=Path(r"C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"))
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--reserve-mib", type=int, default=1536)
    ap.add_argument("--ram-budget-mib", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=Path(r"C:\Strata\Dev\tmp\muse_abc_bench"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tk, pi_ids, stop_ids = encode_pi_prompt(args.arm_a)
    results = {}
    results["arm_a_hf_moe4"] = run_arm(
        "arm_a_hf_moe4", args.engine, args.arm_a, [], args.gpus,
        args.reserve_mib, args.ram_budget_mib, pi_ids, stop_ids, tk, args.out_dir,
    )
    results["arm_b_cmoe_top2_baked"] = run_arm(
        "arm_b_cmoe_top2_baked", args.engine, args.arm_b, [], args.gpus,
        args.reserve_mib, args.ram_budget_mib, pi_ids, stop_ids, tk, args.out_dir,
    )
    results["arm_c_cmoe_top2_mhc_q8"] = run_arm(
        "arm_c_cmoe_top2_mhc_q8", args.engine, args.arm_b,
        ["--engram-corr", str(args.engram_corr), "--dsv41-shard3", str(args.dsv41_shard3)],
        args.gpus, args.reserve_mib, args.ram_budget_mib, pi_ids, stop_ids, tk, args.out_dir,
    )
    out_json = args.out_dir / "muse_abc_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Saved A/B/C benchmark summary to %s", out_json)


if __name__ == "__main__":
    main()
