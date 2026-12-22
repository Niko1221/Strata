"""Run 4 practical benchmarks on a standalone baked Muse-Glimmer Top-2 GGUF without any sidecar env vars:
  1. Pagoda Bench (HTML/Three.js voxel pagoda)
  2. Pelican riding a bicycle (standalone SVG)
  3. pi > 3.05 (Japanese mathematical proof without assuming 3.1415...)
  4. pi^e vs e^pi (Japanese calculus proof with sign/variation table and graph)

Measures prefill tok/s, decode tok/s, token counts, stop reason, and saves all raw outputs + summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.request
from html import unescape
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("bench_muse_top2_baked")

PAGODA_URL = "https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907"
PAGODA_SHA = "0221b0589379ba83a6c0b9d5ed9f1de2e129c78ba26b6d289414d6bcb4324dc1"

PELICAN_PROMPT = "Generate an SVG of a pelican riding a bicycle. Return only the complete standalone SVG."
PI_305_PROMPT = (
    "円周率 π が 3.05 より大きいことを、日本語で数学的に証明してください。"
    "π の小数展開（3.1415…など）や、結論より強い既知の数値評価を前提にしてはいけません。"
    "用いる数値の上下界には根拠を示し、最後の比較まで証明を完結させてください。"
)
PI_E_PROMPT = (
    "π^e と e^π の大小を、微積分を用いて日本語で厳密に比較・証明してください。"
    "関数 f(x) = (ln x) / x の導関数 f'(x) を求め、増減表を作成し、"
    "y = f(x) のグラフの概形（ASCIIアートまたはSVG）も示して結論を導いてください。"
)


def fetch_pagoda_prompt(cache_path: Path) -> str:
    if cache_path.is_file():
        data = cache_path.read_bytes()
        if hashlib.sha256(data).hexdigest() == PAGODA_SHA:
            return data.decode("utf-8")
    req = urllib.request.Request(PAGODA_URL, headers={"User-Agent": "Strata-Bench/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    found = re.findall(r"<p>(# ROLE\n.*?)</p>", html, re.S)
    if len(found) != 1:
        raise RuntimeError(f"Unexpected Pagoda prompt match count: {len(found)}")
    text = unescape(found[0])
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != PAGODA_SHA:
        raise RuntimeError("Fetched Pagoda prompt SHA-256 mismatch")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(text.encode("utf-8"))
    return text


def encode_prompts(model_path: Path, cases: dict[str, tuple[str, int]]):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "terminal" / "tools"))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer

    meta = GGUFFile(model_path).metadata
    tk = Tokenizer.from_gguf(model_path)
    tmpl_src = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", meta["tokenizer.chat_template"])
    bos = "<|begin_of_text|>"
    bos_id = int(meta["tokenizer.ggml.bos_token_id"])
    env = ImmutableSandboxedEnvironment()
    tmpl = env.from_string(tmpl_src)

    encoded: dict[str, tuple[list[int], int]] = {}
    for name, (prompt, cap) in cases.items():
        rendered = tmpl.render(
            bos_token=bos,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort="low",
            add_generation_prompt=True,
        )
        if not rendered.endswith("<|start|>assistant"):
            raise RuntimeError(f"Unexpected Muse chat template ending for {name}")
        rendered += " to=user<|message|>"
        ids = tk.encode(rendered, parse_special=True)
        if not ids or ids[0] != bos_id:
            raise RuntimeError(f"Invalid BOS token for {name}")
        encoded[name] = (ids, cap)
    return tk, encoded


def run_bench(args: argparse.Namespace) -> None:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    pagoda_text = fetch_pagoda_prompt(out_dir / "pagoda_prompt.txt")
    cases = {
        "pi_305": (PI_305_PROMPT, args.pi_limit),
        "pi_e_vs_e_pi": (PI_E_PROMPT, args.pie_limit),
        "pelican": (PELICAN_PROMPT, args.pelican_limit),
        "pagoda": (pagoda_text, args.pagoda_limit),
    }
    if args.only:
        cases = {k: cases[k] for k in args.only}

    tk, encoded = encode_prompts(args.model, cases)
    stop_ids = {
        int(tk.special_ids["tokenizer.ggml.eos_token_id"]),
        int(tk.special_ids["tokenizer.ggml.eot_token_id"]),
    }
    ctx = max(8192, max(len(ids) + cap for ids, cap in encoded.values()) + 64)

    cmd = [
        str(args.engine),
        "--model", str(args.model),
        "--gpus", args.gpus,
        "--serve",
        "--ctx", str(ctx),
        "--reserve-mib", str(args.reserve_mib),
        "--ram-budget-mib", str(args.ram_budget_mib),
        "--qsa-index", str(args.qsa),
    ]
    env = dict(os.environ)
    env["STRATA_MUSE_DIRECT_LOAD"] = "1"
    env["STRATA_MUSE_VRAM_ONLY"] = "0"
    # Keep DSV4.1-1214 DSE1 n-gram layer and cleanroom CUDA optimizations active
    env.setdefault("STRATA_MUSE_DSE1_2GRAM", "1")
    env.setdefault("STRATA_MUSE_NGRAM_OVERLAP", "1")
    env.setdefault("STRATA_MUSE_PREFILL_ROWS", "64")
    env.setdefault("STRATA_MUSE_Q4_TC32", "1")
    env.setdefault("STRATA_MUSE_GQA_ATTN", "1")
    env.setdefault("STRATA_MUSE_FUSED_OPS", "1")
    env.setdefault("STRATA_MUSE_PDL", "1")
    env.setdefault("STRATA_MUSE_ROOFLINE", "1")
    # Ensure zero sidecar/override env vars are active — pure standalone baked GGUF test
    for k in (
        "STRATA_MUSE_TOP_K",
        "STRATA_MUSE_ROUTER_FILE",
        "STRATA_MUSE_DOWN_OVERLAY",
        "STRATA_MUSE_JULIETTA_LAYER0",
        "STRATA_MUSE_JULIETTA_DRAFT",
        "STRATA_MUSE_JULIETTA_ENGRAM",
        "STRATA_MUSE_DFLASH2_FILE",
    ):
        env.pop(k, None)
    if args.dflash2:
        env["STRATA_MUSE_DFLASH2_FILE"] = str(args.dflash2)
        env["STRATA_MUSE_DFLASH2_FLOOR"] = str(args.dflash2_floor)
        env["STRATA_MUSE_QSA_DRAFT"] = "1"

    LOG.info("Launching standalone baked GGUF engine: %s", " ".join(cmd))
    stderr_path = out_dir / "engine.stderr.log"
    summary: dict[str, dict] = {}
    with stderr_path.open("wb") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            encoding="ascii",
            errors="strict",
            env=env,
        )
        assert proc.stdin and proc.stdout
        ready_line = proc.stdout.readline().strip()
        LOG.info("Engine handshake: %s", ready_line)
        if not ready_line.startswith("READY "):
            proc.kill()
            raise RuntimeError(f"Engine failed to start: {ready_line}")

        try:
            for name, (ids, cap) in encoded.items():
                LOG.info("=== Running benchmark: %s (in=%d, max_out=%d) ===", name, len(ids), cap)
                req = f"GEN {cap} temperature=0 " + ",".join(map(str, ids)) + "\n"
                t_start = time.perf_counter()
                proc.stdin.write(req)
                proc.stdin.flush()

                out_ids: list[int] = []
                pp_ms_eng: float | None = None
                tg_ms_eng: float | None = None
                done_reason = "unknown"
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"Engine exited prematurely during {name}")
                    s = line.strip()
                    if s.startswith("PP "):
                        continue
                    if s.startswith("T ") or s.startswith("TOK "):
                        tok_id = int(s.split()[1])
                        out_ids.append(tok_id)
                    elif s.startswith("DONE "):
                        parts = s.split()
                        if len(parts) >= 5:
                            pp_ms_eng = float(parts[3])
                            tg_ms_eng = float(parts[4])
                        done_reason = s
                        break
                    elif s.startswith("ERR "):
                        raise RuntimeError(f"Engine error during {name}: {s}")

                t_end = time.perf_counter()
                prefill_s = (pp_ms_eng / 1000.0) if pp_ms_eng else (t_end - t_start)
                decode_s = (tg_ms_eng / 1000.0) if tg_ms_eng else 1e-6
                pp_tps = len(ids) / max(prefill_s, 1e-6)
                dec_toks = max(len(out_ids) - 1, 0)
                tg_tps = dec_toks / max(decode_s, 1e-6) if dec_toks > 0 else 0.0
                hit_stop = bool(out_ids and out_ids[-1] in stop_ids)

                clean_ids = [i for i in out_ids if i not in stop_ids]
                text = tk.decode(clean_ids)
                (out_dir / f"{name}.txt").write_text(text, encoding="utf-8")

                # Extract SVG / HTML artifacts if present
                if name == "pelican":
                    m = re.search(r"<svg[\s\S]*?</svg>", text, re.I)
                    if m:
                        (out_dir / "pelican.svg").write_text(m.group(0), encoding="utf-8")
                elif name == "pagoda":
                    m = re.search(r"(?:<!doctype\s+html\s*>\s*)?<html[\s\S]*?</html>", text, re.I)
                    if m:
                        (out_dir / "pagoda.html").write_text(m.group(0), encoding="utf-8")

                rec = {
                    "input_tokens": len(ids),
                    "output_tokens": len(out_ids),
                    "prefill_s": round(prefill_s, 3),
                    "decode_s": round(decode_s, 3),
                    "prefill_tok_s": round(pp_tps, 2),
                    "decode_tok_s": round(tg_tps, 2),
                    "hit_stop": hit_stop,
                    "done": done_reason,
                    "chars": len(text),
                }
                summary[name] = rec
                LOG.info(
                    "Finished %s | in=%d out=%d | PP=%.2f tok/s (%.2fs) | TG=%.2f tok/s (%.2fs) | stop=%s",
                    name, len(ids), len(out_ids), pp_tps, prefill_s, tg_tps, decode_s, hit_stop,
                )
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait(timeout=60)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Saved benchmark summary to %s", out_dir / "summary.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--engine", type=Path, default=Path(r"C:\Strata\Dev\engine-local\strata.exe"))
    ap.add_argument("--qsa", type=Path, default=Path(r"C:\Strata\models\muse-recovery-20261221\muse.qsa"))
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reserve-mib", type=int, default=1536)
    ap.add_argument("--ram-budget-mib", type=int, default=512)
    ap.add_argument("--pi-limit", type=int, default=2048)
    ap.add_argument("--pie-limit", type=int, default=2048)
    ap.add_argument("--pelican-limit", type=int, default=3072)
    ap.add_argument("--pagoda-limit", type=int, default=8192)
    ap.add_argument("--only", nargs="*", choices=["pi_305", "pi_e_vs_e_pi", "pelican", "pagoda"])
    ap.add_argument("--dflash2", type=Path, default=None, help="Optional MGDF0001 DFlash2+MTP sidecar")
    ap.add_argument("--dflash2-floor", type=float, default=0.5, help="GPU token-decision confidence margin floor")
    args = ap.parse_args()
    run_bench(args)


if __name__ == "__main__":
    main()
