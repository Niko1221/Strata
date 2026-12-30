#!/usr/bin/env python3
"""
P02 — Automated NemoChonk GSQ-RCO Build, Cleanroom, Same-Text Parity & Benchmark Harness.

Runs repeatable A/B and out-of-the-box checks across CUDA, HIP, SYCL, and Metal:
  1. Cleanroom source & binary gates (`tools/check_no_ggml.py`, `tools/check_no_mmq.py`, optional `cuobjdump`).
  2. Strict T=0 bit-exact token parity between:
       - plain vs drafted (`--spec-pack` DMTP5)
       - full VRAM KV vs `--kv-resident` vs `--kv-grow`
       - baseline binary vs candidate binary (when `--baseline-bin` is supplied)
  3. Throughput table (prefill tok/s, decode tok/s, spec accept rate) emitted as Markdown + JSON.

Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_PROMPTS: List[Tuple[str, List[int]]] = [
    ("short_code", [1, 3, 1894, 439, 1029, 278, 1791, 1345, 297, 13004, 1047, 1280, 4]),
    ("short_math", [1, 3, 3544, 1029, 278, 2248, 439, 1047, 1522, 1320, 4]),
    ("short_prose", [1, 3, 4560, 1029, 1219, 1423, 1789, 2104, 2400, 1180, 4]),
]


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 1800) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0


def run_cleanroom(repo_root: Path, binary: Path) -> Tuple[bool, List[str]]:
    logs: List[str] = []
    ok = True
    for script, args in [
        (repo_root / "tools" / "check_no_ggml.py", ["--sources"]),
        (repo_root / "tools" / "check_no_ggml.py", [str(binary)]),
        (repo_root / "tools" / "check_no_mmq.py", [str(binary)]),
    ]:
        if not script.is_file():
            logs.append(f"SKIP {script.name} (not found)")
            continue
        rc, out, err, dt = run_cmd([sys.executable, str(script)] + args)
        logs.append(f"{script.name} {' '.join(args)}: rc={rc} ({dt:.1f}s) {(out + err).strip()[:200]}")
        if rc != 0:
            ok = False
    return ok, logs


def parse_serve_output(stdout: str) -> Tuple[List[int], Dict[str, float]]:
    toks: List[int] = []
    stats: Dict[str, float] = {}
    for line in stdout.splitlines():
        if line.startswith("T "):
            for piece in line[2:].split():
                if piece.lstrip("-").isdigit():
                    toks.append(int(piece))
        elif line.startswith("DONE "):
            parts = line.split()
            if len(parts) >= 9:
                made = int(parts[1])
                ptoks = int(parts[2])
                pms = float(parts[3])
                dms = float(parts[4])
                acc = int(parts[6])
                drf = int(parts[7])
                stats = {
                    "made": float(made),
                    "prompt_tokens": float(ptoks),
                    "prompt_ms": pms,
                    "decode_ms": dms,
                    "pp_tok_s": (ptoks * 1000.0 / pms) if pms > 0 else 0.0,
                    "dec_tok_s": (made * 1000.0 / dms) if dms > 0 else 0.0,
                    "mtp_accepted": float(acc),
                    "mtp_drafted": float(drf),
                }
        elif line.startswith("ERR "):
            raise RuntimeError(f"engine returned error: {line}")
    return toks, stats


def run_serve_case(
    binary: Path,
    model: Path,
    prompt_ids: List[int],
    gen: int,
    ctx: int,
    extra_args: List[str],
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[List[int], Dict[str, float], str]:
    cmd = [str(binary), "--model", str(model), "--ctx", str(ctx), "--serve"] + extra_args
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    id_str = ",".join(str(x) for x in prompt_ids)
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        bufsize=1,
    )
    assert p.stdin is not None and p.stdout is not None and p.stderr is not None
    out_lines: List[str] = []
    sent = False
    for line in p.stdout:
        out_lines.append(line)
        if not sent and line.startswith("READY "):
            p.stdin.write(f"GEN {gen} temperature=0 {id_str}\n")
            p.stdin.flush()
            sent = True
        elif line.startswith("DONE ") or line.startswith("ERR "):
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            break
    p.stdin.close()
    rest_out = p.stdout.read()
    err_text = p.stderr.read()
    p.wait(timeout=1800)
    stdout_all = "".join(out_lines) + (rest_out or "")
    if p.returncode != 0:
        raise RuntimeError(f"cmd failed rc={p.returncode}: {' '.join(cmd)}\nSTDERR:\n{err_text[-2000:]}")
    toks, stats = parse_serve_output(stdout_all)
    return toks, stats, err_text


def main() -> int:
    ap = argparse.ArgumentParser(description="P02 NemoChonk GSQ-RCO parity & benchmark harness")
    ap.add_argument("--bin", required=True, type=Path, help="Candidate strata-nemochonk / ncx binary")
    ap.add_argument("--baseline-bin", type=Path, default=None, help="Optional baseline binary for A/B comparison")
    ap.add_argument("--model", required=True, type=Path, help="Path to GGUF or .strata model")
    ap.add_argument("--spec-pack", type=Path, default=None, help="Optional DMTP5.strata drafter pack")
    ap.add_argument("--ctx", type=int, default=65536, help="Context length")
    ap.add_argument("--gen", type=int, default=64, help="Tokens to generate per prompt")
    ap.add_argument("--prompt-len", type=int, default=0, help="If >0, synthesize a deterministic long prompt of this length")
    ap.add_argument("--check-kv-resident", type=int, default=0, help="If >0, also verify --kv-resident N exact parity")
    ap.add_argument("--check-kv-grow", action="store_true", help="Also verify --kv-grow exact parity")
    ap.add_argument("--skip-cleanroom", action="store_true", help="Skip check_no_ggml/check_no_mmq")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    report: Dict[str, object] = {"binary": str(args.bin), "model": str(args.model), "ctx": args.ctx, "cases": []}

    if not args.skip_cleanroom:
        ok, logs = run_cleanroom(args.repo_root, args.bin)
        report["cleanroom_ok"] = ok
        report["cleanroom_logs"] = logs
        for line in logs:
            print(f"[cleanroom] {line}")
        if not ok:
            print("FAIL: cleanroom gate failed", file=sys.stderr)
            return 2

    prompts = list(DEFAULT_PROMPTS)
    if args.prompt_len > 0:
        syn = [1, 3] + [1000 + (i * 997) % 30000 for i in range(max(1, args.prompt_len - 3))] + [4]
        prompts = [(f"syn_{args.prompt_len}", syn)]

    all_ok = True
    for name, pids in prompts:
        plain_toks, plain_stats, _ = run_serve_case(args.bin, args.model, pids, args.gen, args.ctx, ["--no-spec"])
        entry: Dict[str, object] = {"prompt": name, "len": len(pids), "plain": plain_stats, "parity": {}}
        print(f"[{name}] plain: {plain_stats.get('pp_tok_s', 0):.1f} pp tok/s, {plain_stats.get('dec_tok_s', 0):.2f} dec tok/s, n={len(plain_toks)}")

        if args.spec_pack and args.spec_pack.is_file():
            spec_toks, spec_stats, _ = run_serve_case(
                args.bin, args.model, pids, args.gen, args.ctx, ["--spec-pack", str(args.spec_pack)]
            )
            match = (spec_toks == plain_toks)
            entry["spec"] = spec_stats
            entry["parity"]["plain_vs_spec"] = match
            print(f"[{name}] spec:  {spec_stats.get('dec_tok_s', 0):.2f} dec tok/s, parity={'PASS' if match else 'FAIL'}")
            if not match:
                all_ok = False

        if args.check_kv_resident > 0:
            kvr_toks, kvr_stats, _ = run_serve_case(
                args.bin, args.model, pids, args.gen, args.ctx, ["--no-spec", "--kv-resident", str(args.check_kv_resident)]
            )
            match = (kvr_toks == plain_toks)
            entry["kv_resident"] = kvr_stats
            entry["parity"]["plain_vs_kv_resident"] = match
            print(f"[{name}] kv-resident({args.check_kv_resident}): {kvr_stats.get('dec_tok_s', 0):.2f} dec tok/s, parity={'PASS' if match else 'FAIL'}")
            if not match:
                all_ok = False

        if args.check_kv_grow:
            kvg_toks, kvg_stats, _ = run_serve_case(
                args.bin, args.model, pids, args.gen, args.ctx, ["--no-spec", "--kv-grow"]
            )
            match = (kvg_toks == plain_toks)
            entry["kv_grow"] = kvg_stats
            entry["parity"]["plain_vs_kv_grow"] = match
            print(f"[{name}] kv-grow: {kvg_stats.get('dec_tok_s', 0):.2f} dec tok/s, parity={'PASS' if match else 'FAIL'}")
            if not match:
                all_ok = False

        if args.baseline_bin and args.baseline_bin.is_file():
            base_toks, base_stats, _ = run_serve_case(args.baseline_bin, args.model, pids, args.gen, args.ctx, ["--no-spec"])
            match = (base_toks == plain_toks)
            entry["baseline"] = base_stats
            entry["parity"]["baseline_vs_candidate"] = match
            print(f"[{name}] baseline: {base_stats.get('pp_tok_s', 0):.1f} pp, {base_stats.get('dec_tok_s', 0):.2f} dec, parity={'PASS' if match else 'FAIL'}")
            if not match:
                all_ok = False

        report["cases"].append(entry)  # type: ignore[union-attr]

    report["all_parity_ok"] = all_ok
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
