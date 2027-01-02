#!/usr/bin/env python3
"""Context-length sweep for a Strata model served through the Control serve bridge.

Variant of bench_context_sweep.py for the v0.2.49 / 0.1.101 zero-env A/B check:
  - URL is a command-line argument (not an environment variable)
  - temperature is a command-line argument (0 and 1.0)
  - records the engine model/version fields the server reports, plus prompt and reply speeds

Usage:
  python bench_context_sweep_v0249.py --temperature 0 --reps 2 \
      --out results-rx9070xt-strata-0101-t0.json --md README-t0.md
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_URL = "http://127.0.0.1:18504/v1/chat/completions"

WORDS = (
    "the quick brown fox jumps over lazy dog while strata engine streams experts through pcie "
    "cache slots reserve memory prompt prefill decode tokens context window tensor kernel hip rocm "
    "gfx1201 radeon ryzen commit pagefile checkpoint snapshot conversation park reuse latency "
    "throughput batch queue admission scheduling allocator arena pinned host device transfer"
).split()

DEFAULT_LENGTHS = [32066, 64010, 96019, 119978]


def filler(target_tokens: int, chars_per_token: float, nonce: str) -> str:
    """Build a prompt of roughly target_tokens, prefixed with a unique nonce."""
    target_chars = int(target_tokens * chars_per_token)
    rng = random.Random(hash(nonce) & 0xFFFFFFFF)
    parts = [f"[run {nonce}]"]
    total = len(parts[0])
    n = 0
    while total < target_chars:
        n += 1
        s = f"Item {n}: " + " ".join(rng.choice(WORDS) for _ in range(rng.randint(18, 30))) + "."
        parts.append(s)
        total += len(s) + 1
    parts.append("\n\nReply with the single word: done")
    return " ".join(parts)


def post(url: str, model: str, prompt: str, max_tokens: int, temperature: float, timeout: float) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        raw = e.read()
        status = e.code
    except Exception as e:  # connection reset / timeout / engine death
        return {"http": None, "wall_s": round(time.monotonic() - t0, 3), "error": f"{type(e).__name__}: {e}"}
    wall = time.monotonic() - t0
    try:
        data = json.loads(raw)
    except Exception:
        return {"http": status, "wall_s": round(wall, 3), "error": raw[:400].decode("utf-8", "replace")}
    if status != 200 or "error" in data:
        return {"http": status, "wall_s": round(wall, 3), "error": json.dumps(data.get("error", data))[:400]}
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    choice = (data.get("choices") or [{}])[0]
    return {
        "http": status,
        "wall_s": round(wall, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reused_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_tps": timings.get("prompt_per_second"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_tps": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
        "finish_reason": choice.get("finish_reason"),
        "error": None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS))
    ap.add_argument("--chars-per-token", type=float, default=4.8)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--rig", default="Ryzen 7 9700X, 31.6 GB RAM, Radeon RX 9070 XT 16 GB (gfx1201), Windows 11")
    ap.add_argument("--storage", default="L: Strata-models (Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS, 14.7 GB)")
    ap.add_argument("--engine", default="strata-glimmer 0.1.101 (HIP, gfx1201) via Control 0.1.101 serve bridge :18504")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    records = []
    for length in lengths:
        for rep in range(1, args.reps + 1):
            nonce = uuid.uuid4().hex[:12]
            prompt = filler(length, args.chars_per_token, nonce)
            row = post(args.url, args.model, prompt, args.max_tokens, args.temperature, args.timeout)
            row.update({"target_tokens": length, "rep": rep, "nonce": nonce, "prompt_chars": len(prompt),
                        "ts": datetime.now(timezone.utc).isoformat()})
            records.append(row)
            print(f"{length:>7} rep{rep} http={row.get('http')} prompt={row.get('prompt_tokens')} "
                  f"prompt_tps={row.get('prompt_tps')} dec_tps={row.get('predicted_tps')} "
                  f"gen={row.get('completion_tokens')} wall={row.get('wall_s')} err={row.get('error')}", flush=True)
            time.sleep(1.0)

    summary = []
    for length in lengths:
        ok = [r for r in records if r["target_tokens"] == length and r.get("http") == 200 and not r.get("error")]
        bad = [r for r in records if r["target_tokens"] == length and (r.get("http") != 200 or r.get("error"))]
        def med(key):
            vals = [r[key] for r in ok if isinstance(r.get(key), (int, float))]
            if not vals:
                return None
            return {"median": round(statistics.median(vals), 1), "min": round(min(vals), 1), "max": round(max(vals), 1), "n": len(vals)}
        summary.append({
            "target_tokens": length,
            "runs_ok": len(ok),
            "runs_failed": len(bad),
            "actual_prompt_tokens": med("prompt_tokens"),
            "reused_tokens": med("reused_tokens"),
            "generated_tokens": med("completion_tokens"),
            "prompt_tps": med("prompt_tps"),
            "decode_tps": med("predicted_tps"),
            "ttft_s": med("prompt_ms"),
            "wall_s": med("wall_s"),
            "failures": [{"http": r.get("http"), "error": r.get("error")} for r in bad],
        })

    env_leftovers = sorted(k for k in os.environ if k.startswith("STRATA_") or "VRAM_RESERVE" in k.upper())
    meta = {
        "model": args.model,
        "url": args.url,
        "temperature": args.temperature,
        "reps": args.reps,
        "max_tokens": args.max_tokens,
        "chars_per_token": args.chars_per_token,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "storage": args.storage,
        "rig": args.rig,
        "engine": args.engine,
        "note": args.note,
        "cache_proofing": "unique 12-hex nonce prefix per request",
        "timing_boundaries": "prompt_ms and predicted_ms are server-reported; wall_s is client-side request duration",
        "client_env_strata_vars": env_leftovers,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary, "records": records}, f, indent=1)

    lines = [
        "# Context-length sweep — " + args.model,
        "",
        f"Measured {meta['started_utc']} → {meta['finished_utc']} UTC. {args.reps} repetitions per length, "
        f"cache-proof prompts, temperature {args.temperature:g}, max_tokens {args.max_tokens}.",
        "",
        f"Storage: {meta['storage']}.", "", f"Rig: {meta['rig']}.", "", f"Engine: {meta['engine']}.", "",
        "| Target tokens | Actual prompt tokens (median) | Reused | Generated | Runs ok | Prompt-reading tok/s median [min–max] | Reply decode tok/s median [min–max] | TTFT s median |",
        "|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for s in summary:
        apt, pt, dt, tt = s["actual_prompt_tokens"], s["prompt_tps"], s["decode_tps"], s["ttft_s"]
        lines.append(
            f"| {s['target_tokens']:,} | {apt['median'] if apt else 'not measured'} | "
            f"{s['reused_tokens']['median'] if s['reused_tokens'] else '—'} | "
            f"{s['generated_tokens']['median'] if s['generated_tokens'] else '—'} | "
            f"{s['runs_ok']}/{s['runs_ok'] + s['runs_failed']} | "
            f"{pt['median'] if pt else '—'} [{pt['min'] if pt else '—'}–{pt['max'] if pt else '—'}] | "
            f"{dt['median'] if dt else '—'} [{dt['min'] if dt else '—'}–{dt['max'] if dt else '—'}] | "
            f"{round(tt['median']/1000, 1) if tt else '—'} |")
    fails = [s for s in summary if s["runs_failed"]]
    if fails:
        lines += ["", "## Failures", ""]
        for s in fails:
            lines.append(f"- {s['target_tokens']:,}: {s['runs_failed']} failed — {s['failures']}")
    md = "\n".join(lines) + "\n"
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md)
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
