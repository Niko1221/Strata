#!/usr/bin/env python3
"""Measure real long-prompt prefill, TTFT, and decode at 4K / 16K / 32K / 64K / 128K / 200K / 250K tokens.

Sends streamed chat completions with unique prefixes per repeat (to defeat prefix caching) and
records the engine's own reported prompt_tokens, client-measured TTFT (first content or
reasoning_content delta), prompt_tps = prompt_tokens / ttft_s, and decode_tps = completion_tokens /
(end - first).

Usage:
  python3 tools/thor/long_prompt_sweep.py --url http://127.0.0.1:8097 --out results.json \
      --lengths 4096,16384,32768,65536,131072,204800,256000 --repeats 2
"""
import argparse
import json
import statistics
import time
import urllib.request

PARAGRAPH = (
    "On Jetson AGX Thor, CPU and GPU share one 122 GiB unified memory pool. Routed experts sit "
    "in device-visible memory while the kernel page cache holds model shards read from disk. "
    "Long-context serving depends on both the K/V or mixer state arena and honest reclaimable "
    "memory accounting across the shared pool. "
)


def make_prompt(target_tokens: int, salt: int) -> str:
    # ~4.1 chars/token for English prose; include a unique salt at the very start so KV prefix cache
    # cannot reuse the previous repeat.
    header = f"[Run {salt} | target={target_tokens} tokens] Read the log below carefully.\n"
    unit = f"Entry #{salt}: " + PARAGRAPH
    repeats = max(1, int((target_tokens * 3.85) / len(unit)))
    # vary each chunk slightly every 16 lines to avoid degenerate repetition compression
    parts = [header]
    for i in range(repeats):
        parts.append(f"[{i:05d}] " + PARAGRAPH)
    parts.append("\nIn two sentences, summarize what memory components share the pool on Thor.")
    return "".join(parts)


def stream_once(url: str, model: str, text: str, max_tokens: int, reasoning_effort: str | None, timeout: int):
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": text}],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                break
            data = json.loads(raw)
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
    end = time.perf_counter()
    ptok = usage.get("prompt_tokens")
    ctok = usage.get("completion_tokens") or chunks
    ttft = (first - start) if first is not None else None
    gen_s = (end - first) if (first is not None and end > first) else None
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 3) if ttft else None,
        "prompt_tps": round(ptok / ttft, 1) if (ptok and ttft) else None,
        "decode_tps": round(ctok / gen_s, 2) if (ctok and gen_s) else None,
        "wall_s": round(end - start, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="4096,16384,32768,65536,131072,204800,256000")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    with urllib.request.urlopen(args.url.rstrip("/") + "/v1/models", timeout=30) as r:
        models = json.loads(r.read()).get("data") or []
    model = models[0]["id"] if models else ""

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    out = {
        "kind": "real-long-prompt-sweep",
        "model": model,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "reasoning_effort": args.reasoning_effort or None,
        "cells": [],
    }
    salt = int(time.time()) % 100000
    for target in lengths:
        runs = []
        errors = []
        for rep in range(args.repeats):
            salt += 1
            text = make_prompt(target, salt)
            try:
                res = stream_once(args.url, model, text, args.max_tokens, args.reasoning_effort or None, args.timeout)
                runs.append(res)
            except Exception as exc:
                errors.append(str(exc))
        ptoks = [r["prompt_tokens"] for r in runs if r["prompt_tokens"]]
        ttfts = [r["ttft_s"] for r in runs if r["ttft_s"]]
        ptps = [r["prompt_tps"] for r in runs if r["prompt_tps"]]
        dtps = [r["decode_tps"] for r in runs if r["decode_tps"]]
        cell = {
            "target_tokens": target,
            "prompt_tokens_median": int(statistics.median(ptoks)) if ptoks else None,
            "ttft_s_median": round(statistics.median(ttfts), 2) if ttfts else None,
            "prompt_tps_median": round(statistics.median(ptps), 1) if ptps else None,
            "decode_tps_median": round(statistics.median(dtps), 2) if dtps else None,
            "runs": runs,
            "errors": errors,
        }
        out["cells"].append(cell)
        print(
            f"target={target:6d} obs={str(cell['prompt_tokens_median']):>6s} "
            f"ttft={str(cell['ttft_s_median']):>7s}s "
            f"prompt={str(cell['prompt_tps_median']):>6s} tok/s "
            f"decode={str(cell['decode_tps_median']):>5s} tok/s err={len(errors)}",
            flush=True,
        )
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
