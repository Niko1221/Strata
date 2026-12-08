#!/usr/bin/env python3
"""A long-prompt probe for shape engines that refuse standard-v1's sampling profile.

strata-hy4 answers the standard suite's first request with
    400 invalid request: reasoning_effort error : max, should be no_think/high
so no standard-v1 cell can exist for it. This probe asks the same kind of question the suite asks -
read a long prompt, produce a short answer - with a sampling profile the engine accepts, and reports
time to first token, prompt tokens (from the engine's own usage count) and decode rate.

It is NOT standard-v1: the corpus is generated here, the answers are 128 tokens, and the prompt sizes
are approximate by construction and exact only as reported back by the engine. Say so wherever its
numbers are used.

  python3 tools/thor/hy4_long_prompt_probe.py --url http://127.0.0.1:8099 --out <dir> --context 131072
"""
import argparse
import json
import statistics
import time
import urllib.request

PARAGRAPH = (
    "Strata runs a 35-billion-parameter mixture of experts on a Jetson AGX Thor, where the CPU and the "
    "GPU share one pool of memory. The engine places the routed experts on the card when there is room "
    "for them and keeps the rest pinned in host memory. The kernel page cache is the biggest single "
    "occupant of the pool, because the model files are read from disk, and the driver counts those "
    "pages as used even though they can be reclaimed. Getting the accounting right is what decides "
    "whether a machine keeps its batch slots or loses them. "
)


def prompt_of(approx_tokens):
    units = max(1, int(approx_tokens * 4 / len(PARAGRAPH)))
    body = PARAGRAPH * units
    return (body + "\n\nAbove all, in one sentence: what decides whether this machine keeps its batch slots?")


def post(url, payload, stream=False):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    if not stream:
        with urllib.request.urlopen(req, timeout=1200) as r:
            return json.loads(r.read())
    first = None
    tokens = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=1200) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            chunk = line[6:].strip()
            if chunk == b"[DONE]":
                break
            data = json.loads(chunk)
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                # Hy4 reasons before it answers; the first token of either kind is the first token
                # the user waits for, so TTFT is measured to whichever arrives first.
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    if first is None:
                        first = time.perf_counter()
                    tokens += 1
    return {"first": first, "chunks": tokens, "usage": usage}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    with urllib.request.urlopen(args.url.rstrip("/") + "/v1/models", timeout=30) as r:
        models = json.loads(r.read()).get("data") or []
    model = args.model or (models[0]["id"] if models else "")

    out = {"kind": "long-prompt probe (not standard-v1)", "url": args.url, "model": model,
           "reasoning_effort": "no_think",
           "context_configured": args.context, "temperature": 0, "max_tokens": 128,
           "method": "streamed chat completion; TTFT from the first content chunk; prompt tokens from "
                     "the engine's usage record; prompt length built by characters, so the token count "
                     "is what the engine reports back",
           "cells": []}
    for label, approx in (("prompt-4k", 4000), ("prompt-16k", 16000)):
        text = prompt_of(approx)
        ttfts, prompts, decodes = [], [], []
        for _ in range(args.repeats):
            payload = {"model": model, "temperature": 0, "max_tokens": 128, "stream": True,
                       "reasoning_effort": "no_think",
                       "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": text}]}
            start = time.perf_counter()
            try:
                res = post(args.url, payload, stream=True)
            except Exception as exc:                       # the engine's own answer, kept verbatim
                out["cells"].append({"cell": label, "error": str(exc)})
                continue
            first = res.get("first")
            usage = res.get("usage") or {}
            ptok = usage.get("prompt_tokens")
            ctok = usage.get("completion_tokens") or res.get("chunks")
            if first:
                ttfts.append(first - start)
            if ptok:
                prompts.append(ptok)
            if first and ctok:
                decodes.append(ctok / (time.perf_counter() - first))
        out["cells"].append({
            "cell": label, "requested_prompt_tokens": approx,
            "prompt_tokens_observed": int(statistics.median(prompts)) if prompts else None,
            "ttft_s": round(statistics.median(ttfts), 2) if ttfts else None,
            "ttft_min_max_s": [round(min(ttfts), 2), round(max(ttfts), 2)] if ttfts else None,
            "decode_tps": round(statistics.median(decodes), 2) if decodes else None,
            "prompt_tps": (round(statistics.median(prompts) / statistics.median(ttfts), 1)
                           if prompts and ttfts else None),
            "n": len(ttfts)})
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for cell in out["cells"]:
        print(cell)


if __name__ == "__main__":
    main()
