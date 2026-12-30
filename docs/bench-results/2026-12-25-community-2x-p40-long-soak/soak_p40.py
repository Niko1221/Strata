#!/usr/bin/env python3
"""Long soak for the Strata companion report (docs/TEST_REQUESTS.md: "an hour or more
of back-to-back requests on a split or resident setup").

Run inside the Strata container:
  /opt/strata/terminal/python/bin/python3 soak_p40.py --minutes 65 --out /opt/bench/out/soak.jsonl

Design:
  - back-to-back requests, one at a time, against loopback HTTP on the same engine
  - alternating a short greedy probe (128-token cap) and a 19k-token prompt request
    (512-token cap), so both decode and prefill are exercised continuously
  - every long prompt is a NEW block of 1000 synthetic records: block k covers records
    1000k+1 .. 1000k+1000, so no request gets help from the prompt cache
  - nvidia-smi sampled with every request; identical greedy probe before and after,
    which is the drift measurement
  - raw usage/timings kept verbatim in each line
"""

import argparse
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

SHORT = "Explain how a hash table finds a value, including collisions and one small example."
PROBE = "Reply with exactly the word READY in uppercase and nothing else."
PROBE_CAP = 128
LONG_CAP = 512
BLOCK = 1000


def payload(prompt, cap):
    return {
        "model": "strata",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": cap,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


API_KEY = None


def request(url, body, timeout=1800):
    t0 = time.monotonic()
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = "Bearer " + API_KEY
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    usage = None
    timings = None
    finish = None
    chunks = 0
    first_token_at = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                try:
                    obj = json.loads(line[5:].strip())
                except Exception:
                    continue
                chunks += 1
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    if (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")) and first_token_at is None:
                        first_token_at = time.monotonic() - t0
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
    except Exception as exc:
        return {"ok": False, "error": repr(exc), "total_s": time.monotonic() - t0}

    out = {
        "ok": True,
        "total_s": time.monotonic() - t0,
        "ttft_s": first_token_at,
        "finish": finish,
        "chunks": chunks,
        "usage": usage,
        "timings": timings,
    }
    if usage and timings:
        out["input_tokens"] = usage.get("prompt_tokens")
        out["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        read = timings.get("prompt_n") or usage.get("prompt_tokens", 0)
        out["read_tokens"] = read
        out["decode_tokens"] = timings.get("predicted_n") or usage.get("completion_tokens")
        if timings.get("prompt_ms"):
            out["prompt_tps"] = read / (timings["prompt_ms"] / 1000.0)
        if timings.get("predicted_ms") and out["decode_tokens"]:
            out["decode_tps"] = out["decode_tokens"] / (timings["predicted_ms"] / 1000.0)
    return out


def gpu_sample():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,temperature.gpu,power.draw,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return [list(map(float, [x.strip() for x in ln.split(",")])) for ln in out]
    except Exception:
        return None


def long_prompt(block_index):
    base = block_index * BLOCK
    records = "\n".join(
        f"record{base + i:06d}: alpha beta gamma delta epsilon zeta eta theta."
        for i in range(1, BLOCK + 1)
    )
    return records + "\nSummarize the structure of these records and explain how to look up a record by its ID."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--out", default="soak.jsonl")
    ap.add_argument("--key", default=os.environ.get("STRATA_API_KEY", ""))
    args = ap.parse_args()
    global API_KEY
    API_KEY = args.key or None

    start = time.time()
    end = start + args.minutes * 60
    n = 0
    longs = 0
    with open(args.out, "w") as f:
        meta = {
            "type": "meta",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "minutes": args.minutes,
            "url": args.url,
            "pattern": "alternating short probe (69 tokens, cap 128) and a fresh 19k-token prompt (cap 512)",
        }
        try:
            meta["props"] = json.loads(urllib.request.urlopen(args.url + "/props", timeout=10).read())
        except Exception:
            pass
        meta["probe_before"] = request(args.url, payload(PROBE, PROBE_CAP))
        meta["gpu_before"] = gpu_sample()
        f.write(json.dumps(meta) + "\n")

        while time.time() < end:
            n += 1
            if n % 2:
                kind, cap, prompt = "short", PROBE_CAP, SHORT
            else:
                kind, cap, prompt = "long", LONG_CAP, long_prompt(longs)
                longs += 1
            r = request(args.url, payload(prompt, cap))
            rec = {
                "type": "request",
                "n": n,
                "kind": kind,
                "at": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": time.time() - start,
                **r,
            }
            rec["gpu"] = gpu_sample()
            f.write(json.dumps(rec) + "\n")
            f.flush()

        last = {
            "type": "meta_end",
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "requests": n,
            "long_prompts": longs,
            "probe_after": request(args.url, payload(PROBE, PROBE_CAP)),
            "gpu_after": gpu_sample(),
        }
        f.write(json.dumps(last) + "\n")
    print(f"{n} requests ({longs} long) in {args.minutes} min -> {args.out}")


if __name__ == "__main__":
    main()
