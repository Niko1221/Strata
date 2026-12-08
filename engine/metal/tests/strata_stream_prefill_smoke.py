#!/usr/bin/env python3
"""Model-backed regression for native .strata prefill (#8838).

Serve Qwen4-35B-A3B Compact with STRATA_METAL_STREAM=1,
STRATA_METAL_PROMPT_GEMM=1, STRATA_METAL_PROMPT_CHUNK=512, COOP_K4=1,
and STRATA_METAL_TRACE=1. Start a fresh server without persistent
prompt caches, with default GEMM minimum 64 rows, and no other requests.
Pass its engine log to verify actual native chunks ran for both requests.
For the resident or pair paths, set --path accordingly after changing the
server configuration. This is an opt-in model-backed hardware test.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
import urllib.request


def chat(base, model, prompt, tools=None):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "xhigh",
        "max_tokens": 4096,
    }
    if tools:
        data["tools"] = tools
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as response:
        result = json.load(response)
    return result["choices"][0], result.get("timings", {})


def uncached_prefill(timings):
    # A warm cache could bypass the batched prefill path this test is meant to exercise.
    return timings.get("cache_n") == 0 and timings.get("prompt_n", 0) >= 64


def traced_prefill(path, offset, expected, rotated, hilo):
    # The engine traces completed chunks; don't accept an initialization message
    # or a trace from an earlier request as proof of actual prefill.
    name = expected.replace("-", " ")
    pattern = re.compile(
        rf"native \.strata prefill {name}, pos \d+, (\d+) rows, dense_rot=(\d) hi_lo=(\d):"
    )
    for _ in range(20):
        with path.open("rb") as log:
            log.seek(offset)
            text = log.read().decode("utf-8", errors="replace")
        for rows, rot, hl in pattern.findall(text):
            if int(rows) >= 64 and (not rotated or rot == "1") and (not hilo or hl == "1"):
                return True
        time.sleep(0.1)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--engine-log", type=Path, required=True)
    parser.add_argument("--path", choices=["streaming-matrix", "streaming-pairs", "resident-matrix", "resident-pairs"],
                        default="streaming-matrix")
    parser.add_argument("--require-rotated", action="store_true")
    parser.add_argument("--require-hilo", action="store_true")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    with urllib.request.urlopen(base + "/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]

    prompt = (
        "This is a sample catalog record with a description of an orange tree.\n" * 100
        + "The code is ORCHID-4792.\n"
        + "This is a sample catalog record with a description of an apple tree.\n" * 100
        + "\nWhat is the code? Output only the code."
    )
    offset = args.engine_log.stat().st_size
    choice, timings = chat(base, model, prompt)
    retrieval_path = traced_prefill(args.engine_log, offset, args.path, args.require_rotated, args.require_hilo)
    content = choice["message"].get("content") or ""
    retrieval_ok = content.strip() == "ORCHID-4792" and uncached_prefill(timings) and retrieval_path
    print(json.dumps({
        "test": "retrieval", "ok": retrieval_ok, "verified_native_path": retrieval_path,
        "content": content, "timings": timings,
    }), flush=True)

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    offset = args.engine_log.stat().st_size
    choice, timings = chat(
        base, model, "What is the weather in Paris? Use the get_weather tool.", [tool]
    )
    calls = choice["message"].get("tool_calls") or []
    tool_ok = False
    for call in calls:
        f = call.get("function", {})
        if f.get("name") == "get_weather":
            try:
                value = json.loads(f.get("arguments", "{}"))
                tool_ok = isinstance(value, dict) and value.get("city", "").lower() == "paris"
            except (ValueError, AttributeError):
                continue
            if tool_ok:
                break
    tool_path = traced_prefill(args.engine_log, offset, args.path, args.require_rotated, args.require_hilo)
    tool_ok = tool_ok and uncached_prefill(timings) and tool_path
    print(json.dumps({
        "test": "tool", "ok": tool_ok, "verified_native_path": tool_path,
        "tool_calls": calls, "finish_reason": choice["finish_reason"],
        "timings": timings,
        "content": choice["message"].get("content"),
    }), flush=True)
    return 0 if retrieval_ok and tool_ok else 1


if __name__ == "__main__":
    sys.exit(main())
