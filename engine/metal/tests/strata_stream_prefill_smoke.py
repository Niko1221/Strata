#!/usr/bin/env python3
"""Model-backed regression for native .strata expert streaming prefill (#8838).

Serve Qwen4-35B-A3B Compact with STRATA_METAL_STREAM=1,
STRATA_METAL_PROMPT_GEMM=1, STRATA_METAL_PROMPT_CHUNK=512, and COOP_K4=1.
Start a fresh server without persistent prompt caches and keep the GEMM minimum
at its default 64 rows. Confirm the native matrix/pair prompt path in the engine log.
Run this script against that server. Repeat on the window path as a control.
This is a manual hardware test, not a download or a CI model fixture.
"""

import argparse
import json
import sys
import urllib.request


def chat(base, model, prompt, tools=None):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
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
    choice, timings = chat(base, model, prompt)
    content = choice["message"].get("content") or ""
    retrieval_ok = content.strip() == "ORCHID-4792" and uncached_prefill(timings)
    print(json.dumps({
        "test": "retrieval", "ok": retrieval_ok,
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
    tool_ok = tool_ok and uncached_prefill(timings)
    print(json.dumps({
        "test": "tool", "ok": tool_ok,
        "tool_calls": calls, "finish_reason": choice["finish_reason"],
        "timings": timings,
        "content": choice["message"].get("content"),
    }), flush=True)
    return 0 if retrieval_ok and tool_ok else 1


if __name__ == "__main__":
    sys.exit(main())
