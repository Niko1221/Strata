#!/usr/bin/env python3
"""Capture one OpenAI-compatible vision request and its raw streaming evidence."""

import argparse
import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image = Path(args.image).read_bytes()
    encoded = base64.b64encode(image).decode("ascii")
    payload = {
        "model": "local",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": 'Return only JSON {"color":"red"} if the image contains a red circle on a white background; otherwise name its color.',
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                },
            ],
        }],
        "temperature": 0,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "seed": 1234,
        "reasoning_effort": "none",
        "reasoning_budget_tokens": 0,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    (out / "vision-request.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    started = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    request = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=request_bytes,
        headers={"Content-Type": "application/json"},
    )
    content_parts = []
    reasoning_parts = []
    usage = None
    timings = None
    finish_reason = None
    completion_id = None
    first_delta_s = None
    raw_response = bytearray()
    error = None

    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            for line in response:
                raw_response.extend(line)
                text = line.decode("utf-8", "replace").strip()
                if not text.startswith("data:"):
                    continue
                data = text[5:].strip()
                if data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                completion_id = chunk.get("id") or completion_id
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if content:
                        content_parts.append(content)
                    if reasoning:
                        reasoning_parts.append(reasoning)
                    if first_delta_s is None and (content or reasoning or delta.get("tool_calls")):
                        first_delta_s = time.monotonic() - t0
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
    except urllib.error.HTTPError as exc:
        error = {
            "kind": "http_error",
            "status": exc.code,
            "message": exc.read().decode("utf-8", "replace"),
        }
    except Exception as exc:
        error = {"kind": type(exc).__name__, "message": str(exc)}

    elapsed = time.monotonic() - t0
    (out / "vision-response.sse").write_bytes(raw_response)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    (out / "vision-answer.txt").write_text(content, encoding="utf-8")

    try:
        with urllib.request.urlopen(args.url.rstrip("/") + "/metrics", timeout=10) as response:
            (out / "metrics.json").write_bytes(response.read())
    except Exception as exc:
        (out / "metrics-error.txt").write_text(str(exc), encoding="utf-8")

    check_passed = False
    reason = "HTTP/stream error"
    if error is None:
        try:
            actual = json.loads(content.strip())
            check_passed = actual == {"color": "red"} and finish_reason == "stop"
            reason = "Exact JSON value and finish_reason=stop" if check_passed else "Content or finish_reason did not match"
        except json.JSONDecodeError:
            reason = "Response content is not one strict JSON value"

    receipt = {
        "status": "passed" if check_passed else "failed",
        "check": {
            "passed": check_passed,
            "expected": {"color": "red"},
            "reason": reason,
        },
        "response": {
            "completion_id": completion_id,
            "finish_reason": finish_reason,
            "content": content,
            "reasoning_content": reasoning,
            "usage": usage,
            "timings": timings,
            "client_ttft_s": first_delta_s,
            "client_total_s": elapsed,
            "content_sha256": sha256(content.encode("utf-8")),
        },
        "error": error,
        "started_utc": started,
        "elapsed_s": elapsed,
        "image_sha256": sha256(image),
        "request_sha256": sha256(request_bytes),
        "response_sse_sha256": sha256(bytes(raw_response)),
    }
    (out / "vision-receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": receipt["status"], "check": receipt["check"], "response": receipt["response"]}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if check_passed else 1)


if __name__ == "__main__":
    main()
