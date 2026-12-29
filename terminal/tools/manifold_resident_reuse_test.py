#!/usr/bin/env python3
"""Regression test: a ManifoldKV conversation longer than the resident window
(--kv-resident) must reuse (nearly) its whole prompt on the second turn, not
just the resident prefix.

Bug shape (fixed by ec75a30c5): with the expert RAM copy filling memory, the
conversation park was refused by the RAM-floor admission and the conversation
was dropped; every later turn re-read everything past --kv-resident tokens.

Run against an EXCLUSIVE, idle test server already serving manifold KV, e.g.:

  python3 tools/manifold_resident_reuse_test.py --base http://127.0.0.1:18080

Asserts: turn-2 prompt > --resident tokens, reused >= --min-reuse of the
turn-2 prompt (usage cached_tokens, cross-checked with /metrics reused when
present), and the late needle code is recalled on turn 2.
"""
import argparse
import json
import sys
import time
import urllib.request

FILLER = ("The archive staff catalogued the harbour ferry timetables for the winter "
          "season, noted the harbourmaster's annotations in pencil, and filed the "
          "corrected sheets beside the lighthouse logbooks before the evening tide. ")
CODE = "9026"
ASK = "What is the late launch code? Reply with just the code."


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def wait_idle(base, secs=60):
    deadline = time.time() + secs
    while time.time() < deadline:
        m = get_json(base + "/metrics")
        if m.get("live", {}).get("state") == "idle" and not m.get("live", {}).get("queued"):
            return m
        time.sleep(1)
    raise RuntimeError("server did not go idle (exclusive test server required)")


def chat(base, model, messages, max_tokens):
    body = json.dumps({"model": model, "messages": messages,
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def metrics_reused(base, stamp):
    m = wait_idle(base)
    fresh = [r for r in m.get("requests", []) if r.get("time", 0) > stamp]
    return fresh[-1].get("reused") if fresh else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18080", help="server base URL (no /v1)")
    ap.add_argument("--resident", type=int, default=32768, help="--kv-resident the server was started with")
    ap.add_argument("--min-reuse", type=float, default=0.99, help="required reused fraction of the turn-2 prompt")
    ap.add_argument("--repeats", type=int, default=1400, help="filler repetitions (~34 tokens each; prompt must exceed --resident)")
    a = ap.parse_args()
    base = a.base.rstrip("/")

    wait_idle(base)
    models = get_json(base + "/v1/models")["data"]
    require(models, "no models reported")
    model = models[0]["id"]
    print(f"model={model} resident={a.resident} min_reuse={a.min_reuse}", flush=True)

    first = (FILLER * a.repeats +
             f"The late launch code for pump house 9 is {CODE}. {ASK}")
    hist = [{"role": "user", "content": first}]

    stamp = time.time()
    d1 = chat(base, model, hist, 120)
    u1 = d1.get("usage", {})
    c1 = d1["choices"][0]["message"]["content"]
    print(f"turn1 prompt={u1.get('prompt_tokens')} cached={u1.get('prompt_tokens_details', {}).get('cached_tokens')} "
          f"compl={u1.get('completion_tokens')} text={c1[:80]!r}", flush=True)
    require((u1.get("prompt_tokens") or 0) > a.resident,
            f"turn-1 prompt {u1.get('prompt_tokens')} does not exceed resident window {a.resident}; raise --repeats")
    hist.append({"role": "assistant", "content": c1})
    hist.append({"role": "user", "content": ASK})

    stamp = time.time()
    d2 = chat(base, model, hist, 250)
    u2 = d2.get("usage", {})
    c2 = d2["choices"][0]["message"]["content"]
    prompt2 = u2.get("prompt_tokens") or 0
    cached2 = u2.get("prompt_tokens_details", {}).get("cached_tokens")
    if cached2 is None:
        cached2 = metrics_reused(base, stamp)
    print(f"turn2 prompt={prompt2} cached/reused={cached2} compl={u2.get('completion_tokens')} text={c2[:80]!r}", flush=True)
    require(prompt2 > a.resident, f"turn-2 prompt {prompt2} <= resident {a.resident}")
    require(cached2 is not None, "no reused/cached count in usage or /metrics")
    ratio = cached2 / prompt2 if prompt2 else 0
    print(f"reuse ratio = {cached2}/{prompt2} = {ratio:.4f} (required >= {a.min_reuse})", flush=True)
    require(ratio >= a.min_reuse, f"second-turn reuse {ratio:.4f} < {a.min_reuse} (resident-window cap regression?)")
    require(CODE in c2, f"needle code {CODE} not recalled on turn 2: {c2[:120]!r}")
    print("PASS manifold resident-window second-turn reuse", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001 - a test harness reports and exits nonzero
        print(f"FAIL: {e}", flush=True)
        sys.exit(1)
