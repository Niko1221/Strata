#!/usr/bin/env python3
"""equal_text_suite.py: N4 standalone 12-prompt greedy equal-text suite + #11593 prefix-cache bisect.

Works against any OpenAI-compatible Strata server (needs only --url, standard library only, Python 3.8+).

Modes:
  1. Run 12 fixed prompts (temperature=0, max_tokens=384, including 1 rewrite prompt that exercises long lookup
     drafts), optionally repeating each prompt immediately to verify prefix-cache hits (--repeat-cached) or
     running in reverse order (--reverse, Part B --deterministic spilled check):
       python3 equal_text_suite.py --url http://127.0.0.1:18500 --label run1 --out run1.json
       python3 equal_text_suite.py --url http://127.0.0.1:18500 --label run2 --repeat-cached --out run2.json
       python3 equal_text_suite.py --url http://127.0.0.1:18500 --label rev --reverse --out rev.json

  2. Compare two saved runs (fails with exit code 1 if any prompt differs):
       python3 equal_text_suite.py --compare run1.json run2.json

  3. Run the #11593 P, P, Q, P prefix-cache bisect protocol (P cold, P cached, Q unrelated system prompt to clear P,
     P cold again with cached_tokens == 0 verified):
       python3 equal_text_suite.py --url http://127.0.0.1:18500 --bisect-11593
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    ("p01_fact", "Explain in four concise paragraphs how tectonic plates form mid-ocean ridges and subduction zones."),
    ("p02_math", "Solve step by step: a train leaves station A at 08:15 traveling 84 km/h; another leaves station B 420 km away at 09:00 traveling 96 km/h toward A. At what exact time and distance from A do they meet?"),
    ("p03_code", "Write a self-contained Python 3 function implementing an LRU cache with O(1) get and put using a doubly linked list and dictionary, without using collections.OrderedDict."),
    ("p04_logic", "Five engineers (Aria, Ben, Chloe, Devon, Eli) sit in a row of five desks numbered 1 to 5. Aria sits immediately left of Chloe. Ben is not at desk 1 or 5. Devon sits two desks to the right of Eli. Chloe is not at desk 5. Determine every valid seating arrangement and show your deduction."),
    ("p05_sql", "Write an ANSI SQL query that computes the 7-day rolling revenue per product category, ranks categories within each region by 30-day revenue, and excludes canceled orders."),
    ("p06_physics", "Derive the escape velocity from a spherical body of mass M and radius R starting from conservation of mechanical energy, then evaluate it for Earth and the Moon."),
    ("p07_history", "Compare the economic causes and institutional outcomes of the Dutch Tulip Mania (1637) and the South Sea Bubble (1720) in structured bullet points."),
    ("p08_systems", "Explain how Linux page cache writeback, dirty_ratio, and fsync interact during a sudden power loss, and how a write-ahead log preserves durability."),
    ("p09_regex", "Design a regular expression and small parser outline for validating RFC 3339 timestamps with optional fractional seconds and timezone offsets, noting edge cases."),
    ("p10_bio", "Describe the four stages of cellular respiration (glycolysis, pyruvate oxidation, citric acid cycle, oxidative phosphorylation) including cellular locations and net ATP yield."),
    ("p11_json", "Produce a strictly valid JSON object describing a 4-stage CI pipeline with stage names, dependencies, timeout_seconds, retry_count, and artifact paths."),
    # Prompt 12: explicit rewrite task so long prompt-lookup drafts fire during Part A lookup/MTP/DFlash2 runs.
    ("p12_rewrite", (
        "Rewrite the following release changelog entry verbatim, changing ONLY every occurrence of the version "
        "number '0.2.41' to '0.2.45' and keeping every other word, punctuation mark, and line break identical:\n\n"
        "Strata 0.2.41 improves prompt throughput across 4K, 16K, and 64K contexts by eliminating redundant "
        "host-to-device K/V uploads during layer-major prefill and by selecting balanced multi-GPU layer split "
        "boundaries based on expert residency and VRAM headroom. In 0.2.41, long agent conversations stay "
        "resident in-place when short background classification or title requests arrive, avoiding full session "
        "evictions and multi-minute cold re-reads. Determinism under 0.2.41 is unified under --deterministic "
        "with 64 GPU overflow staging slots, 8-row window caps, and per-request CPU fallback counters. "
        "Finally, 0.2.41 adds structured startup telemetry, health warnings, and per-request DONE/BDONE metrics."
    )),
]


def http_json(url: str, payload=None, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def get_model(base: str) -> str:
    data = http_json(base.rstrip("/") + "/v1/models", timeout=30.0)
    return data["data"][0]["id"]


def chat_once(base: str, model: str, messages: list, max_tokens: int, logprobs: bool = False,
              top_logprobs: int = 0, timeout: float = 600.0) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
    }
    if logprobs:
        body["logprobs"] = True
        if top_logprobs > 0:
            body["top_logprobs"] = top_logprobs
    t0 = time.monotonic()
    data = http_json(base.rstrip("/") + "/v1/chat/completions", payload=body, timeout=timeout)
    wall_s = time.monotonic() - t0
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n", 0)
    top_lp = None
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    if lp_content:
        first = lp_content[0]
        top_lp = {
            "token": first.get("token"),
            "logprob": first.get("logprob"),
            "top": [(x.get("token"), x.get("logprob")) for x in (first.get("top_logprobs") or [])],
        }
    return {
        "text": msg.get("content") or "",
        "finish": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": int(cached or 0),
        "timings": timings,
        "wall_s": round(wall_s, 3),
        "top_logprobs": top_lp,
    }


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def run_suite(base: str, label: str, max_tokens: int, reverse: bool, repeat_cached: bool, timeout: float) -> dict:
    model = get_model(base)
    order = list(reversed(PROMPTS)) if reverse else list(PROMPTS)
    results = {}
    cache_mismatches = []
    for idx, (pid, prompt) in enumerate(order, 1):
        sys_msg = "You are a concise, accurate technical assistant. Unique run salt: %s." % pid
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
        r1 = chat_once(base, model, msgs, max_tokens=max_tokens, timeout=timeout)
        entry = {
            "id": pid,
            "sha16": sha16(r1["text"]),
            "text": r1["text"],
            "completion_tokens": r1["completion_tokens"],
            "cached_tokens": r1["cached_tokens"],
            "wall_s": r1["wall_s"],
        }
        if repeat_cached:
            r2 = chat_once(base, model, msgs, max_tokens=max_tokens, timeout=timeout)
            same = (r1["text"] == r2["text"])
            entry["cached_repeat_sha16"] = sha16(r2["text"])
            entry["cached_repeat_cached_tokens"] = r2["cached_tokens"]
            entry["cached_repeat_equal"] = same
            if not same:
                cache_mismatches.append(pid)
        results[pid] = entry
        print("[%2d/%2d] %-12s sha=%s toks=%s cached=%s wall=%.2fs%s" % (
            idx, len(order), pid, entry["sha16"], entry["completion_tokens"], entry["cached_tokens"],
            entry["wall_s"],
            ("" if not repeat_cached else (" cache_eq=%s(cached=%d)" % (entry["cached_repeat_equal"], entry["cached_repeat_cached_tokens"])))
        ), flush=True)
    suite_hash = sha16("\x00".join(results[pid]["text"] for pid, _ in PROMPTS))
    return {
        "label": label,
        "model": model,
        "max_tokens": max_tokens,
        "reverse": reverse,
        "repeat_cached": repeat_cached,
        "suite_sha16": suite_hash,
        "cache_mismatches": cache_mismatches,
        "prompts": results,
    }


def compare_runs(path_a: str, path_b: str) -> int:
    a = json.loads(Path(path_a).read_text(encoding="utf-8"))
    b = json.loads(Path(path_b).read_text(encoding="utf-8"))
    equal, diffs = 0, []
    for pid, _ in PROMPTS:
        ta = (a.get("prompts") or {}).get(pid, {}).get("text", "")
        tb = (b.get("prompts") or {}).get(pid, {}).get("text", "")
        if ta == tb:
            equal += 1
        else:
            pos = next((i for i, (ca, cb) in enumerate(zip(ta, tb)) if ca != cb), min(len(ta), len(tb)))
            diffs.append((pid, pos, ta[max(0, pos - 20):pos + 40], tb[max(0, pos - 20):pos + 40]))
    print("Compare %s vs %s: %d/%d equal (suite sha %s vs %s)" % (
        a.get("label", path_a), b.get("label", path_b), equal, len(PROMPTS),
        a.get("suite_sha16"), b.get("suite_sha16")))
    for pid, pos, sa, sb in diffs:
        print("  DIFF %-12s at char %d: %r != %r" % (pid, pos, sa, sb))
    return 0 if not diffs else 1


def bisect_11593(base: str, max_tokens: int, timeout: float) -> int:
    """Exact #11593 P, P, Q, P prefix-cache bisect protocol."""
    model = get_model(base)
    p_msgs = [
        {"role": "system", "content": "You are a precise code-review tool agent. Always cite file paths and line numbers."},
        {"role": "user", "content": ("Review this diagnostic log and list the top three anomalies:\n" +
                                     "".join("line %03d: worker=%d latency_ms=%d status=ok\n" % (i, i % 4, (i * 17) % 97) for i in range(1, 90)))},
    ]
    q_msgs = [
        {"role": "system", "content": "Completely unrelated system prompt for clearing cached state."},
        {"role": "user", "content": "Summarize the water cycle in three short bullet points."},
    ]
    r_p0 = chat_once(base, model, p_msgs, max_tokens=max_tokens, logprobs=True, top_logprobs=5, timeout=timeout)
    r_p1 = chat_once(base, model, p_msgs, max_tokens=max_tokens, logprobs=True, top_logprobs=5, timeout=timeout)
    r_q = chat_once(base, model, q_msgs, max_tokens=max_tokens, logprobs=True, top_logprobs=5, timeout=timeout)
    r_p2 = chat_once(base, model, p_msgs, max_tokens=max_tokens, logprobs=True, top_logprobs=5, timeout=timeout)
    print("P0 (cold)  : cached=%d sha=%s lp0=%s" % (r_p0["cached_tokens"], sha16(r_p0["text"]), r_p0["top_logprobs"]))
    print("P1 (cached): cached=%d sha=%s lp0=%s" % (r_p1["cached_tokens"], sha16(r_p1["text"]), r_p1["top_logprobs"]))
    print("Q  (clear) : cached=%d sha=%s" % (r_q["cached_tokens"], sha16(r_q["text"])))
    print("P2 (cold)  : cached=%d sha=%s lp0=%s" % (r_p2["cached_tokens"], sha16(r_p2["text"]), r_p2["top_logprobs"]))
    p0_p1 = (r_p0["text"] == r_p1["text"])
    p0_p2 = (r_p0["text"] == r_p2["text"])
    if r_p2["cached_tokens"] != 0:
        print("WARNING: P2 reported cached_tokens=%d (expected 0 — restart server with --conversation-cache-mib 0)" % r_p2["cached_tokens"])
    if not p0_p2:
        print("VERDICT: P0 != P2 (expert placement/non-determinism changed output, NOT the prefix cache)")
        return 2
    if not p0_p1:
        print("VERDICT: P0 == P2 != P1 (prefix-cache restore path bug!)")
        return 1
    print("VERDICT: PASS — P0 == P1 (cached) == P2 (cold)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="Base URL of OpenAI-compatible Strata server (e.g. http://127.0.0.1:18500)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--reverse", action="store_true", help="Run the 12 prompts in reverse order (Part B check)")
    ap.add_argument("--repeat-cached", action="store_true", help="Send each prompt twice to verify prefix-cache hit parity")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", help="Write JSON results to this file")
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="Compare two saved JSON result files")
    ap.add_argument("--bisect-11593", action="store_true", help="Run #11593 P, P, Q, P prefix-cache bisect")
    a = ap.parse_args(argv)
    if a.compare:
        return compare_runs(a.compare[0], a.compare[1])
    if not a.url:
        ap.error("--url is required unless --compare is given")
    if a.bisect_11593:
        return bisect_11593(a.url, max_tokens=min(a.max_tokens, 64), timeout=a.timeout)
    res = run_suite(a.url, a.label, a.max_tokens, a.reverse, a.repeat_cached, a.timeout)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print("Wrote %s (suite_sha16=%s)" % (a.out, res["suite_sha16"]))
    if res["cache_mismatches"]:
        print("FAIL: cache-hit mismatches on %s" % ", ".join(res["cache_mismatches"]))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
