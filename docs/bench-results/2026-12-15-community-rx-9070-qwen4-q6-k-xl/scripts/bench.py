#!/usr/bin/env python
"""One repeatable measurement against the running Strata server.

  python bench.py -n 400 -r 4      # decode speed (median of 4, after a warm-up)
  python bench.py --long -r 2      # cold prefill of a ~16k-token report (a fresh id each run)
"""
import argparse
import json
import random
import sys
import time
import urllib.request

UTF8 = "utf-8"


def post(url, payload, timeout=900):
    data = json.dumps(payload).encode(UTF8)
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json; charset=utf-8"})
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode(UTF8)
    return json.loads(body), time.time() - started


def get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode(UTF8))


SECTION = ("The cooling loop was re-validated at 92 percent load. Telemetry across 41 sensors showed a steady inlet "
           "temperature of 24.6 C and a delta of 11.2 C across the radiator stack. Two fittings on the return manifold "
           "were re-torqued to 6.8 Nm after the inspection found a 0.3 mm witness mark. The pump duty cycle was reduced "
           "from 78 to 71 percent without a measurable rise in the hottest core, and the acoustic reading at one meter "
           "fell from 43.1 to 39.4 dBA. Logs from the previous campaign are kept in the shared archive under "
           "campaign-42 for cross-referencing, and the operators asked that the next campaign repeat the same sensor "
           "sweep before any firmware change is proposed to the review board.")


def long_prompt(sections=90):
    parts = ["Report id %08x. Summarize the following engineering report in one short paragraph, then list the three "
             "biggest risks." % random.getrandbits(32), ""]
    for i in range(1, sections + 1):
        parts.append("Section %d. %s" % (i, SECTION))
    return "\n".join(parts)


SHORT_PROMPT = ("请用中文写一段大约 250 字的说明，介绍为什么混合专家模型在消费级显卡上仍然需要把一部分专家放在系统内存里，"
                "以及这样做对生成速度的影响。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--max-tokens", type=int, default=256)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-q6_k_xl")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("-r", "--repeat", type=int, default=1)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--sections", type=int, default=90, help="90 sections ~= 16k tokens")
    a = ap.parse_args()

    base = "http://127.0.0.1:%d" % a.port
    body = {"model": a.model, "messages": [{"role": "user", "content": SHORT_PROMPT}],
            "max_tokens": a.max_tokens, "temperature": a.temp, "stream": False}

    if not a.long:
        post(base + "/v1/chat/completions", body)      # warm-up: prompt cache and expert LRU
    runs = []
    for _ in range(max(1, a.repeat)):
        one = dict(body)
        if a.long:
            one["messages"] = [{"role": "user", "content": long_prompt(a.sections)}]
        out, wall = post(base + "/v1/chat/completions", one)
        metrics = get(base + "/metrics")
        runs.append((out, wall, metrics, (metrics.get("requests") or [{}])[0]))
    out, wall, metrics, last = runs[-1]
    usage = out.get("usage") or {}
    msg = out["choices"][0]["message"]

    dec = sorted([round(r[3]["decode_tok_s"], 1) for r in runs if r[3].get("decode_tok_s")])
    pre = [round((r[3].get("prompt_tokens") or 0) / (r[3].get("prompt_ms") or 1) * 1000, 1) for r in runs]
    rows = [
        ("mode", "long-prefill" if a.long else "decode"),
        ("repeats", len(runs)),
        ("decode_tok_s_runs", dec),
        ("decode_tok_s_median", dec[len(dec) // 2] if dec else None),
        ("decode_tok_s_max", dec[-1] if dec else None),
        ("prefill_tok_s_runs", pre),
        ("prompt_tokens", usage.get("prompt_tokens")),
        ("output_tokens", usage.get("completion_tokens")),
        ("prefill_ms", last.get("prompt_ms")),
        ("first_engine_token_s", last.get("first_engine_token_s")),
        ("vram_hit_rate", last.get("hit_rate")),
        ("file_mb", last.get("file_mb")),
        ("drafts", "%s/%s" % (last.get("drafts_accepted"), last.get("drafts_offered"))),
        ("expert_slots", metrics["engine"].get("expert_slots")),
        ("ram_blobs", last.get("ram_blobs")),
    ]
    print(" ".join("%s=%s" % (k, v) for k, v in rows if k in ("mode", "decode_tok_s_median", "decode_tok_s_runs")))
    for k, v in rows:
        print("%-22s %s" % (k, v))

    text = (msg.get("content") or "").strip()
    reason = (msg.get("reasoning_content") or "").strip()
    if a.show:
        if reason:
            print("\n--- reasoning (first 300) ---\n" + reason[:300])
        if text:
            print("\n--- answer ---\n" + text[:1500])
    else:
        print("%-22s %s" % ("answer_chars", len(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
