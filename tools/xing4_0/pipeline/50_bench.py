#!/usr/bin/env python3
"""Step 5: performance and accuracy bench against the serving 8096.

    python3 50_bench.py [--base http://127.0.0.1:8096] [--model xing4-29b-a4b-iq4xs]

Performance: decode tok/s (engine-reported `predicted_per_second`) for greedy and
sampled 128/512-token runs, short/long-prompt TTFT, streaming ITL p50/p99.
Accuracy: greedy smoke - a counting sequence checked token by token and 37*19=703;
any mismatch exits non-zero.

Reference on the Tesla T4 + IQ4_XS (2026-12-22, 56 slots, GPU sampler):
decode 47-49 tok/s greedy, 46-49 sampled, thinking 34-41.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        o = json.loads(r.read())
    return time.time() - t, o


def chat(base, model, text, max_tokens, **kw):
    body = {"model": model, "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    return post(base, body)


def bench_decode(base, model, label, n, tokens, runs, **kw):
    tps = []
    chat(base, model, "从 1 数到 40，每个数字单独一行。", 48, **kw)          # warm the expert pool
    for i in range(runs):
        _, o = chat(base, model, f"数到 {n + i}，每个数字单独一行，不要解释。", tokens, **kw)
        tg = (o.get("timings") or {}).get("predicted_per_second")
        if tg:
            tps.append(tg)
    print(f"  decode[{label:<26}] {min(tps):5.1f} - {max(tps):5.1f} tok/s  ({len(tps)} runs)")
    return tps


def bench_ttft(base, model, label, prompt, runs=2):
    ms = []
    for _ in range(runs):
        body = {"model": model, "messages": [{"role": "user", "content": prompt + " 用一句话总结上文主题。"}],
                "max_tokens": 32, "temperature": 0, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        _, o = post(base, body)
        m = (o.get("timings") or {}).get("prompt_ms")
        if m:
            ms.append(m)
    print(f"  ttft[{label:<29}] {min(ms):8.0f} - {max(ms):8.0f} ms (cold->cached, {len(ms)} runs)")


def bench_itl(base, model):
    body = {"model": model, "messages": [{"role": "user", "content": "从 1 数到 400，每个数字单独一行。"}],
            "max_tokens": 420, "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    itls, last = [], None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                c = json.loads(d)
            except ValueError:
                continue
            delta = ((c.get("choices") or [{}])[0].get("delta") or {})
            if delta.get("content"):
                now = time.perf_counter()
                if last is not None:
                    itls.append((now - last) * 1000)
                last = now
    if itls:
        itls.sort()
        p50 = itls[len(itls) // 2]
        p99 = itls[min(len(itls) - 1, int(len(itls) * 0.99))]
        print(f"  itl[streaming p50 / p99        ] {p50:5.1f} / {p99:5.1f} ms  ({len(itls)} tokens)")


def accuracy(base, model):
    ok = True
    # 1) counting: greedy must produce 1..N in order
    _, o = chat(base, model, "从 1 数到 30，每个数字单独一行，不要解释。", 128, temperature=0)
    text = (o["choices"][0]["message"]["content"] or "")
    nums = [int(x) for x in text.replace(" ", "").splitlines() if x.strip().isdigit()][:30]
    if nums == list(range(1, 31)):
        print("  accuracy[counting 1..30]       PASS")
    else:
        print(f"  accuracy[counting 1..30]       FAIL: got {nums[:8]}...")
        ok = False
    # 2) arithmetic: 37*19 = 703, greedy, with room for the thinking (a short
    # max_tokens here would spend itself on the reasoning and cut the answer).
    _, o = chat(base, model, "计算 37 * 19，只输出数字结果。", 512, temperature=0,
                chat_template_kwargs={"enable_thinking": True})
    ans = (o["choices"][0]["message"]["content"] or "").strip()
    if "703" in ans:
        print("  accuracy[37*19=703 (thinking)] PASS")
    else:
        print(f"  accuracy[37*19=703 (thinking)] FAIL: answer={ans[:40]!r}")
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8096")
    ap.add_argument("--model", default="xing4-29b-a4b-iq4xs")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-acc", action="store_true")
    args = ap.parse_args()

    h = urllib.request.urlopen(args.base + "/health", timeout=5)
    print(f"== service: {json.loads(h.read())['model']} ==")
    print(f"== started {time.strftime('%Y-%m-%d %H:%M:%S')} ==")

    if not args.skip_perf:
        print("== performance ==")
        bench_decode(args.base, args.model, "greedy 128tok", 110, 128, 3, temperature=0)
        bench_decode(args.base, args.model, "greedy 512tok", 460, 512, 2, temperature=0)
        bench_decode(args.base, args.model, "sampled t=1.0 128tok", 110, 128, 3,
                     temperature=1.0, top_p=0.95, repetition_penalty=1.05)
        bench_decode(args.base, args.model, "sampled t=1.0 512tok", 460, 512, 2,
                     temperature=1.0, top_p=0.95, repetition_penalty=1.05)
        bench_ttft(args.base, args.model, "short (~20 tok)", "写一段关于大海的短文。编号A。")
        para = "在一个遥远的山谷里有一座古老的灯塔，守护者每天记录天气与风的故事，日复一日，从不间断。"
        bench_ttft(args.base, args.model, "long (~3.9k tok)", para * 150)
        bench_itl(args.base, args.model)

    ok = True
    if not args.skip_acc:
        print("== accuracy ==")
        ok = accuracy(args.base, args.model)

    print("== result:", "PASS" if ok else "FAIL", "==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
