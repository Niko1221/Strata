"""Decode speed of a running Ling serve (the app's instance or a plain `serve/server.py` start of the same run config): a warm-up, then five greedy requests of 256 tokens, with the wall-clock
tokens per second, the engine's own decode_tok_s of each request (/metrics engine.ling32.last_request), the PCIe link generation and width read while a request runs, and the engine's
placement line.  Used by ling32-real-run.py (the host's instance) and ling32-direct-bench.py (serve started from the saved run config, the way `strata launch` starts it)."""
import json
import subprocess
import threading
import time
import urllib.request

PROMPTS = [
    "Write a long story about a lighthouse keeper who finds a message in a bottle. Keep going until you are stopped.",
    "Explain in detail how a bicycle gearbox works, with examples. Keep going until you are stopped.",
    "Describe a walk through a medieval market town, with many small details. Keep going until you are stopped.",
    "Write a detailed guide to growing tomatoes on a balcony. Keep going until you are stopped.",
    "Tell the history of the printing press in many paragraphs. Keep going until you are stopped.",
]


def pcie():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,clocks.sm,power.draw", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out
    except Exception as e:                                   # noqa: BLE001
        return f"n/a ({type(e).__name__})"


def bench(port, key, label, check=print, tokens=256, runs=5, name="ling-3.2-air-sq-96"):
    def ask(prompt, n):
        body = {"model": name, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": n}
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
        t = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.load(r)
        return out, time.time() - t

    def metrics():
        headers = {"Authorization": "Bearer " + key} if key else {}
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/metrics", headers=headers), timeout=30) as r:
            return json.load(r)

    print(f"BENCH[{label}] pcie idle: {pcie()}", flush=True)
    out, dt = ask("Say hello.", 32)
    print(f"BENCH[{label}] warm-up {dt:.1f}s completion={out['usage']['completion_tokens']}", flush=True)
    rows = []
    for i, prompt in enumerate(PROMPTS[:runs]):
        seen = {}

        def probe():
            time.sleep(min(6.0, 1.0 + i))
            seen["pcie"] = pcie()
        th = threading.Thread(target=probe, daemon=True)
        th.start()
        out, dt = ask(prompt, tokens)
        th.join(timeout=1)
        n = out["usage"]["completion_tokens"]
        m = (metrics().get("engine") or {}).get("ling32") or {}
        last = m.get("last_request") or {}
        mtp = m.get("mtp") or {}
        row = {"run": i + 1, "tokens": n, "wall_s": round(dt, 2), "wall_tok_s": round(n / dt, 1), "engine_decode_tok_s": last.get("decode_tok_s"), "engine_prefill_tok_s": last.get("prefill_tok_s"),
               "h2d_mb_per_tok": last.get("h2d_mb_per_tok"), "hit_rate": last.get("expert_hit_rate"), "spec_accept": last.get("spec_accept"), "tok_per_verify": last.get("tokens_per_verify"),
               "pcie_under_load": seen.get("pcie"), "spec": m.get("spec"), "mtp_on": mtp.get("on")}
        rows.append(row)
        print(f"BENCH[{label}] {json.dumps(row)}", flush=True)
    steady = [r["engine_decode_tok_s"] for r in rows[1:] if r["engine_decode_tok_s"]]
    print(f"BENCH[{label}] SUMMARY engine decode tok/s runs 2-5: {steady}  wall tok/s: {[r['wall_tok_s'] for r in rows]}", flush=True)
    m = (metrics().get("engine") or {}).get("ling32") or {}
    print(f"BENCH[{label}] LAYOUT {json.dumps({k: m.get(k) for k in ('tier', 'experts', 'lookahead_k', 'prefetch', 'spec', 'mtp')})}", flush=True)
    return rows
