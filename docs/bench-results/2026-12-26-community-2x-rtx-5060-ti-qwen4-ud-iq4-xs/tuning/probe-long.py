#!/usr/bin/env python3
"""HAL-ENGINE-002 GATE4 — focused P-LONG (65K prefill) repeat probe. 3 trials, JSON output."""
import json, time, urllib.request, os
KEY = os.environ["HAL_KEY"]; API = "http://localhost:8080/v1"
FILLER = ("The quarterly infrastructure review covered deployment pipelines, storage tiers, and observability. "
          "Teams reported progress on latency budgets and error rates across services. ")
needle = "The secret project codeword is BLUEFIN-42. Remember it."
reps = 65000 // 35
prompt = needle + "\n" + FILLER * reps + "\n\nQuestion: what is the secret project codeword? Answer with only the codeword."
out = []
for i in range(3):
    body = {"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": [{"role": "user", "content": prompt}], "max_tokens": 64, "temperature": 0}
    req = urllib.request.Request(API + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    ms = (time.time() - t0) * 1000
    t = d.get("timings", {}); u = d.get("usage", {})
    c = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    rec = {"trial": i, "prompt_tokens": u.get("prompt_tokens"), "prompt_s": t.get("prompt_per_second"),
           "decode_s": t.get("predicted_per_second"), "latency_ms": round(ms), "needle_ok": "BLUEFIN-42" in c}
    print(json.dumps(rec), flush=True); out.append(rec)
ps = sorted([r["prompt_s"] for r in out if r["prompt_s"]])
n = len(ps)
med = ps[n // 2] if n % 2 else (ps[n // 2 - 1] + ps[n // 2]) / 2
print(json.dumps({"summary": "P-LONG-REPEAT", "n": n, "median": round(med, 1), "min": round(ps[0], 1), "max": round(ps[-1], 1)}))