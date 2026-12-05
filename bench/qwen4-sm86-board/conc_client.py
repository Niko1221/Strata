#!/usr/bin/env python3
"""Parallel-request client: C simultaneous /v1/chat/completions streams of 512 tokens each (thinking off, ignore_eos),
per-stream first-token time and decode tok/s, and the aggregate (all tokens / wall time from the first request to the last token).
   conc_client.py URL chat C TEMP OUT.json"""
import json, sys, time, threading, http.client, urllib.parse
url, mode, c, temp, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
u = urllib.parse.urlparse(url)
TOPICS = ["the history of the printing press", "how a CPU cache works", "the water cycle", "the rules of chess", "how vaccines train the immune system",
          "the design of a hash table", "the causes of the French Revolution", "how a jet engine works"]
def body(i, reader=False):
    msg = f"Write a long, detailed explanation of {TOPICS[i % len(TOPICS)]}. Use at least 800 words."
    mt = 512
    return {"model": "m", "messages": [{"role": "user", "content": msg}], "max_tokens": mt, "temperature": temp, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": True}
res = {}
def run(i, reader=False):
    b = json.dumps(body(i, reader)).encode()
    h = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    t0 = time.time(); h.request("POST", "/v1/chat/completions", b, {"Content-Type": "application/json"})
    r = h.getresponse(); tf = None; text = []; usage = None; tl = t0; stamps = []
    for raw in r:
        ln = raw.decode(errors="replace").strip()
        if not ln.startswith("data:"): continue
        d = ln[5:].strip()
        if d == "[DONE]": break
        j = json.loads(d)
        if j.get("usage"): usage = j["usage"]
        for ch in j.get("choices", []):
            delta = ch.get("delta", {})
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if tf is None: tf = time.time()
                text.append(piece); tl = time.time(); stamps.append(tl)
    n = (usage or {}).get("completion_tokens"); pt = (usage or {}).get("prompt_tokens")
    res[("reader" if reader else f"w{i}")] = {"t0": t0, "ttft": (tf - t0) if tf else None, "end": tl, "tokens": n, "prompt_tokens": pt,
        "decode_tps": (n - 1) / (tl - tf) if (n and tf and tl > tf) else None, "text": "".join(text), "stamps": stamps}
ths = [threading.Thread(target=run, args=(i,)) for i in range(c)]
for t in ths: t.start()
for t in ths: t.join()
ws = [v for k, v in res.items() if k != "reader"]
t_start = min(v["t0"] for v in ws); t_end = max(v["end"] for v in ws)
agg = sum(v["tokens"] or 0 for v in ws) / (t_end - t_start)
summary = {"mode": mode, "c": c, "temp": temp, "aggregate_tps": agg, "per_stream_tps": sorted(round(v["decode_tps"] or 0, 1) for v in ws),
           "ttft_s": sorted(round(v["ttft"] or -1, 2) for v in ws)}
json.dump({"summary": summary, "streams": res}, open(out, "w"), indent=1)
print(json.dumps(summary))
