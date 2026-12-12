import json, uuid, urllib.request
text = open('/root/bench.txt', errors='ignore').read()[:200000]
body = {
    "messages": [{"role": "user", "content": "Run " + uuid.uuid4().hex + "\n\nSummarize the main errors and warnings in this log:\n\n" + text}],
    "max_tokens": 6000,
    "cache_prompt": False,
}
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer <removed>"},
)
r = json.load(urllib.request.urlopen(req, timeout=3600))
t = r.get("timings", {})
print("cached tokens:", t.get("cache_n"), " prompt tokens:", t.get("prompt_n"), " prefill t/s:", round(t.get("prompt_per_second", 0), 1))
print("gen tokens:", t.get("predicted_n"), " decode t/s:", round(t.get("predicted_per_second", 0), 1))
print("draft accepted:", t.get("draft_n_accepted"), "of", t.get("draft_n"))
print("--- answer (first 800 chars) ---")
print((r["choices"][0]["message"].get("content") or "")[:800])
