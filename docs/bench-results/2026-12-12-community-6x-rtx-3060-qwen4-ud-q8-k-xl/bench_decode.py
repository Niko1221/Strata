import json, time, urllib.request
body = {
    "messages": [{"role": "user", "content": "Write a detailed, 2000-word technical guide to configuring a Pacemaker cluster with SBD fencing on Ubuntu 24.04."}],
    "max_tokens": 2500,
    "cache_prompt": False,
}
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer <removed>"},
)
t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=3600))
dt = time.time() - t0
u = r.get("usage", {})
print("usage:", u)
print("timings:", r.get("timings"))
print("wall-clock tokens/s (incl. prompt):", round(u.get("completion_tokens", 0) / dt, 1))
