"""Send every task to one OpenAI-compatible server, append answers to OUT (resumable).
usage: run.py TASKS OUT URL KEY_ENV [--limit-per-suite N]"""
import json, os, sys, time, pathlib, requests

tasks_p, out_p, url, key_env = sys.argv[1:5]
limit = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[5] == "--limit-per-suite" else None
key = os.environ[key_env]
out = pathlib.Path(out_p)
done = {json.loads(l)["id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
tasks = [json.loads(l) for l in open(tasks_p, encoding="utf-8")]
if limit:
    seen = {}
    tasks = [t for t in tasks if seen.setdefault(t["suite"], []).append(1) or len(seen[t["suite"]]) <= limit]

for i, t in enumerate(tasks):
    if t["id"] in done:
        continue
    body = {"model": os.environ.get("BENCH_MODEL", "strata"), "messages": [{"role": "user", "content": t["prompt"]}],
            "temperature": 0, "max_tokens": 16384}
    t0 = time.time()
    for attempt in range(3):
        try:
            r = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {key}"}, timeout=1800)
            r.raise_for_status()
            j = r.json()
            break
        except Exception as e:  # server restart, timeout: retry, then record the error
            err = repr(e)
            time.sleep(20)
    else:
        j = {"error": err}
    dt = time.time() - t0
    msg = (j.get("choices") or [{}])[0].get("message", {}) if "choices" in j else {}
    rec = {"id": t["id"], "suite": t["suite"], "content": msg.get("content") or "",
           "reasoning_len": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
           "finish": (j.get("choices") or [{}])[0].get("finish_reason") if "choices" in j else None,
           "usage": j.get("usage"), "seconds": round(dt, 1), "error": j.get("error")}
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{i+1}/{len(tasks)}] {t['id']} {dt:.0f}s finish={rec['finish']} "
          f"out={(rec['usage'] or {}).get('completion_tokens')}", flush=True)
