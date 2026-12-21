#!/usr/bin/env python3
"""Stock (auto split) vs tuned split, interleaved, fresh engine per run.
  ab_bench.py SERVICE TUNED_SPLIT [--repeats 5]   -> JSON lines in ab_results.jsonl, summary at the end"""
import argparse, hashlib, json, random, re, statistics as st, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("service"); ap.add_argument("tuned"); ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--fixed", action="store_true"); ap.add_argument("--sizes", default="3500,9000,29000"); ap.add_argument("--out", default="ab_results.jsonl")
a = ap.parse_args()
ex = subprocess.run(["systemctl", "--user", "cat", a.service], capture_output=True, text=True).stdout
cfg = re.search(r"--config (\S+)", ex).group(1); port = int(re.search(r"--port (\d+)", ex).group(1))
orig = open(cfg).read(); U = f"http://127.0.0.1:{port}"
def post(msgs, mt):
    body = json.dumps({"model": "x", "messages": msgs, "max_tokens": mt, "temperature": 0}).encode()
    t = time.time(); d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=1800))
    return d, time.time() - t
def txt(d):
    m = d["choices"][0]["message"]; return (m.get("content") or "") + "|" + (m.get("reasoning_content") or m.get("reasoning") or "")
def prompt(words, seed):
    random.seed(7 if a.fixed else seed); return " ".join("".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(random.randint(3, 9))) for _ in range(words)) + "\nSay ok."
def up():
    for _ in range(150):
        try: urllib.request.urlopen(U + "/v1/models", timeout=2); return True
        except Exception: time.sleep(2)
    return False
def run(arm, rep):
    c = json.loads(orig); c["layer_split"] = "auto" if arm == "auto" else a.tuned; json.dump(c, open(cfg, "w"), indent=1)
    subprocess.run(["systemctl", "--user", "restart", a.service], check=True); assert up(), "no start"
    post([{"role": "user", "content": "hi"}], 1)                      # cold load
    r = {"arm": arm, "rep": rep}
    for w in map(int, a.sizes.split(",")):
        m = [{"role": "user", "content": prompt(w, 100 + rep * 7 + w % 13)}]
        d, dt = post(m, 1); r[f"pf_{w}"] = round(d["usage"]["prompt_tokens"] / dt)
        d2, _ = post(m, 48); r[f"h_{w}"] = hashlib.sha1(txt(d2).encode()).hexdigest()[:10]
    d, dt = post([{"role": "user", "content": "Write a long story about a lighthouse keeper."}], 300)
    r["decode"] = round(d["usage"]["completion_tokens"] / dt, 1); r["dec_hash"] = hashlib.sha1(txt(d).encode()).hexdigest()[:10]
    print(json.dumps(r), flush=True); open(a.out, "a").write(json.dumps(r) + "\n"); return r
res = []
try:
    for rep in range(a.repeats):
        for arm in (("auto", "tuned") if rep % 2 == 0 else ("tuned", "auto")): res.append(run(arm, rep))
finally:
    open(cfg, "w").write(orig); subprocess.run(["systemctl", "--user", "restart", a.service])
for k in [k for k in res[0] if k.startswith("pf_") or k == "decode"]:
    m = {arm: st.median(r[k] for r in res if r["arm"] == arm) for arm in ("auto", "tuned")}
    print(f"{k}: auto {m['auto']} tuned {m['tuned']} ({(m['tuned']/m['auto']-1)*100:+.1f}%)")
for k in [k for k in res[0] if k.startswith("h_") or k == "dec_hash"]:
    print(f"{k}: same output in all runs: {len({r[k] for r in res}) == 1}  (auto {len({r[k] for r in res if r['arm']=='auto'})} distinct, tuned {len({r[k] for r in res if r['arm']=='tuned'})} distinct)")
