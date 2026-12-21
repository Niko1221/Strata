#!/usr/bin/env python3
"""One-time layer-split tuner for a Strata serve config (prototype, runs outside the engine).

Starts the service with `auto`, then hill-climbs the layer split by restarting with explicit
`layer_split` values and timing one fixed prefill each.  Restores the config afterwards.
  tune_split.py SERVICE [CONFIG.json PORT] [--layers 40] [--budget 10] [--apply]
"""
import argparse, json, os, random, re, shutil, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("service", help="systemd --user unit of the serve process; its --config and --port are read from ExecStart")
ap.add_argument("config", nargs="?"); ap.add_argument("port", nargs="?", type=int)  # optional overrides
ap.add_argument("--layers", type=int, default=0, help="0 = read block_count from the model file")
ap.add_argument("--budget", type=int, default=10, help="most splits to time (each start ~1 min)")
ap.add_argument("--words", type=int, default=3500, help="prompt size, ~3.4 tokens per word")
ap.add_argument("--min-gain", type=float, default=0.02)
ap.add_argument("--log", default=None, help="engine log; default: the config's \"log\" entry")
ap.add_argument("--model", action="store_true", help="start from the 2 splits a per-layer byte/link model ranks best, then hill-climb from the winner")
ap.add_argument("--grid", type=int, default=0, help="ground truth for 2 cards: time every STEP-th single boundary in --lo..--hi, no search")
ap.add_argument("--lo", type=int, default=10); ap.add_argument("--hi", type=int, default=30)
ap.add_argument("--knobs", default="", help='one card: coordinate descent over serve args, e.g. "--prefill=1024,2048,4096;--kv-resident=8192,16384,32768"')
ap.add_argument("--apply", action="store_true", help="leave the winner in the config (default: restore)")
a = ap.parse_args()
_ex = subprocess.run(["systemctl", "--user", "cat", a.service], capture_output=True, text=True).stdout
if a.config is None: a.config = (re.search(r"--config (\S+)", _ex) or sys.exit("no --config in the unit")).group(1)
if a.port is None: a.port = int((re.search(r"--port (\d+)", _ex) or sys.exit("no --port in the unit")).group(1))

orig = open(a.config).read()
if a.log is None: a.log = os.path.expanduser(json.loads(orig).get("log") or sys.exit("no \"log\" in the config, pass --log"))
def put(split=None, kn=None):
    c = json.loads(orig)
    if split is not None: c["layer_split"] = split
    for f, v in (kn or {}).items():
        ar = c["args"]
        if f in ar: ar[ar.index(f) + 1] = str(v)
        else: ar += [f, str(v)]
    json.dump(c, open(a.config, "w"), indent=1)

def up():
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2); return True
        except Exception: time.sleep(2)
    return False

def prefill(seed):
    random.seed(seed)
    w = ["".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(random.randint(3, 9))) for _ in range(a.words)]
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": " ".join(w) + "\nSay ok."}],
                       "max_tokens": 4, "temperature": 0}).encode()
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=900))
    return d["usage"]["prompt_tokens"] / (time.time() - t)

caches = {}     # split -> logged expert-cache GiB per stage, one entry per start
def timed(split, kn=None):
    """tok/s of the faster of two fresh prefills, and the split the engine really ran"""
    n = sum(1 for _ in open(a.log, errors="ignore"))
    put(None if kn is not None else split, kn)
    subprocess.run(["systemctl", "--user", "restart", a.service], check=True)
    if not up(): return None, None
    try:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(
            {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode(), {"Content-Type": "application/json"}), timeout=900)  # --lazy: request 1 is the cold load, not a sample
        best = max(prefill(11), prefill(12))
    except Exception as e:
        print(f"  start failed: {e}", flush=True); return None, None   # --lazy: the engine loads and picks its split on the first request
    k = None; seg = list(open(a.log, errors="ignore"))[n:]
    for l in seg:
        m = re.search(r"layer split auto: K=([\d,]+)", l) or re.search(r"layers 0-(\d+) \(CUDA0\)", l)
        if m and ("K=" in l or split != "auto"): k = m.group(1) if "K=" in l else k
    txt = "".join(seg)
    c0 = re.findall(r"expert cache \d+ slots, ([\d.]+) GiB of VRAM", txt)[-1:]
    cn = re.findall(r"CUDA\d runs layers [\d-]+, expert cache \d+ slots \(([\d.]+) GiB", txt)[-(len(c0) and 9):]
    if split != "auto": k = split
    caches[tuple(int(x) for x in (k or "0").split(","))] = [float(x) for x in c0 + cn]
    return best, k

def neighbours(k):
    n = len(k); out = []
    def ok(v): return all(3 <= v[0] for _ in [0]) and all(v[i + 1] - v[i] >= 3 for i in range(n - 1)) and v[-1] <= a.layers - 3
    for d in (1, -1):                       # all boundaries together first, then the last one, then the rest
        out.append([x + d for x in k])
    for i in reversed(range(n)):
        for d in (1, -1):
            v = list(k); v[i] += d; out.append(v)
    return [v for v in out if ok(v)]

ATTN_EVERY = 4
def expert_gib():
    """per-layer expert GiB straight from the model file(s) named in the config (gguf_layers.py)"""
    import glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gguf_layers
    cfg = json.loads(orig); args = cfg.get("args", [])
    files = [x for x in args if isinstance(x, str) and x.endswith(".gguf")]
    files = list(dict.fromkeys(files))
    if not files: sys.exit("no .gguf in the config args; cannot size the layers")
    tot = {}
    global ATTN_EVERY
    for p in files:
        for l, (e, _) in gguf_layers.layers(p).items(): tot[l] = tot.get(l, 0) + e
        m = gguf_layers.layers.meta
        a.layers = a.layers or next((v for k, v in m.items() if k.endswith(".block_count")), 0)
        ATTN_EVERY = next((v for k, v in m.items() if k.endswith("full_attention_interval")), ATTN_EVERY)
    return [tot.get(l, 0) / 2**30 for l in range(a.layers)]
def opt_arg(name, default):
    args = json.loads(orig).get("args", [])
    return int(args[args.index(name) + 1]) if name in args else default
# defaults for the cache room one layer costs (GiB): dense + (1 + slots) x per-slot KV window; measured on 3x2080 Ti, kv 16384, 5 slots
KV, B = opt_arg("--kv-resident", 16384), opt_arg("--parallel", opt_arg("--batch", 5))
R_COST, A_COST = 0.079, 0.07 + (1 + B) * 2.7e-6 * KV
def stg(v): b = [0, *v, a.layers]; return [(b[i], b[i + 1]) for i in range(len(b) - 1)]
def mix(s, e): att = sum(1 for l in range(s, e) if l % ATTN_EVERY == 3); return e - s - att, att
def calibrate():
    """least squares over every start so far: cache_i = T_i - R*rec - A*att.  Returns (T, R, A, rms) or None with < 2 starts."""
    rows, y = [], []
    for k, c in caches.items():
        if len(c) != len(k) + 1: continue
        for i, (s, e) in enumerate(stg(k)):
            r_, a_ = mix(s, e); x = [0.0] * (len(k) + 3); x[i] = 1; x[-2] = -r_; x[-1] = -a_; rows.append(x); y.append(c[i])
    n = len(rows[0]) if rows else 0
    if len(caches) < 2 or len(rows) < n: return None
    M = [[sum(r[i] * r[j] for r in rows) + (1e-9 if i == j else 0) for j in range(n)] + [sum(r[i] * v for r, v in zip(rows, y))] for i in range(n)]
    for i in range(n):                                   # Gauss-Jordan
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]
        for j in range(n):
            if j != i: f = M[j][i] / M[i][i]; M[j] = [u - f * v for u, v in zip(M[j], M[i])]
    sol = [M[i][n] / M[i][i] for i in range(n)]
    rms = (sum((sum(p * q for p, q in zip(r, sol)) - v) ** 2 for r, v in zip(rows, y)) / len(rows)) ** .5
    return sol[:-2], sol[-2], sol[-1], rms
def shortlist(k, n=3):
    """rank splits by max-stage miss time = (stage expert GiB - cache room) / link; costs calibrated on the starts so far"""
    EG = EGL
    txt = "".join(list(open(a.log, errors="ignore"))[-600:])
    link = [float(x) for x in re.findall(r"CUDA\d PCIe probe ([\d.]+) GB/s", txt)[-len(k):]]
    if len(link) == len(k): link = [link[0]] + link
    cal = calibrate(); R, A = R_COST, A_COST
    if cal and cal[3] < 0.1 and 0 < cal[1] < cal[2]: T, R, A, rms = cal; print(f"  model fit: recurrent {R:.3f} / attention {A:.3f} GiB per layer, rms {rms:.3f} GiB", flush=True)
    else:
        c = caches.get(tuple(k), [])
        if len(c) != len(k) + 1: return []
        T = [x + R * mix(s, e)[0] + A * mix(s, e)[1] for x, (s, e) in zip(c, stg(k))]
        if cal: print(f"  fit rms {cal[3]:.2f} GiB too high, using defaults", flush=True)
    if len(link) != len(k) + 1: return []
    out = []
    import itertools
    for v in itertools.combinations(range(3, a.layers - 2), len(k)):
        if any(v[i + 1] - v[i] < 3 for i in range(len(k) - 1)) or tuple(v) in seen: continue
        ms = []
        for i, (s, e) in enumerate(stg(v)):
            r_, a_ = mix(s, e); ms.append(max(0, sum(EG[s:e]) - (T[i] - R * r_ - A * a_ - 1.11)) / link[i])
        out.append((max(ms), v))
    out.sort(); return [v for _, v in out[:n]]

final = knob_win = None
EGL = expert_gib()          # also sets --layers and the attention period from the model file
seen, log = {}, []
try:
    t0 = time.time()
    if a.knobs:                                   # one card: no split, tune serve args by coordinate descent
        spec = [(x.split("=")[0], x.split("=")[1].split(",")) for x in a.knobs.split(";")]
        cfg = json.loads(orig)["args"]; cur = {f: (cfg[cfg.index(f) + 1] if f in cfg else vs[0]) for f, vs in spec}
        s, _ = timed(None, dict(cur)); best_s = s; print(f"start {cur}: {s:.0f} tok/s", flush=True); n0 = s
        for f, vs in spec:
            for v in vs:
                if v == cur[f]: continue
                c2 = dict(cur); c2[f] = v; s, _ = timed(None, c2)
                print(f"{f}={v}: {s:.0f} tok/s" if s else f"{f}={v}: failed", flush=True)
                if s and s > best_s * (1 + a.min_gain): best_s, cur = s, c2
        print(f"best {cur}: {best_s:.0f} tok/s vs start {n0:.0f} ({time.time() - t0:.0f} s)")
        knob_win = cur; sys.exit(0)
    if a.grid:
        for b in range(a.lo, a.hi + 1, a.grid):
            s, _ = timed(str(b)); print(f"{b}: {s:.0f} tok/s" if s else f"{b}: failed", flush=True)
            if s: seen[(b,)] = s
        w = max(seen, key=seen.get); print(f"grid best {w[0]}: {seen[w]:.0f} tok/s ({time.time() - t0:.0f} s)"); sys.exit(0)
    s, k = timed("auto")
    if s is None or k is None: sys.exit("auto start failed or no split found in the log")
    cur = [int(x) for x in k.split(",")]; seen[tuple(cur)] = s; best_s = s
    print(f"auto -> {k}: {s:.0f} tok/s", flush=True)
    if a.model:
        for _ in range(3):
            pick = shortlist(cur)
            if not pick: break
            v = pick[0]; r, _ = timed(",".join(map(str, v)))
            seen[tuple(v)] = r or 0.0
            if r: print(f"model pick {','.join(map(str, v))}: {r:.0f} tok/s", flush=True)
        if seen: cur = list(max(seen, key=seen.get)); best_s = seen[tuple(cur)]
    improved = True
    while improved and len(seen) < a.budget:
        improved = False
        for v in neighbours(cur):
            if tuple(v) in seen: continue
            if len(seen) >= a.budget: break
            s, _ = timed(",".join(map(str, v)))
            if s is None: seen[tuple(v)] = 0.0; continue
            seen[tuple(v)] = s
            print(f"{','.join(map(str, v))}: {s:.0f} tok/s", flush=True)
            if s > best_s * (1 + a.min_gain):
                cur, best_s, improved = v, s, True; break    # first clear gain: move there, search around it
    win = max(seen, key=seen.get)
    print(f"best {','.join(map(str, win))}: {seen[win]:.0f} tok/s vs auto {seen[tuple(int(x) for x in k.split(','))]:.0f} "
          f"({len(seen)} splits, {time.time() - t0:.0f} s)")
    out = os.path.expanduser("~/.local/state/strata/split-tuned"); os.makedirs(out, exist_ok=True)
    json.dump({",".join(map(str, s)): v for s, v in seen.items()}, open(f"{out}/{a.service}.json", "w"), indent=1)
    final = ",".join(map(str, win))
finally:
    if a.apply and final:
        put(final)
    elif a.apply and knob_win:
        put(None, knob_win)
    else:
        open(a.config, "w").write(orig)
    subprocess.run(["systemctl", "--user", "restart", a.service])
