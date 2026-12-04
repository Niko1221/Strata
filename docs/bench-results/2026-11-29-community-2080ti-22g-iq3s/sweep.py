# -*- coding: utf-8 -*-
# swift-1.5-iq3_s sweep driver (Strata 0.2.23 / engine 0.1.70)
# Reproduce the A/B benchmark: derive a run-config -> start server.py -> wait /v1
# -> stream-probe bench -> kill tree -> wait for RAM to settle -> append CSV row.
#
# All box-specific paths come from environment (defaults are placeholders).
# Set these before running:
#   STRATA_CONFIG    path to the base JSON config (see ../config/*.example.json)
#   STRATA_SERVER    path to Strata serve/server.py
#   STRATA_ENGINE_PY path to the Python that runs the engine (e.g. .venv Scripts/python)
#   STRATA_ENGINE_LOG path to the live engine log (for arena-state parsing)
#   STRATA_PORT      engine HTTP port (default 8080)
#   SWEEP_OUTDIR     directory for CSV / logs / derived configs
#
# Platform notes (Windows box used for these numbers):
#   * Process tree kill uses `taskkill`; on POSIX we fall back to SIGTERM.
#   * Keep run paths ASCII: a cmd one-liner with a non-ASCII path GBK-garbles.
#   * Start the engine OUTSIDE a sandboxed child process that gets reaped;
#     launch it as a detached/long-lived process and let this driver poll /v1.
import json, os, re, subprocess, sys, time, urllib.request, ctypes, statistics, argparse, csv, signal
from pathlib import Path

# Fixed CSV schema: every row uses these columns (missing left empty). Keeps
# NOT-READY rows and success rows in one aligned table (no DictWriter crash from
# per-row keys, no header drift).
FIELDNAMES = ["variant", "order", "ready_s", "note", "chat", "chat_ttft", "code", "code_ttft",
              "tool", "tool_ttft", "prefill4k", "prefill4k_ttft", "decode_med", "arena",
              "total_s", "free_after", "error"]

HOME = str(Path.home())
def _env(key, default):
    return os.environ.get(key, default)

BASE_CFG    = Path(_env("STRATA_CONFIG",    HOME + "/strata/config/strata-swift-iq3_s.json"))
SERVER      =        _env("STRATA_SERVER",  HOME + "/strata/serve/server.py")
ENGINE_PY   =        _env("STRATA_ENGINE_PY", HOME + "/strata/.venv/bin/python")
ENGINE_LOG  = Path(  _env("STRATA_ENGINE_LOG", HOME + "/strata/terminal/strata-swift.log"))
PORT        =        _env("STRATA_PORT", "8080")
PROJ        = Path(  _env("SWEEP_OUTDIR", ".")).resolve()

PROMPTS = {
  "chat": "用三句话解释什么是 MoE 模型里的专家路由，面向只懂一点的程序员。",
  "code": "写一个 Python 函数，读入一个目录，递归列出所有 .json 文件并返回按修改时间倒序的路径列表；只用标准库。",
  "tool": "下面这段用户请求，请输出一个 JSON 对象，包含字段 intent(枚举: query/create/update/delete)、need_clarification(布尔)。用户：帮我看看昨天的订单有没有没发货的，有的话催一下。",
}
FILLER = ("四月的雨落在青石板上，屋檐下的猫打着盹，远处传来卖花人的吆喝。" * 1)  # ~64 chars/rep

def long_prompt(chars=14000):
    body = ""
    while len(body) < chars:
        body += FILLER
    return body + "\n\n只回答一个词：这段文字里出现了几种动物？"

def free_gb():
    """Free physical RAM (GiB). Windows via GlobalMemoryStatusEx; POSIX via sysctl/free best-effort."""
    if os.name == "nt":
        class EX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        s = EX(); s.dwLength = ctypes.sizeof(EX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return round(s.ullAvailPhys / 1024 ** 3, 2)
    try:  # best-effort POSIX
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024 ** 2, 2)
    except Exception:
        pass
    return -1.0

def http(path, payload=None, timeout=600):
    url = "http://127.0.0.1:%s%s" % (PORT, path)
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def port_in_use():
    """True if something already answers /v1/models (stale engine hogging the port)."""
    try:
        with http("/v1/models", timeout=4):
            return True
    except Exception:
        return False

def wait_ready(limit=900):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            with http("/v1/models", timeout=8) as r:
                j = json.loads(r.read().decode())
                mids = [m.get("id") for m in j.get("data", [])]
                if mids:
                    return mids[0], round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(4)
    return None, round(time.time() - t0, 1)

def stream_probe(mid, messages, max_new=128):
    body = {"model": mid, "messages": messages, "max_tokens": max_new, "temperature": 0, "stream": True}
    t0 = time.time(); first = None; last = t0; n = 0; reasoning = 0; parts = []
    with http("/v1/chat/completions", body, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                j = json.loads(chunk)
            except Exception:
                continue
            ch = (j.get("choices") or [{}])[0].get("delta") or {}
            txt = ch.get("content") or ch.get("reasoning_content") or ""
            if ch.get("content"):
                parts.append(ch["content"])
            if ch.get("reasoning_content"):
                parts.append("<R>" + ch["reasoning_content"])
            now = time.time()
            if txt:
                if first is None:
                    first = now
                last = now
            u = j.get("usage") or {}
            if u.get("completion_tokens"):
                n = u["completion_tokens"]
            if ch.get("reasoning_content"):
                reasoning += len(ch["reasoning_content"])
    ttft = round((first or t0) - t0, 2)
    dec = max(0.001, last - (first or t0))
    # No fabricated token count: if the stream carried no usage we CANNOT infer
    # tok/s (the old (last-first)*60 fallback faked a constant ~60 tok/s and
    # poisoned the data). Mark it n/a so downstream stats drop the sample.
    if n == 0:
        return {"ttft": ttft, "tok_s": None, "tokens": 0, "no_usage": True,
                "reasoning_chars": reasoning, "text": "".join(parts)}
    return {"ttft": ttft, "tok_s": round(n / dec, 2), "tokens": n, "no_usage": False,
            "reasoning_chars": reasoning, "text": "".join(parts)}

def arena_state(path, since_bytes):
    # Slice by BYTE offset (logmark = st_size): the log may contain non-ASCII, so
    # read_text()[byteoffset:] would land mid-character / out of range.
    try:
        txt = Path(path).read_bytes()[since_bytes:].decode("utf-8", "ignore")
    except Exception:
        return "?"
    mlock = re.search(r"expert arena: locked ([\d.]+) MiB.*?(\d+) s", txt, re.I)
    got = ("ARENA OK " + mlock.group(1) + "MiB/" + mlock.group(2) + "s") if mlock else None
    if re.search(r"not enough RAM for the expert arena", txt, re.I):
        got = "ARENA FAIL->resident"
    if got is None and re.search(r"session is up", txt):
        got = "arena? (no fail line)"
    if got is None:
        got = "?"
    m = re.findall(r"RAM budget ([\d.]+) GiB", txt)
    if m:
        got += " | ramcopy " + m[-1] + "GiB"
    mm = re.findall(r"engine (0\.\d+\.\d+)", txt)
    if mm:
        got += " | engine " + mm[-1]
    return got or "?"

def apply_variant(cfg, v):
    args = list(cfg["args"])
    for flag in (v.get("remove") or []):
        while flag in args:
            i = args.index(flag); del args[i:i + 2]
    for flag, val in (v.get("set") or {}).items():
        if val is None:
            continue
        if flag in args:
            args[args.index(flag) + 1] = str(val)
        else:
            args += [flag, str(val)]
    env = dict(cfg.get("env") or {})
    env.update({k: str(vv) for k, vv in (v.get("env") or {}).items()})
    out = dict(cfg); out["args"] = args; out["env"] = env
    return out

def kill(pid):
    """Kill the engine process tree. Windows: taskkill; POSIX: SIGTERM to the group."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/PID", str(pid)], capture_output=True)
        time.sleep(12)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(12)
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True, help="JSON file: list of {name,set,remove,env,note}")
    ap.add_argument("--out", default=str(PROJ / "results.csv"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--settle", type=int, default=180, help="max seconds to wait for RAM to rebound")
    ap.add_argument("--maxnew", type=int, default=128)
    ap.add_argument("--interleave", action="store_true",
                    help="A,B,A,B across sessions (rounds OUTER), per docs/02 methodology; "
                         "writes an `order` column so order effects can be checked afterwards. "
                         "Cost: one cold engine start per sample.")
    a = ap.parse_args()
    MX = a.maxnew
    variants = json.loads(Path(a.variants).read_text(encoding="utf-8"))
    base = json.loads(BASE_CFG.read_text(encoding="utf-8-sig"))
    cfgdir = PROJ / "cfgs"; cfgdir.mkdir(parents=True, exist_ok=True)
    # interleave: rounds outer -> A0,B0,A1,B1,... each in its own fresh engine session.
    # legacy : one session per variant, each running `rounds` samples back-to-back.
    if a.interleave:
        seq = [(ri, v) for ri in range(a.rounds) for v in variants]
        inner = 1
    else:
        seq = [(0, v) for v in variants]
        inner = a.rounds
    newfile = not Path(a.out).exists()
    print("SWEEP start %s interleave=%s variants=%s free_ram=%.2fGiB" % (
        time.strftime("%H:%M:%S"), a.interleave, [v["name"] for v in variants], free_gb()), flush=True)
    for ri, v in seq:
        order = "r%d-%s" % (ri, v["name"])
        t0 = time.time()
        # ---- PREFLIGHT: a stale engine on the port silently poisons the whole row.
        # Symptom of a poisoned run: ready_s ~= 0.0 (you measured the OLD engine).
        if port_in_use():
            print("PREFLIGHT FAIL: port %s already answering /v1/models. "
                  "Kill the stale engine first, then rerun. Refusing to measure the wrong process." % PORT, flush=True)
            sys.exit(3)
        cfg = apply_variant(base, v)
        cp = cfgdir / (v["name"] + ".json")
        cp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        logf = open(PROJ / ("sweep-" + v["name"] + ".server.log"), "w", encoding="utf-8")
        logmark = ENGINE_LOG.stat().st_size if ENGINE_LOG.exists() else 0
        popen_kwargs = dict(stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(BASE_CFG.parent))
        if os.name == "nt":
            popen_kwargs["creationflags"] = 0x00000208  # CREATE_NEW_CONSOLE | DETACHED
        else:
            popen_kwargs["start_new_session"] = True
        row = {"variant": v["name"], "order": order, "ready_s": "", "note": v.get("note", "")}
        p = None
        try:
            p = subprocess.Popen([ENGINE_PY, SERVER, "--engine", "strata", "--config", str(cp), "--port", PORT], **popen_kwargs)
            mid, waited = wait_ready(900)
            row["ready_s"] = waited
            if mid is None:
                row["error"] = "not ready"
                print("VAR %-22s NOT READY after %ss" % (order, waited), flush=True)
            else:
                if waited <= 0.5:  # ready_s ~ 0 -> almost certainly the stale engine
                    row["note"] = (row["note"] + " | WARN ready_s~0, likely stale engine").strip()
                stream_probe(mid, [{"role": "user", "content": PROMPTS["chat"]}], MX)  # warmup, not counted
                core = []
                for pname in list(PROMPTS) + ["prefill4k"]:
                    vals = []
                    pr = None
                    for _ in range(inner):
                        if pname == "prefill4k":
                            pr = stream_probe(mid, [{"role": "user", "content": long_prompt()}], 32)
                        else:
                            pr = stream_probe(mid, [{"role": "user", "content": PROMPTS[pname]}], MX)
                        if pr["tok_s"] is not None:  # drop no_usage samples (never fabricate)
                            vals.append(pr["tok_s"])
                        time.sleep(1)
                    med = round(statistics.median(vals), 2) if vals else None
                    (PROJ / ("out-%s-%s.txt" % (v["name"], pname))).write_text(pr.get("text") or "", encoding="utf-8")
                    row[pname] = med
                    row[pname + "_ttft"] = pr["ttft"] if pr else None
                    if pname in PROMPTS:
                        core.append(med)
                core = [c for c in core if c is not None]
                row["decode_med"] = round(statistics.median(core), 2) if core else None
                row["arena"] = arena_state(ENGINE_LOG, logmark)
                print("VAR %-22s decode %6s  prefill4k %6s  %s  %.0fs  free=%.1fGiB" % (
                    order, row["decode_med"], row["prefill4k"], row["arena"], time.time() - t0, free_gb()), flush=True)
        finally:
            if p is not None:
                kill(p.pid)            # always tear the engine tree down, even on probe exception
            logf.close()
        t1 = time.time()
        while time.time() - t1 < a.settle and free_gb() < 40:
            time.sleep(5)
        row["total_s"] = round(time.time() - t0, 1); row["free_after"] = free_gb()
        with open(a.out, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction="ignore")
            if newfile:
                w.writeheader(); newfile = False
            w.writerow(row)
    print("SWEEP done", flush=True)

if __name__ == "__main__":
    main()
