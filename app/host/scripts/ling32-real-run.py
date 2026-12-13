"""GUI-LING: the app host (packaged mode, Control, pinned sandbox) with the REAL Ling-3.2-Air engine and model, on a rented Linux NVIDIA box.

usage: python ling32-real-run.py <worktree> <sandbox-dir> <node-bin-dir> <engine-package-dir> <link-file> [<link-file> ...]
The link files (name<TAB>url, or one bare url per file) are read here and written ONLY into the box's own copy of terminal/data/ling32-sources.json (the shipped source list the installer
reads); no link is printed or logged; the sources file is removed at the end.  The engine package folder is copied to <components>/shapes/ling32/engine/<folder>.
Drives, through the host's API: catalog row, plan, install with the download (cancelled once part-way and started again: resume), install done, Load, chat ("two plus two"), a picture,
MTP stats, MTP off / on, unload.  Prints a PASS/FAIL line per step.
"""
import base64
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WT, SB, NODE, PKG = (Path(a).resolve() for a in sys.argv[1:5])
LINKS = [Path(a) for a in sys.argv[5:]]
TERMINAL = WT / "terminal"
HOST = WT / "app" / "host"
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:400] if detail != "" else ""), flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


for sub in ("home", "host", "data", "comp", "Models", "xdg-config", "xdg-data", "Workspace", "Documents", "dist", "tmp", "install"):
    (SB / sub).mkdir(parents=True, exist_ok=True)
comp = SB / "comp"
shape_dir = comp / "shapes" / "ling32" / "engine" / PKG.name
if not shape_dir.exists():
    shape_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(PKG, shape_dir, symlinks=True)

# the sources file of the box's own copy of the tree: name -> url, from the link files (nothing printed)
files = {}
for lf in LINKS:
    for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.search(r"https?://\S+", line)
        if not m:
            continue
        name = line.split("\t")[0].strip() if "\t" in line and not line.startswith("http") else m.group(0).split("?")[0].rsplit("/", 1)[-1]
        files[name] = m.group(0)
sources_file = TERMINAL / "data" / "ling32-sources.json"
sources_backup = sources_file.read_text(encoding="utf-8")
sources_file.write_text(json.dumps({"note": "box copy", "sources": [{"kind": "http", "base": "", "files": files}]}), encoding="utf-8")
print("source files named:", sorted(files), flush=True)

IS_WIN = os.name == "nt"
control = SB / "control"
if IS_WIN:
    # the Control the desktop shell bundles: python\\python.exe (a venv launcher of this Python, with the packages of this Python on its path), strata.py and strata_control: a copy of this tree's terminal folder
    if not control.exists():
        shutil.copytree(TERMINAL, control, ignore=shutil.ignore_patterns("__pycache__", "tests", "*.pyc"))
    venv = control / "python"
    if not (venv / "python.exe").exists():
        subprocess.run([sys.executable, "-m", "venv", "--copies", "--system-site-packages", str(venv)], check=True)
        shutil.copy2(venv / "Scripts" / "python.exe", venv / "python.exe")
else:
    (control / "python" / "bin").mkdir(parents=True, exist_ok=True)
    for item in TERMINAL.iterdir():
        if item.name not in ("__pycache__", "tests") and not (control / item.name).exists():
            os.symlink(item, control / item.name)
    wrapper = control / "python" / "bin" / "python3"
    wrapper.write_text("#!/bin/sh\nexec \"" + sys.executable + "\" \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
EXPECT_BACKEND = os.environ.get("LING32_BACKEND", "cuda")      # cuda | hip | metal: what the catalog row must say on this machine
PICTURES = os.environ.get("LING32_NO_VISION") != "1"       # the Mac engine reads no pictures yet: no picture file, no picture check
VISION_WORD = "yes" if PICTURES else "no"
OWN_DIR = os.environ.get("LING32_OWN_DIR")          # the model files stay where they are (a read-only folder): the install adopts them, nothing is copied or downloaded
if os.environ.get("LING32_SIDECAR"):             # the MTP sidecar lives in another read-only folder: a copy goes into the sandbox data folder, where setup looks for it
    side_dir = SB / "data" / "models" / "ling-3.2-air"
    side_dir.mkdir(parents=True, exist_ok=True)
    if not (side_dir / "Ling-3.2-Air-MTP.strata").exists():
        shutil.copy2(os.environ["LING32_SIDECAR"], side_dir / "Ling-3.2-Air-MTP.strata")

port = free_port()
env = dict(os.environ)
env.update({"HOME": str(SB / "home"), "USERPROFILE": str(SB / "home"), "STRATA_HOME": str(SB / "host"), "STRATA_INSTALL_DIR": str(SB / "install"), "STRATA_DATA_DIR": str(SB / "data"),
            "STRATA_COMPONENTS_DIR": str(comp), "STRATA_MODELS_DIR": str(SB / "Models"), "STRATA_SETTINGS_FILE": str(SB / "app-settings.json"), "STRATA_SANDBOX": "1",
            "XDG_CONFIG_HOME": str(SB / "xdg-config"), "XDG_DATA_HOME": str(SB / "xdg-data"), "TMPDIR": str(SB / "tmp"), "TEMP": str(SB / "tmp"), "TMP": str(SB / "tmp"),
            "STRATA_WORKSPACE": str(SB / "Workspace"), "STRATA_DOCUMENTS_DIR": str(SB / "Documents"), "STRATA_PACKAGED": "1", "STRATA_REAL_ENGINE": "1", "STRATA_NO_ACQUIRE": "1",
            "STRATA_CONTROL_DIR": str(control), "STRATA_BIND": "127.0.0.1", "STRATA_DIST": str(SB / "dist"), "PYTHONPATH": str(TERMINAL), "PYTHONUNBUFFERED": "1",
            "STRATA_PORT": str(port), "PATH": str(NODE) + os.pathsep + env.get("PATH", "")})
# the engine package was copied in by hand (the feed has no Ling engine yet): a feed that cannot be read lets the installed engine run (shape_engine.ensure); a readable feed without the shape answers "none for this PC"
(SB / "no-feed").mkdir(exist_ok=True)
env["STRATA_UPDATE_FEED"] = str(SB / "no-feed" / "missing.json")
if os.environ.get("LING32_SHOW") == "1":
    env["STRATA_LING32_SHOW"] = "1"
else:
    env.pop("STRATA_LING32_SHOW", None)                 # the catalog shows Ling because a source is configured, as it will at the release
(SB / "dist" / "index.html").write_text("<!doctype html><title>Strata</title>", encoding="utf-8")
log = open(SB / "host.log", "w")
host = subprocess.Popen([str(NODE / ("node.exe" if os.name == "nt" else "node")), "server/index.mjs"], cwd=str(HOST), env=env, stdout=log, stderr=subprocess.STDOUT)
BASE = f"http://127.0.0.1:{port}"
TOKEN = None


def call(method, path, body=None, timeout=300):
    global TOKEN
    if TOKEN is None:
        with urllib.request.urlopen(BASE + "/", timeout=30) as r:
            m = re.search(r'name="strata-token" content="([^"]+)"', r.read().decode())
            TOKEN = m.group(1) if m else ""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json", "Origin": BASE, "Host": f"127.0.0.1:{port}", "x-strata-token": TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:600]


def native_state():
    st, n = call("GET", "/api/native")
    return n


def job_of(jid):
    n = native_state()
    return next((x for x in n["jobs"] if x["id"] == jid), None), n


def progress_line(j):
    inst = ((j or {}).get("result") or {}).get("install") or {}
    parts = inst.get("parts") or []
    dl = inst.get("download") or {}
    return f"{(j or {}).get('state')} | {str((j or {}).get('summary'))[:90]} | step={str(inst.get('step'))[:50]} | dl={json.dumps(dl)[:160]} | parts={json.dumps(parts)[:200]}"


def disk_gb(path):
    total = 0
    for p in Path(path).rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total / 1e9


MODELS = SB / "Models" / "models" / "ling-3.2-air"          # the app's models folder (STRATA_MODELS_DIR)
rc = 1
try:
    native = None
    for _ in range(90):
        try:
            native = native_state()
            if native.get("catalog") and native.get("installed") is not None:
                break
        except Exception:
            pass
        time.sleep(2)
    check("host up, catalog read", bool(native and native.get("catalog")))
    fams = {f["family"]: f for f in native["catalog"]["families"]}
    ling = fams.get("ling-3.2-air")
    check("Ling group in the catalog (a source is configured)", ling is not None, list(fams))
    size = ling["sizes"][0]
    row = size.get("ling32") or {}
    print("ROW", json.dumps({k: row.get(k) for k in ("tier", "placement", "mode", "backend", "engine_exists", "notes", "mtp_default", "feasible")}), flush=True)
    check(f"row: {EXPECT_BACKEND} backend, engine exists, feasible", row.get("backend") == EXPECT_BACKEND and row.get("engine_exists") is True and row.get("feasible") is True, row.get("backend"))
    hw = native.get("hardware") or {}
    print("HW", json.dumps({"ram_gb": hw.get("ram_gb"), "gpus": [(g.get("name"), g.get("vram_gb")) for g in hw.get("gpus", [])], "disk_free_gb": hw.get("disk_free_gb")}), flush=True)
    eng = (native.get("engine") or {})
    print("ENGINE", json.dumps({k: eng.get(k) for k in ("usable", "notice")}), "shapes", json.dumps(eng.get("shapes")), flush=True)

    args = {"family": "ling-3.2-air", "model": size["model"], "context": 131072, "vision": VISION_WORD, "loadAfter": False, "multiple": False, **({"gguf_dir": OWN_DIR} if OWN_DIR else {}), **({"mtp": os.environ["LING32_MTP"]} if os.environ.get("LING32_MTP") else {})}
    st, planned = call("POST", "/api/native/plan", args)
    check("plan (disk, sizes)", st == 200 and isinstance(planned, dict) and not (planned.get("plan") or {}).get("disk_short"), json.dumps(planned)[:300])

    # install: start, let the download run a little, cancel, start again (resume), then let it finish
    t0 = time.time()
    st, job = call("POST", "/api/native/operations", {"kind": "install", "args": args})
    check("install started", st in (200, 202), (st, str(job)[:200]))
    jid = job["id"]
    cancelled = bool(OWN_DIR) or (MODELS / "Ling-3.2-Air-SQ-96.strata.done").exists()          # the model is here already (a second pass): nothing to cancel
    last = ""
    while True:
        j, n = job_of(jid)
        line = progress_line(j)
        if line != last and int(time.time() - t0) % 15 == 0:
            print(f"  [{int(time.time()-t0)}s] {line}", flush=True)
            last = line
        part_gb = disk_gb(MODELS) if MODELS.exists() else 0
        if not cancelled and part_gb > 3.0:
            print(f"  cancel at {part_gb:.1f} GB on disk ({int(time.time()-t0)}s)", flush=True)
            st, out = call("POST", f"/api/native/operations/{jid}/cancel", {})
            check("cancel the download part-way", st == 200, (st, str(out)[:120]))
            cancelled = True
            for _ in range(60):
                j, n = job_of(jid)
                if j and j["state"] != "running":
                    break
                time.sleep(1)
            check("job stopped after cancel", j and j["state"] in ("cancelled", "error", "done"), (j or {}).get("state"))
            held = disk_gb(MODELS)
            print(f"  kept on disk after cancel: {held:.1f} GB", flush=True)
            check("the part that was downloaded is kept", held > 2.5, f"{held:.1f} GB")
            t1 = time.time()
            st, job = call("POST", "/api/native/operations", {"kind": "install", "args": args})
            check("install started again (resume)", st in (200, 202), (st, str(job)[:200]))
            jid = job["id"]
            time.sleep(20)
            grown = disk_gb(MODELS)
            check("resume continued from the kept part (disk did not drop)", grown >= held - 0.5, f"{held:.1f} -> {grown:.1f} GB")
            continue
        if j and j["state"] != "running":
            break
        if time.time() - t0 > 3600:
            break
        time.sleep(3)
    j, n = job_of(jid)
    print("INSTALL job:", json.dumps({k: (j or {}).get(k) for k in ("state", "error", "summary")})[:400], f"total {int(time.time()-t0)}s", flush=True)
    check("install job done", bool(j) and j["state"] == "done", json.dumps({k: (j or {}).get(k) for k in ("state", "error")}))
    names = sorted(p.name for p in MODELS.glob("*")) if MODELS.exists() else []
    print("FILES", names, flush=True)
    check("the three files are in the models folder, no .part left", bool(OWN_DIR) or {"Ling-3.2-Air-SQ-96.strata", "Ling-3.2-Air-Vision.strata", "Ling-3.2-Air-MTP.strata"} <= set(names) and not any(x.endswith(".part") for x in names), names)
    n = native_state()
    inst = next((m for m in (n.get("installed") or {}).get("models", []) if m.get("model") == "ling-3.2-air-sq-96"), None)
    check("installed row: ready, context 131072, pictures yes, draft layer on", bool(inst) and inst.get("ready") and inst.get("context") == 131072 and (inst.get("images") == "yes" or not PICTURES) and inst.get("draftLayer") is True,
          json.dumps({k: (inst or {}).get(k) for k in ("ready", "context", "images", "draftLayer", "missing")}))
    cfg_path = next((SB / "install").glob("strata-ling-3.2-air-sq-96.json"), None)
    if cfg_path:
        cfg = json.loads(cfg_path.read_text())
        print("RUNCONFIG", json.dumps({k: cfg.get(k) for k in ("arch", "thinking", "drafting", "backend")}), "args", [a if not str(a).startswith("/") else Path(a).name for a in cfg.get("args", [])], flush=True)

    # Load
    t0 = time.time()
    st, job = call("POST", "/api/native/operations", {"kind": "load", "args": {"model": "ling-3.2-air-sq-96", "vision": VISION_WORD, "multiple": False}})
    jid = job["id"]
    j = None
    while time.time() - t0 < 2400:
        j, n = job_of(jid)
        if j and j["state"] != "running":
            break
        time.sleep(5)
    print(f"LOAD {int(time.time()-t0)}s", json.dumps({k: (j or {}).get(k) for k in ("state", "error", "summary")})[:400], flush=True)
    check("load job done", bool(j) and j["state"] == "done", json.dumps({k: (j or {}).get(k) for k in ("state", "error")}))
    i = (n or native_state())["instances"][0] if (n or native_state())["instances"] else {}
    check("instance ready: ling32, context 131072, pictures", i.get("status") == "ready" and i.get("arch") == "ling32" and i.get("context") == 131072 and (i.get("vision") is True or not PICTURES), json.dumps({k: i.get(k) for k in ("status", "arch", "context", "vision", "parallel")}))
    key, iport = None, None
    for f in list((SB / "data").rglob("native-instances/*.json")) + list((SB / "host").rglob("native-instances/*.json")):
        try:
            d = json.load(open(f))
            if d.get("api_key"):
                key, iport = d["api_key"], d.get("port")
        except Exception:
            pass

    def ask(messages, **extra):
        body = {"model": "ling-3.2-air-sq-96", "messages": messages, "temperature": 0, "max_tokens": extra.pop("max_tokens", 48), **extra}
        req = urllib.request.Request(f"http://127.0.0.1:{iport}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        t = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.load(r)
        return out, time.time() - t

    def metrics():
        req = urllib.request.Request(f"http://127.0.0.1:{iport}/metrics", headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)

    if key:
        out, dt = ask([{"role": "user", "content": "What is two plus two? Answer with one word."}])
        text = out["choices"][0]["message"]["content"]
        print(f"CHAT {dt:.1f}s {text!r} usage={out.get('usage')}", flush=True)
        check("chat: two plus two", "four" in text.lower() or "4" in text, text)
        check("thinking is off by default (no reasoning in the answer)", not out["choices"][0]["message"].get("reasoning_content"), out["choices"][0]["message"].get("reasoning_content"))
        if PICTURES:
            from PIL import Image, ImageDraw
            im = Image.new("RGB", (448, 448), "white")
            ImageDraw.Draw(im).ellipse((100, 100, 350, 350), fill="red")
            b = io.BytesIO(); im.save(b, "PNG"); url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
            out, dt = ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What shape and what colour is in this picture? Answer briefly."}]}])
            text = out["choices"][0]["message"]["content"]
            print(f"PICTURE {dt:.1f}s {text!r}", flush=True)
            check("picture: a red circle", "red" in text.lower() and "circle" in text.lower(), text)
        out, dt = ask([{"role": "user", "content": "Write 120 words about a lighthouse keeper."}], max_tokens=200)
        print(f"DECODE {dt:.1f}s usage={out.get('usage')}", flush=True)
        out, dt = ask([{"role": "user", "content": "Is 17 a prime number? Think it through."}], reasoning_effort="high", max_tokens=300)
        msg = out["choices"][0]["message"]
        check("thinking on when asked (reasoning comes back)", bool(msg.get("reasoning_content")), (msg.get("reasoning_content") or "")[:80])
        m = (metrics().get("engine") or {}).get("ling32") or {}
        print("STATS", json.dumps({k: m.get(k) for k in ("tier", "experts", "spec", "mtp", "images", "vision")}), json.dumps(m.get("last_request")), flush=True)
        check("stats: tier, experts, MTP block, last request", "tier" in m and "mtp" in m and "last_request" in m, list(m))
        mtp_stat = m.get("mtp") or {}
        forced = os.environ.get("LING32_MTP") == "on"
        print("MTP-STATE", json.dumps({"spec": m.get("spec"), "mtp": mtp_stat, "h2d_gbps": m.get("h2d_gbps"), "line": mtp_stat.get("line")}), flush=True)
        # forced (LING32_MTP=on): the engine must run the sidecar; auto (nothing said): the engine decides (it loads it where the link has room), the stat must only agree with itself
        check("stats: MTP state is what the engine says (forced on: spec=mtp)", (mtp_stat.get("on") is True and m.get("spec") == "mtp") if forced else (mtp_stat.get("on") is (m.get("spec") == "mtp")), json.dumps(mtp_stat))
        if os.environ.get("LING32_BENCH") == "1":                  # decode speed of the host's instance: a warm-up and five greedy requests of 256 tokens
            import importlib.util
            spec = importlib.util.spec_from_file_location("ling32_bench_common", WT / "app" / "host" / "scripts" / "ling32-bench-common.py")
            common = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(common)
            common.bench(iport, key, "host")
            cfg_inst = next((f for f in list((SB / "data").rglob("native-instances/*.json")) + list((SB / "host").rglob("native-instances/*.json"))), None)
            if cfg_inst:
                d = json.load(open(cfg_inst))
                print("HOST-INSTANCE-CONFIG", json.dumps({k: (v if k not in ("api_key", "env") else "<hidden>") for k, v in d.items() if k not in ("mcp", "aliases")}, default=str)[:1500], flush=True)
                print("HOST-INSTANCE-ENV-KEYS", sorted((d.get("env") or {}).keys()), flush=True)
    # MTP off through the settings, reload, ask again
    st, saved = call("PATCH", "/api/native/models/ling-3.2-air-sq-96/settings", {"values": {"mtp": False}})
    check("settings: mtp off saved", st == 200, str(saved)[:100])
    st, job = call("POST", "/api/native/operations", {"kind": "load", "args": {"model": "ling-3.2-air-sq-96", "vision": VISION_WORD, "multiple": False}})
    t0 = time.time()
    while time.time() - t0 < 2400:
        j, n = job_of(job["id"])
        if j and j["state"] != "running":
            break
        time.sleep(5)
    check("reload with MTP off done", bool(j) and j["state"] == "done", json.dumps({k: (j or {}).get(k) for k in ("state", "error")}))
    for f in list((SB / "data").rglob("native-instances/*.json")) + list((SB / "host").rglob("native-instances/*.json")):
        try:
            d = json.load(open(f))
            if d.get("api_key"):
                key, iport = d["api_key"], d.get("port")
        except Exception:
            pass
    out, dt = ask([{"role": "user", "content": "What is two plus two? Answer with one word."}])
    text = out["choices"][0]["message"]["content"]
    m = (metrics().get("engine") or {}).get("ling32") or {}
    check("MTP off: same answer, spec off", ("four" in text.lower() or "4" in text) and (m.get("mtp") or {}).get("on") is False, f"{text!r} spec={m.get('spec')}")
    # unload
    n = native_state()
    if n["instances"]:
        st, out2 = call("POST", f"/api/native/instances/{n['instances'][0]['id']}/unload", {})
        check("unload", st == 200, st)
        time.sleep(5)
        check("no instance left", len(native_state()["instances"]) == 0)
    rc = 0 if all(results) else 1
finally:
    host.terminate()
    try:
        host.wait(timeout=30)
    except subprocess.TimeoutExpired:
        host.kill()
    log.close()
    sources_file.write_text(sources_backup, encoding="utf-8")        # the links leave the box's copy of the tree
print("RESULT", sum(results), "of", len(results), "passed", flush=True)
sys.exit(rc)
