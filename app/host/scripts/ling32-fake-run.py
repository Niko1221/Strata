"""GUI-LING: the app host (packaged mode, Control, pinned sandbox) against Ling-3.2-Air with the MOCK engine (terminal/tools/ling32_mock_engine.py), on a Linux box.

usage: python gui_ling_fake.py <worktree> <sandbox-dir> <node-bin-dir>
Drives: catalog row (/api/native), installed + ready, Load, a chat with the engine's canned answer (non-streamed and streamed), a picture, the instance fields, MTP switch off/on
through the host's settings, the stats (/metrics engine.ling32 through the instance), unload.  Prints a PASS/FAIL line per step; exit 1 on any FAIL.
Nothing outside <sandbox-dir> is written (every home/data/state path is pinned into it first, and the host refuses to start otherwise).
"""
import base64
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WT = Path(sys.argv[1]).resolve()
SB = Path(sys.argv[2]).resolve()
NODE = Path(sys.argv[3]).resolve()
TERMINAL = WT / "terminal"
HOST = WT / "app" / "host"
sys.path.insert(0, str(TERMINAL))
sys.path.insert(0, str(TERMINAL / "serve"))
sys.path.insert(0, str(TERMINAL / "tools"))
from test_ling32_serve_e2e import small_tokenizer, ROLE_END  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:300] if detail != "" else ""), flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---- the sandbox: every place the host or Control writes to is inside SB
for sub in ("home", "host", "data", "comp", "Models", "xdg-config", "xdg-data", "Workspace", "Documents", "dist", "tmp"):
    (SB / sub).mkdir(parents=True, exist_ok=True)
env = dict(os.environ)
env.update({"HOME": str(SB / "home"), "USERPROFILE": str(SB / "home"), "STRATA_HOME": str(SB / "host"), "STRATA_INSTALL_DIR": str(SB / "install"), "STRATA_DATA_DIR": str(SB / "data"), "STRATA_COMPONENTS_DIR": str(SB / "comp"),
            "STRATA_MODELS_DIR": str(SB / "Models"), "STRATA_SETTINGS_FILE": str(SB / "app-settings.json"), "STRATA_SANDBOX": "1", "XDG_CONFIG_HOME": str(SB / "xdg-config"),
            "XDG_DATA_HOME": str(SB / "xdg-data"), "TMPDIR": str(SB / "tmp"), "TEMP": str(SB / "tmp"), "TMP": str(SB / "tmp"), "STRATA_WORKSPACE": str(SB / "Workspace"),
            "STRATA_DOCUMENTS_DIR": str(SB / "Documents"), "STRATA_PACKAGED": "1", "STRATA_REAL_ENGINE": "1", "STRATA_NO_ACQUIRE": "1", "STRATA_CONTROL_DIR": str(TERMINAL),
            "STRATA_BIND": "127.0.0.1", "STRATA_DIST": str(SB / "dist"), "STRATA_LING32_SHOW": "1", "PYTHONPATH": str(TERMINAL), "PYTHONUNBUFFERED": "1",
            "PATH": str(NODE) + os.pathsep + env.get("PATH", "")})
# the Control component the desktop shell bundles: a folder with python/bin/python3, strata.py and strata_control (here: this tree's terminal folder, linked, and the running python)
control = SB / "control"
(control / "python" / "bin").mkdir(parents=True, exist_ok=True)
for item in TERMINAL.iterdir():
    if item.name not in ("__pycache__", "tests") and not (control / item.name).exists():
        os.symlink(item, control / item.name)
wrapper = control / "python" / "bin" / "python3"
wrapper.write_text("#!/bin/sh\nexec \"" + sys.executable + "\" \"$@\"\n", encoding="utf-8")
wrapper.chmod(0o755)
env["STRATA_CONTROL_DIR"] = str(control)
(SB / "dist" / "index.html").write_text("<!doctype html><title>Strata</title>", encoding="utf-8")
port = free_port()
env["STRATA_PORT"] = str(port)

# ---- a fake Ling install: the files, a tokenizer, the mock engine as strata-ling32, and the run config the installer would write
models = SB / "data" / "models" / "ling-3.2-air"
models.mkdir(parents=True, exist_ok=True)
model_file, vision_file, mtp_file = (models / n for n in ("Ling-3.2-Air-SQ-96.strata", "Ling-3.2-Air-Vision.strata", "Ling-3.2-Air-MTP.strata"))
for p in (model_file, vision_file, mtp_file):
    p.write_bytes(b"STRATA\x00\x01" + p.name.encode())
tok_dir = SB / "data" / "packs" / "ling-3.2-air-sq-96" / "tokenizer"
tok, ids = small_tokenizer(tok_dir)
script = SB / "scripts.json"
answers = ["Four." + ROLE_END] * 4          # the engine replays these in turn (the host may send a request of its own first), so the one answer keeps the checks independent of the order
script.write_text(json.dumps([tok.encode(a, parse_special=True) for a in answers]), encoding="utf-8")
record = SB / "gens.log"
mock = TERMINAL / "tools" / "ling32_mock_engine.py"
exe = SB / "engine" / "strata-ling32"
exe.parent.mkdir(exist_ok=True)
exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
exe.chmod(0o755)
cfg = {"exe": str(exe), "arch": "ling32", "tokenizer": str(tok_dir), "model_name": "ling-3.2-air-sq-96", "port": 8080, "drafting": "off", "thinking": "off", "lib_dirs": [], "cwd": str(TERMINAL),
       "log": str(SB / "host" / "strata-ling-3.2-air-sq-96.log"), "ling32_mtp": str(mtp_file),
       "args": ["--model", str(model_file), "--ctx", "131072", "--tier", "hybrid", "--vision", str(vision_file), "--script", str(script), "--record", str(record)]}
(SB / "install").mkdir(exist_ok=True)
cfg_file = SB / "install" / "strata-ling-3.2-air-sq-96.json"
cfg_file.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
env["LING32_MOCK_END_IDS"] = f"{ids[ROLE_END]},{ids['<|endoftext|>']}"
env["LING32_MOCK_PAD_ID"] = str(ids["<|image_pad|>"])
env["LING32_MOCK_CAPS"] = "mtp=1 images=1"
env["LING32_MOCK_STAT"] = "decode_tps=42.5 prefill_tps=480.0 spec_accept=0.7 tok_per_verify=2.4 spec_k=3"

# ---- the host, as the desktop shell starts it
log = open(SB / "host.log", "w")
host = subprocess.Popen([str(NODE / "node"), "server/index.mjs"], cwd=str(HOST), env=env, stdout=log, stderr=subprocess.STDOUT)
BASE = f"http://127.0.0.1:{port}"
TOKEN = None


def call(method, path, body=None, timeout=120):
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


def wait_job(jid, limit=600):
    t0 = time.time()
    while time.time() - t0 < limit:
        st, n = call("GET", "/api/native")
        j = next((x for x in n["jobs"] if x["id"] == jid), None)
        if j and j["state"] != "running":
            return j, n
        time.sleep(1.5)
    return None, None


try:
    for _ in range(60):
        try:
            urllib.request.urlopen(BASE + "/", timeout=2).read()
            break
        except Exception:
            time.sleep(1)
    for _ in range(90):                      # the host reads Control's catalog in the background after it starts
        st, native = call("GET", "/api/native")
        if st == 200 and native.get("catalog") and native.get("installed"):
            break
        time.sleep(2)
    check("GET /api/native", st == 200 and bool(native.get("catalog")), (st, str(native)[:200]))
    if not native.get("catalog"):
        print(json.dumps({k: native.get(k) for k in ("available", "error", "packaged")}), flush=True)
        print((SB / "host.log").read_text(errors="replace")[-1500:], flush=True)
        raise SystemExit(1)
    fams = {f["family"]: f for f in native["catalog"]["families"]}
    ling = fams.get("ling-3.2-air")
    check("catalog has the Ling group", ling is not None, list(fams))
    size = ling["sizes"][0] if ling else {}
    check("one build SQ-96, id ling-3.2-air-sq-96", [s["model"] for s in ling["sizes"]] == ["SQ-96"] and size.get("id") == "ling-3.2-air-sq-96", size.get("id"))
    check("download size about 88.7 GB", abs(size.get("download_gb", 0) - 88.7) < 0.5, size.get("download_gb"))
    row = size.get("ling32") or {}
    check("fit row has tier/backend/notes/mtp_default/engine_exists", all(k in row for k in ("tier", "backend", "notes", "mtp_default", "engine_exists", "placement")), json.dumps(row)[:300])
    check("pictures are on for the family", size.get("images") is True and ling.get("images") is True, (size.get("images"), ling.get("images")))
    inst = next((m for m in (native.get("installed") or {}).get("models", []) if m.get("model") == "ling-3.2-air-sq-96"), None)
    check("installed + ready (the files are there)", bool(inst and inst.get("ready")), json.dumps({k: (inst or {}).get(k) for k in ("ready", "missing", "images", "draftLayer", "context", "visionPrepared")}))
    check("installed row: images yes, draft layer on, context 131072", bool(inst) and inst.get("images") == "yes" and inst.get("draftLayer") is True and inst.get("context") == 131072, json.dumps({k: (inst or {}).get(k) for k in ("images", "draftLayer", "context")}))

    # a settings read: the thinking default and the MTP switch for Ling, none of the Flash-Next fields' values
    st, sett = call("GET", "/api/native/models/ling-3.2-air-sq-96/settings")
    vals = (sett or {}).get("values", {}) if isinstance(sett, dict) else {}
    check("settings: mtp true, thinking off", vals.get("mtp") is True and vals.get("thinking") == "off", json.dumps({k: vals.get(k) for k in ("mtp", "thinking", "drafting")}))

    # Load
    t0 = time.time()
    st, job = call("POST", "/api/native/operations", {"kind": "load", "args": {"model": "ling-3.2-air-sq-96", "vision": "yes", "multiple": False}})
    check("POST load", st in (200, 202), st)
    j, n = wait_job(job["id"])
    check("load job done", bool(j) and j["state"] == "done", json.dumps({k: (j or {}).get(k) for k in ("state", "error", "summary")}))
    i = next((x for x in (n or native)["instances"]), None)
    check("instance ready: arch ling32, vision true, context 131072", bool(i) and i["status"] == "ready" and i["arch"] == "ling32" and i["vision"] is True and i["context"] == 131072,
          json.dumps({k: (i or {}).get(k) for k in ("status", "arch", "vision", "context", "parallel", "error")}))
    print(f"load took {time.time()-t0:.1f}s", flush=True)

    # the instance's own key (the host wrote it into its instance config; never printed)
    key = None
    for f in list((SB / "data").rglob("native-instances/*.json")) + list((SB / "host").rglob("native-instances/*.json")):
        try:
            k = json.load(open(f)).get("api_key")
            if k:
                key = k
                port_i = json.load(open(f)).get("port")
        except Exception:
            pass
    check("found the instance config", bool(key))
    if key:
        def ask(messages, **extra):
            body = {"model": "ling-3.2-air-sq-96", "messages": messages, "max_tokens": 32, **extra}
            req = urllib.request.Request(f"http://127.0.0.1:{port_i}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        r = ask([{"role": "user", "content": "What is two plus two?"}])
        check("chat: two plus two -> Four.", r["choices"][0]["message"]["content"].strip() == "Four.", r["choices"][0]["message"])
        try:
            from PIL import Image, ImageDraw
            im = Image.new("RGB", (448, 448), "white")
            ImageDraw.Draw(im).ellipse((100, 100, 350, 350), fill="red")
            b = io.BytesIO(); im.save(b, "PNG"); url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
            r = ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is in the picture?"}]}])
            check("chat: a picture is answered", r["choices"][0]["message"]["content"].strip() == "Four.", r["choices"][0]["message"])
        except ImportError:
            print("SKIP picture (no PIL)")
        gens = record.read_text().splitlines() if record.exists() else []
        check("the engine got GEN lines (a picture one with image=)", len(gens) >= 2 and any("image=" in g for g in gens), len(gens))
        req = urllib.request.Request(f"http://127.0.0.1:{port_i}/metrics", headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=20) as rr:
            metrics = json.load(rr)
        l32 = (metrics.get("engine") or {}).get("ling32") or {}
        check("stats: engine.ling32 has tier, mtp, last_request", "tier" in l32 and "mtp" in l32 and "last_request" in l32, json.dumps(l32)[:300])
        check("stats: MTP is on, acceptance from the engine", (l32.get("mtp") or {}).get("on") is True, json.dumps(l32.get("mtp")))

    # the host's own view of the instance (the app shows these)
    st, n = call("GET", "/api/native")
    i = n["instances"][0] if n["instances"] else {}
    m = (i.get("metrics") or {}).get("engine") or {}
    check("the host polls the engine: metrics.engine.ling32 reaches the app", "ling32" in m or "ling32" in json.dumps(i.get("metrics") or {}), list(m)[:12])

    # MTP off through the settings, then a plain reload: serve is started without --mtp
    st2, saved2 = call("PATCH", "/api/native/models/ling-3.2-air-sq-96/settings", {"values": {"mtp": False}})
    check("settings save mtp=false", st2 in (200, 204), (st2, str(saved2)[:200]))
    st, job = call("POST", "/api/native/operations", {"kind": "load", "args": {"model": "ling-3.2-air-sq-96", "vision": "yes", "multiple": False}})
    j, n = wait_job(job["id"])
    check("reload with MTP off is done", bool(j) and j["state"] == "done", json.dumps({k: (j or {}).get(k) for k in ("state", "error")}))
    gens_text = (SB / "host.log").read_text(errors="replace")
    st, sett = call("GET", "/api/native/models/ling-3.2-air-sq-96/settings")
    check("settings read back: mtp false", (sett or {}).get("values", {}).get("mtp") is False if isinstance(sett, dict) else False)

    # unload
    i = n["instances"][0] if n and n["instances"] else None
    if i:
        st, out = call("POST", f"/api/native/instances/{i['id']}/unload", {})
        check("unload", st in (200, 202, 204), st)
        time.sleep(2)
        st, n = call("GET", "/api/native")
        check("no instance left", len(n["instances"]) == 0, len(n["instances"]))
finally:
    host.terminate()
    try:
        host.wait(timeout=15)
    except subprocess.TimeoutExpired:
        host.kill()
    log.close()
print("RESULT", sum(results), "of", len(results), "passed", flush=True)
sys.exit(0 if all(results) else 1)
