"""The app: a web page served on 127.0.0.1 only and opened in the default browser (macOS and Windows alike)."""
from __future__ import annotations

import json
import secrets
import threading
import time
import types
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import os
import subprocess
import sys

from . import __version__, cli, config, connect, models, report, runner, vault
from .remote import Remote, RemoteError

TOKEN = secrets.token_urlsafe(24)
WEB = Path(__file__).with_name("web")
TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".csv": "text/csv; charset=utf-8",
         ".md": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.lines: list[str] = []
        self.stop = threading.Event()
        self.kind = ""
        self.state: dict = {}

    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def log(self, msg):
        with self.lock:
            self.lines.append(str(msg))
            del self.lines[:-3000]

    def status(self, upd: dict):
        with self.lock:
            self.state.update(upd)

    def start(self, kind, fn, **state):
        if self.busy():
            return False
        self.lines, self.kind, self.state = [], kind, {"phase": "begin", "progress": None, **state}
        self.stop.clear()

        def body():
            try:
                fn()
                self.status({"ok": True})
            except SystemExit as e:
                self.log(f"error: {e}")
                self.status({"ok": False, "error": str(e)})
            except Exception as e:  # noqa: BLE001
                self.log(f"error: {e}")
                self.status({"ok": False, "error": str(e)})
            self.status({"phase": "done", "progress": None, "finished": time.time()})

        self.thread = threading.Thread(target=body, daemon=True)
        self.thread.start()
        return True

    def view(self, since: int = 0) -> dict:
        with self.lock:
            return {"busy": self.busy(), "kind": self.kind, "state": self.state, "count": len(self.lines),
                    "lines": self.lines[since:] if since <= len(self.lines) else self.lines[-500:]}


JOB = Job()
GPU_CACHE: dict = {}
DESKTOP = {"on": False}


def reveal(path: Path) -> None:
    """Show a folder in Finder / Explorer / the file manager."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif os.name == "nt":
        os.startfile(str(path))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(path)])


def clean_ssh(ssh: dict) -> dict:
    out = {"host": (ssh.get("host") or "").strip(), "user": (ssh.get("user") or "").strip() or None,
           "port": int(ssh.get("port") or 22), "auth": ssh.get("auth") or "default"}
    if out["auth"] == "key":
        out["identity"] = (ssh.get("identity") or "").strip() or None
    return out


def run_summary(d: Path) -> dict | None:
    try:
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    mf = run.get("model_file") or {}
    return {"name": d.name, "label": run.get("label"), "started": run.get("started_utc"),
            "model": mf.get("name") or (run.get("model") or {}).get("id"), "quant": mf.get("quant"),
            "server": (run.get("server") or {}).get("name"), "engine": (run.get("server") or {}).get("engine"),
            "errors": len(run.get("errors") or []), "suites": list(run.get("suites") or {}),
            "h": report.headline(run)}


def make_handler(config_path, port):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def guard(self, api=True):
            # Only this computer, only this page: the Host check stops DNS rebinding, the token stops other sites.
            if self.headers.get("Host") not in allowed_hosts:
                self.send(403, {"error": "forbidden host"})
                return False
            if api and self.headers.get("X-Token") != TOKEN:
                self.send(403, {"error": "missing token"})
                return False
            return True

        def cfg(self):
            return config.load(config_path)

        def prof(self, name):
            return config.profile(self.cfg(), name or None)

        # ---------------------------------------------------------------------------------------- GET
        def do_GET(self):
            url = urlparse(self.path)
            path, qs = unquote(url.path), {k: v[0] for k, v in parse_qs(url.query).items()}
            if path == "/" or path.startswith("/static/"):
                if not self.guard(api=False):
                    return
                f = WEB / ("index.html" if path == "/" else path[len("/static/"):])
                f = f.resolve()
                if WEB.resolve() not in f.parents or not f.is_file():
                    return self.send(404, {"error": "not found"})
                body = f.read_bytes()
                if f.name == "index.html":
                    body = body.replace(b"__TOKEN__", TOKEN.encode()).replace(b"__VERSION__", __version__.encode())
                return self.send(200, body, TYPES.get(f.suffix, "application/octet-stream"))
            if path.startswith("/runs/"):
                if not self.guard(api=False):
                    return
                base = config.runs_dir(self.cfg()).resolve()
                f = (base / path[len("/runs/"):]).resolve()
                if base not in f.parents or not f.is_file() or f.suffix not in TYPES:
                    return self.send(404, {"error": "not found"})
                return self.send(200, f.read_bytes(), TYPES[f.suffix])
            if not self.guard():
                return
            try:
                if path == "/api/state":
                    cfg = self.cfg()
                    runs = [r for r in (run_summary(d) for d in sorted(config.runs_dir(cfg).iterdir(), reverse=True)
                                        if d.is_dir()) if r]
                    return self.send(200, {"config": cfg, "config_path": str(config_path or config.CONFIG),
                                           "suites": runner.ALL_SUITES, "default_suites": runner.DEFAULT_SUITES,
                                           "runs": runs, "version": __version__, "vault": vault.store_name(),
                                           "desktop": DESKTOP["on"], "platform": sys.platform})
                if path == "/api/job":
                    return self.send(200, JOB.view(int(qs.get("since", 0))))
                if path == "/api/library":
                    cfg = self.cfg()
                    _, prof = config.profile(cfg, qs.get("profile") or None)
                    lib = models.library(prof)
                    there = {}
                    if qs.get("check") and lib:
                        try:
                            there = models.on_server(cfg, prof, lib)
                        except Exception as e:  # noqa: BLE001
                            return self.send(200, {"models": lib, "on_server": {}, "error": str(e),
                                                   "scans": self.scans(prof)})
                    return self.send(200, {"models": lib, "on_server": there, "scans": self.scans(prof),
                                           "checked": bool(qs.get("check"))})
                if path == "/api/gpus":
                    name, prof = self.prof(qs.get("profile"))
                    hit = GPU_CACHE.get(name)
                    if hit and time.time() - hit[0] < 4:
                        return self.send(200, hit[1])
                    try:
                        res = {"ok": True, "gpus": Remote(prof.get("ssh")).gpu_snapshot()}
                    except Exception as e:  # noqa: BLE001
                        res = {"ok": False, "gpus": [], "error": str(e)}
                    GPU_CACHE[name] = (time.time(), res)
                    return self.send(200, res)
            except SystemExit as e:
                return self.send(400, {"error": str(e)})
            self.send(404, {"error": "not found"})

        def scans(self, prof):
            lib = models.load_library()
            out = {}
            for src in prof.get("model_sources") or []:
                e = lib.get(models.source_id(src)) or {}
                out[models.source_id(src)] = {"scanned": e.get("scanned"), "error": e.get("error"),
                                              "count": len(e.get("models") or [])}
            return out

        # ---------------------------------------------------------------------------------------- POST
        def do_POST(self):
            if not self.guard():
                return
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self.send(400, {"error": "bad JSON"})
            try:
                return self.post(path, body)
            except SystemExit as e:
                return self.send(400, {"error": str(e)})
            except models.ModelError as e:
                return self.send(400, {"error": str(e)})

        def post(self, path, body):
            if path.startswith("/api/connect/") or path in ("/api/profile/remove", "/api/machine/add", "/api/reveal"):
                return self.post_connect(path, body)
            if path == "/api/config":
                new = body.get("config")
                if new is None:
                    try:
                        new = json.loads(body.get("text", ""))
                    except ValueError as e:
                        return self.send(400, {"error": f"Not saved: the JSON is not valid ({e})."})
                if not isinstance(new, dict) or not isinstance(new.get("profiles"), dict) or not new["profiles"]:
                    return self.send(400, {"error": "Not saved: the settings need at least one machine."})
                config.save(config.normalize(new), config_path)
                GPU_CACHE.clear()
                return self.send(200, {"ok": True})
            if path == "/api/stop":
                JOB.stop.set()
                JOB.log("stop requested: the current step finishes first")
                return self.send(200, {"ok": True})
            if path == "/api/browse":
                cfg = self.cfg()
                _, prof = config.profile(cfg, body.get("profile") or None)
                mode = "roots" if body.get("roots") else "browse"
                return self.send(200, models.walker(cfg, prof, body.get("where", "this"), mode,
                                                    body.get("path") or "~", timeout=30))
            if path == "/api/scan":
                cfg = self.cfg()
                _, prof = config.profile(cfg, body.get("profile") or None)
                srcs = prof.get("model_sources") or []
                wanted = [s for s in srcs if body.get("source") in (None, models.source_id(s))]
                res = {models.source_id(s): models.scan(cfg, prof, s) for s in wanted}
                return self.send(200, {k: {"count": len(v["models"]), "error": v["error"]} for k, v in res.items()})
            if path == "/api/compare":
                base = config.runs_dir(self.cfg())
                folders = [base / Path(x).name for x in body.get("names", [])]
                report.compare(folders, base / "compare.html")
                return self.send(200, {"url": "/runs/compare.html"})
            if path == "/api/copy":
                cfg = self.cfg()
                pname, prof = config.profile(cfg, body.get("profile") or None)
                mid = body.get("model_id")
                ok = JOB.start("copy", lambda: runner.prepare_model(
                    cfg, prof, mid, log=JOB.log, progress=lambda p: JOB.status({"progress": p}),
                    stop_flag=JOB.stop), model_id=mid)
                return self.send(200 if ok else 409, {"ok": ok} if ok else {"error": "Something is already running."})
            if path in ("/api/check", "/api/run"):
                cfg = self.cfg()
                prof, srv = body.get("profile") or None, body.get("server") or None
                if path == "/api/check":
                    ok = JOB.start("check", lambda: runner.check(cfg, prof, srv, log=JOB.log))
                else:
                    a = types.SimpleNamespace(
                        thinking=body.get("thinking") or "default", timeout=900, quick=bool(body.get("quick")),
                        allow_code_exec=bool(body.get("allow_code_exec")), cap_tokens=4096,
                        lengths=body.get("lengths") or None,
                        repeats=int(body["repeats"]) if body.get("repeats") else None,
                        gen=None, levels=body.get("levels") or None, needle_lengths=body.get("needle_lengths") or None,
                        max_context=None)
                    try:
                        settings = cli.build_settings(a)
                    except ValueError as e:
                        return self.send(400, {"error": f"Check the number lists: {e}"})
                    suites = [s for s in body.get("suites") or [] if s in runner.ALL_SUITES]
                    if not suites:
                        return self.send(400, {"error": "Pick at least one test."})
                    ok = JOB.start("run", lambda: runner.run(
                        cfg, prof, srv, suites, settings, body.get("label") or "", bool(body.get("start")),
                        bool(body.get("stop_after")), body.get("model") or None, log=JOB.log, stop_flag=JOB.stop,
                        model_id=body.get("model_id") or None, status=JOB.status),
                        suites=suites, model_id=body.get("model_id"))
                return self.send(200 if ok else 409, {"ok": ok} if ok else {"error": "Something is already running."})
            self.send(404, {"error": "not found"})

        def post_connect(self, path, body):
            cfg = self.cfg()
            if path == "/api/reveal":
                base = config.runs_dir(cfg)
                target = base / Path(body.get("name") or "").name if body.get("name") else base
                if not target.is_dir():
                    return self.send(404, {"error": "That run folder is gone."})
                reveal(target)
                return self.send(200, {"ok": True})
            if path == "/api/profile/remove":
                name = body.get("profile")
                prof = cfg["profiles"].pop(name, None)
                if prof is None:
                    return self.send(404, {"error": "No such server."})
                if prof.get("ssh"):
                    vault.forget(prof["ssh"])
                if cfg.get("default_profile") == name:
                    cfg["default_profile"] = next(iter(cfg["profiles"]), None)
                config.save(cfg, config_path)
                return self.send(200, {"ok": True})
            ssh = clean_ssh(body.get("ssh") or {})
            if not ssh["host"]:
                return self.send(400, {"error": "Enter the server's address."})
            secret = body.get("password") if ssh["auth"] == "password" else body.get("passphrase")
            if ssh["auth"] in ("password", "key") and secret:
                vault.put(ssh, secret, remember=bool(body.get("remember")))
            if path == "/api/machine/add":
                name = (body.get("name") or ssh["host"]).strip()
                rc, out, err = Remote(ssh).run("echo ok", timeout=30, login=False)
                if "ok" not in out:
                    return self.send(400, {"error": connect.explain(err)[1]})
                cfg.setdefault("machines", {})[name] = ssh
                config.save(cfg, config_path)
                return self.send(200, {"ok": True, "where": "machine:" + name})
            if path == "/api/connect/test":
                info = connect.test(ssh)
                if info.get("ok"):
                    info["description"] = connect.describe(info)
                    info["suggested_programs"] = connect.programs(info)
                return self.send(200, info)
            if path == "/api/connect/key":
                if not body.get("password"):
                    return self.send(400, {"error": "Enter the password once to set up key sign-in."})
                try:
                    new = connect.install_key(ssh, body["password"])
                except RemoteError as e:
                    return self.send(400, {"error": str(e)})
                vault.forget(ssh)
                info = connect.test(new)
                if info.get("ok"):
                    info["description"] = connect.describe(info)
                    info["suggested_programs"] = connect.programs(info)
                return self.send(200, {"ssh": new, "info": info})
            if path == "/api/connect/save":
                info = body.get("info") or {}
                name = (body.get("name") or info.get("hostname") or ssh["host"]).strip()
                previous = body.get("previous")
                prof = cfg["profiles"].pop(previous, None) if previous else None
                if prof is None and name in cfg["profiles"]:
                    return self.send(400, {"error": f"A server named {name} exists already. Pick another name."})
                if prof is None:
                    store = body.get("store") or info.get("store") or "~/models"
                    prof = {"description": info.get("description") or "", "model_store": store,
                            "model_sources": [{"name": "Models on the server", "where": "server", "path": store}],
                            "servers": info.get("suggested_programs") or {}}
                else:
                    if prof.get("ssh") and vault.key(prof["ssh"]) != vault.key(ssh):
                        vault.forget(prof["ssh"])
                    if body.get("store"):
                        prof["model_store"] = body["store"]
                    if info.get("description"):
                        prof["description"] = info["description"]
                    for k, v in (info.get("suggested_programs") or {}).items():
                        if k != "Already running" and not any(s.get("engine") == v["engine"] for s in prof["servers"].values()):
                            prof["servers"][k] = v
                prof["ssh"] = ssh
                cfg["profiles"][name] = prof
                cfg["default_profile"] = name
                config.save(config.normalize(cfg), config_path)
                GPU_CACHE.clear()
                return self.send(200, {"ok": True, "profile": name})
            return self.send(404, {"error": "not found"})

    return H


def make_server(config_path=None, port=8765):
    """The app's HTTP server on 127.0.0.1 (port 0 picks a free port). Returns (server, url)."""
    if not Path(config_path or config.CONFIG).exists():
        config.save(config.BLANK, config_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(config_path, port))
    if port == 0:
        httpd.RequestHandlerClass = make_handler(config_path, httpd.server_port)
    return httpd, f"http://127.0.0.1:{httpd.server_port}/"


def serve(config_path=None, port=8765, open_browser=True):
    httpd, url = make_server(config_path, port)
    print(f"RigBench is open at {url}  (Ctrl+C to quit)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
