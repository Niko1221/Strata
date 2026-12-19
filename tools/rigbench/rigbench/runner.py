"""One benchmark run: connect, (optionally) start a server, run the suites with telemetry, write the results."""
from __future__ import annotations

import json
import os
import platform
import re
import time
from pathlib import Path

import shlex

from . import __version__, config, models, report, suites
from .client import Client
from .remote import Remote

ALL_SUITES = ["speed", "concurrency", "needle", "capability", "standard"]
DEFAULT_SUITES = ["speed", "concurrency", "needle", "capability"]


def check(cfg: dict, profile_name: str | None, server_name: str | None, log=print) -> dict:
    """Connection test: SSH, GPUs, PCIe links, and the API if a server is up."""
    pname, prof = config.profile(cfg, profile_name)
    sname, srv = config.server(prof, server_name)
    remote = Remote(prof.get("ssh"))
    log(f"profile {pname}: " + ("this computer" if remote.local else "SSH"))
    rc, out, err = remote.run("echo ok", timeout=30)
    if rc != 0:
        log(f"  SSH failed: {err.strip()[-300:]}")
        log("  Set up a key first: ssh-keygen, then ssh-copy-id (Mac) or copy the .pub key into ~/.ssh/authorized_keys.")
        return {"ssh": False}
    log("  SSH works")
    info = remote.info()
    for g in info.get("gpu_list", []):
        log(f"  GPU {g['index']}: {g['name']} {g['memory_total']}, PCIe gen {g['pcie_gen_max']} x{g['pcie_width_max']} max")
    if not info.get("gpu_list"):
        log("  no NVIDIA GPU answered nvidia-smi")
    result = {"ssh": True, "info": info, "api": None}
    with remote.tunnel(srv.get("port", 8080)) as tun:
        try:
            models = Client(tun.url, api_key(prof)).models(timeout=10)
            log(f"  server {sname} on port {srv.get('port')}: " + ", ".join(m.get("id", "?") for m in models))
            result["api"] = [m.get("id") for m in models]
        except Exception as e:  # noqa: BLE001
            log(f"  server {sname} on port {srv.get('port')} is not answering ({str(e)[:100]})")
    return result


def api_key(prof: dict) -> str | None:
    env = prof.get("api_key_env")
    return os.environ.get(env) if env else None


def fill(command: str, model_path: str | None, port) -> str:
    """Put the model path and port into a server command ({model}, {model_dir}, {model_name}, {port})."""
    out = command.replace("{port}", str(port))
    if model_path:
        d, _, n = model_path.replace("\\", "/").rpartition("/")
        out = (out.replace("{model_dir}", shlex.quote(d)).replace("{model_name}", shlex.quote(n))
               .replace("{model}", shlex.quote(model_path)))
    return out


def prepare_model(cfg: dict, prof: dict, model_id: str, log=print, progress=None, stop_flag=None) -> tuple[dict, str]:
    """Find a library model on the server, copying it there first when it is elsewhere. Returns (model, path)."""
    m = models.find(prof, model_id)
    there = models.on_server(cfg, prof, [m])
    if m["id"] in there:
        log(f"model {m['name']} is on the server: {there[m['id']]}")
        return m, there[m["id"]]
    return m, models.copy_to_server(cfg, prof, m, log=log, progress=progress, stop_flag=stop_flag)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:60] or "run"


def run(cfg: dict, profile_name: str | None, server_name: str | None, suites_wanted: list[str],
        settings: dict | None = None, label: str = "", start: bool = False, stop_after: bool = False,
        model: str | None = None, log=print, stop_flag=None, model_id: str | None = None,
        status=None) -> Path:
    """status(dict) gets {"phase": ...} and {"progress": ...} updates for the app."""
    status = status or (lambda _: None)
    settings = settings or {}
    pname, prof = config.profile(cfg, profile_name)
    sname, srv = config.server(prof, server_name)
    remote = Remote(prof.get("ssh"))
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    out = config.runs_dir(cfg) / f"{stamp}_{slug(label or sname)}"
    out.mkdir(parents=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        logf.write(line + "\n")
        logf.flush()
        log(line)

    def stopped():
        return bool(stop_flag and stop_flag.is_set())

    data = {"format": "rigbench-run", "version": 1, "tool_version": __version__, "label": label or sname,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "profile": pname,
            "machine_description": prof.get("description", ""),
            "server": {"name": sname, "engine": srv.get("engine"), "port": srv.get("port"),
                       "start_command": srv.get("start")},
            "client": {"os": platform.platform(terse=True), "python": platform.python_version()},
            "settings": settings, "suites": {}, "errors": []}
    say(f"run folder: {out}")
    say("reading the hardware")
    data["hardware"] = remote.info()
    try:
        model_path = None
        if model_id:
            status({"phase": "model"})
            m, model_path = prepare_model(cfg, prof, model_id, log=say,
                                          progress=lambda p: status({"progress": p}), stop_flag=stop_flag)
            data["model_file"] = {k: m.get(k) for k in ("name", "format", "quant", "size", "parts", "source", "vision")}
            data["model_file"]["server_path"] = model_path
        if start and srv.get("start") and "{model" in srv["start"] and not model_path:
            say("not starting the server: its start command needs a model; pick one from the library")
            start = False
        if start and srv.get("start"):
            status({"phase": "start"})
            cmd = fill(srv["start"], model_path, srv.get("port", 8080))
            if model_path and "{model" not in srv["start"]:
                say("note: this server's start command has no {model}, so it ignores the chosen model")
            if srv.get("stop"):
                say(f"stopping whatever {sname} was serving")
                remote.run(fill(srv["stop"], model_path, srv.get("port", 8080)), timeout=120)
                time.sleep(3)
            data["server"]["start_command"] = cmd
            say(f"starting server {sname}: {cmd}")
            rc, o, e = remote.start_detached(cmd, slug(sname))
            say(f"  {(o + e).strip()[-400:]}")
        status({"phase": "load"})
        with remote.tunnel(srv.get("port", 8080)) as tun:
            client = Client(tun.url, api_key(prof), timeout=settings.get("request_timeout", 900))
            models = client.wait_ready(srv.get("ready_timeout", 1800) if start else 20, log=say)
            mid = model or (models[0]["id"] if models else None)
            client.model = mid
            mm = next((m for m in models if m.get("id") == mid), {})
            ctx = settings.get("max_context") or mm.get("max_model_len") or mm.get("context_length")
            data["model"] = {"id": mid, "max_context": ctx, "listed": [m.get("id") for m in models]}
            say(f"model: {mid}" + (f" (context {ctx})" if ctx else ""))
            if settings.get("thinking") in ("on", "off"):
                client.extra["chat_template_kwargs"] = {"enable_thinking": settings["thinking"] == "on"}
            with remote.telemetry() as tel:
                for name in suites_wanted:
                    if stopped():
                        say("stopped by the user")
                        break
                    tel.mark(name)
                    status({"phase": name})
                    say(f"--- {name} ---")
                    s = dict(settings.get(name) or {})
                    s.setdefault("max_context", ctx)
                    t0 = time.time()
                    try:
                        if name == "speed":
                            res = suites.speed(client, s, say)
                        elif name == "concurrency":
                            res = suites.concurrency(client, s, say)
                        elif name == "needle":
                            res = suites.needle(client, s, say)
                        elif name == "capability":
                            res = suites.capability(client, s, say)
                        elif name == "standard":
                            res = suites.strata_standard(remote, srv.get("port", 8080), s, say)
                        else:
                            say(f"unknown suite {name}")
                            continue
                    except Exception as e:  # noqa: BLE001
                        say(f"{name} failed: {e}")
                        data["errors"].append(f"{name}: {e}")
                        continue
                    res["seconds"] = round(time.time() - t0, 1)
                    data["suites"][name] = res
                    (out / "run.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
                tel.mark("end")
                data["telemetry"] = tel.data()
    except Exception as e:  # noqa: BLE001
        say(f"run failed: {e}")
        data["errors"].append(str(e))
    finally:
        if stop_after and srv.get("stop"):
            say(f"stopping server {sname}")
            remote.run(fill(srv["stop"], None, srv.get("port", 8080)), timeout=120)
        data["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (out / "run.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        report.write(out)
        status({"phase": "done", "run": out.name})
        say(f"report: {out / 'report.html'}")
        logf.close()
    return out
