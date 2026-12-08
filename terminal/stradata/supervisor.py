"""The server process: started in the background, found again by the next app or command, stopped cleanly.

The server (serve/server.py) runs in its own session, so closing the in-terminal app does not stop it (the setting "Stop the
server when the app closes" does).  Its state is kept in run/server.json: the process id, the address, the model, the
run config and the log files.  Stopping sends the interrupt the server treats as Ctrl+C (it tells the engines to quit and
frees the cards), then a terminate, then a kill, each after a wait.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from stradata import paths

STATE = "server.json"


def state_path() -> Path:
    return paths.run_dir() / STATE


def read_state() -> dict | None:
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import psutil
            return psutil.pid_exists(pid)
        except Exception:                                # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                                 # a zombie (ended, not yet reaped by this process) is not alive
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def running() -> dict | None:
    """The state of a server this app started that is still running, else None (a stale state file is removed)."""
    st = read_state()
    if not st:
        return None
    if alive(st.get("pid")):
        return st
    try:
        state_path().unlink()
    except OSError:
        pass
    return None


def python_exe() -> str:
    return sys.executable or "python3"


def start(cfg_path: Path, cfg: dict, *, model_id: str, model_name: str, plan_summary: str = "") -> dict:
    """Start the server for the run config at `cfg_path`; returns its state."""
    if running():
        raise RuntimeError("a model is already being served; stop it first")
    logs = paths.ensure(paths.logs_dir())
    server_log = logs / "server.log"
    if server_log.exists():
        try:
            os.replace(server_log, logs / "server.previous.log")
        except OSError:
            pass
    engine_log = Path(cfg.get("log") or logs / "engine.log")
    for p in [engine_log, *[engine_log.with_name(f"{engine_log.stem}.r{i}{engine_log.suffix}") for i in range(8)]]:
        if p.exists():                                   # the engine appends: a fresh file per start keeps the progress readable
            try:
                os.replace(p, p.with_name(p.stem + ".previous" + p.suffix))
            except OSError:
                pass
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONUTF8", "1")
    cmd = [python_exe(), str(paths.SERVER_SCRIPT), "--engine", "strata", "--config", str(cfg_path),
           "--host", str(cfg.get("host") or "0.0.0.0"), "--port", str(cfg.get("port") or 8080), "--shutdown-timeout", "20"]
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    out = open(server_log, "ab", buffering=0)
    try:
        proc = subprocess.Popen(cmd, cwd=str(paths.TERMINAL_ROOT), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, **kwargs)
    finally:
        out.close()
    state = {"pid": proc.pid, "started_at": time.time(), "config": str(cfg_path), "host": cfg.get("host"), "port": cfg.get("port"),
             "model_id": model_id, "model_name": model_name, "api_key": cfg.get("api_key") if cfg.get("api_key") != "none" else "",
             "server_log": str(server_log), "engine_log": str(engine_log), "replicas": len(cfg.get("replicas") or []) or 1,
             "summary": plan_summary, "command": cmd}
    paths.ensure(paths.run_dir())
    tmp = state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, state_path())
    return state


def stop(timeout: float = 40.0, *, wait=time.sleep) -> bool:
    """Stop the running server (True when it is gone)."""
    st = read_state()
    if not st:
        return True
    pid = int(st.get("pid") or 0)
    steps = [(signal.SIGINT, timeout * 0.6), (signal.SIGTERM, timeout * 0.3)]
    if os.name != "nt":
        steps.append((signal.SIGKILL, timeout * 0.1))
    for sig, limit in steps:
        if not alive(pid):
            break
        try:
            if os.name == "nt":
                os.kill(pid, signal.CTRL_BREAK_EVENT if sig == signal.SIGINT else signal.SIGTERM)
            elif sig == signal.SIGKILL:
                os.killpg(pid, sig)                       # the engines too
            else:
                os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        end = time.monotonic() + limit
        while alive(pid) and time.monotonic() < end:
            wait(0.25)
            try:
                os.waitpid(pid, os.WNOHANG)               # reap it when this process started it
            except (ChildProcessError, OSError, AttributeError):
                pass
    gone = not alive(pid)
    if gone:
        try:
            state_path().unlink()
        except OSError:
            pass
    return gone


def tail(path, lines: int = 200, max_bytes: int = 256 * 1024) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text.split("\n")[-lines:]


class LogFollower:
    """New lines of a growing log file, from where the last call stopped (a new or truncated file starts over)."""

    def __init__(self, path):
        self.path = Path(path)
        self.pos = 0
        self.ident = None
        self.rest = ""

    def read(self, max_bytes: int = 512 * 1024) -> list[str]:
        try:
            st = self.path.stat()
        except OSError:
            return []
        ident = (getattr(st, "st_ino", 0), getattr(st, "st_dev", 0))
        if ident != self.ident or st.st_size < self.pos:
            self.ident, self.pos, self.rest = ident, max(0, st.st_size - max_bytes) if self.ident is None and st.st_size > max_bytes else 0, ""
        if st.st_size == self.pos:
            return []
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(max_bytes)
                self.pos = f.tell()
        except OSError:
            return []
        text = self.rest + data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")
        self.rest = lines.pop()
        return lines
