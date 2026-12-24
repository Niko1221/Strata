"""The download service: model files download in the background, in a queue, with progress, pause, resume and cancel.

What the person sees (the app's Downloads panel, `strata downloads`): every download with its files, bytes done, speed, time left and a state
(queued, running, verifying, paused, done, failed, cancelled). What it keeps working through: leaving the Models screen, and the window closing while the
host process lives. The files themselves are fetched by setup.py's own downloader (resumable pieces in <name>.part.chunks, the pinned SHA-256 checked with
a "Verifying" progress) in a child process, one child per item; the service only starts it, reads its jsonl events and ends it for a pause or a cancel.
A paused or cancelled download keeps its finished pieces, so a resume continues where it stopped.

State: <state folder>/downloads/queue.json (every change under a short lock, through a temporary file) and worker.json (the one worker process).
The worker starts the next queued item when one ends and exits when the queue is empty. `owner_pid`: the worker stops (the running item becomes paused)
when that process, the app host, is gone.

An item: {id, title, state, files: [{name, to, bytes, sha256, key, state, done_bytes, total_bytes}], done_bytes, total_bytes, speed_bps, eta_s, percent,
phase ("downloading" | "verifying"), current, error, want ("pause" | "cancel" | None), then}. Files that arrive whole are recorded in the provenance ledger
(strata_control/provenance.py), which is what "Delete version" asks.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

SCHEMA = 1
FINISHED = ("done", "failed", "cancelled")
ETA_AFTER_S = 8.0                                     # seconds of speed samples before eta_s is given (the speed itself shows earlier)
VERIFY_PREFIX = "Verifying "
WIN = os.name == "nt"


# ------------------------------------------------------------------------------------------------ the state files
def folder() -> Path:
    from strata_control import paths
    return paths.state_base() / "downloads"


def _queue_file() -> Path:
    return folder() / "queue.json"


def _worker_file() -> Path:
    return folder() / "worker.json"


@contextlib.contextmanager
def _locked(timeout: float = 15.0):
    """One writer at a time: a lock folder (mkdir is atomic everywhere); one that is older than 30 s belongs to a process that died."""
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "queue.lock"
    end = time.monotonic() + timeout
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 30:
                    lock.rmdir()
                    continue
            except OSError:
                pass
            if time.monotonic() > end:
                raise TimeoutError("the download list is busy")
            time.sleep(0.02)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.rmdir()


def _load() -> dict:
    try:
        data = json.loads(_queue_file().read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"schema_version": SCHEMA, "items": []}


def _save(data: dict) -> None:
    from strata_control import atomic
    folder().mkdir(parents=True, exist_ok=True)
    atomic.write_text(_queue_file(), json.dumps(data, indent=1))


def _find(data: dict, item_id: str) -> dict | None:
    return next((i for i in data["items"] if i.get("id") == item_id), None)


def _new_id(data: dict) -> str:
    base = time.strftime("d%Y%m%d-%H%M%S")
    n, ident = 0, base
    while _find(data, ident):
        n += 1
        ident = f"{base}-{n}"
    return ident


# ------------------------------------------------------------------------------------------------ processes
def _token(pid: int) -> str | None:
    try:
        from strata_control import procs
        return procs.start_token(pid)
    except Exception:                                     # noqa: BLE001
        return None


def alive(pid, token=None) -> bool:
    if not pid:
        return False
    try:
        import psutil
        p = psutil.Process(int(pid))
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
    except ImportError:
        try:
            os.kill(int(pid), 0)
        except (OSError, ValueError):
            return False
    except Exception:                                     # noqa: BLE001 - NoSuchProcess, AccessDenied
        return False
    return token is None or _token(int(pid)) in (None, token)


def kill_tree(pid, token=None) -> None:
    """End this process and what it started, only when it is still the process that was recorded (same start time)."""
    if not alive(pid, token):
        return
    try:
        import psutil
        root = psutil.Process(int(pid))
        victims = root.children(recursive=True) + [root]
        for p in victims:
            with contextlib.suppress(Exception):
                p.terminate()
        _gone, left = psutil.wait_procs(victims, timeout=6)
        for p in left:
            with contextlib.suppress(Exception):
                p.kill()
    except ImportError:
        if WIN:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        else:
            import signal
            with contextlib.suppress(OSError):
                os.kill(int(pid), signal.SIGTERM)


def _detached(cmd: list, log: Path, env: dict | None = None) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        kw = dict(stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, close_fds=True)
        if WIN:
            flags = 0x00000200 | 0x08000000                # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
            try:
                return subprocess.Popen(cmd, creationflags=flags | 0x01000000, **kw)       # CREATE_BREAKAWAY_FROM_JOB: out of the caller's job when it lets us
            except OSError:
                return subprocess.Popen(cmd, creationflags=flags, **kw)
        return subprocess.Popen(cmd, start_new_session=True, **kw)


# ------------------------------------------------------------------------------------------------ the queue
def _file_entry(f: dict, dest: Path | None = None) -> dict:
    name = f["name"]
    to = f.get("to") or str((dest or Path.cwd()) / name)
    return {"name": name, "to": str(to), "bytes": int(f.get("bytes") or 0), "sha256": f.get("sha256"), "key": f.get("key"), "role": f.get("role"),
            "state": "queued", "done_bytes": 0, "total_bytes": int(f.get("bytes") or 0), "phase": None, "verify_done": 0}


def add(title: str, files: list[dict], *, family: str | None = None, model: str | None = None, then: dict | None = None,
        owner_pid: int | None = None, start: bool = True) -> dict:
    """Queue a download of `files` ([{name, to, bytes, sha256?, key?}]). Files that are already whole at `to` are not fetched again."""
    if not files:
        raise ValueError("nothing to download")
    with _locked():
        data = _load()
        if family == "hf-gguf":
            destinations = {f["to"] for f in files}
            for previous in data["items"]:
                if previous["state"] in ("queued", "running", "verifying", "paused") and any(
                    f["to"] in destinations for f in previous["files"]
                ):
                    raise ValueError("This model is already in Downloads.")
        item = {"id": _new_id(data), "title": title, "state": "queued", "created": time.time(), "family": family, "model": model, "then": then,
                "files": [_file_entry(f) for f in files], "done_bytes": 0, "total_bytes": sum(int(f.get("bytes") or 0) for f in files),
                "speed_bps": 0, "eta_s": None, "percent": 0, "phase": None, "current": None, "error": None, "want": None}
        data["items"].append(item)
        _save(data)
    if start:
        ensure_worker(owner_pid)
    return item


def add_from_scan(scan: dict, which: int = 0, *, include_optional: bool = False, owner_pid: int | None = None, then: dict | None = None, start: bool = True) -> dict:
    """Queue the files a scan (strata_control/model_scan.py) says are missing for its build number `which` (only the required ones and the wanted
    optional ones, unless include_optional). They are written where the scan said (`to`): the person saw that folder before asking."""
    builds = scan.get("builds") or []
    if not 0 <= which < len(builds):
        raise ValueError("no such build in the scan")
    b = builds[which]
    wanted = list(b.get("missing") or []) + (list(b.get("optional_missing") or []) if include_optional else [])
    if not wanted:
        raise ValueError("nothing is missing")
    return add(f"{b['title']}", [{k: m.get(k) for k in ("name", "to", "bytes", "sha256", "key", "role")} for m in wanted],
               family=b.get("family"), model=b.get("model"), then=then, owner_pid=owner_pid, start=start)


def _summarize(item: dict) -> None:
    files = item["files"]
    total = sum(f["total_bytes"] or f["bytes"] for f in files)
    done = sum(min(f["done_bytes"], f["total_bytes"] or f["done_bytes"]) if f["state"] != "done" else (f["total_bytes"] or f["bytes"]) for f in files)
    item["total_bytes"], item["done_bytes"] = total, done
    verifying = [f for f in files if f["state"] == "verifying"]
    item["phase"] = "verifying" if verifying else ("downloading" if item["state"] == "running" else item.get("phase"))
    if verifying:
        f = verifying[0]
        item["current"] = f["name"]
        item["verify_percent"] = int(100 * f["verify_done"] / f["total_bytes"]) if f["total_bytes"] else 0
    else:
        item.pop("verify_percent", None)
    item["percent"] = 100 if item["state"] == "done" else min(99, int(100 * done / total)) if total else 0


def _hub_models(data: dict) -> list[dict]:
    """Offer completed sets to the local importer even after clearing download history."""
    models = []
    for first, model in data.get("hub_models", {}).items():
        try:
            if all(Path(path).stat().st_size == size for path, size in model["parts"].items()):
                models.append({"title": model["title"], "path": first})
        except OSError:
            continue  # A removable drive may be disconnected.
    return models


def list_items() -> dict:
    """Every download, newest last. An item the worker died on (running, no live worker) is shown as paused with a note: resume continues it."""
    with _locked():
        data = _load()
        worker = _worker_alive()
        changed = False
        for item in data["items"]:
            if item["state"] in ("running", "verifying") and not worker:
                item["state"], item["phase"], item["speed_bps"], item["eta_s"] = "paused", None, 0, None
                item["error"] = item.get("error") or "Interrupted. Resume to continue where it stopped."
                changed = True
        if changed:
            _save(data)
    active = [i for i in data["items"] if i["state"] in ("running", "queued", "paused")]
    return {"schema_version": SCHEMA, "items": data["items"], "active": len(active), "worker": worker,
            "hubModels": _hub_models(data)}


def _worker_alive() -> bool:
    try:
        rec = json.loads(_worker_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return alive(rec.get("pid"), rec.get("token"))


def _mutate(item_id: str, fn: Callable[[dict], None]) -> dict:
    with _locked():
        data = _load()
        item = _find(data, item_id)
        if item is None:
            raise KeyError(item_id)
        fn(item)
        _save(data)
        return item


def pause(item_id: str) -> dict:
    def go(item):
        if item["state"] == "queued":
            item["state"] = "paused"
        elif item["state"] in ("running", "verifying"):
            item["want"] = "pause"
    item = _mutate(item_id, go)
    _kill_child_of(item_id)
    return item


def resume(item_id: str, owner_pid: int | None = None) -> dict:
    def go(item):
        if item["state"] in ("paused", "failed", "cancelled"):
            item.update(state="queued", want=None, error=None, speed_bps=0, eta_s=None)
            for f in item["files"]:
                if f["state"] != "done":
                    f["state"] = "queued"
    item = _mutate(item_id, go)
    ensure_worker(owner_pid)
    return item


def cancel(item_id: str, discard: bool = False) -> dict:
    """Stop a download. The finished pieces stay (a resume continues) unless `discard`: then the half-downloaded `.part` files of this item go too (never a whole file)."""
    def go(item):
        if item["state"] in ("queued", "paused"):
            item["state"] = "cancelled"
        elif item["state"] in ("running", "verifying"):
            item["want"] = "cancel"
        item["discard"] = bool(discard)
    item = _mutate(item_id, go)
    _kill_child_of(item_id)
    if discard and item["state"] == "cancelled":
        _discard_parts(item)
    return item


def clear() -> int:
    """Take finished items (done, failed, cancelled) off the list. Files are never touched."""
    with _locked():
        data = _load()
        keep = [i for i in data["items"] if i["state"] not in FINISHED]
        n = len(data["items"]) - len(keep)
        data["items"] = keep
        _save(data)
        return n


def _discard_parts(item: dict) -> None:
    for f in item["files"]:
        if f["state"] == "done":
            continue
        part = Path(f["to"] + ".part")
        for p in (part, Path(f["to"] + ".part.chunks")):
            with contextlib.suppress(OSError):
                if p.is_file():
                    p.unlink()


def _kill_child_of(item_id: str) -> None:
    item = _find(_load(), item_id)
    if item and item.get("child"):
        kill_tree(item["child"].get("pid"), item["child"].get("token"))


# ------------------------------------------------------------------------------------------------ the worker
def control_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_worker(owner_pid: int | None = None) -> bool:
    """Start the worker when none runs (the queue has something to do). True when one was started."""
    with _locked():
        if _worker_alive():
            return False
        data = _load()
        if not any(i["state"] == "queued" for i in data["items"]):
            return False
        cmd = worker_command(owner_pid)
        from strata_control.childenv import quiet_crash_env
        env = quiet_crash_env({k: v for k, v in os.environ.items() if k != "STRATA_EXIT_WITH_PARENT"})      # this worker outlives the command that started it
        env["PYTHONUNBUFFERED"] = "1"
        p = _detached(cmd, folder() / "worker.log", env)
        _worker_file().write_text(json.dumps({"pid": p.pid, "token": _token(p.pid), "started": time.time(), "owner_pid": owner_pid}), encoding="utf-8")
    return True


def worker_command(owner_pid: int | None = None) -> list:
    root = control_root()
    code = "import sys; sys.path.insert(0, sys.argv[1]); from strata_cli import cli; sys.exit(cli.main(sys.argv[2:]))"
    return [sys.executable, "-I", "-B", "-c", code, str(root), "downloads", "worker", *(["--owner-pid", str(owner_pid)] if owner_pid else [])]


def child_command(item: dict, spec: Path) -> list:
    """The process that downloads an item's files (strata_control/download_files.py runs setup.py's downloader). Tests replace this."""
    root = control_root()
    code = "import sys; sys.path.insert(0, sys.argv[1]); from strata_control import download_files; sys.exit(download_files.main(sys.argv[2]))"
    return [sys.executable, "-I", "-B", "-c", code, str(root), str(spec)]


class _Speed:
    """Bytes per second over the last few seconds (a stall or a burst does not swing the time left)."""

    def __init__(self, window: float = 12.0):
        self.window, self.samples = window, deque()

    def add(self, total_done: int, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        self.samples.append((now, total_done))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        (t0, d0), (t1, d1) = self.samples[0], self.samples[-1]
        return max(0.0, (d1 - d0) / (t1 - t0)) if t1 - t0 >= 0.5 else 0.0

    def span(self) -> float:
        """Seconds of speed samples held: the time left is said only once there are enough (ETA_AFTER_S), so a slow first seconds never reads "26 hours"."""
        return self.samples[-1][0] - self.samples[0][0] if len(self.samples) >= 2 else 0.0


def _apply_event(item: dict, ev: dict) -> bool:
    """Fold one jsonl event of the child into the item (True when something visible changed)."""
    kind = ev.get("event")
    files = {f["name"]: f for f in item["files"]}
    if kind == "progress":
        label = str(ev.get("label") or "")
        done, total = int(ev.get("done_bytes") or 0), int(ev.get("total_bytes") or 0)
        if label.startswith(VERIFY_PREFIX):
            f = files.get(label[len(VERIFY_PREFIX):].strip())
            if f is None:
                return False
            f.update(state="verifying", verify_done=done, total_bytes=total or f["total_bytes"])
            if f["total_bytes"] and done >= f["total_bytes"]:
                f["state"] = "downloading"
            return True
        f = files.get(label) or next((x for x in item["files"] if x["state"] in ("downloading", "queued") and x["name"] == item.get("current")), None)
        if f is None:
            return False
        f.update(state="downloading", done_bytes=done, total_bytes=total or f["total_bytes"])
        item["current"] = f["name"]
        return True
    if kind == "file":
        f = files.get(str(ev.get("name")))
        if f is None:
            return False
        state = str(ev.get("state"))
        f["state"] = state
        item["current"] = f["name"]
        if state == "done":
            f["done_bytes"] = f["total_bytes"] = f["total_bytes"] or f["bytes"]
        return True
    if kind == "error":
        item["error"] = str(ev.get("message") or "the download failed")
        return True
    return False


def run_item(item_id: str, *, child: Callable[[dict, Path], list] | None = None, tick: float = 0.4) -> str:
    """Run one queued item to its end in this process (the worker's step). Returns the state it ended in."""
    from strata_control import provenance
    with _locked():
        data = _load()
        item = _find(data, item_id)
        if item is None or item["state"] != "queued":
            return item["state"] if item else "gone"
        item.update(state="running", error=None, want=None, started=item.get("started") or time.time())
        _save(data)
        spec = {"files": [{"name": f["name"], "to": f["to"], "bytes": f["bytes"], "sha256": f.get("sha256"), "key": f.get("key"), "role": f.get("role"),
                           "skip": f["state"] == "done"} for f in item["files"]], "family": item.get("family"), "model": item.get("model")}
    spec_file = folder() / f"{item_id}.job.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    cmd = (child or child_command)(item, spec_file)
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
    log = open(folder() / f"{item_id}.log", "ab")
    kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, env=env, close_fds=True)
    if WIN:
        kw["creationflags"] = 0x08000000
    proc = subprocess.Popen(cmd, **kw)
    with _locked():
        data = _load()
        mine = _find(data, item_id)
        mine["child"] = {"pid": proc.pid, "token": _token(proc.pid)}
        _save(data)
    speed = _Speed()
    dirty = {"at": 0.0}
    recorded: set[str] = set()
    state = {"item": item}

    def flush(force: bool = False) -> str | None:
        now = time.monotonic()
        if not force and now - dirty["at"] < tick:
            return None
        dirty["at"] = now
        with _locked():
            data = _load()
            cur = _find(data, item_id)
            if cur is None:
                return "gone"
            want = cur.get("want")
            live = state["item"]
            cur["files"], cur["current"], cur["error"] = live["files"], live.get("current"), live.get("error")
            _summarize(cur)
            cur["speed_bps"] = int(speed.add(cur["done_bytes"]))
            left = max(0, cur["total_bytes"] - cur["done_bytes"])
            cur["eta_s"] = int(left / cur["speed_bps"]) if cur["speed_bps"] > 50_000 and speed.span() >= ETA_AFTER_S else None
            _save(data)
            return want

    def pump() -> None:
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            _apply_event(state["item"], ev)
            if ev.get("event") == "file" and ev.get("state") == "done":
                f = next((x for x in state["item"]["files"] if x["name"] == ev.get("name")), None)
                if f and f["name"] not in recorded:
                    recorded.add(f["name"])
                    provenance.record_download(f["to"], what=f"{state['item']['title']}")
            flush()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    want = None
    while proc.poll() is None:
        want = flush(force=True) or want
        if want in ("pause", "cancel"):
            kill_tree(proc.pid, _token(proc.pid))
            break
        time.sleep(min(tick, 0.2))
    reader.join(timeout=5)
    code = proc.poll()
    log.close()
    want = flush(force=True) or want
    with _locked():
        data = _load()
        cur = _find(data, item_id)
        if cur is None:
            return "gone"
        live = state["item"]
        cur["files"] = live["files"]
        cur.pop("child", None)
        cur["speed_bps"], cur["eta_s"], cur["want"] = 0, None, None
        if want == "cancel":
            cur["state"] = "cancelled"
        elif want == "pause":
            cur["state"] = "paused"
        elif code == 0 and all(f["state"] == "done" for f in cur["files"]):
            cur["state"], cur["error"] = "done", None
            cur["ended"] = time.time()
            if cur.get("family") == "hf-gguf":
                first = cur["files"][0]["to"]
                data.setdefault("hub_models", {})[first] = {
                    "title": cur["title"], "parts": {f["to"]: f["bytes"] for f in cur["files"]},
                }
        else:
            cur["state"] = "failed"
            cur["error"] = cur.get("error") or live.get("error") or f"The download stopped (exit code {code}). Resume to continue where it stopped."
            cur["ended"] = time.time()
        _summarize(cur)
        final = cur["state"]
        _save(data)
    if want == "cancel" and cur.get("discard"):
        _discard_parts(cur)
    with contextlib.suppress(OSError):
        spec_file.unlink()
    return final


def worker_main(owner_pid: int | None = None, *, child: Callable[[dict, Path], list] | None = None, idle_exit: float = 2.0) -> int:
    """The worker: run queued items one after the other; leave when the queue stays empty, or when the host that started it is gone."""
    stop = {"flag": False}
    with _locked():                                       # this process is the worker (ensure_worker wrote the pid of the process it started; this is the same one)
        _worker_file().write_text(json.dumps({"pid": os.getpid(), "token": _token(os.getpid()), "started": time.time(), "owner_pid": owner_pid}), encoding="utf-8")

    def owner_watch():
        while not stop["flag"]:
            if owner_pid and not alive(owner_pid):
                stop["flag"] = True
                with _locked():
                    data = _load()
                    for i in data["items"]:
                        if i["state"] in ("running", "verifying"):
                            i["want"] = "pause"
                    _save(data)
                for i in _load()["items"]:
                    if i.get("child"):
                        kill_tree(i["child"].get("pid"), i["child"].get("token"))
                return
            time.sleep(1.0)

    threading.Thread(target=owner_watch, daemon=True).start()
    quiet_since = None
    while not stop["flag"]:
        with _locked():
            data = _load()
            nxt = next((i["id"] for i in data["items"] if i["state"] == "queued"), None)
        if nxt is None:
            quiet_since = quiet_since or time.monotonic()
            if time.monotonic() - quiet_since >= idle_exit:
                break
            time.sleep(0.2)
            continue
        quiet_since = None
        run_item(nxt, child=child)
    stop["flag"] = True
    with contextlib.suppress(OSError):
        _worker_file().unlink()
    if not (owner_pid and not alive(owner_pid)):
        ensure_worker(owner_pid)                          # an item added while this worker was leaving still gets its worker
    return 0
