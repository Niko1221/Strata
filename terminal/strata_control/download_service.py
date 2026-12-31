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
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

SCHEMA = 1
ACTIVE_STATES = ("running", "queued", "verifying")
FINISHED = ("done", "failed", "cancelled")


def is_active(item: dict) -> bool:
    """True while an item is actively doing or queued for work (running, queued, or verifying; never paused, #9464)."""
    return item.get("state") in ACTIVE_STATES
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


def sources_for(item: dict) -> list[str]:
    """Expose a job-wide switch only when every remaining file has the same
    trusted mirrors. Never infer identity from a repo or file name alone."""
    from strata_control import qwen4_family as q4
    pending = [f for f in item["files"] if f["state"] != "done"]
    if not pending or item.get("family") != q4.FAMILY:
        return []
    model = item.get("model")
    for f in pending:
        role = f.get("role")
        if model in q4.GGUF_BUILDS:
            pin = q4.gguf_files(model).get(role)
            if not pin or q4.gguf_source(model, role)[0] != q4.GGUF_REPO:
                return []
        else:
            name = f.get("name")
            if name not in q4.FILES:
                return []
            pin = (name, q4.size_of(name), q4.sha256_of(name))
        if not pin[1] or not pin[2] or (f.get("name"), f["bytes"], f.get("sha256")) != pin:
            return []
    return ["auto", "huggingface", "modelscope"]


def change_source(item_id: str, source: str) -> dict:
    def go(item):
        if item["state"] not in ("paused", "failed") or item.get("child"):
            raise ValueError("Pause this download before changing its source.")
        if source not in sources_for(item):
            raise ValueError("No matching verified mirror for these files.")
        item["source"] = source
    return _mutate(item_id, go)


def _check_targets(data: dict, item: dict) -> None:
    """Hold the queue lock until the claim (or discard) completes."""
    def paths(job):
        return {os.path.normcase(os.path.realpath(f["to"])) for f in job["files"]}
    wanted = paths(item)
    if len(wanted) != len(item["files"]):
        raise ValueError("A download cannot write the same file twice.")
    for old in data["items"]:
        if old is item or (old["state"] in FINISHED and not old.get("locating")):
            continue
        if not wanted.isdisjoint(paths(old)):
            raise ValueError("These files are already in Downloads. Resume the existing transfer.")


def _stamp(s):
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("Choose a regular file.")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _file_stamp(path):
    return _stamp(Path(path).lstat())


def _still(handle, stamp):
    """Is the open file the one that was reviewed, unchanged? On Windows the path gives the time a file was made and the open file the time it last
    changed, under the same name (st_ctime), so that field says nothing there; identity, size and write time do."""
    n = 4 if os.name == "nt" else 5
    return _stamp(os.fstat(handle.fileno()))[:n] == stamp[:n]


def _intact(f):
    try:
        return f["state"] == "done" and _file_stamp(f["to"]) == f.get("verified_stamp")
    except (OSError, ValueError):
        return False


def _digest(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _locate_key(item, index, f):
    if (item["state"] not in ("paused", "failed") or item.get("child") or not f.get("role")
            or (f["state"] == "done" and not (f.get("located") and not _intact(f)))
            or f["bytes"] <= 0 or not re.fullmatch("[0-9a-f]{64}", f.get("sha256") or "")
            or not Path(f["to"]).is_absolute() or Path(f["to"]).name != f["name"]):
        return None
    return _digest([item["id"], item.get("created"), index, f["role"], f["to"], f["bytes"], f["sha256"]])


def _locate_review(data, item_id, index, source, key, claim=None):
    item = _find(data, item_id)
    if not item or item.get("locating") != claim or type(index) is not int or not 0 <= index < len(item["files"]):
        raise ValueError("This download changed. Check the list again.")
    f = item["files"][index]
    if not key or key != _locate_key(item, index, f):
        raise ValueError("Choose an unfinished file with a known size and checksum in a paused or failed download.")
    _check_targets(data, item)
    dest = Path(f["to"])
    if dest.is_symlink() or source.is_symlink() or not source.is_absolute():
        raise ValueError("Choose the full path of a regular file.")
    source = source.resolve(strict=True)
    dest = dest.parent.resolve(strict=True) / dest.name
    stamp = _file_stamp(source)
    if stamp[2] != f["bytes"]:
        raise ValueError("This file is the wrong size for the selected part.")
    if dest != source and os.path.lexists(dest):
        raise ValueError("A file already exists at the destination. Select it to verify it in place.")
    directory = dest.parent.stat()
    review = {"source": str(source), "destination": str(dest), "bytes": f["bytes"], "role": f["role"],
              "copy_bytes": f["bytes"] if source != dest else 0}
    review["key"] = _digest([review, key, stamp, directory.st_dev, directory.st_ino])
    return item, f, review, stamp


def locate(item_id, index, path, key, confirm=None):
    """Review, then attach exactly one pinned file. Keep the queue lock short
    while a process claim protects the job through a multi-GB copy and hash."""
    from strata_control import provenance
    source = Path(path)
    claim = {"pid": os.getpid(), "token": _token(os.getpid()), "index": index, "id": os.urandom(16).hex()}
    with _locked():
        data = _load()
        item, f, review, stamp = _locate_review(data, item_id, index, source, key)
        if confirm is None:
            return review
        if confirm != review["key"]:
            raise ValueError("The selected file or destination changed. Review it again.")
        item["locating"] = claim
        _save(data)
    dest = Path(review["destination"])
    temp = identity = None
    try:
        if review["copy_bytes"] and shutil.disk_usage(dest.parent).free < f["bytes"]:
            raise ValueError("Not enough space for this copy.")
        with contextlib.ExitStack() as stack:
            inp = stack.enter_context(open(review["source"], "rb"))
            if not _still(inp, stamp):
                raise ValueError("The selected file changed. Check it again.")
            output = None
            if review["copy_bytes"]:
                output = stack.enter_context(tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".strata-locate-", delete=False))
                temp = Path(output.name)
                identity = os.fstat(output.fileno())
            digest = hashlib.sha256()
            remaining = f["bytes"]
            while remaining:
                block = inp.read(min(remaining, 4 << 20))
                if not block:
                    raise ValueError("The selected file changed. Check it again.")
                digest.update(block)
                if output:
                    output.write(block)
                remaining -= len(block)
            if inp.read(1) or not _still(inp, stamp) or digest.hexdigest() != f["sha256"]:
                raise ValueError("The checksum does not match the selected file. Choose the exact published version.")
            if output:
                output.flush()
                os.fsync(output.fileno())
                written = os.fstat(output.fileno())
        with _locked():
            data = _load()
            item, f, checked, _ = _locate_review(data, item_id, index, source, key, claim)
            if checked != review:
                raise ValueError("The selected file or destination changed. Review it again.")
            if temp:
                current = temp.lstat()
                if not os.path.samestat(current, written) or current.st_size != f["bytes"] or current.st_mtime_ns != written.st_mtime_ns:
                    raise ValueError("The copy changed during verification.")
                # Atomic no-replace publication. Never rename over a user's file.
                try:
                    os.link(temp, dest)
                except OSError as exc:
                    raise ValueError("Could not safely publish the copy. Place the file at the destination and verify it there.") from exc
                temp.unlink()
                temp = None
            provenance.record_user(review["source"], what="Located model file")
            if review["copy_bytes"]:
                provenance.record_download(f["to"], what=item["title"])
            elif f["to"] != review["source"]:
                provenance.record_user(f["to"], what="Located model file")
            f.update(state="done", done_bytes=f["bytes"], total_bytes=f["bytes"], verify_done=f["bytes"],
                     verified_stamp=_file_stamp(dest), located=True)
            item.pop("locating")
            item.update(state="paused", phase=None, current=None, error=None, want=None, speed_bps=0, eta_s=None)
            if all(_intact(other) for other in item["files"]):
                item.update(state="done", ended=time.time())
            _summarize(item)
            _save(data)
            return item
    finally:
        if temp and identity:
            with contextlib.suppress(OSError):
                if os.path.samestat(temp.lstat(), identity):
                    temp.unlink()
        with _locked():
            data = _load()
            item = _find(data, item_id)
            if item and item.get("locating") == claim:
                item.pop("locating")
                _save(data)


def add(title: str, files: list[dict], *, family: str | None = None, model: str | None = None, then: dict | None = None,
        owner_pid: int | None = None, start: bool = True) -> dict:
    """Queue a download of `files` ([{name, to, bytes, sha256?, key?}]). Files that are already whole at `to` are not fetched again."""
    if not files:
        raise ValueError("nothing to download")
    with _locked():
        data = _load()
        item = {"id": _new_id(data), "title": title, "state": "queued", "created": time.time(), "family": family, "model": model, "then": then,
                "files": [_file_entry(f) for f in files], "done_bytes": 0, "total_bytes": sum(int(f.get("bytes") or 0) for f in files),
                "speed_bps": 0, "eta_s": None, "percent": 0, "phase": None, "current": None, "error": None, "want": None}
        _check_targets(data, item)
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


def list_items() -> dict:
    """Every download, newest last. An item the worker died on (running, no live worker) is shown as paused with a note: resume continues it."""
    with _locked():
        data = _load()
        worker = _worker_alive()
        changed = False
        for item in data["items"]:
            claim = item.get("locating")
            if claim and not alive(claim["pid"], claim.get("token")):
                item.pop("locating")
                changed = True
            if item["state"] in ("running", "verifying") and not worker:
                item["state"], item["phase"], item["speed_bps"], item["eta_s"] = "paused", None, 0, None
                child = item.get("child") or {}
                if child.get("pid") and alive(child["pid"], child.get("token")):
                    item["state"] = "running"
                    continue
                item.pop("child", None)
                item["error"] = item.get("error") or "Interrupted. Resume to continue where it stopped."
                changed = True
        if changed:
            _save(data)
    for item in data["items"]:
        if item["state"] in ("paused", "failed"):
            if item.get("locating"):
                item["locating"] = True
            for index, f in enumerate(item["files"]):
                key = _locate_key(item, index, f)
                if key:
                    f["locate_key"] = key
            choices = sources_for(item)
            if choices:
                item["sources"] = choices
    active = [i for i in data["items"] if is_active(i)]
    return {"schema_version": SCHEMA, "items": data["items"], "active": len(active), "worker": worker}


def _worker_alive() -> bool:
    try:
        rec = json.loads(_worker_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return alive(rec.get("pid"), rec.get("token"))


def _mutate(item_id: str, fn: Callable[[dict], None], *, claim=False, discard=False) -> dict:
    with _locked():
        data = _load()
        item = _find(data, item_id)
        if item is None:
            raise KeyError(item_id)
        if item.get("locating"):
            raise ValueError("Wait for file verification to finish.")
        if claim and item["state"] in ("paused", "failed", "cancelled"):
            _check_targets(data, item)
        fn(item)
        if discard and item["state"] == "cancelled":
            _check_targets(data, item)
            _discard_parts(item)
        _save(data)
        return item


def pause(item_id: str) -> dict:
    def go(item):
        if item["state"] == "queued":
            item["state"] = "paused"
        elif item["state"] in ("running", "verifying"):
            item["want"] = "pause"
    item = _mutate(item_id, go)
    if item.get("want") == "pause":
        _kill_child_of(item_id)
    return item


def resume(item_id: str, owner_pid: int | None = None) -> dict:
    def go(item):
        if item["state"] in ("paused", "failed", "cancelled"):
            item.update(state="queued", want=None, error=None, speed_bps=0, eta_s=None)
            for f in item["files"]:
                if f["state"] != "done":
                    f["state"] = "queued"
    item = _mutate(item_id, go, claim=True)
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
    item = _mutate(item_id, go, discard=discard)
    if item.get("want") == "cancel":
        _kill_child_of(item_id)
    return item


def clear() -> int:
    """Take finished items (done, failed, cancelled) off the list. Files are never touched."""
    with _locked():
        data = _load()
        keep = [i for i in data["items"] if i["state"] not in FINISHED or i.get("locating")]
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
        if any(f.get("located") and not _intact(f) for f in item["files"]):
            item.update(state="failed", error="A located file changed. Check the original files again.")
            _save(data)
            return "failed"
        item.update(state="running", error=None, want=None, started=item.get("started") or time.time())
        _save(data)
        spec = {"files": [{"name": f["name"], "to": f["to"], "bytes": f["bytes"], "sha256": f.get("sha256"), "key": f.get("key"), "role": f.get("role"),
                           "skip": f["state"] == "done"} for f in item["files"] if not f.get("located")], "family": item.get("family"), "model": item.get("model")}
    spec_file = folder() / f"{item_id}.job.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    cmd = (child or child_command)(item, spec_file)
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
    if item.get("source") in sources_for(item):
        env["STRATA_SOURCE"] = item["source"]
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
                if f and not f.get("located") and f["name"] not in recorded:
                    recorded.add(f["name"])
                    with contextlib.suppress(OSError, ValueError):
                        f["verified_stamp"] = _file_stamp(f["to"])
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
        elif code == 0 and all(f["state"] == "done" and (not f.get("located") or _intact(f)) for f in cur["files"]):
            cur["state"], cur["error"] = "done", None
            cur["ended"] = time.time()
        else:
            cur["state"] = "failed"
            cur["error"] = cur.get("error") or live.get("error") or f"The download stopped (exit code {code}). Resume to continue where it stopped."
            cur["ended"] = time.time()
        _summarize(cur)
        final = cur["state"]
        if want == "cancel" and cur.get("discard"):
            _check_targets(data, cur)
            _discard_parts(cur)
        _save(data)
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
