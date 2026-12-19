"""Shared paths, the run context (records, state, resume) and small helpers.

Every measurement goes into <run>/records.jsonl as one JSON object per line. Nothing is ever overwritten:
a phase that is run again appends new records with a new attempt number.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import traceback

HOME = pathlib.Path.home()
ROOT = pathlib.Path(__file__).resolve().parent.parent

STRATA_SRC = pathlib.Path(os.environ.get("BENCH_STRATA_SRC", str(HOME / "src" / "Strata")))
STRATA_TERMINAL = pathlib.Path(os.environ.get("BENCH_STRATA_TERMINAL", "/opt/strata/terminal"))
STRATA_PY = pathlib.Path(os.environ.get("BENCH_STRATA_PY", "/opt/strata/venv/bin/python"))
STRATA_SRC_PY = pathlib.Path(os.environ.get("BENCH_STRATA_SRC_PY", str(STRATA_SRC / "terminal" / ".venv" / "bin" / "python")))
PROD_CONFIG = pathlib.Path(os.environ.get("BENCH_PROD_CONFIG", "/etc/strata/qwen4-35b-a3b.json"))
LLAMA_SWAP_BIN = pathlib.Path(os.environ.get("BENCH_LLAMA_SWAP", "/opt/llama-swap/bin/llama-swap"))
PROD_SWAP_CONFIG = pathlib.Path(os.environ.get("BENCH_PROD_SWAP_CONFIG", "/etc/llama-swap/config.yaml"))
GPU_MODE_FILE = pathlib.Path("/etc/<site>/gpu-mode")

MOCK = os.environ.get("BENCH_MOCK") == "1"
SCALE = float(os.environ.get("BENCH_SCALE", "1.0"))   # < 1 shrinks lengths and repetitions (dry runs)

# Ports used only by this harness (production llama-swap owns :8080 and 18100+).
ENGINE_PORT = int(os.environ.get("BENCH_ENGINE_PORT", "18900"))
SWAP_TEST_PORT = int(os.environ.get("BENCH_SWAP_PORT", "18980"))

# Safety limits (see the run plan). The soak and the RAM-pressure tests stop on these.
JUNCTION_ABORT_C = 110.0
JUNCTION_FLAG_C = 105.0
MIN_AVAILABLE_RAM_GB = 2.0
MAX_BENCH_DISK_GB = 60.0


def now() -> float:
    return time.time()


def iso(t: float | None = None) -> str:
    return datetime.datetime.fromtimestamp(t if t is not None else time.time()).astimezone().isoformat(timespec="milliseconds")


def scaled(n: float, minimum: int = 1) -> int:
    """Scale a count or a length for dry runs."""
    return max(minimum, int(round(n * SCALE)))


def sh(cmd: str | list, timeout: float = 120, check: bool = False, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run a shell command, never raise on timeout (returns rc 124)."""
    shell = isinstance(cmd, str)
    try:
        return subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout, check=check,
                              env={**os.environ, **(env or {})})
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(cmd, 124, e.stdout or "", (e.stderr or "") + "\n[timeout]")


def sudo_ok(cmd: str) -> bool:
    """True when `sudo -n <cmd>` is allowed without a password (the prep step's sudoers rule)."""
    if MOCK:
        return True
    return sh(f"sudo -n {cmd}", timeout=60).returncode == 0


def jdump(obj) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


class Run:
    """One benchmark run: a folder with records.jsonl, run.log, state.json, configs/, logs/, raw/."""

    def __init__(self, run_dir: str | os.PathLike):
        self.dir = pathlib.Path(run_dir).resolve()
        for sub in ("configs", "logs", "raw", "tables", "official"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.records_path = self.dir / "records.jsonl"
        self.state_path = self.dir / "state.json"
        self.log_path = self.dir / "run.log"
        self._lock = threading.Lock()
        self.phase: str | None = None
        self.test: str | None = None
        self.sampler = None          # telemetry.Sampler, set by run.py
        self.state = self._load_state()

    # ---- state / resume -------------------------------------------------------------------------------
    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except Exception:
                pass
        return {"done": [], "failed": {}, "attempts": {}, "started": iso(), "notes": []}

    def save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, default=str))
        tmp.replace(self.state_path)

    def is_done(self, phase: str) -> bool:
        return phase in self.state["done"]

    def begin_phase(self, phase: str) -> int:
        self.phase = phase
        self.test = None
        n = self.state["attempts"].get(phase, 0) + 1
        self.state["attempts"][phase] = n
        self.save_state()
        return n

    def mark_done(self, phase: str, seconds: float) -> None:
        if phase not in self.state["done"]:
            self.state["done"].append(phase)
        self.state["failed"].pop(phase, None)
        self.state.setdefault("durations", {})[phase] = round(seconds, 1)
        self.save_state()

    def mark_failed(self, phase: str, err: str) -> None:
        self.state["failed"][phase] = err[-4000:]
        self.save_state()

    # ---- output -----------------------------------------------------------------------------------------
    def record(self, kind: str, **data) -> dict:
        rec = {"ts": round(now(), 3), "iso": iso(), "kind": kind, "phase": self.phase, "test": self.test,
               "attempt": self.state["attempts"].get(self.phase or "", 0), **data}
        line = jdump(rec)
        with self._lock:
            with open(self.records_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return rec

    def log(self, msg: str) -> None:
        line = f"{iso()} [{self.phase or '-'}] {msg}"
        print(line, flush=True)
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def save_raw(self, name: str, obj) -> str:
        p = self.dir / "raw" / f"{name}.json"
        p.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False))
        return str(p.relative_to(self.dir))

    def exception(self, where: str, exc: BaseException) -> str:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.log(f"ERROR in {where}: {exc!r}")
        self.record("error", where=where, error=repr(exc), traceback=tb)
        return tb


def disk_usage_gb(path: pathlib.Path) -> float:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total / 1e9


def python_exe() -> str:
    return sys.executable
