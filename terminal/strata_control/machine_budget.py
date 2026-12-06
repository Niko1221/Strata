"""Machine limits shared by every front end: a memory ceiling and a thermal guard.

This module is the part a *different* app can import without taking the CLI or
the desktop shell with it: it has no imports from `strata_cli`, no subprocess at
import time, and every probe is injectable.  Two things live here:

* the process memory ceiling.  The engine already derives its cap from
  ``STRATA_METAL_KEEP_FREE_GB`` (footprint <= RAM - keep).  Given the ceiling a
  person asked for, `keep_free_for_cap()` is the number to set, and
  `cap_fits_context()` says honestly whether a context still fits beside it.

* the thermal guard.  macOS on Apple silicon exposes no SMC temperature without
  root, so the guard reads the OS's own thermal state (`NSProcessInfo`, through
  one short `swift -e` call) and, when the person opted in to a real sensor,
  `powermetrics`.  The policy is the same either way: back off at the limit,
  pause above it, resume with hysteresis.  `--thermal-limit` is in Celsius and
  defaults to 95, the step before the OS throttles hard.

Nothing here decides *what* to do to the engine; `ThermalGuard.observe()` only
answers ``ok`` / ``backoff`` / ``pause``, and `apply_action()` is the one place
that touches a pid (lower QoS, SIGSTOP/SIGCONT).
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from typing import Callable

THERMAL_STATES = ("nominal", "fair", "serious", "critical")
HOT_STATES = ("serious", "critical")


# --- the memory ceiling ----------------------------------------------------

def keep_free_for_cap(ram_gb: float, cap_gb: float) -> float:
    """The ``STRATA_METAL_KEEP_FREE_GB`` that makes the process footprint <= cap.

    The engine caps its own footprint at ``RAM - keep``; asking for a 7.9 GB
    process on a 17.18 GB machine therefore means keeping 9.28 GB free.
    """
    ram = float(ram_gb)
    cap = float(cap_gb)
    if cap <= 0:
        raise ValueError("cap_gb must be positive")
    if cap >= ram:
        return 0.0
    return round(ram - cap, 2)


def cap_fits_context(ram_gb: float, cap_gb: float, *, base_gb: float, kv_gb: float,
                     min_arena_gb: float = 1.0) -> bool:
    """Does ``cap_gb`` hold the process's fixed parts, the KV cache and an arena?

    ``base_gb`` is everything the engine holds before the expert arena (dense
    weights, the drafter, prompt scratch), ``kv_gb`` the context's cache.  This
    is arithmetic, not a measurement: it exists so a front end can warn before
    a launch instead of after a stall.
    """
    return float(base_gb) + float(kv_gb) + float(min_arena_gb) <= float(cap_gb)


# --- the thermal guard -----------------------------------------------------

@dataclass(frozen=True)
class ThermSample:
    """One reading.  ``state`` always exists; the rest may be None."""
    state: str = "nominal"
    celsius: float | None = None
    speed_limit: int | None = None


def parse_thermal_state(value: object) -> str:
    """Map ``NSProcessInfo.thermalState.rawValue`` (0..3) to its name."""
    try:
        i = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "nominal"
    return THERMAL_STATES[i] if 0 <= i < len(THERMAL_STATES) else "nominal"


def parse_pmset_therm(text: str) -> ThermSample:
    """``pmset -g therm`` when it reports anything (Intel Macs mostly).

    Apple silicon prints only "No ... recorded", which is why the state probe
    is the primary sensor; this parser is here so the same guard also works on
    the Macs that do report.
    """
    state = "nominal"
    speed: int | None = None
    for line in (text or "").splitlines():
        low = line.lower()
        if "cpu_speed_limit" in low:
            try:
                speed = int(line.split("=")[-1].strip())
            except ValueError:
                pass
            if speed is not None and speed < 60:
                state = "serious"
            elif speed is not None and speed < 100:
                state = "fair"
    return ThermSample(state=state, speed_limit=speed)


def is_hot(sample: ThermSample, limit_c: float = 95.0) -> bool:
    """A real Celsius reading wins; otherwise the OS's own thermal state decides."""
    if sample.celsius is not None:
        return sample.celsius >= float(limit_c)
    return sample.state in HOT_STATES


class ThermalGuard:
    """Hysteresis around one limit, so the engine does not flap.

    ``observe`` is pure: same samples in, same actions out.  ``pause`` needs two
    consecutive hot samples; ``ok`` needs two consecutive cool ones (``limit_c``
    minus ``cool_margin_c``, or a non-hot state when there is no sensor).
    """

    def __init__(self, limit_c: float = 95.0, *, cool_margin_c: float = 5.0,
                 hot_after: int = 2, cool_after: int = 2) -> None:
        self.limit_c = float(limit_c)
        self.cool_below_c = float(limit_c) - float(cool_margin_c)
        self.hot_after = max(1, int(hot_after))
        self.cool_after = max(1, int(cool_after))
        self._hot = 0
        self._cool_n = 0
        self.action = "ok"

    def _is_cool(self, sample: ThermSample) -> bool:
        if sample.celsius is not None:
            return sample.celsius <= self.cool_below_c
        return sample.state not in HOT_STATES

    def observe(self, sample: ThermSample) -> str:
        if is_hot(sample, self.limit_c):
            self._hot += 1
            self._cool_n = 0
            if self._hot >= self.hot_after:
                self.action = "pause"
            else:
                self.action = "backoff"
            return self.action
        if self._is_cool(sample):
            self._cool_n += 1
            self._hot = 0
            if self._cool_n >= self.cool_after:
                self.action = "ok"
            return self.action
        # between the two lines: hold what we were doing
        return self.action


def _objc_thermal_state() -> str | None:
    """NSProcessInfo.thermalState through the ObjC runtime: instant, no root."""
    try:
        import ctypes
        import ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = objc.objc_msgSend
        send.restype = ctypes.c_void_p
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        info = send(objc.objc_getClass(b"NSProcessInfo"),
                    objc.sel_registerName(b"processInfo"))
        if not info:
            return None
        state_send = objc.objc_msgSend
        state_send.restype = ctypes.c_long
        state_send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        return parse_thermal_state(state_send(info, objc.sel_registerName(b"thermalState")))
    except Exception:
        return None


def probe_thermal_state(run: Callable[..., object] | None = None) -> ThermSample:
    """The OS thermal state, no root needed.  Never raises."""
    fast = _objc_thermal_state()
    if fast is not None:
        return ThermSample(state=fast)
    runner = run or subprocess.run
    try:
        out = runner(
            ["swift", "-e", "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)"],
            capture_output=True, text=True, timeout=30,
        )
        return ThermSample(state=parse_thermal_state(getattr(out, "stdout", "")))
    except Exception:
        return ThermSample()


def probe_celsius(run: Callable[..., object] | None = None) -> ThermSample:
    """Die temperature from ``powermetrics`` when it is available (needs root).

    Opt-in only: the guard is useful without it, and a front end should say so
    rather than ask for a password at launch.
    """
    runner = run or subprocess.run
    try:
        out = runner(
            ["powermetrics", "-n", "1", "-i", "1", "--samplers", "smc"],
            capture_output=True, text=True, timeout=15,
        )
        text = getattr(out, "stdout", "") or ""
        for line in text.splitlines():
            if "CPU die temperature" in line:
                return ThermSample(celsius=float(line.split(":")[-1].strip().split()[0]))
    except Exception:
        pass
    return ThermSample()


def apply_action(action: str, pid: int | None, *, dry_run: bool = False,
                 run: Callable[..., object] | None = None) -> str:
    """Carry out one guard action on ``pid``.  Returns the action applied.

    ``backoff`` lowers the process's QoS with ``taskpolicy -b`` (no root, no
    signal); ``pause`` stops it with SIGSTOP and ``ok`` resumes it with
    SIGCONT.  A paused process is not resumed by ``backoff``, so a pause is
    always followed by ``ok``, never by ``backoff``.
    """
    runner = run or subprocess.run
    if pid is None or dry_run:
        return action
    try:
        if action == "backoff":
            runner(["taskpolicy", "-b", "-p", str(int(pid))], capture_output=True, timeout=10)
        elif action == "pause":
            os.kill(int(pid), signal.SIGSTOP)
        elif action == "ok":
            os.kill(int(pid), signal.SIGCONT)
    except Exception:
        return "error"
    return action


def watch(pid: int | None, *, limit_c: float = 95.0, every_s: float = 5.0,
          celsius: bool = False, dry_run: bool = False,
          probe: Callable[[], ThermSample] | None = None,
          sleep: Callable[[float], None] = time.sleep,
          on_action: Callable[[str, ThermSample], None] | None = None) -> None:
    """Poll until stopped; the caller runs this on its own thread."""
    guard = ThermalGuard(limit_c)
    probe_fn = probe or (probe_celsius if celsius else probe_thermal_state)
    while True:
        sample = probe_fn()
        action = guard.observe(sample)
        applied = apply_action(action, pid, dry_run=dry_run)
        if on_action is not None:
            on_action(applied, sample)
        sleep(every_s)


# --- finding the engine ----------------------------------------------------

ENGINE_NAMES = ("strata-engine", "strata-server", "strata-inkling", "strata-metal", "llama-server")


def parse_ps_pids(text: str, names: tuple[str, ...] = ENGINE_NAMES) -> list[int]:
    """Pids of engine processes in ``ps -Ao pid,comm`` output (never the shell or the CLI)."""
    out: list[int] = []
    for line in (text or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        base = os.path.basename(parts[1].strip().split(" ")[0])
        if any(base == n or base.startswith(n + "-") or base.startswith(n + ".") for n in names):
            out.append(pid)
    return out


def find_engine_pids(run: Callable[..., object] | None = None) -> list[int]:
    """The engine's pids right now.  Never raises: a guard that cannot find the engine is silent."""
    runner = run or subprocess.run
    try:
        out = runner(["ps", "-Ao", "pid,comm"], capture_output=True, text=True, timeout=15)
        return parse_ps_pids(getattr(out, "stdout", ""))
    except Exception:
        return []


def guard_engines(limit_c: float = 95.0, *, every_s: float = 5.0, dry_run: bool = False,
                  on_action: Callable[[str, ThermSample], None] | None = None) -> list:
    """One guard thread per engine pid (call after a start).  Returns the threads."""
    import threading

    threads = []
    for pid in find_engine_pids():
        t = threading.Thread(target=watch, args=(pid,), daemon=True,
                             kwargs={"limit_c": limit_c, "every_s": every_s, "dry_run": dry_run,
                                     "on_action": on_action})
        t.start()
        threads.append(t)
    return threads
