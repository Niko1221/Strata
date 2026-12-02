"""Where the SERVER process runs beside the engine (MOD_PLAN.md "Product health 2026-12-01", LEADS.md Part Z, spec 800).

The engine pins its pool workers (one logical CPU per physical core) and its host thread, and spins them at 100%.  The Python server (HTTP
threads, the engine reader thread, the status page, log followers, MCP and image helpers) has no placement: the scheduler may put it on a
pool worker's CPU and the worker waits for it.  `STRATA_SERVER_CPUS` moves the server's own threads away (Linux only, default OFF, no
output depends on it):

    STRATA_SERVER_CPUS=off          (default) nothing changes
    STRATA_SERVER_CPUS=auto         the SMT siblings of the engine's host core (the engine's own `--aux-cpus auto` rule: never a CPU that
                                    shares a core with a pool worker); nothing is done when the machine has none
    STRATA_SERVER_CPUS=24,26-27     this list, minus nothing: it is taken as given

The ENGINE must not inherit it: the engine builds its pool from the CPUs it may use.  `engine_cpus()` is the set the server was allowed
before the move; `StrataEngine` restores it in the child (preexec) so the engine sees what it saw before.  Nice is deliberately not offered:
a child inherits it and cannot lower it again without privileges.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_engine_cpus: set[int] | None = None        # what this process was allowed before apply() moved it (None: not moved)


def engine_cpus() -> set[int] | None:
    return _engine_cpus


def parse_cpu_list(text: str) -> set[int]:
    """'24,26-27' -> {24, 26, 27}.  ValueError on anything else."""
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        a = int(lo)
        b = int(hi) if sep else a
        if a < 0 or b < a:
            raise ValueError(f"bad CPU range {part!r}")
        out.update(range(a, b + 1))
    return out


def host_siblings(allowed: set[int], sys_root: Path = Path("/sys")) -> set[int]:
    """The SMT siblings of the core the engine's host thread takes (the lowest allowed CPU's core), minus that CPU."""
    if not allowed:
        return set()
    cores: dict[tuple[int, int], list[int]] = {}
    for cpu in sorted(allowed):
        topo = sys_root / "devices/system/cpu" / f"cpu{cpu}" / "topology"
        try:
            key = (int((topo / "physical_package_id").read_text()), int((topo / "core_id").read_text()))
        except (OSError, ValueError):
            return set()                         # no topology: do nothing rather than guess
        cores.setdefault(key, []).append(cpu)
    host = min(allowed)
    for cpus in cores.values():
        if host in cpus:
            return {c for c in cpus if c != host}
    return set()


def plan(spec: str | None, allowed: set[int], sys_root: Path = Path("/sys")) -> tuple[set[int], str]:
    """(the CPUs for the server, why).  An empty set means: change nothing."""
    s = (spec or "").strip().lower()
    if s in ("", "0", "off", "no", "false"):
        return set(), "off"
    if s in ("auto", "1", "on", "yes", "true"):
        got = host_siblings(allowed, sys_root)
        return got, ("auto: the SMT siblings of the host core" if got else "auto: no spare SMT sibling of the host core, nothing moved")
    try:
        want = parse_cpu_list(s)
    except ValueError as error:
        return set(), f"ignored ({error})"
    use = want & allowed
    if not use:
        return set(), "ignored (none of the listed CPUs is allowed for this process)"
    return use, "list"


def _tids() -> list[int]:
    try:
        return [int(t) for t in os.listdir("/proc/self/task") if t.isdigit()]
    except OSError:
        return [0]


def apply(spec: str | None = None, env: dict | None = None, say=None) -> set[int]:
    """Move every thread of this process onto the planned CPUs (Linux).  Returns the set used (empty: nothing moved).  New threads and
    child processes inherit it from the creating thread."""
    global _engine_cpus
    spec = (env if env is not None else os.environ).get("STRATA_SERVER_CPUS") if spec is None else spec
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        return set()
    allowed = set(os.sched_getaffinity(0))
    use, why = plan(spec, allowed)
    if why != "off":
        line = f"[strata] server placement: STRATA_SERVER_CPUS={spec}: {why}" + (f" -> CPUs {sorted(use)}" if use else "")
        (say or (lambda m: print(m, flush=True)))(line)
    if not use:
        return set()
    moved = 0
    for tid in _tids():
        try:
            os.sched_setaffinity(tid, use)
            moved += 1
        except OSError:
            pass
    if moved:
        _engine_cpus = allowed
    return use if moved else set()
