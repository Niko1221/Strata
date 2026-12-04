"""macOS resident-memory planner for the Strata Metal engine.

Pure planning + measurement helpers. No real memory_pressure in tests:
callers inject run/popen/counters/sleep/system/machine. The planner is
opt-in; absence of ui_mac_memory means unchanged launch behavior.
"""
from __future__ import annotations

import platform as _platform
import re
import subprocess
import time as _time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class MemoryPlan:
    mode: str
    target_resident_gb: float
    keep_free_gb: float
    arena_gb: float | None
    system_floor_gb: float
    estimated: bool
    # What competes with the expert arena for the same cap (see apply()).
    context_tokens: int | None = None
    vision: bool | None = None
    notes: tuple[str, ...] = ()


def _darwin_arm64(system: str | None, machine: str | None) -> bool:
    sysname = _platform.system() if system is None else system
    mach = _platform.machine() if machine is None else machine
    return sysname == "Darwin" and mach in ("arm64", "aarch64")


def _arena_cap(ram_gb: float, keep_free_gb: float) -> float:
    return min(0.75 * float(ram_gb), float(ram_gb) - float(keep_free_gb))


def _model_family_skips_tuning(model: str) -> bool:
    name = (model or "").lower()
    return "inkling" in name or "hy4" in name


def _tune_stream(ram_gb: float, model: str) -> tuple[int | None, bool | None, tuple[str, ...]]:
    """Right-size what competes with the expert arena, on Macs where RAM is the limit.

    The arena cap is ``ram - keep_free`` minus everything the process already
    holds.  On a 16 GB Mac a 131072-token context (about 2.3 GiB of KV at the
    Q2_0 geometry) and the vision projector (about 1.2 GiB) together take more
    than the arena would have; the same run then holds a sub-gigabyte arena and
    decodes near 6 tok/s.  32768 tokens of context and no vision leave that RAM
    to the arena.  The person can still ask for more context with a flag.
    """
    if _model_family_skips_tuning(model):
        return None, None, ()
    ram = float(ram_gb)
    if ram > 24.0:
        return None, None, ()
    return 32768, False, (
        "32768-token context leaves the KV cache's spare GiB to the expert arena",
        "vision off: the projector's ~1.2 GiB competes with the expert arena",
    )


def plan(
    ram_gb: float,
    model: str,
    mode: str = "max",
    capability: dict | None = None,
    *,
    system: str | None = None,
    machine: str | None = None,
    arena_gb: float | None = None,
    process_cap_gb: float | None = None,
) -> MemoryPlan | None:
    """Compute a resident-memory plan. Returns None when unsupported."""
    if not _darwin_arm64(system, machine):
        return None
    try:
        ram = float(ram_gb)
    except Exception:
        return None
    if ram < 16.0:
        return None
    if mode not in ("max", "safe"):
        return None

    _ = model, capability  # reserved for model-specific tuning
    if mode == "max":
        keep_free_gb = max(5.0, 0.30 * ram)
        target = 12.0
        # 16 GB owner-approved: target 12.0, do not shrink to 11.
        target_resident_gb = min(target, ram - keep_free_gb) if ram > 16.0 else target
        if ram == 16.0:
            target_resident_gb = 12.0
        default_arena = None
    else:  # safe
        keep_free_gb = max(7.0, 0.15 * ram)
        target = 10.0
        # 16 GB owner-approved safe target is 10.0 (estimated; keep_free still 7.0).
        target_resident_gb = target if ram == 16.0 else min(target, ram - keep_free_gb)
        default_arena = None

    cap = _arena_cap(ram, keep_free_gb)
    if process_cap_gb is not None:
        # A hard process ceiling (the person's, e.g. 7.9 GB on a 16 GB Mac):
        # the engine caps its footprint at RAM - keep, so the ceiling is a floor
        # on what must stay free.  Never below zero.
        try:
            wanted = float(process_cap_gb)
        except Exception:
            wanted = None
        if wanted is not None and wanted > 0:
            keep_free_gb = max(keep_free_gb, round(ram - wanted, 2))
            keep_free_gb = min(keep_free_gb, ram)
            cap = max(0.0, min(cap, ram - keep_free_gb))
            target_resident_gb = min(float(target_resident_gb), cap)
    chosen_arena = default_arena
    if arena_gb is not None:
        try:
            req = float(arena_gb)
        except Exception:
            req = None
        if req is not None:
            # clamp honestly above cap; never above computed cap
            chosen_arena = min(req, cap) if req > 0 else None

    return MemoryPlan(
        mode=mode,
        target_resident_gb=float(target_resident_gb),
        keep_free_gb=float(keep_free_gb),
        arena_gb=float(chosen_arena) if chosen_arena is not None else None,
        system_floor_gb=float(keep_free_gb),
        estimated=True,
    )


def tuned_plan(
    ram_gb: float,
    model: str,
    mode: str = "max",
    capability: dict | None = None,
    *,
    system: str | None = None,
    machine: str | None = None,
    arena_gb: float | None = None,
    process_cap_gb: float | None = None,
) -> MemoryPlan | None:
    """``plan`` plus the launch flags that keep the arena's share of the cap.

    Kept separate so the budget planner's numbers stay exactly what they were:
    a caller opts in to the tuning by asking for it.
    """
    base = plan(
        ram_gb, model, mode, capability,
        system=system, machine=machine, arena_gb=arena_gb,
        process_cap_gb=process_cap_gb,
    )
    if base is None:
        return None
    context_tokens, vision, notes = _tune_stream(float(ram_gb), model)
    base.context_tokens = context_tokens
    base.vision = vision
    base.notes = notes
    return base


def _flag_indices(args: list[Any], names: tuple[str, ...]) -> int:
    """Index of the first of ``names`` in ``args``, or -1."""
    for i, value in enumerate(args):
        if isinstance(value, str) and value in names:
            return i
    return -1


def apply(plan_obj: MemoryPlan, cfg: dict) -> dict:
    """Return a launch-copy with memory env merged. Never mutates cfg."""
    out = dict(cfg)
    # shallow-copy mutable containers we touch
    out_env = dict(cfg.get("env") or {})
    out["env"] = out_env
    if "args" in cfg:
        out["args"] = list(cfg.get("args") or [])
    out_env["STRATA_METAL_KEEP_FREE_GB"] = _fmt_gb(plan_obj.keep_free_gb)
    if plan_obj.arena_gb is not None:
        out_env["STRATA_METAL_ARENA_GB"] = _fmt_gb(plan_obj.arena_gb)
    else:
        out_env.pop("STRATA_METAL_ARENA_GB", None)

    # A bigger arena only helps if the things beside it stop eating the cap.
    # An explicit flag from the person always wins.
    args = out.get("args")
    if args is not None:
        if plan_obj.context_tokens is not None and _flag_indices(
            args, ("--max-context", "--ctx-size", "-c")
        ) < 0:
            args.extend(["--max-context", str(int(plan_obj.context_tokens))])
        if plan_obj.vision is False and _flag_indices(args, ("--vision",)) < 0:
            args.extend(["--vision", "off"])
    return out


def _fmt_gb(value: float) -> str:
    v = float(value)
    if v.is_integer():
        return "%.1f" % v
    return ("%.6f" % v).rstrip("0").rstrip(".")


def _run(run_fn: Callable[..., Any] | None, argv: list[str]) -> Any:
    fn = run_fn or subprocess.run
    return fn(argv, capture_output=True, text=True, timeout=15)


def _parse_rss_gb(stdout: str) -> float | None:
    try:
        raw = stdout.strip().splitlines()[0].strip()
    except Exception:
        return None
    if not raw:
        return None
    try:
        kb = float(raw)
    except Exception:
        return None
    if kb < 0:
        return None
    return kb / (1024.0 * 1024.0)


def _parse_footprint_gb(stdout: str) -> float | None:
    # vmmap -summary: "Physical footprint:         11.8G"
    for line in stdout.splitlines():
        if "Physical footprint:" in line and "peak" not in line.lower():
            m = re.search(r"Physical footprint:\s*([0-9.]+)\s*([KMGTP])", line, re.I)
            if not m:
                continue
            val = float(m.group(1))
            unit = m.group(2).upper()
            mult = {"K": 1 / (1024 * 1024), "M": 1 / 1024, "G": 1.0, "T": 1024.0, "P": 1024.0 * 1024.0}
            return val * mult.get(unit, 1.0)
    return None


def _parse_compressor_pages(stdout: str) -> int | None:
    for line in stdout.splitlines():
        if "Pages occupied by compressor" in line:
            m = re.search(r"(\d+)", line)
            if m:
                try:
                    return int(m.group(1))
                except Exception:
                    return None
    return None


def _parse_swap_used_gb(stdout: str) -> float | None:
    # sysctl vm.swapusage: used = 512.00M
    m = re.search(r"used\s*=\s*([0-9.]+)\s*([KMGTP])", stdout, re.I)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except Exception:
        return None
    unit = m.group(2).upper()
    mult = {"K": 1 / (1024 * 1024), "M": 1 / 1024, "G": 1.0, "T": 1024.0, "P": 1024.0 * 1024.0}
    return val * mult.get(unit, 1.0)


def measure(pid: int, *, run: Callable[..., Any] | None = None) -> dict:
    """Measure resident memory and swap/compressor counters. Defensive."""
    out = {
        "rss_gb": None,
        "phys_footprint_gb": None,
        "swap_used_gb": None,
        "compressor_pages": None,
    }
    try:
        p = _run(run, ["ps", "-o", "rss=", "-p", str(int(pid))])
        stdout = getattr(p, "stdout", "") or ""
        out["rss_gb"] = _parse_rss_gb(stdout)
    except Exception:
        pass
    try:
        p = _run(run, ["vmmap", "-summary", str(int(pid))])
        stdout = getattr(p, "stdout", "") or ""
        out["phys_footprint_gb"] = _parse_footprint_gb(stdout)
    except Exception:
        pass
    try:
        p = _run(run, ["vm_stat"])
        stdout = getattr(p, "stdout", "") or ""
        out["compressor_pages"] = _parse_compressor_pages(stdout)
    except Exception:
        pass
    try:
        p = _run(run, ["sysctl", "vm.swapusage"])
        stdout = getattr(p, "stdout", "") or ""
        out["swap_used_gb"] = _parse_swap_used_gb(stdout)
    except Exception:
        pass
    return out


def _read_counters(*, run: Callable[..., Any] | None = None) -> dict:
    # best-effort counters for pressure reporting
    c = {"swap_used_gb": None, "compressor_pages": None, "pageouts": None}
    try:
        p = _run(run, ["sysctl", "vm.swapusage"])
        c["swap_used_gb"] = _parse_swap_used_gb(getattr(p, "stdout", "") or "")
    except Exception:
        pass
    try:
        p = _run(run, ["vm_stat"])
        stdout = getattr(p, "stdout", "") or ""
        c["compressor_pages"] = _parse_compressor_pages(stdout)
        m = re.search(r"Pageouts:\s*(\d+)", stdout)
        if m:
            c["pageouts"] = int(m.group(1))
    except Exception:
        pass
    return c


def pressure(
    plan_obj: MemoryPlan,
    timeout_s: float = 30.0,
    *,
    popen: Callable[..., Any] | None = None,
    run: Callable[..., Any] | None = None,
    counters: Callable[..., Any] | None = None,
    system: str | None = None,
    sleep: Callable[[float], None] | None = None,
) -> dict:
    """Run memory_pressure -l warn -Q on Darwin with hard timeout."""
    sysname = _platform.system() if system is None else system
    if sysname != "Darwin":
        return {"ran": False, "reason": "unsupported_platform"}
    _ = plan_obj
    counter_fn = counters or (lambda run=None: _read_counters(run=run))
    sleep_fn = sleep or _time.sleep
    before = counter_fn(run=run)
    popen_fn = popen or subprocess.Popen
    argv = ["/usr/bin/memory_pressure", "-l", "warn", "-Q"]
    proc = popen_fn(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    timed_out = False
    deadline = _time.monotonic() + max(0.0, float(timeout_s))
    try:
        while True:
            try:
                if proc.poll() is not None:
                    break
            except Exception:
                break
            if _time.monotonic() >= deadline:
                timed_out = True
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        pass
                break
            sleep_fn(0.05)
        if not timed_out:
            try:
                proc.wait(timeout=0)
            except Exception:
                pass
    finally:
        after = counter_fn(run=run)
    return {
        "ran": True,
        "timed_out": timed_out,
        "argv": argv,
        "before": before,
        "after": after,
    }
