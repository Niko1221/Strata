"""What the tuner needs to know about this PC, read without ever raising.

Every probe here is optional: a missing tool or an unreadable file gives ``None`` (or an empty list), never an
exception, because the tuner must still run on a machine whose sensors it cannot read, only with fewer guards.
A guard that cannot read its input says so in the report ("the free graphics memory could not be read"); it does not
pretend the memory was free.

Stdlib only, like the rest of Strata Control.
"""

from __future__ import annotations

import hashlib
import json
import os
from strata_control import machine, native_helpers, sysinfo
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MIB = 1024 * 1024


# --------------------------------------------------------------------------- memory

def memory() -> dict[str, int | None]:
    """System RAM in MiB: ``total`` and ``available`` (what a new process could use without swapping), from strata-machine; both None when
    either is unknown or the program cannot answer (a probe must not raise)."""
    try:
        found = machine.memory()
    except native_helpers.HelperError:
        found = {"total": None, "available": None}
    if found["total"] is None or found["available"] is None:
        return {"total_mib": None, "available_mib": None}
    return {"total_mib": found["total"] // MIB, "available_mib": found["available"] // MIB}


# --------------------------------------------------------------------------- graphics cards

def _run(argv: list[str], timeout: float = 10.0) -> str | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout).stdout
    except Exception:  # noqa: BLE001
        return None


def gpus() -> list[dict[str, Any]]:
    """Graphics cards with their memory: ``name``, ``vram_total_mib``, ``vram_used_mib`` (None when unreadable),
    ``driver``, ``vendor``. NVIDIA through strata-machine (nvidia-smi), AMD through the kernel's sysfs files; Intel and Apple
    report their name only where it is known, and leave the memory unreadable."""
    try:
        nvidia = machine.nvidia()
    except native_helpers.HelperError:
        nvidia = []
    out: list[dict[str, Any]] = [{"vendor": "nvidia", "index": c["index"], "name": c["name"], "vram_total_mib": int(c["memory"]),
                                  "vram_used_mib": int(c["used"]), "driver": c["driver"]}
                                 for c in nvidia if c["memory"] is not None and c["used"] is not None]
    if not out and sys.platform.startswith("linux"):
        base = Path("/sys/class/drm")
        if base.is_dir():
            index = 0
            for card in sorted(base.glob("card[0-9]*")):
                dev = card / "device"
                try:
                    vendor = (dev / "vendor").read_text().strip()
                    total = int((dev / "mem_info_vram_total").read_text()) // MIB
                    used = int((dev / "mem_info_vram_used").read_text()) // MIB
                except (OSError, ValueError):
                    continue
                if vendor != "0x1002":
                    continue
                name = None
                try:
                    name = (dev / "product_name").read_text().strip()
                except OSError:
                    pass
                out.append({"vendor": "amd", "index": index, "name": name or f"AMD GPU {index}",
                            "vram_total_mib": total, "vram_used_mib": used, "driver": None})
                index += 1
    return out


def gpu_used_mib(indexes: list[int] | None = None) -> int | None:
    """Graphics memory in use now, summed over the cards the model runs on (all when ``indexes`` is None)."""
    cards = gpus()
    if not cards:
        return None
    vals = [c["vram_used_mib"] for c in cards if c.get("vram_used_mib") is not None
            and (not indexes or c["index"] in indexes)]
    return sum(vals) if vals else None


# --------------------------------------------------------------------------- processor

def cpu() -> dict[str, Any]:
    """``model``, ``logical`` and ``physical`` thread counts, and ``hybrid`` (performance plus efficiency cores): the name, the P/E cores
    and the sockets as strata-machine reads them. A Mac is named by its brand and counts its cores through sysctl (strata-machine names it
    as setup keys it, by `uname -p`, and the tuner's history keys by the brand)."""
    logical = os.cpu_count() or 1
    try:
        found = machine.cpu()
    except native_helpers.HelperError:
        found = {"name": "", "hybrid": None, "sockets": None}
    model = found["name"] or sysinfo.processor() or sysinfo.machine()
    sockets = found["sockets"]
    physical = sockets[0] * sockets[1] if sockets else None
    if sys.platform == "darwin":
        model = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or model).strip()
        phys = _run(["sysctl", "-n", "hw.physicalcpu"])
        physical = int(phys) if phys and phys.strip().isdigit() else None
    return {"model": model, "logical": logical, "physical": physical, "hybrid": found["hybrid"] is not None}


_last_cpu: tuple[float, int, int] | None = None


def cpu_busy_percent(sample_s: float = 1.0) -> float | None:
    """How busy the whole CPU was over the last ``sample_s`` seconds (0-100), or None when unreadable."""
    def read() -> tuple[int, int] | None:
        try:
            if sys.platform.startswith("linux"):
                f = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
                v = [int(x) for x in f]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                return sum(v), idle
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
                if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                    return None
                q = lambda t: (t.dwHighDateTime << 32) | t.dwLowDateTime  # noqa: E731
                return q(kern) + q(user), q(idle)
        except Exception:  # noqa: BLE001
            return None
        return None

    a = read()
    if a is None:
        return None
    time.sleep(sample_s)
    b = read()
    if b is None or b[0] == a[0]:
        return None
    return round(100.0 * (1.0 - (b[1] - a[1]) / (b[0] - a[0])), 1)


def other_engines(own_pids: set[int] | None = None) -> list[str]:
    """Command lines of Strata engines that this tune did not start (a second engine changes every number)."""
    own = own_pids or set()
    found: list[str] = []
    try:
        if os.name == "nt":
            text = _run(["powershell", "-NoProfile", "-Command",
                         "Get-CimInstance Win32_Process -Filter \"Name='strata.exe'\" | "
                         "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"], timeout=20)
            if text and text.strip():
                data = json.loads(text)
                for row in data if isinstance(data, list) else [data]:
                    if int(row.get("ProcessId", 0)) not in own and "--serve" in (row.get("CommandLine") or ""):
                        found.append((row.get("CommandLine") or "")[:160])
        else:
            text = _run(["ps", "-eo", "pid=,args="]) or ""
            for line in text.splitlines():
                pid_s, _, args = line.strip().partition(" ")
                if pid_s.isdigit() and int(pid_s) not in own and re.search(r"(^|/)strata(\s|$)", args.split(" --serve")[0]) \
                        and " --serve" in args:
                    found.append(args[:160])
    except Exception:  # noqa: BLE001
        pass
    return found


# --------------------------------------------------------------------------- the key a preset is valid for

def _round_down(value: int | None, step: int) -> int | None:
    return None if value is None else value - value % step


def hardware_identity(*, pcie: str | None = None) -> dict[str, Any]:
    """Hardware in two parts. ``hard``: a change means the stored settings may not even start (graphics card,
    memory sizes, processor). ``soft``: a change deserves a short re-check (graphics driver)."""
    cards = gpus()
    mem = memory()
    c = cpu()
    return {
        "hard": {
            "gpus": [{"name": g["name"], "vram_mib": g["vram_total_mib"]} for g in cards],
            "cpu": c["model"], "logical": c["logical"], "physical": c["physical"], "hybrid": c["hybrid"],
            "ram_gib": _round_down((mem["total_mib"] or 0) // 1024 or None, 2),
            "pcie": pcie, "os": sysinfo.system(),
        },
        "soft": {"driver": sorted({g["driver"] for g in cards if g.get("driver")}), "os_release": sysinfo.release()},
    }


def engine_identity(exe: str | os.PathLike[str]) -> dict[str, Any]:
    """The engine build: version, backend, build id and executable SHA-256 from its manifest, plus the manifest's
    ``tuning_epoch`` (bumped when a kernel or default change can move a tuning result)."""
    folder = Path(exe).resolve().parent
    manifest: dict[str, Any] = {}
    try:
        manifest = json.loads((folder / "engine-component.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    sha = None
    for entry in manifest.get("files") or []:
        if entry.get("path") == manifest.get("entrypoint", Path(exe).name):
            sha = entry.get("sha256")
    return {"version": manifest.get("version"), "backend": manifest.get("backend"),
            "build_id": manifest.get("build_id"), "sha256": sha,
            "tuning_epoch": int(manifest.get("tuning_epoch") or 0), "path": str(exe)}


def model_identity(files: list[str | os.PathLike[str]]) -> dict[str, Any]:
    """The model file(s): size and a digest of the head, middle and tail of the first shard (the whole file would
    mean reading tens of gigabytes before every tune)."""
    from strata_control import tune_history
    out: list[dict[str, Any]] = []
    for f in files[:2]:
        ident = tune_history.file_identity(Path(f))
        out.append({"name": Path(f).name, "bytes": ident.get("bytes"), "digest": ident.get("digest"),
                    "method": ident.get("method")})
    first = out[0] if out else {}
    return {"files": out, "sha256_shard1": first.get("digest"), "bytes": first.get("bytes")}


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
