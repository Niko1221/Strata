#!/usr/bin/env python3
"""Fail-closed local and fleet-wide admission for Strata model dispatch."""
from pathlib import Path
import math
import subprocess


LOCAL_MIN_AVAILABLE_KIB = 12 * 1024 * 1024
LOCAL_MIN_FREE_SWAP_KIB = 2 * 1024 * 1024
LOCAL_MIN_FREE_SWAP_FRACTION = 0.20
LOCAL_MEMORY_PSI_LIMIT = 1.0
LOCAL_IO_PSI_LIMIT = 5.0
REMOTE_GUARD = "/home/scott/.local/libexec/fleet-launch-pressure-guard-v1.py"


class AdmissionError(RuntimeError):
    """A resource or fleet-wide admission prerequisite is not satisfied."""


def _full_psi(data):
    rows = [line.split() for line in data.splitlines() if line.startswith("full ")]
    if len(rows) != 1:
        raise ValueError("missing or ambiguous full PSI row")
    values = dict(item.split("=", 1) for item in rows[0][1:])
    result = tuple(float(values[key]) for key in ("avg10", "avg60"))
    if any(not math.isfinite(value) or not 0 <= value <= 100 for value in result):
        raise ValueError("invalid full PSI value")
    return max(result)


def local_guard(meminfo=None, memory_pressure=None, io_pressure=None):
    """Require local inference-host capacity before considering remote admission."""
    try:
        meminfo = Path("/proc/meminfo").read_text() if meminfo is None else meminfo
        memory_pressure = Path("/proc/pressure/memory").read_text() if memory_pressure is None else memory_pressure
        io_pressure = Path("/proc/pressure/io").read_text() if io_pressure is None else io_pressure
        values = {}
        for line in meminfo.splitlines():
            key, separator, value = line.partition(":")
            if separator and key in ("MemAvailable", "SwapTotal", "SwapFree"):
                if key in values:
                    raise ValueError("duplicate local memory metric")
                values[key] = int(value.split()[0])
        available, total, free = (values[key] for key in ("MemAvailable", "SwapTotal", "SwapFree"))
        if available < 0 or total <= 0 or not 0 <= free <= total:
            raise ValueError("invalid local memory capacity")
        memory_psi = _full_psi(memory_pressure)
        io_psi = _full_psi(io_pressure)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise AdmissionError("local inference host resource metrics unavailable") from exc

    if available < LOCAL_MIN_AVAILABLE_KIB:
        raise AdmissionError("local inference host RAM reserve low")
    if free < max(LOCAL_MIN_FREE_SWAP_KIB, total * LOCAL_MIN_FREE_SWAP_FRACTION):
        raise AdmissionError("local inference host swap reserve low")
    if memory_psi >= LOCAL_MEMORY_PSI_LIMIT:
        raise AdmissionError("local inference host memory pressure high")
    if io_psi >= LOCAL_IO_PSI_LIMIT:
        raise AdmissionError("local inference host I/O pressure high")
    return {
        "mem_available_kib": available,
        "swap_free_kib": free,
        "swap_total_kib": total,
        "memory_psi_full_avg10_avg60": memory_psi,
        "io_psi_full_avg10_avg60": io_psi,
    }


def guard(*, ssh_target, known_hosts):
    """Check this host first, then independently check X1-370 fleet pressure."""
    local = local_guard()
    command = [
        "/usr/bin/ssh", "-F", "/dev/null", "-o", "HostKeyAlias=x1-370", "-o",
        "UserKnownHostsFile=" + known_hosts, "-o", "BatchMode=yes", "-o",
        "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=4", "-T", ssh_target,
        "/usr/bin/python3", REMOTE_GUARD,
    ]
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=8, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdmissionError("x1-370 fleet pressure guard unavailable") from exc
    if result.returncode:
        raise AdmissionError("x1-370 fleet pressure guard held")
    return local
