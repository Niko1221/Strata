"""Facts about this computer, read by the Rust program strata-machine (terminal/crates/strata-machine)."""

from __future__ import annotations

from strata_control import native_helpers

_MEMORY = ("total", "available", "limit")
_ISA = ("avx512", "avx2", "avx", "sse42")
_PAIRS = ("hybrid", "sockets")


def _valid_memory(value: object) -> bool:
    return isinstance(value, dict) and set(value) == set(_MEMORY) and \
        all(v is None or (type(v) is int and v >= 0) for v in value.values())


def _valid_pair(value: object) -> bool:
    return value is None or (isinstance(value, list) and len(value) == 2 and all(type(v) is int and v > 0 for v in value))


def _valid_cpu(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"name", *_ISA, *_PAIRS} and type(value["name"]) is str and \
        all(type(value[k]) is bool for k in _ISA) and all(_valid_pair(value[k]) for k in _PAIRS)


def memory() -> dict[str, int | None]:
    """RAM in bytes. `total`: what this process can have (inside a Linux container, its memory limit when that is below the machine's
    RAM). `available`: what a new process could use now without swapping (inside a container, the limit less the group's usage, with clean
    file cache counted as free, as the engine's memory guard counts it). `limit`: the smallest cgroup memory limit on this process. None for
    a figure the system does not give. native_helpers.HelperError when strata-machine is missing or broken."""
    return native_helpers.call("machine", "memory", [], validate=_valid_memory)


def cpu() -> dict:
    """The processor. `name`: as /proc/cpuinfo, lscpu or `uname -p` name it, on Windows the registry's ProcessorNameString. `avx512`
    (F, BW, VL, VNNI and VBMI: everything the fast AVX-512 kernels use), `avx2`, `avx` and `sse42` (SSE4.2 and POPCNT): what CPUID says
    with the OS saving the registers, as the engine asks. `hybrid`: (performance cores, efficiency cores) of a hybrid CPU from Linux's PMU
    lists and cpu_capacity, None when the cores are all alike or Linux does not say. `sockets`: (sockets, physical cores of the smallest
    one) from Linux's topology files, else None. native_helpers.HelperError when strata-machine is missing or broken."""
    found = native_helpers.call("machine", "cpu", [], validate=_valid_cpu)
    return {**found, **{k: None if found[k] is None else tuple(found[k]) for k in _PAIRS}}
