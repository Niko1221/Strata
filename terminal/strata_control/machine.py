"""Facts about this computer, read by the Rust program strata-machine (terminal/crates/strata-machine)."""

from __future__ import annotations

from strata_control import native_helpers

_MEMORY = ("total", "available", "limit")


def _valid_memory(value: object) -> bool:
    return isinstance(value, dict) and set(value) == set(_MEMORY) and \
        all(v is None or (type(v) is int and v >= 0) for v in value.values())


def memory() -> dict[str, int | None]:
    """RAM in bytes. `total`: what this process can have (inside a Linux container, its memory limit when that is below the machine's
    RAM). `available`: what a new process could use now without swapping (inside a container, the limit less the group's usage, with clean
    file cache counted as free, as the engine's memory guard counts it). `limit`: the smallest cgroup memory limit on this process. None for
    a figure the system does not give. native_helpers.HelperError when strata-machine is missing or broken."""
    return native_helpers.call("machine", "memory", [], validate=_valid_memory)
