"""Facts about this computer, read by the Rust program strata-machine (terminal/crates/strata-machine)."""

from __future__ import annotations

from strata_control import native_helpers

_MEMORY = ("total", "available", "limit")
_ISA = ("avx512", "avx2", "avx", "sse42")
_PAIRS = ("hybrid", "sockets")
_CARD_TEXT = ("name", "compute_cap", "driver")
_CARD_MIB = ("memory", "free", "used")
_LINK = ("gen", "gpu_gen", "host_gen", "width", "max_width")
_AMD_MEMORY = ("vram", "gtt")
_CONTROLLER = ("name", "pnp", "ram", "driver", "res")
_DRIVER_TEXT = ("description", "device", "version")


def _valid_memory(value: object) -> bool:
    return isinstance(value, dict) and set(value) == set(_MEMORY) and \
        all(v is None or (type(v) is int and v >= 0) for v in value.values())


def _valid_pair(value: object) -> bool:
    return value is None or (isinstance(value, list) and len(value) == 2 and all(type(v) is int and v > 0 for v in value))


def _valid_cpu(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"name", *_ISA, *_PAIRS} and type(value["name"]) is str and \
        all(type(value[k]) is bool for k in _ISA) and all(_valid_pair(value[k]) for k in _PAIRS)


def _number(value: object) -> bool:
    return type(value) in (int, float)


def _valid_cards(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(c, dict) and set(c) == {"index", *_CARD_TEXT, *_CARD_MIB} and type(c["index"]) is int and c["index"] >= 0 and
        all(type(c[k]) is str for k in _CARD_TEXT) and all(c[k] is None or _number(c[k]) for k in _CARD_MIB) for c in value)


def _valid_link(value: object) -> bool:
    return value is None or (isinstance(value, dict) and set(value) == set(_LINK) and all(type(value[k]) is int for k in _LINK))


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid_amd(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(g, dict) and set(g) == {"arch", "simds", "product", "pci_id", *_AMD_MEMORY} and type(g["arch"]) is str and
        _count(g["simds"]) and (g["product"] is None or type(g["product"]) is str) and all(g[k] is None or _count(g[k]) for k in
                                                                                             ("pci_id", *_AMD_MEMORY)) for g in value)


def _valid_amd_pci(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(d, dict) and set(d) == {"pci_id", *_AMD_MEMORY} and _count(d["pci_id"]) and
        all(d[k] is None or _count(d[k]) for k in _AMD_MEMORY) for d in value)


def _valid_controllers(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(c, dict) and set(c) == set(_CONTROLLER) and all(type(c[k]) is str for k in ("name", "pnp", "driver")) and
        _count(c["ram"]) and _count(c["res"]) for c in value)


def _valid_drivers(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(d, dict) and set(d) == {"memory", *_DRIVER_TEXT} and all(d[k] is None or type(d[k]) is str for k in _DRIVER_TEXT)
        and (d["memory"] is None or _count(d["memory"])) for d in value)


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


def nvidia() -> list[dict]:
    """The NVIDIA cards nvidia-smi lists (none without it), in its order (by PCI bus, the order the engine is told to use): `index`,
    `name`, `memory`, `free` and `used` in MiB (None when it gives no figure: a DGX Spark's GB10 has no memory.total, an older nvidia-smi no
    memory.free; what the driver keeps for itself is neither free nor used), `compute_cap` ("8.9") and `driver`.
    native_helpers.HelperError when strata-machine is missing or broken."""
    return native_helpers.call("machine", "nvidia", [], validate=_valid_cards)


def nvidia_display(index: int) -> bool:
    """Whether NVIDIA card `index` draws a desktop: display_active, and on Windows (where it stays Disabled) more than 400 MiB used."""
    return native_helpers.call("machine", "nvidia-display", [index], validate=lambda v: type(v) is bool)


def nvidia_mode(index: int) -> str:
    """NVIDIA card `index`'s compute mode ("Default", "Exclusive_Process", ...); "" when nvidia-smi does not say."""
    return native_helpers.call("machine", "nvidia-mode", [index], validate=lambda v: type(v) is str)


def nvidia_link(index: int) -> dict | None:
    """NVIDIA card `index`'s PCIe link: `gen` (the generation card and board both run), `gpu_gen`, `host_gen`, `width` (lanes now) and
    `max_width`; None when nvidia-smi does not give it."""
    found = native_helpers.call("machine", "nvidia-link", [index], validate=_valid_link)
    return None if found is None else {k: found[k] for k in _LINK}


def amd(sysfs: str = "/sys") -> list[dict]:
    """The AMD GPUs of the kernel's KFD topology under `sysfs` (the amdgpu driver, no ROCm needed), numbered as HIP numbers them:
    the GPU nodes in order, the CPU nodes left out. `arch` ("gfx1151"), `simds` (two per compute unit), `product` (the driver's
    product_name, None when empty), `vram` and `gtt` in bytes and `pci_id` (None when unreadable). native_helpers.HelperError when
    strata-machine is missing or broken."""
    return native_helpers.call("machine", "amd", [sysfs], validate=_valid_amd)


def amd_pci(sysfs: str = "/sys") -> list[dict]:
    """The AMD display devices of class/drm/card*/device under `sysfs`, in the cards' name order: `pci_id`, `vram` and `gtt` in bytes
    (None when unreadable)."""
    return native_helpers.call("machine", "amd-pci", [sysfs], validate=_valid_amd_pci)


def video_controllers() -> list[dict]:
    """Windows' display adapters as Win32_VideoController lists them, from one PowerShell start (none without PowerShell): `name`, `pnp`
    (PNPDeviceID), `ram` (AdapterRAM bytes, 0 = unknown), `driver` (DriverVersion) and `res` (CurrentHorizontalResolution, 0 = no
    monitor on it)."""
    found = native_helpers.call("machine", "video-controllers", [], validate=_valid_controllers)
    return [{k: c[k] for k in _CONTROLLER} for c in found]


def display_drivers() -> list[dict]:
    """The driver instances of Windows' display-class registry key (none elsewhere): `description` (DriverDesc), `device`
    (MatchingDeviceId), `memory` (HardwareInformation.qwMemorySize in bytes, the figure past 4 GiB) and `version` (DriverVersion), each
    None when unreadable."""
    return native_helpers.call("machine", "display-drivers", [], validate=_valid_drivers)
