"""This machine: graphics cards, processor, memory and system, and how much of each is in use right now.

AMD cards (Linux) are read from the kernel driver's files, the same places Strata's own setup reads, so no ROCm tools
are needed:  /sys/class/kfd/kfd/topology/nodes (the cards in the order the HIP runtime numbers them, their
architecture) and /sys/class/drm/renderD<N>/device (memory, load, temperature, power, the PCIe link, attached
screens).  NVIDIA cards come from nvidia-smi.  Every reading is best effort: a file that cannot be read leaves that
value None and never stops the app.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1 << 30
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
DRM = Path("/sys/class/drm")
AMDGPU_IDS = (Path("/usr/share/libdrm/amdgpu.ids"), Path("/opt/amdgpu/share/libdrm/amdgpu.ids"), Path("/usr/share/amdgpu.ids"))

#: names for the cards Strata's engines run when the system has no amdgpu.ids: (PCI device id, revision) -> name
AMD_NAMES = {
    (0x73BF, 0xC0): "AMD Radeon RX 6900 XT", (0x73BF, 0xC1): "AMD Radeon RX 6800 XT", (0x73BF, 0xC3): "AMD Radeon RX 6800",
    (0x73A5, 0xC0): "AMD Radeon RX 6950 XT", (0x73AF, 0xC0): "AMD Radeon RX 6900 XT", (0x73DF, 0xC1): "AMD Radeon RX 6700 XT",
    (0x73DF, 0xC5): "AMD Radeon RX 6700 XT", (0x73DF, 0xD5): "AMD Radeon RX 6750 XT", (0x73FF, 0xC1): "AMD Radeon RX 6600 XT",
    (0x744C, 0xC8): "AMD Radeon RX 7900 XTX", (0x744C, 0xCC): "AMD Radeon RX 7900 XT", (0x744C, 0xCE): "AMD Radeon RX 7900 GRE",
    (0x7550, 0xC0): "AMD Radeon RX 9070 XT", (0x7550, 0xC3): "AMD Radeon RX 9070", (0x7551, 0xC0): "AMD Radeon AI PRO R9700",
}
AMD_FAMILY_NAMES = {0x73BF: "AMD Radeon RX 6800 / 6900 series (Navi 21)", 0x73DF: "AMD Radeon RX 6700 series (Navi 22)",
                    0x744C: "AMD Radeon RX 7900 series (Navi 31)", 0x7550: "AMD Radeon RX 9070 series", 0x73A5: "AMD Radeon RX 6950 XT"}
INTEGRATED_ARCHS = {"gfx1035", "gfx1036", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c", "gfx902", "gfx1013"}
#: PCIe transfer rate per lane in GB/s after encoding, by GT/s
PCIE_LANE_GBS = {2.5: 0.25, 5.0: 0.5, 8.0: 0.985, 16.0: 1.969, 32.0: 3.938, 64.0: 7.563}
PCIE_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}


@dataclass
class Gpu:
    index: int                        # as the engine numbers it (HIP: kernel topology order; CUDA: nvidia-smi order)
    vendor: str                       # amd | nvidia
    name: str
    arch: str | None = None
    vram_total: int = 0               # bytes
    vram_used: int | None = None
    busy_pct: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    power_cap_w: float | None = None
    clock_mhz: int | None = None
    mem_clock_mhz: int | None = None
    pci: str | None = None
    link_speed_gts: float | None = None
    link_width: int | None = None
    display: bool = False             # drives a screen
    integrated: bool = False
    compute_units: int = 0
    perf_level: str | None = None     # amdgpu power_dpm_force_performance_level
    device_dir: Path | None = None

    @property
    def vram_total_gib(self) -> float:
        return self.vram_total / GIB

    @property
    def vram_free(self) -> int | None:
        return None if self.vram_used is None else max(0, self.vram_total - self.vram_used)

    @property
    def link(self) -> str | None:
        if not self.link_speed_gts or not self.link_width:
            return None
        gen = PCIE_GEN.get(self.link_speed_gts)
        return f"PCIe {gen}.0 x{self.link_width}" if gen else f"{self.link_speed_gts:g} GT/s x{self.link_width}"

    @property
    def link_gbs(self) -> float | None:
        if not self.link_speed_gts or not self.link_width:
            return None
        return PCIE_LANE_GBS.get(self.link_speed_gts, self.link_speed_gts / 8.0) * self.link_width

    @property
    def short(self) -> str:
        return f"GPU{self.index} {self.name.replace('AMD Radeon ', '').replace('NVIDIA GeForce ', '')}"


@dataclass
class Cpu:
    name: str = "unknown processor"
    cores: int = 0
    threads: int = 0
    avx2: bool = False
    avx512: bool = False
    mhz: float | None = None
    usage_pct: float | None = None


@dataclass
class Memory:
    total: int = 0
    available: int = 0
    swap_total: int = 0
    swap_used: int = 0
    memlock_limit: int | None = None   # RLIMIT_MEMLOCK in bytes (None: unlimited)

    @property
    def total_gib(self) -> float:
        return self.total / GIB

    @property
    def used(self) -> int:
        return max(0, self.total - self.available)


@dataclass
class Hardware:
    system: str
    system_name: str
    kernel: str
    desktop: str | None
    hostname: str
    cpu: Cpu
    memory: Memory
    gpus: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    detected_at: float = field(default_factory=time.time)

    @property
    def backend(self) -> str:
        """hip | cuda | metal | cpu: the engine build this machine needs (AMD when there is no NVIDIA card)."""
        if any(g.vendor == "nvidia" for g in self.gpus):
            return "cuda"
        if any(g.vendor == "amd" and not g.integrated for g in self.gpus):
            return "hip"
        if platform.system() == "Darwin":
            return "metal"
        if any(g.vendor == "amd" for g in self.gpus):
            return "hip"
        return "cpu"

    def usable_gpus(self) -> list:
        """The cards a model should run on: discrete cards of the backend's maker (integrated chips only when there is nothing else)."""
        be = self.backend
        maker = {"hip": "amd", "cuda": "nvidia"}.get(be)
        cards = [g for g in self.gpus if g.vendor == maker]
        discrete = [g for g in cards if not g.integrated]
        return discrete or cards

    def gpu(self, index: int) -> Gpu | None:
        return next((g for g in self.gpus if g.index == index), None)


# ------------------------------------------------------------------------------------------------ small readers
def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _int(path: Path) -> int | None:
    text = _read(path)
    try:
        return int(text, 0) if text is not None else None
    except ValueError:
        return None


def _props(path: Path) -> dict:
    out = {}
    for line in (_read(path) or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1].strip()
    return out


def _amdgpu_ids() -> dict:
    for p in AMDGPU_IDS:
        text = _read(p)
        if not text:
            continue
        out = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = [x.strip() for x in line.split(",", 2)]
            if len(parts) == 3:
                try:
                    out[(int(parts[0], 16), int(parts[1], 16))] = parts[2]
                except ValueError:
                    continue
        if out:
            return out
    return {}


_IDS_CACHE: dict | None = None


def amd_name(device: int | None, revision: int | None) -> str:
    global _IDS_CACHE
    if _IDS_CACHE is None:
        _IDS_CACHE = _amdgpu_ids()
    if device is not None and revision is not None:
        name = _IDS_CACHE.get((device, revision)) or AMD_NAMES.get((device, revision))
        if name:
            return name if name.upper().startswith("AMD") else f"AMD {name}"
    if device is not None and device in AMD_FAMILY_NAMES:
        return AMD_FAMILY_NAMES[device]
    return f"AMD graphics card (PCI device {device:04x})" if device is not None else "AMD graphics card"


def _link(device_dir: Path) -> tuple[float | None, int | None]:
    """The slowest PCIe link between the card and the processor: the card's own link and every bridge above it (a Radeon has its own
    switch inside, so the card's link says 16 GT/s x16 whatever slot it is in; the bridge above it says what the slot gives)."""
    best_speed, best_width = None, None
    try:
        node = device_dir.resolve()
    except OSError:
        return None, None
    for _ in range(4):
        speed_text = _read(node / "current_link_speed")
        width = _int(node / "current_link_width")
        if speed_text and width:
            m = re.match(r"([\d.]+)\s*GT/s", speed_text)
            if m:
                speed = float(m.group(1))
                if best_speed is None or (speed * width) < (best_speed * best_width):
                    best_speed, best_width = speed, width
        node = node.parent
        if not re.match(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$", node.name):
            break
    return best_speed, best_width


def _hwmon(device_dir: Path) -> dict:
    out = {}
    try:
        mons = sorted((device_dir / "hwmon").iterdir())
    except OSError:
        return out
    for mon in mons:
        for key, name, scale in (("temp_c", "temp1_input", 1000.0), ("temp_junction_c", "temp2_input", 1000.0),
                                 ("power_w", "power1_average", 1e6), ("power_w", "power1_input", 1e6), ("power_cap_w", "power1_cap", 1e6)):
            if key in out:
                continue
            value = _int(mon / name)
            if value is not None:
                out[key] = value / scale
    return out


def _clock(path: Path) -> int | None:
    for line in (_read(path) or "").splitlines():
        if line.rstrip().endswith("*"):
            m = re.search(r"(\d+)\s*Mhz", line, re.I)
            if m:
                return int(m.group(1))
    return None


def _drm_cards_with_screens() -> set:
    """The PCI addresses of the cards that drive a connected screen."""
    out = set()
    try:
        for conn in DRM.iterdir():
            if "-" not in conn.name or not conn.name.startswith("card"):
                continue
            if _read(conn / "status") == "connected":
                card = DRM / conn.name.split("-", 1)[0]
                try:
                    out.add((card / "device").resolve().name)
                except OSError:
                    continue
    except OSError:
        pass
    return out


# ------------------------------------------------------------------------------------------------ AMD
def amd_cards() -> list:
    try:
        nodes = sorted((n for n in KFD_NODES.iterdir() if n.name.isdigit()), key=lambda n: int(n.name))
    except OSError:
        return []
    screens = _drm_cards_with_screens()
    cards = []
    for node in nodes:
        props = _props(node / "properties")
        try:
            version = int(props.get("gfx_target_version", "0"))
            simd = int(props.get("simd_count", "0"))
        except ValueError:
            continue
        if version <= 0 or simd <= 0:
            continue
        arch = f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"
        simd_per_cu = int(props.get("simd_per_cu", "0") or 0)
        g = Gpu(index=len(cards), vendor="amd", name="AMD graphics card", arch=arch, compute_units=simd // simd_per_cu if simd_per_cu else 0)
        g.integrated = arch in INTEGRATED_ARCHS
        minor = props.get("drm_render_minor")
        dev = DRM / f"renderD{minor}" / "device" if minor else None
        if dev is not None and dev.exists():
            g.device_dir = dev
            device_id, revision = _int(dev / "device"), _int(dev / "revision")
            g.name = amd_name(device_id, revision)
            try:
                g.pci = dev.resolve().name
            except OSError:
                g.pci = None
            g.vram_total = _int(dev / "mem_info_vram_total") or 0
            g.link_speed_gts, g.link_width = _link(dev)
            g.display = bool(g.pci and g.pci in screens)
        if not g.vram_total:
            total = 0
            try:
                for bank in sorted((node / "mem_banks").iterdir()):
                    b = _props(bank / "properties")
                    if b.get("heap_type") in ("1", "2"):
                        total += int(b.get("size_in_bytes", "0") or 0)
            except (OSError, ValueError):
                pass
            g.vram_total = total
        sample_gpu(g)
        cards.append(g)
    return cards


def sample_gpu(g: Gpu) -> Gpu:
    """The card's live values (memory in use, load, temperature, power, clocks)."""
    if g.vendor == "amd" and g.device_dir is not None:
        d = g.device_dir
        used = _int(d / "mem_info_vram_used")
        g.vram_used = used if used is not None else g.vram_used
        busy = _int(d / "gpu_busy_percent")
        g.busy_pct = float(busy) if busy is not None else None
        mon = _hwmon(d)
        g.temp_c = mon.get("temp_junction_c") or mon.get("temp_c")
        g.power_w = mon.get("power_w")
        g.power_cap_w = mon.get("power_cap_w")
        g.clock_mhz = _clock(d / "pp_dpm_sclk")
        g.mem_clock_mhz = _clock(d / "pp_dpm_mclk")
        g.perf_level = _read(d / "power_dpm_force_performance_level")
    return g


# ------------------------------------------------------------------------------------------------ NVIDIA
NV_FIELDS = ("index", "name", "memory.total", "memory.used", "utilization.gpu", "temperature.gpu", "power.draw", "power.limit", "pci.bus_id",
             "pcie.link.gen.current", "pcie.link.width.current", "display_active", "clocks.sm", "clocks.mem")


def nvidia_cards(timeout: float = 5.0) -> list:
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        done = subprocess.run([tool, f"--query-gpu={','.join(NV_FIELDS)}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=timeout, errors="replace")
    except (OSError, subprocess.SubprocessError):
        return []
    if done.returncode != 0:
        return []
    cards = []
    for line in done.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(NV_FIELDS):
            continue
        row = dict(zip(NV_FIELDS, parts))

        def num(key, scale=1.0):
            try:
                return float(row[key]) * scale
            except (KeyError, ValueError):
                return None
        gen = num("pcie.link.gen.current")
        speed = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0, 6: 64.0}.get(int(gen)) if gen else None
        width = num("pcie.link.width.current")
        cards.append(Gpu(index=int(row["index"]), vendor="nvidia", name=row["name"], vram_total=int((num("memory.total") or 0) * (1 << 20)),
                         vram_used=int((num("memory.used") or 0) * (1 << 20)), busy_pct=num("utilization.gpu"), temp_c=num("temperature.gpu"),
                         power_w=num("power.draw"), power_cap_w=num("power.limit"), pci=row.get("pci.bus_id"), link_speed_gts=speed,
                         link_width=int(width) if width else None, display=row.get("display_active", "").lower() == "enabled",
                         clock_mhz=int(num("clocks.sm") or 0) or None, mem_clock_mhz=int(num("clocks.mem") or 0) or None))
    return cards


# ------------------------------------------------------------------------------------------------ processor, memory, system
def cpu_info() -> Cpu:
    c = Cpu(threads=os.cpu_count() or 0)
    text = _read(Path("/proc/cpuinfo")) or ""
    if text:
        m = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
        if m:
            c.name = re.sub(r"\s+", " ", m.group(1)).strip()
        flags = set((re.search(r"^flags\s*:\s*(.+)$", text, re.M) or [None, ""])[1].split())
        c.avx2 = "avx2" in flags
        c.avx512 = "avx512f" in flags
        pairs = set(re.findall(r"physical id\s*:\s*(\d+).*?core id\s*:\s*(\d+)", text, re.S))
        mhz = re.findall(r"^cpu MHz\s*:\s*([\d.]+)", text, re.M)
        c.mhz = max(float(x) for x in mhz) if mhz else None
        if pairs:
            c.cores = len(pairs)
    else:
        c.name = platform.processor() or c.name
    try:
        import psutil
        c.cores = c.cores or (psutil.cpu_count(logical=False) or 0)
    except Exception:                                    # noqa: BLE001
        pass
    c.cores = c.cores or max(1, c.threads // 2)
    return c


def memory_info() -> Memory:
    m = Memory()
    try:
        import psutil
        vm = psutil.virtual_memory()
        m.total, m.available = int(vm.total), int(vm.available)
        sw = psutil.swap_memory()
        m.swap_total, m.swap_used = int(sw.total), int(sw.used)
    except Exception:                                    # noqa: BLE001
        text = _read(Path("/proc/meminfo")) or ""
        values = {k: int(v) * 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text, re.M)}
        m.total, m.available = values.get("MemTotal", 0), values.get("MemAvailable", 0)
        m.swap_total = values.get("SwapTotal", 0)
        m.swap_used = m.swap_total - values.get("SwapFree", 0)
    try:
        import resource
        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        m.memlock_limit = None if soft == resource.RLIM_INFINITY else int(soft)
    except (ImportError, ValueError, OSError):
        m.memlock_limit = None
    return m


def system_name() -> str:
    text = _read(Path("/etc/os-release")) or ""
    m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', text, re.M)
    if m:
        return m.group(1)
    if platform.system() == "Windows":
        return f"Windows {platform.release()}"
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return platform.system()


def detect() -> Hardware:
    gpus = nvidia_cards() + (amd_cards() if platform.system() == "Linux" else [])
    hw = Hardware(system=platform.system(), system_name=system_name(), kernel=platform.release(), desktop=os.environ.get("XDG_CURRENT_DESKTOP"),
                  hostname=socket.gethostname(), cpu=cpu_info(), memory=memory_info(), gpus=gpus)
    if platform.system() == "Windows" and not gpus:
        hw.notes.append("On Windows the AMD cards are read by the engine itself; their live use is not shown here.")
    if hw.backend == "hip":
        for g in hw.usable_gpus():
            if g.perf_level and g.perf_level != "high":
                hw.notes.append(f"{g.short}: power profile '{g.perf_level}'. For the steadiest speed: "
                                f"echo high | sudo tee /sys/class/drm/{_card_name(g)}/device/power_dpm_force_performance_level")
                break
    return hw


def _card_name(g: Gpu) -> str:
    try:
        for card in DRM.iterdir():
            if re.match(r"^card\d+$", card.name) and (card / "device").resolve() == (g.device_dir.resolve() if g.device_dir else None):
                return card.name
    except OSError:
        pass
    return "card?"


def sample(hw: Hardware) -> Hardware:
    """The live values of every card, the memory and the processor load."""
    nv = {g.index: g for g in nvidia_cards()} if any(g.vendor == "nvidia" for g in hw.gpus) else {}
    for g in hw.gpus:
        if g.vendor == "amd":
            sample_gpu(g)
        elif g.index in nv:
            fresh = nv[g.index]
            g.vram_used, g.busy_pct, g.temp_c, g.power_w = fresh.vram_used, fresh.busy_pct, fresh.temp_c, fresh.power_w
    mem = memory_info()
    hw.memory.available, hw.memory.swap_used = mem.available, mem.swap_used
    try:
        import psutil
        hw.cpu.usage_pct = psutil.cpu_percent(interval=None)
    except Exception:                                    # noqa: BLE001
        hw.cpu.usage_pct = None
    return hw


def lan_addresses() -> list[str]:
    """The IPv4 addresses other machines can reach this one at (no loopback, no link-local)."""
    out = []
    try:
        import psutil
        for name, addrs in psutil.net_if_addrs().items():
            if name.startswith(("lo", "docker", "veth", "br-", "virbr")):
                continue
            for a in addrs:
                if a.family == socket.AF_INET and not a.address.startswith(("127.", "169.254.")):
                    out.append(a.address)
    except Exception:                                    # noqa: BLE001
        pass
    if not out:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("192.0.2.1", 9))                # TEST-NET: nothing is sent, the OS picks the outgoing address
                addr = s.getsockname()[0]
                if not addr.startswith("127."):
                    out.append(addr)
        except OSError:
            pass
    return list(dict.fromkeys(out))
