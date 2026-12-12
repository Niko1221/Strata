"""1-2 Hz system telemetry: GPU (sysfs/hwmon), CPU, RAM, swap, NVMe, and the engine's own processes.

Writes <run>/telemetry.csv continuously and keeps every row in memory so that each request can be given the
peak / mean / delta of everything that happened during its own time window (Sampler.window).
"""
from __future__ import annotations

import csv
import glob
import os
import pathlib
import threading
import time

try:
    import psutil
except ImportError:  # the dry run on a plain machine still works, with fewer columns
    psutil = None


def _read(path: str, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _num(path: str, scale: float = 1.0):
    v = _read(path)
    if v is None:
        return None
    try:
        return float(v.split()[0]) * scale
    except ValueError:
        return None


class GPU:
    """The RX 7900 XTX through amdgpu sysfs: the AMD card with the most VRAM (the 9950X iGPU is skipped)."""

    def __init__(self):
        self.dev = None
        best = 0.0
        for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
            if _read(f"{card}/vendor") != "0x1002":
                continue
            total = _num(f"{card}/mem_info_vram_total") or 0
            if total > best:
                best, self.dev = total, card
        self.hwmon = None
        if self.dev:
            hw = sorted(glob.glob(f"{self.dev}/hwmon/hwmon*"))
            self.hwmon = hw[0] if hw else None
        self.temp_files = {}
        self.freq_files = {}
        if self.hwmon:
            for f in glob.glob(f"{self.hwmon}/temp*_input"):
                label = _read(f.replace("_input", "_label"), os.path.basename(f))
                self.temp_files[label] = f
            for f in glob.glob(f"{self.hwmon}/freq*_input"):
                label = _read(f.replace("_input", "_label"), os.path.basename(f))
                self.freq_files[label] = f

    @property
    def present(self) -> bool:
        return self.dev is not None

    def static_info(self) -> dict:
        if not self.dev:
            return {"present": False}
        d = self.dev
        info = {
            "present": True, "sysfs": d,
            "vram_total_gb": (_num(f"{d}/mem_info_vram_total") or 0) / 1e9,
            "pci_id": _read(f"{d}/device"), "subsystem": _read(f"{d}/subsystem_device"),
            "vbios": _read(f"{d}/vbios_version"),
            "link_speed": _read(f"{d}/current_link_speed"), "link_width": _read(f"{d}/current_link_width"),
            "power_cap_w": _num(f"{self.hwmon}/power1_cap", 1e-6) if self.hwmon else None,
            "power_cap_max_w": _num(f"{self.hwmon}/power1_cap_max", 1e-6) if self.hwmon else None,
            "power_profile": _read(f"{d}/pp_power_profile_mode"),
            "perf_level": _read(f"{d}/power_dpm_force_performance_level"),
            "od_clk_voltage": _read(f"{d}/pp_od_clk_voltage"),
            "runtime_pm": _read(f"{d}/power/control"),
        }
        return info

    def sample(self) -> dict:
        if not self.dev:
            return {}
        d, h = self.dev, self.hwmon
        s = {
            "gpu_vram_used_gb": (_num(f"{d}/mem_info_vram_used") or 0) / 1e9,
            "gpu_gtt_used_gb": (_num(f"{d}/mem_info_gtt_used") or 0) / 1e9,
            "gpu_busy_pct": _num(f"{d}/gpu_busy_percent"),
            "gpu_mem_busy_pct": _num(f"{d}/mem_busy_percent"),
        }
        if h:
            p = _num(f"{h}/power1_average", 1e-6)
            if p is None:
                p = _num(f"{h}/power1_input", 1e-6)
            s["gpu_power_w"] = p
            s["gpu_fan_rpm"] = _num(f"{h}/fan1_input")
            for label, f in self.temp_files.items():
                s[f"gpu_temp_{label}_c"] = _num(f, 1e-3)
            for label, f in self.freq_files.items():
                s[f"gpu_{label}_mhz"] = _num(f, 1e-6)
        return s


def _proc_vram_kb(pid: int) -> float:
    """VRAM a process holds, from /proc/<pid>/fdinfo (one value per DRM client id)."""
    seen, total = set(), 0.0
    for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
        txt = _read(fd)
        if not txt or "drm-client-id" not in txt:
            continue
        cid, vram = None, None
        for line in txt.splitlines():
            if line.startswith("drm-client-id:"):
                cid = line.split(":", 1)[1].strip()
            elif line.startswith(("drm-memory-vram:", "drm-resident-vram:")):
                try:
                    vram = float(line.split(":", 1)[1].split()[0])
                except ValueError:
                    pass
        if cid and cid not in seen and vram is not None:
            seen.add(cid)
            total += vram
    return total


class Sampler(threading.Thread):
    BASE_COLS = ["ts", "phase", "test"]

    def __init__(self, run, interval: float = 0.5, disk: str = "nvme0n1"):
        super().__init__(daemon=True)
        self.r = run
        self.interval = interval
        self.disk = disk
        self.gpu = GPU()
        self.rows: list[dict] = []
        self.track_pids: set[int] = set()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.path = run.dir / "telemetry.csv"
        self._writer = None
        self._file = None
        self._cols: list[str] | None = None
        self.last: dict = {}

    def track(self, pid: int | None) -> None:
        with self._lock:
            self.track_pids = {pid} if pid else set()

    # ---- one sample ---------------------------------------------------------------------------------------
    def _proc_stats(self) -> dict:
        out = {"eng_rss_gb": None, "eng_locked_gb": None, "eng_cpu_pct": None, "eng_threads": None, "eng_vram_gb": None,
               "eng_nprocs": 0}
        if not psutil or not self.track_pids:
            return out
        procs = []
        for pid in list(self.track_pids):
            try:
                p = psutil.Process(pid)
                procs.append(p)
                procs.extend(p.children(recursive=True))
            except psutil.Error:
                pass
        if not procs:
            return out
        rss = locked = cpu = thr = vram = 0.0
        for p in procs:
            try:
                rss += p.memory_info().rss
                cpu += p.cpu_percent(None)
                thr += p.num_threads()
                st = _read(f"/proc/{p.pid}/status") or ""
                for line in st.splitlines():
                    if line.startswith("VmLck:"):
                        locked += float(line.split()[1]) * 1024
                vram += _proc_vram_kb(p.pid) * 1024
            except (psutil.Error, ValueError):
                pass
        out.update(eng_rss_gb=rss / 1e9, eng_locked_gb=locked / 1e9, eng_cpu_pct=cpu, eng_threads=thr,
                   eng_vram_gb=vram / 1e9, eng_nprocs=len(procs))
        return out

    def sample_once(self) -> dict:
        s = {"ts": round(time.time(), 3), "phase": self.r.phase, "test": self.r.test}
        s.update(self.gpu.sample())
        if psutil:
            vm, sw = psutil.virtual_memory(), psutil.swap_memory()
            s.update(ram_used_gb=vm.used / 1e9, ram_avail_gb=vm.available / 1e9, ram_cached_gb=getattr(vm, "cached", 0) / 1e9,
                     swap_used_gb=sw.used / 1e9, swap_in_mb=sw.sin / 1e6, swap_out_mb=sw.sout / 1e6,
                     cpu_pct=psutil.cpu_percent(None))
            freq = psutil.cpu_freq()
            s["cpu_mhz"] = freq.current if freq else None
            try:
                temps = psutil.sensors_temperatures()
                if "k10temp" in temps and temps["k10temp"]:
                    s["cpu_tctl_c"] = max(t.current for t in temps["k10temp"])
                nv = temps.get("nvme")
                if nv:
                    s["nvme_temp_c"] = max(t.current for t in nv)
            except Exception:
                pass
            io = psutil.disk_io_counters(perdisk=True).get(self.disk)
            if io:
                s.update(nvme_read_gb=io.read_bytes / 1e9, nvme_write_gb=io.write_bytes / 1e9)
        s["load1"] = os.getloadavg()[0]
        s.update(self._proc_stats())
        return s

    # ---- thread -------------------------------------------------------------------------------------------
    def run_loop(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                s = self.sample_once()
                with self._lock:
                    self.rows.append(s)
                    self.last = s
                self._write(s)
            except Exception as e:  # telemetry must never stop the run
                self.r.log(f"telemetry sample failed: {e!r}")
            self._stop.wait(max(0.05, self.interval - (time.time() - t0)))

    def run(self):  # threading.Thread entry point
        self.run_loop()

    def _write(self, s: dict):
        if self._writer is None:
            self._cols = list(s.keys())
            new = not self.path.exists()
            self._file = open(self.path, "a", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=self._cols, extrasaction="ignore")
            if new:
                self._writer.writeheader()
        self._writer.writerow(s)
        self._file.flush()

    def stop(self):
        self._stop.set()
        self.join(timeout=5)
        if self._file:
            self._file.close()

    # ---- summaries ------------------------------------------------------------------------------------------
    def window(self, t0: float, t1: float) -> dict:
        """Peak / mean / delta of every numeric column between t0 and t1 (plus one sample either side)."""
        with self._lock:
            rows = [r for r in self.rows if t0 - self.interval <= r["ts"] <= t1 + self.interval]
        if not rows:
            rows = [self.sample_once()]
        out: dict = {"samples": len(rows)}
        keys = [k for k in rows[-1] if k not in self.BASE_COLS]
        for k in keys:
            vals = [r.get(k) for r in rows if isinstance(r.get(k), (int, float))]
            if not vals:
                continue
            out[f"{k}_max"] = round(max(vals), 3)
            out[f"{k}_mean"] = round(sum(vals) / len(vals), 3)
            if k in ("ram_avail_gb", "gpu_sclk_mhz", "gpu_mclk_mhz"):
                out[f"{k}_min"] = round(min(vals), 3)
        for k in ("nvme_read_gb", "nvme_write_gb", "swap_in_mb", "swap_out_mb"):
            vals = [r.get(k) for r in rows if isinstance(r.get(k), (int, float))]
            if len(vals) >= 2:
                out[f"{k}_delta"] = round(vals[-1] - vals[0], 4)
        pw = [(r["ts"], r.get("gpu_power_w")) for r in rows if isinstance(r.get("gpu_power_w"), (int, float))]
        if len(pw) >= 2:
            out["gpu_energy_j"] = round(sum((pw[i][0] - pw[i - 1][0]) * pw[i][1] for i in range(1, len(pw))), 1)
        return out

    def snapshot(self) -> dict:
        return dict(self.last) if self.last else self.sample_once()
