"""Intel Arc readings on Windows for the server's Monitor tab, in the shape of serve/telemetry.py's readers.

The Linux reader (xe_telemetry.py) reads the xe driver's sysfs files; Windows has none, so the Monitor fell back to
the card's name from the registry and every GPU tile stayed empty ("no GPU load or VRAM readings for Intel cards on
Windows yet").  This reader asks **Level Zero Sysman** instead, the same interface the engine's oneAPI runtime uses:

    load        zesDeviceEnumEngineGroups + zesEngineGetActivity (active time over wall time, per engine group)
    VRAM        zesDeviceEnumMemoryModules + zesMemoryGetState (free / size)
    temperature zesDeviceEnumTemperatureSensors + zesTemperatureGetState (the GPU sensor, else the hottest)
    power       zesDeviceEnumPowerDomains + zesPowerGetEnergyCounter (an energy delta between two reads)
    PCIe link   zesDevicePciGetProperties / zesDevicePciGetState (max and current gen and width)

Measured on an Arc Pro B70, driver 32.0.101.9175, Windows 11: load 2.9 % idle and 99.4 % during a prompt, VRAM
28.8 / 34.1 GB, 63-74 C, 28-149 W, link Gen5 x16 (Gen3 at idle).  The PCIe **traffic** counters are not available:
zesDevicePciGetStats answers ZE_RESULT_ERROR_UNSUPPORTED_FEATURE on this driver, so pcie_rx_mb / pcie_tx_mb stay
None and the tile shows the link only.  The power **limit** is not available either (the properties report -1; the
zesPowerGetLimits call faults inside this driver), so power_limit stays None.

The loader is the one the engine uses: LevelZeroLoaderPath from the oneAPI registry when it names a folder that
exists (the copy that made the device appear on this PC), else ze_loader.dll from the system directory.
"""
from __future__ import annotations

import ctypes as C
import os
import threading

os.environ.setdefault("ZES_ENABLE_SYSMAN", "1")


def _loader_path():
    """The ze_loader.dll the engine uses: LevelZeroLoaderPath from the oneAPI registry when it names a real file."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Intel\oneAPI\LevelZero\1") as k:
            folder, _ = winreg.QueryValueEx(k, "LevelZeroLoaderPath")
        p = os.path.join(folder, "ze_loader.dll")
        if os.path.isfile(p):
            return p
    except OSError:
        pass
    return "ze_loader.dll"


def _util_pct(prev, cur):
    """Engine busy percent between two zes_engine_stats readings: (activeTime, timestamp) in ns, or None.

    None when there is no earlier reading (a client seen for the first time is not called idle), when the clock
    did not move forward, or when the counters went backwards (the driver restarted them)."""
    if not prev or not cur:
        return None
    if cur[1] <= prev[1] or cur[0] < prev[0]:
        return None
    dt = cur[1] - prev[1]
    da = cur[0] - prev[0]
    if not dt:
        return None
    return max(0.0, min(100.0, da / dt * 100.0))


def _watts(prev, cur):
    """Watts between two zes_power_energy_counter readings: (energy in uJ, timestamp in us), or None.

    None on the first reading (no delta yet) and when the counters went backwards (energy is a counter the driver
    may reset, e.g. after a power state change)."""
    if not prev or not cur:
        return None
    if cur[1] <= prev[1] or cur[0] < prev[0]:
        return None
    dt = (cur[1] - prev[1]) / 1e6                     # microseconds -> seconds
    if dt <= 0:
        return None
    return max(0.0, (cur[0] - prev[0]) / dt / 1e6)    # microjoules -> watts


class _PciSpeed(C.Structure):
    _fields_ = [("gen", C.c_int32), ("width", C.c_int32), ("maxBandwidth", C.c_int64)]


class _PciAddress(C.Structure):
    _fields_ = [("domain", C.c_uint32), ("bus", C.c_uint32), ("device", C.c_uint32), ("function", C.c_uint32)]


class _MemState(C.Structure):
    _fields_ = [("stype", C.c_int32), ("pNext", C.c_void_p), ("health", C.c_int32),
                ("free", C.c_uint64), ("size", C.c_uint64)]


class _EngineProps(C.Structure):
    _fields_ = [("stype", C.c_int32), ("pNext", C.c_void_p), ("type", C.c_int32),
                ("onSubdevice", C.c_uint8), ("subdeviceId", C.c_uint32)]


class _EngineStats(C.Structure):
    _fields_ = [("activeTime", C.c_uint64), ("timestamp", C.c_uint64)]


class _TempProps(C.Structure):
    _fields_ = [("stype", C.c_int32), ("pNext", C.c_void_p), ("type", C.c_int32),
                ("onSubdevice", C.c_uint8), ("subdeviceId", C.c_uint32),
                ("maxTemperature", C.c_double),
                ("isCriticalTempSupported", C.c_uint8), ("isThreshold1Supported", C.c_uint8),
                ("isThreshold2Supported", C.c_uint8)]


class _PowerProps(C.Structure):
    _fields_ = [("stype", C.c_int32), ("pNext", C.c_void_p), ("onSubdevice", C.c_uint8),
                ("subdeviceId", C.c_uint32), ("canControl", C.c_uint8),
                ("isEnergyThresholdSupported", C.c_uint8),
                ("defaultLimit", C.c_int32), ("minLimit", C.c_int32), ("maxLimit", C.c_int32)]


class _EnergyCounter(C.Structure):
    _fields_ = [("energy", C.c_uint64), ("timestamp", C.c_uint64)]


class _PciProps(C.Structure):
    _fields_ = [("stype", C.c_int32), ("pNext", C.c_void_p), ("address", _PciAddress),
                ("maxSpeed", _PciSpeed), ("haveBandwidthCounters", C.c_uint8),
                ("havePacketCounters", C.c_uint8), ("haveReplayCounters", C.c_uint8)]


class _PciState(C.Structure):
    _fields_ = [("stype", C.c_int32), ("pNext", C.c_void_p), ("status", C.c_int32),
                ("qualityIssues", C.c_uint32), ("stabilityIssues", C.c_uint32), ("speed", _PciSpeed)]


class _XeWin:
    """The Intel Arc readings on Windows, in NVML's shape (util, mem_used, mem_total, temp, power, pcie_*)."""

    STYPE_PCI_PROPS = 0x2
    STYPE_ENGINE_PROPS = 0x5
    STYPE_POWER_PROPS = 0xD
    STYPE_TEMP_PROPS = 0x14
    STYPE_PCI_STATE = 0x17
    STYPE_MEM_STATE = 0x1E

    def __init__(self, index=0):
        self.dev = None
        self._prev_engine = {}      # engine group -> (activeTime, timestamp)
        self._prev_energy = None    # (energy, timestamp) of the first power domain
        self._lock = threading.Lock()
        self._name = None
        self.note = None
        try:
            self._open(index)
        except Exception as e:                     # no loader, no card, no permission: the Monitor keeps its "-"
            self.note = "Level Zero sysman is not readable here (%s)" % e
            self.dev = None

    # -- setup -----------------------------------------------------------------------------------
    def _open(self, index):
        ze = C.WinDLL(_loader_path())
        self.ze = ze

        def proto(name, restype, *types):
            fn = getattr(ze, name)
            fn.restype = restype
            fn.argtypes = list(types)
            return fn

        self.zeInit = proto("zeInit", C.c_int32, C.c_uint32)
        self.zeDriverGet = proto("zeDriverGet", C.c_int32, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
        self.zeDeviceGet = proto("zeDeviceGet", C.c_int32, C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
        self.enum_mem = proto("zesDeviceEnumMemoryModules", C.c_int32, C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
        self.mem_state = proto("zesMemoryGetState", C.c_int32, C.c_void_p, C.POINTER(_MemState))
        self.enum_eng = proto("zesDeviceEnumEngineGroups", C.c_int32, C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
        self.eng_props = proto("zesEngineGetProperties", C.c_int32, C.c_void_p, C.POINTER(_EngineProps))
        self.eng_stats = proto("zesEngineGetActivity", C.c_int32, C.c_void_p, C.POINTER(_EngineStats))
        self.enum_temp = proto("zesDeviceEnumTemperatureSensors", C.c_int32, C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
        self.temp_props = proto("zesTemperatureGetProperties", C.c_int32, C.c_void_p, C.POINTER(_TempProps))
        self.temp_state = proto("zesTemperatureGetState", C.c_int32, C.c_void_p, C.POINTER(C.c_double))
        self.enum_power = proto("zesDeviceEnumPowerDomains", C.c_int32, C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p))
        self.power_props = proto("zesPowerGetProperties", C.c_int32, C.c_void_p, C.POINTER(_PowerProps))
        self.power_energy = proto("zesPowerGetEnergyCounter", C.c_int32, C.c_void_p, C.POINTER(_EnergyCounter))
        self.pci_props = proto("zesDevicePciGetProperties", C.c_int32, C.c_void_p, C.POINTER(_PciProps))
        self.pci_state = proto("zesDevicePciGetState", C.c_int32, C.c_void_p, C.POINTER(_PciState))

        if self.zeInit(0) != 0:
            raise RuntimeError("zeInit failed")
        n = C.c_uint32(0)
        if self.zeDriverGet(C.byref(n), None) != 0 or n.value == 0:
            raise RuntimeError("no Level Zero driver")
        drivers = (C.c_void_p * n.value)()
        if self.zeDriverGet(C.byref(n), drivers) != 0:
            raise RuntimeError("zeDriverGet failed")
        nd = C.c_uint32(0)
        if self.zeDeviceGet(drivers[0], C.byref(nd), None) != 0 or nd.value <= index:
            raise RuntimeError("no Intel device")
        devices = (C.c_void_p * nd.value)()
        self.zeDeviceGet(drivers[0], C.byref(nd), devices)
        self.dev = C.c_void_p(devices[index])
        self.mems = self._enum(self.enum_mem)
        self.engs = self._enum(self.enum_eng)
        self.temps = self._enum(self.enum_temp)
        self.powers = self._enum(self.enum_power)

    def _enum(self, fn):
        n = C.c_uint32(0)
        if fn(self.dev, C.byref(n), None) != 0 or n.value == 0:
            return []
        arr = (C.c_void_p * n.value)()
        if fn(self.dev, C.byref(n), arr) != 0:
            return []
        return [C.c_void_p(arr[i]) for i in range(n.value)]

    # -- the telemetry.reader interface ----------------------------------------------------------
    def ok(self):
        return self.dev is not None

    def name(self):
        if self._name is None:
            try:
                from serve.telemetry import windows_display_adapters
                cards = [c for c in windows_display_adapters("intel") if (c.get("vram_bytes") or 0) >= 2 << 30]
                self._name = cards[0]["name"] if cards else None
            except Exception:
                self._name = None
        return self._name or "Intel Arc GPU"

    def read(self):
        out = {}
        if self.dev is None:
            return out
        with self._lock:
            try:
                if self.mems:
                    st = _MemState()
                    st.stype = self.STYPE_MEM_STATE
                    if self.mem_state(self.mems[0], C.byref(st)) == 0:
                        out["mem_used"] = max(0, st.size - st.free)
                        out["mem_total"] = st.size or None
            except Exception:
                pass
            try:
                util = self._util()
                if util is not None:
                    out["util"] = util
            except Exception:
                pass
            try:
                temp = self._temp()
                if temp is not None:
                    out["temp"] = temp
            except Exception:
                pass
            try:
                out["power"] = self._power()
            except Exception:
                pass
            try:
                out.update(self._pcie())
            except Exception:
                pass
        out["pcie_rx_mb"] = out.get("pcie_rx_mb")
        out["pcie_tx_mb"] = out.get("pcie_tx_mb")
        return out

    # -- the parts ------------------------------------------------------------------------------
    def _util(self):
        """The busiest engine group since the previous call; None until two readings have moved forward."""
        seen = []
        for e in self.engs:
            p = _EngineProps()
            p.stype = self.STYPE_ENGINE_PROPS
            if self.eng_props(e, C.byref(p)) != 0:
                continue
            s = _EngineStats()
            if self.eng_stats(e, C.byref(s)) != 0:
                continue
            prev = self._prev_engine.get(e.value)
            self._prev_engine[e.value] = (s.activeTime, s.timestamp)
            pct = _util_pct(prev, (s.activeTime, s.timestamp))
            if pct is not None:
                seen.append(pct)
        return max(seen) if seen else None

    def _temp(self):
        """The GPU sensor when the driver names one, else the hottest."""
        best = None
        gpu_only = None
        for t in self.temps:
            p = _TempProps()
            p.stype = self.STYPE_TEMP_PROPS
            if self.temp_props(t, C.byref(p)) != 0:
                continue
            v = C.c_double(0)
            if self.temp_state(t, C.byref(v)) != 0:
                continue
            val = float(v.value)
            best = val if best is None else max(best, val)
            if p.type == 1:              # ZES_TEMP_SENSORS_GPU
                gpu_only = val
        return gpu_only if gpu_only is not None else best

    def _power(self):
        """Watts from the energy counter: the delta since the previous read over its timestamp delta."""
        if not self.powers:
            return None
        e = _EnergyCounter()
        if self.power_energy(self.powers[0], C.byref(e)) != 0:
            return None
        cur = (e.energy, e.timestamp)
        prev, self._prev_energy = self._prev_energy, cur
        return _watts(prev, cur)

    def _pcie(self):
        """The link's max and current gen/width. The traffic counters are unsupported on this driver."""
        out = {}
        pp = _PciProps()
        pp.stype = self.STYPE_PCI_PROPS
        if self.pci_props(self.dev, C.byref(pp)) == 0:
            out["pcie_gen_max"] = pp.maxSpeed.gen or None
            out["pcie_width"] = pp.maxSpeed.width or None
        ps = _PciState()
        ps.stype = self.STYPE_PCI_STATE
        if self.pci_state(self.dev, C.byref(ps)) == 0:
            out["pcie_gen"] = ps.speed.gen or None
            out["pcie_width"] = ps.speed.width or out.get("pcie_width")
        return out
