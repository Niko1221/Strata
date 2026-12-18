"""Cross-platform, zero-WMI NPU (Neural Processing Unit) hardware and runtime probe.

Detects desktop/laptop NPUs without ever invoking WMI on Windows (per #4975 / #5185):
  - Windows: reads the `ComputeAccelerator` PnP registry class via `winreg` (`VEN_8086` Intel AI Boost,
    `VEN_1022` AMD Ryzen AI XDNA, `QCOM`/`VEN_17CB` Qualcomm Hexagon) and checks runtime DLLs/modules.
  - Linux: scans `/sys/class/accel/accel*/device/{vendor,device,uevent}` (`0x1022` amdxdna, `0x8086` intel_vpu).
  - macOS: Apple Silicon (`arm64`) exposes the Apple Neural Engine (ANE) via CoreML.

Tests can inject deterministic hardware with `STRATA_TEST_NPU` (JSON object or list of NPU dicts).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any

from strata_control import sysinfo

COMPUTE_ACCELERATOR_GUID = r"SYSTEM\CurrentControlSet\Control\Class\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}"

PROVIDER_HINTS = {
    "openvino": "Install OpenVINO GenAI: pip install openvino-genai",
    "ryzen_ai": "Install AMD Ryzen AI / ONNX Runtime GenAI (VitisAI EP) or lemonade-server",
    "qnn": "Install ONNX Runtime GenAI with QNN EP (Windows ARM64) and Qualcomm QNN runtime",
    "coreml": "Install CoreML tools on Apple Silicon: pip install coremltools",
}

SUPPORTED_PROVIDERS = ("openvino", "ryzen_ai", "qnn", "coreml")


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def check_provider_runtime(provider: str) -> tuple[bool, str]:
    """Return `(ready, hint)` for a given NPU runtime provider without importing heavy SDKs."""
    p = str(provider or "").strip().lower()
    if p == "openvino":
        ready = _module_present("openvino_genai") or _module_present("openvino")
        return ready, "" if ready else PROVIDER_HINTS["openvino"]
    if p == "ryzen_ai":
        ready = _module_present("onnxruntime_genai") or shutil.which("lemonade-server") is not None
        return ready, "" if ready else PROVIDER_HINTS["ryzen_ai"]
    if p == "qnn":
        ready = _module_present("onnxruntime_genai") and (
            _module_present("onnxruntime") or bool(os.environ.get("QNN_SDK_ROOT"))
        )
        return ready, "" if ready else PROVIDER_HINTS["qnn"]
    if p == "coreml":
        ready = sysinfo.system() == "Darwin" and sysinfo.machine().lower() in ("arm64", "aarch64") and (
            _module_present("coremltools") or _module_present("mlx")
        )
        return ready, "" if ready else PROVIDER_HINTS["coreml"]
    return False, f"Unknown NPU provider: {provider!r}"


def _classify_pci(vendor_hex: str, desc: str = "") -> dict[str, Any] | None:
    v = vendor_hex.strip().lower().removeprefix("0x")
    low = desc.lower()
    if v == "8086" or "intel" in low:
        return {
            "vendor": "intel",
            "name": desc.strip() or "Intel AI Boost NPU",
            "arch": "intel_vpu",
            "provider": "openvino",
            "unified_memory": True,
        }
    if v == "1022" or "amd" in low or "xdna" in low or "ryzen" in low or "ipu" in low:
        return {
            "vendor": "amd",
            "name": desc.strip() or "AMD Ryzen AI NPU (XDNA)",
            "arch": "amd_xdna",
            "provider": "ryzen_ai",
            "unified_memory": True,
        }
    if v in ("17cb", "5143") or "qualcomm" in low or "hexagon" in low or "snapdragon" in low:
        return {
            "vendor": "qualcomm",
            "name": desc.strip() or "Qualcomm Hexagon NPU",
            "arch": "hexagon_qnn",
            "provider": "qnn",
            "unified_memory": True,
        }
    return None


def _probe_linux(accel_root: Path | None = None) -> list[dict[str, Any]]:
    root = accel_root or Path("/sys/class/accel")
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        dev = entry / "device"
        if not dev.is_dir():
            continue
        vendor = ""
        uevent = ""
        try:
            vendor = (dev / "vendor").read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
        try:
            uevent = (dev / "uevent").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            pass
        driver = ""
        for line in uevent.splitlines():
            if line.startswith("DRIVER="):
                driver = line.split("=", 1)[1].strip()
                break
        info = _classify_pci(vendor, driver)
        if info:
            ready, hint = check_provider_runtime(info["provider"])
            out.append({**info, "device_path": f"/dev/accel/{entry.name}", "runtime_ready": ready, "runtime_hint": hint})
    return out


def _probe_windows() -> list[dict[str, Any]]:
    """Read Windows ComputeAccelerator PnP registry keys via `winreg` (zero WMI)."""
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []
    out: list[dict[str, Any]] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, COMPUTE_ACCELERATOR_GUID)
    except OSError:
        return []
    try:
        idx = 0
        while True:
            try:
                subname = winreg.EnumKey(root, idx)
            except OSError:
                break
            idx += 1
            if not subname.isdigit():
                continue
            try:
                sub = winreg.OpenKey(root, subname)
            except OSError:
                continue
            try:
                desc = ""
                match_id = ""
                for key_name in ("DriverDesc", "ProviderName"):
                    try:
                        val, _ = winreg.QueryValueEx(sub, key_name)
                        if isinstance(val, str) and val.strip():
                            desc = desc or val.strip()
                    except OSError:
                        pass
                try:
                    val, _ = winreg.QueryValueEx(sub, "MatchingDeviceId")
                    if isinstance(val, str):
                        match_id = val
                except OSError:
                    pass
                vendor_hex = ""
                upper = match_id.upper()
                if "VEN_" in upper:
                    vendor_hex = upper.split("VEN_", 1)[1][:4]
                info = _classify_pci(vendor_hex, f"{desc} {match_id}")
                if info:
                    ready, hint = check_provider_runtime(info["provider"])
                    out.append({**info, "runtime_ready": ready, "runtime_hint": hint})
            finally:
                winreg.CloseKey(sub)
    finally:
        winreg.CloseKey(root)
    return out


def _probe_macos() -> list[dict[str, Any]]:
    if sysinfo.machine().lower() not in ("arm64", "aarch64"):
        return []
    ready, hint = check_provider_runtime("coreml")
    return [{
        "vendor": "apple",
        "name": "Apple Neural Engine (ANE)",
        "arch": "apple_ane",
        "provider": "coreml",
        "unified_memory": True,
        "runtime_ready": ready,
        "runtime_hint": hint,
    }]


def detect_npus() -> list[dict[str, Any]]:
    """Return all detected NPU devices on this machine (or `STRATA_TEST_NPU` when set for tests)."""
    forced = os.environ.get("STRATA_TEST_NPU", "").strip()
    if forced:
        try:
            parsed = json.loads(forced)
            if isinstance(parsed, dict):
                return [parsed]
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except ValueError:
            return []

    os_name = sysinfo.system()
    if os_name == "Windows":
        return _probe_windows()
    if os_name == "Linux":
        return _probe_linux()
    if os_name == "Darwin":
        return _probe_macos()
    return []


def primary_npu() -> dict[str, Any] | None:
    """Return the first detected NPU (preferring one whose runtime is ready), or None."""
    found = detect_npus()
    if not found:
        return None
    for dev in found:
        if dev.get("runtime_ready"):
            return dev
    return found[0]
