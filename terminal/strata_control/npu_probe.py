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


_RUNTIME_PROBE_CACHE: dict[str, tuple[bool, list[str], str]] = {}


def clear_runtime_cache() -> None:
    """Clear cached runtime device-initialization probe results (for tests or after driver install)."""
    _RUNTIME_PROBE_CACHE.clear()


def _probe_openvino_npu_device() -> tuple[bool, list[str], str]:
    """Verify OpenVINO can initialize and expose an NPU device ('NPU' or 'NPU.*').

    Catches the Linux case where /dev/accel/accel0 and openvino_genai are present,
    but Intel's Level Zero userspace NPU libraries are missing so OpenVINO only exposes ['CPU'].
    """
    cached = _RUNTIME_PROBE_CACHE.get("openvino")
    if cached is not None:
        return cached
    try:
        os.environ.setdefault("OPENVINO_TELEMETRY_ENABLED", "0")
        import openvino as ov  # type: ignore[import-not-found]
        devices = [str(d) for d in ov.Core().available_devices]
        has_npu = any(d == "NPU" or d.startswith("NPU.") for d in devices)
        res = (has_npu, devices, "")
    except Exception as exc:  # noqa: BLE001 - never crash probe on broken driver/permissions
        res = (False, [], f"{type(exc).__name__}: {exc}")
    _RUNTIME_PROBE_CACHE["openvino"] = res
    return res


def _probe_onnx_ep(ep_name: str) -> tuple[bool, list[str], str]:
    """Verify onnxruntime exposes the expected NPU Execution Provider (e.g. VitisAIExecutionProvider / QNNExecutionProvider)."""
    cached = _RUNTIME_PROBE_CACHE.get(ep_name)
    if cached is not None:
        return cached
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
        eps = [str(x) for x in ort.get_available_providers()]
        res = (ep_name in eps, eps, "")
    except Exception as exc:  # noqa: BLE001
        res = (False, [], f"{type(exc).__name__}: {exc}")
    _RUNTIME_PROBE_CACHE[ep_name] = res
    return res


def provider_readiness(
    provider: str,
    *,
    hardware_detected: bool | None = None,
    probe_device: bool = True,
) -> dict[str, Any]:
    """Return a structured 3-stage readiness report distinguishing:
      1. `hardware_detected`: NPU silicon / device node present (when known)
      2. `genai_available`: required GenAI inference package installed (e.g. `openvino_genai`, not base `openvino`)
      3. `runtime_initializable`: runtime actually initializes and exposes an NPU execution target
    """
    p = str(provider or "").strip().lower()
    base: dict[str, Any] = {
        "provider": p,
        "hardware_detected": hardware_detected,
        "genai_available": False,
        "runtime_initializable": False,
        "available_devices": [],
        "ready": False,
        "reason": "unknown_provider",
        "hint": f"Unknown NPU provider: {provider!r}",
    }

    if p == "openvino":
        has_genai = _module_present("openvino_genai")
        base["genai_available"] = has_genai
        if not has_genai:
            base["reason"] = "missing_genai"
            if _module_present("openvino"):
                base["hint"] = "OpenVINO is installed, but openvino-genai is missing. Install it with: pip install openvino-genai"
            else:
                base["hint"] = PROVIDER_HINTS["openvino"]
            return base
        if not probe_device:
            base["runtime_initializable"] = True
        else:
            ok, devs, err = _probe_openvino_npu_device()
            base["available_devices"] = devs
            base["runtime_initializable"] = ok
            if not ok:
                if err:
                    base["reason"] = "runtime_init_failed"
                    base["hint"] = f"OpenVINO failed to initialize NPU runtime ({err})."
                else:
                    base["reason"] = "missing_userspace_driver"
                    shown = ", ".join(devs) if devs else "none"
                    if sysinfo.system() == "Linux":
                        base["hint"] = (
                            f"OpenVINO does not expose an NPU device (available: {shown}). "
                            "Install Intel's Level Zero NPU userspace libraries (intel-driver-compiler-npu / intel-level-zero-npu) "
                            "and ensure read/write access to /dev/accel/accel*."
                        )
                    else:
                        base["hint"] = f"OpenVINO does not expose an NPU device (available: {shown}). Install or update the Intel NPU driver."
                return base
        if hardware_detected is False:
            base["reason"] = "no_hardware"
            base["hint"] = "No Intel NPU hardware was detected on this machine."
            return base
        base["ready"] = True
        base["reason"] = "ready"
        base["hint"] = ""
        return base

    if p == "ryzen_ai":
        has_lemonade = shutil.which("lemonade-server") is not None
        has_genai = _module_present("onnxruntime_genai") or has_lemonade
        base["genai_available"] = has_genai
        if not has_genai:
            base["reason"] = "missing_genai"
            base["hint"] = PROVIDER_HINTS["ryzen_ai"]
            return base
        if has_lemonade or not probe_device:
            base["runtime_initializable"] = True
        else:
            ok, eps, err = _probe_onnx_ep("VitisAIExecutionProvider")
            base["available_devices"] = eps
            base["runtime_initializable"] = ok
            if not ok:
                base["reason"] = "runtime_init_failed" if err else "missing_userspace_driver"
                base["hint"] = err or f"ONNX Runtime does not expose VitisAIExecutionProvider (available: {', '.join(eps) or 'none'}). Install AMD Ryzen AI userspace drivers."
                return base
        if hardware_detected is False:
            base["reason"] = "no_hardware"
            base["hint"] = "No AMD Ryzen AI NPU hardware was detected on this machine."
            return base
        base["ready"] = True
        base["reason"] = "ready"
        base["hint"] = ""
        return base

    if p == "qnn":
        has_genai = _module_present("onnxruntime_genai")
        base["genai_available"] = has_genai
        if not has_genai:
            base["reason"] = "missing_genai"
            base["hint"] = PROVIDER_HINTS["qnn"]
            return base
        if not probe_device:
            base["runtime_initializable"] = _module_present("onnxruntime") or bool(os.environ.get("QNN_SDK_ROOT"))
        else:
            ok, eps, err = _probe_onnx_ep("QNNExecutionProvider")
            base["available_devices"] = eps
            base["runtime_initializable"] = ok or bool(os.environ.get("QNN_SDK_ROOT"))
            if not base["runtime_initializable"]:
                base["reason"] = "runtime_init_failed" if err else "missing_userspace_driver"
                base["hint"] = err or f"ONNX Runtime does not expose QNNExecutionProvider (available: {', '.join(eps) or 'none'}). Install Qualcomm QNN HTP runtime."
                return base
        if hardware_detected is False:
            base["reason"] = "no_hardware"
            base["hint"] = "No Qualcomm Hexagon NPU hardware was detected on this machine."
            return base
        base["ready"] = True
        base["reason"] = "ready"
        base["hint"] = ""
        return base

    if p == "coreml":
        is_apple = sysinfo.system() == "Darwin" and sysinfo.machine().lower() in ("arm64", "aarch64")
        has_genai = _module_present("coremltools") or _module_present("mlx")
        base["genai_available"] = has_genai
        base["runtime_initializable"] = is_apple and has_genai
        if not is_apple:
            base["reason"] = "no_hardware"
            base["hint"] = "Apple Neural Engine (CoreML) is only available on Apple Silicon (macOS arm64)."
            return base
        if not has_genai:
            base["reason"] = "missing_genai"
            base["hint"] = PROVIDER_HINTS["coreml"]
            return base
        base["ready"] = True
        base["reason"] = "ready"
        base["hint"] = ""
        return base

    return base


def check_provider_runtime(provider: str, *, probe_device: bool = True) -> tuple[bool, str]:
    """Return `(ready, hint)` for a given NPU runtime provider (backward-compatible wrapper over `provider_readiness`)."""
    r = provider_readiness(provider, probe_device=probe_device)
    return bool(r["ready"]), str(r["hint"])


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
            rd = provider_readiness(info["provider"], hardware_detected=True)
            out.append({
                **info,
                "device_path": f"/dev/accel/{entry.name}",
                "hardware_detected": True,
                "genai_available": rd["genai_available"],
                "runtime_initializable": rd["runtime_initializable"],
                "available_devices": rd["available_devices"],
                "readiness_reason": rd["reason"],
                "runtime_ready": rd["ready"],
                "runtime_hint": rd["hint"],
            })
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
                    rd = provider_readiness(info["provider"], hardware_detected=True)
                    out.append({
                        **info,
                        "hardware_detected": True,
                        "genai_available": rd["genai_available"],
                        "runtime_initializable": rd["runtime_initializable"],
                        "available_devices": rd["available_devices"],
                        "readiness_reason": rd["reason"],
                        "runtime_ready": rd["ready"],
                        "runtime_hint": rd["hint"],
                    })
            finally:
                winreg.CloseKey(sub)
    finally:
        winreg.CloseKey(root)
    return out


def _probe_macos() -> list[dict[str, Any]]:
    if sysinfo.machine().lower() not in ("arm64", "aarch64"):
        return []
    rd = provider_readiness("coreml", hardware_detected=True)
    return [{
        "vendor": "apple",
        "name": "Apple Neural Engine (ANE)",
        "arch": "apple_ane",
        "provider": "coreml",
        "unified_memory": True,
        "hardware_detected": True,
        "genai_available": rd["genai_available"],
        "runtime_initializable": rd["runtime_initializable"],
        "available_devices": rd["available_devices"],
        "readiness_reason": rd["reason"],
        "runtime_ready": rd["ready"],
        "runtime_hint": rd["hint"],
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
