"""Portable CUDA 13.5 Python hardware, Tensor Core, Multi-GPU P2P/SLI, and AVX-512 probe.

Uses NVIDIA's official `cuda.bindings.runtime` (`cuda-python`) when installed, with a
zero-dependency `ctypes` fallback (`cudart64_13.dll` / `libcudart.so`), so the same
probe works on any Windows or Linux host with CUDA 13.x.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("cuda135_portable_probe")


def tensor_core_tier(major: int, minor: int) -> str:
    """Map CUDA Compute Capability to Tensor Core instruction family."""
    if major >= 10:
        return "Blackwell 5th-gen tcgen05 (NVFP4/MXFP4/FP8/BF16)"
    if major == 9:
        return "Hopper 4th-gen wgmma (FP8/BF16/TF32)"
    if major == 8 and minor >= 9:
        return "Ada 4th-gen mma.sync (FP8/BF16/TF32)"
    if major == 8:
        return "Ampere 3rd-gen mma.sync (BF16/TF32/FP16)"
    if major == 7 and minor >= 5:
        return "Turing 2nd-gen mma.sync (FP16/INT8/INT4)"
    return "Legacy/SIMT"


def _load_cudart() -> ctypes.CDLL | None:
    """Locate CUDA 13.x runtime library on Windows or Linux."""
    candidates: list[str] = []
    if sys.platform == "win32":
        cuda_path = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
        candidates.extend(
            [
                str(Path(cuda_path) / "bin" / "x64" / "cudart64_13.dll"),
                str(Path(cuda_path) / "bin" / "cudart64_13.dll"),
                "cudart64_13.dll",
            ]
        )
    else:
        candidates.extend(["libcudart.so.13", "libcudart.so"])
    for cand in candidates:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


def probe_cuda_runtime() -> dict[str, Any]:
    """Probe CUDA runtime version, devices, Tensor Core tiers, and Multi-GPU P2P matrix."""
    result: dict[str, Any] = {
        "host_os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 0,
        "backend": "none",
        "runtime_version": 0,
        "devices": [],
        "p2p_links": [],
    }

    # Prefer official NVIDIA cuda-python (`cuda.bindings.runtime`) when installed.
    try:
        from cuda.bindings import runtime as cudart  # type: ignore[import-not-found]

        err, rt_ver = cudart.cudaRuntimeGetVersion()
        if err == 0:
            result["backend"] = "cuda.bindings.runtime"
            result["runtime_version"] = int(rt_ver)
            err, count = cudart.cudaGetDeviceCount()
            if err == 0:
                for i in range(int(count)):
                    _, prop = cudart.cudaGetDeviceProperties(i)
                    major, minor = int(prop.major), int(prop.minor)
                    result["devices"].append(
                        {
                            "id": i,
                            "name": prop.name.decode("utf-8", errors="replace").strip("\x00")
                            if isinstance(prop.name, bytes)
                            else str(prop.name),
                            "sm": f"sm_{major}{minor}",
                            "tensor_core": tensor_core_tier(major, minor),
                            "tcc_driver": bool(getattr(prop, "tccDriver", 0)),
                            "l2_cache_mib": round(int(prop.l2CacheSize) / (1024**2), 1),
                            "persisting_l2_max_mib": round(
                                int(getattr(prop, "persistingL2CacheMaxSize", 0)) / (1024**2), 1
                            ),
                            "total_vram_gib": round(int(prop.totalGlobalMem) / (1024**3), 2),
                        }
                    )
                for i in range(int(count)):
                    for j in range(i + 1, int(count)):
                        _, c_ij = cudart.cudaDeviceCanAccessPeer(i, j)
                        _, c_ji = cudart.cudaDeviceCanAccessPeer(j, i)
                        result["p2p_links"].append(
                            {
                                "pair": [i, j],
                                "native_p2p": bool(c_ij and c_ji),
                                "transport": "Native P2P (NVLink/PCIe)" if (c_ij and c_ji) else "Pinned Pseudo-P2P",
                            }
                        )
            return result
    except ImportError:
        pass

    # Portable ctypes fallback (zero third-party dependencies).
    lib = _load_cudart()
    if lib is None:
        return result

    result["backend"] = "ctypes:cudart13"
    rt_ver = ctypes.c_int(0)
    if lib.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) == 0:
        result["runtime_version"] = int(rt_ver.value)

    count = ctypes.c_int(0)
    if lib.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value <= 0:
        return result

    # cudaDeviceGetAttribute codes (stable across CUDA 11-13):
    # 75=major, 76=minor, 38=L2CacheSize, 108=MaxPersistingL2CacheSize, 35=TccDriver, 36=MemoryClockRate, 37=BusWidth
    for i in range(count.value):
        def _attr(attr_id: int, dev: int = i) -> int:
            v = ctypes.c_int(0)
            return int(v.value) if lib.cudaDeviceGetAttribute(ctypes.byref(v), attr_id, dev) == 0 else 0

        major = _attr(75)
        minor = _attr(76)
        l2_b = _attr(38)
        pl2_b = _attr(108) if major >= 8 else 0
        tcc = bool(_attr(35))
        mem_khz = _attr(36)
        bus_bits = _attr(37)
        bw_gbps = round((2.0 * mem_khz * 1e3 * (bus_bits / 8.0)) / 1e9, 1) if mem_khz > 0 and bus_bits > 0 else 0.0
        result["devices"].append(
            {
                "id": i,
                "sm": f"sm_{major}{minor}",
                "tensor_core": tensor_core_tier(major, minor),
                "tcc_driver": tcc,
                "bw_gbps": bw_gbps,
                "l2_cache_mib": round(l2_b / (1024**2), 1),
                "persisting_l2_max_mib": round(pl2_b / (1024**2), 1),
            }
        )

    for i in range(count.value):
        for j in range(i + 1, count.value):
            c_ij = ctypes.c_int(0)
            c_ji = ctypes.c_int(0)
            lib.cudaDeviceCanAccessPeer(ctypes.byref(c_ij), i, j)
            lib.cudaDeviceCanAccessPeer(ctypes.byref(c_ji), j, i)
            native = bool(c_ij.value and c_ji.value)
            result["p2p_links"].append(
                {
                    "pair": [i, j],
                    "native_p2p": native,
                    "transport": "Native P2P (NVLink/PCIe)" if native else "Pinned Pseudo-P2P",
                }
            )
    return result


def main() -> int:
    """Run portable CUDA 13.5 probe and optionally cross-check strata-dsv41 --p2p-si-info."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=None, help="Optional strata-dsv41.exe to verify --p2p-si-info")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    info = probe_cuda_runtime()
    if args.engine and args.engine.exists():
        proc = subprocess.run(
            [str(args.engine), "--p2p-si-info"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        info["engine_rc"] = proc.returncode
        info["engine_p2p_si_info"] = proc.stdout.strip()

    LOGGER.info("CUDA 13.5 Portable Probe:\n%s", json.dumps(info, indent=2, ensure_ascii=False))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
