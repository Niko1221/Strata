#!/usr/bin/env python3
"""Guard Linux AMD HIP engine packages against known-broken ROCm/ROCR runtimes and probe real HIP init.

Static checks (offline, cross-platform -- runs on Windows/macOS/Linux with stdlib only):
  * Rejects any bundled `libhsa-runtime64.so*` matching a known-broken SHA-256 or ROCR build ID commit
    (e.g., ROCm 7.14.0a20260609..7.14.0a20260612 nightly ROCR `1b2a555677` / `ROCm-Runtime#1267` /
    `ROCm/TheRock#5763`, which SIGSEGVs at `ip 0x100000001` inside `rocr::AMD::GpuAgent::InitDma()` on
    the first `hsa_init()` call, breaking all Linux HIP packages in Strata `0.1.97` -- issues #12253,
    #12266, #12273, #12278).

Runtime probe (`--hip-probe`, Linux):
  * Spawns an isolated `env -i` child Python process pointing `LD_LIBRARY_PATH` strictly at the staged
    package folder (never `/opt/rocm`), loads the bundled `libhsa-runtime64.so.1` and `libamdhip64.so*`,
    and calls real `hsa_init()` + `hipGetDeviceCount()` + `hipRuntimeGetVersion()` + `hsa_shut_down()`.
  * Unlike `--version` (which makes zero HSA/HIP calls), `--hip-probe` executes real HSA/ROCR agent
    initialization and catches SIGSEGV / signal crashes cleanly in the child process.

Usage:
    python tools/packaging/hip_runtime_check.py <folder-or-file> [...] [--hip-probe] [--require-gpu]
    python tools/packaging/hip_runtime_check.py --archive <pkg.tar.gz> [--hip-probe] [--require-gpu]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

#: Known-broken `libhsa-runtime64.so*` SHA-256 digests (lowercase hex) -> human reason.
DENYLIST_HSA_SHA256: dict[str, str] = {
    "d2ae6b8efdee8d7d7c118008d2eb706ce803906dedfb1ce2faac3c8da0be4a67": (
        "ROCm 7.14.0a20260612 nightly libhsa-runtime64.so.1 (ROCR 1b2a555677, ROCm-Runtime#1267 / "
        "TheRock#5763: SIGSEGV ip 0x100000001 in GpuAgent::InitDma on hsa_init; Strata #12253/#12266/#12273/#12278)"
    ),
}

#: Known-broken ROCR git commit prefixes embedded in `ROCR BUILD ID: "..."` -> human reason.
#: Catches both raw/un-patchelf'd and post-patchelf'd binaries built from the broken ROCR commit.
DENYLIST_ROCR_COMMITS: dict[str, str] = {
    "1b2a5556": (
        "ROCm 7.14.0a20260609..20260612 nightly ROCR commit 1b2a555677 (ROCm-Runtime#1267 / "
        "TheRock#5763: SIGSEGV ip 0x100000001 in GpuAgent::InitDma on hsa_init; Strata #12253/#12266/#12273/#12278)"
    ),
}

ROCR_BUILD_ID_RE = re.compile(rb'ROCR BUILD ID:\s*"([^"\r\n]+)"')
HSA_LIB_PREFIX = "libhsa-runtime64.so"
HIP_LIB_PREFIX = "libamdhip64.so"


def is_hsa_runtime_name(name: str) -> bool:
    base = Path(name).name
    return base == HSA_LIB_PREFIX or base.startswith(HSA_LIB_PREFIX + ".")


def extract_rocr_build_ids(data: bytes) -> list[str]:
    """Return embedded `ROCR BUILD ID: "..."` strings from a libhsa-runtime64 ELF image."""
    seen: list[str] = []
    for m in ROCR_BUILD_ID_RE.finditer(data):
        val = m.group(1).decode("utf-8", "replace").strip()
        if val and val not in seen:
            seen.append(val)
    return seen


def check_hsa_bytes(data: bytes, where: str = "libhsa-runtime64.so.1") -> list[str]:
    """Check one `libhsa-runtime64.so*` image against the known-broken SHA-256 and ROCR build ID denylists."""
    problems: list[str] = []
    digest = hashlib.sha256(data).hexdigest()
    if digest in DENYLIST_HSA_SHA256:
        problems.append(
            f"{where}: REFUSED known-broken libhsa-runtime64 sha256={digest}: {DENYLIST_HSA_SHA256[digest]}. "
            "Rebuild/repack with official ROCm 7.14.1 release (ROCR ca887ee8) or another verified non-regressed ROCm."
        )
    for build_id in extract_rocr_build_ids(data):
        low = build_id.lower()
        for commit, reason in DENYLIST_ROCR_COMMITS.items():
            if commit in low:
                problems.append(
                    f"{where}: REFUSED known-broken ROCR BUILD ID {build_id!r} (matches {commit}): {reason}. "
                    "Rebuild/repack with official ROCm 7.14.1 release (ROCR ca887ee8) or another verified non-regressed ROCm."
                )
    return problems


def check_hsa_file(path: Path) -> list[str]:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return [f"{path}: cannot read libhsa-runtime64 ({exc})"]
    return check_hsa_bytes(data, str(path))


def check_folder(folder: Path) -> list[str]:
    """Scan a staged or finished package folder for any known-broken `libhsa-runtime64.so*`."""
    folder = Path(folder)
    if folder.is_file():
        return check_hsa_file(folder) if is_hsa_runtime_name(folder.name) else []
    problems: list[str] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if is_hsa_runtime_name(p.name):
            rel = p.relative_to(folder).as_posix()
            problems += check_hsa_bytes(p.read_bytes(), rel)
    return problems


def check_archive(archive: Path) -> list[str]:
    """Stream a `.tar.gz` / `.tar` archive without unpacking and reject known-broken `libhsa-runtime64.so*`."""
    archive = Path(archive)
    problems: list[str] = []
    try:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                if not is_hsa_runtime_name(name):
                    continue
                fh = tar.extractfile(member)
                if fh is None:
                    continue
                problems += check_hsa_bytes(fh.read(), f"{archive.name}:{name}")
    except (tarfile.TarError, OSError) as exc:
        problems.append(f"{archive}: cannot read tar archive for HIP runtime check ({exc})")
    return problems


_PROBE_CHILD = r"""
import ctypes, hashlib, json, os, pathlib, re, sys

folder = pathlib.Path(sys.argv[1])
hsa_candidates = sorted(p for p in folder.iterdir() if p.is_file() and (p.name == "libhsa-runtime64.so.1" or p.name.startswith("libhsa-runtime64.so")))
hip_candidates = sorted(p for p in folder.iterdir() if p.is_file() and (p.name.startswith("libamdhip64.so.") or p.name == "libamdhip64.so"))
out = {"folder": str(folder), "ok": False}
if not hsa_candidates:
    out["error"] = "no libhsa-runtime64.so* in package folder"
    print(json.dumps(out))
    sys.exit(2)
hsa_path = next((p for p in hsa_candidates if p.name == "libhsa-runtime64.so.1"), hsa_candidates[0])
data = hsa_path.read_bytes()
out["hsa_file"] = hsa_path.name
out["hsa_sha256"] = hashlib.sha256(data).hexdigest()
ids = [m.group(1).decode("utf-8", "replace") for m in re.finditer(rb'ROCR BUILD ID:\s*"([^"\r\n]+)"', data)]
if ids:
    out["rocr_build_id"] = ids[0]

# Preload HSA runtime from package folder with RTLD_GLOBAL, then invoke real hsa_init().
hsa = ctypes.CDLL(str(hsa_path), mode=ctypes.RTLD_GLOBAL)
hsa.hsa_init.argtypes = []
hsa.hsa_init.restype = ctypes.c_uint32
hsa_rc = int(hsa.hsa_init())
out["hsa_init_status"] = hsa_rc
if hsa_rc != 0:
    out["error"] = f"hsa_init() returned status {hsa_rc}"
    print(json.dumps(out))
    sys.exit(3)

if hip_candidates:
    hip_path = next((p for p in hip_candidates if p.name == "libamdhip64.so.7"), hip_candidates[0])
    out["hip_file"] = hip_path.name
    hip = ctypes.CDLL(str(hip_path), mode=ctypes.RTLD_GLOBAL)
    count = ctypes.c_int(-1)
    hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    hip.hipGetDeviceCount.restype = ctypes.c_int
    hip_rc = int(hip.hipGetDeviceCount(ctypes.byref(count)))
    out["hip_get_device_count_status"] = hip_rc
    out["device_count"] = int(count.value)
    if hasattr(hip, "hipRuntimeGetVersion"):
        ver = ctypes.c_int(0)
        hip.hipRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        hip.hipRuntimeGetVersion.restype = ctypes.c_int
        if int(hip.hipRuntimeGetVersion(ctypes.byref(ver))) == 0:
            out["hip_runtime_version"] = int(ver.value)
    if hip_rc != 0:
        out["error"] = f"hipGetDeviceCount() returned status {hip_rc}"
        print(json.dumps(out))
        sys.exit(4)

if hasattr(hsa, "hsa_shut_down"):
    hsa.hsa_shut_down.argtypes = []
    hsa.hsa_shut_down.restype = ctypes.c_uint32
    out["hsa_shut_down_status"] = int(hsa.hsa_shut_down())

out["ok"] = True
print(json.dumps(out))
sys.exit(0)
"""


def probe_folder(
    folder: Path,
    *,
    require_gpu: bool = False,
    visible_devices: str | None = None,
    timeout: int = 30,
) -> tuple[list[str], dict]:
    """Run an isolated `env -i` `hsa_init()` + `hipGetDeviceCount()` probe against a Linux HIP folder.

    Returns `(problems, info_dict)`. Never executes on non-Linux hosts (returns a clear error if requested).
    """
    folder = Path(folder).resolve()
    info: dict = {"folder": str(folder), "ok": False}
    if not sys.platform.startswith("linux"):
        return [f"{folder}: --hip-probe requires a Linux host with /dev/kfd (current platform: {sys.platform})"], info
    if not Path("/dev/kfd").exists():
        msg = f"{folder}: /dev/kfd not present on this host (no AMD KFD GPU driver)"
        info["skipped_no_kfd"] = True
        return ([msg] if require_gpu else []), info

    # Strict env -i child environment so no system /opt/rocm or user LD_LIBRARY_PATH can mask broken bundled libs.
    env: dict[str, str] = {"LD_LIBRARY_PATH": str(folder)}
    if visible_devices is not None and visible_devices != "":
        env["HIP_VISIBLE_DEVICES"] = visible_devices
    elif os.environ.get("HIP_VISIBLE_DEVICES"):
        env["HIP_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"]
    if os.environ.get("ROCR_VISIBLE_DEVICES"):
        env["ROCR_VISIBLE_DEVICES"] = os.environ["ROCR_VISIBLE_DEVICES"]

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE_CHILD, str(folder)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(folder),
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"{folder}: HIP runtime probe failed to run: {exc}"], info

    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    info = parsed
                    break
            except ValueError:
                pass

    problems: list[str] = []
    if proc.returncode < 0:
        sig = -proc.returncode
        problems.append(
            f"{folder}: HIP runtime probe crashed with signal {sig} (rc={proc.returncode}, e.g. SIGSEGV in hsa_init/GpuAgent::InitDma)"
        )
    elif proc.returncode != 0:
        detail = info.get("error") or (proc.stderr or proc.stdout).strip()[-240:] or f"exit {proc.returncode}"
        problems.append(f"{folder}: HIP runtime probe failed (rc={proc.returncode}): {detail}")
    elif not info.get("ok"):
        problems.append(f"{folder}: HIP runtime probe returned unexpected output: {(proc.stdout + proc.stderr).strip()[-240:]}")
    elif require_gpu and int(info.get("device_count", 0)) <= 0:
        problems.append(f"{folder}: HIP runtime probe saw device_count={info.get('device_count')} (--require-gpu requires >= 1)")
    return problems, info


def probe_archive(
    archive: Path,
    *,
    require_gpu: bool = False,
    visible_devices: str | None = None,
    timeout: int = 30,
) -> tuple[list[str], dict]:
    """Extract only runtime shared libraries from a Linux HIP `.tar.gz` into a temp dir and run `probe_folder()`."""
    archive = Path(archive)
    td = Path(tempfile.mkdtemp(prefix="strata-hip-probe-"))
    try:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                base = Path(name).name
                if "/" in name or (".so" not in base):
                    continue
                fh = tar.extractfile(member)
                if fh is None:
                    continue
                (td / base).write_bytes(fh.read())
        return probe_folder(td, require_gpu=require_gpu, visible_devices=visible_devices, timeout=timeout)
    except (tarfile.TarError, OSError) as exc:
        return [f"{archive}: cannot unpack runtime libraries for --hip-probe ({exc})"], {"archive": str(archive), "ok": False}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="package folders or libhsa-runtime64.so* files to audit")
    ap.add_argument("--archive", action="append", default=[], type=Path, help="Linux HIP .tar.gz archive to audit (repeatable)")
    ap.add_argument("--hip-probe", action="store_true", help="execute real isolated env -i hsa_init() + hipGetDeviceCount() probe (Linux)")
    ap.add_argument("--require-gpu", action="store_true", help="with --hip-probe: fail if /dev/kfd is absent or device_count < 1")
    ap.add_argument("--visible-devices", default=None, help="with --hip-probe: explicit HIP_VISIBLE_DEVICES value")
    a = ap.parse_args(argv)
    if not a.paths and not a.archive:
        ap.print_help()
        return 2

    status = 0
    for p in a.paths:
        bad = check_folder(p)
        if not bad and a.hip_probe:
            probe_bad, info = probe_folder(p, require_gpu=a.require_gpu, visible_devices=a.visible_devices)
            bad += probe_bad
            if info.get("ok"):
                print(
                    f"{p}: HIP probe ok (hsa_init=0, hip_devices={info.get('device_count')}, "
                    f"hip_ver={info.get('hip_runtime_version')}, rocr={info.get('rocr_build_id', 'unknown')})"
                )
            elif info.get("skipped_no_kfd") and not probe_bad:
                print(f"{p}: HIP probe skipped (/dev/kfd absent)")
        if bad:
            for line in bad:
                print(line)
            status = 1
        elif not a.hip_probe:
            print(f"{p}: HIP runtime check ok")

    for arc in a.archive:
        bad = check_archive(arc)
        if not bad and a.hip_probe:
            probe_bad, info = probe_archive(arc, require_gpu=a.require_gpu, visible_devices=a.visible_devices)
            bad += probe_bad
            if info.get("ok"):
                print(
                    f"{arc}: HIP probe ok (hsa_init=0, hip_devices={info.get('device_count')}, "
                    f"hip_ver={info.get('hip_runtime_version')}, rocr={info.get('rocr_build_id', 'unknown')})"
                )
            elif info.get("skipped_no_kfd") and not probe_bad:
                print(f"{arc}: HIP probe skipped (/dev/kfd absent)")
        if bad:
            for line in bad:
                print(line)
            status = 1
        elif not a.hip_probe:
            print(f"{arc}: HIP runtime archive check ok")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
