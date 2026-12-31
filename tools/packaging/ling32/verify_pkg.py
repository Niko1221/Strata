#!/usr/bin/env python3
"""Check a finished strata-ling32 package folder (the output of build_linux.sh / build_windows.py), before anything is signed or uploaded.

    python tools/packaging/ling32/verify_pkg.py <package folder> [--no-run] [--fixture MODEL.strata]
    python tools/packaging/ling32/verify_pkg.py --archive <strata-ling32-....tar.gz>      # the archive as it would be uploaded: the program must be executable (0755) in the tar header

What it checks (exit 0 when all pass, 1 with the reasons):
  1. the manifest and every file's size and sha256 (package_engine.py --verify) and that no import is missing (binary_deps);
  2. the manifest is the Ling engine: id and name `strata-ling32`, shape `ling32`, entrypoint `strata-ling32[.exe]`, a backend, at least one arch;
  3. the program holds no ggml symbol or string (the engine is Strata's own code: no llama.cpp / ggml in a Ling package);
  4. the licence notice is in the package (licenses/NOTICE-ling32.txt) and names the MIT sidecar; every bundled shared library has its own notice in licenses/ (tools/packaging/lib_notices.py: ROCm, LLVM, the
     ROCm system libraries, NVIDIA CUDA runtime, Visual C++ runtime ...), and a library with no rule is a failure;
  5. unless --no-run: `strata-ling32 --version` (the libraries beside it on the loader path) prints `strata-ling32 <version>`; with --fixture MODEL: `--info MODEL --kv` prints the
     facts serve reads (`arch=ling32`, `mtp=1`) - run it on a machine of the package's platform and backend (a CUDA package needs the driver's libcuda to start).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE.parent
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PACK.parents[1] / "terminal"))

import binary_deps  # noqa: E402
import hip_runtime_check  # noqa: E402
import lib_notices  # noqa: E402
import elf_check  # noqa: E402
import engine_version  # noqa: E402
from strata_control import engine_component as ec, shape_engine  # noqa: E402

GGML_MARKERS = (b"ggml_", b"GGML_ASSERT", b"ggml-cpu", b"llama_model_load")


def ggml_in(path: Path, chunk: int = 1 << 24) -> list[str]:
    """The ggml markers found in a file (read in blocks, with an overlap so a marker on a boundary is not missed)."""
    found: set[str] = set()
    keep = max(len(m) for m in GGML_MARKERS) - 1
    tail = b""
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            data = tail + block
            for m in GGML_MARKERS:
                if m in data:
                    found.add(m.decode())
            tail = data[-keep:]
    return sorted(found)


def version_problems(folder: Path, component, version_line: str | None = None, repo_version: str | None = None) -> list[str]:
    """One version everywhere: the manifest, the folder name (<version>-<platform>-<backend>), BUILD.json, the program's `--version` line (when it was run) and the engine version of the
    source tree (engine/CMakeLists.txt, tools/packaging/ling32/engine_version.py) must all say the same."""
    out: list[str] = []
    v = component.version
    if not folder.name.startswith(v + "-"):
        out.append(f"the folder is named {folder.name!r}, the manifest says version {v}")
    build = folder / "BUILD.json"
    if build.is_file():
        try:
            bv = json.loads(build.read_text(encoding="utf-8")).get("version")
            if bv is not None and bv != v:
                out.append(f"BUILD.json says version {bv}, the manifest says {v}")
        except ValueError:
            pass
    if repo_version is not None and repo_version != v:
        out.append(f"the manifest says version {v}, the source tree's engine version is {repo_version} (engine/CMakeLists.txt)")
    if version_line is not None:
        words = version_line.split()
        if len(words) < 2 or words[0] != "strata-ling32" or words[1] != v:
            out.append(f"the program says {version_line!r}, the manifest says version {v}")
    return out


def source_version() -> str | None:
    try:
        return engine_version.engine_version()
    except (OSError, SystemExit):
        return None


def check(folder: Path, *, run: bool = True, fixture: Path | None = None, notes: list[str] | None = None,
          hip_probe: bool = False, require_gpu: bool = False) -> list[str]:
    """The problems found (empty: the package is fine).  `notes` collects what was seen (the `--version` line, the `--info --kv` line) so a pass can say it."""
    problems: list[str] = []
    notes = notes if notes is not None else []
    try:
        component = ec.read_manifest_any(folder)
        ec.verify(component, full=True)
    except ec.ComponentProblem as exc:
        return [f"manifest: {exc}"]
    for rel, name in binary_deps.uncovered(folder):
        problems.append(f"{rel} needs {name}, which is neither bundled nor an OS / GPU driver library")
    if component.id != shape_engine.component_id(shape_engine.LING32_SHAPE) or component.shape != shape_engine.LING32_SHAPE:
        problems.append(f"not the Ling engine: id {component.id!r}, shape {component.shape!r}")
    exe_name = shape_engine.exe_name(shape_engine.LING32_SHAPE, target=component.platform)
    if component.entrypoint != exe_name:
        problems.append(f"entrypoint is {component.entrypoint!r}, expected {exe_name!r}")
    if not component.archs:
        problems.append("no arch in the manifest")
    exe = folder / component.entrypoint
    if exe.is_file():
        marks = ggml_in(exe)
        if marks:
            problems.append(f"{exe.name} holds ggml markers {marks}: a Ling package has no llama.cpp / ggml in it")
    else:
        problems.append(f"{exe} is missing")
    notice = folder / "licenses" / "NOTICE-ling32.txt"
    if not notice.is_file() or "MIT" not in notice.read_text(encoding="utf-8", errors="replace"):
        problems.append("licenses/NOTICE-ling32.txt is missing or does not name the MIT sidecar")
    if component.platform.startswith("linux"):                                              # every ELF of a Linux package looks for its libraries beside itself ($ORIGIN)
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                problems += elf_check.problems(p)
        if component.backend == "hip":
            problems += hip_runtime_check.check_folder(folder)
            if hip_probe:
                probe_bad, probe_info = hip_runtime_check.probe_folder(folder, require_gpu=require_gpu)
                problems += probe_bad
                if probe_info.get("ok"):
                    notes.append(f"--hip-probe: ok (devices={probe_info.get('device_count')}, rocr={probe_info.get('rocr_build_id', 'unknown')})")
                elif probe_info.get("skipped_no_kfd") and not probe_bad:
                    notes.append("--hip-probe: skipped (/dev/kfd absent)")
    problems += [f"notice: {m}" for m in lib_notices.missing(folder, component.entrypoint)]     # every bundled library has its licence text in licenses/
    if component.backend == "sycl":                                                         # an Intel package: the oneAPI licence texts are required whatever else is checked (never "when the build machine had them")
        plat = "windows" if component.platform.startswith("windows") else "linux"
        texts = lib_notices.intel_license_files(plat)
        if not texts:
            problems.append(f"notice: tools/packaging/notices/{lib_notices.INTEL_SETS[plat]}/ has no Intel oneAPI licence texts")
        for src in texts:
            have = folder / "licenses" / src.name
            if not have.is_file() or have.stat().st_size == 0:
                problems.append(f"notice: licenses/{src.name} (Intel oneAPI licence text) is missing from the SYCL package")
        if not (folder / "licenses" / lib_notices.INTEL_NOTICE).is_file():
            problems.append(f"notice: licenses/{lib_notices.INTEL_NOTICE} is missing from the SYCL package")
    if not run:
        problems += version_problems(folder, component, None, source_version())
    if run and exe.is_file():
        env = dict(os.environ)
        if os.name != "nt":
            env["LD_LIBRARY_PATH"] = str(folder) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        try:
            out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60, env=env, cwd=folder)
            first = (out.stdout.strip().splitlines() or [""])[0]
            notes.append(f"--version: {first}")
            if not first.startswith("strata-ling32"):
                problems.append(f"--version said {first!r} (exit {out.returncode}), not 'strata-ling32 <version>'")
            else:
                problems += version_problems(folder, component, first, source_version())
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"--version did not run: {exc}")
        if fixture is not None:
            try:
                out = subprocess.run([str(exe), "--info", str(fixture), "--kv"], capture_output=True, text=True, timeout=120, env=env, cwd=folder)
                line = (out.stdout.strip().splitlines() or [""])[0]
                notes.append(f"--info --kv: {line}")
                facts = dict(p.split("=", 1) for p in line.split() if "=" in p)
                if facts.get("arch") != "ling32" or facts.get("mtp") != "1":
                    problems.append(f"--info --kv said {line!r}: expected arch=ling32 and mtp=1")
            except (OSError, subprocess.TimeoutExpired) as exc:
                problems.append(f"--info --kv did not run: {exc}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--archive", type=Path, default=None, help="check the tar headers of an archive (a Linux / macOS program must be executable) instead of a folder")
    ap.add_argument("--no-run", action="store_true", help="do not start the program (a package of another platform or backend)")
    ap.add_argument("--fixture", type=Path, default=None, help="a small .strata model: `--info MODEL --kv` must say arch=ling32 mtp=1")
    ap.add_argument("--hip-probe", action="store_true", help="on a Linux HIP package/archive: run isolated env -i hsa_init() + hipGetDeviceCount() probe")
    ap.add_argument("--require-gpu", action="store_true", help="with --hip-probe: fail if /dev/kfd is absent or hipGetDeviceCount() < 1")
    a = ap.parse_args(argv)
    if a.archive is not None:
        exe = "strata-ling32.exe" if "windows" in a.archive.name else "strata-ling32"
        bad = [] if "windows" in a.archive.name else elf_check.archive_problems(a.archive, exe)
        if "linux" in a.archive.name and "-hip" in a.archive.name:
            bad += hip_runtime_check.check_archive(a.archive)
            if a.hip_probe and not bad:
                probe_bad, _ = hip_runtime_check.probe_archive(a.archive, require_gpu=a.require_gpu)
                bad += probe_bad
        sv = source_version()
        if sv is not None and not a.archive.name.startswith(f"strata-ling32-{sv}-"):
            bad.append(f"the archive is named {a.archive.name!r}, the engine version is {sv} (strata-ling32-{sv}-<platform>-<backend>.tar.gz)")
        for p in bad:
            print(f"{a.archive.name}: REFUSED: {p}")
        if not bad:
            print(f"{a.archive.name}: archive modes ok" + (" (a Windows archive: no execute bit needed)" if "windows" in a.archive.name else ""))
        return 1 if bad else 0
    if a.folder is None:
        ap.error("a package folder or --archive FILE is required")
    notes: list[str] = []
    problems = check(a.folder, run=not a.no_run, fixture=a.fixture, notes=notes,
                     hip_probe=a.hip_probe, require_gpu=a.require_gpu)
    for n in notes:
        print(f"{a.folder}: {n}")
    if problems:
        for p in problems:
            print(f"{a.folder}: REFUSED: {p}")
        return 1
    print(f"{a.folder}: ling32 package ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
