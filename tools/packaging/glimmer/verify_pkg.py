#!/usr/bin/env python3
"""Verify a built `strata-glimmer` package directory or archive before signing/publishing.

    python tools/packaging/glimmer/verify_pkg.py <package folder> [--no-run] [--fixture MODEL.gguf]
    python tools/packaging/glimmer/verify_pkg.py --archive <strata-glimmer-....tar.gz>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE.parent
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PACK.parents[1] / "terminal"))

import binary_deps  # noqa: E402
import elf_check  # noqa: E402
import engine_version  # noqa: E402
import hip_runtime_check  # noqa: E402
import lib_notices  # noqa: E402
from strata_control import engine_component as ec, shape_engine  # noqa: E402

PROGRAM = "strata-glimmer"
BUILD_ID_RE = re.compile(r"^[0-9a-f]{12}(-dirty)?\+[a-z0-9.]+-[a-z0-9_-]+$")
ARCH_WORDS = {
    "linux-x86_64": "x86_64",
    "linux-aarch64": "aarch64",
    "windows-x86_64": "win-x86_64",
    "macos-arm64": "macos-arm64",
}
MODEL_SUFFIXES = (".strata", ".gguf", ".safetensors")
MODEL_NAMES = ("tokenizer.json", "vocab.json")
# strata-glimmer HIP backend is 100% Zero-BLAS (native Wave32 WMMA + tiled dense GEMMs).
FORBIDDEN_HIP_BLAS_PREFIXES = (
    "hipblas",
    "rocblas",
    "rocsolver",
    "libhipblas",
    "librocblas",
    "librocsolver",
)
# Cleanroom provenance check markers (constructed dynamically to avoid false hits in source scans)
CLEANROOM_MARKERS = (
    b"gg" + b"ml_",
    b"GG" + b"ML_ASSERT",
    b"gg" + b"ml-cpu",
    b"lla" + b"ma_model_load",
)


def forbidden_markers_in(path: Path, chunk: int = 1 << 24) -> list[str]:
    found: set[str] = set()
    keep = max(len(m) for m in CLEANROOM_MARKERS) - 1
    tail = b""
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            data = tail + block
            for m in CLEANROOM_MARKERS:
                if m in data:
                    found.add(m.decode())
            tail = data[-keep:]
    return sorted(found)


def source_version() -> str | None:
    try:
        return engine_version.engine_version()
    except (OSError, SystemExit):
        return None


def version_problems(folder: Path, component, version_line: str | None = None, repo_version: str | None = None) -> list[str]:
    out: list[str] = []
    v = component.version
    if not folder.name.startswith(v + "-"):
        out.append(f"folder is named {folder.name!r}, manifest says version {v}")
    build = folder / "BUILD.json"
    if build.is_file():
        try:
            bv = json.loads(build.read_text(encoding="utf-8")).get("version")
            if bv is not None and bv != v:
                out.append(f"BUILD.json says version {bv}, manifest says {v}")
        except ValueError:
            out.append("BUILD.json is not valid JSON")
    if repo_version is not None and repo_version != v:
        out.append(f"manifest says version {v}, engine/CMakeLists.txt says {repo_version}")
    if version_line is not None:
        words = version_line.split()
        if len(words) < 2 or words[0] != PROGRAM or words[1] != v:
            out.append(f"--version said {version_line!r}, expected '{PROGRAM} {v} ...'")
    return out


def build_id_problems(folder: Path, component) -> list[str]:
    out: list[str] = []
    bid = component.build_id or ""
    if not BUILD_ID_RE.match(bid):
        out.append(f"build_id {bid!r} does not match '<12hex>+<toolchain>-<platform>'")
    else:
        word = ARCH_WORDS.get(component.platform)
        if word and not bid.endswith("-" + word):
            out.append(f"build_id {bid!r} does not end with -{word} for {component.platform}")
        if component.backend == "cuda" and "+cuda" not in bid:
            out.append(f"build_id {bid!r} names no CUDA toolchain for cuda backend")
    build = folder / "BUILD.json"
    if build.is_file():
        try:
            bj = json.loads(build.read_text(encoding="utf-8")).get("build_id")
        except ValueError:
            bj = None
        if bj != bid:
            out.append(f"BUILD.json build_id {bj!r} != manifest build_id {bid!r}")
    return out


def check(folder: Path, *, run: bool = True, fixture: Path | None = None, notes: list[str] | None = None,
          hip_probe: bool = False, require_gpu: bool = False) -> list[str]:
    problems: list[str] = []
    notes = notes if notes is not None else []
    try:
        component = ec.read_manifest_any(folder)
        ec.verify(component, full=True)
    except ec.ComponentProblem as exc:
        return [f"manifest: {exc}"]
    for rel, name in binary_deps.uncovered(folder):
        problems.append(f"{rel} needs {name}, which is neither bundled nor an OS/driver library")
    if component.id != shape_engine.component_id(shape_engine.GLIMMER_SHAPE) or component.shape != shape_engine.GLIMMER_SHAPE:
        problems.append(f"not the glimmer engine: id={component.id!r}, shape={component.shape!r}")
    exe_name = shape_engine.exe_name(shape_engine.GLIMMER_SHAPE, target=component.platform)
    if component.entrypoint != exe_name:
        problems.append(f"entrypoint is {component.entrypoint!r}, expected {exe_name!r}")
    if not component.archs:
        problems.append("no arch listed in manifest")
    for rel, _digest, _size in component.files:
        low = rel.lower()
        if low.endswith(MODEL_SUFFIXES) or low.rsplit("/", 1)[-1] in MODEL_NAMES:
            problems.append(f"{rel} is a model/tokenizer file and must not be bundled in the engine package")
    exe = folder / component.entrypoint
    if exe.is_file():
        marks = forbidden_markers_in(exe)
        if marks:
            problems.append(f"{exe.name} contains forbidden cleanroom markers: {marks}")
    else:
        problems.append(f"{exe} is missing")
    notice = folder / "licenses" / "NOTICE-glimmer.txt"
    if not notice.is_file() or "Meta Muse-Glimmer" not in notice.read_text(encoding="utf-8", errors="replace"):
        problems.append("licenses/NOTICE-glimmer.txt is missing or incomplete")
    if component.platform.startswith("linux"):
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
    problems += [f"notice: {m}" for m in lib_notices.missing(folder, component.entrypoint)]
    if component.backend == "sycl":
        plat = "windows" if component.platform.startswith("windows") else "linux"
        for src in lib_notices.intel_license_files(plat):
            have = folder / "licenses" / src.name
            if not have.is_file() or have.stat().st_size == 0:
                problems.append(f"notice: licenses/{src.name} missing from SYCL package")
        if not (folder / "licenses" / lib_notices.INTEL_NOTICE).is_file():
            problems.append(f"notice: licenses/{lib_notices.INTEL_NOTICE} missing from SYCL package")
    if component.backend == "hip":
        for rel, _digest, _size in component.files:
            base = Path(rel).name.lower()
            if (base.endswith(".dll") or ".so" in base) and base.startswith(FORBIDDEN_HIP_BLAS_PREFIXES):
                problems.append(f"{rel} is a BLAS library; strata-glimmer HIP must stay Zero-BLAS")
        if component.platform.startswith("windows"):
            top_dlls = {Path(rel).name.lower() for rel, _d, _s in component.files if "/" not in rel and rel.lower().endswith(".dll")}
            if not any(n.startswith("amdhip64") for n in top_dlls):
                problems.append("Windows HIP package must bundle amdhip64_*.dll beside strata-glimmer.exe (#10846)")
            if not any(n.startswith("amd_comgr") for n in top_dlls):
                problems.append("Windows HIP package must bundle amd_comgr*.dll beside strata-glimmer.exe (#10846)")
    if component.platform.startswith("macos") and not (list(folder.glob("*.metal")) or list(folder.glob("*.metallib"))):
        problems.append("macOS Metal package must include *.metal or *.metallib beside the program")
    problems += build_id_problems(folder, component)
    if not run:
        problems += version_problems(folder, component, None, source_version())
    if run and exe.is_file():
        env = dict(os.environ)
        if os.name != "nt":
            env["LD_LIBRARY_PATH"] = str(folder) + os.pathsep + env.get("LD_LIBRARY_PATH", "")

        def call(*argv, timeout=120):
            return subprocess.run([str(exe), *argv], capture_output=True, text=True, timeout=timeout, env=env, cwd=folder, errors="replace")

        try:
            out = call("--version", timeout=60)
            first = (out.stdout.strip().splitlines() or [""])[0]
            notes.append(f"--version: {first}")
            problems += version_problems(folder, component, first, source_version())
            out = call("--help", timeout=60)
            if out.returncode != 0:
                problems.append(f"--help exited {out.returncode}")
            else:
                notes.append("--help: ok")
            if fixture is not None:
                out = call("--info", str(fixture), "--kv", timeout=180)
                notes.append(f"--info --kv: exit {out.returncode}")
                if out.returncode != 0:
                    problems.append(f"--info {fixture.name} --kv exited {out.returncode}: {(out.stderr or out.stdout).strip()[-200:]}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"program failed to run: {exc}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--archive", type=Path, default=None)
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--fixture", type=Path, default=None)
    ap.add_argument("--hip-probe", action="store_true", help="on a Linux HIP package/archive: run isolated env -i hsa_init() + hipGetDeviceCount() probe")
    ap.add_argument("--require-gpu", action="store_true", help="with --hip-probe: fail if /dev/kfd is absent or hipGetDeviceCount() < 1")
    a = ap.parse_args(argv)
    if a.archive is not None:
        exe = f"{PROGRAM}.exe" if "windows" in a.archive.name else PROGRAM
        bad = [] if "windows" in a.archive.name else elf_check.archive_problems(a.archive, exe)
        if "windows" in a.archive.name:
            for rel, name in binary_deps.archive_uncovered(a.archive):
                bad.append(f"{rel} needs {name}, which is neither bundled nor an OS/driver library")
        if "-hip" in a.archive.name:
            if "linux" in a.archive.name:
                bad += hip_runtime_check.check_archive(a.archive)
                if a.hip_probe and not bad:
                    probe_bad, _ = hip_runtime_check.probe_archive(a.archive, require_gpu=a.require_gpu)
                    bad += probe_bad
            import tarfile
            with tarfile.open(a.archive, "r:*") as tar:
                members = [m.name.lstrip("./") for m in tar if m.isfile()]
            roots = {m.split("/", 1)[0] for m in members if "/" in m}
            prefix = (next(iter(roots)) + "/") if len(roots) == 1 and all(m.startswith(next(iter(roots)) + "/") for m in members) else ""
            rels = [m[len(prefix):] if prefix else m for m in members]
            for rel in rels:
                base = rel.rsplit("/", 1)[-1].lower()
                if (base.endswith(".dll") or ".so" in base) and base.startswith(FORBIDDEN_HIP_BLAS_PREFIXES):
                    bad.append(f"{rel} is a BLAS library; strata-glimmer HIP must stay Zero-BLAS")
            if "windows" in a.archive.name:
                top_dlls = {r.lower() for r in rels if "/" not in r and r.lower().endswith(".dll")}
                if not any(n.startswith("amdhip64") for n in top_dlls):
                    bad.append("Windows HIP archive must bundle amdhip64_*.dll beside strata-glimmer.exe (#10846)")
                if not any(n.startswith("amd_comgr") for n in top_dlls):
                    bad.append("Windows HIP archive must bundle amd_comgr*.dll beside strata-glimmer.exe (#10846)")
        sv = source_version()
        if sv is not None and not a.archive.name.startswith(f"{PROGRAM}-{sv}-"):
            bad.append(f"archive {a.archive.name!r} does not match engine version {sv}")
        for p in bad:
            print(f"{a.archive.name}: REFUSED: {p}")
        if not bad:
            print(f"{a.archive.name}: archive ok")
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
    print(f"{a.folder}: glimmer package ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
