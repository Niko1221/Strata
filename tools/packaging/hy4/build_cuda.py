#!/usr/bin/env python3
"""Build and package the dual-target CUDA Hy4-Flash shape engine (`strata-hy4`, shape `hy4`, #12158).

Builds BOTH binaries in one clean CUDA configure (`-DSTRATA_BUILD_HY4=ON -DSTRATA_BUILD_HY4_FLASH=ON`):
  - `strata-hy4`      : legacy SQ `.strata` pack engine (`engine/src/hy4flash/run`)
  - `strata-hy4-gguf` : Hy4.1-Flash direct-GGUF engine (`engine/src/hy4flash_gguf`)

Packages both into the `strata-hy4` shape component via `tools/packaging/package_engine.py --shape hy4`
so existing SQ `.strata` configs AND Hy4.1-Flash GGUF configs both resolve cleanly after `strata update`.
Local only: nothing is uploaded or signed here.

    python tools/packaging/hy4/build_cuda.py --variant cuda13 --dry-run
    python tools/packaging/hy4/build_cuda.py --variant cuda12 --platform linux-x86_64
    python tools/packaging/hy4/build_cuda.py --variant cuda13 --platform windows-x86_64
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PACK = REPO / "tools" / "packaging"

SHAPE = "hy4"
SQ_PROGRAM = "strata-hy4"
GGUF_PROGRAM = "strata-hy4-gguf"

CUDA_ARCHS = {
    "cuda13": "75;80;86;89;90;120a",
    "cuda12": "60;61;70;75;80;86;89;90;120a",
}
MIN_DRIVER = {"cuda13": "580.65", "cuda12": "575.51"}


def host_platform() -> str:
    if sys.platform == "win32":
        return "windows-x86_64"
    machine = os.uname().machine.lower() if hasattr(os, "uname") else "x86_64"
    return "linux-aarch64" if machine in ("arm64", "aarch64") else "linux-x86_64"


def engine_version(repo: Path) -> str:
    text = (repo / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"project\([^)]*VERSION\s+([0-9][0-9.]*)", text)
    if not m:
        raise SystemExit("build_cuda.py: cannot read project VERSION from engine/CMakeLists.txt")
    return m.group(1)


def cuda_arch_list(cmake_archs: str) -> str:
    items = [x.strip() for x in cmake_archs.replace(",", ";").split(";") if x.strip()]
    reals = [f"{a}-real" for a in items]
    last_num = re.match(r"(\d+)", items[-1]).group(1)  # type: ignore[union-attr]
    return ";".join(reals + [f"{last_num}-virtual"])


def manifest_cuda_archs(cmake_archs: str) -> list[str]:
    nums: list[str] = []
    for item in cmake_archs.replace(",", ";").split(";"):
        m = re.match(r"(\d+)", item.strip())
        if m and m.group(1) not in nums:
            nums.append(m.group(1))
    return [f"sm_{n}" for n in nums] + [f"compute_{max(nums, key=int)}"]


def configure_cmd(repo: Path, build: Path, variant: str, archs: str, platform: str) -> list[str]:
    sm60 = "ON" if variant == "cuda12" else "OFF"
    cmd = [
        "cmake", "-G", "Ninja",
        "-S", str(repo / "engine"),
        "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_PORTABLE=ON",
        f"-DSTRATA_EXPERIMENTAL_SM60={sm60}",
        "-DSTRATA_BUILD_HY4=ON",
        "-DSTRATA_BUILD_HY4_FLASH=ON",
        "-DSTRATA_BUILD_INKLING=OFF",
        "-DSTRATA_BUILD_INKLING2=OFF",
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch_list(archs)}",
    ]
    if platform.startswith("linux"):
        cmd += [
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_SKIP_BUILD_RPATH=OFF",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
        ]
    return cmd


def build_cmd(build: Path, jobs: int) -> list[str]:
    return ["cmake", "--build", str(build), "--target", SQ_PROGRAM, GGUF_PROGRAM, "-j", str(jobs)]


def verify_dual_stage(stage: Path, platform: str) -> None:
    ext = ".exe" if platform.startswith("windows") else ""
    sq_bin = stage / (SQ_PROGRAM + ext)
    gguf_bin = stage / (GGUF_PROGRAM + ext)
    if not sq_bin.is_file():
        raise SystemExit(f"build_cuda.py: missing legacy .strata binary {sq_bin}")
    if not gguf_bin.is_file():
        raise SystemExit(f"build_cuda.py: missing GGUF-native binary {gguf_bin}")
    sq_bytes = sq_bin.read_bytes()
    gguf_bytes = gguf_bin.read_bytes()
    if b"STRATA\x00\x01" not in sq_bytes and b".strata" not in sq_bytes:
        raise SystemExit(f"build_cuda.py: {sq_bin.name} does not contain .strata reader markers")
    if b"HY4_FLASH_EXPERT_HOST mode=" not in gguf_bytes and b"--expert-vram" not in gguf_bytes:
        raise SystemExit(f"build_cuda.py: {gguf_bin.name} does not contain GGUF-native capability markers")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & package dual-target CUDA strata-hy4 (SQ .strata + GGUF).")
    ap.add_argument("--variant", choices=("cuda12", "cuda13"), default="cuda13")
    ap.add_argument("--platform", default=host_platform())
    ap.add_argument("--archs", default="")
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8)))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    archs = a.archs or CUDA_ARCHS[a.variant]
    ver = engine_version(REPO)
    build = Path(a.build_dir) if a.build_dir else REPO / f"build-hy4-{a.variant}"
    out = Path(a.out) if a.out else REPO / f"out-hy4-{a.variant}"
    cfg_cmd = configure_cmd(REPO, build, a.variant, archs, a.platform)
    bld_cmd = build_cmd(build, a.jobs)
    arch_flags = [tok for arch in manifest_cuda_archs(archs) for tok in ("--arch", arch)]
    ext = ".exe" if a.platform.startswith("windows") else ""

    if a.dry_run:
        print(json.dumps({
            "shape": SHAPE,
            "version": ver,
            "variant": a.variant,
            "platform": a.platform,
            "binaries": [SQ_PROGRAM + ext, GGUF_PROGRAM + ext],
            "configure": cfg_cmd,
            "build": bld_cmd,
            "manifest_archs": manifest_cuda_archs(archs),
        }, indent=2))
        return 0

    subprocess.run(cfg_cmd, check=True)
    subprocess.run(bld_cmd, check=True)

    with tempfile.TemporaryDirectory(prefix="strata-hy4-stage-") as tmp:
        stage = Path(tmp)
        for name in (SQ_PROGRAM + ext, GGUF_PROGRAM + ext):
            src = build / name
            if not src.is_file():
                src = build / "Release" / name
            shutil.copy2(src, stage / name)
        verify_dual_stage(stage, a.platform)
        if a.platform.startswith("linux"):
            cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
            for name in (SQ_PROGRAM, GGUF_PROGRAM):
                subprocess.run([
                    sys.executable, str(PACK / "collect_libs.py"),
                    "--binary", str(stage / name),
                    "--search", str(Path(cuda_home) / "lib64"),
                    "--out", str(stage),
                    "--also", "libcublasLt.so*",
                ], check=True)
        (stage / "BUILD.json").write_text(json.dumps({
            "version": ver,
            "source": "tools/packaging/hy4/build_cuda.py",
            "shape": SHAPE,
            "archs": archs,
            "variant": a.variant,
            "dual_targets": [SQ_PROGRAM + ext, GGUF_PROGRAM + ext],
        }, indent=2) + "\n", encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        pkg_cmd = [
            sys.executable, str(PACK / "package_engine.py"),
            "--src", str(stage),
            "--backend", "cuda",
            "--version", ver,
            "--out", str(out),
            "--shape", SHAPE,
            *arch_flags,
            "--min-driver", f"nvidia={MIN_DRIVER[a.variant]}",
            "--variant", a.variant,
            "--platform", a.platform,
            "--build-id", f"release-{ver}-hy4-{a.variant}",
            "--include", f"{GGUF_PROGRAM}*",
            "--include", "SYSTEM-LIBS.txt",
            "--include", "licenses/*",
        ]
        subprocess.run(pkg_cmd, check=True)
        for d in sorted(p for p in out.iterdir() if p.is_dir()):
            subprocess.run([sys.executable, str(PACK / "package_engine.py"), "--verify", str(d)], check=True)
            subprocess.run([sys.executable, str(PACK / "binary_deps.py"), str(d)], check=True)
    print(f"built dual-target strata-hy4 package in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
