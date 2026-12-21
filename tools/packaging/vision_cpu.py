#!/usr/bin/env python3
"""Build the CPU picture reader `strata-vision` for an engine package that has no GPU reader of its own (the Intel Arc / SYCL q4_lite packages).  Local only: nothing is uploaded.

    python tools/packaging/vision_cpu.py --build-dir <folder> [--vcvars <vcvars64.bat>] [--jobs 4] [--symbols]      # prints the path of the program

`strata-vision` is Strata's own picture reader (terminal/tools/vision/own: no llama.cpp source, no GPU runtime).  This is the same CPU program the AMD packages carry beside `strata-vision-hip`
(build_hip_linux.sh) and the CUDA packages run without --gpu: a portable build (AVX2 baseline, the tower picks its kernel tier at run time, a static MSVC runtime on Windows), so it starts on every PC
and imports nothing of the oneAPI runtime.  With it in the folder the main `strata` route of a Qwen4 .strata tier reads pictures on Intel Arc (package_engine.py then writes the capability word
`strata_vision` into the manifest, and the Control moves a spilling tier with Read pictures on to the main route only for a package that holds it).

On Windows the compiler is MSVC (`cl`) under the Visual Studio environment of --vcvars (no oneAPI environment: nothing of it is needed); on Linux the system compiler (CC / CXX when set).
--symbols adds -DSTRATA_KEEP_SYMBOLS=ON (the release keeps a symbol file per program: keep_symbols.py).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "terminal" / "tools" / "vision"
WINDOWS = os.name == "nt"
EXE = "strata-vision.exe" if WINDOWS else "strata-vision"


def configure_flags(*, symbols: bool, windows: bool = WINDOWS) -> list[str]:
    """The cmake flags of the CPU reader: Release, portable, no GPU backend (STRATA_VISION_CUDA / HIP / SYCL stay OFF), MSVC on Windows."""
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_PORTABLE=ON", "-DSTRATA_VISION_CUDA=OFF", "-DSTRATA_VISION_HIP=OFF", "-DSTRATA_VISION_SYCL=OFF"]
    if windows:
        flags += ["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"]
    else:
        if os.environ.get("CC"):
            flags.append("-DCMAKE_C_COMPILER=" + os.environ["CC"])
        if os.environ.get("CXX"):
            flags.append("-DCMAKE_CXX_COMPILER=" + os.environ["CXX"])
    if symbols:
        flags.append("-DSTRATA_KEEP_SYMBOLS=ON")
    return flags


def run(cmd: list[str], vcvars: str | None) -> None:
    if vcvars and WINDOWS:
        line = 'call "{}" >nul && '.format(vcvars.replace("/", "\\")) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True)
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)


def build(build_dir: Path, *, vcvars: str | None = None, jobs: int = 4, symbols: bool = False) -> Path:
    """Configure and build terminal/tools/vision in `build_dir`; returns the program (build_dir/bin/strata-vision[.exe]).  Raises when it was not made."""
    build_dir = Path(build_dir)
    run(["cmake", "-G", "Ninja", "-S", str(SRC), "-B", str(build_dir), *configure_flags(symbols=symbols)], vcvars)
    run(["cmake", "--build", str(build_dir), "--target", "strata-vision", "--", "-j", str(jobs)], vcvars)
    exe = build_dir / "bin" / EXE
    if not exe.is_file():
        raise SystemExit(f"vision_cpu.py: {exe} was not made")
    return exe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", type=Path, required=True)
    ap.add_argument("--vcvars", default=None, help="vcvars64.bat of Visual Studio (Windows)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--symbols", action="store_true", help="host debug information for the symbol file (STRATA_KEEP_SYMBOLS)")
    a = ap.parse_args(argv)
    if WINDOWS and not a.vcvars:
        ap.error("--vcvars is needed on Windows")
    print(build(a.build_dir, vcvars=a.vcvars, jobs=a.jobs, symbols=a.symbols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
