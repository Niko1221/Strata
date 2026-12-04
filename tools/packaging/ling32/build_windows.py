<<<<<<< Updated upstream
<<<<<<< Updated upstream
#!/usr/bin/env python3
"""Build the Windows package of the Ling-3.2-Air engine (strata-ling32.exe).  Local only: nothing is uploaded.

    python tools/packaging/ling32/build_windows.py --version 0.2.25 --backend cuda --cuda-variant cuda13 --vcvars "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat"
    python tools/packaging/ling32/build_windows.py --version 0.2.25 --backend hip --hip-archs "gfx1151;gfx1201" --rocm C:/path/to/rocm

CUDA: MSVC + the CUDA toolkit of the variant (CUDA_PATH names it; its bin/x64 DLLs are bundled by package_engine.py).  HIP: the ROCm SDK (hipcc, `--rocm`) as the 0.2.24 AMD packages.
`--vcvars` is the Visual Studio environment script to run the build under (omit it from an "x64 Native Tools" prompt).  Steps: configure + build `strata-ling32` from engine/src/ling32, stage
the program + BUILD.json + licences, check that it names itself (`--version`), package it with package_engine.py --shape ling32, then verify_pkg.py.  On the owner PC a build is a heavy job
(jobq --lock heavy) of 5 to 15 minutes.

CUDA archs default to "75;80;86;89;120" for cuda13 (Turing sm_75 with the SIMT kernels, then Ampere and newer) and to "61;70;75;80;86;89;120" for cuda12 (CUDA 13 cannot compile for Pascal sm_61 or Volta sm_70).  Run on the real model: sm_61 (GTX 1070 Ti), sm_70 (V100), sm_75, sm_86 and sm_120; the others are compiled only: say so in the release notes or pass --cuda-archs.
HIP archs default to the release list gfx1030 gfx1031 gfx1032 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1200 gfx1201 (the model ran on gfx1151 and gfx1201 only; owner 2026-12-02: RDNA2 and RDNA3 are targets).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACK = REPO / "tools" / "packaging"


#: more environment scripts to run after vcvars (the Intel oneAPI setvars.bat of a SYCL build)
ENV_SCRIPTS: list[str] = []


def run(cmd: list[str], vcvars: str | None, cwd: Path | None = None, env: dict | None = None) -> None:
    if vcvars:
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + "".join('call "{}" --force >nul && '.format(s.replace("/", "\\")) for s in ENV_SCRIPTS) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd, env=env)      # one string: cmd's own quoting (/s strips the outer pair), not Python's list quoting
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd, env=env)


def vc_redist_dirs(vcvars: str) -> list[str]:
    """The folder of the Visual C++ runtime DLLs (msvcp140, vcruntime140, vcruntime140_1) that goes with the Visual Studio of `vcvars`: <VS>/VC/Redist/MSVC/<newest>/x64/Microsoft.VC14x.CRT.
    The engine imports them and a clean PC may not have them, so they travel in the package (package_engine.py bundles what the program imports from --search and writes the notice)."""
    if not vcvars:
        return []
    vc = Path(vcvars).resolve().parents[2]                     # .../VC/Auxiliary/Build/vcvars64.bat -> .../VC
    found = sorted((vc / "Redist" / "MSVC").glob("*/x64/Microsoft.VC*.CRT"))
    return [str(found[-1])] if found else []


def default_cuda_archs(variant: str) -> str:
    """The CUDA architectures of a package: the CUDA 12 build adds Pascal (sm_61) and Volta (sm_70), which CUDA 13 cannot compile for; both ran the real model (L32-SMALL: GTX 1070 Ti, V100)."""
    return "61;70;75;80;86;89;120" if variant == "cuda12" else "75;80;86;89;120"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="", help="not needed: the version is the shared engine version (engine/CMakeLists.txt); if given it must equal it")
    ap.add_argument("--backend", choices=("cuda", "hip", "sycl"), default="cuda")
    ap.add_argument("--oneapi", default=os.environ.get("ONEAPI_ROOT") or "", help="the Intel oneAPI folder (setvars.bat, compiler/latest/bin) of a SYCL build (icx, DPC++ 2026.x); needs --vcvars too")
    ap.add_argument("--sycl-targets", default="spir64,intel_gpu_bmg_g31,intel_gpu_acm_g10", help="SYCL device targets: spir64 = JIT from SPIR-V (any Intel GPU), intel_gpu_bmg_g31 = Arc Pro B70 AOT, intel_gpu_acm_g10 = Alchemist (A750, A770) AOT")
    ap.add_argument("--cuda-variant", choices=("cuda13", "cuda12"), default="cuda13")
    ap.add_argument("--cuda-archs", default="", help="default: 61;70;75;80;86;89;120 for cuda12 (Pascal and Volta run the SIMT kernels: real runs on a GTX 1070 Ti and a V100), 75;80;86;89;120 for cuda13 (CUDA 13 cannot compile for sm_61 / sm_70)")
    ap.add_argument("--cuda-root", default="", help="the CUDA toolkit folder of the variant (default: CUDA_PATH_V13_0 / CUDA_PATH_V12_9, else C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0 / v12.9)")
    ap.add_argument("--hip-archs", default="gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201", help="default: the release list (RDNA2 gfx103x run the float kernels, RDNA3 gfx110x share one WMMA path, Strix Halo gfx1151, RDNA4 gfx120x); the model ran on gfx1151 and gfx1201 only")
    ap.add_argument("--rocm", default=os.environ.get("HIP_PATH") or "", help="the ROCm SDK folder (HIP builds)")
    ap.add_argument("--vcvars", default="", help="vcvars64.bat of Visual Studio, when this is not an x64 Native Tools prompt")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--extra-cmake", default="", help="more configure arguments, space separated")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import engine_version
    ver = engine_version.engine_version(REPO)
    if a.version and a.version != ver:
        ap.error(f"--version {a.version} is not the engine version {ver} (engine/CMakeLists.txt): the version is not taken by hand")
    a.version = ver
    variant = a.cuda_variant if a.backend == "cuda" else ""
    build = a.build_dir or REPO / f"build-ling32-win-{a.backend}{('-' + variant) if variant else ''}"
    out = a.out or REPO / f"out-ling32-win-{variant or a.backend}"
    extra = a.extra_cmake.split()
    if a.backend == "cuda":
        want = "13_0" if variant == "cuda13" else "12_9"
        root = a.cuda_root or os.environ.get(f"CUDA_PATH_V{want}") or f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{want.replace('_', '.')}"
        if not (Path(root) / "bin" / "nvcc.exe").is_file():
            ap.error(f"no nvcc.exe in {root}: install the CUDA toolkit of {variant} or name it with --cuda-root")
        os.environ["CUDA_PATH"] = root                                   # a PATH with an older toolkit first (CUDA 12.6 here) must not decide
        os.environ["PATH"] = str(Path(root) / "bin") + os.pathsep + os.environ.get("PATH", "")
        archs = [x for x in (a.cuda_archs or default_cuda_archs(variant)).replace(",", ";").split(";") if x]
        real = ";".join(f"{x}-real" for x in archs)
        cfg = ["-DLING32_VENDORED_ZSTD=ON", "-DLING32_CUDA=ON", f"-DLING32_CUDA_ARCH={real};{archs[-1]}-virtual", f"-DCMAKE_CUDA_COMPILER={Path(root).as_posix()}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={Path(root).as_posix()}"]
        arch_args = [item for x in archs for item in ("--arch", f"sm_{x}")] + ["--arch", f"compute_{archs[-1]}"]
        driver_args = ["--min-driver", "nvidia=" + ("580.65" if variant == "cuda13" else "575.51")]
        build_id = f"release-{a.version}-ling32-win-{variant}"
    elif a.backend == "sycl":
        # Intel Arc (Level Zero) through oneAPI DPC++ icx.  The flags the engine needs (/fp:precise, IEEE fp32 divide and sqrt, AOT for the targets) are inside engine/src/ling32/CMakeLists.txt.
        # The Level Zero loader and the compute runtime come with the PC's graphics driver; the oneAPI runtime DLLs (sycl, the Unified Runtime and its Level Zero adapter) travel in the package.
        setvars = Path(a.oneapi) / "setvars.bat"
        if not a.vcvars or not setvars.is_file():
            ap.error("a SYCL build needs --vcvars (Visual Studio) and --oneapi <folder with setvars.bat>")
        ENV_SCRIPTS.append(str(setvars))
        targets = a.sycl_targets.replace(";", ",")
        archs = [t.replace("intel_gpu_", "") if t != "spir64" else "intel-arc" for t in targets.split(",") if t]
        cfg = ["-DLING32_VENDORED_ZSTD=ON", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icx", "-DLING32_SYCL=ON", f"-DLING32_SYCL_TARGETS={targets}"]
        arch_args = [item for x in archs for item in ("--arch", x)]
        driver_args = []
        build_id = f"release-{a.version}-ling32-win-sycl"
    else:
        if not a.rocm:
            ap.error("--rocm (or HIP_PATH) names the ROCm SDK for a HIP build")
        archs = [x for x in a.hip_archs.replace(",", ";").split(";") if x]
        rocm = Path(a.rocm)
        for key in ("HIP_PATH", "ROCM_PATH"):                            # the SDK named on the command line decides, not another ROCm that is first on the PATH (a Python wheel's: its folder has no HIP CMake package)
            os.environ[key] = str(rocm)
        os.environ["PATH"] = str(rocm / "bin") + os.pathsep + str(rocm / "lib" / "llvm" / "bin") + os.pathsep + os.environ.get("PATH", "")
        clang = next((c for c in (rocm / "lib" / "llvm" / "bin" / "amdclang++.exe", rocm / "lib" / "llvm" / "bin" / "clang++.exe") if c.is_file()), None)
        bitcode = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"           # the clang of this SDK does not find its own device library without the paths (the Linux build passes them the same way)
        os.environ["HIPFLAGS"] = f"--rocm-path={rocm.as_posix()} --rocm-device-lib-path={bitcode.as_posix()}"
        cfg = ["-DLING32_VENDORED_ZSTD=ON", "-DLING32_HIP=ON", f"-DLING32_HIP_ARCH={';'.join(archs)}", f"-DCMAKE_PREFIX_PATH={rocm.as_posix()}",
               f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm.as_posix()}"] + ([f"-DCMAKE_HIP_COMPILER={clang.as_posix()}"] if clang else [])
        cc = rocm / "lib" / "llvm" / "bin" / "clang.exe"
        if clang and cc.is_file():                                       # CMake refuses to mix the HIP clang with the MSVC cl vcvars puts first for C / C++ ("mixes Clang and MSVC"): one compiler family for all three
            cfg += [f"-DCMAKE_C_COMPILER={cc.as_posix()}", f"-DCMAKE_CXX_COMPILER={(rocm / 'lib' / 'llvm' / 'bin' / 'clang++.exe').as_posix()}"]
        arch_args = [item for x in archs for item in ("--arch", x)]
        driver_args = []
        build_id = f"release-{a.version}-ling32-win-hip"

    run(["cmake", "-G", "Ninja", "-S", str(REPO / "engine" / "src" / "ling32"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", *cfg, *extra], a.vcvars or None)
    run(["cmake", "--build", str(build), "--target", "strata-ling32", "-j", str(os.cpu_count() or 4)], a.vcvars or None)
    exe = next((p for p in (build / "strata-ling32.exe", *build.rglob("strata-ling32.exe")) if p.is_file()), None)
    if exe is None:
        print(f"build_windows.py: strata-ling32.exe was not built in {build}", file=sys.stderr)
        return 1

    stage = Path(tempfile.mkdtemp(prefix="strata-ling32-stage-"))
    try:
        shutil.copy2(exe, stage / "strata-ling32.exe")
        (stage / "BUILD.json").write_text(
            '{"version": "%s", "source": "tools/packaging/ling32/build_windows.py", "backend": "%s", "variant": "%s", "shape": "ling32"}\n' % (a.version, a.backend, variant), encoding="utf-8")
        (stage / "licenses").mkdir()
        for src, name in ((REPO / "LICENSE", "LICENSE-strata.txt"), (PACK / "ling32" / "NOTICE-ling32.txt", "NOTICE-ling32.txt")):
            if src.is_file():
                shutil.copy2(src, stage / "licenses" / name)
        # the licence texts of the bundled libraries are added by package_engine.py (tools/packaging/lib_notices.py); verify_pkg.py checks them
        first = subprocess.run([str(stage / "strata-ling32.exe"), "--version"], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[:1]
        if not first or first[0].strip() != f"strata-ling32 {a.version}":
            print(f"build_windows.py: strata-ling32.exe --version said {first!r}, not 'strata-ling32 {a.version}'", file=sys.stderr)
            return 1
        print("build_windows.py:", first[0])
        out.mkdir(parents=True, exist_ok=True)
        if a.backend == "sycl":
            sbin = Path(a.oneapi) / "compiler" / "latest" / "bin"
            # the Unified Runtime loads its Level Zero adapter by name at run time (not an import of the exe): copy it, and the loader pieces it needs, beside the program
            for pattern in ("ur_*.dll", "umf*.dll"):
                for dll in sorted(sbin.glob(pattern)):
                    if dll.stem.lower().endswith("d"):                   # the debug builds (ur_adapter_level_zerod.dll, umfd.dll ...) need the debug C runtime: never shipped
                        continue
                    shutil.copy2(dll, stage / dll.name)
            search = ["--search", str(sbin), "--search", str(Path(a.oneapi) / "tcm" / "latest" / "bin")]       # libhwloc-15.dll (the Unified Memory Framework needs it) is the Thread Composability Manager's
        else:
            search = ["--search", str(Path(a.rocm) / "bin")] if a.backend == "hip" else ["--search", str(Path(root) / "bin"), "--search", str(Path(root) / "bin" / "x64")]
        for d in vc_redist_dirs(a.vcvars):
            search += ["--search", d]
        cmd = [a.python, str(PACK / "package_engine.py"), "--src", str(stage), "--backend", a.backend, "--version", a.version, "--out", str(out), *arch_args, *driver_args,
               *(["--variant", variant] if variant else []), "--platform", "windows-x86_64", "--build-id", build_id, "--shape", "ling32", "--entrypoint", "strata-ling32.exe",
               "--include", "licenses/*", *search]
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")):
        subprocess.run([a.python, str(PACK / "ling32" / "verify_pkg.py"), str(folder)], check=True)
    print("built:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
=======
=======
>>>>>>> Stashed changes
#!/usr/bin/env python3
"""Build the Windows package of the Ling-3.2-Air engine (strata-ling32.exe).  Local only: nothing is uploaded.

    python tools/packaging/ling32/build_windows.py --version 0.2.25 --backend cuda --cuda-variant cuda13 --vcvars "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat"
    python tools/packaging/ling32/build_windows.py --version 0.2.25 --backend hip --hip-archs "gfx1151;gfx1201" --rocm C:/path/to/rocm

CUDA: MSVC + the CUDA toolkit of the variant (CUDA_PATH names it; its bin/x64 DLLs are bundled by package_engine.py).  HIP: the ROCm SDK (hipcc, `--rocm`) as the 0.2.24 AMD packages.
`--vcvars` is the Visual Studio environment script to run the build under (omit it from an "x64 Native Tools" prompt).  Steps: configure + build `strata-ling32` from engine/src/ling32, stage
the program + BUILD.json + licences, check that it names itself (`--version`), package it with package_engine.py --shape ling32, then verify_pkg.py.  On the owner PC a build is a heavy job
(jobq --lock heavy) of 5 to 15 minutes.

CUDA archs default to "75;80;86;89;120" for cuda13 (Turing sm_75 with the SIMT kernels, then Ampere and newer) and to "61;70;75;80;86;89;120" for cuda12 (CUDA 13 cannot compile for Pascal sm_61 or Volta sm_70).  Run on the real model: sm_61 (GTX 1070 Ti), sm_70 (V100), sm_75, sm_86 and sm_120; the others are compiled only: say so in the release notes or pass --cuda-archs.
HIP archs default to the release list gfx1030 gfx1031 gfx1032 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1200 gfx1201 (the model ran on gfx1151 and gfx1201 only; owner 2026-12-02: RDNA2 and RDNA3 are targets).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACK = REPO / "tools" / "packaging"


#: more environment scripts to run after vcvars (the Intel oneAPI setvars.bat of a SYCL build)
ENV_SCRIPTS: list[str] = []


def run(cmd: list[str], vcvars: str | None, cwd: Path | None = None, env: dict | None = None) -> None:
    if vcvars:
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + "".join('call "{}" --force >nul && '.format(s.replace("/", "\\")) for s in ENV_SCRIPTS) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd, env=env)      # one string: cmd's own quoting (/s strips the outer pair), not Python's list quoting
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd, env=env)


def vc_redist_dirs(vcvars: str) -> list[str]:
    """The folder of the Visual C++ runtime DLLs (msvcp140, vcruntime140, vcruntime140_1) that goes with the Visual Studio of `vcvars`: <VS>/VC/Redist/MSVC/<newest>/x64/Microsoft.VC14x.CRT.
    The engine imports them and a clean PC may not have them, so they travel in the package (package_engine.py bundles what the program imports from --search and writes the notice)."""
    if not vcvars:
        return []
    vc = Path(vcvars).resolve().parents[2]                     # .../VC/Auxiliary/Build/vcvars64.bat -> .../VC
    found = sorted((vc / "Redist" / "MSVC").glob("*/x64/Microsoft.VC*.CRT"))
    return [str(found[-1])] if found else []


def default_cuda_archs(variant: str) -> str:
    """The CUDA architectures of a package: the CUDA 12 build adds Pascal (sm_61) and Volta (sm_70), which CUDA 13 cannot compile for; both ran the real model (L32-SMALL: GTX 1070 Ti, V100)."""
    return "61;70;75;80;86;89;120" if variant == "cuda12" else "75;80;86;89;120"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="", help="not needed: the version is the shared engine version (engine/CMakeLists.txt); if given it must equal it")
    ap.add_argument("--backend", choices=("cuda", "hip", "sycl"), default="cuda")
    ap.add_argument("--oneapi", default=os.environ.get("ONEAPI_ROOT") or "", help="the Intel oneAPI folder (setvars.bat, compiler/latest/bin) of a SYCL build (icx, DPC++ 2026.x); needs --vcvars too")
    ap.add_argument("--sycl-targets", default="spir64,intel_gpu_bmg_g31,intel_gpu_acm_g10", help="SYCL device targets: spir64 = JIT from SPIR-V (any Intel GPU), intel_gpu_bmg_g31 = Arc Pro B70 AOT, intel_gpu_acm_g10 = Alchemist (A750, A770) AOT")
    ap.add_argument("--cuda-variant", choices=("cuda13", "cuda12"), default="cuda13")
    ap.add_argument("--cuda-archs", default="", help="default: 61;70;75;80;86;89;120 for cuda12 (Pascal and Volta run the SIMT kernels: real runs on a GTX 1070 Ti and a V100), 75;80;86;89;120 for cuda13 (CUDA 13 cannot compile for sm_61 / sm_70)")
    ap.add_argument("--cuda-root", default="", help="the CUDA toolkit folder of the variant (default: CUDA_PATH_V13_0 / CUDA_PATH_V12_9, else C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0 / v12.9)")
    ap.add_argument("--hip-archs", default="gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201", help="default: the release list (RDNA2 gfx103x run the float kernels, RDNA3 gfx110x share one WMMA path, Strix Halo gfx1151, RDNA4 gfx120x); the model ran on gfx1151 and gfx1201 only")
    ap.add_argument("--rocm", default=os.environ.get("HIP_PATH") or "", help="the ROCm SDK folder (HIP builds)")
    ap.add_argument("--vcvars", default="", help="vcvars64.bat of Visual Studio, when this is not an x64 Native Tools prompt")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--extra-cmake", default="", help="more configure arguments, space separated")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import engine_version
    ver = engine_version.engine_version(REPO)
    if a.version and a.version != ver:
        ap.error(f"--version {a.version} is not the engine version {ver} (engine/CMakeLists.txt): the version is not taken by hand")
    a.version = ver
    variant = a.cuda_variant if a.backend == "cuda" else ""
    build = a.build_dir or REPO / f"build-ling32-win-{a.backend}{('-' + variant) if variant else ''}"
    out = a.out or REPO / f"out-ling32-win-{variant or a.backend}"
    extra = a.extra_cmake.split()
    if a.backend == "cuda":
        want = "13_0" if variant == "cuda13" else "12_9"
        root = a.cuda_root or os.environ.get(f"CUDA_PATH_V{want}") or f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{want.replace('_', '.')}"
        if not (Path(root) / "bin" / "nvcc.exe").is_file():
            ap.error(f"no nvcc.exe in {root}: install the CUDA toolkit of {variant} or name it with --cuda-root")
        os.environ["CUDA_PATH"] = root                                   # a PATH with an older toolkit first (CUDA 12.6 here) must not decide
        os.environ["PATH"] = str(Path(root) / "bin") + os.pathsep + os.environ.get("PATH", "")
        archs = [x for x in (a.cuda_archs or default_cuda_archs(variant)).replace(",", ";").split(";") if x]
        real = ";".join(f"{x}-real" for x in archs)
        cfg = ["-DLING32_VENDORED_ZSTD=ON", "-DLING32_CUDA=ON", f"-DLING32_CUDA_ARCH={real};{archs[-1]}-virtual", f"-DCMAKE_CUDA_COMPILER={Path(root).as_posix()}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={Path(root).as_posix()}"]
        arch_args = [item for x in archs for item in ("--arch", f"sm_{x}")] + ["--arch", f"compute_{archs[-1]}"]
        driver_args = ["--min-driver", "nvidia=" + ("580.65" if variant == "cuda13" else "575.51")]
        build_id = f"release-{a.version}-ling32-win-{variant}"
    elif a.backend == "sycl":
        # Intel Arc (Level Zero) through oneAPI DPC++ icx.  The flags the engine needs (/fp:precise, IEEE fp32 divide and sqrt, AOT for the targets) are inside engine/src/ling32/CMakeLists.txt.
        # The Level Zero loader and the compute runtime come with the PC's graphics driver; the oneAPI runtime DLLs (sycl, the Unified Runtime and its Level Zero adapter) travel in the package.
        setvars = Path(a.oneapi) / "setvars.bat"
        if not a.vcvars or not setvars.is_file():
            ap.error("a SYCL build needs --vcvars (Visual Studio) and --oneapi <folder with setvars.bat>")
        ENV_SCRIPTS.append(str(setvars))
        targets = a.sycl_targets.replace(";", ",")
        archs = [t.replace("intel_gpu_", "") if t != "spir64" else "intel-arc" for t in targets.split(",") if t]
        cfg = ["-DLING32_VENDORED_ZSTD=ON", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icx", "-DLING32_SYCL=ON", f"-DLING32_SYCL_TARGETS={targets}"]
        arch_args = [item for x in archs for item in ("--arch", x)]
        driver_args = []
        build_id = f"release-{a.version}-ling32-win-sycl"
    else:
        if not a.rocm:
            ap.error("--rocm (or HIP_PATH) names the ROCm SDK for a HIP build")
        archs = [x for x in a.hip_archs.replace(",", ";").split(";") if x]
        rocm = Path(a.rocm)
        for key in ("HIP_PATH", "ROCM_PATH"):                            # the SDK named on the command line decides, not another ROCm that is first on the PATH (a Python wheel's: its folder has no HIP CMake package)
            os.environ[key] = str(rocm)
        os.environ["PATH"] = str(rocm / "bin") + os.pathsep + str(rocm / "lib" / "llvm" / "bin") + os.pathsep + os.environ.get("PATH", "")
        clang = next((c for c in (rocm / "lib" / "llvm" / "bin" / "amdclang++.exe", rocm / "lib" / "llvm" / "bin" / "clang++.exe") if c.is_file()), None)
        bitcode = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"           # the clang of this SDK does not find its own device library without the paths (the Linux build passes them the same way)
        os.environ["HIPFLAGS"] = f"--rocm-path={rocm.as_posix()} --rocm-device-lib-path={bitcode.as_posix()}"
        cfg = ["-DLING32_VENDORED_ZSTD=ON", "-DLING32_HIP=ON", f"-DLING32_HIP_ARCH={';'.join(archs)}", f"-DCMAKE_PREFIX_PATH={rocm.as_posix()}",
               f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm.as_posix()}"] + ([f"-DCMAKE_HIP_COMPILER={clang.as_posix()}"] if clang else [])
        arch_args = [item for x in archs for item in ("--arch", x)]
        driver_args = []
        build_id = f"release-{a.version}-ling32-win-hip"

    run(["cmake", "-G", "Ninja", "-S", str(REPO / "engine" / "src" / "ling32"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", *cfg, *extra], a.vcvars or None)
    run(["cmake", "--build", str(build), "--target", "strata-ling32", "-j", str(os.cpu_count() or 4)], a.vcvars or None)
    exe = next((p for p in (build / "strata-ling32.exe", *build.rglob("strata-ling32.exe")) if p.is_file()), None)
    if exe is None:
        print(f"build_windows.py: strata-ling32.exe was not built in {build}", file=sys.stderr)
        return 1

    stage = Path(tempfile.mkdtemp(prefix="strata-ling32-stage-"))
    try:
        shutil.copy2(exe, stage / "strata-ling32.exe")
        (stage / "BUILD.json").write_text(
            '{"version": "%s", "source": "tools/packaging/ling32/build_windows.py", "backend": "%s", "variant": "%s", "shape": "ling32"}\n' % (a.version, a.backend, variant), encoding="utf-8")
        (stage / "licenses").mkdir()
        for src, name in ((REPO / "LICENSE", "LICENSE-strata.txt"), (PACK / "ling32" / "NOTICE-ling32.txt", "NOTICE-ling32.txt")):
            if src.is_file():
                shutil.copy2(src, stage / "licenses" / name)
        # the licence texts of the bundled libraries are added by package_engine.py (tools/packaging/lib_notices.py); verify_pkg.py checks them
        first = subprocess.run([str(stage / "strata-ling32.exe"), "--version"], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[:1]
        if not first or first[0].strip() != f"strata-ling32 {a.version}":
            print(f"build_windows.py: strata-ling32.exe --version said {first!r}, not 'strata-ling32 {a.version}'", file=sys.stderr)
            return 1
        print("build_windows.py:", first[0])
        out.mkdir(parents=True, exist_ok=True)
        if a.backend == "sycl":
            sbin = Path(a.oneapi) / "compiler" / "latest" / "bin"
            # the Unified Runtime loads its Level Zero adapter by name at run time (not an import of the exe): copy it, and the loader pieces it needs, beside the program
            for pattern in ("ur_adapter_level_zero*.dll", "ur_loader.dll", "ur_win_proxy_loader.dll", "umf*.dll"):
                for dll in sorted(sbin.glob(pattern)):
                    shutil.copy2(dll, stage / dll.name)
            search = ["--search", str(sbin)]
        else:
            search = ["--search", str(Path(a.rocm) / "bin")] if a.backend == "hip" else ["--search", str(Path(root) / "bin"), "--search", str(Path(root) / "bin" / "x64")]
        for d in vc_redist_dirs(a.vcvars):
            search += ["--search", d]
        cmd = [a.python, str(PACK / "package_engine.py"), "--src", str(stage), "--backend", a.backend, "--version", a.version, "--out", str(out), *arch_args, *driver_args,
               *(["--variant", variant] if variant else []), "--platform", "windows-x86_64", "--build-id", build_id, "--shape", "ling32", "--entrypoint", "strata-ling32.exe",
               "--include", "licenses/*", *search]
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")):
        subprocess.run([a.python, str(PACK / "ling32" / "verify_pkg.py"), str(folder)], check=True)
    print("built:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
<<<<<<< Updated upstream
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes
