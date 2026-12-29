#!/usr/bin/env python3
"""Build and package the NemoChonk-Nano-95B-A7B engine (`strata-nemochonk`, shape `nemochonk`) for the release feeds.  Local only: nothing is uploaded, nothing is signed here (the coordinator's
real release signs the manifest with the feed key; this script makes the unsigned package the test feed and `package_engine.py --verify` read).

One script for every platform, like the Ling and Inkling shape engines have one per platform (tools/packaging/ling32/build_linux.sh, build_windows.py, build_mac.sh), so the plan (the exact
cmake line, the manifest's archs, the driver floor, the files) is computed in ONE place and can be shown without a toolchain:

    python tools/packaging/nemochonk/build.py --backend cuda --variant cuda13 --dry-run            # print the plan (JSON) and stop: no compiler is started
    python tools/packaging/nemochonk/build.py --backend cuda --variant cuda13                      # Linux x86_64 / Windows x86_64 / DGX Spark (linux-aarch64, by the host)
    python tools/packaging/nemochonk/build.py --backend cuda --variant cuda12                      # the Pascal / Volta package (CUDA 12.x, STRATA_EXPERIMENTAL_SM60=ON)
    python tools/packaging/nemochonk/build.py --backend hip --hip-archs "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"
    python tools/packaging/nemochonk/build.py --backend hip --variant rx9070 --rocm <ROCm root>    # Linux: one package per card family (HIP_VARIANTS), from engine/src/nemochonk/hip
    python tools/packaging/nemochonk/build.py --backend sycl                                       # Intel Arc (oneAPI icx / icpx)
    python tools/packaging/nemochonk/build.py --backend metal                                      # on an Apple Silicon Mac (calls engine/src/nemochonk/metal/build_mac.sh)

TWO ENGINE TREES (cmake_dialect): the integration pack's (options NEMOCHONK_CUDA / NEMOCHONK_CUDA_ARCH ...) and the community engine of PR #10138 that nc-cuda merged (CUDA is the
project language: -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120a", no GPU option, no zstd option, ws2_32 linked by its own CMake, `--version` prints `strata-nemochonk <ver>`).  The dialect
is read from the tree, so one script packages whichever engine is checked out; a backend the tree has no CMake option for (HIP / SYCL in the PR tree today) is refused with that sentence.

THE COMMAND LINES OF THE PACK TREE (from the integration pack's 02_NEMOCHONK_REMAINING_10PCT_CHECKLIST.md, step 2):
  CUDA 13 : cmake -S engine/src/nemochonk -B <build> -G Ninja -DNEMOCHONK_CUDA=ON -DNEMOCHONK_CUDA_ARCH="75;86;89;90a;120a" -DNEMOCHONK_VENDORED_ZSTD=ON
  CUDA 12 : ... -DSTRATA_EXPERIMENTAL_SM60=ON -DNEMOCHONK_CUDA_ARCH="60;61;70;75"          (the Pascal / Volta / Turing package)
  Spark   : ... -DNEMOCHONK_CUDA_ARCH="121a"                                                 (linux-aarch64, GB10 sm_121; engine/spark/build_engine.sh SHAPE=nemochonk makes the same program)
  HIP     : ... -DNEMOCHONK_HIP=ON -DNEMOCHONK_HIP_ARCH="gfx1030;gfx1100;gfx1151;gfx1201" -DNEMOCHONK_VENDORED_ZSTD=ON
  SYCL    : ... -DNEMOCHONK_SYCL=ON -DNEMOCHONK_SYCL_TARGETS="spir64,intel_gpu_bmg_g31"       (icx / icpx)
  Metal   : engine/src/nemochonk/metal/build_mac.sh (clang++, -std=c++20 -fobjc-arc; makes strata-nemochonk-metal + the .metal sources; this script renames and packages them)
  Every Linux build: -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' (the libraries beside the program, never a folder of the build machine; verify_pkg.py checks it).
  NEMOCHONK_ENABLE_PTX_MXF4 (the Blackwell block-scaled MXFP4 PTX path) is a compile definition: off here until the CUDA lane has proved it on a real sm_120 / sm_121 card; --ptx-mxf4 turns it on
  (CMAKE_CUDA_FLAGS=-DNEMOCHONK_ENABLE_PTX_MXF4=1).

WHAT A PACKAGE HOLDS (and not): strata-nemochonk[.exe], the GPU runtime libraries it imports (collect_libs.py on Linux, package_engine.py --search on Windows), the Visual C++ runtime on Windows,
BUILD.json, licenses/ (Strata's LICENSE, NOTICE-nemochonk.txt and one notice per bundled library), and on a Mac the `*.metal` kernel sources beside the program.  NO model file, NO tokenizer.

BUILD.json fields: version, source, backend, variant, shape ("nemochonk"), platform, archs (the cmake list), manifest_archs, build_id, model_family, toolkit; the manifest (engine-component.json, written by
package_engine.py --shape nemochonk) says id/name `strata-nemochonk`, shape `nemochonk`, entrypoint `strata-nemochonk[.exe]`, platform, backend, archs, min_driver, build_id, variant.

The package version is the shared engine version (engine/CMakeLists.txt, engine_version.py) and the program must say it: `strata-nemochonk <version> ...` on the first line of `--version`.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "terminal"))

import engine_version  # noqa: E402

SHAPE = "nemochonk"
PROGRAM = "strata-nemochonk"
MODEL_FAMILY = "nemochonk-nano-95b-a7b"
#: "cpu" is the CPU-SIMULATED build (NEMOCHONK_SIM_GPU): for the tests of this packaging on a PC with no GPU toolkit, never a release package (verify_pkg.py needs --allow-sim for it)
BACKENDS = ("cuda", "hip", "sycl", "metal", "cpu")
PLATFORMS = ("linux-x86_64", "linux-aarch64", "windows-x86_64", "macos-arm64")

#: the CUDA architectures of each package, as the CMake list the pack checklist names ("a" = the architecture-specific feature set: Hopper sm_90a, Blackwell sm_120a / sm_121a)
CUDA_ARCHS = {"cuda13": "75;86;89;90a;120a", "cuda12": "60;61;70;75", "spark": "121a"}
MIN_DRIVER = {"cuda13": "580.65", "cuda12": "575.51"}
TOOLKIT_MAJOR = {"cuda13": "13", "cuda12": "12"}
HIP_ARCHS = "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"
#: the Linux HIP packages, one per card family: the variant names and archs of tools/packaging/build_hip_linux.sh (PR #10368 + gfx1151 Strix Halo)
HIP_VARIANTS = {"rx9070": "gfx1200;gfx1201", "rx7900": "gfx1100;gfx1101;gfx1102", "rx6000": "gfx1030;gfx1031;gfx1032", "halo": "gfx1151", "gfx1151": "gfx1151"}
#: the HIP build of the ncx runtime is its own CMake project (as NCSY_DIR is for SYCL): the root CMake's ncx target does not compile as HIP
HIP_DIR = "hip"
SYCL_TARGETS = "spir64,intel_gpu_bmg_g31"
#: the SYCL engine that is shipped: nc-sycl's own CMake project (engine/src/nemochonk/sycl/ncsy, target ncsy, OUTPUT_NAME strata-nemochonk, --version / --info / --serve), built ahead of time
#: for Battlemage (Arc Pro B70 bmg-g31 + Arc B580 bmg-g21, #11668), so the manifest advertises both bmg-g31 and bmg-g21
NCSY_DIR = ("sycl", "ncsy")
NCSY_TARGETS = "intel_gpu_bmg_g31,intel_gpu_bmg_g21"
#: the release's rule for the AMD cards (docs/AMD_HIP.md): only the archs of the list are compiled; the CMake default of the engine is the same list


def host_platform() -> str:
    machine = os.uname().machine.lower() if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "").lower()
    arm = machine in ("arm64", "aarch64")
    if sys.platform == "win32":
        return "windows-x86_64"
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-aarch64" if arm else "linux-x86_64"


def manifest_cuda_archs(cmake_archs: str) -> list[str]:
    """The manifest's arch words of a CMake CUDA list: "75;86;120a" -> sm_75 sm_86 sm_120 and the PTX of the newest, compute_120.  The `a` suffix is a build detail (Control matches sm_NNN on the
    card's compute capability), so it is dropped; a "-real" / "-virtual" suffix is dropped too."""
    nums: list[str] = []
    for item in cmake_archs.replace(",", ";").split(";"):
        digits = ""
        for ch in item.strip():
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and digits not in nums:
            nums.append(digits)
    if not nums:
        raise SystemExit(f"no CUDA architecture in {cmake_archs!r}")
    return [f"sm_{n}" for n in nums] + [f"compute_{max(nums, key=int)}"]


def manifest_hip_archs(hip_archs: str) -> list[str]:
    return [x.strip() for x in hip_archs.replace(",", ";").split(";") if x.strip()]


def sycl_arch_words(targets: str) -> list[str]:
    """spir64 (the JIT image: any Intel GPU) -> intel-arc; intel_gpu_bmg_g31 -> bmg_g31."""
    out = []
    for t in targets.replace(";", ",").split(","):
        t = t.strip()
        if not t:
            continue
        word = "intel-arc" if t == "spir64" else t.replace("intel_gpu_", "")
        if word not in out:
            out.append(word)
    return out


def cmake_dialect(src: Path) -> str:
    """Which engine source tree this is, read from its CMakeLists.txt:
      "pack" - the integration pack's tree: options NEMOCHONK_CUDA / NEMOCHONK_CUDA_ARCH / NEMOCHONK_HIP / NEMOCHONK_SYCL, a CPU-simulator default, vendored zstd;
      "pr"   - the community engine of PR #10138 (nc_*.cu / nc_main.cpp, merged by nc-cuda): CUDA is the project's language, the architectures are CMAKE_CUDA_ARCHITECTURES, there is no GPU
               option, no simulator and no zstd option; a HIP / SYCL option exists only once an engine lane adds it (NEMOCHONK_HIP / NEMOCHONK_SYCL in the file)."""
    try:
        text = (Path(src) / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "pack"
    return "pack" if "NEMOCHONK_CUDA" in text else "pr"


def ncsy_source(src: Path) -> Path | None:
    """nc-sycl's SYCL engine (its own CMake project under engine/src/nemochonk/sycl/ncsy) when the tree has it, else None."""
    d = Path(src).joinpath(*NCSY_DIR)
    return d if has_option(d, "add_executable(ncsy ") else None


def archs_without_kernels(rocm: Path, archs) -> list[str]:
    """The archs this ROCm has no rocBLAS kernels for.  TheRock wheels hold one card family: the gfx120X wheels compile an RX 7000 engine, but its package would have no kernels for the card."""
    names = [p.name for p in (Path(rocm) / "lib" / "rocblas" / "library").glob("*gfx*")]
    return [a for a in archs if not any(a in n for n in names)]


def engine_source(backend: str, src: Path, dialect: str | None, platform: str = "") -> tuple[Path, str | None]:
    """The CMake source folder and dialect of each backend's shipped engine:
      cuda / cpu           - engine/src/nemochonk (the ncx runtime or the pack's strata-nemochonk, by cmake_dialect / cmake_target);
      hip (Linux/Windows)  - engine/src/nemochonk/hip (dialect "hip", target ncx) when the tree has it;
      sycl                 - engine/src/nemochonk/sycl/ncsy (dialect "ncsy", target ncsy) when the tree has it; the pack's NEMOCHONK_SYCL build otherwise (never shipped: its SYCL files are not
                             the forward pass nc-sycl checked);
      metal                - no CMake (engine/src/nemochonk/pack/metal/build_mac.sh).
    An explicit --dialect pack / pr keeps the old meaning (the root CMake) for every backend."""
    if backend == "sycl" and dialect in (None, "ncsy"):
        ncsy = ncsy_source(src)
        if ncsy is not None:
            return ncsy, "ncsy"
        if dialect == "ncsy":
            raise SystemExit(f"--dialect ncsy: no nc-sycl engine in {Path(src).joinpath(*NCSY_DIR)} (CMakeLists.txt with add_executable(ncsy ...))")
    if backend == "hip" and dialect in (None, "hip"):
        if platform.startswith(("linux", "windows")) and has_option(Path(src) / HIP_DIR, "add_executable(ncx "):
            return Path(src) / HIP_DIR, "hip"
        if dialect == "hip":
            raise SystemExit(f"--dialect hip: Linux/Windows only, and it needs {Path(src) / HIP_DIR} (CMakeLists.txt with add_executable(ncx ...))")
    return src, dialect


def ncsy_cmake_targets(targets: str) -> str:
    """Normalize target names for icpx -fsycl-targets=: accept short forms (bmg-g31, bmg-g21) as well as intel_gpu_bmg_g31, intel_gpu_bmg_g21, and spir64."""
    out = []
    for t in targets.replace(";", ",").split(","):
        t = t.strip()
        if not t:
            continue
        if t != "spir64" and not t.startswith("intel_gpu_"):
            t = "intel_gpu_" + t.replace("-", "_")
        if t not in out:
            out.append(t)
    return ",".join(out)


def ncsy_arch_words(targets: str) -> list[str]:
    """intel_gpu_bmg_g31 -> bmg-g31 (Control's word for an ahead-of-time build, feed.engine_fit_reasons / intel_app.INTEL_DEVICE_ARCH); spir64 -> spir64 (a JIT image: no arch gate)."""
    out = []
    for t in targets.replace(";", ",").split(","):
        t = t.strip()
        word = t if t == "spir64" else t.replace("intel_gpu_", "").replace("_", "-")
        if t and word not in out:
            out.append(word)
    return out


def cmake_target(src: Path) -> str:
    """The CMake target that is shipped as strata-nemochonk: `ncx` (the .strata v3.1 pack runtime of nc-cuda: it prints `strata-nemochonk <ver> (ncx runtime ...)` and takes --serve) when the tree
    builds it, else the target named strata-nemochonk.  The package's program is always named strata-nemochonk[.exe]; the binary is copied under that name."""
    return "ncx" if has_option(src, "add_executable(ncx ") else PROGRAM


def has_option(src: Path, option: str) -> bool:
    try:
        return option in (Path(src) / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


#: the CUDA architectures of the PR engine's tree (its own auto list for CUDA 12.8+ is 75;80;86;89;90;120a): Pascal sm_61 runs on CUDA 12.x, Blackwell needs 12.8+ / 13.
#: cuda12 = the nc-final fleet list (61;70;75;80;86;89;90;120a): sm_60 is NOT in it (the ncx kernels use __dp4a, sm_61+); Volta sm_70 is.
PR_CUDA_ARCHS = {"cuda13": "75;80;86;89;90;120a", "cuda12": "61;70;75;80;86;89;90;120a", "spark": "121a"}


def release_flags(platform: str, dialect: str = "pack") -> list[str]:
    flags = ["-DCMAKE_BUILD_TYPE=Release"] + (["-DNEMOCHONK_VENDORED_ZSTD=ON"] if dialect == "pack" else [])
    if platform.startswith("linux"):
        flags += ["-DCMAKE_BUILD_RPATH=$ORIGIN", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_SKIP_BUILD_RPATH=OFF"]
        if dialect == "pr":                   # ncx: no fleet DT_RPATH $ORIGIN:$ORIGIN/lib in a release package (RUNPATH $ORIGIN only, the libraries sit beside the program)
            flags += ["-DNCX_FLEET_RPATH=OFF"]
    return flags


class Plan(dict):
    """The whole build as data: nothing here starts a process."""


BUILD_ID_RE = re.compile(r"^[0-9a-f]{12}(-dirty)?\+[a-z0-9.]+-[a-z0-9_-]+$")
#: the platform word at the end of a build id: unique per feed row (linux x86_64 and aarch64, Windows and Mac differ even with one commit and one toolchain)
ARCH_WORDS = {"linux-x86_64": "x86_64", "linux-aarch64": "aarch64", "windows-x86_64": "win-x86_64", "macos-arm64": "macos-arm64"}


def archive_commit(repo: Path) -> str:
    """A source archive (the git archive of the release commit, no .git): the 12 hex of STRATA_COMMIT (the release build scripts set it after GATE-SRC) or of the tree's BUILD_ID file;
    12 zeros when neither says."""
    vals = [os.environ.get("STRATA_COMMIT", "")]
    if (Path(repo) / "BUILD_ID").is_file():
        vals.append((Path(repo) / "BUILD_ID").read_text(encoding="utf-8", errors="replace"))
    for v in vals:
        v = v.strip()[:12]
        if re.fullmatch(r"[0-9a-f]{12}", v):
            return v
    return "0" * 12


def source_commit(repo: Path) -> str:
    """The 12-hex commit of the engine source tree (`-dirty` when engine/, tools/packaging or terminal/strata_control have uncommitted changes); 12 zeros when git cannot say (a source archive)."""
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{12}", sha):
            return archive_commit(repo)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "engine", "tools/packaging", "terminal/strata_control"], capture_output=True, text=True, timeout=60).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return archive_commit(repo)


def toolchain_word(backend: str, variant: str, toolkit_version: str = "") -> str:
    """cuda13.0 / cuda12.9 (the nvcc's own version; the variant's major when it is not known yet), rocm7.1, oneapi2025.2, metal, cpu."""
    if backend == "cuda":
        return "cuda" + (toolkit_version or TOOLKIT_MAJOR[variant])
    if backend == "hip":
        return "rocm" + toolkit_version if toolkit_version else "rocm"
    if backend == "sycl":
        return "oneapi" + toolkit_version if toolkit_version else "oneapi"
    return backend


def make_build_id(commit: str, platform: str, backend: str, variant: str, toolkit_version: str = "") -> str:
    """`<12hex source commit>+<toolchain>-<platform word>`, e.g. 3f9a1c0b2d4e+cuda13.0-x86_64 / 3f9a1c0b2d4e+cuda13.0-aarch64: the commit, the toolchain and the row (os + cpu) are all in it."""
    return f"{commit}+{toolchain_word(backend, variant, toolkit_version)}-{ARCH_WORDS[platform]}"


def finalize_build_id(plan: "Plan", toolkit_version: str) -> None:
    """Put the id made with the toolkit's real version into every place that carries it: plan["build_id"], BUILD.json's content and the package command's --build-id."""
    bid = make_build_id(plan["commit"], plan["platform"], plan["backend"], plan["variant"], toolkit_version)
    plan["build_id"] = bid
    plan["build_json"]["build_id"] = bid
    pk = plan["package"]
    pk[pk.index("--build-id") + 1] = bid


def make_plan(*, backend: str, platform: str | None = None, variant: str | None = None, cuda_archs: str = "", hip_archs: str = "", sycl_targets: str = "",
              ptx_mxf4: bool = False, extra_cmake: list[str] | None = None, build_dir: Path | None = None, out: Path | None = None, repo: Path | None = None,
              version: str | None = None, dialect: str | None = None, commit: str | None = None, toolkit_version: str = "", target: str | None = None,
              jobs: int | None = None) -> Plan:
    repo = Path(repo or REPO)
    platform = platform or host_platform()
    if platform not in PLATFORMS:
        raise SystemExit(f"unknown platform {platform!r} (one of {', '.join(PLATFORMS)})")
    if backend not in BACKENDS:
        raise SystemExit(f"unknown backend {backend!r} (one of {', '.join(BACKENDS)})")
    from strata_control import targets
    ok, why = targets.backend_supported(backend, platform)
    if not ok:
        raise SystemExit(why)
    ver = engine_version.engine_version(repo)
    if version and version != ver:
        raise SystemExit(f"--version {version} is not the engine version {ver} (engine/CMakeLists.txt): the version is not taken by hand")
    src = repo / "engine" / "src" / "nemochonk"
    exe = PROGRAM + (".exe" if platform.startswith("windows") else "")
    spark = platform == "linux-aarch64"
    if backend == "hip" and variant and not (variant in HIP_VARIANTS and platform.startswith("linux")):
        raise SystemExit("--variant for --backend hip is " + " | ".join(HIP_VARIANTS) + ", on Linux only")
    if backend not in ("cuda", "hip"):
        variant = ""
    elif backend == "cuda" and not variant:
        variant = "cuda13"
    variant = variant or ""
    if backend == "cuda" and variant not in MIN_DRIVER:
        raise SystemExit("--variant must be cuda13 or cuda12")
    if spark and (backend != "cuda" or variant != "cuda13"):
        raise SystemExit("linux-aarch64 is the NVIDIA DGX Spark: CUDA 13 only")
    tag = "-".join(x for x in (platform.split("-")[0], backend, variant) if x)
    build = Path(build_dir) if build_dir else repo / f"build-nemochonk-{tag}"
    outdir = Path(out) if out else repo / f"out-nemochonk-{tag}"
    src, dialect = engine_source(backend, src, dialect, platform)
    dialect = dialect or cmake_dialect(src)
    if dialect not in ("pack", "pr", "ncsy", "hip"):
        raise SystemExit(f"unknown dialect {dialect!r}")
    if dialect == "ncsy" and backend != "sycl":
        raise SystemExit("--dialect ncsy is the SYCL engine's tree: --backend sycl only")
    if dialect == "hip" and backend != "hip":
        raise SystemExit("--dialect hip is the HIP engine's tree: --backend hip only")
    cfg = ["cmake", "-G", "Ninja", "-S", str(src), "-B", str(build), *release_flags(platform, dialect)]
    notes: list[str] = []
    manifest_archs: list[str]
    cmake_archs = ""
    toolkit = ""
    if backend == "cuda":
        if dialect == "pr":
            cmake_archs = cuda_archs or PR_CUDA_ARCHS["spark" if spark else variant]
            cfg += [f"-DCMAKE_CUDA_ARCHITECTURES={cmake_archs}"]
        else:
            cmake_archs = cuda_archs or (CUDA_ARCHS["spark"] if spark else CUDA_ARCHS[variant])
            cfg += ["-DNEMOCHONK_CUDA=ON", f"-DNEMOCHONK_CUDA_ARCH={cmake_archs}"]
            if variant == "cuda12":
                cfg += ["-DSTRATA_EXPERIMENTAL_SM60=ON"]
            if ptx_mxf4:
                cfg += ["-DCMAKE_CUDA_FLAGS=-DNEMOCHONK_ENABLE_PTX_MXF4=1"]
        manifest_archs = manifest_cuda_archs(cmake_archs)
        if variant == "cuda12":
            notes.append("experimental Pascal / Volta / Turing package (CUDA 12.x); the CUDA 13 build wins where both fit the card")
        toolkit = "cuda" + TOOLKIT_MAJOR[variant]
    elif backend in ("hip", "sycl", "cpu") and dialect == "pr" and not has_option(src, {"hip": "NEMOCHONK_HIP", "sycl": "NEMOCHONK_SYCL", "cpu": "NEMOCHONK_SIM_GPU"}[backend]):
        raise SystemExit(f"this engine tree's CMakeLists.txt has no {backend} build (the PR engine is CUDA only until an engine lane adds NEMOCHONK_{backend.upper()}): nothing to package")
    elif backend == "hip":
        cmake_archs = hip_archs or HIP_VARIANTS.get(variant, HIP_ARCHS)
        manifest_archs = manifest_hip_archs(cmake_archs)
        cfg += [f"-DNC_HIP_ARCH={cmake_archs}"] if dialect == "hip" else ["-DNEMOCHONK_HIP=ON", f"-DNEMOCHONK_HIP_ARCH={cmake_archs}", f"-DCMAKE_HIP_ARCHITECTURES={cmake_archs}"]   # the engine CMake reads CMAKE_HIP_ARCHITECTURES (default gfx1100 only); the manifest names these same archs
        toolkit = "rocm"
    elif backend == "sycl" and dialect == "ncsy":
        cmake_archs = ncsy_cmake_targets(sycl_targets) if sycl_targets else NCSY_TARGETS
        manifest_archs = ncsy_arch_words(cmake_archs)
        cfg += ["-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=" + ("icx" if platform.startswith("windows") else "icpx"), f"-DNCSY_TARGETS={cmake_archs}", f"-DNCSY_VERSION={ver}",
                "-DNCSY_WITH_PACK_KERNELS=OFF"]       # the pack's own sycl/nemochonk_sy_*.cpp: only for `--spills` (not the forward pass), and the release tree (ncx root) does not have them
        toolkit = "oneapi"
        target = target or "ncsy"
    elif backend == "sycl":
        cmake_archs = sycl_targets or SYCL_TARGETS
        manifest_archs = sycl_arch_words(cmake_archs)
        cfg += ["-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=" + ("icx" if platform.startswith("windows") else "icpx"), "-DNEMOCHONK_SYCL=ON", f"-DNEMOCHONK_SYCL_TARGETS={cmake_archs}"]
        toolkit = "oneapi"
    elif backend == "cpu":
        manifest_archs = []
        toolkit = "host-compiler"
        notes.append("CPU-simulated build: a test of the packaging, not an engine anyone runs a model on")
    else:                                     # metal: the engine's own clang script, no cmake
        manifest_archs = ["apple-gpu"]
        cfg = ["bash", str(src / "pack" / "metal" / "build_mac.sh")]
        toolkit = "xcode-clt"
    cfg += list(extra_cmake or [])
    target = target or cmake_target(src)
    build_cmd = ["cmake", "--build", str(build), "--target", target, "-j", str(jobs or os.cpu_count() or 4)] if backend != "metal" else []
    # the file the build makes: ncsy/hip set OUTPUT_NAME strata-nemochonk (an older tree without it makes ncsy/ncx[.exe]: execute() looks for both)
    built = [PROGRAM, target] if dialect in ("ncsy", "hip") else [target]
    commit = commit or source_commit(repo)
    build_id = make_build_id(commit, platform, backend, variant, toolkit_version)
    # the arguments in order: arch words, driver floor, variant, platform, id, shape, entry, includes
    package_cmd = [sys.executable, str(PACK / "package_engine.py"), "--src", "<stage>", "--backend", backend, "--version", ver, "--out", str(outdir)]
    for a in manifest_archs:
        package_cmd += ["--arch", a]
    if backend == "cuda":
        package_cmd += ["--min-driver", f"nvidia={MIN_DRIVER[variant]}"]
    if variant:
        package_cmd += ["--variant", variant]
    package_cmd += ["--platform", platform, "--build-id", build_id, "--shape", SHAPE, "--entrypoint", exe, "--include", "licenses/*"]
    if backend == "metal":
        package_cmd += ["--include", "*.metal", "--include", "*.metallib"]
    if backend == "hip" and (platform.startswith("windows") or dialect == "hip"):           # the rocBLAS / hipBLASLt kernel folders
        package_cmd += ["--tree"]
    build_json = {"version": ver, "source": "tools/packaging/nemochonk/build.py", "backend": backend, "variant": variant, "shape": SHAPE, "platform": platform, "archs": cmake_archs,
                  "manifest_archs": manifest_archs, "build_id": build_id, "model_family": MODEL_FAMILY, "toolkit": toolkit, "ptx_mxf4": bool(ptx_mxf4), "cmake_dialect": dialect, "commit": commit}
    if platform.startswith("windows") and backend == "hip":
        build_json["lib_dirs"] = ["rocm/bin"]
    return Plan(version=ver, platform=platform, backend=backend, variant=variant, program=exe, build_dir=str(build), out=str(outdir), configure=cfg, build=build_cmd,
                package=package_cmd, manifest_archs=manifest_archs, cmake_archs=cmake_archs, min_driver=({"nvidia": MIN_DRIVER[variant]} if backend == "cuda" else {}),
                build_id=build_id, commit=commit, target=target, built=built, source_dir=str(src), build_json=build_json, notes=notes, spark=spark, dialect=dialect, version_line_prefix=f"{PROGRAM} {ver}")


# ------------------------------------------------------------------------------------------------ execution (never reached by --dry-run)

ENV_SCRIPTS: list[str] = []


def sh(cmd: list[str], *, vcvars: str | None = None, env: dict | None = None, cwd: Path | None = None) -> None:
    if vcvars:                                 # Windows: run under the Visual Studio (and oneAPI) environment, one cmd line
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + "".join('call "{}" --force >nul && '.format(s.replace("/", "\\")) for s in ENV_SCRIPTS) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd, env=env)
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd, env=env)


def check_toolkit(plan: Plan, args) -> None:
    """Find the toolkit's own version and write it into the build id (manifest, BUILD.json and the package command all carry it: finalize_build_id)."""
    backend, version = plan["backend"], ""
    if backend == "cuda":
        if plan["platform"].startswith("windows"):
            root = args.cuda_root or os.environ.get("CUDA_PATH_V" + ("13_0" if plan["variant"] == "cuda13" else "12_9")) or ""
            tail = Path(root).name.lstrip("vV") if root else ""
            version = tail if tail[:1].isdigit() else ""
        else:
            got = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
            version = next((w for w in got.replace(",", " ").split() if w[:1].isdigit() and "." in w), "")
            want = TOOLKIT_MAJOR[plan["variant"]]
            if not version.startswith(want + "."):
                raise SystemExit(f"build.py: {plan['variant']} needs the CUDA {want} toolkit; nvcc here says {version or 'nothing'}")
    elif backend == "hip":
        info = Path(args.rocm or os.environ.get("ROCM_PATH") or "/opt/rocm") / ".info" / "version"
        version = info.read_text(encoding="utf-8").strip().split("-")[0] if info.is_file() else ""
    elif backend == "sycl" and shutil.which("icpx"):
        got = subprocess.run(["icpx", "--version"], capture_output=True, text=True).stdout
        version = next((w for w in got.replace(",", " ").split() if w[:1].isdigit() and "." in w), "")
    finalize_build_id(plan, version)


def find_exe(build: Path, name: str) -> Path | None:
    for p in (build / name, *build.rglob(name)):
        if p.is_file():
            return p
    return None


def stage_windows_hip_rocm(stage: Path, rocm: Path, archs: list[str], exe: Path) -> None:
    """Stage Windows HIP DLLs and kernel data matching terminal/tools/hip/package_windows.py (#11488).

    rocblas.dll and libhipblaslt.dll look up ../.kpack/blas_lib_@GFXARCH@.kpack relative to rocm/bin/,
    so flattening them into the package root causes hipErrorInvalidKernelFile (218).
    """
    rbin = rocm / "bin"
    if not rbin.is_dir():
        raise SystemExit(f"build.py: missing ROCm bin folder: {rbin}")
    out_bin = stage / "rocm" / "bin"
    out_bin.mkdir(parents=True, exist_ok=True)
    rocm_dlls = {p.name.lower(): p for p in rbin.glob("*.dll")}
    objdump = shutil.which("llvm-objdump") or shutil.which("objdump") or ""
    if not objdump:
        for cand in (rocm / "lib" / "llvm" / "bin" / "llvm-objdump.exe", rocm / "llvm" / "bin" / "llvm-objdump.exe", rocm / "bin" / "llvm-objdump.exe"):
            if cand.is_file():
                objdump = str(cand)
                break
    sys.path.insert(0, str(REPO / "terminal" / "tools" / "hip"))
    from dll_closure import dll_closure  # noqa: E402
    dynamic = ("amd_comgr.dll", "amd_comgr0700.dll", "rocm_kpack.dll", "rocblas.dll", "libhipblaslt.dll", "hipblaslt.dll", "hipblas.dll")
    need: set[str] = {d for d in dynamic if d in rocm_dlls}
    if objdump:
        import_re = re.compile(r"DLL Name:\s+(\S+)", re.IGNORECASE)
        todo = [exe, *(rocm_dlls[d] for d in list(need))]
        seen_paths: set[str] = set()
        while todo:
            f = todo.pop()
            key = str(f).lower()
            if key in seen_paths or not f.is_file():
                continue
            seen_paths.add(key)
            out = subprocess.run([objdump, "-p", str(f)], capture_output=True, text=True, errors="replace").stdout
            for m in import_re.finditer(out):
                low = m.group(1).lower()
                if low in rocm_dlls and low not in need:
                    need.add(low)
                    todo.append(rocm_dlls[low])
    else:
        need.update(rocm_dlls.keys())
    for d in sorted(need):
        shutil.copy2(rocm_dlls[d], out_bin / rocm_dlls[d].name)
    # Place HIP runtime + its PE closure beside the exe too so it beats System32's amdhip64_7.dll.
    roots = sorted(f.name for pat in ("amdhip64_*.dll", "amd_comgr*.dll") for f in out_bin.glob(pat))
    if roots:
        for name in dll_closure(out_bin, roots):
            shutil.copy2(out_bin / name, stage / name)
    # rocBLAS and hipBLASLt kernel libraries filtered to the requested gfx arches.
    rb_src = rbin / "rocblas" / "library"
    if rb_src.is_dir():
        rb_dst = out_bin / "rocblas" / "library"
        rb_dst.mkdir(parents=True, exist_ok=True)
        for f in rb_src.iterdir():
            m = re.search(r"gfx[0-9a-f]+", f.name)
            if m is None or m.group() in archs:
                if f.is_dir():
                    shutil.copytree(f, rb_dst / f.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(f, rb_dst / f.name)
    lt_src = rbin / "hipblaslt" / "library"
    if lt_src.is_dir():
        lt_dst = out_bin / "hipblaslt" / "library"
        for f in lt_src.iterdir():
            if f.is_dir():
                if f.name in archs:
                    shutil.copytree(f, lt_dst / f.name, dirs_exist_ok=True)
            else:
                m = re.search(r"gfx[0-9a-f]+", f.name)
                if m is None or m.group() in archs:
                    lt_dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, lt_dst / f.name)
    # .kpack archives at rocm/.kpack so rocm/bin/rocblas.dll resolves ../.kpack correctly.
    kpack_src = rocm / ".kpack"
    if kpack_src.is_dir():
        kp_dst = stage / "rocm" / ".kpack"
        kp_dst.mkdir(parents=True, exist_ok=True)
        for arch in archs:
            matches = sorted(kpack_src.glob(f"blas_lib*_{arch}.kpack")) or sorted(kpack_src.glob(f"*_{arch}.kpack"))
            for f in matches:
                shutil.copy2(f, kp_dst / f.name)


def stage_files(plan: Plan, stage: Path, exe: Path) -> None:
    shutil.copy2(exe, stage / plan["program"])
    (stage / "BUILD.json").write_text(json.dumps(plan["build_json"]) + "\n", encoding="utf-8")
    (stage / "licenses").mkdir(exist_ok=True)
    for src, name in ((REPO / "LICENSE", "LICENSE-strata.txt"), (HERE / "NOTICE-nemochonk.txt", "NOTICE-nemochonk.txt")):
        if src.is_file():
            shutil.copy2(src, stage / "licenses" / name)


def version_line(stage: Path, plan: Plan) -> str:
    env = dict(os.environ)
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = str(stage) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    elif (stage / "rocm" / "bin").is_dir():
        env["PATH"] = str(stage / "rocm" / "bin") + os.pathsep + env.get("PATH", "")
    out = subprocess.run([str(stage / plan["program"]), "--version"], capture_output=True, text=True, timeout=60, env=env, cwd=stage)
    return (out.stdout.strip().splitlines() or [""])[0]


def execute(plan: Plan, args) -> int:
    plat, backend = plan["platform"], plan["backend"]
    if backend == "sycl" and not plat.startswith("windows"):
        oneapi = Path(args.oneapi or "/opt/intel/oneapi")
        if not shutil.which("icpx"):
            got = subprocess.run(["bash", "-c", f'. "{oneapi}/setvars.sh" >/dev/null 2>&1 && env'], capture_output=True, text=True)
            if got.returncode != 0:
                raise SystemExit(f"build.py: {oneapi}/setvars.sh not found or failed")
            os.environ.update(dict(line.split("=", 1) for line in got.stdout.splitlines() if "=" in line))
        if not shutil.which("patchelf"):
            raise SystemExit("build.py: patchelf is not on PATH (a SYCL package gets RUNPATH $ORIGIN on every ELF file)")
    check_toolkit(plan, args)
    vcvars = args.vcvars or None
    if plat.startswith("windows") and backend == "sycl":
        setvars = Path(args.oneapi) / "setvars.bat"
        if not vcvars or not setvars.is_file():
            raise SystemExit("a SYCL build needs --vcvars (Visual Studio) and --oneapi <folder with setvars.bat>")
        ENV_SCRIPTS.append(str(setvars))
    if plat.startswith("windows") and backend == "cuda":
        want = "13_0" if plan["variant"] == "cuda13" else "12_9"
        root = args.cuda_root or os.environ.get(f"CUDA_PATH_V{want}") or f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{want.replace('_', '.')}"
        if not (Path(root) / "bin" / "nvcc.exe").is_file():
            raise SystemExit(f"no nvcc.exe in {root}: install the CUDA toolkit of {plan['variant']} or name it with --cuda-root")
        os.environ["CUDA_PATH"] = root
        os.environ["PATH"] = str(Path(root) / "bin") + os.pathsep + os.environ.get("PATH", "")
        plan["configure"] += [f"-DCMAKE_CUDA_COMPILER={Path(root).as_posix()}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={Path(root).as_posix()}"]
    if backend == "hip":
        rocm = Path(args.rocm or os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm")
        for key in ("HIP_PATH", "ROCM_PATH"):
            os.environ[key] = str(rocm)
        prefix = rocm.as_posix()
        if plan["dialect"] == "hip":          # AMD's clang for the host code too (g++ cannot compile ROCm 7.10's hip_bf16.h); the TheRock wheels need the device library path
            os.environ.setdefault("HIP_PLATFORM", "amd")      # the wheels' hip-config.cmake stops without it
            if plat.startswith("linux"):
                if not shutil.which("patchelf"):
                    raise SystemExit("build.py: patchelf is not on PATH (a Linux HIP package gets RUNPATH $ORIGIN on every bundled library)")
                missing = archs_without_kernels(rocm, plan["manifest_archs"])
                if missing:
                    raise SystemExit(f"build.py: {rocm} has no rocBLAS kernels for {', '.join(missing)}: use the ROCm wheels of this card family")
                clang = rocm / "llvm" / "bin"
                plan["configure"] += [f"-DCMAKE_C_COMPILER={clang}/clang", f"-DCMAKE_CXX_COMPILER={clang}/clang++", f"-DCMAKE_HIP_COMPILER={clang}/clang++", f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm}",
                                      f"-DCMAKE_HIP_FLAGS=--rocm-path={rocm} --rocm-device-lib-path={rocm}/lib/llvm/amdgcn/bitcode"]
                if (rocm / "lib" / "rocm_sysdeps").is_dir():
                    prefix += f";{prefix}/lib/rocm_sysdeps"
            elif plat.startswith("windows"):
                clang_dir = next((d for d in (rocm / "lib" / "llvm" / "bin", rocm / "llvm" / "bin", rocm / "bin") if (d / "clang++.exe").is_file()), rocm / "lib" / "llvm" / "bin")
                os.environ["PATH"] = str(rocm / "bin") + os.pathsep + str(clang_dir) + os.pathsep + os.environ.get("PATH", "")
                bitcode = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"
                plan["configure"] += [
                    f"-DCMAKE_C_COMPILER={(clang_dir / 'clang.exe').as_posix()}",
                    f"-DCMAKE_CXX_COMPILER={(clang_dir / 'clang++.exe').as_posix()}",
                    f"-DCMAKE_HIP_COMPILER={(clang_dir / 'clang++.exe').as_posix()}",
                    f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm.as_posix()}",
                    f"-DCMAKE_HIP_FLAGS=--rocm-path={rocm.as_posix()} --rocm-device-lib-path={bitcode.as_posix()}",
                ]
        plan["configure"] += [f"-DCMAKE_PREFIX_PATH={prefix}"]
    build = Path(plan["build_dir"])
    out = Path(plan["out"])
    if backend == "metal":
        env = dict(os.environ, OUT_DIR=str(build / "bin"), OBJ_DIR=str(build / "obj"))
        sh(plan["configure"], env=env)
        exe = build / "bin" / "strata-nemochonk-metal"
    else:
        sh(plan["configure"], vcvars=vcvars)
        sh(plan["build"], vcvars=vcvars)
        exe = None
        for name in plan.get("built") or [plan["target"]]:
            exe = find_exe(build, name + (".exe" if plat.startswith("windows") else ""))
            if exe is not None:
                break
    if exe is None or not exe.is_file():
        print(f"build.py: {plan['program']} was not built in {build}", file=sys.stderr)
        return 1
    stage = Path(tempfile.mkdtemp(prefix="strata-nemochonk-stage-"))
    try:
        stage_files(plan, stage, exe)
        if backend == "metal":
            for k in sorted([*(build / "bin").glob("*.metallib"), *(REPO / "engine" / "src" / "nemochonk" / "pack" / "metal").glob("*.metal")]):
                shutil.copy2(k, stage / k.name)
            os.chmod(stage / plan["program"], 0o755)
        elif plat.startswith("linux"):
            if backend == "cuda":
                libsearch = [os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/lib64"]
            elif backend == "hip":
                libsearch = [(os.environ.get("ROCM_PATH") or "/opt/rocm") + "/lib"]
            else:
                oneapi_root = Path(args.oneapi or "/opt/intel/oneapi")
                libsearch = [str(oneapi_root / sub) for sub in ("compiler/latest/lib", "tcm/latest/lib", "umf/latest/lib", "mkl/latest/lib") if (oneapi_root / sub).is_dir()] or [str(oneapi_root / "compiler" / "latest" / "lib")]
            cmd = [sys.executable, str(PACK / "collect_libs.py"), "--binary", str(exe), "--out", str(stage)] + [x for d in libsearch for x in ("--search", d)]
            if plan["spark"]:
                cmd += ["--also", "libcublasLt.so*"]
            if backend == "sycl":
                cmd += ["--also", "libur_adapter_level_zero*.so*", "--also", "libur_adapter_opencl*.so*", "--bundle-system", "libz.so.1"]
            if plan["dialect"] == "hip":      # as build_hip_linux.sh: the dlopened compiler libraries and the rocBLAS / hipBLASLt kernels of these archs
                cmd += [x for d in ("llvm/lib", "rocm_sysdeps/lib") if (rocm / "lib" / d).is_dir() for x in ("--search", str(rocm / "lib" / d))]
                cmd += ["--also", "libamd_comgr.so*", "--also", "libhiprtc*.so*", "--data-arch", ",".join(plan["manifest_archs"])]
                cmd += [x for lib in ("rocblas", "hipblaslt") for x in ("--data", f"{rocm}/lib/{lib}/library={lib}/library")]
            sh(cmd)
            if backend == "sycl" or plan["dialect"] == "hip":
                for f in [stage / plan["program"], *stage.glob("*.so"), *stage.glob("*.so.*")]:
                    if f.is_file() and not f.is_symlink():
                        sh(["patchelf", "--set-rpath", "$ORIGIN", str(f)])
        elif plat.startswith("windows") and backend == "hip":
            arch_list = list(plan["manifest_archs"])
            stage_windows_hip_rocm(stage, rocm, arch_list, stage / plan["program"])
        first = version_line(stage, plan)
        words = first.split()
        if len(words) < 2 or words[0] != PROGRAM or words[1] != plan["version"]:
            print(f"build.py: `{plan['program']} --version` said {first!r}, not '{plan['version_line_prefix']} ...' (the program must name itself and the engine version)", file=sys.stderr)
            return 1
        print("build.py:", first)
        out.mkdir(parents=True, exist_ok=True)
        cmd = [str(stage) if x == "<stage>" else x for x in plan["package"]]
        search: list[str] = []
        if plat.startswith("windows"):
            if backend == "cuda":
                root = os.environ["CUDA_PATH"]
                search += ["--search", str(Path(root) / "bin"), "--search", str(Path(root) / "bin" / "x64")]
            elif backend == "hip":
                pass  # #11488: ROCm DLLs, kernel libraries, and .kpack are already staged under rocm/bin/ and rocm/.kpack/
            elif backend == "sycl":
                sbin = Path(args.oneapi) / "compiler" / "latest" / "bin"
                for pattern in ("ur_*.dll", "umf*.dll"):
                    for dll in sorted(sbin.glob(pattern)):
                        if not dll.stem.lower().endswith("d"):
                            shutil.copy2(dll, stage / dll.name)
                search += ["--search", str(sbin), "--search", str(Path(args.oneapi) / "tcm" / "latest" / "bin")]
            if vcvars:
                vc = Path(vcvars).resolve().parents[2]
                found = sorted((vc / "Redist" / "MSVC").glob("*/x64/Microsoft.VC*.CRT"))
                if found:
                    search += ["--search", str(found[-1])]
        sh(cmd + search)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")):
        sh([sys.executable, str(HERE / "verify_pkg.py"), str(folder)] + (["--allow-sim"] if backend == "cpu" else []))
    print("built:", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, required=True)
    ap.add_argument("--platform", default=None, help="default: this machine (a dry run may name another)")
    ap.add_argument("--variant", default=None, choices=("cuda13", "cuda12", *HIP_VARIANTS), help="CUDA: cuda13 (default) or cuda12; HIP on Linux: the card family (rx9070, rx7900, rx6000, halo, gfx1151)")
    ap.add_argument("--version", default="", help="not needed: the shared engine version; if given it must equal it")
    ap.add_argument("--cuda-archs", default="", help='CMake list; default "75;86;89;90a;120a" (cuda13), "60;61;70;75" (cuda12), "121a" (Spark)')
    ap.add_argument("--hip-archs", default="", help=f'default "{HIP_ARCHS}"')
    ap.add_argument("--sycl-targets", default="", help=f'default "{SYCL_TARGETS}"')
    ap.add_argument("--ptx-mxf4", action="store_true", help="compile the Blackwell block-scaled MXFP4 PTX path (-DNEMOCHONK_ENABLE_PTX_MXF4=1); off until the CUDA lane has proved it")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--vcvars", default="", help="vcvars64.bat of Visual Studio (Windows, when this is not an x64 Native Tools prompt)")
    ap.add_argument("--cuda-root", default="")
    ap.add_argument("--rocm", default="")
    ap.add_argument("--oneapi", default=os.environ.get("ONEAPI_ROOT") or "")
    ap.add_argument("--extra-cmake", default="", help="more configure arguments, space separated")
    ap.add_argument("--dialect", choices=("pack", "pr", "ncsy", "hip"), default=None,
                    help="the engine tree's CMake: default = sycl/ncsy for --backend sycl when the tree has it (engine_source), else read from engine/src/nemochonk/CMakeLists.txt (see cmake_dialect)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel compile jobs (default: the CPU count; a SYCL AOT compile takes GiBs of RAM per job)")
    ap.add_argument("--commit", default=None, help="the 12-hex source commit for the build id (default: git HEAD of the source tree, with -dirty when engine/ or the packaging changed)")
    ap.add_argument("--toolkit-version", default="", help="the toolchain version for the build id of a dry run (a real build reads it: nvcc 13.0, ROCm, icpx)")
    ap.add_argument("--cmake-target", default=None, help="the CMake target whose program is shipped as strata-nemochonk (default: ncx when the tree has the ncx .strata runtime, else strata-nemochonk)")
    ap.add_argument("--repo", type=Path, default=None, help="a source tree other than this checkout (tests: a patched copy of engine/)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan as JSON and stop: no toolchain is looked for, nothing is built")
    a = ap.parse_args(argv)
    a.extra = a.extra_cmake.split()
    plan = make_plan(backend=a.backend, platform=a.platform, variant=a.variant, cuda_archs=a.cuda_archs, hip_archs=a.hip_archs, sycl_targets=a.sycl_targets, ptx_mxf4=a.ptx_mxf4,
                     extra_cmake=a.extra, build_dir=a.build_dir, out=a.out, version=a.version or None, repo=a.repo, dialect=a.dialect, commit=a.commit, toolkit_version=a.toolkit_version, target=a.cmake_target, jobs=a.jobs)
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    return execute(plan, a)


if __name__ == "__main__":
    raise SystemExit(main())
