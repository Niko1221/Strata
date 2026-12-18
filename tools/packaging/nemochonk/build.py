#!/usr/bin/env python3
"""Build and package the NemoChonk-Nano-95B-A7B engine (`strata-nemochonk`, shape `nemochonk`) for the release feeds.  Local only: nothing is uploaded, nothing is signed here (the coordinator's
real release signs the manifest with the feed key; this script makes the unsigned package the test feed and `package_engine.py --verify` read).

One script for every platform, like the Ling and Inkling shape engines have one per platform (tools/packaging/ling32/build_linux.sh, build_windows.py, build_mac.sh), so the plan (the exact
cmake line, the manifest's archs, the driver floor, the files) is computed in ONE place and can be shown without a toolchain:

    python tools/packaging/nemochonk/build.py --backend cuda --variant cuda13 --dry-run            # print the plan (JSON) and stop: no compiler is started
    python tools/packaging/nemochonk/build.py --backend cuda --variant cuda13                      # Linux x86_64 / Windows x86_64 / DGX Spark (linux-aarch64, by the host)
    python tools/packaging/nemochonk/build.py --backend cuda --variant cuda12                      # the Pascal / Volta package (CUDA 12.x, STRATA_EXPERIMENTAL_SM60=ON)
    python tools/packaging/nemochonk/build.py --backend hip --hip-archs "gfx1100;gfx1151;gfx1201"
    python tools/packaging/nemochonk/build.py --backend sycl                                       # Intel Arc (oneAPI icx / icpx)
    python tools/packaging/nemochonk/build.py --backend metal                                      # on an Apple Silicon Mac (calls engine/src/nemochonk/metal/build_mac.sh)

THE COMMAND LINES (from the integration pack's 02_NEMOCHONK_REMAINING_10PCT_CHECKLIST.md, step 2):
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
HIP_ARCHS = "gfx1030;gfx1100;gfx1151;gfx1201"
SYCL_TARGETS = "spir64,intel_gpu_bmg_g31"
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


def release_flags(platform: str) -> list[str]:
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DNEMOCHONK_VENDORED_ZSTD=ON"]
    if platform.startswith("linux"):
        flags += ["-DCMAKE_BUILD_RPATH=$ORIGIN", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_SKIP_BUILD_RPATH=OFF"]
    return flags


class Plan(dict):
    """The whole build as data: nothing here starts a process."""


def make_plan(*, backend: str, platform: str | None = None, variant: str | None = None, cuda_archs: str = "", hip_archs: str = "", sycl_targets: str = "",
              ptx_mxf4: bool = False, extra_cmake: list[str] | None = None, build_dir: Path | None = None, out: Path | None = None, repo: Path | None = None,
              version: str | None = None) -> Plan:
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
    if backend != "cuda":
        variant = ""
    elif not variant:
        variant = "cuda13"
    if backend == "cuda" and variant not in MIN_DRIVER:
        raise SystemExit("--variant must be cuda13 or cuda12")
    if spark and (backend != "cuda" or variant != "cuda13"):
        raise SystemExit("linux-aarch64 is the NVIDIA DGX Spark: CUDA 13 only")
    tag = "-".join(x for x in (platform.split("-")[0], backend, variant) if x)
    build = Path(build_dir) if build_dir else repo / f"build-nemochonk-{tag}"
    outdir = Path(out) if out else repo / f"out-nemochonk-{tag}"
    cfg = ["cmake", "-G", "Ninja", "-S", str(src), "-B", str(build), *release_flags(platform)]
    notes: list[str] = []
    manifest_archs: list[str]
    cmake_archs = ""
    toolkit = ""
    if backend == "cuda":
        cmake_archs = cuda_archs or (CUDA_ARCHS["spark"] if spark else CUDA_ARCHS[variant])
        manifest_archs = manifest_cuda_archs(cmake_archs)
        cfg += ["-DNEMOCHONK_CUDA=ON", f"-DNEMOCHONK_CUDA_ARCH={cmake_archs}"]
        if variant == "cuda12":
            cfg += ["-DSTRATA_EXPERIMENTAL_SM60=ON"]
            notes.append("experimental Pascal / Volta / Turing package (CUDA 12.x); the CUDA 13 build wins where both fit the card")
        if ptx_mxf4:
            cfg += ["-DCMAKE_CUDA_FLAGS=-DNEMOCHONK_ENABLE_PTX_MXF4=1"]
        toolkit = "cuda" + TOOLKIT_MAJOR[variant]
    elif backend == "hip":
        cmake_archs = hip_archs or HIP_ARCHS
        manifest_archs = manifest_hip_archs(cmake_archs)
        cfg += ["-DNEMOCHONK_HIP=ON", f"-DNEMOCHONK_HIP_ARCH={cmake_archs}"]
        toolkit = "rocm"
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
        cfg = ["bash", str(src / "metal" / "build_mac.sh")]
        toolkit = "xcode-clt"
    cfg += list(extra_cmake or [])
    build_cmd = ["cmake", "--build", str(build), "--target", PROGRAM, "-j", str(os.cpu_count() or 4)] if backend != "metal" else []
    build_id = f"release-{ver}-nemochonk-{platform.split('-')[0]}-{backend}" + (f"-{variant}" if variant else "")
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
        package_cmd += ["--include", "*.metal"]
    if backend == "hip" and platform.startswith("windows"):
        package_cmd += ["--tree"]
    build_json = {"version": ver, "source": "tools/packaging/nemochonk/build.py", "backend": backend, "variant": variant, "shape": SHAPE, "platform": platform, "archs": cmake_archs,
                  "manifest_archs": manifest_archs, "build_id": build_id, "model_family": MODEL_FAMILY, "toolkit": toolkit, "ptx_mxf4": bool(ptx_mxf4)}
    return Plan(version=ver, platform=platform, backend=backend, variant=variant, program=exe, build_dir=str(build), out=str(outdir), configure=cfg, build=build_cmd,
                package=package_cmd, manifest_archs=manifest_archs, cmake_archs=cmake_archs, min_driver=({"nvidia": MIN_DRIVER[variant]} if backend == "cuda" else {}),
                build_id=build_id, build_json=build_json, notes=notes, spark=spark, version_line_prefix=f"{PROGRAM} {ver}")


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
    if plan["backend"] == "cuda" and not plan["platform"].startswith("windows"):
        got = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
        word = next((w for w in got.replace(",", " ").split() if w[:1].isdigit() and "." in w), "")
        want = TOOLKIT_MAJOR[plan["variant"]]
        if not word.startswith(want + "."):
            raise SystemExit(f"build.py: {plan['variant']} needs the CUDA {want} toolkit; nvcc here says {word or 'nothing'}")
        plan["build_id"] += f"-cuda{word}"


def find_exe(build: Path, name: str) -> Path | None:
    for p in (build / name, *build.rglob(name)):
        if p.is_file():
            return p
    return None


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
    out = subprocess.run([str(stage / plan["program"]), "--version"], capture_output=True, text=True, timeout=60, env=env, cwd=stage)
    return (out.stdout.strip().splitlines() or [""])[0]


def execute(plan: Plan, args) -> int:
    check_toolkit(plan, args)
    plat, backend = plan["platform"], plan["backend"]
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
        plan["configure"] += [f"-DCMAKE_PREFIX_PATH={rocm.as_posix()}"]
    if backend == "sycl" and not plat.startswith("windows"):
        oneapi = Path(args.oneapi or "/opt/intel/oneapi")
        got = subprocess.run(["bash", "-c", f'. "{oneapi}/setvars.sh" >/dev/null 2>&1 && env'], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"build.py: {oneapi}/setvars.sh not found or failed")
        os.environ.update(dict(line.split("=", 1) for line in got.stdout.splitlines() if "=" in line))
        if not shutil.which("patchelf"):
            raise SystemExit("build.py: patchelf is not on PATH (a SYCL package gets RUNPATH $ORIGIN on every ELF file)")
    build = Path(plan["build_dir"])
    out = Path(plan["out"])
    if backend == "metal":
        env = dict(os.environ, OUT_DIR=str(build / "bin"), OBJ_DIR=str(build / "obj"))
        sh(plan["configure"], env=env)
        exe = build / "bin" / "strata-nemochonk-metal"
    else:
        sh(plan["configure"], vcvars=vcvars)
        sh(plan["build"], vcvars=vcvars)
        exe = find_exe(build, plan["program"])
    if exe is None or not exe.is_file():
        print(f"build.py: {plan['program']} was not built in {build}", file=sys.stderr)
        return 1
    stage = Path(tempfile.mkdtemp(prefix="strata-nemochonk-stage-"))
    try:
        stage_files(plan, stage, exe)
        if backend == "metal":
            for k in sorted((build / "bin").glob("*.metal")):
                shutil.copy2(k, stage / k.name)
            os.chmod(stage / plan["program"], 0o755)
        elif plat.startswith("linux"):
            libsearch = [os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/lib64"] if backend == "cuda" else [(os.environ.get("ROCM_PATH") or "/opt/rocm") + "/lib"] if backend == "hip" else \
                        [str(Path(args.oneapi or "/opt/intel/oneapi") / "compiler" / "latest" / "lib")]
            cmd = [sys.executable, str(PACK / "collect_libs.py"), "--binary", str(exe), "--out", str(stage)] + [x for d in libsearch for x in ("--search", d)]
            if plan["spark"]:
                cmd += ["--also", "libcublasLt.so*"]
            if backend == "sycl":
                cmd += ["--also", "libur_adapter_level_zero*.so*", "--bundle-system", "libz.so.1"]
            sh(cmd)
            if backend == "sycl":
                for f in [stage / plan["program"], *stage.glob("*.so"), *stage.glob("*.so.*")]:
                    if f.is_file() and not f.is_symlink():
                        sh(["patchelf", "--set-rpath", "$ORIGIN", str(f)])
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
                search += ["--search", str(Path(os.environ["ROCM_PATH"]) / "bin")]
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
    ap.add_argument("--variant", default=None, choices=("cuda13", "cuda12"), help="CUDA only (default cuda13)")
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
    ap.add_argument("--repo", type=Path, default=None, help="a source tree other than this checkout (tests: a patched copy of engine/)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan as JSON and stop: no toolchain is looked for, nothing is built")
    a = ap.parse_args(argv)
    a.extra = a.extra_cmake.split()
    plan = make_plan(backend=a.backend, platform=a.platform, variant=a.variant, cuda_archs=a.cuda_archs, hip_archs=a.hip_archs, sycl_targets=a.sycl_targets, ptx_mxf4=a.ptx_mxf4,
                     extra_cmake=a.extra, build_dir=a.build_dir, out=a.out, version=a.version or None, repo=a.repo)
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    return execute(plan, a)


if __name__ == "__main__":
    raise SystemExit(main())
