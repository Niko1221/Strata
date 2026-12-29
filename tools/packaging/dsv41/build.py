#!/usr/bin/env python3
"""Build and package the DeepSeek-V4.1-Flash-1214 engine (`strata-dsv41`, shape `dsv41`) for release feeds.

Supports Windows/Linux CUDA 12 (including Pascal sm_61 & Volta sm_70) & CUDA 13 (plus DGX Spark linux-aarch64 CUDA 13),
Windows/Linux AMD HIP (ROCm 4-Arch: RDNA2/3/3.5/4), Windows/Linux Intel SYCL (oneAPI Xe2 XMX),
and macOS Apple Metal (macos-arm64). Local only: nothing is uploaded or signed here.

    python tools/packaging/dsv41/build.py --backend cuda --variant cuda13 --dry-run
    python tools/packaging/dsv41/build.py --backend cuda --variant cuda12 --platform windows-x86_64 --dry-run
    python tools/packaging/dsv41/build.py --backend cuda --variant cuda13 --platform linux-aarch64 --dry-run
    python tools/packaging/dsv41/build.py --backend hip --variant rx9070 --platform linux-x86_64 --dry-run
    python tools/packaging/dsv41/build.py --backend hip --platform windows-x86_64 --dry-run
    python tools/packaging/dsv41/build.py --backend sycl --platform linux-x86_64 --dry-run
    python tools/packaging/dsv41/build.py --backend sycl --platform windows-x86_64 --dry-run
    python tools/packaging/dsv41/build.py --backend metal --platform macos-arm64 --dry-run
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

SHAPE = "dsv41"
PROGRAM = "strata-dsv41"
MODEL_FAMILY = "deepseek41"
BACKENDS = ("cuda", "hip", "sycl", "metal")
PLATFORMS = ("linux-x86_64", "linux-aarch64", "windows-x86_64", "macos-arm64")

# CUDA architectures matching engine/src/dsv41/CMakeLists.txt + Strata release matrix.
# cuda12 includes Pascal sm_61 and Volta sm_70 (dropped by CUDA 13) plus sm_120a (CUDA 12.8/12.9).
CUDA_ARCHS = {
    "cuda13": "75;80;86;89;90;120a",
    "cuda12": "61;70;75;80;86;89;90;120a",
    "spark": "121a",
}
MIN_DRIVER = {"cuda13": "580.65", "cuda12": "575.51"}
TOOLKIT_MAJOR = {"cuda13": "13", "cuda12": "12"}

HIP_ARCHS = "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"
HIP_VARIANTS = {
    "rx9070": "gfx1200;gfx1201",
    "rx7900": "gfx1100;gfx1101;gfx1102",
    "rx6000": "gfx1030;gfx1031;gfx1032",
    "halo": "gfx1151",
    "gfx1151": "gfx1151",
}
SYCL_TARGETS = "spir64,bmg-g31,bmg-g21"

BUILD_ID_RE = re.compile(r"^[0-9a-f]{12}(-dirty)?\+[a-z0-9.]+-[a-z0-9_-]+$")
ARCH_WORDS = {
    "linux-x86_64": "x86_64",
    "linux-aarch64": "aarch64",
    "windows-x86_64": "win-x86_64",
    "macos-arm64": "macos-arm64",
}


def host_platform() -> str:
    machine = os.uname().machine.lower() if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "").lower()
    arm = machine in ("arm64", "aarch64")
    if sys.platform == "win32":
        return "windows-x86_64"
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-aarch64" if arm else "linux-x86_64"


def manifest_cuda_archs(cmake_archs: str) -> list[str]:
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
    out: list[str] = []
    for t in targets.replace(";", ",").split(","):
        t = t.strip()
        if not t:
            continue
        word = "intel-arc" if t == "spir64" else t.replace("intel_gpu_", "").replace("_", "-")
        if word not in out:
            out.append(word)
    return out


def archive_commit(repo: Path) -> str:
    vals = [os.environ.get("STRATA_COMMIT", "")]
    if (Path(repo) / "BUILD_ID").is_file():
        vals.append((Path(repo) / "BUILD_ID").read_text(encoding="utf-8", errors="replace"))
    for v in vals:
        v = v.strip()[:12]
        if re.fullmatch(r"[0-9a-f]{12}", v):
            return v
    return "0" * 12


def source_commit(repo: Path) -> str:
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{12}", sha):
            return archive_commit(repo)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "engine/src/dsv41", "engine/metal", "tools/packaging/dsv41", "terminal/strata_control"], capture_output=True, text=True, timeout=60).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return archive_commit(repo)


def toolchain_word(backend: str, variant: str, toolkit_version: str = "") -> str:
    if backend == "cuda":
        return "cuda" + (toolkit_version or TOOLKIT_MAJOR[variant])
    if backend == "hip":
        return "rocm" + toolkit_version if toolkit_version else "rocm"
    if backend == "sycl":
        return "oneapi" + toolkit_version if toolkit_version else "oneapi"
    return backend


def make_build_id(commit: str, platform: str, backend: str, variant: str, toolkit_version: str = "") -> str:
    return f"{commit}+{toolchain_word(backend, variant, toolkit_version)}-{ARCH_WORDS[platform]}"


def release_flags(platform: str) -> list[str]:
    flags = ["-DCMAKE_BUILD_TYPE=Release"]
    if platform.startswith("linux"):
        flags += [
            "-DCMAKE_BUILD_RPATH=$ORIGIN",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_SKIP_BUILD_RPATH=OFF",
        ]
    return flags


class Plan(dict):
    """Pure build plan data: nothing here starts a process."""


def finalize_build_id(plan: "Plan", toolkit_version: str) -> None:
    bid = make_build_id(plan["commit"], plan["platform"], plan["backend"], plan["variant"], toolkit_version)
    plan["build_id"] = bid
    plan["build_json"]["build_id"] = bid
    pk = plan["package"]
    pk[pk.index("--build-id") + 1] = bid


def make_plan(
    *,
    backend: str,
    platform: str | None = None,
    variant: str | None = None,
    cuda_archs: str = "",
    hip_archs: str = "",
    sycl_targets: str = "",
    extra_cmake: list[str] | None = None,
    build_dir: Path | None = None,
    out: Path | None = None,
    repo: Path | None = None,
    version: str | None = None,
    commit: str | None = None,
    toolkit_version: str = "",
    target: str | None = None,
    jobs: int | None = None,
) -> Plan:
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
        raise SystemExit(f"--version {version} does not match engine/CMakeLists.txt version {ver}")
    src = repo / "engine" / "src" / "dsv41"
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
        raise SystemExit("linux-aarch64 is NVIDIA DGX Spark: CUDA 13 only")

    tag = "-".join(x for x in (platform.split("-")[0], backend, variant) if x)
    build = Path(build_dir) if build_dir else repo / f"build-dsv41-{tag}"
    outdir = Path(out) if out else repo / f"out-dsv41-{tag}"
    commit = commit or source_commit(repo)
    build_id = make_build_id(commit, platform, backend, variant, toolkit_version)
    notes: list[str] = []
    manifest_archs: list[str]
    cmake_archs = ""
    toolkit = ""
    default_target = PROGRAM

    if backend == "cuda":
        cmake_archs = cuda_archs or CUDA_ARCHS["spark" if spark else variant]
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
            *release_flags(platform),
            "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF",
            f"-DSTRATA_BUILD_ID={commit}",
            f"-DCMAKE_CUDA_ARCHITECTURES={cmake_archs}",
        ]
        manifest_archs = manifest_cuda_archs(cmake_archs)
        toolkit = "cuda" + TOOLKIT_MAJOR[variant]
        if variant == "cuda12":
            notes.append("CUDA 12 Pascal/Volta/Turing/Ampere/Ada/Hopper/Blackwell package (includes sm_61 & sm_70)")
    elif backend == "hip":
        cmake_archs = hip_archs or HIP_VARIANTS.get(variant, HIP_ARCHS)
        manifest_archs = manifest_hip_archs(cmake_archs)
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(src), "-B", str(build),
            *release_flags(platform),
            "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_BUILD_TESTS=OFF",
            f"-DSTRATA_BUILD_ID={commit}",
            f"-DCMAKE_HIP_ARCHITECTURES={cmake_archs}",
        ]
        toolkit = "rocm"
    elif backend == "sycl":
        cmake_archs = sycl_targets or SYCL_TARGETS
        manifest_archs = sycl_arch_words(cmake_archs)
        sycl_src = src / "sycl"
        cxx = "icx" if platform.startswith("windows") else "icpx"
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(sycl_src), "-B", str(build),
            *release_flags(platform),
            "-DSTRATA_BUILD_TESTS=OFF",
            "-DCMAKE_C_COMPILER=icx", f"-DCMAKE_CXX_COMPILER={cxx}",
            f"-DSTRATA_BUILD_ID={commit}",
            f"-DSTRATA_SYCL_AOT={cmake_archs}",
        ]
        toolkit = "oneapi"
    else:  # metal
        manifest_archs = ["apple-gpu"]
        metal_src = repo / "engine" / "metal"
        default_target = "strata_ds4"
        cfg = [
            "cmake", "-G", "Ninja", "-S", str(metal_src), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSTRATA_BUILD_DS4_METAL=ON",
            f"-DSTRATA_BUILD_ID={commit}",
            f"-DSTRATA_DS4_VERSION={ver}",
        ]
        toolkit = "xcode-clt"

    cfg += list(extra_cmake or [])
    tgt = target or default_target
    build_cmd = ["cmake", "--build", str(build), "--target", tgt, "-j", str(jobs or os.cpu_count() or 4)]

    package_cmd = [sys.executable, str(PACK / "package_engine.py"), "--src", "<stage>", "--backend", backend, "--version", ver, "--out", str(outdir)]
    for a in manifest_archs:
        package_cmd += ["--arch", a]
    if backend == "cuda":
        package_cmd += ["--min-driver", f"nvidia={MIN_DRIVER[variant]}"]
    if variant:
        package_cmd += ["--variant", variant]
    package_cmd += ["--platform", platform, "--build-id", build_id, "--shape", SHAPE, "--entrypoint", exe, "--include", "licenses/*"]
    if backend == "metal":
        package_cmd += ["--tree"]
    if backend == "hip":
        package_cmd += ["--tree"]

    build_json = {
        "version": ver,
        "source": "tools/packaging/dsv41/build.py",
        "backend": backend,
        "variant": variant,
        "shape": SHAPE,
        "platform": platform,
        "archs": cmake_archs,
        "manifest_archs": manifest_archs,
        "build_id": build_id,
        "model_family": MODEL_FAMILY,
        "toolkit": toolkit,
        "commit": commit,
    }
    if platform.startswith("windows") and backend == "hip":
        build_json["lib_dirs"] = ["rocm/bin"]
    return Plan(
        version=ver,
        platform=platform,
        backend=backend,
        variant=variant,
        program=exe,
        build_dir=str(build),
        out=str(outdir),
        configure=cfg,
        build=build_cmd,
        package=package_cmd,
        manifest_archs=manifest_archs,
        cmake_archs=cmake_archs,
        min_driver=({"nvidia": MIN_DRIVER[variant]} if backend == "cuda" else {}),
        build_id=build_id,
        commit=commit,
        target=tgt,
        source_dir=str(src),
        build_json=build_json,
        notes=notes,
        spark=spark,
        version_line_prefix=f"{PROGRAM} {ver}",
    )


ENV_SCRIPTS: list[str] = []


def sh(cmd: list[str], *, vcvars: str | None = None, env: dict | None = None, cwd: Path | None = None) -> None:
    if vcvars:
        line = 'call "{}" >nul && '.format(str(vcvars).replace("/", "\\")) + "".join('call "{}" --force >nul && '.format(s.replace("/", "\\")) for s in ENV_SCRIPTS) + subprocess.list2cmdline(cmd)
        print("+", line, flush=True)
        subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd, env=env)
    else:
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=cwd, env=env)


def check_toolkit(plan: Plan, args) -> None:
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
                raise SystemExit(f"build.py: {plan['variant']} needs CUDA {want}; nvcc reported {version or 'nothing'}")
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
    dynamic = ("amd_comgr.dll", "amd_comgr0700.dll", "rocm_kpack.dll", "rocblas.dll", "libhipblaslt.dll", "hipblaslt.dll")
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
    for src, name in ((REPO / "LICENSE", "LICENSE-strata.txt"), (HERE / "NOTICE-dsv41.txt", "NOTICE-dsv41.txt")):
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
            raise SystemExit("a Windows SYCL build needs --vcvars and --oneapi <folder with setvars.bat>")
        ENV_SCRIPTS.append(str(setvars))
    if plat.startswith("windows") and backend == "cuda":
        want = "13_0" if plan["variant"] == "cuda13" else "12_9"
        root = args.cuda_root or os.environ.get(f"CUDA_PATH_V{want}") or f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v{want.replace('_', '.')}"
        if not (Path(root) / "bin" / "nvcc.exe").is_file():
            raise SystemExit(f"no nvcc.exe in {root}: install CUDA {plan['variant']} or pass --cuda-root")
        os.environ["CUDA_PATH"] = root
        os.environ["PATH"] = str(Path(root) / "bin") + os.pathsep + os.environ.get("PATH", "")
        plan["configure"] += [f"-DCMAKE_CUDA_COMPILER={Path(root).as_posix()}/bin/nvcc.exe", f"-DCUDAToolkit_ROOT={Path(root).as_posix()}"]
    if backend == "hip":
        rocm = Path(args.rocm or os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm")
        for key in ("HIP_PATH", "ROCM_PATH"):
            os.environ[key] = str(rocm)
        plan["configure"] += [f"-DCMAKE_PREFIX_PATH={rocm.as_posix()}"]

    build = Path(plan["build_dir"])
    out = Path(plan["out"])
    sh(plan["configure"], vcvars=vcvars)
    sh(plan["build"], vcvars=vcvars)
    exe = find_exe(build, plan["program"]) or find_exe(build, plan["target"] + (".exe" if plat.startswith("windows") else ""))
    if exe is None or not exe.is_file():
        print(f"build.py: {plan['program']} was not built in {build}", file=sys.stderr)
        return 1

    stage = Path(tempfile.mkdtemp(prefix="strata-dsv41-stage-"))
    try:
        stage_files(plan, stage, exe)
        if backend == "metal":
            # Stage MSL shader sources and quant header beside strata-dsv41 (resource_path.h layout).
            (stage / "metal" / "kernels").mkdir(parents=True, exist_ok=True)
            (stage / "metal" / "engine-msl").mkdir(parents=True, exist_ok=True)
            for m in sorted((REPO / "engine" / "metal" / "kernels").glob("*.metal")):
                shutil.copy2(m, stage / "metal" / "kernels" / m.name)
            for m in sorted((REPO / "engine" / "metal" / "src" / "engine" / "msl").glob("*.metal")):
                shutil.copy2(m, stage / "metal" / "engine-msl" / m.name)
            qh = REPO / "engine" / "include" / "strata" / "quant" / "strata-quant-common.h"
            if qh.is_file():
                shutil.copy2(qh, stage / "metal" / "strata-quant-common.h")
            os.chmod(stage / plan["program"], 0o755)
        elif plat.startswith("linux"):
            if backend == "cuda":
                libsearch = [os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/lib64"]
            elif backend == "hip":
                libsearch = [(os.environ.get("ROCM_PATH") or "/opt/rocm") + "/lib"]
            else:
                oneapi_root = Path(args.oneapi or "/opt/intel/oneapi")
                libsearch = [str(oneapi_root / sub) for sub in ("compiler/latest/lib", "tcm/latest/lib", "umf/latest/lib", "mkl/latest/lib") if (oneapi_root / sub).is_dir()]
            cmd = [sys.executable, str(PACK / "collect_libs.py"), "--binary", str(exe), "--out", str(stage)] + [x for d in libsearch for x in ("--search", d)]
            if backend == "cuda":
                cmd += ["--also", "libcublasLt.so*"]
            if backend == "sycl":
                cmd += ["--also", "libur_adapter_level_zero*.so*", "--also", "libur_adapter_opencl*.so*", "--bundle-system", "libz.so.1"]
            sh(cmd)
            if backend == "sycl":
                for f in [stage / plan["program"], *stage.glob("*.so"), *stage.glob("*.so.*")]:
                    if f.is_file() and not f.is_symlink():
                        sh(["patchelf", "--set-rpath", "$ORIGIN", str(f)])
        elif plat.startswith("windows") and backend == "hip":
            rocm = Path(os.environ.get("ROCM_PATH") or args.rocm or "")
            arch_list = list(plan["manifest_archs"])
            stage_windows_hip_rocm(stage, rocm, arch_list, stage / plan["program"])
        elif plat.startswith("windows") and backend == "sycl":
            sbin = Path(args.oneapi) / "compiler" / "latest" / "bin"
            for pattern in ("ur_*.dll", "umf*.dll"):
                for dll in sorted(sbin.glob(pattern)):
                    if dll.stem.lower().endswith("d"):
                        continue
                    shutil.copy2(dll, stage / dll.name)
        first = version_line(stage, plan)
        words = first.split()
        if len(words) < 2 or words[0] != PROGRAM or words[1] != plan["version"]:
            print(f"build.py: `{plan['program']} --version` said {first!r}, expected '{plan['version_line_prefix']} ...'", file=sys.stderr)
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
        sh([sys.executable, str(HERE / "verify_pkg.py"), str(folder)])
    print("built:", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, required=True)
    ap.add_argument("--platform", default=None)
    ap.add_argument("--variant", default=None, choices=("cuda13", "cuda12", *HIP_VARIANTS))
    ap.add_argument("--version", default="")
    ap.add_argument("--cuda-archs", default="")
    ap.add_argument("--hip-archs", default="")
    ap.add_argument("--sycl-targets", default="")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--vcvars", default="")
    ap.add_argument("--cuda-root", default="")
    ap.add_argument("--rocm", default="")
    ap.add_argument("--oneapi", default=os.environ.get("ONEAPI_ROOT") or "")
    ap.add_argument("--extra-cmake", default="")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--toolkit-version", default="")
    ap.add_argument("--cmake-target", default=None)
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    plan = make_plan(
        backend=a.backend,
        platform=a.platform,
        variant=a.variant,
        cuda_archs=a.cuda_archs,
        hip_archs=a.hip_archs,
        sycl_targets=a.sycl_targets,
        extra_cmake=a.extra_cmake.split(),
        build_dir=a.build_dir,
        out=a.out,
        version=a.version or None,
        repo=a.repo,
        commit=a.commit,
        toolkit_version=a.toolkit_version,
        target=a.cmake_target,
        jobs=a.jobs,
    )
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    return execute(plan, a)


if __name__ == "__main__":
    raise SystemExit(main())
