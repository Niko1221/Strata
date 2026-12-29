#!/usr/bin/env python3
"""Build the Windows NVIDIA engine package (the cuda13 and cuda12 engine zips of the release feed).

    py -3 packaging\\build_cuda_windows.py cuda13     CUDA 13.0: sm_75 / 86 / 89 / 120 machine code + compute_120 PTX
    py -3 packaging\\build_cuda_windows.py cuda12     CUDA 12.9: sm_60 / 61 / 70 / 75 / 80 / 86 / 89 + compute_89 PTX, -DSTRATA_EXPERIMENTAL_SM60=ON

Run it on a Windows PC with Visual Studio 2022 Build Tools (C++ workload), CMake + Ninja, Python 3.10+ and the CUDA toolkit of the variant
(CUDA_PATH_V13_0 / CUDA_PATH_V12_9 as its installer sets them, or CUDA_PATH pointing at it). ggml and the picture reader's sources are the
vendored third_party trees: nothing is downloaded. The package lands in OUT (default <repo>\\out-engine-win-<variant>). Nothing is uploaded.

The steps are the release's: the engine configure line below, `strata` (+ `strata_kq` when the build tree has it), the picture reader for the
same architectures (tools\\packaging\\build_vision_windows.bat), BUILD.json, then tools/packaging/package_engine.py (which copies the CUDA DLLs strata.exe
imports from the toolkit), --verify and binary_deps.py.

Settings (environment, all optional):
  STRATA_CMAKE_EXTRA  more engine configure arguments (they come last on the configure line)
  BUILD / BUILD_VISION_DIR / OUT   the engine build folder, the reader's build folder, the package folder
  ARCHS               the architecture list instead of the variant's (semicolons, e.g. 120; the last one also gets PTX), as in build_cuda_linux.sh
  BUILD_JOBS          compile jobs (default 6: the CUDA compiler takes several GB of RAM per job)
  COMMIT              the source commit for the build id (default: git rev-parse HEAD; required in a tree without .git)
  SHAPE               the engine of a model shape (SHAPE=q4_lite): configures -DSTRATA_GEOMETRY=<SHAPE>, checks `strata.exe --geometry`, packages it with
                      package_engine.py --shape (its own component strata-q4-lite, next to the Strata engine), as tools/packaging/shape_build.sh does on Linux
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENGINE_SRC = REPO / "engine"                      # the engine's sources: CMakeLists.txt is here since the 0.2.16 layout (the repository root has none)
PACKAGING = REPO / "tools" / "packaging"          # the scripts this one runs: build_vision_windows.bat, package_engine.py, binary_deps.py
sys.path.insert(0, str(PACKAGING))
import kqp_fix  # noqa: E402  (the "kqp_fix" mark of BUILD.json)
VARIANTS = {
    # variant: (CUDA version, archs, min driver, extra configure arguments)
    "cuda13": ("13.0", (75, 86, 89, 120), "580.65", []),
    # cuda12: 120 before 89, so the PTX (for the last arch) stays compute_89 while a Blackwell card gets machine code (#5784)
    "cuda12": ("12.9", (60, 61, 70, 75, 80, 86, 120, 89), "576.02", ["-DSTRATA_EXPERIMENTAL_SM60=ON"]),
}
VCVARS = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / r"Microsoft Visual Studio\2022\BuildTools",
          Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / r"Microsoft Visual Studio\2022\Community",
          Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / r"Microsoft Visual Studio\2022\BuildTools"]


def fail(msg: str) -> None:
    raise SystemExit("build_cuda_windows.py: " + msg)


def cuda_arch_list(archs) -> str:
    """Every arch as machine code and PTX for the newest one: '75-real;86-real;89-real;120-real;120-virtual'."""
    return ";".join(["%d-real" % a for a in archs] + ["%d-virtual" % archs[-1]])


def parse_archs(text: str) -> tuple[int, ...]:
    """'75;86;89;120' (or commas / spaces) -> (75, 86, 89, 120); the last one also gets PTX."""
    try:
        archs = tuple(int(x) for x in re.split(r"[;,\s]+", text.strip()) if x)
    except ValueError:
        archs = ()
    if not archs:
        fail("ARCHS=%r is not a list of numbers like 75;86;89;120" % text)
    return archs


def window_rows(extra: list[str]) -> int | None:
    """The verify / batch window rows a configure line names (-DSTRATA_WINDOW_MAX_T=128 -> 128); None for the default
    (unset or auto).  BUILD.json records it as "verify_max_t": the Control turns batched KQP on only for a package that says so."""
    rows = None
    for x in extra:
        m = re.fullmatch(r"-DSTRATA_WINDOW_MAX_T(?::STRING)?=(\d+)", x)
        if m:
            rows = int(m.group(1))
        elif re.fullmatch(r"-DSTRATA_WINDOW_MAX_T(?::STRING)?=\S*", x):
            rows = None
    return rows


def query_build_info(exe: Path, env: dict | None = None) -> dict:
    """A5 (#11491): run `strata.exe --build-info` (before touching a GPU) and parse its JSON contract."""
    try:
        r = subprocess.run([str(exe), "--build-info"], capture_output=True, text=True, env=env, errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    if r.returncode != 0:
        return {}
    for line in (r.stdout or "").splitlines():
        text = line.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    return data
            except ValueError:
                pass
    return {}


def verify_build_info_contract(shape: str, extra: list[str], probed: dict) -> tuple[int | None, bool]:
    """Resolve `(verify_max_t, kv_stream_chunk_guard)` from `--build-info` (falling back to CMake flag) and enforce A5 gate."""
    raw_w = probed.get("verify_max_t")
    wmax = raw_w if isinstance(raw_w, int) and not isinstance(raw_w, bool) and raw_w > 0 else window_rows(extra)
    raw_g = probed.get("kv_stream_chunk_guard")
    guard = (raw_g is True) or (isinstance(raw_g, int) and not isinstance(raw_g, bool) and raw_g >= 1) or (
        isinstance(raw_g, str) and raw_g.strip().lower() in ("1", "true", "yes", "on")
    )
    if shape == "q4_lite" and (wmax is None or wmax < 128):
        fail("q4_lite CUDA package requires verify_max_t >= 128 (got %r)" % (wmax,))
    if shape == "q4_lite" and wmax is not None and wmax > 8 and not guard:
        fail("q4_lite wide-window CUDA package (verify_max_t=%d > 8) requires kv_stream_chunk_guard=1 from --build-info" % wmax)
    return wmax, guard


def configure_args(src: Path, build: Path, variant: str, cuda: Path, extra: list[str],
                   archs: tuple[int, ...] | None = None) -> list[str]:
    """The release's engine configure line (CMake defaults for everything it does not name)."""
    cu = cuda.as_posix()
    args = ["-G", "Ninja", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
            "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_PORTABLE=ON", "-DSTRATA_BUILD_HY4_FLASH=ON", *VARIANTS[variant][3],
            "-DCMAKE_CUDA_ARCHITECTURES=" + cuda_arch_list(archs or VARIANTS[variant][1]), "-DCMAKE_CUDA_COMPILER=%s/bin/nvcc.exe" % cu,
            "-DCUDAToolkit_ROOT=" + cu]
    if keep_symbols():
        args.append("-DSTRATA_KEEP_SYMBOLS=ON")        # /Z7 + /DEBUG (+ /OPT:REF /OPT:ICF): the machine code is the one without it; the PDBs are kept below
    return args + extra


def keep_symbols() -> bool:
    """The release keeps a PDB per exe (owner decision 2026-11-25); STRATA_KEEP_SYMBOLS=0 builds without (a test build)."""
    return os.environ.get("STRATA_KEEP_SYMBOLS", "1") != "0"


def engine_targets(cmake: str, build: Path, env=None) -> list[str]:
    """['strata', 'strata_kq'] when the build tree has the strata_kq target (a build with llama.cpp's MMQ), ['strata'] when ninja names it
    unknown (STRATA_MMQ=OFF, the default). The tree is asked with a dry run, as packaging/engine_targets.sh does; any other failure stops the build."""
    r = subprocess.run([cmake, "--build", str(build), "--target", "strata_kq", "--", "-n"], capture_output=True, text=True, env=env,
                       errors="replace")
    if r.returncode == 0:
        return ["strata", "strata_kq"]
    text = (r.stdout or "") + (r.stderr or "")
    if "unknown target 'strata_kq'" in text or re.search(r"No rule to make target.*strata_kq", text):
        return ["strata"]
    sys.stderr.write(text + "\n")
    fail("cannot tell whether the build tree %s has the strata_kq target" % build)
    return []


def find_cuda(variant: str) -> Path:
    cu = VARIANTS[variant][0]
    for var in ("CUDA_PATH_V" + cu.replace(".", "_"), "CUDA_PATH"):
        root = os.environ.get(var)
        if root and (Path(root) / "bin" / "nvcc.exe").is_file():
            out = subprocess.run([str(Path(root) / "bin" / "nvcc.exe"), "--version"], capture_output=True, text=True).stdout
            m = re.search(r"release (\d+\.\d+)", out)
            if m and m.group(1) == cu:
                return Path(root)
    fail("%s needs the CUDA %s toolkit (CUDA_PATH_V%s or CUDA_PATH)" % (variant, cu, cu.replace(".", "_")))
    return Path()


def msvc_env() -> dict:
    """The environment of an x64 Native Tools prompt (vcvars64.bat), or this one when cl.exe is already on PATH."""
    env = {k.upper(): v for k, v in os.environ.items()}      # Windows names are case-insensitive: one key each (PATH, not Path and PATH)
    if shutil.which("cl", path=env.get("PATH")):
        return env
    for vs in VCVARS:
        bat = vs / r"VC\Auxiliary\Build\vcvars64.bat"
        if bat.is_file():
            r = subprocess.run('cmd /d /s /c ""%s" >nul && set"' % bat, capture_output=True, text=True, errors="replace")
            for line in r.stdout.splitlines():
                k, sep, v = line.partition("=")
                if sep and k:
                    env[k.upper()] = v
            if shutil.which("cl", path=env.get("PATH")):
                return env
    fail("cl.exe not found: install Visual Studio 2022 Build Tools with the C++ workload, or run this from an x64 Native Tools prompt")
    return env


def project_version(src: Path) -> str:
    m = re.search(r"project\([^)]*VERSION\s+([0-9][0-9.]*)", (src / "CMakeLists.txt").read_text(encoding="utf-8"))
    if not m:
        fail("no project VERSION in CMakeLists.txt")
    return m.group(1)


def source_commit(src: Path) -> str:
    commit = os.environ.get("COMMIT", "")
    if not commit:
        r = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True)
        commit = r.stdout.strip() if r.returncode == 0 else ""
    if not re.fullmatch(r"[0-9a-f]{12,40}", commit):
        fail("set COMMIT=<hex> (no git commit found here)")
    return commit


def run(cmd: list[str], env: dict) -> None:
    print("+ " + subprocess.list2cmdline(cmd), flush=True)
    if subprocess.run(cmd, env=env).returncode != 0:
        fail("failed: " + cmd[0] + " " + " ".join(cmd[1:3]))


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in VARIANTS:
        print(__doc__)
        return 2
    variant = argv[0]
    if os.name != "nt":
        fail("this builds the Windows engine; on Linux use tools/packaging/build_cuda_linux.sh")
    cu, archs, mindriver, _ = VARIANTS[variant]
    if os.environ.get("ARCHS"):
        archs = parse_archs(os.environ["ARCHS"])
    src = REPO
    build = Path(os.environ.get("BUILD") or src / ("build-win-" + variant))
    vision_dir = Path(os.environ.get("BUILD_VISION_DIR") or src / ("build-vision-%s-win" % variant))
    out = Path(os.environ.get("OUT") or src / ("out-engine-win-" + variant))
    jobs = os.environ.get("BUILD_JOBS") or "6"
    extra = (os.environ.get("STRATA_CMAKE_EXTRA") or "").split()
    shape = os.environ.get("SHAPE", "")        # the engine of a model shape (SHAPE=q4_lite): its own component, as tools/packaging/shape_build.sh does on Linux
    if shape:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", shape):
            fail("SHAPE=%s is not a geometry name (lower case, digits and _, like q4_lite)" % shape)
        if not any(x.startswith("-DSTRATA_GEOMETRY") for x in extra):     # a header named there (a file made from the model's GGUF) has its own kGeometryName, checked below
            if not (ENGINE_SRC / "include" / "strata" / "core" / "geometries" / (shape + ".hpp")).is_file():
                fail("no header engine/include/strata/core/geometries/%s.hpp; name the model's header with STRATA_CMAKE_EXTRA=-DSTRATA_GEOMETRY_FILE=<path>" % shape)
            extra.append("-DSTRATA_GEOMETRY=" + shape)
        if shape == "q4_lite" and not any(x.startswith("-DSTRATA_WINDOW_MAX_T") for x in extra):
            extra.append("-DSTRATA_WINDOW_MAX_T=128")
    version, commit = project_version(ENGINE_SRC), source_commit(src)
    cuda = find_cuda(variant)
    env = msvc_env()
    env["CUDA_PATH"] = str(cuda)                         # package_engine.py copies the DLLs strata.exe imports from here
    env["PATH"] = str(cuda / "bin") + os.pathsep + env.get("PATH", "")
    cmake = shutil.which("cmake", path=env["PATH"]) or fail("cmake not found")

    run([cmake, *configure_args(ENGINE_SRC, build, variant, cuda, extra, archs)], env)
    targets = engine_targets(cmake, build, env)
    print("engine targets: " + " ".join(targets), flush=True)
    run([cmake, "--build", str(build), "-j", jobs, "--target", *targets], env)
    if shape:
        named = subprocess.run([str(build / "strata.exe"), "--geometry"], capture_output=True, text=True, env=env, errors="replace").stdout.splitlines()
        if (named[0].strip() if named else "") != shape:
            fail("the engine built here says --geometry %r, not %r (the header's kGeometryName must be the shape's name)" % (named[0] if named else "", shape))
        print("the engine is built for %s (strata.exe --geometry)" % shape, flush=True)
    # One engine (owner decision 2026-12-14, release 0.2.32; AMD 2026-12-16, release 0.2.34): a CUDA package carries `strata` ALONE; no script builds strata-q4-lite any more
    # and package_engine.py refuses it in every package (Q4LITE_PACKAGE_BACKENDS is empty).
    sym_base = ("strata-" + shape.replace("_", "-")) if shape else "strata-engine"     # the same names as build_cuda_linux.sh
    symbols = Path(os.environ.get("SYMBOLS_DIR") or src / "symbols") / ("%s-%s-windows-x86_64-cuda-%s" % (sym_base, version, variant))
    if keep_symbols():
        # the PDBs of the exes this package ships, copied out of the build folder before anything cleans it (never into the package)
        run([sys.executable, str(PACKAGING / "keep_symbols.py"), "pe", "--out", str(symbols), "--pdb-dir", str(build), "--require",
             *[str(build / n) for n in ("strata.exe", "strata_kq.dll") if (build / n).is_file()]], env)

    stage = Path(tempfile.mkdtemp(prefix="strata-engine-stage-"))
    try:
        for name in ("strata.exe", "strata_kq.dll"):
            if (build / name).is_file():
                shutil.copy2(build / name, stage / name)
            elif name in targets or name == "strata.exe":
                fail("the build made no %s" % name)
        probed_info = query_build_info(stage / "strata.exe", env)
        wmax, kv_guard = verify_build_info_contract(shape, extra, probed_info)
        build_info = {"version": version, "source": "packaging/build_cuda_windows.py", "commit": commit[:12],
                      "archs": list(archs), "ptx": True, "cuda": cu, "vision": "gpu-cuda" + cu.split(".")[0], "portable": True}
        if wmax is not None:              # a wide-window build (release 0.2.34 X4 / A5: q4_lite W=128): the Control's KQP default needs it
            build_info["verify_max_t"] = wmax
        if kv_guard:
            build_info["kv_stream_chunk_guard"] = True
        if kqp_fix.level("cuda", REPO) is not None:    # the source carries the KQP fixes (kqp_fix.py): the Control's KQP default needs the mark too
            build_info[kqp_fix.KEY] = kqp_fix.level("cuda", REPO)
        (stage / "BUILD.json").write_text(json.dumps(build_info, indent=1), encoding="utf-8")
        venv = dict(env, VISION_BUILD_DIR=str(vision_dir), BUILD_JOBS=jobs, VISION_ARCHS=";".join(str(a) for a in archs))
        if keep_symbols():
            venv["STRATA_SYM_CMAKE"] = "-DSTRATA_KEEP_SYMBOLS=ON"
        run(["cmd", "/d", "/c", str(PACKAGING / "build_vision_windows.bat"), variant, str(stage)], venv)   # writes vision_archs
        if keep_symbols():
            run([sys.executable, str(PACKAGING / "keep_symbols.py"), "pe", "--out", str(symbols), "--pdb-dir", str(vision_dir / "bin"), "--require",
                 str(vision_dir / "bin" / "strata-vision.exe")], env)
        out.mkdir(parents=True, exist_ok=True)
        py = sys.executable
        cmd = [py, str(PACKAGING / "package_engine.py"), "--src", str(stage), "--backend", "cuda", "--version", version, "--out", str(out),
               *[x for a in archs for x in ("--arch", "sm_%d" % a)], "--arch", "compute_%d" % archs[-1], "--min-driver", "nvidia=" + mindriver,
               "--variant", variant, "--platform", "windows-x86_64", "--build-id", "%s+cuda%s" % (commit[:12], cu),
               "--include", "strata-vision.exe", "--include", "strata_kq.dll"]
        if shape:
            cmd += ["--shape", shape]
            if os.environ.get("MIN_RUNTIME"):          # release 0.2.32 (one engine): the oldest Control that may install this shape package (shape_build.sh does the same on Linux)
                cmd += ["--min-runtime", os.environ["MIN_RUNTIME"]]
        run(cmd, env)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    folder = out / ("%s-windows-x86_64-cuda-%s" % (version, variant))
    run([sys.executable, str(PACKAGING / "package_engine.py"), "--verify", str(folder)], env)
    run([sys.executable, str(PACKAGING / "binary_deps.py"), str(folder)], env)
    print("built: %s" % folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
