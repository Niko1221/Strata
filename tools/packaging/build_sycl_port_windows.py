#!/usr/bin/env python3
"""Build the Windows Intel Arc (SYCL) package of the q4_lite engine WITH the .strata port: component strata-q4-lite, two programs.  Local only: nothing is uploaded.

    python tools/packaging/build_sycl_port_windows.py --oneapi C:/oneapi --vcvars "C:/.../VC/Auxiliary/Build/vcvars64.bat" --out out-port-sycl-win [--serves]
    python tools/packaging/build_sycl_port_windows.py ... --strata-exe C:/b/strata.exe --port-exe C:/b/strata-q4-lite.exe --out ...      # package executables that are already built

The package is `strata-q4-lite-<version>-windows-x86_64-sycl-port` (the folder `<version>-windows-x86_64-sycl-port` that package_engine.py makes with `--variant port`),
with its own engine-component.json (id strata-q4-lite, shape q4_lite, variant port), and it carries BOTH programs of the shape, as the CUDA package of the shape does
(build_cuda_windows.py, SHAPE=q4_lite):
  strata.exe           the GGUF engine at the q4_lite geometry (engine/sycl, SHAPE=q4_lite): the entrypoint, runs the UD GGUF builds exactly as build_sycl_windows.py's package
  strata-q4-lite.exe   the standalone host of the owner's .strata tiers: the Intel Arc port, engine/src/q4lite/sycl/port (Compact / Balanced / Ultra)
so installing it never takes the UD builds away (it is a superset of the package build_sycl_windows.py makes with SHAPE=q4_lite).
  strata-vision.exe    the CPU picture reader (vision_cpu.py: Strata's own reader, MSVC, portable, no GPU runtime), so the main `strata` route of a Qwen4 tier reads pictures on Intel Arc;
                       package_engine.py then writes the capability word `strata_vision` into the manifest.  --no-reader makes the package of 0.1.79 / 0.1.80 (no reader, no word); --reader-exe packages a built one.

features: package_engine.py writes `strata_on_main` into every q4_lite package of cuda / hip / sycl (this one too: its `strata.exe` is the q4_lite engine with the Q4S route compiled in,
and the Control's default main route on Intel needs the word).  The manifest gets `"features": ["strata_on_main", "strata_tiers"]` (strata_tiers ONLY when --serves is given), and --serves is only accepted when `strata-q4-lite.exe --features` really names
strata_tiers (the port that serves prints it).  Without --serves no "features" key is written, and a port that already names strata_tiers is refused (a build that serves must be
packaged as serving).  The Control reads that word from the manifest (terminal/strata_control/qwen4_family.engine_declares), never by starting the engine.  Today's port has
no --features (no --serve either), so the package it makes carries no features and the Control offers no Intel .strata tier.

Without --strata-exe / --port-exe it builds them (icx 2026.x under the Visual Studio environment of --vcvars, AOT for --aot, default bmg-g31,bmg-g21 (the Battlemage cards the Control offers Windows Qwen4 to); the port with
-DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_<aot>, at most --jobs compile jobs, default 4: the AOT device code is memory hungry).  The packager then stages both programs, the
Unified Runtime adapters (ur_*.dll, umf*.dll: loaded by name at run time), lets package_engine.py bundle everything either program imports, and checks the result with
package_engine.py --verify and binary_deps.py.  `--smoke` runs both programs with PATH=System32 and an empty ONEAPI_ROOT (--version of the port, --help of strata.exe).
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

REPO = Path(__file__).resolve().parents[2]
PACK = REPO / "tools" / "packaging"
sys.path.insert(0, str(PACK))
import vision_cpu  # noqa: E402  (the CPU picture reader of the package)
FEATURE = "strata_tiers"
READER_FEATURE = "strata_vision"   # package_engine.py writes it when the package holds strata-vision.exe: the main route reads pictures (qwen4_family.ENGINE_CAPABILITY_FLAGS["main_pictures"])
MIN_RUNTIME_AOT = "0.1.78"       # the first Control that judges a Windows SYCL row by the card (feed.SYCL_WINDOWS_ARCH_GATED_FROM)
SHAPE = "q4_lite"


def engine_version() -> str:
    text = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^\s*project\s*\([^)]*VERSION\s+([0-9][0-9.]*)", text, re.M)
    if not m:
        raise SystemExit("build_sycl_port_windows.py: no project VERSION in engine/CMakeLists.txt")
    return m.group(1)


def keep_symbols() -> bool:
    """The release keeps a PDB per exe (owner decision 2026-11-25, as build_sycl_windows.py); STRATA_KEEP_SYMBOLS=0 builds without (a test build)."""
    return os.environ.get("STRATA_KEEP_SYMBOLS", "1") != "0"


def symbols_dir(ver: str, variant: str = "port") -> Path:
    """Where the symbol files of this package go: ${SYMBOLS_DIR:-<repo>/symbols}/<package name>/ (never inside the package)."""
    suffix = f"-{variant}" if variant else ""
    return Path(os.environ.get("SYMBOLS_DIR") or REPO / "symbols") / f"strata-q4-lite-{ver}-windows-x86_64-sycl{suffix}"


def port_sycl_targets(aot: str) -> str:
    """Map --aot device tokens (e.g. 'bmg-g31', 'bmg-g21,bmg-g31', 'bmg-g31,spir64') to -DQ4LITE_SYCL_TARGETS=..."""
    targets = []
    for tok in [x.strip() for x in aot.replace(";", ",").split(",") if x.strip()]:
        targets.append("spir64" if tok == "spir64" else ("intel_gpu_" + tok.replace("-", "_")))
    return ",".join(targets) or "intel_gpu_bmg_g31"


def env_line(vcvars: str, setvars: str, cmd: list[str]) -> str:
    line = 'call "{}" >nul && call "{}" --force >nul && '.format(vcvars.replace("/", "\\"), setvars.replace("/", "\\"))
    return line + subprocess.list2cmdline(cmd)


def run(cmd: list[str], vcvars: str, setvars: str, cwd: Path | None = None) -> None:
    line = env_line(vcvars, setvars, cmd)
    print("+", line, flush=True)
    subprocess.run('cmd /d /s /c "' + line + '"', check=True, cwd=cwd)


def probe(exe: Path, args: list[str], vcvars: str, setvars: str) -> tuple[int, list[str]]:
    """(exit code, stdout lines) of `exe args`, under the build's Visual Studio + oneAPI environment (the exe imports the oneAPI runtime)."""
    r = subprocess.run('cmd /d /s /c "' + env_line(vcvars, setvars, [str(exe), *args]) + '"', capture_output=True, text=True, errors="replace", timeout=300)
    return r.returncode, (r.stdout or "").splitlines()


def vc_redist_dirs(vcvars: str) -> list[str]:
    """.../VC/Redist/MSVC/<newest>/x64/Microsoft.VC14x.CRT of the Visual Studio of `vcvars` (msvcp140, vcruntime140, vcruntime140_1)."""
    vc = Path(vcvars).resolve().parents[2]
    found = sorted((vc / "Redist" / "MSVC").glob("*/x64/Microsoft.VC*.CRT"))
    return [str(found[-1])] if found else []


def features_of(port: Path, vcvars: str, setvars: str) -> list[str]:
    """The words `strata-q4-lite.exe --features` prints (every whitespace / comma separated token of its stdout); [] when the port has no --features (today's CLI exits 1 on it)."""
    code, lines = probe(port, ["--features"], vcvars, setvars)
    if code != 0:
        return []
    return [w for line in lines for w in re.split(r"[\s,\[\]\"']+", line) if w]


def smoke(folder: Path, ver: str) -> int:
    """Both programs with a minimal PATH (System32 only) and ONEAPI_ROOT empty: every DLL must come from the package (or the OS / driver)."""
    env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"), "PATH": os.environ.get("SystemRoot", r"C:\Windows") + r"\System32", "ONEAPI_ROOT": ""}
    bad = 0
    r = subprocess.run([str(folder / "strata-q4-lite.exe"), "--version"], capture_output=True, text=True, timeout=120, env=env, cwd=str(folder))
    said = (r.stdout or r.stderr).strip().splitlines()[:1]
    print("smoke: strata-q4-lite.exe --version with PATH=System32 and ONEAPI_ROOT empty ->", r.returncode, said, flush=True)
    bad += 0 if r.returncode == 0 and said == ["strata-q4-lite " + ver] else 1
    r = subprocess.run([str(folder / "strata.exe"), "--help"], capture_output=True, text=True, timeout=120, env=env, cwd=str(folder))
    first = (r.stdout or r.stderr).strip().splitlines()[:1]
    print("smoke: strata.exe --help with PATH=System32 and ONEAPI_ROOT empty ->", r.returncode, first, flush=True)
    bad += 0 if first and "strata generate" in first[0] else 1
    if (folder / "strata-vision.exe").is_file():
        r = subprocess.run([str(folder / "strata-vision.exe"), "--version"], capture_output=True, text=True, timeout=120, env=env, cwd=str(folder))
        said = (r.stdout or r.stderr).strip().splitlines()[:1]
        print("smoke: strata-vision.exe --version with PATH=System32 and ONEAPI_ROOT empty ->", r.returncode, said, flush=True)
        bad += 0 if r.returncode == 0 and said == ["strata-vision"] else 1
    return bad


def main(argv=None) -> int:
    # RETIRED (owner decision 2026-12-14, one engine, release 0.2.32): a SYCL package holds `strata` alone (SHAPE=q4_lite build_sycl_windows.py); this script builds the strata-q4-lite port that package_engine.py
    # now refuses in a sycl package (Q4LITE_PACKAGE_BACKENDS), so it stops unless Q4LITE_SYCL_PORT_LAB=1 (a lab build that is never packaged).
    if os.environ.get("Q4LITE_SYCL_PORT_LAB") != "1":
        print("build_sycl_port_windows.py: retired: SYCL packages carry no strata-q4-lite; use SHAPE=q4_lite build_sycl_windows.py", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oneapi", required=True, help="the Intel oneAPI folder (setvars.bat, compiler/latest/bin; DPC++ icx 2026.x)")
    ap.add_argument("--vcvars", required=True, help="vcvars64.bat of Visual Studio")
    ap.add_argument("--aot", default="bmg-g31,bmg-g21", help="the AOT device list of the GPU code (default bmg-g31,bmg-g21: every card the Control offers Windows Qwen4 to, B70/B65 and the B580 class; the Windows package has no SPIR-V fallback, so this list is the whole offer -- pass --aot bmg-g31 for a B70-only test build)")
    ap.add_argument("--strata-exe", type=Path, default=None, help="package this strata.exe (the q4_lite-shape engine of build_sycl_windows.py, SHAPE=q4_lite) instead of building it")
    ap.add_argument("--port-exe", type=Path, default=None, help="package this strata-q4-lite.exe (the SYCL port) instead of building it")
    ap.add_argument("--build-dir", type=Path, default=None, help="folder for the build trees (b-strata, b-port) of what is built here")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=4, help="compile jobs of the port (and of strata.exe when it is built here)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--variant", default="port", help="the variant tag of the folder name (default port: <version>-windows-x86_64-sycl-port)")
    ap.add_argument("--pdb-dir", type=Path, default=None, help="optional directory containing strata.pdb and strata-q4-lite.pdb when packaging prebuilt binaries (default: beside each exe); STRATA_KEEP_SYMBOLS=0 skips symbol archival")
    ap.add_argument("--reader-exe", type=Path, default=None, help="package this strata-vision.exe (the CPU picture reader, vision_cpu.py) instead of building it")
    ap.add_argument("--no-reader", action="store_true", help="a package without the picture reader (the 0.1.79 / 0.1.80 shape): the main route then reads no pictures on Intel Arc")
    ap.add_argument("--serves", action="store_true", help='write "features": ["strata_tiers"] into the manifest: only for a port that serves (its --features must name strata_tiers)')
    ap.add_argument("--smoke", action="store_true", help="after packaging, run the minimal-PATH checks of both programs")
    a = ap.parse_args(argv)

    ver = engine_version()
    setvars = str(Path(a.oneapi) / "setvars.bat")
    if not Path(setvars).is_file():
        ap.error(f"no setvars.bat in {a.oneapi}")
    out = a.out or REPO / "out-port-sycl-win"
    build = a.build_dir or REPO / "engine" / "build-sycl-port-win"
    sdev = port_sycl_targets(a.aot)
    symbols = keep_symbols()
    sym_flags = ["-DSTRATA_KEEP_SYMBOLS=ON"] if symbols else []

    strata_exe, port_exe = a.strata_exe, a.port_exe
    if strata_exe is None:
        sb = build / "b-strata"
        cfg = ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icx", "-DSTRATA_SYCL_PARITY=OFF", f"-DSTRATA_SYCL_AOT={a.aot}", "-DSTRATA_GEOMETRY=" + SHAPE, *sym_flags]
        if not (REPO / "engine" / "include" / "strata" / "core" / "geometries" / (SHAPE + ".hpp")).is_file():
            print(f"build_sycl_port_windows.py: no engine/include/strata/core/geometries/{SHAPE}.hpp", file=sys.stderr)
            return 1
        run(["cmake", "-G", "Ninja", "-S", str(REPO / "engine" / "sycl"), "-B", str(sb), *cfg], a.vcvars, setvars)
        run(["cmake", "--build", str(sb), "--target", "strata", "--", "-j", str(a.jobs)], a.vcvars, setvars)
        strata_exe = sb / "strata.exe"
    if port_exe is None:
        pb = build / "b-port"
        run(["cmake", "-S", str(REPO / "engine" / "src" / "q4lite" / "sycl" / "port"), "-B", str(pb), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
             "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icx", "-DQ4LITE_SYCL=ON", "-DQ4LITE_VENDORED_ZSTD=ON", f"-DQ4LITE_SYCL_TARGETS={sdev}", *sym_flags], a.vcvars, setvars)
        run(["cmake", "--build", str(pb), "--target", "strata-q4-lite", "--", "-j", str(a.jobs), "-k", "0"], a.vcvars, setvars)
        port_exe = pb / "strata-q4-lite.exe"
    reader_exe = None
    if not a.no_reader:
        reader_exe = a.reader_exe or vision_cpu.build(build / "b-vision", vcvars=a.vcvars, jobs=a.jobs, symbols=symbols)
    for exe in (strata_exe, port_exe, *([reader_exe] if reader_exe else [])):
        if not Path(exe).is_file():
            print(f"build_sycl_port_windows.py: {exe} does not exist", file=sys.stderr)
            return 1

    # the programs say what they are
    code, lines = probe(Path(strata_exe), ["--geometry"], a.vcvars, setvars)
    if not lines or lines[0].strip() != SHAPE:
        print(f"build_sycl_port_windows.py: strata.exe --geometry says {lines[:1]}, not {SHAPE!r}", file=sys.stderr)
        return 1
    print(f"strata.exe is built for {SHAPE} (--geometry)", flush=True)
    code, lines = probe(Path(port_exe), ["--version"], a.vcvars, setvars)
    said = lines[0].strip() if lines else ""
    if code != 0 or said != "strata-q4-lite " + ver:
        print(f"build_sycl_port_windows.py: strata-q4-lite.exe --version says {said!r}, not {'strata-q4-lite ' + ver!r}", file=sys.stderr)
        return 1
    print(f"strata-q4-lite.exe: {said}", flush=True)

    # features: the flag and the program must agree
    words = features_of(Path(port_exe), a.vcvars, setvars)
    declares = FEATURE in words
    if a.serves and not declares:
        print(f"build_sycl_port_windows.py: --serves, but strata-q4-lite.exe --features does not name {FEATURE} (words: {words}): this port does not serve", file=sys.stderr)
        return 1
    if declares and not a.serves:
        print(f"build_sycl_port_windows.py: strata-q4-lite.exe --features names {FEATURE}: package it with --serves", file=sys.stderr)
        return 1
    print(f"features: {'[' + FEATURE + ']' if a.serves else 'none (the port does not serve)'}", flush=True)

    if symbols:
        sym = symbols_dir(ver, a.variant)
        sym_cmd = [a.python, str(PACK / "keep_symbols.py"), "pe", "--out", str(sym), "--require"]
        if a.pdb_dir is not None:
            sym_cmd += ["--pdb-dir", str(a.pdb_dir)]
        sym_cmd += [str(strata_exe), str(port_exe), *([str(reader_exe)] if reader_exe else [])]
        subprocess.run(sym_cmd, check=True)
        print("symbols:", sym, flush=True)

    stage = Path(tempfile.mkdtemp(prefix="strata-sycl-port-stage-"))
    try:
        shutil.copy2(strata_exe, stage / "strata.exe")
        shutil.copy2(port_exe, stage / "strata-q4-lite.exe")
        if reader_exe is not None:
            shutil.copy2(reader_exe, stage / "strata-vision.exe")
        (stage / "BUILD.json").write_text(
            '{"version": "%s", "source": "tools/packaging/build_sycl_port_windows.py", "backend": "sycl", "sycl": "oneAPI DPC++ (AOT %s)", "portable": false, "port": true, "serves": %s%s}\n'
            % (ver, a.aot, "true" if a.serves else "false", ', "vision": "cpu", "vision_cpu": "strata-vision"' if reader_exe is not None else ""), encoding="utf-8")
        (stage / "licenses").mkdir()
        lic = REPO / "LICENSE"
        if lic.is_file():
            shutil.copy2(lic, stage / "licenses" / "LICENSE-strata.txt")
        sbin = Path(a.oneapi) / "compiler" / "latest" / "bin"
        # the Unified Runtime loads its Level Zero adapter by name at run time (not an import of the exe): copy it, and the memory-framework pieces it needs
        for pattern in ("ur_*.dll", "umf*.dll"):
            for dll in sorted(sbin.glob(pattern)):
                if dll.stem.lower().endswith("d"):          # the debug builds need the debug C runtime: never shipped
                    continue
                shutil.copy2(dll, stage / dll.name)
        search = ["--search", str(sbin), "--search", str(Path(a.oneapi) / "tcm" / "latest" / "bin")]
        for d in vc_redist_dirs(a.vcvars):
            search += ["--search", d]
        archs = [x.strip() for x in a.aot.replace(";", ",").split(",") if x.strip()]
        arch_args = [item for x in archs for item in ("--arch", x)]
        if "spir64" not in archs:           # pure AOT, no SPIR-V fallback: only a Control that knows the card rule (0.1.78) may install it (the row in the feed carries the same min_runtime), as build_sycl_port_linux.sh does
            arch_args += ["--min-runtime", MIN_RUNTIME_AOT]
        out.mkdir(parents=True, exist_ok=True)
        cmd = [a.python, str(PACK / "package_engine.py"), "--src", str(stage), "--backend", "sycl", "--version", ver, "--out", str(out), *arch_args,
               "--platform", "windows-x86_64", "--build-id", f"release-{ver}-sycl-win-port", "--entrypoint", "strata.exe", "--shape", SHAPE, "--variant", a.variant,
               "--include", "licenses/*", "--include", "strata-q4-lite.exe", *(["--include", "strata-vision.exe"] if reader_exe is not None else []), *search]
        print("+", subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    folder = out / (f"{ver}-windows-x86_64-sycl" + (f"-{a.variant}" if a.variant else ""))
    if not folder.is_dir():
        print(f"build_sycl_port_windows.py: {folder} was not made", file=sys.stderr)
        return 1
    manifest = folder / "engine-component.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if a.serves:
        data["features"] = sorted(set(data.get("features") or []) | {FEATURE})       # package_engine.py already wrote strata_on_main (the q4_lite `strata` runs the .strata tiers on the main route): keep it
        manifest.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")      # same writing as package_engine.py; the files list is untouched
    elif set(data.get("features") or []) - {"strata_on_main", READER_FEATURE}:
        print("build_sycl_port_windows.py: the manifest has a features key without --serves", file=sys.stderr)
        return 1
    if (READER_FEATURE in (data.get("features") or [])) != (reader_exe is not None):
        print(f"build_sycl_port_windows.py: the manifest {'names' if READER_FEATURE in (data.get('features') or []) else 'does not name'} {READER_FEATURE}, but the package {'has no' if reader_exe is None else 'holds a'} picture reader", file=sys.stderr)
        return 1
    for tool in ("package_engine.py --verify", "binary_deps.py"):
        name, _, flag = tool.partition(" ")
        subprocess.run([a.python, str(PACK / name), *([flag] if flag else []), str(folder)], check=True)
    if a.smoke and smoke(folder, ver) != 0:
        return 1
    print(f"package: {folder}  features={data.get('features', [])}")
    print("built:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
