#!/usr/bin/env python3
"""win_cmake_quant.py - MSVC check of the P-7 files on the owner PC: stages a copy of the worktree's engine/ with the clean files overlaid on the old names
(dot_avx2.cpp <- dot_avx2_clean.cpp, act_avx512.cpp <- act_avx512_clean.cpp), configures it with CMake + Ninja + cl, builds strata_quant and the tests that need
only it, and runs them (the AVX-512 one needs this PC's Ryzen 7600).

usage: python -I win_cmake_quant.py <worktree> <stage dir>
Run through jobq (lock heavy: it is a build, a few minutes).  Everything is written under <stage dir>; the worktree is only read.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

wt, stage = Path(sys.argv[1]), Path(sys.argv[2])
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True)
shutil.copytree(wt / "engine", stage / "engine", ignore=shutil.ignore_patterns("build", ".git"))
(stage / "terminal" / "tools").mkdir(parents=True)
shutil.copytree(wt / "terminal" / "tools" / "format_tables", stage / "terminal" / "tools" / "format_tables")
q = stage / "engine" / "src" / "quant" / "x86"
shutil.copyfile(q / "dot_avx2_clean.cpp", q / "dot_avx2.cpp")
shutil.copyfile(q / "act_avx512_clean.cpp", q / "act_avx512.cpp")


def find_vs():
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / r"Microsoft Visual Studio\Installer\vswhere.exe"
    return Path(subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip())


bat = find_vs() / r"VC\Auxiliary\Build\vcvars64.bat"
r = subprocess.run(f'cmd /d /s /c ""{bat}" >nul && set"', capture_output=True, text=True, errors="replace", check=True)
env = {}
for line in r.stdout.splitlines():
    k, sep, v = line.partition("=")
    if sep and k:
        env[k.upper()] = v
cmake = shutil.which("cmake.exe", path=env["PATH"]) or shutil.which("cmake")
ninja = shutil.which("ninja.exe", path=env["PATH"]) or shutil.which("ninja")
print("cmake", cmake, "ninja", ninja, flush=True)


def run(cmd, tail=2500, **kw):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", **kw)
    out = (p.stdout or "") + (p.stderr or "")
    # never echo source lines: keep only lines that look like diagnostics / progress
    keep = [ln[:260] for ln in out.splitlines() if ("error" in ln.lower() or "FAILED" in ln or "Linking" in ln or "mismatch" in ln.lower() or ln.startswith(("ok", "PASS", "FAIL", "skip", "100%", "Total")))]
    print("\n".join(keep[-40:]))
    print("rc", p.returncode, flush=True)
    return p.returncode, out


b = stage / "build"
rc, _ = run([cmake, "-S", str(stage / "engine"), "-B", str(b), "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}", "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_BUILD_TESTS=ON",
             "-DSTRATA_NATIVE_EXPERTS=OFF", "-DSTRATA_BUILD_CONVERSATION_TESTS=OFF", "-DCMAKE_CXX_COMPILER=cl", "-DCMAKE_C_COMPILER=cl"])
if rc:
    sys.exit(1)
targets = ["quant_selftest", "dot_avx2_verify", "act_avx512_verify", "kq_dots_avx2_test", "dequant_vectors_test", "rope_yarn_golden_test", "expert_oracle_parts_test"]
rc, _ = run([cmake, "--build", str(b), "--target"] + targets)
if rc:
    sys.exit(1)
env["STRATA_FORMAT_TABLES"] = str(stage / "terminal" / "tools" / "format_tables")
env["STRATA_CLEAN_P2_DATA"] = str(stage / "engine" / "tests" / "data" / "clean_p2")
bad = 0
for exe, args in [("quant_selftest", []), ("dot_avx2_verify", ["60000"]), ("act_avx512_verify", ["30000"]), ("kq_dots_avx2_test", ["4000"]), ("dequant_vectors_test", []),
                  ("rope_yarn_golden_test", []), ("expert_oracle_parts_test", [])]:
    p = list(b.rglob(exe + ".exe"))
    if not p:
        print(exe, "not built")
        bad += 1
        continue
    print("== ", exe, flush=True)
    rc, _ = run([str(p[0])] + args, timeout=600)
    if rc not in (0, 77):
        bad += 1
print("RESULT", "FAIL" if bad else "OK")
sys.exit(1 if bad else 0)
