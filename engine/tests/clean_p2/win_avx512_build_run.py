#!/usr/bin/env python3
"""win_avx512_build_run.py - builds the AVX-512 activation verify test with MSVC and runs it (owner PC, Ryzen 7600 has AVX-512 F/BW/VL/DQ/VNNI).

usage: python -I win_avx512_build_run.py <worktree> <out dir> [blocks]
Run through jobq (lock test, a few minutes): the objects are act_avx2 (oracle, /arch:AVX2), act_ref, act_avx512_clean (/arch:AVX512) and the test.
Nothing of the owner's Strata install is touched; everything goes into <out dir>.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

wt, out = Path(sys.argv[1]), Path(sys.argv[2])
blocks = sys.argv[3] if len(sys.argv) > 3 else "20000"
out.mkdir(parents=True, exist_ok=True)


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

inc = ["/I", str(wt / "engine" / "include"), "/I", str(wt / "engine" / "src" / "quant"), "/I", str(wt / "engine" / "src" / "quant" / "x86")]
CL = shutil.which("cl.exe", path=env["PATH"])
LINK = shutil.which("link.exe", path=env["PATH"])
common = [CL, "/nologo", "/std:c++20", "/O2", "/EHsc", "/MD", "/DSTRATA_QUANT_X86_TIERS=1", "/DNDEBUG", "/wd4244", "/wd4267", "/wd4146", "/wd4018"] + inc
q = wt / "engine" / "src" / "quant"
jobs = [
    ("act_avx2.obj", ["/arch:AVX2"], q / "x86" / "act_avx2.cpp"),
    ("act_ref.obj", [], q / "act_ref.cpp"),
    ("isa.obj", [], q / "isa.cpp"),
    ("act_avx512_clean.obj", ["/arch:AVX512"], q / "x86" / "act_avx512_clean.cpp"),
    ("verify.obj", [], wt / "engine" / "tests" / "clean_p2" / "act_avx512_verify.cpp"),
]
bad = 0
for obj, flags, src in jobs:
    cmd = common + flags + ["/c", str(src), "/Fo" + str(out / obj)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=str(out))
    print(obj, "rc", p.returncode)
    if p.returncode:
        bad += 1
        # error lines only, never source text
        for ln in (p.stdout + p.stderr).splitlines():
            if "error" in ln:
                print("   ", ln[:300])
if bad:
    sys.exit(1)
p = subprocess.run([LINK, "/nologo", "/OUT:" + str(out / "act_avx512_verify.exe")] + [str(out / o) for o, _, _ in jobs], env=env, capture_output=True, text=True, cwd=str(out))
print("link rc", p.returncode, p.stdout[-600:] if p.returncode else "")
if p.returncode:
    sys.exit(1)
p = subprocess.run([str(out / "act_avx512_verify.exe"), blocks], env=env, capture_output=True, text=True, timeout=240)
print(p.stdout)
print("exit", p.returncode)
sys.exit(p.returncode)
