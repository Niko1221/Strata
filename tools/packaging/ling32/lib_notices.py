#!/usr/bin/env python3
"""Licence notices for the libraries a strata-ling32 package bundles.

    python tools/packaging/ling32/lib_notices.py add STAGE --backend cuda|hip     # before package_engine.py: copies the notices of that backend into STAGE/licenses/
    python tools/packaging/ling32/lib_notices.py check PACKAGE_FOLDER             # exit 1 when a bundled library has no matching notice in PACKAGE/licenses/

`RULES` says which notice goes with which library (by file name).  A bundled shared library (.so, .so.N, .dll, .dylib) that matches no rule, or whose notice file is not in the package's
licenses/ folder, is a failure: nothing is shipped without its licence text.  Libraries that belong to the operating system or the GPU driver are never bundled (the packager refuses
a package whose imports are neither bundled nor system), so they need no notice.  The texts live in tools/packaging/notices/.
"""
from __future__ import annotations

import fnmatch
import shutil
import sys
from pathlib import Path

NOTICES = Path(__file__).resolve().parents[1] / "notices"

#: (file name patterns, lower case) -> the notice files that must be in licenses/ (any one of the alternatives)
RULES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("libamdhip64*", "amdhip64*.dll", "hiprtc*", "libhiprtc*"), ("rocm-hip.txt",)),
    (("libamd_comgr*", "amd_comgr*.dll", "libllvm*", "libclang-cpp*", "llvm*.dll", "clang*.dll"), ("rocm-comgr-llvm.txt",)),
    (("libhsa-runtime64*", "hsa-runtime64*.dll"), ("rocm-rocr.txt",)),
    (("librocprofiler-register*",), ("rocm-rocprofiler-register.txt",)),
    (("librocm_kpack*",), ("rocm-kpack.txt",)),
    (("librocm_sysdeps_*",), ("rocm-sysdeps.txt",)),
    (("libatomic*",), ("libatomic.txt",)),
    (("libcudart*", "cudart64_*.dll", "libcublas*", "cublas*.dll", "libnvrtc*", "nvrtc*.dll"), ("nvidia-cuda-runtime.txt",)),
    (("vcruntime140*.dll", "msvcp140*.dll", "vcomp140*.dll", "concrt140*.dll"), ("microsoft-vc-runtime.txt",)),
    (("libz.so*",), ("libz.txt",)),
]
#: what `add` copies for a backend (the VC runtime notice is written by package_engine.py itself)
BACKEND_NOTICES = {
    "cuda": ("nvidia-cuda-runtime.txt",),
    "hip": ("rocm-hip.txt", "rocm-comgr-llvm.txt", "rocm-rocr.txt", "rocm-rocprofiler-register.txt", "rocm-kpack.txt", "rocm-sysdeps.txt"),
}
LIB_PATTERNS = ("*.so", "*.so.*", "*.dll", "*.dylib")


def bundled_libraries(folder: Path, entrypoint: str = "") -> list[str]:
    """The shared libraries inside a package or staging folder (relative paths), the program itself left out."""
    out = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != entrypoint and any(fnmatch.fnmatch(p.name.lower(), pat) for pat in LIB_PATTERNS):
            out.append(str(p.relative_to(folder)).replace("\\", "/"))
    return out


def rule_for(name: str):
    low = Path(name).name.lower()
    for pats, notices in RULES:
        if any(fnmatch.fnmatch(low, pat) for pat in pats):
            return notices
    return None


def missing(folder: Path, entrypoint: str = "") -> list[str]:
    """One line per problem: a bundled library with no rule, or whose notice file is not in <folder>/licenses/."""
    lic = folder / "licenses"
    problems = []
    for rel in bundled_libraries(folder, entrypoint):
        notices = rule_for(rel)
        if notices is None:
            problems.append(f"{rel}: no licence notice is defined for this library (tools/packaging/ling32/lib_notices.py RULES)")
        elif not any((lic / n).is_file() for n in notices):
            problems.append(f"{rel}: licenses/{notices[0]} is missing")
    return problems


def add(stage: Path, backend: str) -> list[str]:
    (stage / "licenses").mkdir(exist_ok=True)
    done = []
    for name in BACKEND_NOTICES.get(backend, ()):
        shutil.copyfile(NOTICES / name, stage / "licenses" / name)
        done.append(name)
    return done


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) >= 2 and a[0] == "add":
        backend = a[a.index("--backend") + 1] if "--backend" in a else "cuda"
        for n in add(Path(a[1]), backend):
            print("licenses/" + n)
        return 0
    if len(a) == 2 and a[0] == "check":
        problems = missing(Path(a[1]))
        for p in problems:
            print(f"{a[1]}: {p}")
        print(f"{a[1]}: {'notices missing' if problems else 'notices ok'} ({len(bundled_libraries(Path(a[1])))} bundled libraries)")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
