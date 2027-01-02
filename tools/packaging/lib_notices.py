#!/usr/bin/env python3
"""Licence notices for the third-party libraries an engine package bundles (strata-engine, strata-inkling, strata-hy4, strata-ling32: every package package_engine.py makes).

`ensure()` is called by package_engine.py for every package: each bundled shared library (.so, .so.N, .dll, .dylib) must match a rule in RULES, and the notice file the rule names
is copied from tools/packaging/notices/ into the package's licenses/ (when the build did not already put one there, as collect_libs.py does for distribution libraries and the
Intel oneAPI runtime).  A library with no rule, or whose notice source does not exist, stops the packaging: nothing is shipped without its licence text.  Every package also gets
licenses/strata-static-components.txt (third-party code compiled into the engine programs: the Zstandard decoder, stb_image).

    python tools/packaging/lib_notices.py check PACKAGE_OR_STAGE_FOLDER      # exit 1 when a bundled library has no notice in <folder>/licenses/ (an existing package, read only)
"""
from __future__ import annotations

import fnmatch
import hashlib
import sys
from pathlib import Path

NOTICES = Path(__file__).resolve().parent / "notices"
STATIC = "strata-static-components.txt"

#: (file name patterns, lower case) -> notice files; the first is the one copied.  An empty tuple: the library is Strata's own and needs no third-party notice.
RULES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("libstrata_*", "strata_*.dll", "libstrata-*"), ()),
    # ROCm / HIP / LLVM
    (("libamdhip64*", "amdhip64*.dll", "libhiprtc*", "hiprtc*.dll"), ("rocm-hip.txt",)),
    (("libamd_comgr*", "amd_comgr*.dll", "libllvm*", "libclang-cpp*"), ("rocm-comgr-llvm.txt",)),
    (("libhsa-runtime64*", "hsa-runtime64*.dll"), ("rocm-rocr.txt",)),
    (("librocprofiler-register*",), ("rocm-rocprofiler-register.txt",)),
    (("librocm_kpack*", "rocm_kpack*.dll"), ("rocm-kpack.txt",)),
    (("librocm_sysdeps_*",), ("rocm-sysdeps.txt",)),
    (("libhipblas*", "hipblas*.dll", "libhipblaslt*", "librocblas*", "rocblas*.dll", "librocsolver*", "rocsolver*.dll", "libtensilelite*", "origami*.dll", "liborigami*",
      "librocroller*", "libroctx64*"), ("rocm-math-libs.txt",)),
    # The ROCm toolchain's OpenMP runtime is LLVM's, not ROCm's: it needs the LLVM OpenMP notice, not the comgr/LLVM one
    (("libomp*",), ("llvm-openmp.txt",)),
    # NVIDIA
    (("libcudart*", "cudart64_*.dll", "libcublas*", "cublas*.dll", "libnvrtc*", "nvrtc*.dll", "libcufft*", "cufft*.dll"), ("nvidia-cuda-runtime.txt",)),
    # Intel oneAPI
    (("libsycl*", "sycl*.dll", "libur_*", "ur_*.dll", "libumf*", "umf.dll", "libmkl_*", "mkl_*.dll", "libimf*", "libsvml*", "svml*.dll", "libirng*", "libintlc*", "libiomp5*", "libiomp5md.dll",
      "libmmd.dll", "libpi_*"), ("intel-oneapi.txt",)),
    (("libhwloc*",), ("libhwloc.txt",)),
    # Microsoft Visual C++ runtime
    (("vcruntime140*.dll", "msvcp140*.dll", "vcomp140*.dll", "concrt140*.dll", "vcamp140*.dll", "vccorlib140*.dll"), ("microsoft-vc-runtime.txt",)),
    # distribution libraries collect_libs.py bundles
    (("libatomic*",), ("libatomic.txt",)),
    (("libgomp*",), ("libgomp.txt",)),
    (("libz.so*",), ("libz.txt",)),
]
LIB_PATTERNS = ("*.so", "*.so.*", "*.dll", "*.dylib")
#: A program that links the NVIDIA CUDA runtime or cuBLAS STATICALLY (the default of CUDA 13: no cudart DLL / .so is bundled) carries NVIDIA code all the same and needs the NVIDIA
#: notice like a package with the DLL.  Detected two ways: the package is a CUDA one (backend "cuda"), or the engine's own programs hold the CUDA runtime's name ("cudart") - the HIP, SYCL and Metal programs hold none (checked on the 0.2.24 packages: engine and Inkling).
CUDA_MARKERS = (b"cudart",)        # not the driver library names: the SYCL engine holds the string libcuda.so (device library probing) and bundles no NVIDIA code
CUDA_NOTICE = "nvidia-cuda-runtime.txt"
SKIP_SUFFIXES = (".json", ".txt", ".md", ".py", ".sh", ".h", ".hpp", ".co", ".hsaco", ".bc")


def is_library(name: str) -> bool:
    low = Path(name).name.lower()
    return any(fnmatch.fnmatch(low, p) for p in LIB_PATTERNS)


def rule_for(name: str):
    low = Path(name).name.lower()
    for pats, notices in RULES:
        if any(fnmatch.fnmatch(low, p) for p in pats):
            return notices
    return None


#: The Intel oneAPI licence texts a package must carry when it bundles one of the oneAPI runtime libraries (the "intel-oneapi.txt" rule): the toolkit licence, the compiler runtime's licence and
#: third-party notices (DPC++, OpenMP), the Unified Memory Framework's and the Thread Composability Manager's (hwloc).  Checked in unmodified (notices/intel-oneapi/SOURCES.txt names where each
#: set came from): a package never depends on the build machine having them.  The set of the package's platform: Windows (a .dll bundled) or Linux.
INTEL_NOTICE = "intel-oneapi.txt"
INTEL_SETS = {"windows": "intel-oneapi/windows-2026.2", "linux": "intel-oneapi/linux-2026.1"}


def intel_platform(names) -> str:
    """"windows" when one of the library names is a .dll, else "linux"."""
    return "windows" if any(str(n).lower().endswith(".dll") for n in names) else "linux"


def intel_license_files(platform: str) -> list[Path]:
    """The checked-in licence texts of `platform`'s oneAPI set, by name (empty when the folder is missing: the caller refuses)."""
    folder = NOTICES / INTEL_SETS[platform]
    return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def links_cuda(staging: Path, files: list[dict], entrypoint: str = "") -> bool:
    """True when one of the engine's own programs (the entrypoint and the other `strata*` files) holds a CUDA marker string: it links the CUDA runtime, statically or not."""
    for f in files:
        name = Path(f["path"]).name
        low = name.lower()
        if low.endswith(SKIP_SUFFIXES) or "/" in f["path"] and not f["path"].startswith("bin/"):
            continue
        if name != entrypoint and not low.startswith(("strata", "libstrata")):
            continue
        try:
            data = (staging / f["path"]).read_bytes()
        except OSError:
            continue
        if any(m in data for m in CUDA_MARKERS):
            return True
    return False


def ensure(staging: Path, files: list[dict], entrypoint: str = "", backend: str = "") -> list[dict]:
    """Check every bundled library of `files` (manifest entries: path, sha256, bytes) against RULES and copy the notice files the package does not hold yet into
    staging/licenses/ (the NVIDIA notice also for a CUDA package without a CUDA DLL: `backend`, or a CUDA marker in the engine's own programs).  Returns the manifest entries of the files it added; raises SystemExit (refuse to package) when a library has no rule or its notice is missing."""
    held = {f["path"] for f in files}
    added: list[dict] = []
    refuse: list[str] = []
    intel_libs: list[str] = []

    def put(name: str) -> None:
        rel = f"licenses/{name}"
        if rel in held:
            return
        src = NOTICES / name
        if not src.is_file():
            refuse.append(f"{name} (the notice text) is missing from tools/packaging/notices/")
            return
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        held.add(rel)
        added.append({"path": rel, "sha256": _sha256(dest), "bytes": dest.stat().st_size})

    for f in sorted(files, key=lambda x: x["path"]):
        rel = f["path"]
        if Path(rel).name == entrypoint or not is_library(rel):
            continue
        notices = rule_for(rel)
        if notices is None:
            refuse.append(f"{rel}: no licence notice is defined for this library (add a rule to tools/packaging/lib_notices.py and the text to tools/packaging/notices/)")
        elif notices and not any(f"licenses/{n}" in held for n in notices):
            put(notices[0])
        if notices and INTEL_NOTICE in notices:
            intel_libs.append(rel)
    if intel_libs:                                                                   # an oneAPI runtime library is bundled: the licence texts of its set are required
        plat = intel_platform(intel_libs)
        texts = intel_license_files(plat)
        if not texts:
            refuse.append(f"tools/packaging/notices/{INTEL_SETS[plat]}/ has no Intel oneAPI licence texts (see notices/intel-oneapi/SOURCES.txt)")
        for src in texts:
            rel = f"licenses/{src.name}"
            if rel in held:
                continue
            dest = staging / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
            held.add(rel)
            added.append({"path": rel, "sha256": _sha256(dest), "bytes": dest.stat().st_size})
    if backend == "cuda" or links_cuda(staging, files, entrypoint):                  # static CUDA linking: the NVIDIA notice belongs in the package like for a bundled DLL
        put(CUDA_NOTICE)
    put(STATIC)
    if refuse:
        raise SystemExit("refusing to package: a bundled library has no licence notice:\n  " + "\n  ".join(refuse))
    return added


def missing(folder: Path, entrypoint: str = "") -> list[str]:
    """For an existing package or staging folder (read only): one line per bundled library whose notice file is not in <folder>/licenses/, or that no rule knows."""
    lic = folder / "licenses"
    problems = []
    intel_libs: list[str] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.name == entrypoint or not is_library(p.name):
            continue
        rel = str(p.relative_to(folder)).replace("\\", "/")
        notices = rule_for(rel)
        if notices is None:
            problems.append(f"{rel}: no licence notice is defined for this library")
        elif notices and not any((lic / n).is_file() for n in notices):
            problems.append(f"{rel}: licenses/{notices[0]} is missing")
        if notices and INTEL_NOTICE in notices:
            intel_libs.append(rel)
    if intel_libs:                                                                   # a bundled oneAPI runtime library: every licence text of the platform's set must be there too
        for src in intel_license_files(intel_platform(intel_libs)) or [Path("(no checked-in set)")]:
            if not (lic / src.name).is_file() or (lic / src.name).stat().st_size == 0:
                problems.append(f"licenses/{src.name} (an Intel oneAPI licence text, required with a bundled oneAPI library) is missing")
    return problems


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 2 and a[0] == "check":
        problems = missing(Path(a[1]))
        for p in problems:
            print(f"{a[1]}: {p}")
        print(f"{a[1]}: {'notices missing' if problems else 'notices ok'}")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
