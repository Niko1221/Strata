#!/usr/bin/env python3
"""Make a local, unpublished engine package for the component folder (strata_control/engine_component.py).

    python packaging/package_engine.py --src <folder with strata[.exe] and its libraries> --backend cuda \
        --version 0.1.45 --out <components>/engine --arch sm_86 --arch compute_89 \
        --min-driver nvidia=580.65 [--build-id <id>] [--platform linux-x86_64] [--tree] [--include GLOB ...]

    python packaging/package_engine.py --verify <components>/engine/<package folder>     # full hash check, exit 0 / 1

The result is one folder `<out>/<version>-<platform>-<backend>/` holding the engine binary, the libraries it loads,
BUILD.json when the source has one, and `engine-component.json` (schema 2: every file's SHA-256 and size, the arch
list, the oldest driver, the engine build id, and an empty `signature` for S6). It is the thing Control resolves,
checks and starts; it is not signed, not published, and nothing here uploads it. Signing is stream S6
(`engine_component.register_signature_verifier`); `--sign-with` is deliberately absent until then.

Files taken from --src, by default: the entrypoint, every `*.dll` / `*.so` / `*.so.*` / `*.dylib` / `*.metallib`
beside it, `BUILD.json`, `LICENSE*`, the picture reader `strata-vision[.exe]` when the build has one (without it the
engine answers text only: setup.py Control mode keeps the person's picture choice only when it is there). `--include GLOB` (repeatable, relative to --src, `**` allowed) adds more, for
example `strata-vision.exe`, `strata-device.exe` or `rocm/**`. `--tree` takes every regular file under --src (the HIP
package ships a `rocm/` tree of kernels). Symlinks are never followed or copied.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "terminal"          # the Terminal's source tree: the same layout as the archive
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))

import binary_deps  # noqa: E402
import hip_runtime_check  # noqa: E402
import lib_notices  # noqa: E402
import elf_check  # noqa: E402
from strata_control import engine_component as ec, shape_engine  # noqa: E402
from strata_control.components import BACKEND_MATRIX, host_platform  # noqa: E402




def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wanted(path: Path) -> bool:
    name = path.name.lower()
    return (name.endswith((".dll", ".so", ".dylib", ".metallib")) or ".so." in name or name == "build.json"
            or name.startswith("license") or name in ("strata-vision", "strata-vision.exe", "strata-vision-hip", "strata-vision-hip.exe"))   # the picture readers (CPU, AMD GPU) beside the engine


READER_NAMES = ("strata-vision", "strata-vision.exe")


def _arch_numbers(value) -> set[int]:
    """The CUDA architectures in a BUILD.json `archs` / `vision_archs` value ("60;61;70", [60, "sm_61", "70-real"], ...), as numbers."""
    if isinstance(value, str):
        value = re.split(r"[;,\s]+", value)
    found: set[int] = set()
    for item in value or []:
        m = re.fullmatch(r"(?:sm_|compute_)?(\d+)(?:a|f)?(?:-real|-virtual)?", str(item).strip().lower())
        if m:
            found.add(int(m.group(1)))
    return found


def check_picture_reader(src: Path, backend: str, target: str, archs: tuple[str, ...], *, variant: str = "",
                         allow_stale: bool = False, allow_none: bool = False) -> list[str]:
    """The picture reader of a package must run on every card and Mac the package does (tools tests: I1, I2, #3669, #3697).

    * CUDA package with a reader: BUILD.json (beside the engine) must list `vision_archs`, and every `sm_NN` the package carries
      code for must be there. A reader reused from an older build (the Windows zips' strata-vision.exe, unchanged since 0.1.44, had no
      sm_60) stops with "device kernel image is invalid" on a Pascal card while the engine runs. Refused, unless allow_stale.
    * macOS package without a reader: refused (a Mac with this package cannot read a picture), unless allow_none.
    * CUDA package without a reader: allowed (text-only), reported in the returned notes so the build log says it.
    Returns notes to print."""
    reader = next((n for n in READER_NAMES if (src / n).is_file()), None)
    notes: list[str] = []
    if target.startswith("macos"):
        if reader is None and not allow_none:
            raise SystemExit("refusing to package the macOS engine without its picture reader: a Mac with this package could not read "
                             "a picture (#3697). Build it with packaging/build_vision_mac.sh and copy strata-vision beside strata "
                             "(or give --no-picture-reader to ship a text-only package on purpose).")
        if reader is None:
            notes.append("no picture reader in this macOS package: pictures are off for it")
        return notes
    if backend != "cuda":
        return notes
    if reader is None:
        notes.append("no picture reader in this CUDA package: the engine answers text only (the app says pictures need the reader)")
        return notes
    needed = {n for n in _arch_numbers([a for a in archs if str(a).lower().startswith("sm_")])}
    have: set[int] = set()
    build_json = src / "BUILD.json"
    try:
        have = _arch_numbers(json.loads(build_json.read_text(encoding="utf-8-sig")).get("vision_archs"))
    except (OSError, ValueError, AttributeError):
        pass
    missing = sorted(needed - have)
    if missing and not allow_stale:
        what = ("BUILD.json has no vision_archs: the reader's build is not recorded" if not have
                else "the reader has no code for " + ", ".join(f"sm_{n}" for n in missing))
        raise SystemExit(f"refusing to package the {variant or backend} engine with this picture reader: {what}. A reader reused from an "
                         "older build stops with 'device kernel image is invalid' on a card it was not built for (#3669). Build it for the "
                         "package's architectures (packaging/build_vision_windows.bat, packaging/build_cuda_linux.sh) and record them as "
                         "vision_archs in BUILD.json (or give --allow-stale-vision).")
    if missing:
        notes.append("picture reader NOT built for " + ", ".join(f"sm_{n}" for n in missing) + " (allowed by --allow-stale-vision)")
    return notes


def stamp_vision_archs(stage: Path, archs: str) -> None:
    """Record the architectures the picture reader in `stage` was built for as BUILD.json `vision_archs` (the build recipes for Windows
    call this after building strata-vision.exe; check_picture_reader compares it with the package's archs)."""
    path = stage / "BUILD.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    data["vision_archs"] = ";".join(str(n) for n in sorted(_arch_numbers(archs)))
    path.write_text(json.dumps(data, indent=1) + chr(10), encoding="utf-8")


def git_build_id(repo: Path = ROOT) -> str:
    """The source commit of the engine build, `-dirty` when the tree had changes. `unknown` outside a checkout."""
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (head + ("-dirty" if dirty else "")) if head else "unknown"


def select(src: Path, entrypoint: str, *, tree: bool, include: list[str]) -> list[str]:
    """Relative POSIX paths to package, entrypoint first, the rest sorted."""
    chosen: set[str] = set()
    for path in sorted(src.rglob("*") if (tree or include) else src.iterdir()):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(src).as_posix()
        if rel == ec.MANIFEST:
            continue
        top_level = "/" not in rel
        if tree or (top_level and wanted(path)) or any(fnmatch.fnmatch(rel, pattern) for pattern in include):
            chosen.add(rel)
    for path in sorted((src / "tuning").glob("*.txt")) if (src / "tuning").is_dir() else []:
        if path.is_file() and not path.is_symlink():      # the hipBLASLt tuning tables of an AMD package (strata_control/hipblaslt_tuning.py)
            chosen.add(path.relative_to(src).as_posix())
    chosen.discard(entrypoint)
    return [entrypoint] + sorted(chosen)


#: the capability word of the engine package whose `strata` runs the Qwen4-35B-A3B .strata tiers on the main route (the Control's default route rule needs it: terminal/strata_control/qwen4_family.py)
MAIN_ROUTE_FEATURE = "strata_on_main"
Q4_LITE_SHAPE = "q4_lite"
MAIN_ROUTE_BACKENDS = ("cuda", "hip", "sycl")
#: the capability word of a CUDA q4_lite package whose main route keeps the experts without a cache slot in a page-locked RAM tier (engine 0.1.80+, oneeng-0232): the Control moves an
#: installed v2 .strata file to the main route only when the engine declares it (qwen4_family.MAIN_ROUTE_FOR_LEGACY_BACKENDS)
Q4S_TIER_FEATURE = "strata_q4s_tier"
Q4S_TIER_BACKENDS = ("cuda",)
#: the capability word of a CUDA q4_lite package whose `strata` takes --spec-long-ctx N (oneeng-0232): the Control's main route then runs --spec 3 --spec-long-ctx 3072 (qwen4_family.MAIN_SPEC_DEEP)
SPEC_LONG_FEATURE = "strata_spec_long_ctx"
SPEC_LONG_BACKENDS = ("cuda",)
#: THE PACKAGING SWITCH of the one-engine decision (owner, 2026-12-14, release 0.2.32; AMD 2026-12-16, release 0.2.34): the backends whose q4_lite packages may carry the program `strata-q4-lite`: NONE.
#: Every package holds `strata` alone and every Qwen4 .strata tier runs on it (qwen4_family.Q4LITE_BACKENDS / PACKAGE_PROGRAMS); build() refuses a q4_lite package that contains it, and no build script builds it
#: (0.2.32 dropped it from cuda, sycl and metal; 0.2.33 still packed it for hip).  terminal/tools/test_qwen4_offered_builds.py pins the three tables to each other.
Q4LITE_PROGRAM = "strata-q4-lite"
Q4LITE_PACKAGE_BACKENDS: tuple = ()


#: the capability word of a q4_lite SYCL package that carries the picture reader `strata-vision`: its main `strata` route reads pictures (qwen4_family.ENGINE_CAPABILITY_FLAGS["main_pictures"]).  A package without the reader
#: (0.1.79, 0.1.80) declares no such word, and the Control keeps Read pictures on strata-q4-lite there.
MAIN_PICTURES_FEATURE = "strata_vision"
MAIN_PICTURES_BACKENDS = ("sycl",)


def capability_words(shape: str, backend: str, features: list[str] | None = None, has_reader: bool = False) -> list[str]:
    """The manifest's `features` words: the ones the caller names, plus `strata_on_main` for every q4_lite shape package on cuda / hip / sycl (the SYCL `port` variant too: its `strata` is the same q4_lite
    geometry engine, with the Q4S expert route compiled in, and the Control's default main route on Intel needs the word; the port's own word `strata_tiers` is added by build_sycl_port_*)."""
    words = list(features or [])
    if shape == Q4_LITE_SHAPE and backend in MAIN_ROUTE_BACKENDS and MAIN_ROUTE_FEATURE not in words:
        words.append(MAIN_ROUTE_FEATURE)               # the q4_lite package's `strata` runs the Qwen4 .strata tiers on the main route (Q4S): the Control reads this word (qwen4_family.ENGINE_CAPABILITY_FLAGS["strata_on_main"])
    if shape == Q4_LITE_SHAPE and backend in Q4S_TIER_BACKENDS and Q4S_TIER_FEATURE not in words:
        words.append(Q4S_TIER_FEATURE)                 # its strata has the page-locked tier (generate.cpp, Q4sExpertSource::pin_tier)
    if shape == Q4_LITE_SHAPE and backend in SPEC_LONG_BACKENDS and SPEC_LONG_FEATURE not in words:
        words.append(SPEC_LONG_FEATURE)                # its strata takes --spec-long-ctx (generate.cpp)
    if has_reader and shape == Q4_LITE_SHAPE and backend in MAIN_PICTURES_BACKENDS and MAIN_PICTURES_FEATURE not in words:
        words.append(MAIN_PICTURES_FEATURE)            # the package holds strata-vision: the main route reads pictures with it (CUDA / HIP packages need no word: the table says it)
    return sorted(set(words))


def build(src: Path, backend: str, version: str, target: str, out: Path, *, entry: str | None = None,
          archs: tuple[str, ...] = (), min_driver: dict | None = None, build_id: str | None = None,
          min_runtime: str | None = None, notes: str = "", tree: bool = False, include: list[str] | None = None,
          variant: str = "", search: list[Path] | None = None, allow_libs: list[str] | None = None,
          check_reader: bool = False, allow_stale_vision: bool = False, allow_no_reader: bool = False,
          shape: str = "", features: list[str] | None = None) -> Path:
    if shape:
        if not shape_engine.valid(shape):
            raise SystemExit(f"--shape {shape!r} is not a model shape name (the compiled geometry's name, like q4_lite: lower case, digits and _)")
    if backend not in BACKEND_MATRIX:
        raise SystemExit(f"unknown backend {backend!r}")
    if backend != "cpu" and not archs:
        raise SystemExit(f"a {backend} package needs at least one --arch (sm_86, gfx1201, ...)")
    if backend == "cuda" and variant == "cuda12" and shape != shape_engine.LING32_SHAPE and not any(a in ("sm_60", "sm_61", "sm_70") for a in archs):
        # #3503: the cuda12 package is what the feed and docs/DOCKER.md offer to GTX 10 / P100 / V100; one built for
        # sm_75 and up starts a restart loop on those cards ("this PC's GPU is sm_60")
        # (not for the Ling-3.2-Air engine: it is built for Turing (sm_75) and newer, so its CUDA 12 package has no Pascal / Volta card to restart-loop on)
        raise SystemExit("refusing to package the cuda12 engine without sm_60, sm_61 or sm_70: it is the Pascal and Volta build "
                         "(CUDA 12.9, -DSTRATA_EXPERIMENTAL_SM60=ON, --arch sm_60 --arch sm_61 --arch sm_70 ...; see packaging/build_cuda_linux.sh)")
    if backend == "hip" and shape not in shape_engine.CUSTOM_SHAPES:         # custom shape runners (Hy4-Flash, Inkling-2-Mini) carry their own kernels (no hipBLASLt)
        from strata_control import hipblaslt_tuning
        problems = hipblaslt_tuning.check_stage(src, archs)
        if problems:
            raise SystemExit("refusing to package the AMD engine:\n  " + "\n  ".join(problems))
    entrypoint = entry or (shape_engine.exe_name(shape, target=target) if shape in shape_engine.CUSTOM_SHAPES else ("strata.exe" if target.startswith("windows") else "strata"))
    if not (src / entrypoint).is_file():
        raise SystemExit(f"{src / entrypoint} does not exist")
    if check_reader and shape not in shape_engine.CUSTOM_SHAPES:   # custom shape runners (Hy4-Flash, Inkling-2-Mini) read pictures inside their runner (no strata-vision)
        for note in check_picture_reader(src, backend, target, archs, variant=variant, allow_stale=allow_stale_vision,
                                         allow_none=allow_no_reader):
            print("note: " + note)
    folder = out / (f"{version}-{target}-{backend}" + (f"-{variant}" if variant else ""))
    if folder.exists():
        raise SystemExit(f"{folder} already exists; remove it first (packages are immutable)")
    staging = out / f".{folder.name}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        files = []
        chosen = select(src, entrypoint, tree=tree, include=include or [])
        if shape == Q4_LITE_SHAPE and backend not in Q4LITE_PACKAGE_BACKENDS and any(Path(rel).name.lower() in (Q4LITE_PROGRAM, Q4LITE_PROGRAM + ".exe") for rel in chosen):
            raise SystemExit(f"refusing to package {Q4LITE_PROGRAM} in a {backend} {shape} package: one engine (owner decision 2026-12-14, AMD 2026-12-16), no package carries it "
                             f"({', '.join(Q4LITE_PACKAGE_BACKENDS) or 'none'}); every Qwen4 .strata tier runs on `strata`")
        for rel in chosen:
            destination = staging / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, destination)
            files.append({"path": rel, "sha256": sha256(destination), "bytes": destination.stat().st_size})
        files += _bundle_missing_libraries(staging, target, [f["path"] for f in files], search or [], allow_libs or [])
        files += _vc_runtime_notice(staging, target, files)
        files += lib_notices.ensure(staging, files, entrypoint, backend)       # every bundled library has its licence text in licenses/ (or the packaging stops); the static-code notice goes in every package
        if target.startswith("linux"):                                  # every ELF looks for its libraries beside itself (), never in a folder of the build machine
            bad = _build_machine_runpaths(staging, files)
            if bad:
                raise SystemExit("refusing to package: a program or library looks for libraries in a folder of the build machine (RUNPATH / RPATH), so a PC without them would not start it:\n  "
                                 + "\n  ".join(bad) + "\nBuild with -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' (see tools/packaging/elf_check.py).")
            if backend == "hip":
                bad_hip = hip_runtime_check.check_folder(staging)
                if bad_hip:
                    raise SystemExit("refusing to package Linux HIP engine with known-broken ROCm runtime (#12253/#12266/#12273/#12278):\n  "
                                     + "\n  ".join(bad_hip))
        # #10934: RDNA2 (gfx103x / rx6000 / rdna2) Inkling HIP archives must bundle rocBLAS so
        # +2.97x RDNA2 FP16-out prompt GEMMs activate automatically with zero user setup.
        if shape == "inkling2" and backend == "hip" and (
            variant in ("rx6000", "rdna2")
            or any(str(a).lower().startswith("gfx103") for a in archs)
        ):
            rel_paths = [f["path"].lower() for f in files]
            if target.startswith("linux"):
                has_rocblas = any(Path(p).name.startswith("librocblas.so") for p in rel_paths)
                if not has_rocblas:
                    raise SystemExit(
                        "refusing to package Linux RDNA2 Inkling HIP engine without librocblas.so.5 "
                        "(required for #10934 RDNA2 prompt GEMMs; bundle verified ROCm 7.14.1 librocblas.so.5 + rocblas/library)"
                    )
            elif target.startswith("windows"):
                has_dll = any(Path(p).name == "rocblas.dll" for p in rel_paths)
                has_lib = any("rocblas/library/" in p for p in rel_paths)
                if not (has_dll and has_lib):
                    raise SystemExit(
                        "refusing to package Windows RDNA2 Inkling HIP engine without rocblas.dll and rocblas/library "
                        "(required for #10934 RDNA2 prompt GEMMs)"
                    )
        if target.startswith("macos"):
            _refuse_too_new_for_mac(staging)
        component_id = shape_engine.component_id(shape) if shape else ec.COMPONENT_ID     # the engine of a model shape is its own component (strata_control/shape_engine.py)
        manifest = {"schema_version": ec.SCHEMA_VERSION, "id": component_id, "name": component_id,
                    "version": version, "platform": target, "backend": backend, "archs": list(archs),
                    "min_driver": dict(min_driver or {}), "build_id": build_id or git_build_id(),
                    "entrypoint": entrypoint, "files": files, "signature": None}
        if shape:
            manifest["shape"] = shape
        words = capability_words(shape, backend, features, has_reader=any(f["path"] in READER_NAMES for f in files))
        if words:
            manifest["features"] = words
        if variant:
            manifest["variant"] = variant
        if min_runtime:
            manifest["min_runtime"] = min_runtime
        if notes:
            manifest["notes"] = notes
        (staging / ec.MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        if os.name != "nt":
            for exe_name in (entrypoint, "strata-vision", "strata-vision-hip", *shape_engine.extra_programs(shape)):      # the programs setup starts (a shape's second program too): executable in the tar
                if (staging / exe_name).is_file():
                    (staging / exe_name).chmod(0o755)
        ec.verify(ec.read_manifest(staging, component_id), full=True)
        staging.rename(folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return folder


def _default_search(target: str) -> list[Path]:
    """Where a Windows build finds the redistributable DLLs its engine imports: the CUDA/HIP/ROCm toolkits (incl. ROCm LLVM libomp140.x86_64.dll) and PATH."""
    if not target.startswith("windows"):
        return []
    found: list[Path] = []
    for var in ("CUDA_PATH", "HIP_PATH", "ROCM_PATH"):
        root = os.environ.get(var)
        if root:
            found += [Path(root) / "bin" / "x64", Path(root) / "bin", Path(root) / "lib" / "llvm" / "bin"]
    found += [Path(x) for x in os.environ.get("PATH", "").split(os.pathsep) if x]
    return [d for d in found if d.is_dir()]


def _bundle_missing_libraries(staging: Path, target: str, rels: list[str], search: list[Path], allow: list[str]) -> list[dict]:
    """Every library the package's binaries import must be in the package, or belong to the OS or the GPU driver
    (binary_deps.py). Windows builds copy a missing one from the search folders (the CUDA toolkit's bin/x64, PATH): the packager
    runs on a PC that has the toolkit, the person's PC does not. Anything still missing refuses the package."""
    added: list[dict] = []
    roots = search or _default_search(target)
    for _ in range(8):                                   # a copied DLL can import more DLLs
        missing = [(f, n) for f, n in binary_deps.uncovered(staging) if n.lower() not in {a.lower() for a in allow}]
        if not missing:
            return added
        progressed = False
        for _file, name in sorted(set(missing), key=lambda x: x[1].lower()):
            if not target.startswith("windows"):
                continue
            hit = next((d / name for d in roots if (d / name).is_file()), None)
            if hit is None:
                hit = next((c for d in roots for c in d.glob("*") if c.name.lower() == name.lower() and c.is_file()), None)
            if hit is None or (staging / hit.name).exists():
                continue
            shutil.copy2(hit, staging / hit.name)
            added.append({"path": hit.name, "sha256": sha256(staging / hit.name), "bytes": (staging / hit.name).stat().st_size})
            progressed = True
            print(f"bundled {hit.name} (imported by the engine; from {hit.parent})")
        if not progressed:
            break
    left = [(f, n) for f, n in binary_deps.uncovered(staging) if n.lower() not in {a.lower() for a in allow}]
    if left:
        lines = "\n".join(f"  {f} needs {n}" for f, n in sorted(set(left)))
        raise SystemExit("refusing to package: these libraries are neither bundled nor part of the OS or the GPU driver, so a clean PC could not "
                         f"start the engine (0xC0000135 / 'library not found'):\n{lines}\nGive --search <folder holding them> or fix the build.")
    return added


VC_RUNTIME_DLLS = ("vcomp140*.dll", "vcruntime140*.dll", "msvcp140*.dll", "concrt140*.dll", "vcamp140*.dll", "vccorlib140*.dll")


def _build_machine_runpaths(staging: Path, files: list[dict]) -> list[str]:
    """One line per RUNPATH / RPATH entry of an ELF file of the package that is not $ORIGIN based (tools/packaging/elf_check.py)."""
    out = []
    for f in files:
        if f["bytes"] < 64:
            continue
        try:
            data = (staging / f["path"]).read_bytes()
        except OSError:
            continue
        if elf_check.is_elf(data):
            out += [f"{f['path']}: {entry}" for entry in elf_check.bad_entries(data)]
            if not elf_check.dynstr_mapped(data):
                out.append(f"{f['path']}: .dynstr (DT_STRTAB) is not covered by any PT_LOAD segment (strip before patchelf, #7663)")
    return out


def _vc_runtime_notice(staging: Path, target: str, files: list[dict]) -> list[dict]:
    """A Windows package that carries the Microsoft Visual C++ runtime DLLs (VCOMP140.DLL for the Inkling-2 runner, VCRUNTIME140, MSVCP140 ...)
    gets licenses/microsoft-vc-runtime.txt naming the ones it holds, whichever way they got in (copied by the search above or staged with the
    engine).  Returns the manifest entry, or nothing for another platform or a package without them."""
    if not target.startswith("windows"):
        return []
    held = sorted(f["path"] for f in files if "/" not in f["path"] and any(fnmatch.fnmatch(f["path"].lower(), p) for p in VC_RUNTIME_DLLS))
    if not held:
        return []
    source = Path(__file__).resolve().parent / "notices" / "microsoft-vc-runtime.txt"
    if not source.is_file():
        raise SystemExit(f"refusing to package: {', '.join(held)} are bundled but {source} (their notice) does not exist")
    rel = "licenses/microsoft-vc-runtime.txt"
    if any(f["path"] == rel for f in files):
        return []
    dest = staging / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(source.read_text(encoding="utf-8") + "".join(f"  {name}\n" for name in held), encoding="utf-8")
    return [{"path": rel, "sha256": sha256(dest), "bytes": dest.stat().st_size}]


def _refuse_too_new_for_mac(folder: Path) -> None:
    bad = binary_deps.too_new_for_mac(folder)
    if bad:
        floor = ".".join(map(str, binary_deps.MAC_MIN_OS))
        raise SystemExit(f"refusing to package: these programs need a newer macOS than {floor}, the oldest the app supports, so they stop "
                         "before they start on it (#4634): " + ", ".join(f"{rel} (macOS {v})" for rel, v in bad)
                         + f". Build with -DCMAKE_OSX_DEPLOYMENT_TARGET={floor}.")


def package_sha256(folder: Path) -> str:
    """One digest for the whole package: SHA-256 of the manifest file (it holds every file's hash)."""
    return sha256(folder / ec.MANIFEST)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", type=Path, metavar="FOLDER", help="hash-check an existing package and exit")
    ap.add_argument("--src", type=Path)
    ap.add_argument("--backend", choices=sorted(BACKEND_MATRIX))
    ap.add_argument("--version")
    ap.add_argument("--platform", default=None, help="default: this machine")
    ap.add_argument("--out", type=Path, help="the component folder's engine/ directory")
    ap.add_argument("--entrypoint", default=None)
    ap.add_argument("--arch", "--cuda-arch", dest="arch", action="append", default=[],
                    help="sm_86 (code for that card), compute_89 (PTX), gfx1201, ...; repeat for several")
    ap.add_argument("--min-driver", action="append", default=[], metavar="VENDOR=VERSION",
                    help="the oldest driver, e.g. nvidia=580.65; repeat for several vendors")
    ap.add_argument("--variant", default="", help="tag when one backend has several builds (cuda13, cuda12); goes in the folder name")
    ap.add_argument("--build-id", default=None, help="default: the source commit of this checkout")
    ap.add_argument("--min-runtime", default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--tree", action="store_true", help="every regular file under --src, recursively")
    ap.add_argument("--search", action="append", default=[], type=Path, metavar="DIR",
                    help="folder to copy a missing imported DLL from (default on Windows: CUDA_PATH/bin/x64, HIP_PATH/bin, PATH)")
    ap.add_argument("--allow-lib", action="append", default=[], metavar="NAME",
                    help="an imported library that really is provided by the target system (rare; named so the check passes)")
    ap.add_argument("--shape", default="", metavar="GEOMETRY",
                    help="package the engine of a model shape (the name the engine was compiled for, -DSTRATA_GEOMETRY=q4_lite): its own component strata-q4-lite, installed "
                         "next to the Strata engine and never in place of it (strata_control/shape_engine.py)")
    ap.add_argument("--feature", action="append", default=[], metavar="WORD", help="a capability word for the manifest's features list (repeatable); a q4_lite shape package on cuda / hip / sycl always names strata_on_main")
    ap.add_argument("--include", action="append", default=[], metavar="GLOB", help="more files, relative to --src")
    ap.add_argument("--stamp-vision", type=Path, metavar="STAGE", help="write --vision-archs into STAGE/BUILD.json and exit")
    ap.add_argument("--vision-archs", default="", help="with --stamp-vision: the architectures the reader was built for, e.g. '60;61;70;75;80;86;89'")
    ap.add_argument("--allow-stale-vision", action="store_true",
                    help="package a CUDA picture reader whose BUILD.json vision_archs do not cover the package's archs (it will fail on those cards)")
    ap.add_argument("--no-picture-reader", action="store_true", help="ship a macOS package without strata-vision on purpose (pictures stay off)")
    ap.add_argument("--hip-probe", action="store_true",
                    help="with --verify on a Linux HIP package: execute isolated env -i hsa_init() + hipGetDeviceCount() probe")
    ap.add_argument("--require-gpu", action="store_true",
                    help="with --verify --hip-probe: fail if /dev/kfd is absent or hipGetDeviceCount() < 1")
    a = ap.parse_args(argv)
    if a.verify:
        try:
            component = ec.read_manifest_any(a.verify)
            ec.verify(component, full=True)
        except ec.ComponentProblem as exc:
            print(f"{a.verify}: REFUSED: {exc}")
            return 1
        if component.platform.startswith("macos"):
            try:
                _refuse_too_new_for_mac(a.verify)
            except SystemExit as exc:
                print(f"{a.verify}: REFUSED: {exc}")
                return 1
        bad = binary_deps.uncovered(a.verify)
        if bad:
            for rel, name in bad:
                print(f"{a.verify}: REFUSED: {rel} needs {name}, which is neither bundled nor an OS / GPU driver library")
            return 1
        if component.platform.startswith("linux") and component.backend == "hip":
            bad_hip = hip_runtime_check.check_folder(a.verify)
            if bad_hip:
                for line in bad_hip:
                    print(f"{a.verify}: REFUSED: {line}")
                return 1
            if a.hip_probe:
                probe_bad, probe_info = hip_runtime_check.probe_folder(a.verify, require_gpu=a.require_gpu)
                if probe_bad:
                    for line in probe_bad:
                        print(f"{a.verify}: REFUSED: {line}")
                    return 1
                if probe_info.get("ok"):
                    print(f"{a.verify}: HIP probe ok (hsa_init=0, hip_devices={probe_info.get('device_count')}, rocr={probe_info.get('rocr_build_id', 'unknown')})")
                elif probe_info.get("skipped_no_kfd"):
                    print(f"{a.verify}: HIP probe skipped (/dev/kfd absent)")
        print(f"{a.verify}: ok ({len(component.files)} files, manifest sha256 {package_sha256(a.verify)})")
        return 0
    if a.stamp_vision:
        if not _arch_numbers(a.vision_archs):
            ap.error("--stamp-vision needs --vision-archs, for example '60;61;70;75;80;86;89'")
        stamp_vision_archs(a.stamp_vision, a.vision_archs)
        print(f"{a.stamp_vision / 'BUILD.json'}: vision_archs {a.vision_archs}")
        return 0
    for needed in ("src", "backend", "version", "out"):
        if getattr(a, needed) is None:
            ap.error(f"--{needed} is required")
    drivers = {}
    for item in a.min_driver:
        vendor, _, version = item.partition("=")
        if not vendor or not version:
            ap.error(f"--min-driver {item!r} is not VENDOR=VERSION")
        drivers[vendor] = version
    if a.min_runtime and not re.fullmatch(r"\d+\.\d+\.\d+(\.\d+)?", a.min_runtime):
        ap.error(f"--min-runtime {a.min_runtime!r} is not a Control version like 0.1.81")
    a.out.mkdir(parents=True, exist_ok=True)
    folder = build(a.src, a.backend, a.version, a.platform or host_platform(), a.out, entry=a.entrypoint,
                   archs=tuple(a.arch), min_driver=drivers, build_id=a.build_id, min_runtime=a.min_runtime,
                   notes=a.notes, tree=a.tree, include=a.include, variant=a.variant,
                   search=a.search, allow_libs=a.allow_lib, check_reader=True, allow_stale_vision=a.allow_stale_vision,
                   allow_no_reader=a.no_picture_reader, shape=a.shape, features=a.feature)
    entries = [p for p in folder.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in entries)
    print(f"{folder}  ({total / (1 << 20):.1f} MiB, {len(entries)} files, manifest sha256 {package_sha256(folder)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
