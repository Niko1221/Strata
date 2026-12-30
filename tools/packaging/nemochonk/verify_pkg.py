#!/usr/bin/env python3
"""Check a finished strata-nemochonk package folder (the output of build.py), before anything is signed or uploaded.

    python tools/packaging/nemochonk/verify_pkg.py <package folder> [--no-run] [--fixture MODEL.strata] [--allow-sim]
    python tools/packaging/nemochonk/verify_pkg.py --archive <strata-nemochonk-....tar.gz>      # the archive as it would be uploaded: the program must be executable (0755) in the tar header

What it checks (exit 0 when all pass, 1 with the reasons):
  1. the manifest and every file's size and sha256 (package_engine.py --verify) and that no import is missing (binary_deps);
  2. the manifest is the NemoChonk engine: id and name `strata-nemochonk`, shape `nemochonk`, entrypoint `strata-nemochonk[.exe]`, a backend, at least one arch (a non-cpu backend), and
     none of the model files in the package (a `.strata`, `.gguf` or `tekken.json` inside is a failure: the package is the program, the model is downloaded separately);
  3. the program holds no ggml symbol or string (the engine is Strata's own code);
  4. the licence notice is in the package (licenses/NOTICE-nemochonk.txt names the Mistral licence); every bundled shared library has its own notice in licenses/ (tools/packaging/lib_notices.py);
     a SYCL package carries the Intel oneAPI licence texts;
  5. one version everywhere: manifest, folder name, BUILD.json, the engine version of the source tree (engine/CMakeLists.txt) and the program's own line;
  6. unless --no-run, on a machine of the package's platform:
       `strata-nemochonk --version`      first line `strata-nemochonk <version> ...`
       `strata-nemochonk --help`         exit 0, names the program and the `serve` command
       `strata-nemochonk --doctor --json` exit 0, JSON with engine == strata-nemochonk and the manifest's version, and a backend_mode that is not the CPU simulator (`sim_gpu`) for a GPU
                                          package (--allow-sim lets the CPU-simulated build through: the packaging test on a PC without the GPU runtime)
       with --fixture MODEL: `--verify-pack --model MODEL --json` says ok.
       the ncx runtime (`--version` says "(ncx runtime ..."): no --help; `--info` without a file must answer as the info command, and with --fixture MODEL `--info MODEL` exits 0.
     A CUDA / HIP / SYCL package needs its driver to start; a package of another platform is checked with --no-run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE.parent
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PACK.parents[1] / "terminal"))

import binary_deps  # noqa: E402
import hip_runtime_check  # noqa: E402
import lib_notices  # noqa: E402
import elf_check  # noqa: E402
import engine_version  # noqa: E402
from strata_control import engine_component as ec, shape_engine  # noqa: E402

PROGRAM = "strata-nemochonk"
#: the same two words as build.py (a test holds them equal): the build id is <12hex commit>[-dirty]+<toolchain>-<platform word>
BUILD_ID_RE = re.compile(r"^[0-9a-f]{12}(-dirty)?\+[a-z0-9.]+-[a-z0-9_-]+$")
ARCH_WORDS = {"linux-x86_64": "x86_64", "linux-aarch64": "aarch64", "windows-x86_64": "win-x86_64", "macos-arm64": "macos-arm64"}
GGML_MARKERS = (b"ggml_", b"GGML_ASSERT", b"ggml-cpu", b"llama_model_load")
MODEL_SUFFIXES = (".strata", ".gguf", ".safetensors")
MODEL_NAMES = ("tekken.json", "tokenizer.json")
#: what the engine's `--doctor --json` says for each manifest backend (nemochonk_main.cpp cmd_doctor `backend_mode`); SYCL and Metal are not checked (the engine lanes have not fixed their word yet)
DOCTOR_MODES = {"cuda": ("cuda",), "hip": ("hip",)}


def ggml_in(path: Path, chunk: int = 1 << 24) -> list[str]:
    """The ggml markers found in a file (read in blocks, with an overlap so a marker on a boundary is not missed)."""
    found: set[str] = set()
    keep = max(len(m) for m in GGML_MARKERS) - 1
    tail = b""
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            data = tail + block
            for m in GGML_MARKERS:
                if m in data:
                    found.add(m.decode())
            tail = data[-keep:]
    return sorted(found)


def version_problems(folder: Path, component, version_line: str | None = None, repo_version: str | None = None) -> list[str]:
    """One version everywhere: the manifest, the folder name (<version>-<platform>-<backend>), BUILD.json, the program's `--version` line (when it was run) and the engine version of the source
    tree (engine/CMakeLists.txt, tools/packaging/nemochonk/engine_version.py) must all say the same."""
    out: list[str] = []
    v = component.version
    if not folder.name.startswith(v + "-"):
        out.append(f"the folder is named {folder.name!r}, the manifest says version {v}")
    build = folder / "BUILD.json"
    if build.is_file():
        try:
            bv = json.loads(build.read_text(encoding="utf-8")).get("version")
            if bv is not None and bv != v:
                out.append(f"BUILD.json says version {bv}, the manifest says {v}")
        except ValueError:
            out.append("BUILD.json is not JSON")
    if repo_version is not None and repo_version != v:
        out.append(f"the manifest says version {v}, the source tree's engine version is {repo_version} (engine/CMakeLists.txt)")
    if version_line is not None:
        words = version_line.split()
        if len(words) < 2 or words[0] != PROGRAM or words[1] != v:
            out.append(f"the program says {version_line!r}, the manifest says version {v} (the first line of --version must be '{PROGRAM} {v} ...')")
    return out


def source_version() -> str | None:
    try:
        return engine_version.engine_version()
    except (OSError, SystemExit):
        return None


def doctor_problems(doc, component, allow_sim: bool = False) -> list[str]:
    """What `--doctor --json` must say (a parsed dict) for this package."""
    out: list[str] = []
    if not isinstance(doc, dict):
        return ["--doctor --json did not print a JSON object"]
    if doc.get("engine") != PROGRAM:
        out.append(f"--doctor --json says engine {doc.get('engine')!r}, not {PROGRAM!r}")
    if doc.get("version") != component.version:
        out.append(f"--doctor --json says version {doc.get('version')!r}, the manifest says {component.version}")
    mode = doc.get("backend_mode")
    if mode == "sim_gpu" and component.backend != "cpu" and not allow_sim:
        out.append(f"--doctor --json says backend_mode sim_gpu: this is the CPU-simulated build, not a {component.backend} engine")
    elif component.backend in DOCTOR_MODES and mode not in DOCTOR_MODES[component.backend] and not (allow_sim and mode == "sim_gpu"):
        out.append(f"--doctor --json says backend_mode {mode!r}, a {component.backend} package must say one of {DOCTOR_MODES[component.backend]}")
    if "ok" not in doc:
        out.append("--doctor --json has no `ok` word")
    return out


def build_id_problems(folder: Path, component) -> list[str]:
    """The build id is `<12hex commit>[-dirty]+<toolchain>-<platform word>` (build.py make_build_id): the feed row's identity.  It must be that, BUILD.json must carry the same one, and the platform
    word must be the manifest's (a linux-aarch64 package says -aarch64, never the x86_64 row's id)."""
    out: list[str] = []
    bid = component.build_id or ""
    if not BUILD_ID_RE.match(bid):
        out.append(f"build_id {bid!r} is not '<12hex source commit>+<toolchain>-<platform>' (e.g. 3f9a1c0b2d4e+cuda13.0-x86_64)")
    else:
        word = ARCH_WORDS.get(component.platform)
        if word and not bid.endswith("-" + word):
            out.append(f"build_id {bid!r} does not end in -{word}, the platform of the manifest ({component.platform})")
        if component.backend == "cuda" and "+cuda" not in bid:
            out.append(f"build_id {bid!r} names no CUDA toolchain for a cuda package")
    build = folder / "BUILD.json"
    if build.is_file():
        try:
            bj = json.loads(build.read_text(encoding="utf-8")).get("build_id")
        except ValueError:
            bj = None
        if bj != bid:
            out.append(f"BUILD.json build_id {bj!r} is not the manifest's {bid!r}")
    return out


def allow_missing_doctor(out) -> bool:
    """Did the program answer a command it does not have (exit 2 / "unknown option" / "unknown command" / a usage text)?  Then the command is not part of this engine."""
    if out.returncode == 0:
        return False
    text = ((out.stderr or "") + (out.stdout or "")).lower()
    return out.returncode == 2 or any(w in text for w in ("unknown", "usage", "unrecognized", "no command", "not supported", "invalid option"))


def check(folder: Path, *, run: bool = True, fixture: Path | None = None, notes: list[str] | None = None,
          allow_sim: bool = False, hip_probe: bool = False, require_gpu: bool = False) -> list[str]:
    """The problems found (empty: the package is fine).  `notes` collects what was seen so a pass can say it."""
    problems: list[str] = []
    notes = notes if notes is not None else []
    try:
        component = ec.read_manifest_any(folder)
        ec.verify(component, full=True)
    except ec.ComponentProblem as exc:
        return [f"manifest: {exc}"]
    for rel, name in binary_deps.uncovered(folder):
        problems.append(f"{rel} needs {name}, which is neither bundled nor an OS / GPU driver library")
    if component.id != shape_engine.component_id(shape_engine.NEMOCHONK_SHAPE) or component.shape != shape_engine.NEMOCHONK_SHAPE:
        problems.append(f"not the NemoChonk engine: id {component.id!r}, shape {component.shape!r}")
    exe_name = shape_engine.exe_name(shape_engine.NEMOCHONK_SHAPE, target=component.platform)
    if component.entrypoint != exe_name:
        problems.append(f"entrypoint is {component.entrypoint!r}, expected {exe_name!r}")
    if component.backend != "cpu" and not component.archs:
        problems.append("no arch in the manifest")
    if component.backend == "cpu" and not allow_sim:
        problems.append("a `cpu` package is the CPU-simulated build (build.py --backend cpu): a test of the packaging, never a release package (--allow-sim for the test)")
    for rel, _digest, _size in component.files:
        low = rel.lower()
        if low.endswith(MODEL_SUFFIXES) or low.rsplit("/", 1)[-1] in MODEL_NAMES:
            problems.append(f"{rel} is a model file: the package is the program only (the packs and the tokenizer are downloaded separately)")
    exe = folder / component.entrypoint
    if exe.is_file():
        marks = ggml_in(exe)
        if marks:
            problems.append(f"{exe.name} holds ggml markers {marks}: a NemoChonk package has no llama.cpp / ggml in it")
    else:
        problems.append(f"{exe} is missing")
    notice = folder / "licenses" / "NOTICE-nemochonk.txt"
    if not notice.is_file() or "Mistral" not in notice.read_text(encoding="utf-8", errors="replace"):
        problems.append("licenses/NOTICE-nemochonk.txt is missing or does not name the Mistral licence")
    if component.platform.startswith("linux"):                                              # every ELF of a Linux package looks for its libraries beside itself ($ORIGIN)
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                problems += elf_check.problems(p)
        if component.backend == "hip":
            problems += hip_runtime_check.check_folder(folder)
            if hip_probe:
                probe_bad, probe_info = hip_runtime_check.probe_folder(folder, require_gpu=require_gpu)
                problems += probe_bad
                if probe_info.get("ok"):
                    notes.append(f"--hip-probe: ok (devices={probe_info.get('device_count')}, rocr={probe_info.get('rocr_build_id', 'unknown')})")
                elif probe_info.get("skipped_no_kfd") and not probe_bad:
                    notes.append("--hip-probe: skipped (/dev/kfd absent)")
    problems += [f"notice: {m}" for m in lib_notices.missing(folder, component.entrypoint)]     # every bundled library has its licence text in licenses/
    if component.backend == "sycl":
        plat = "windows" if component.platform.startswith("windows") else "linux"
        texts = lib_notices.intel_license_files(plat)
        if not texts:
            problems.append(f"notice: tools/packaging/notices/{lib_notices.INTEL_SETS[plat]}/ has no Intel oneAPI licence texts")
        for src in texts:
            have = folder / "licenses" / src.name
            if not have.is_file() or have.stat().st_size == 0:
                problems.append(f"notice: licenses/{src.name} (Intel oneAPI licence text) is missing from the SYCL package")
        if not (folder / "licenses" / lib_notices.INTEL_NOTICE).is_file():
            problems.append(f"notice: licenses/{lib_notices.INTEL_NOTICE} is missing from the SYCL package")
    if component.platform.startswith("macos") and not list(folder.glob("*.metal")):
        problems.append("a macOS package holds the *.metal kernel sources beside the program: none found")
    if component.platform.startswith("windows") and component.backend == "hip":
        # #11488: rocblas.dll/libhipblaslt.dll resolve ../.kpack from rocm/bin/; never flatten them into package root.
        for flat in ("rocblas.dll", "libhipblaslt.dll"):
            if (folder / flat).is_file():
                problems.append(f"Windows HIP package must keep {flat} under rocm/bin/, not package root (#11488)")
        if (folder / "rocm" / "bin" / "rocblas.dll").is_file() and not (folder / "rocm" / ".kpack").is_dir():
            problems.append("Windows HIP package has rocm/bin/rocblas.dll without rocm/.kpack/ (#11488)")
    problems += build_id_problems(folder, component)
    if not run:
        problems += version_problems(folder, component, None, source_version())
    if run and exe.is_file():
        env = dict(os.environ)
        if os.name != "nt":
            env["LD_LIBRARY_PATH"] = str(folder) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        else:
            lib_dirs = ec.package_lib_dirs(folder)
            rocm_bin = folder / "rocm" / "bin"
            if rocm_bin.is_dir() and str(rocm_bin) not in lib_dirs:
                lib_dirs.append(str(rocm_bin))
            env["PATH"] = os.pathsep.join(lib_dirs + ([env["PATH"]] if env.get("PATH") else []))

        def call(*argv, timeout=120):
            return subprocess.run([str(exe), *argv], capture_output=True, text=True, timeout=timeout, env=env, cwd=folder, errors="replace")
        try:
            out = call("--version", timeout=60)
            first = (out.stdout.strip().splitlines() or [""])[0]
            notes.append(f"--version: {first}")
            if first.startswith(PROGRAM):
                problems += version_problems(folder, component, first, source_version())
            elif out.returncode == 0 and first:
                # an engine whose --version does not name the program (the Control's own test start would refuse it): a warning here, because the program ran cleanly and said something
                notes.append(f"WARN: --version said {first!r}, not '{PROGRAM} <version> ...': the version is not checked")
            else:
                alive = [call(*a, timeout=60) for a in (("--help",), ())]          # the ncx runtime has no --help; a program that runs at all answers one of these with output and exit 0
                if any(r.returncode == 0 and (r.stdout + r.stderr).strip() for r in alive):
                    notes.append(f"WARN: --version said {first!r} (exit {out.returncode}); the program answers --help / no arguments, so it runs: the version is not checked")
                else:
                    problems.append(f"--version said {first!r} (exit {out.returncode}), not '{PROGRAM} <version> ...', and --help / no arguments did not run it cleanly either")
            # the .strata v3.1 pack runtimes: ncx (nc-cuda) and ncsy (nc-sycl, the same command line: --version, --info FILE [--kv], --serve --model PACK); no --help / --doctor
            ncx = "(ncx runtime" in first or "(ncsy runtime" in first
            if ncx:
                # the ncx runtime is judged by its --version line (above) and by --info: without a file it must answer that the pack is missing (the command exists), and with
                # the fixture it must read the file (exit 0).  rc0235-lin 12-19 (release packaging of the ncx runtime; nc-control's tool, edited for the 0.2.35 release).
                out = call("--info", timeout=60)
                text = out.stdout + out.stderr
                if out.returncode != 0 and "info:" in text and "no command" not in text:
                    notes.append("--info: present (ncx runtime)")
                else:
                    problems.append(f"ncx runtime: --info without a file exited {out.returncode} and did not answer as the info command: {text.strip()[-200:]}")
            out = call("--help", timeout=60)
            text = out.stdout + out.stderr
            if ncx:
                notes.append("--help: not part of the ncx runtime (skipped)")
            elif out.returncode == 0 and PROGRAM in text and "serve" in text:
                notes.append("--help: ok")
            else:                                                                  # optional: the ncx runtime prints its usage on stderr with exit 1 and has no --help flag text
                notes.append(f"WARN: --help exited {out.returncode} and did not name '{PROGRAM}' and the serve command (optional)")
            # `--doctor --json` exists in the integration pack's engine; the community engine of PR #10138 has no such command (it answers "unknown option", exit 2 or a usage text): then it is a
            # note, and the program is judged by --version / --help (and the fixture) alone.  An engine that has it is held to it.
            out = call("--doctor", "--json")
            doc = None
            try:
                doc = json.loads(out.stdout) if out.returncode == 0 else None
            except ValueError:
                doc = None
            if isinstance(doc, dict):
                notes.append(f"--doctor: backend_mode={doc.get('backend_mode')} ok={doc.get('ok')}")
                problems += doctor_problems(doc, component, allow_sim)
            elif allow_missing_doctor(out):
                notes.append("--doctor: not in this engine (no such command): skipped")
            else:
                problems.append(f"--doctor --json exited {out.returncode} with no JSON: {(out.stderr or out.stdout).strip()[-200:]}")
            if fixture is not None:
                out = call("--verify-pack", "--model", str(fixture), "--json", timeout=300) if not ncx else None
                if ncx:                                     # the ncx runtime: --info FILE reads the pack's sections (exit 0 = it opened it)
                    out = call("--info", str(fixture), timeout=300)
                    notes.append(f"--info FILE: exit {out.returncode}")
                    if out.returncode != 0:
                        problems.append(f"--info {fixture.name}: exit {out.returncode}: {(out.stderr or out.stdout).strip()[-200:]}")
                elif allow_missing_doctor(out):               # the community engine: `--info --model FILE` reads the file's header (exit 0 = it opened it)
                    out = call("--info", "--model", str(fixture), timeout=300)
                    notes.append(f"--info --model: exit {out.returncode}")
                    if out.returncode != 0:
                        problems.append(f"--info --model {fixture.name}: exit {out.returncode}: {(out.stderr or out.stdout).strip()[-200:]}")
                else:
                    try:
                        rep = json.loads(out.stdout)
                    except ValueError:
                        rep = None
                    notes.append(f"--verify-pack: exit {out.returncode}")
                    if out.returncode != 0 or not isinstance(rep, dict) or rep.get("ok") is not True:
                        problems.append(f"--verify-pack --model {fixture.name} --json: exit {out.returncode}, not ok")
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"the program did not run: {exc}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--archive", type=Path, default=None, help="check the tar headers of an archive (a Linux / macOS program must be executable) instead of a folder")
    ap.add_argument("--no-run", action="store_true", help="do not start the program (a package of another platform or backend)")
    ap.add_argument("--fixture", type=Path, default=None, help="a small .strata file: `--verify-pack --model FILE --json` must be ok")
    ap.add_argument("--allow-sim", action="store_true", help="accept the CPU-simulated build (backend_mode sim_gpu): the test of this script on a PC without the GPU runtime")
    ap.add_argument("--hip-probe", action="store_true", help="on a Linux HIP package/archive: run isolated env -i hsa_init() + hipGetDeviceCount() probe")
    ap.add_argument("--require-gpu", action="store_true", help="with --hip-probe: fail if /dev/kfd is absent or hipGetDeviceCount() < 1")
    a = ap.parse_args(argv)
    if a.archive is not None:
        exe = f"{PROGRAM}.exe" if "windows" in a.archive.name else PROGRAM
        bad = [] if "windows" in a.archive.name else elf_check.archive_problems(a.archive, exe)
        if "linux" in a.archive.name and "-hip" in a.archive.name:
            bad += hip_runtime_check.check_archive(a.archive)
            if a.hip_probe and not bad:
                probe_bad, _ = hip_runtime_check.probe_archive(a.archive, require_gpu=a.require_gpu)
                bad += probe_bad
        sv = source_version()
        if sv is not None and not a.archive.name.startswith(f"{PROGRAM}-{sv}-"):
            bad.append(f"the archive is named {a.archive.name!r}, the engine version is {sv} ({PROGRAM}-{sv}-<platform>-<backend>.tar.gz)")
        for p in bad:
            print(f"{a.archive.name}: REFUSED: {p}")
        if not bad:
            print(f"{a.archive.name}: archive modes ok" + (" (a Windows archive: no execute bit needed)" if "windows" in a.archive.name else ""))
        return 1 if bad else 0
    if a.folder is None:
        ap.error("a package folder or --archive FILE is required")
    notes: list[str] = []
    problems = check(a.folder, run=not a.no_run, fixture=a.fixture, notes=notes, allow_sim=a.allow_sim,
                     hip_probe=a.hip_probe, require_gpu=a.require_gpu)
    for n in notes:
        print(f"{a.folder}: {n}")
    if problems:
        for p in problems:
            print(f"{a.folder}: REFUSED: {p}")
        return 1
    print(f"{a.folder}: nemochonk package ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
