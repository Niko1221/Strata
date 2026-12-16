#!/usr/bin/env python3
"""Build the self-contained Strata Terminal distribution for Windows x64, Linux x86_64, Linux aarch64 (the DGX Spark) or macOS arm64.

The requirement this exists for (checklist P04, and the owner's rule that starting or serving never fetches Python
packages from the internet): a user installs the terminal without Desktop, and needs no development checkout, no
system Python, no pip run, no compiler. So the archive carries its own Python runtime and its own dependencies, and
the `strata` launcher prefers them.

What goes in
------------
* a pinned **standalone CPython 3.12.15** (python-build-standalone 20261009, `install_only`), downloaded at BUILD
  time and SHA-256-verified against the pin below (the digests are the ones in that release's SHA256SUMS, the Mac one
  is also what `setup.sh` pins), so the terminal and the installer cannot drift apart;
* the runtime wheels from the target's lock, `packaging/locks/runtime-<target>-cp312.txt` (made by
  `packaging/lock_wheels.py`), installed into that interpreter with
  `pip install --require-hashes --no-deps --only-binary=:all:` at BUILD time only: every package, direct or
  transitive, is named with an exact version and the SHA-256 of the wheel(s) accepted, so nothing else can land in
  the bundle. pip itself is the one the interpreter shipped with (not upgraded), and it is removed from the bundle
  after that install, with ensurepip's spare wheel (drop_pip, #5303): the bundle never runs pip;
* the application: `strata.py`, `strata_control`, `strata_cli`, `serve`, a `VERSION` file and the docs the CLI
  references;
* the read-only tooling under `tools/` that the terminal paths import. Everything else under `tools/` is engine
  installation and preparation work and is deliberately excluded: the serving import graph must not pull it in
  (tests/terminal/test_no_acquisition.py checks that);
* the Rust programs of terminal/crates in `bin/`, built with cargo at BUILD time for the target (Cargo.lock as it is, `--locked`):
  the launcher `bin/strata` (`bin/strata.exe` on Windows), which replaces the script launchers of earlier archives (strata.cmd,
  strata-direct.ps1, the sh script), and the programs the Python code calls (strata_control/native_helpers.py), such as
  `bin/strata-gguf`. The build then runs `bin/strata --version` in a clean environment: it must start the bundled interpreter.

What does NOT go in
-------------------
* the engine binary. That is a separate, independently versioned component (`packaging/README.md`);
* model weights or prepared data;
* `node_modules` or the UI. The terminal does not need a browser.

Usage
-----
    python packaging/package_terminal.py --out release/artifacts                    # the host's target
    python packaging/package_terminal.py --out /tmp/x --target linux-x86_64        # on a Linux x86_64 host
    python packaging/package_terminal.py --out /tmp/x --skip-deps                  # layout check only

An archive for a target must be built on that target: the lock is installed with the bundled interpreter, which runs
only there. The builder needs Rust 1.96 or newer and a C compiler (ring, the TLS code of `strata monitor` on Linux, has C parts),
and on Linux the static musl target of the Rust programs (RUST_TARGETS): `rustup target add x86_64-unknown-linux-musl`
(aarch64-unknown-linux-musl on the Spark). The host's own compiler builds those parts for musl (CC, else cc) unless
CC_<target> names another.
`packaging/smoke_terminal.py <archive>` extracts one into a clean environment and runs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import smoke_terminal

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "terminal"          # the Terminal's source tree: the same layout as the archive
CRATES = ROOT / "crates"          # the Rust workspace bin/ is built from
LOCKS = REPO / "tools" / "packaging" / "locks"

PBS_RELEASE = "20261009"
PYTHON_VERSION = "3.12.15"
PBS_BASE = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_RELEASE}/"

#: The standalone CPython pins, one per target, from the release's SHA256SUMS. `darwin-arm64` is also what
#: `setup.sh` pins: a terminal built from one and an installer built from the other are the same interpreter.
PYTHON_PINS = {
    "windows-x86_64": {
        "file": f"cpython-{PYTHON_VERSION}+{PBS_RELEASE}-x86_64-pc-windows-msvc-install_only.tar.gz",
        "sha256": "194c8f0d9e0de6f1c4576e5dfa67819a48c764be87608b74b8ad43387a57b93b",
        "python": "python/python.exe", "archive": "zip",
    },
    "linux-x86_64": {
        "file": f"cpython-{PYTHON_VERSION}+{PBS_RELEASE}-x86_64-unknown-linux-gnu-install_only.tar.gz",
        "sha256": "5864001bf969db329fadc2b654c4878c6027d170c6bd77e28f88666260bcaf63",
        "python": "python/bin/python3", "archive": "tar.gz",
    },
    "linux-aarch64": {
        "file": f"cpython-{PYTHON_VERSION}+{PBS_RELEASE}-aarch64-unknown-linux-gnu-install_only.tar.gz",
        "sha256": "b342ccfb577fda349d0237c98b24848234ca767c10f034628a5ff9fc858d662f",
        "python": "python/bin/python3", "archive": "tar.gz",
    },
    "darwin-arm64": {
        "file": f"cpython-{PYTHON_VERSION}+{PBS_RELEASE}-aarch64-apple-darwin-install_only.tar.gz",
        "sha256": "83dcb04777c798bd95f3687acf9ae84b09860272ee6bdfb05be8bcf9447f75b8",
        "python": "python/bin/python3", "archive": "tar.gz",
    },
}
for _pin in PYTHON_PINS.values():
    _pin["url"] = PBS_BASE + _pin["file"].replace("+", "%2B")

#: Kept for callers of the Mac-only script: the macOS pin.
PYTHON_PIN = {**PYTHON_PINS["darwin-arm64"], "target": "darwin-arm64"}

#: The Rust target bin/ is built for, per archive target. Linux is static (musl): the programs need no glibc, so they stay under every
#: glibc floor of a release (the plan's `glibc_floor`, release/scan_tar_abi.py) whatever the builder's own glibc is.
RUST_TARGETS = {
    "windows-x86_64": "x86_64-pc-windows-msvc",
    "linux-x86_64": "x86_64-unknown-linux-musl",
    "linux-aarch64": "aarch64-unknown-linux-musl",
    "darwin-arm64": "aarch64-apple-darwin",
}

#: The application, as paths relative to ROOT (copied to the same place in the archive).
PAYLOAD = (
    "strata.py",
    "strata_control",
    "strata_cli",
    "serve",
    "requirements.txt",
    "requirements-monitor.txt",
    "docs/MANAGEMENT_PROTOCOL.md",
    "docs/TERMINAL_LAUNCH.md",         # the README below points at it (`strata launch`); it used to be missing from the archive
    "data/gguf_fingerprints.json",     # `strata models import --plan` names a known file set from this table
    "data/ggml_types.json",            # tools/gguf_reader.py reads its ggml type table here (bin/strata-gguf has it built in)
    "data/tokenizer_split.json",       # tools/strata_tokenizer.py reads its split rules here (bin/strata-prepare has them built in)
    "bench/prompts/standard-v1",       # `strata bench run` (the standard benchmark) sends these frozen requests; hashed byte for byte
)

#: `tools/` modules the terminal paths import. Adding one here is a deliberate act: this list is what keeps
#: installation/preparation code out of the serving import graph.
TOOLS_SUBSET = (
    "strata_tokenizer.py",
    "gguf_reader.py",
    "dflash2_pack.py",     # the DFlash2 drafter: strata_control/drafting_fetch.py packs the download with it (numpy only)
)

#: What `strata launch` and the desktop app's installer need on top of the read-only terminal: the model catalog and GPU probe
#: (tools/strata_mcp.py reads setup.py's tables) and the install job, which downloads the model the user chose, prepares it with
#: the bundled tools and writes a run config naming "component:strata-engine". setup.py runs in its CONTROL mode there
#: (STRATA_CONTROL_INSTALL=1: no pip, no engine fetch, no compiler). Entry points; their local imports under tools/ come with them.
#: The same list the app's Control component stages (app/desktop/scripts/stage-control.py uses these names).
INSTALLER_FILES = ("setup.py", "ref/load.py")   # ref/load.py: strata_pack.py (the Q2_0 AVX-512 repack) imports it
#: calibrate: setup.py imports it after a tune (calibrate_config, and the earlier tuning that a rerun applies); it was missing from this
#: list in 0.1.47, so every launch after a tune failed (#3613, #3467). setup_tool_imports() below also reads setup.py itself, so a tools/
#: module it starts to import is never forgotten again; tests/terminal/test_bundle_imports.py checks the staged bundle.
INSTALLER_TOOLS = ("strata_mcp", "strata_pack", "pack_index", "mtp_fetch", "mtp_pack", "mtp_rt", "draft_vocab",
                   "strata_tokenizer", "gguf_reader", "calibrate")
#: tools run BY PATH (`python tools/.../x.py`) by setup.py, strata_cli or strata_control: no import names them, so setup_tool_imports() cannot find
#: them.  setup.py's by-path tools (nvfp4_local_pack, strata_bench, strata_inspect) were missing from the bundle once.
#: tests/terminal/test_bundle_tools_paths.py reads the by-path references out of the source and fails when one is missing from the bundle.
INSTALLER_SCRIPTS = ("nvfp4_local_pack", "strata_bench", "strata_inspect", "mtp_qwen4_rt", "qwen4_mtp_rt", "gsq_mtp_patch", "qwen4_strata_to_gguf", "qwen4_mtp_strata_to_gguf", "qwen4_strata_pack_fix", "qwen4_vision_strata_to_gguf", "qwen4_mtp_strata_rt")      # the Qwen4-35B-A3B preparation tools strata_control/qwen4_family.py runs by path (UD-Q4_K_XL, the Metal .strata route, and the main-engine .strata route's drafter runtime)
INSTALLER_DATA = "data"           # draft vocabularies, expert profiles: 2 MB
#: gguf-py and llama.cpp's HF converter at the llama.cpp pin (third_party/strata-gguf-py, 1.8 MB, MIT): the preparation tools import them, so
#: no llama.cpp download is needed to prepare a model (before 0.2.15 the installed Terminal fetched the 170 MB zip for this)
INSTALLER_THIRD_PARTY = ("third_party/strata-gguf-py",)
#: the Mac install's tools (setup.py's mac_control_setup runs them by path): Unsloth's many-shard sets become ONE GGUF for the Metal engine (stdlib only, 15 KB)
INSTALLER_METAL_TOOLS = ("metal_repack", "stream_experts")

#: packages the bundle must import after the install (the API server's and the CLI's).
PROBE = "import jinja2, yaml, regex, psutil, requests, numpy, PIL, tqdm; print('deps ok')"


def run_probe(py: Path, root: Path, code: str = PROBE) -> "subprocess.CompletedProcess[str]":
    """Run the import probe with the bundled interpreter, from the bundle folder, without leaving anything in it.

    The probe imports the runtime packages, which would write a __pycache__ folder next to every module it loads; those compiled files
    would then be in the archive whenever the caller had not set PYTHONDONTWRITEBYTECODE itself, so the archive's file set depended on who
    built it. The probe turns bytecode writing off for itself (the variable and -B).
    """
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for k in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(k, None)
    return subprocess.run([str(py), "-B", "-c", code], capture_output=True, text=True, cwd=str(root), env=env)


def host_target() -> str:
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "windows-x86_64"
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    if sys.platform.startswith("linux") and machine in ("aarch64", "arm64"):
        return "linux-aarch64"
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        return "darwin-arm64"
    raise SystemExit(f"no terminal target for {sys.platform}/{machine}")


def launcher_name(target: str) -> str:
    return "strata.exe" if target.startswith("windows") else "strata"


def build_programs(target: str, work: Path) -> list[Path]:
    """Build every program of the Rust workspace (terminal/crates) for `target` with cargo into the folder `work`; their paths.
    For musl, the C parts (ring) are built by the host's compiler unless CC_<triple> names one: cargo would otherwise look for a
    <arch>-linux-musl-gcc cross compiler that a Linux builder does not need."""
    cargo = shutil.which("cargo")
    if not cargo:
        raise SystemExit("cargo was not found: bin/ is built from terminal/crates with Rust 1.96 or newer (https://rustup.rs)")
    triple = RUST_TARGETS[target]
    env = {**os.environ, "CARGO_TARGET_DIR": str(work)}
    if triple.endswith("-linux-musl"):
        env.setdefault("CC_" + triple.replace("-", "_"), env.get("CC") or "cc")
    print(f"building the Rust programs for {triple}")
    done = subprocess.run([cargo, "build", "--release", "--locked", "--workspace", "--bins", "--target", triple],
                          cwd=str(CRATES), env=env)
    if done.returncode != 0:
        raise SystemExit(f"the Rust programs did not build for {triple} (exit {done.returncode}). "
                         f"A Rust target that is not installed yet is added with: rustup target add {triple}")
    metadata = json.loads(subprocess.run([cargo, "metadata", "--no-deps", "--format-version", "1", "--locked"], cwd=str(CRATES),
                                         capture_output=True, text=True, check=True).stdout)
    names = sorted(t["name"] for package in metadata["packages"] for t in package["targets"] if "bin" in t["kind"])
    suffix = ".exe" if target.startswith("windows") else ""
    return [work / triple / "release" / (name + suffix) for name in names]


def check_launcher(root: Path, launcher: Path, scratch: Path) -> str:
    """`strata --version` through the bundle's launcher, in smoke_terminal.py's clean environment (no other Python, a private home, so the
    builder's own Strata settings and a newer Control it has installed stay out). It must start the bundled interpreter; its first line."""
    env = smoke_terminal.clean_env(scratch)
    env["PYTHONDONTWRITEBYTECODE"] = "1"             # nothing the check imports may leave compiled files in the bundle
    done = subprocess.run([str(launcher), "--version"], env=env, cwd=str(root), capture_output=True, text=True, timeout=120)
    if done.returncode != 0 or not smoke_terminal.inside_archive(root, done.stdout):
        raise SystemExit(f"bin/{launcher.name} --version did not start the bundled interpreter (exit {done.returncode}): "
                         f"{(done.stdout + done.stderr).strip()[:400]}")
    return done.stdout.strip().splitlines()[0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_python(target: str, cache: Path) -> Path:
    """Download the pinned interpreter once (build time), verifying the digest before it is used."""
    pin = PYTHON_PINS[target]
    archive = cache / pin["file"].replace("+", "_")
    if not archive.exists():
        print(f"fetching the pinned CPython from {pin['url']}")
        part = archive.with_suffix(archive.suffix + ".part")
        urllib.request.urlretrieve(pin["url"], part)
        part.replace(archive)
    got = sha256(archive)
    if got != pin["sha256"]:
        archive.unlink(missing_ok=True)
        raise SystemExit(
            f"the CPython download does not match its pin\n  expected {pin['sha256']}\n"
            f"  got      {got}\nRefusing to package an unverified interpreter.")
    return archive


def ignore(directory: str, names: list[str]) -> set[str]:
    out = {n for n in names if n in ("__pycache__", ".DS_Store") or n.endswith(".pyc")}
    if "serve" in Path(directory).parts:
        out.update(
            n for n in names
            if (n.startswith("test_") and n.endswith((".py", ".js")))
            or n in ("fixtures", "mcp_fake_server.py")
            or n.endswith("_golden.json")
        )
    return out


def prune_python_stdlib(root: Path, target: str) -> list[str]:
    """Remove dead non-runtime C headers, static archives, Tcl/Tk, IDLE, turtledemo and ensurepip from the staged standalone Python."""
    windows = target.startswith("windows")
    py_root = root / "python"
    py_xy = PYTHON_VERSION.rsplit(".", 1)[0]
    lib = py_root / ("Lib" if windows else f"lib/python{py_xy}")
    gone: list[str] = []

    def remove(path: Path) -> None:
        if not path.exists() and not path.is_symlink():
            return
        gone.append(path.relative_to(root).as_posix())
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()

    if (py_root / "include").exists() or (py_root / "include").is_symlink():
        remove(py_root / "include")
    if (py_root / "tcl").exists() or (py_root / "tcl").is_symlink():
        remove(py_root / "tcl")
    for mod in ("idlelib", "turtledemo", "tkinter", "ensurepip"):
        remove(lib / mod)
    if windows:
        dlls = py_root / "DLLs"
        if dlls.is_dir():
            for pat in ("tcl*.dll", "tk*.dll", "_tkinter*.pyd"):
                for f in sorted(dlls.glob(pat)):
                    remove(f)
    else:
        unix_lib = py_root / "lib"
        if unix_lib.is_dir():
            for pat in (f"libpython{py_xy}.a", "libtcl*", "libtk*", "tcl8*", "tk8*", "itcl*", "thread*"):
                for f in sorted(unix_lib.glob(pat)):
                    if pat == "thread*" and not f.is_dir():
                        continue
                    remove(f)
            for cfg_dir in sorted(lib.glob(f"config-{py_xy}*")):
                for a_file in sorted(cfg_dir.glob("libpython*.a")):
                    remove(a_file)
            dynload = lib / "lib-dynload"
            if dynload.is_dir():
                for f in sorted(dynload.glob("_tkinter*")):
                    remove(f)
    return gone


def lock_for(target: str) -> Path:
    path = LOCKS / f"runtime-{target}-cp312.txt"
    if not path.is_file():
        raise SystemExit(f"no lock for {target}: {path} (run packaging/lock_wheels.py --target {target})")
    return path


def lock_names(lock: Path) -> dict[str, str]:
    out = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", line)
        if m:
            out[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return out


def install_locked(py: Path, lock: Path, root: Path, wheelhouse: Path | None = None) -> dict[str, str]:
    """pip install --require-hashes into the bundled interpreter, then check what is there is exactly the lock.
    With a wheelhouse (lock_wheels.py --download) nothing is fetched at all: pip reads the wheels from the folder and
    still checks every hash against the lock."""
    env = {**os.environ, "PIP_NO_INPUT": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONNOUSERSITE": "1",
           "PIP_CONFIG_FILE": os.devnull}
    for name in ("PYTHONHOME", "PYTHONPATH", "PIP_REQUIRE_VIRTUALENV", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL"):
        env.pop(name, None)
    source = ["--no-index", "--find-links", str(wheelhouse)] if wheelhouse else []
    subprocess.run([str(py), "-m", "pip", "install", "--isolated", "--no-cache-dir", "--no-warn-script-location",
                    "--require-hashes", "--no-deps", "--only-binary=:all:", *source, "-r", str(lock)],
                   check=True, cwd=str(root), env=env)
    subprocess.run([str(py), "-m", "pip", "check"], check=True, cwd=str(root), env=env)
    listed = subprocess.run([str(py), "-m", "pip", "list", "--format=json", "--isolated"], check=True,
                            cwd=str(root), env=env, capture_output=True, text=True).stdout
    have = {re.sub(r"[-_.]+", "-", d["name"]).lower(): d["version"] for d in json.loads(listed)}
    want = lock_names(lock)
    extra = {k: v for k, v in have.items() if k not in want and k not in ("pip", "setuptools", "wheel")}
    wrong = {k: (want[k], have.get(k)) for k in want if have.get(k) != want[k]}
    if extra or wrong:
        raise SystemExit(f"the bundle does not match its lock: extra {extra}, wrong/missing {wrong}")
    return have


def drop_build_path_launchers(root: Path, staging: Path, target: str) -> list[str]:
    """pip writes console-script launchers that name the build-time interpreter by absolute path: they break the
    moment the archive is extracted elsewhere. `python -m <module>` and the `strata` launcher replace them."""
    gone = []
    if target.startswith("windows"):
        scripts = root / "python" / "Scripts"
        if scripts.is_dir():
            for f in sorted(scripts.iterdir()):
                gone.append(f.name)
            shutil.rmtree(scripts)
        return gone
    needle = str(staging).encode()
    bindir = root / "python" / "bin"
    for f in sorted(bindir.iterdir()):
        if f.is_symlink() or not f.is_file():
            continue
        with f.open("rb") as fh:
            head = fh.read(512)
        if head.startswith(b"#!") and needle in head.split(b"\n", 1)[0]:
            gone.append(f.name)
            f.unlink()
    return gone


def drop_pip(root: Path, target: str) -> dict:
    """#5303: pip leaves the bundle once the lock is installed. Only the build runs it (install_locked); at user time the bundle never
    does (setup.run refuses `python -m ...` in the app's install mode, pip_install returns before pip there, and the start / serve side
    may not import pip at all: tests/terminal/test_no_acquisition.py). What it carried was dead weight a scanner flags: its own old
    copies of certifi, urllib3, msgpack and setuptools under pip/_vendor, and ensurepip's spare pip wheel with older ones still.
    Removed: site-packages/pip and its dist-info, pip launchers left in the interpreter's bin / Scripts, and ensurepip/_bundled/*.whl
    (the ensurepip module stays; `python -m venv` from the bundle then needs --without-pip, which nothing in Strata does).
    -> {"version": the removed pip's version or None, "paths": the removed paths relative to root}."""
    windows = target.startswith("windows")
    lib = root / "python" / ("Lib" if windows else f"lib/python{PYTHON_VERSION.rsplit('.', 1)[0]}")
    site = lib / "site-packages"
    gone: list[str] = []
    version = None

    def remove(path: Path) -> None:
        gone.append(path.relative_to(root).as_posix())
        shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()

    for info in sorted(site.glob("pip-*.dist-info")):
        version = info.name[len("pip-"):-len(".dist-info")]
        remove(info)
    if (site / "pip").is_dir():
        remove(site / "pip")
    bundled = lib / "ensurepip" / "_bundled"
    if bundled.is_dir():
        for wheel in sorted(bundled.glob("*.whl")):
            remove(wheel)
    bindir = root / "python" / ("Scripts" if windows else "bin")
    if bindir.is_dir():
        for f in sorted(bindir.iterdir()):
            if re.fullmatch(r"pip(3(\.\d+)*)?(\.exe)?", f.name, re.IGNORECASE):
                remove(f)
    return {"version": version, "paths": gone}


#: The bundled interpreter's own start-up file (site-packages/sitecustomize.py, imported by `site` in every process of this python, also
#: `python -c` and `-I`): no process of the bundle may reach CPython 3.12's `_wmi` (DIAG-WINHOST-0216). Every Strata entry point also does it
#: itself (tests/terminal/test_wmi_guard.py); this covers a process nothing of ours starts first (a `python -c`, a tool run by path).
SITECUSTOMIZE = '''"""Strata Terminal bundle: CPython 3.12's WMI helper must never run in a Strata process.

On Windows `platform.system()` / `uname()` ask WMI through `_wmi.exec_query`. When WMI refuses the account (a standard user over an ssh logon,
0x80041003) the query takes seconds, `exec_query` gives up after 100 ms and returns, and its worker thread later reads a struct on the caller's
gone stack: an access violation that ends the whole process (0xC0000005). Without `_wmi`, `platform` answers from the registry, `ver` and the
environment, as it did before Python 3.12. See strata_control/sysinfo.py.
"""
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None
'''


def add_sitecustomize(root: Path, target: str) -> str:
    """Write the bundle's sitecustomize.py (above) into its site-packages; returns its path relative to root. Never overwrites another one."""
    windows = target.startswith("windows")
    lib = root / "python" / ("Lib" if windows else f"lib/python{PYTHON_VERSION.rsplit('.', 1)[0]}")
    path = lib / "site-packages" / "sitecustomize.py"
    if path.exists() and path.read_text(encoding="utf-8") != SITECUSTOMIZE:
        raise SystemExit(f"{path} already exists and is not Strata's: refusing to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SITECUSTOMIZE, encoding="utf-8", newline="\n")
    return path.relative_to(root).as_posix()


def local_imports(folder: Path, entry: tuple[str, ...]) -> list[str]:
    """The tools/ modules `entry` imports, transitively (static: import and from-import statements)."""
    import ast
    seen: set[str] = set()
    todo = list(entry)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        source = folder / "tools" / f"{name}.py"
        if not source.exists():
            raise SystemExit(f"installer tool missing: tools/{name}.py")
        sub = name.rsplit("/", 1)[0] + "/" if "/" in name else ""     # (a nested tool imports its neighbours first)
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else                 [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            for m in names:
                for rel in ((sub + m,) if sub else ()) + (m,):
                    if (folder / "tools" / f"{rel}.py").exists():
                        if rel not in seen:
                            todo.append(rel)
                        break
    return sorted(seen)


def setup_tool_imports(source: Path = ROOT) -> list[str]:
    """The `tools/<name>.py` modules that the installer files import (any import statement, at any depth: setup.py imports most of them
    inside functions after putting tools/ on sys.path). tools/hip and tools/image hold engine-install code that Control's mode never runs."""
    import ast
    found: set[str] = set()
    for name in INSTALLER_FILES:
        for node in ast.walk(ast.parse((source / name).read_text(encoding="utf-8-sig"))):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else \
                [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            found.update(m for m in names if (source / "tools" / f"{m}.py").exists())
    return sorted(found)


def engine_part(source: Path) -> Path:
    """Where the engine-side installer files (metal/tools, third_party/strata-gguf-py) are: engine/ of the checkout, or a tree in the
    archive's layout (a test's fake tree, a staged Terminal)."""
    return REPO / "engine" if Path(source).resolve() == ROOT.resolve() else source


def source_of(item: str) -> Path:
    """The source of one PAYLOAD item: the archive keeps the Terminal's paths; docs/ is the repository's."""
    return (REPO if item.startswith("docs/") else ROOT) / item


def add_installer(folder: Path, source: Path = ROOT) -> dict:
    """Copy the installer's files from the source tree into a staged terminal folder (after the terminal payload is in place)."""
    tools = local_imports(source, tuple(sorted(set(INSTALLER_TOOLS) | set(INSTALLER_SCRIPTS) | set(setup_tool_imports(source)))))
    copied = []
    for name in INSTALLER_FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, folder / name)
        copied.append(name)
    (folder / "tools").mkdir(exist_ok=True)
    for name in tools:
        (folder / "tools" / f"{name}.py").parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "tools" / f"{name}.py", folder / "tools" / f"{name}.py")
        copied.append(f"tools/{name}.py")
    (folder / "metal" / "tools").mkdir(parents=True, exist_ok=True)
    for name in INSTALLER_METAL_TOOLS:
        shutil.copy2(engine_part(source) / "metal" / "tools" / f"{name}.py", folder / "metal" / "tools" / f"{name}.py")
        copied.append(f"metal/tools/{name}.py")
    if (folder / INSTALLER_DATA).exists():
        shutil.rmtree(folder / INSTALLER_DATA)
    shutil.copytree(source / INSTALLER_DATA, folder / INSTALLER_DATA, ignore=shutil.ignore_patterns("__pycache__"))
    for name in INSTALLER_THIRD_PARTY:
        if (folder / name).exists():
            shutil.rmtree(folder / name)
        shutil.copytree(engine_part(source) / name, folder / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        copied.append(name + "/")
    return {"files": copied, "data": INSTALLER_DATA, "setup_sha256": sha256(folder / "setup.py"),
            "mode": "STRATA_CONTROL_INSTALL=1: downloads the chosen model, prepares it, installs no package and no engine"}


def write_archive(root: Path, name: str, out_dir: Path, kind: str) -> Path:
    if kind == "zip":
        path = out_dir / f"{name}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for p in sorted(root.rglob("*")):
                if p.is_dir():
                    continue
                zf.write(p, Path(name, p.relative_to(root)).as_posix())
        return path
    path = out_dir / f"{name}.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        tf.add(root, arcname=name)
    return path


def build_commit(explicit: str | None = None) -> str | None:
    """The full commit this archive is built from: --commit, the STRATA_COMMIT variable, STRATA_BUILD_COMMIT (a Docker build
    copies the files without .git and without git), or `git rev-parse HEAD` of the source tree. None when none of them gives
    40 hex digits (a tree copy without .git)."""
    for candidate in (explicit, os.environ.get("STRATA_COMMIT"), os.environ.get("STRATA_BUILD_COMMIT")):
        if candidate and re.fullmatch(r"[0-9a-fA-F]{40}", candidate.strip()):
            return candidate.strip().lower()
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip().lower()
    except OSError:                     # no git installed
        return None
    return out if re.fullmatch(r"[0-9a-f]{40}", out) else None


def source_commit() -> str:
    """`build_commit()` without an explicit value, as a string (empty when unknown)."""
    return build_commit() or ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory to write the archive into")
    ap.add_argument("--target", choices=sorted(PYTHON_PINS), default=None,
                    help="windows-x86_64, linux-x86_64, linux-aarch64 or darwin-arm64 (default: this machine's)")
    ap.add_argument("--version", default=None, help="version label (default: read from the source)")
    ap.add_argument("--skip-deps", action="store_true",
                    help="skip the locked install (layout checks only; the result is NOT distributable)")
    ap.add_argument("--commit", default=None, metavar="SHA",
                    help="the full commit the sources come from, for a tree copy that has no .git (or set STRATA_COMMIT); "
                         "`strata bench run` records it, and a standard benchmark without it is nonconforming")
    ap.add_argument("--keep-staging", action="store_true")
    ap.add_argument("--no-installer", action="store_true",
                    help="leave out setup.py, tools/strata_mcp.py and data/ (the read-only terminal of earlier releases; "
                         "`strata launch` then cannot list or install models)")
    ap.add_argument("--cache", default=None, help="where the pinned interpreter archive is cached")
    ap.add_argument("--wheelhouse", default=None,
                    help="install the locked wheels from this folder (lock_wheels.py --download) and fetch nothing")
    args = ap.parse_args()

    target = args.target or host_target()
    if not args.skip_deps and target != host_target():
        raise SystemExit(f"{target} must be built on {target} (this is {host_target()}): the locked install runs the "
                         "bundled interpreter. Use --skip-deps for a layout check.")
    commit = build_commit(args.commit)
    if commit is None:
        message = ("the commit of these sources is unknown (no .git here, no --commit, no STRATA_COMMIT): the archive would carry "
                   "no COMMIT file, and every `strata bench run` on it would be nonconforming")
        if not args.skip_deps:
            raise SystemExit(message)
        print("warning: " + message)
    pin = PYTHON_PINS[target]
    version = args.version or _source_version()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"strata-terminal-{version}-{target}"

    cache = Path(args.cache) if args.cache else Path(tempfile.gettempdir()) / "strata-packaging-cache"
    cache.mkdir(parents=True, exist_ok=True)
    archive = fetch_python(target, cache)
    lock = lock_for(target)

    staging = Path(tempfile.mkdtemp(prefix="strata-terminal-build-"))
    root = staging / name
    root.mkdir(parents=True)
    try:
        print("unpacking the interpreter")
        with tarfile.open(archive) as tf:
            tf.extractall(root)
        py = root / pin["python"]
        if not py.exists():
            raise SystemExit(f"the archive did not produce {py}")

        print("copying the application")
        for item in PAYLOAD:
            src = source_of(item)
            dst = root / item
            if not src.exists():
                raise SystemExit(f"missing payload item: {item}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, ignore=ignore)
            else:
                shutil.copy2(src, dst)
        tools_dir = root / "tools"
        tools_dir.mkdir(exist_ok=True)
        for item in TOOLS_SUBSET:
            src = ROOT / "tools" / item
            if not src.exists():
                raise SystemExit(f"missing tools module: {item}")
            shutil.copy2(src, tools_dir / item)
        installer = None if args.no_installer else add_installer(root)
        (root / "VERSION").write_text(version + "\n", encoding="utf-8")
        # the commit the archive was built from: `strata bench run` records it (an archive has no .git to ask)
        if commit:
            (root / "COMMIT").write_text(commit + "\n", encoding="utf-8")

        bin_dir = root / "bin"
        bin_dir.mkdir(exist_ok=True)
        programs = []
        for built in build_programs(target, staging / "cargo-target"):
            programs.append(bin_dir / built.name)
            shutil.copy2(built, programs[-1])
            programs[-1].chmod(0o755)
        launcher = bin_dir / launcher_name(target)

        installed: dict[str, str] = {}
        removed: list[str] = []
        pip_removed: dict | None = None
        if not args.skip_deps:
            print("installing the locked runtime wheels into the bundled interpreter (build time only)")
            installed = install_locked(py, lock, root, Path(args.wheelhouse).resolve() if args.wheelhouse else None)
            removed = drop_build_path_launchers(root, staging, target)
            pip_removed = drop_pip(root, target)            # #5303: the build's tool, not the bundle's
            print(f"  removed pip {pip_removed['version']} and its spare wheel ({len(pip_removed['paths'])} paths)")
            print(f"  wrote {add_sitecustomize(root, target)} (no _wmi in a Strata process)")
        stdlib_pruned = prune_python_stdlib(root, target)
        if stdlib_pruned:
            print(f"  pruned non-runtime stdlib bloat ({len(stdlib_pruned)} paths)")
        if not args.skip_deps:
            # nothing the bundle writes while it is built may stay: compiled files are rebuilt on first use
            for cache_dir in list(root.rglob("__pycache__")):
                shutil.rmtree(cache_dir, ignore_errors=True)

        probe = run_probe(py, root)
        print("  " + (probe.stdout.strip() or probe.stderr.strip()[:200]))
        if not args.skip_deps and probe.returncode != 0:
            raise SystemExit("the bundled interpreter cannot import the runtime packages")
        launcher_version = None
        if target == host_target():
            launcher_version = check_launcher(root, launcher, staging / "launcher-check")
            print(f"  bin/{launcher.name} --version: {launcher_version}")

        (root / "README.txt").write_text(_readme(version, target), encoding="utf-8")

        archive_path = write_archive(root, name, out_dir, pin["archive"])
        digest = sha256(archive_path)
        size = archive_path.stat().st_size
        print(f"\n{archive_path}")
        print(f"  bytes  {size}")
        print(f"  sha256 {digest}")

        manifest = out_dir / f"{name}.manifest.json"
        manifest.write_text(json.dumps({
            "name": name,
            "version": version,
            "target": target,
            "archive": archive_path.name,
            "bytes": size,
            "sha256": digest,
            "python": {"version": PYTHON_VERSION, "build": PBS_RELEASE, "url": pin["url"], "sha256": pin["sha256"],
                       "target": target},
            "lock": {"file": lock.relative_to(REPO).as_posix(), "sha256": sha256(lock),
                     "install": "pip install --require-hashes --no-deps --only-binary=:all: (build time only)"},
            "installed": installed,
            "rust": {"target": RUST_TARGETS[target], "build": "terminal/crates (cargo build --release --locked --workspace)",
                     "programs": {f"bin/{program.name}": sha256(program) for program in programs}, "launcher_check": launcher_version},
            "launchers_removed": removed,
            "pip_removed": pip_removed,
            "payload": list(PAYLOAD),
            "tools_subset": list(TOOLS_SUBSET),
            "installer": installer,
            "excludes": ["engine binary", "model weights", "prepared data", "UI", "node_modules"],
            "deps_installed": not args.skip_deps,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"  manifest {manifest}")
        return 0
    finally:
        if args.keep_staging:
            print(f"staging kept at {staging}")
        else:
            shutil.rmtree(staging, ignore_errors=True)


def _source_version() -> str:
    """The version the source reports, so the artifact name cannot disagree with the code."""
    text = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    # `project(strata VERSION 0.1.44.1 LANGUAGES C CXX ...)` - the version is a dotted run of numbers and must be
    # read as one. Taking "everything after VERSION" yields "0.1.44.1.LANGUAGES.CXX".
    m = re.search(r"^\s*project\([^)]*?VERSION\s+([0-9]+(?:\.[0-9]+)+)", text, re.MULTILINE)
    return m.group(1) if m else "0.0.0"


def _readme(version: str, target: str) -> str:
    win = target.startswith("windows")
    stem = f"strata-terminal-{version}-{target}"
    if win:
        install = f"""    Expand-Archive {stem}.zip .
    cd {stem}
    .\\bin\\strata.exe --help

Put `bin\\` on your PATH to get the `strata` command everywhere (cmd.exe and PowerShell):

    setx PATH "%PATH%;%CD%\\bin"
"""
    else:
        install = f"""    tar xzf {stem}.tar.gz
    cd {stem}
    ./bin/strata --help

Put `bin/` on your PATH to get the `strata` command everywhere:

    echo "export PATH=\\"$PWD/bin:$PATH\\"" >> ~/.profile
"""
    ram = ("    Task Manager > Performance > Memory > Available, or in PowerShell:\n"
           "    [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)   # GB free" if win else
           "    free -g" if not target.startswith("darwin") else
           "    Activity Monitor > Memory, or:  vm_stat   (free + inactive pages x 16 KB)")
    return f"""Strata Terminal {version} ({target})
{'=' * (len(version) + len(target) + 18)}

This is the terminal distribution. It carries its own Python {PYTHON_VERSION} and its own packages, so you do not
need Python, pip, Node, a compiler or a development checkout. Serving and watching (`strata serve`, `strata runtime`,
`strata monitor`) never install or download anything; if something is missing, the error names the command that
installs it. Only two commands fetch files, and only when you run them: `strata launch` (the engine and the model you
choose, after it tells you the size) and `strata update` (the engine and the Strata components).

Install
-------
{install}
Before you start a big model
----------------------------
A model of tens of GB needs free memory. Check how much is free first:

{ram}

Close other programs (browsers use a lot) if it is less than the model needs; `strata launch` shows what each model needs.

What it does NOT include
------------------------
The **engine** is a separate, independently versioned component and is not bundled: the right engine package
depends on your OS, CPU and GPU. `strata launch` (or `strata update`) fetches the one for your card from the signed
release feed; or point Strata at one with STRATA_ENGINE. Model weights are likewise not included: `strata launch`
downloads the one you choose (the installer files setup.py and tools/ are in this archive for that).

Useful commands
---------------
    strata launch                     choose a model, tune it, serve it and watch it (guided screens; docs/TERMINAL_LAUNCH.md)
    strata connect opencode           the setup for a coding app on the running server (also codex, claude-code, omp, pi, hermes, openclaw)
    strata --version                  the version and the interpreter it runs on
    strata doctor                     read-only component inventory
    strata profile list               saved serving profiles
    strata status                     one read-only telemetry snapshot
    strata monitor                    the terminal monitor
    strata serve --profile NAME       start the inference server in the foreground
    strata serve --engine mock ...    a scripted engine for client tests (no GPU, no model)
    strata runtime start|status|stop  run a profile as a managed background instance

Existing installs are found in place: the run configs (strata-<model>.json) and the data folder remembered in
settings.json are used where they are; nothing is copied or moved.

Verification
------------
The manifest next to the archive records the SHA-256 of the archive, of the pinned interpreter and of the package
lock it was built from. The launcher prefers the bundled interpreter and ignores the user's site-packages.
"""


if __name__ == "__main__":
    sys.exit(main())
