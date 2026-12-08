"""The engine program a model runs on: found among the installed Strata engine packages, asked what it can do, and
installed from Strata's signed release feed when it is missing.

A Qwen4-35B-A3B `.strata` pack runs on `strata-q4-lite`, a program of the `q4_lite` shape engine package
(strata_control/shape_engine.py).  The package for this machine's cards (for two RX 6800: the Linux `rx6000` build,
gfx1030) is chosen by Strata's own updater from the signed feed; every file's SHA-256 and the signature are checked.
Starting a model never downloads anything: `install()` is an explicit step (the app's "Install engine").
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

SHAPE = "q4_lite"
PROGRAM = "strata-q4-lite"
COMPONENT_REF = "component:strata-q4-lite/strata-q4-lite"
DEFAULT_FEED = "https://github.com/Niko1221/Strata/releases/latest/download"
#: engine features by version (strata_control/qwen4_family.ENGINE_FEATURE_MIN): pictures, batch slots and the RAM flags came with 0.1.75
FEATURE_MIN = {"vision": "0.1.75", "parallel": "0.1.75", "ram_flags": "0.1.75", "context_1m": "0.1.75"}


@dataclass
class EngineInfo:
    found: bool = False
    program: Path | None = None
    version: str | None = None
    backend: str | None = None
    variant: str | None = None
    archs: tuple = ()
    lib_dirs: list = field(default_factory=list)
    features: dict = field(default_factory=dict)
    problem: str | None = None
    exe_ref: str = COMPONENT_REF          # what the run config names: the component reference, or the program itself (STRADATA_ENGINE)

    def has(self, feature: str) -> bool:
        if str(self.features.get(feature)) == "1":
            return True
        need = FEATURE_MIN.get(feature)
        return bool(need and self.version and version_key(self.version) >= version_key(need))

    @property
    def label(self) -> str:
        if not self.found:
            return "not installed"
        return f"{PROGRAM} {self.version or '?'} ({self.backend or '?'}{'-' + self.variant if self.variant else ''})"


def version_key(text: str) -> tuple:
    out = []
    for part in str(text).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def feed_url(setting: str | None = None) -> str:
    return (setting or os.environ.get("STRATA_FEED") or DEFAULT_FEED).rstrip("/")


def _env_with_libs(lib_dirs) -> dict:
    env = dict(os.environ)
    dirs = [str(d) for d in lib_dirs or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


def ask_features(program: Path, lib_dirs, timeout: float = 20.0) -> dict:
    """`strata-q4-lite --features`: `features vision=1 mtp=1 loop=1 parallel=1 serve=1 version=X` ({} when it cannot be asked)."""
    try:
        done = subprocess.run([str(program), "--features"], capture_output=True, text=True, errors="replace", timeout=timeout,
                              env=_env_with_libs(lib_dirs), cwd=str(program.parent))
    except (OSError, subprocess.SubprocessError):
        return {}
    for line in (done.stdout or "").splitlines():
        if line.startswith("features "):
            return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)
    return {}


def find(backend: str | None = None, *, ask: bool = True) -> EngineInfo:
    """The installed engine for `.strata` packs on this machine."""
    info = EngineInfo()
    override = os.environ.get("STRADATA_ENGINE")
    try:
        if override:
            prog = Path(override).expanduser()
            if not prog.is_file():
                info.problem = f"STRADATA_ENGINE={override} is not a file"
                return info
            info.found, info.program, info.backend = True, prog, backend
            info.exe_ref = str(prog.resolve())
            from strata_control import engine_component as ec
            info.lib_dirs = ec.package_lib_dirs(prog.parent)
        else:
            from strata_control import engine_component as ec, shape_engine
            comp = shape_engine.find(SHAPE, backend=backend, full=False)
            prog = ec.program_path(comp.exe, PROGRAM)
            if not prog.is_file():
                info.problem = f"the installed engine {comp.version} has no {PROGRAM}; update it (Install engine)"
                info.version = comp.version
                return info
            info.found, info.program, info.version = True, prog, comp.version
            info.backend, info.variant, info.archs = comp.backend, comp.variant or None, tuple(comp.archs)
            info.lib_dirs = ec.package_lib_dirs(prog.parent)
    except Exception as exc:                              # noqa: BLE001 - ShapeEngineMissing and friends: said in one line
        info.problem = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        return info
    if ask:
        info.features = ask_features(info.program, info.lib_dirs)
        if not info.version and info.features.get("version"):
            info.version = info.features["version"]
    return info


def install(feed: str | None = None, *, emit=print, progress=None, cancel=None) -> EngineInfo:
    """Install (or update) the engine for this machine's cards from the signed feed, then find it."""
    from strata_control import shape_engine
    shape_engine.ensure(SHAPE, feed_url(feed), emit=emit, progress=progress, cancel=cancel, quiet_when_current=False, title="Qwen4-35B-A3B")
    return find()
