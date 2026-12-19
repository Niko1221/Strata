"""The NemoChonk-Nano-95B-A7B family: its name, its one file, its sources, and why it is listed but cannot run.

AtomicChat's NemoChonk-Nano-95B-A7B-Preview-Uncensored (GGUF architecture ``nemochonk``: a hybrid
Mamba/GDN + full-attention stack with hyper-connections, a sparse-attention indexer and a latent MoE).
The Strata engine reads and checks its metadata and tensor layout (engine/include/strata/artifact/
gguf_reader.hpp, engine/include/strata/core/family_layout.hpp), and its main entry dispatches to the
NemoChonk runner for the family (engine/src/nemochonk): one engine binary, strata.exe, carries it.
No model is downloaded yet: the family is listed with UNAVAILABLE_REASON until it is announced
(local_engine finds a build the person has); data/nemochonk-sources.json holds the source list and the
release switch (``released``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FAMILY = "nemochonk"
TAG = "nemochonk-"                      # run config file prefix, the usual strata-<tag><model>.json
ARCH = "nemochonk"                      # the GGUF's general.architecture, and the run config's "arch"
TITLE = "NemoChonk-Nano-95B-A7B"
BY = "AtomicChat's GGUF quantization of mistralai's NemoChonk"
REPO = "AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF"
CONTEXT = 1_048_576
#: The context sizes the launch offers (its own maximum is CONTEXT; the engine reports what it really reads in READY).
CONTEXTS = (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1_048_576)
DEFAULT_CONTEXT = 32768
LICENSE_NOTE = ("Mistral 5 Ecosystem Open Weight License: "
                "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF")
#: Shown beside the family everywhere it is listed (setup, the Terminal, the app) instead of a size list.
UNAVAILABLE_REASON = "NemoChonk has no Strata engine yet: its model file is recognised, but it cannot run"
UNAVAILABLE_ADVICE = "use a model this Strata version runs (strata --families lists them); the NemoChonk engine comes in a later version"

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "nemochonk-sources.json"
SOURCE_ENV = "STRATA_NEMOCHONK_SOURCE"
#: The engine program this family runs on: the one Strata engine (`strata` / `strata.exe`), whose main entry
#: dispatches NemoChonk.  A dedicated `strata-nemochonk` build from before the merge is still accepted.
EXE_ENV = "STRATA_NEMOCHONK_EXE"
MODEL_ENV = "STRATA_NEMOCHONK_MODEL"
ENGINE_DIR = "engine-nemochonk"          # an optional folder beside the engine holding a build
EXE_NAMES = ("strata.exe", "strata", "strata-nemochonk.exe", "strata-nemochonk")


def _exe_in(folder: Path) -> Path | None:
    for name in EXE_NAMES:
        p = Path(folder) / name
        if p.is_file():
            return p
    return None


def local_engine(engine_dir: Path | None = None) -> Path | None:
    """The engine program that runs NemoChonk, or None: STRATA_NEMOCHONK_EXE (a file or its folder), then a `strata`
    (or old `strata-nemochonk`) build beside the engine or in its engine-nemochonk folder, then the installed Strata
    engine component, then PATH.  NemoChonk is dispatched inside the one Strata engine now, so the main engine is the
    program: the release switch (`released`) stays false until the family is announced, but a build the person has runs."""
    own = (os.environ.get(EXE_ENV) or "").strip()
    if own:
        p = Path(own)
        found = _exe_in(p) if p.is_dir() else p
        return found if found is not None and Path(found).is_file() else None
    roots = ([Path(engine_dir)] if engine_dir else []) + [Path(__file__).resolve().parents[1] / "engine"]
    for root in roots:
        found = _exe_in(root) or _exe_in(Path(root) / ENGINE_DIR)
        if found is not None:
            return found
    try:                                                  # the installed engine package (what serve and the app start)
        from strata_control import engine_component
        newest = engine_component.newest_installed_version()
        found, _ = engine_component.scan()
        installed = next((item for item in found if item.version == newest), None)
        if installed is not None and installed.exe.is_file():
            return installed.exe
    except Exception:                                     # noqa: BLE001 - no component folder, no engine
        pass
    import shutil
    which = shutil.which("strata.exe") if os.name == "nt" else shutil.which("strata")
    return Path(which) if which else None


def local_model(models_dir: Path | None = None) -> Path | None:
    """The person's own NemoChonk GGUF, or None: STRATA_NEMOCHONK_MODEL (a file or a folder), then the first .gguf
    in <models>/nemochonk.  Nothing is downloaded: no source is offered until the family is released."""
    own = (os.environ.get(MODEL_ENV) or "").strip()
    if own:
        p = Path(own)
        if p.is_file() and p.suffix.lower() == ".gguf":
            return p
        if p.is_dir():
            return next(iter(sorted(p.glob("*.gguf"))), None)
        return None
    if models_dir:
        return next(iter(sorted((Path(models_dir) / FAMILY).glob("*.gguf"))), None)
    return None


def gguf_at(path: Path | str | None) -> Path | None:
    """The NemoChonk GGUF at a file or in a folder as given (no family subfolder is added): the model file, or the first
    .gguf of the folder.  None when there is none.  local_model is the same for the models folder's own nemochonk/."""
    if not path:
        return None
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return p
    if p.is_dir():
        return next(iter(sorted(p.glob("*.gguf"))), None)
    return None


def available(engine_dir: Path | None = None) -> bool:
    """Can this family run here: it is released, or the person has an engine that carries it (local_engine).  The reason
    below is for the other case; never a download source on its own."""
    return released() or local_engine(engine_dir) is not None


def availability(engine_dir: Path | None = None) -> tuple[bool, str]:
    """(can it run, the plain line for the catalog): the local engine's own words when one is here."""
    engine = local_engine(engine_dir)
    if engine is not None:
        return True, f"NemoChonk runs on the local engine build {engine.name} ({engine.parent}); no download is offered."
    if released():
        return True, UNAVAILABLE_REASON
    return False, UNAVAILABLE_REASON


def released(shipped: Path | None = None) -> bool:
    """Is NemoChonk released: the one switch in data/nemochonk-sources.json (``"released": true``).  False until the family is announced."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """The download sources in order: the config's ``nemochonk_source``, ``STRATA_NEMOCHONK_SOURCE``, then the shipped list (read only when released).  Empty today, so nothing
    is ever offered for download; never raises on a bad file."""
    env = os.environ if env is None else env
    out: list[dict] = []
    for item in ((cfg or {}).get("nemochonk_source"), env.get(SOURCE_ENV)):
        if isinstance(item, str) and item.startswith(("http://", "https://")):
            out.append({"kind": "http", "base": item.rstrip("/"), "files": {}})
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:
            for item in data.get("sources") or []:
                base = str(item.get("base") or "").rstrip("/")
                if base.startswith(("http://", "https://")):
                    out.append({"kind": item.get("kind") or "http", "base": base, "files": item.get("files") or {}})
    except (OSError, ValueError):
        pass
    return out
