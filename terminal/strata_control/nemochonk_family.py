"""The NemoChonk-Nano-95B-A7B family: its name, its one file, its sources, and why it is listed but cannot run.

AtomicChat's NemoChonk-Nano-95B-A7B-Preview-Uncensored (GGUF architecture ``nemochonk``: a hybrid
Mamba/GDN + full-attention stack with hyper-connections, a sparse-attention indexer and a latent MoE).
The Strata engine reads and checks its metadata and tensor layout (engine/include/strata/artifact/
gguf_reader.hpp, engine/include/strata/core/family_layout.hpp), but no runner computes it yet: the
family is listed with UNAVAILABLE_REASON and is never offered for install.  data/nemochonk-sources.json
holds the source list and the release switch (``released``), false until an engine exists.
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
LICENSE_NOTE = ("Mistral 5 Ecosystem Open Weight License: "
                "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF")
#: Shown beside the family everywhere it is listed (setup, the Terminal, the app) instead of a size list.
UNAVAILABLE_REASON = "NemoChonk has no Strata engine yet: its model file is recognised, but it cannot run"
UNAVAILABLE_ADVICE = "use a model this Strata version runs (strata --families lists them); the NemoChonk engine comes in a later version"

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "nemochonk-sources.json"
SOURCE_ENV = "STRATA_NEMOCHONK_SOURCE"


def released(shipped: Path | None = None) -> bool:
    """Is NemoChonk released: the one switch in data/nemochonk-sources.json (``"released": true``).  False today: no engine runs it."""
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
