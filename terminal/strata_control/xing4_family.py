"""The Xing4.0-29B-A4B family: its official GGUF file, its defaults and its sources.  Pure data and small helpers.

XingChen AGI's Xing4.0-29B-A4B is a 29B mixture of experts with 4B active: standard MLA attention,
a top-4 sigmoid router behind two dense blocks and Sinkhorn mHC.  Strata's engine reads the official
GGUF file directly (architecture ``xing4_0``, 40 blocks, SentencePiece tokenizer named ``llama``); the
Xing4 forward path is built into the NVIDIA CUDA engine (-DSTRATA_HAVE_XING4_0), not a separate program.

Only the build the port was checked against is offered: the official Q6_K file.  The engine does not
read the IQ quants of the same repository; Q4_K and Q8_0 are possible later, each after its own check.

Download source: the files are public on the model host (XingChen-AGI/Xing4.0-29B-A4B-GGUF).  The
shipped list is empty until the owner turns the family on (``data/xing4-sources.json`` with
``"released": true``); a person can still name a source with ``STRATA_XING4_SOURCE`` (a URL template
with ``{file}``, or a base URL) or put the file on disk.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FAMILY = "xing4-29b-a4b"
TITLE = "Xing4.0-29B-A4B"
BY = "XingChen AGI; the official GGUF files"
TAG = "xing4-29b-a4b-"                       # run config: strata-xing4-29b-a4b-q6_k.json
ARCH = "xing4_0"                             # the run config's "arch"; the GGUF's general.architecture
BUILD = "Q6_K"                               # the one build this port was checked against
FILE = "xing4_0-29b-{q}.gguf"                # the official repository's names: the build lowercased (q6_k)
LICENSE = "XingChen AGI's model licence: https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B"

#: {file name: (bytes, sha256)}: the official xing4_0-29b-q6_k.gguf, read on 2026-12-17 (26,876,812,000 B).
#: The hash is of the public file as downloaded from the model host; a person's own file is used by size only.
FILES: dict[str, tuple[int, str]] = {
    "xing4_0-29b-q6_k.gguf": (26_876_812_000, "e70632141b7cce3360471c83eb4d250ff6d3764f4e23a88db8cc930af52f6bba"),
}

#: The context the T4 (15 GiB) was planned around: the KV cache is small (512-latent MLA, ~26 KiB a token
#: with a q8 latent), but the experts stream from the SSD/RAM on a small card.  The engine takes --context.
DEFAULT_CONTEXT = 4096
CONTEXTS = (2048, 4096, 8192, 16384, 32768)
MAX_CONTEXT = 262144
#: The prefill chunk the port was measured with (the engine's --chunk, STRATA_XING4_CHUNK): 256 tokens keeps
#: the activation buffers inside a 15 GiB card while the experts stream.
DEFAULT_CHUNK = 256

SOURCE_ENV = "STRATA_XING4_SOURCE"           # a URL template with {file}, or a base URL (base + "/" + file)
SHOW_ENV = "STRATA_XING4_SHOW"               # "1": list the family in the menus for a test or a development build
SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "xing4-sources.json"

#: The compiled marker of a build that carries the Xing4 forward path (engine/src/xing4_gguf/run.cpp).  A build
#: without it says "no Xing4 forward path yet" in generate.cpp and does not contain this string.
ENGINE_MARKER = b"xing4_0: no --model / --native"


def file_of(build: str | None = None) -> str:
    """The official file name of a build: Q6_K -> xing4_0-29b-q6_k.gguf."""
    return FILE.format(q=str(build or BUILD).lower())


def files_of(build: str | None = None) -> list[str]:
    """The files one choice needs: the one GGUF.  (`vision` is not a parameter: this port does not read pictures.)"""
    name = file_of(build)
    if name not in FILES:
        raise KeyError(build)
    return [name]


def size_of(name: str) -> int | None:
    got = FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = FILES.get(name)
    return got[1] if got else None


def local_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The Xing4 files already in `folder` by name and pinned size (a different size is left out: it is not the published file)."""
    found: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in FILES.items():
        p = base / name
        try:
            if p.is_file() and p.stat().st_size == size:
                found[name] = p
        except OSError:
            continue
    return found


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[str]:
    """The download URL templates or bases in the order they are tried: the config's "xing4_source", the
    environment's STRATA_XING4_SOURCE, then the shipped list (only when its "released" word is true).  Empty
    when nothing is configured: the family is then offered only for files already on the disk."""
    env = os.environ if env is None else env
    out: list[str] = []
    for item in ((cfg or {}).get("xing4_source"), env.get(SOURCE_ENV)):
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:
            for item in data.get("sources") or []:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
    except (OSError, ValueError):
        pass
    return out


def released(shipped: Path | None = None) -> bool:
    """Is the family released: the one switch in data/xing4-sources.json (`"released": true`).  Not released: it is
    listed only with a source set by hand, the file on disk, or STRATA_XING4_SHOW=1 (tests / development)."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def url_of(name: str, env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> str | None:
    """The URL one file is fetched from: the first configured source, a template with {file} or a base URL; None
    when no source is configured (the shipped list is not used implicitly until the family is released)."""
    for source in sources(env=env, cfg=cfg, shipped=shipped):
        if "{file}" in source:
            return source.replace("{file}", name)
        if source.startswith(("http://", "https://", "file://")):
            return source.rstrip("/") + "/" + name
    return None


def engine_has_xing4(exe: str | os.PathLike | None) -> bool:
    """Does this engine program carry the Xing4 forward path?  Read from the file, never by starting CUDA."""
    if not exe:
        return False
    try:
        with open(exe, "rb") as stream:
            blob = stream.read()
    except OSError:
        return False
    return ENGINE_MARKER in blob
