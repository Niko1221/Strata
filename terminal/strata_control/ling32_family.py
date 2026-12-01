"""The Ling-3.2-Air family: its files (exact sizes and SHA-256), its engine component, its defaults and its sources.  Pure data and small helpers; the fit rule is ling32_fit.py.

inclusionAI Ling-3.2-Air (104B-A7.4B: 35 KDA + 7 MLA layers, 512-expert MoE) as Strata's own `.strata` v1.1 quantization, SQ-96.  ONE file runs on every machine (the engine
puts the experts on the card, in RAM or on the SSD by what the PC has: Mode A / B / C, ling32_fit.py), plus an optional Vision shard.  Sizes and hashes are from the P0 download
check (phaseA-tests/ling32/P0-RESULTS.md: sha256 verified on two machines).

Download sources: the model is not published.  Nothing here names a host and no key is stored: like Inkling's mirror list, the shipped list is EMPTY and a source is a base URL the
person (or the owner's feed) provides: config key "ling32_source", environment STRATA_LING32_SOURCE, or data/ling32-sources.json.  With none configured the family is offered only
for files already on the disk.  The owner decides the public hosting at release.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from strata_control import ling32_fit

FAMILY = "ling-3.2-air"
TAG = "ling-3.2-air-"                 # run config file: strata-ling-3.2-air-sq-96.json (the usual strata-<tag><model>.json)
ARCH = "ling32"                       # the run config's "arch"; serve and Control decide the engine kind by it
SHAPE = "ling32"                      # the engine component is shape `ling32`: component:strata-ling32 (strata_control/shape_engine.py)
COMPONENT = "strata-ling32"
EXE = "strata-ling32.exe" if os.name == "nt" else "strata-ling32"
TITLE = "inclusionAI Ling-3.2-Air"
BY = "Strata's own quantization of inclusionAI's model"
BUILD = "SQ-96"
VISION_FILE = "Ling-3.2-Air-Vision.strata"
MODEL_FILE = "Ling-3.2-Air-SQ-96.strata"
TOKENIZER_FILE = "tokenizer.hf.json"            # what `strata-ling32 --export-tokenizer FILE DIR` writes (with chat_template.jinja and ling32_tokens.json)
CHAT_TEMPLATE_FILE = "chat_template.jinja"
DEFAULT_CONTEXT = ling32_fit.DEFAULT_CONTEXT
CONTEXTS = ling32_fit.CONTEXTS
MAX_CONTEXT = ling32_fit.MAX_CONTEXT
#: Thinking is OFF unless asked for (P1: the template itself turns it on when the variable is missing, so every render passes the flag).  `--thinking on|off` sets the default
#: of the start, and a request can still ask the other way (enable_thinking / reasoning_effort).
THINKING = ("off", "on")
DEFAULT_THINKING = "off"
#: Speculative decoding (DFly) is OFF and hidden: P3 measured no consistent gain (0.60-1.08x) with the shipped drafter.  The word exists for `--spec dfly` by hand only.
DEFAULT_DRAFTER = "off"
DRAFTERS = ("off", "dfly")
#: The tiers a person can name (`--tier`), and what each is for.
TIERS = ("auto", "A", "B", "C")
TIER_ABOUT = {"auto": "Strata chooses from your video memory, RAM and disk", "A": "everything in video memory (a card of about 88 GB or more, or a big shared-memory PC)",
              "B": "the hot experts in video memory, the rest in RAM", "C": "hot experts in video memory, a warm part in RAM, the rest read from the SSD (slow)"}
#: Images are on by default (coordinator, 2026-12-01: picture input works on the real model, L32-VISION): the Vision shard (Ling-3.2-Air-Vision.strata, 869,351,424 B, the qwen3_moe_vit
#: encoder + projector) is in the default download set and its path is in the engine's arguments (`--vision FILE`).  The engine says whether it reads pictures (`--info FILE --kv`:
#: images=1, and `images=1 vision=cpu|gpu` in its INFO line at the start); an engine that does not starts without the option with one log line (serve/ling32_kind.py), never a failed start.
DEFAULT_VISION = True
#: `--vision-device auto|cpu|gpu` of the engine: auto = the GPU encoder on a card of 24 GiB or more, the CPU encoder below (the encoder's weights are 829 MiB either way).  The launcher's
#: `--vision gpu|cpu` writes it; `on` leaves the engine's own choice.
VISION_DEVICES = ("auto", "cpu", "gpu")
#: the placeholder tokens the template writes for a picture: <|vision_start|> 157158, <|image_pad|> 157157, <|vision_end|> 157159.  The prompt holds ONE pad per picture; the engine reads
#: the file, resizes it, encodes it and expands the pad to its embeddings (and puts the newline after <|vision_end|> that the model's processor adds).
IMAGE_PAD_ID, VISION_START_ID, VISION_END_ID = 157157, 157158, 157159
BACKENDS = ("cuda",)                  # engine backends that exist today; the others follow (HIP, Metal, SYCL: P4)

#: file name -> (bytes, sha256)
FILES = {
    MODEL_FILE: (86_845_456_384, "856c29768eda280d7a2b29e593e8c74188d6e4b34aab73bc698a47e14fb06be1"),
    VISION_FILE: (869_351_424, "e09f3f9e259f23ef19c2f3a9a0043b19eade26eb491baebd623d02588fe02709"),
}
BUILD_ABOUT = {BUILD: "the one build, reads pictures too: runs on any PC with an NVIDIA card; how fast depends on how much of it fits your video memory and RAM (the rest is read from the SSD)"}
LICENSE_NOTE = "inclusionAI's base model terms (the model card of inclusionAI/Ling-3.2-air)"


def build_file(build: str = BUILD) -> str:
    if build != BUILD:
        raise KeyError(build)
    return MODEL_FILE


def files_of(build: str | None = None, vision: bool = DEFAULT_VISION) -> list[str]:
    """The files one choice needs, in download order: the model, the Vision shard when wanted.  (`build` is there so the call reads like the other families' files_of(build, vision).)"""
    if build not in (None, BUILD):
        raise KeyError(build)
    return [MODEL_FILE] + ([VISION_FILE] if vision else [])


def size_of(name: str) -> int | None:
    got = FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = FILES.get(name)
    return got[1] if got else None


def model_key(build: str = BUILD) -> str:
    """"SQ-96" -> the lower-case model id in a config's model_name: ling-3.2-air-sq-96."""
    return TAG + build.lower()


def build_of_model_name(model_name: str | None) -> str | None:
    """"ling-3.2-air-sq-96" -> "SQ-96", None for any other model."""
    low = str(model_name or "").lower()
    return BUILD if low in (model_key(), FAMILY) else None


def is_ling_model_path(path) -> bool:
    """True when a path names a Ling-3.2-Air `.strata` file (any build or Vision shard)."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.startswith("ling-3.2-air") and name.endswith(".strata")


# ---- download sources (empty by default; the owner decides the hosting) ----

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "ling32-sources.json"
SOURCE_ENV = "STRATA_LING32_SOURCE"


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """The download sources in the order they are tried: the config's "ling32_source", the environment's STRATA_LING32_SOURCE (a base URL), then the shipped list (empty).  Each
    is {"kind": "http", "base": url, "files": {name: [urls]}?}.  A file nobody lists falls back to base + "/" + name.  Empty when nothing is configured: the family is then offered
    only for files already on the disk.  Never raises on a bad file."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("ling32_source"))
    if env.get(SOURCE_ENV):
        out += _normalise(env[SOURCE_ENV])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        out += _normalise(data.get("sources") if isinstance(data, dict) else data)
    except (OSError, ValueError):
        pass
    return out


def _normalise(item) -> list[dict]:
    if isinstance(item, str):
        return [{"kind": "http", "base": item.rstrip("/"), "files": {}}] if item.startswith(("http://", "https://")) else []
    if isinstance(item, dict):
        base = str(item.get("base") or "").rstrip("/")
        files = item.get("files") if isinstance(item.get("files"), dict) else {}
        if base.startswith(("http://", "https://")) or files:
            return [{"kind": "http", "base": base, "files": files}]
        return []
    if isinstance(item, list):
        return [x for sub in item for x in _normalise(sub)]
    return []


def urls_for(name: str, source: dict) -> list[str]:
    """The URLs of one file at one source."""
    listed = (source.get("files") or {}).get(name)
    if listed:
        return [listed] if isinstance(listed, str) else list(listed)
    base = source.get("base") or ""
    return [f"{base}/{name}"] if base else []


def local_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The Ling files that are already in `folder` (by name; a size that is not the pinned one is left out): the family is offered for these even with no source."""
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
