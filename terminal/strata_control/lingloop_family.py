"""The WebBrain-LingLoop-8B-A1.3B family: its pinned GGUF builds, engine component (`strata-ling32`), defaults and helpers.

WebBrain-LingLoop-8B-A1.3B (`bailingmoe3_loop`: 24 physical layers = 18 KDA + 6 MLA, 128-expert MoE, Q-LoRA 256, looped core
layers [4..20) x 2 passes = 40 effective layers and 40 state slots) runs directly from its GGUF checkpoints on `strata-ling32`
(CUDA, HIP, Metal, SYCL) via the zero-ggml GGUF loader (`engine/src/ling32/ling32_gguf.cpp`), which transcodes routed experts
to FWHT-128 + S_K on load.

Tokenizer and chat template live inside the GGUF (`bailingmoe2` pre-tokenizer with NFC normalizer and the Bailing V3 XML tool-call
and `<think>` chat template), sharing `serve/ling32_dialect.py` and `serve/ling32_kind.py` with Ling-3.2-Air.
"""

from __future__ import annotations

import os
from pathlib import Path

FAMILY = "lingloop"
TAG = "lingloop-"
ARCH = "ling32"
SHAPE = "ling32"
COMPONENT = "strata-ling32"
EXE = "strata-ling32.exe" if os.name == "nt" else "strata-ling32"
TITLE = "WebBrain-LingLoop-8B-A1.3B"
BY = "WebBrain looped BailingMoE-v3 GGUF (direct loader on strata-ling32)"
LICENSE_NOTE = "WebBrain-LingLoop-8B-A1.3B model terms (see model card of webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF)"

GGUF_REPO = "webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF"
GGUF_REV = "d56d5d57ec98373a7db75a6a72f490e24c38e688"
GGUF_ARCHS = frozenset({"bailingmoe3_loop", "bailingmoe3"})

BUILDS = ("Q4_K_M-BF16Out", "IQ4_XS-Mixed-BF16Out", "IQ3_M-Mixed-BF16Out")
DEFAULT_BUILD = "Q4_K_M-BF16Out"
MODEL_FILES: dict[str, str] = {
    "Q4_K_M-BF16Out": "WebBrain-LingLoop-8B-A1.3B-Q4_K_M-BF16Out.gguf",
    "IQ4_XS-Mixed-BF16Out": "WebBrain-LingLoop-8B-A1.3B-IQ4_XS-Mixed-BF16Out.gguf",
    "IQ3_M-Mixed-BF16Out": "WebBrain-LingLoop-8B-A1.3B-IQ3_M-Mixed-BF16Out.gguf",
}
#: file name -> (exact bytes, sha256) at GGUF_REV
FILES: dict[str, tuple[int, str]] = {
    "WebBrain-LingLoop-8B-A1.3B-Q4_K_M-BF16Out.gguf": (
        5_133_093_984,
        "d3a42b485764e2631a20e3ba780a453877da44cb3c412849d33ca200b740ecee",
    ),
    "WebBrain-LingLoop-8B-A1.3B-IQ4_XS-Mixed-BF16Out.gguf": (
        4_947_496_256,
        "22c8edcccf45b318ea07086731cda1d1bfc237aa49ca81d96029b10297b7f455",
    ),
    "WebBrain-LingLoop-8B-A1.3B-IQ3_M-Mixed-BF16Out.gguf": (
        4_344_302_912,
        "85871ec04c03be0769949d66de9b24dbc3f3b880042893c832567782d4b2c16f",
    ),
}
BUILD_ABOUT: dict[str, str] = {
    "Q4_K_M-BF16Out": "5.1 GB GGUF (recommended: Q4_K_M weights with BF16 output head, ~7.5 GiB GPU resident at 4K context)",
    "IQ4_XS-Mixed-BF16Out": "4.9 GB GGUF (mixed IQ4_XS weights with BF16 output head, between Q4_K_M-BF16Out and IQ3_M-Mixed-BF16Out in size)",
    "IQ3_M-Mixed-BF16Out": "4.3 GB GGUF (smaller mixed IQ3_M weights with BF16 output head for 8-12 GB cards / Macs)",
}
#: the quant words a renamed file may carry (build_of_file reads them off the name before it looks at the size)
BUILD_QUANTS: dict[str, tuple[str, ...]] = {
    "Q4_K_M-BF16Out": ("q4_k_m",),
    "IQ4_XS-Mixed-BF16Out": ("iq4_xs", "iq4"),
    "IQ3_M-Mixed-BF16Out": ("iq3_m", "iq3"),
}

DEFAULT_CONTEXT = 32768
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
MAX_CONTEXT = 131072
THINKING = ("off", "on")
DEFAULT_THINKING = "off"


def build_file(build: str = DEFAULT_BUILD) -> str:
    if build not in MODEL_FILES:
        raise KeyError(build)
    return MODEL_FILES[build]


def files_of(build: str = DEFAULT_BUILD) -> list[str]:
    return [build_file(build)]


def size_of(name: str) -> int | None:
    got = FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = FILES.get(name)
    return got[1] if got else None


def model_key(build: str = DEFAULT_BUILD) -> str:
    return TAG + build.lower()


def build_of_model_name(model_name: str | None) -> str | None:
    low = str(model_name or "").strip().lower()
    if low in (FAMILY, "webbrain-lingloop-8b-a1.3b"):
        return DEFAULT_BUILD
    for b in BUILDS:
        if low in (model_key(b), b.lower()):
            return b
    return None


def build_of_file(name: str, total_bytes: int | None = None) -> str:
    low = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    for b, fn in MODEL_FILES.items():
        if low == fn.lower():
            return b
    for b, quants in BUILD_QUANTS.items():                # a renamed file that still says its quant
        if any(q in low for q in quants):
            return b
    if total_bytes is not None:                            # no quant in the name: the closest pinned size
        return min(BUILDS, key=lambda b: abs(size_of(MODEL_FILES[b]) - total_bytes))
    return DEFAULT_BUILD


def is_lingloop_model_path(path) -> bool:
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return ("lingloop" in name or "bailingmoe3" in name) and name.endswith(".gguf")


def hf_rel_path(name: str) -> str:
    """Repository-relative pinned path (`<repo>/resolve/<rev>/<file>`); only setup.py prepends a download host."""
    return f"{GGUF_REPO}/resolve/{GGUF_REV}/{name}"


def local_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    found = [folder / n for n in FILES if (folder / n).is_file()]
    if found:
        return found
    return sorted(p for p in folder.iterdir() if p.is_file() and is_lingloop_model_path(p.name))
