"""DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) family metadata, GSQ-RCO quant catalog, and companion sidecar helpers.

Single-line release flip: update `GSQ_REPO` (and `terminal/data/dsv41-sources.json`), or set `STRATA_DSV41_SOURCE`
for pre-release / local testing. Direct-GGUF loading (zero pack step), 3-format Engram auto-selection
(IQ4_NL GGUF default ~103.00 GiB -> Q8_0 GGUF -> official 1214 MXFP8 safetensors model-00047/00048 ~189.12 GiB),
DSpark-3 MoE drafter (`dspark.gguf`) ON by default with adaptive backoff, and Vision (`mmproj-Q8_0.gguf` /
`mmproj-BF16.gguf`) with CPU (0 VRAM) default on < 22 GB discrete cards and GPU default on >= 24 GB / UMA.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

FAMILY = "deepseek41"
TAG = "deepseek-v4.1-flash-"
MODEL_NAME = "DeepSeek-V4.1-Flash-1214"
ARCH = "deepseek41"
SHAPE = "dsv41"
COMPONENT = "strata-dsv41"
EXE = "strata-dsv41.exe" if os.name == "nt" else "strata-dsv41"
TITLE = "DeepSeek-V4.1-Flash-1214"
BY = "DeepSeek-AI & IST Austria DASLab (GSQ-RCO direct GGUF, Engram, DSpark-3, and Vision)"
ORIGINAL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

# ---- Single-constant HF repo configuration (1-line flip for public launch) ----
GSQ_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
GSQ_REVISION = "main"
OFFICIAL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
OFFICIAL_REVISION = "main"

# ---- GSQ-RCO 5-quant catalog (direct GGUF, no pack step) ----
GSQ_BUILDS = ("GSQ-RCO-1.25", "GSQ-RCO-1.5", "GSQ-RCO-1.75", "GSQ-RCO-2.0", "GSQ-RCO-2.25")
BUILDS = GSQ_BUILDS
ALL_BUILDS = GSQ_BUILDS
DEFAULT_BUILD = "GSQ-RCO-1.25"

GSQ_FILENAMES = {
    "GSQ-RCO-1.25": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.25.gguf",
    "GSQ-RCO-1.5": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.5.gguf",
    "GSQ-RCO-1.75": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-1.75.gguf",
    "GSQ-RCO-2.0": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-2.0.gguf",
    "GSQ-RCO-2.25": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-2.25.gguf",
}
#: Short preview filenames also recognised on disk for local adoption / pre-release testing.
SHORT_GSQ_FILENAMES = {
    "1.25.gguf": "GSQ-RCO-1.25",
    "1.5.gguf": "GSQ-RCO-1.5",
    "1.75.gguf": "GSQ-RCO-1.75",
    "2.0.gguf": "GSQ-RCO-2.0",
    "2.25.gguf": "GSQ-RCO-2.25",
}

#: Build sizes in GiB (exact model footprint and MoE expert payload; non-expert dense trunk is ~5.8 GiB).
BUILD_SIZE_GIB = {
    "GSQ-RCO-1.25": 80.7,
    "GSQ-RCO-1.5": 96.7,
    "GSQ-RCO-1.75": 112.7,
    "GSQ-RCO-2.0": 129.3,
    "GSQ-RCO-2.25": 144.8,
}
BUILD_EXPERTS_GIB = {
    "GSQ-RCO-1.25": 75.86,
    "GSQ-RCO-1.5": 91.87,
    "GSQ-RCO-1.75": 107.89,
    "GSQ-RCO-2.0": 124.21,
    "GSQ-RCO-2.25": 139.93,
}
DENSE_TRUNK_GIB = 5.8

# ---- Companions: Engram (3-format auto-select), DSpark-3 MoE drafter, Vision mmproj ----
ENGRAM_IQ4_FILE = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
ENGRAM_Q8_FILE = "DeepSeek-V4.1-Flash-1214-Engram-Q8_0.gguf"
ENGRAM_SAFETENSORS_SHARDS = (
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
)
ENGRAM_BF16_SHARDS = ENGRAM_SAFETENSORS_SHARDS  # alias kept for compatibility
ENGRAM_IQ4_BYTES = 110_595_290_400  # 103.00 GiB exact (per_layer_token_embd.weight, qt=20 IQ4_NL)
ENGRAM_IQ4_GIB = 103.00
ENGRAM_Q8_GIB = 100.8
ENGRAM_MXFP8_GIB = 189.12           # official 1214 model-00047/00048.safetensors (MXFP8)
ENGRAM_BF16_GIB = ENGRAM_MXFP8_GIB
ENGRAM_FORMAT_LABELS = {
    "iq4_nl": "IQ4_NL GGUF (103.0 GiB)",
    "q8_0": "Q8_0 GGUF (100.8 GiB)",
    "mxfp8": "Official 1214 MXFP8 safetensors (189.1 GiB, model-00047/00048)",
    "bf16": "Official 1214 MXFP8 safetensors (189.1 GiB, model-00047/00048)",
    "gguf": "Engram GGUF",
}

DSPARK_FILE = "dspark.gguf"
DSPARK_FILES = (
    DSPARK_FILE,
    "dspark-DeepSeek-V4.1-Flash-1214.gguf",
    "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf",
    "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
)
DSPARK_GIB = 7.92
DSPARK_TRUNK_GIB = 1.18

MMPROJ_FILE = "mmproj-Q8_0.gguf"
MMPROJ_BF16_FILE = "mmproj-BF16.gguf"
MMPROJ_FILES = (
    MMPROJ_FILE,
    "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
    MMPROJ_BF16_FILE,
    "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
)
VISION_FILE = MMPROJ_FILE
VISION_GIB = 0.48
VISION_BF16_GIB = 0.91
VISION_GPU_MIN_GIB = 23.5  # CPU (0 VRAM) default on < 22 GB discrete cards; GPU on >= 24 GB / UMA

#: Byte sizes for catalog download & disk planning (1 GiB = 1024^3).
_GIB = 1024 ** 3
FILE_BYTES = {
    GSQ_FILENAMES["GSQ-RCO-1.25"]: int(round(80.69 * _GIB)),
    GSQ_FILENAMES["GSQ-RCO-1.5"]: int(round(96.71 * _GIB)),
    GSQ_FILENAMES["GSQ-RCO-1.75"]: int(round(112.73 * _GIB)),
    GSQ_FILENAMES["GSQ-RCO-2.0"]: int(round(129.27 * _GIB)),
    GSQ_FILENAMES["GSQ-RCO-2.25"]: int(round(144.76 * _GIB)),
    "1.25.gguf": int(round(80.69 * _GIB)),
    "1.5.gguf": int(round(96.71 * _GIB)),
    "1.75.gguf": int(round(112.73 * _GIB)),
    "2.0.gguf": int(round(129.27 * _GIB)),
    "2.25.gguf": int(round(144.76 * _GIB)),
    ENGRAM_IQ4_FILE: ENGRAM_IQ4_BYTES,
    ENGRAM_Q8_FILE: int(round(ENGRAM_Q8_GIB * _GIB)),
    DSPARK_FILE: int(round(DSPARK_GIB * _GIB)),
    MMPROJ_FILE: int(round(VISION_GIB * _GIB)),
    MMPROJ_BF16_FILE: int(round(VISION_BF16_GIB * _GIB)),
}
MODEL_FILES = dict(GSQ_FILENAMES)

BUILD_ALIASES = {
    "1.25": "GSQ-RCO-1.25",
    "1.25BPW": "GSQ-RCO-1.25",
    "GSQ-1.25": "GSQ-RCO-1.25",
    "GSQ-RCO 1.25 BPW": "GSQ-RCO-1.25",
    "GSQ-RCO-1.25BPW": "GSQ-RCO-1.25",
    "1.5": "GSQ-RCO-1.5",
    "1.50": "GSQ-RCO-1.5",
    "1.5BPW": "GSQ-RCO-1.5",
    "1.50BPW": "GSQ-RCO-1.5",
    "GSQ-1.5": "GSQ-RCO-1.5",
    "GSQ-RCO 1.5 BPW": "GSQ-RCO-1.5",
    "GSQ-RCO-1.50": "GSQ-RCO-1.5",
    "1.75": "GSQ-RCO-1.75",
    "1.75BPW": "GSQ-RCO-1.75",
    "GSQ-1.75": "GSQ-RCO-1.75",
    "GSQ-RCO 1.75 BPW": "GSQ-RCO-1.75",
    "IST-DAS-1.75BPW": "GSQ-RCO-1.75",
    "2.0": "GSQ-RCO-2.0",
    "2.00": "GSQ-RCO-2.0",
    "2.0BPW": "GSQ-RCO-2.0",
    "2.00BPW": "GSQ-RCO-2.0",
    "GSQ-2.0": "GSQ-RCO-2.0",
    "GSQ-RCO 2.0 BPW": "GSQ-RCO-2.0",
    "GSQ-RCO-2.00": "GSQ-RCO-2.0",
    "IST-DAS-2.00BPW": "GSQ-RCO-2.0",
    "2.25": "GSQ-RCO-2.25",
    "2.25BPW": "GSQ-RCO-2.25",
    "GSQ-2.25": "GSQ-RCO-2.25",
    "GSQ-RCO 2.25 BPW": "GSQ-RCO-2.25",
    "IST-DAS-2.25BPW": "GSQ-RCO-2.25",
}

BUILD_LABELS = {
    "GSQ-RCO-1.25": "GSQ-RCO 1.25 bpw",
    "GSQ-RCO-1.5": "GSQ-RCO 1.5 bpw",
    "GSQ-RCO-1.75": "GSQ-RCO 1.75 bpw",
    "GSQ-RCO-2.0": "GSQ-RCO 2.0 bpw",
    "GSQ-RCO-2.25": "GSQ-RCO 2.25 bpw",
}

BUILD_ABOUT = {
    "GSQ-RCO-1.25": "ISTA-DASLab GSQ-RCO 1.25 bpw (80.7 GiB, direct GGUF): compact Q1_0 build for 12 GB+ GPUs with 64-96 GB RAM + hot expert VRAM pool",
    "GSQ-RCO-1.5": "ISTA-DASLab GSQ-RCO 1.5 bpw (96.7 GiB, direct GGUF): balanced quality & footprint for 12-24 GB GPUs with 96-128 GB RAM",
    "GSQ-RCO-1.75": "ISTA-DASLab GSQ-RCO 1.75 bpw (112.7 GiB, direct GGUF): high-precision build for 16-32 GB GPUs with 128 GB RAM",
    "GSQ-RCO-2.0": "ISTA-DASLab GSQ-RCO 2.0 bpw (129.3 GiB, direct GGUF): daily-driver quality for 24-32 GB GPUs with 128-192 GB RAM or UMA",
    "GSQ-RCO-2.25": "ISTA-DASLab GSQ-RCO 2.25 bpw (144.8 GiB, direct GGUF): maximum GSQ-RCO fidelity for 192 GB+ RAM, UMA, or multi-GPU rigs",
}

BUILD_CREDIT = {b: "GSQ + RCO by IST Austria DASLab, MIT" for b in GSQ_BUILDS}
LICENSE_NOTE = "MIT (DeepSeek-V4.1-Flash-1214)"

# ---- Official 1214 architecture & model-card contract ----
LAYERS = 40
HIDDEN_SIZE = 5120
ROUTED_EXPERTS = 384
ACTIVE_EXPERTS = 6
ENGRAM_LAYERS = (1, 14)
DEFAULT_CONTEXT = 131_072
MAX_CONTEXT = 1_048_576
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
PARALLEL_CHOICES = (1, 2, 4, 8)
PARALLEL_MAX = 8
DEFAULT_PARALLEL = 1

# ---- Official 1214 control tokens & sampling ----
BOS_ID = 0
EOS_ID = 1
IMAGE_TOKEN_ID = 129264
IMAGE_TOKEN_STR = "<｜deepseek_image｜>"
END_TEXTS = ("<｜end▁of▁sentence｜>",)
SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 1.0,
}
DEFAULT_THINKING = True
REASONING_LEVELS = ("none", "low", "medium", "high", "max")
DEFAULT_REASONING = "high"
REASONING_ALIASES = {
    "none": "none",
    "off": "none",
    "disabled": "none",
    "false": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}

# ---- Run config keys & env hooks ----
ENGRAM_CONFIG_KEY = "dsv41_engram"
DSPARK_CONFIG_KEY = "dsv41_dspark"
VISION_CONFIG_KEY = "dsv41_mmproj"
VISION_DEVICE_KEY = "dsv41_vision_device"
SHOW_ENV = "STRATA_DSV41_SHOW"
SOURCE_ENV = "STRATA_DSV41_SOURCE"
DEFAULT_VISION = True
DEFAULT_DSPARK = True
DEFAULT_SUFFIX = True

BACKENDS = ("cuda", "hip", "sycl", "metal")
SHIPPED_BACKENDS = {
    "windows-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False},
    "linux-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False},
    "linux-aarch64": {"cuda": True, "hip": False, "sycl": False, "metal": False},
    "macos-arm64": {"cuda": False, "hip": False, "sycl": False, "metal": True},
}
_BACKEND_LABELS = {
    "cuda": "NVIDIA CUDA",
    "hip": "AMD ROCm / HIP",
    "sycl": "Intel Arc (SYCL)",
    "metal": "Apple Silicon (Metal)",
}

_SOURCES_PATH = Path(__file__).resolve().parent.parent / "data" / "dsv41-sources.json"


def host_platform() -> str:
    import sys as _sys
    machine = os.uname().machine.lower() if hasattr(os, "uname") else os.environ.get("PROCESSOR_ARCHITECTURE", "").lower()
    arm = machine in ("arm64", "aarch64")
    if _sys.platform == "win32":
        return "windows-x86_64"
    if _sys.platform == "darwin":
        return "macos-arm64"
    return "linux-aarch64" if arm else "linux-x86_64"


def backend_of(*, hip: bool = False, darwin: bool = False, sycl: bool = False) -> str:
    if darwin:
        return "metal"
    if sycl:
        return "sycl"
    if hip:
        return "hip"
    return "cuda"


def backend_shipped(backend: str | None, platform: str | None = None) -> bool:
    be = str(backend or "cuda").lower()
    plat = "macos-arm64" if (platform is None and be == "metal") else (platform or host_platform())
    return bool(SHIPPED_BACKENDS.get(plat, {}).get(be, False))


def engine_offered(backend: str | None, feed=None, platform: str | None = None) -> bool:
    return backend_shipped(backend, platform)


def not_shipped_words(backend: str | None) -> str:
    be = str(backend or "cuda").lower()
    label = _BACKEND_LABELS.get(be, be)
    return f"DeepSeek-V4.1-Flash-1214 has no {label} engine in this release yet (Coming in a later version)."


def not_offered_words(backend: str | None, feed=None) -> str | None:
    return None if engine_offered(backend, feed) else not_shipped_words(backend)


def sources_doc() -> dict:
    try:
        return json.loads(_SOURCES_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {
            "released": True,
            "gsq_repo": GSQ_REPO,
            "gsq_revision": GSQ_REVISION,
            "official_repo": OFFICIAL_REPO,
            "official_revision": OFFICIAL_REVISION,
        }


def gsq_repo() -> str:
    doc = sources_doc()
    repo = str(doc.get("gsq_repo") or "").strip()
    return repo or GSQ_REPO


def gsq_revision() -> str:
    doc = sources_doc()
    rev = str(doc.get("gsq_revision") or "").strip()
    return rev or GSQ_REVISION


def official_repo() -> str:
    doc = sources_doc()
    repo = str(doc.get("official_repo") or "").strip()
    return repo or OFFICIAL_REPO


def official_revision() -> str:
    doc = sources_doc()
    rev = str(doc.get("official_revision") or "").strip()
    return rev or OFFICIAL_REVISION


def released() -> bool:
    return bool(sources_doc().get("released", False))


def source_override() -> str | None:
    env = (os.environ.get(SOURCE_ENV) or "").strip()
    return env or None


def hf_base(repo: str, revision: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}"


def shown(folder: Path | None = None) -> bool:
    if released() or source_override():
        return True
    if (os.environ.get(SHOW_ENV) or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if folder and Path(folder).is_dir():
        for fname in (*MODEL_FILES.values(), *SHORT_GSQ_FILENAMES):
            if (Path(folder) / fname).is_file():
                return True
    return False


def offered(folder: Path | None = None) -> bool:
    return shown(folder=folder)


def resolve_build(name: str | None) -> str | None:
    if not name:
        return None
    s = str(name).strip()
    if s in ALL_BUILDS:
        return s
    upper = s.upper()
    if upper in BUILD_ALIASES:
        return BUILD_ALIASES[upper]
    for b in ALL_BUILDS:
        if b.upper() == upper:
            return b
    return None


def build_file(build: str) -> str:
    b = resolve_build(build) or build
    if b not in MODEL_FILES:
        raise KeyError(f"unknown DeepSeek-V4.1-Flash-1214 build: {build!r}")
    return MODEL_FILES[b]


def build_of_file(path: Path | str | None) -> str | None:
    if not path:
        return None
    name = Path(str(path)).name
    low = name.lower()
    for b, fname in MODEL_FILES.items():
        if fname.lower() == low:
            return b
    if low in SHORT_GSQ_FILENAMES:
        return SHORT_GSQ_FILENAMES[low]
    m = re.search(r"(?:gsq[-_]?rco[-_]?|[-_])(1\.25|1\.50?|1\.75|2\.00?|2\.25)(?:bpw)?\.gguf$", low)
    if m:
        return resolve_build(m.group(1))
    return None


def size_of(name: str) -> int | None:
    return FILE_BYTES.get(name)


def build_repo(build: str) -> tuple[str, str, str]:
    b = resolve_build(build) or build
    if b not in GSQ_FILENAMES:
        raise KeyError(f"unknown DeepSeek-V4.1-Flash-1214 build: {build!r}")
    return gsq_repo(), gsq_revision(), GSQ_FILENAMES[b]


def urls_for(filename: str, src: str | None = None) -> list[str]:
    if src:
        return [f"{src.rstrip('/')}/{filename}"]
    override = source_override()
    if override:
        return [f"{override.rstrip('/')}/{filename}"]
    if filename in ENGRAM_BF16_SHARDS:
        return [f"{hf_base(official_repo(), official_revision())}/{filename}"]
    return [f"{hf_base(gsq_repo(), gsq_revision())}/{filename}"]


def sources(build: str) -> list[str]:
    override = source_override()
    repo, rev, fname = build_repo(build)
    if override:
        return [f"{override.rstrip('/')}/{fname}"]
    return [f"{hf_base(repo, rev)}/{fname}"]


def companion_url(filename: str) -> str:
    return urls_for(filename)[0]


def files_of(build: str, *, vision: bool = True, dspark: bool = True, engram: str | None = "iq4_nl") -> list[str]:
    out = [build_file(build)]
    if engram == "iq4_nl":
        out.append(ENGRAM_IQ4_FILE)
    elif engram == "q8_0":
        out.append(ENGRAM_Q8_FILE)
    elif engram in ("mxfp8", "bf16", "safetensors"):
        out.extend(ENGRAM_SAFETENSORS_SHARDS)
    if dspark:
        out.append(DSPARK_FILE)
    if vision:
        out.append(MMPROJ_FILE)
    return out


def is_companion_path(name: str) -> bool:
    low = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return (
        low.startswith(("dspark", "mmproj-"))
        or "engram" in low
        or low in ENGRAM_BF16_SHARDS
    )


def local_files(folder: Path | str | None) -> set[str]:
    if not folder:
        return set()
    p = Path(folder)
    if not p.is_dir():
        return set()
    known = set(FILE_BYTES) | set(DSPARK_FILES) | set(MMPROJ_FILES) | set(ENGRAM_BF16_SHARDS)
    return {f.name for f in p.iterdir() if f.is_file() and f.name in known}


def local_model_in(folder: Path | str, build: str | None = None) -> Path | None:
    p = Path(folder)
    if p.is_file():
        return p if (p.suffix.lower() == ".gguf" and not is_companion_path(p.name)) else None
    if not p.is_dir():
        return None
    if build:
        resolved = resolve_build(build)
        if resolved:
            cand = p / MODEL_FILES[resolved]
            if cand.is_file():
                return cand
            for short, bname in SHORT_GSQ_FILENAMES.items():
                if bname == resolved and (p / short).is_file():
                    return p / short
    for b in ALL_BUILDS:
        cand = p / MODEL_FILES[b]
        if cand.is_file():
            return cand
    for short in SHORT_GSQ_FILENAMES:
        cand = p / short
        if cand.is_file():
            return cand
    ggufs = [f for f in sorted(p.glob("*.gguf")) if f.is_file() and not is_companion_path(f.name)]
    return ggufs[0] if len(ggufs) == 1 else None


def detect_engram_format(path: Path | str | None) -> str | None:
    """Identify the Engram table format from a file or directory path: 'iq4_nl', 'q8_0', 'mxfp8', or 'gguf'."""
    if not path:
        return None
    p = Path(path)
    low = p.name.lower()
    if p.is_dir():
        if all((p / shard).is_file() for shard in ENGRAM_SAFETENSORS_SHARDS) or any(
            f.name.endswith(".safetensors") and ("00047" in f.name or "00048" in f.name) for f in p.iterdir() if f.is_file()
        ):
            return "mxfp8"
        return None
    if low.endswith(".safetensors"):
        return "mxfp8"
    if low.endswith(".gguf"):
        if "iq4_nl" in low or "iq4nl" in low:
            return "iq4_nl"
        if "q8_0" in low or "q8" in low:
            return "q8_0"
        return "gguf"
    return None


def engram_sidecar(
    model_path: Path | str | None,
    data_dir: Path | str | None = None,
    *,
    preferred: str | None = None,
) -> tuple[Path | None, str | None]:
    """Auto-select the best local 1214 Engram table beside the model or in `<data_dir>/models/deepseek41`.

    Priority (unless `preferred` is set to 'iq4_nl' | 'q8_0' | 'mxfp8' | 'bf16'):
      1. IQ4_NL GGUF (default when available, 103.00 GiB / 110,595,290,400 B)
      2. Q8_0 GGUF
      3. Official 1214 MXFP8 safetensors (model-00047-of-00048.safetensors + model-00048-of-00048.safetensors, 189.12 GiB)
      4. Any other `*engram*.gguf`
    Returns `(path, format)` where `format` is `'iq4_nl' | 'q8_0' | 'mxfp8' | 'gguf' | None`.
    """
    dirs: list[Path] = []
    if model_path:
        p = Path(model_path)
        base = p.parent if p.suffix else p
        dirs.append(base)
        if (base / "engram").is_dir():
            dirs.append(base / "engram")
    if data_dir:
        d = Path(data_dir) / "models" / FAMILY
        if d not in dirs:
            dirs.append(d)
        if (d / "engram").is_dir():
            dirs.append(d / "engram")

    def find_iq4() -> Path | None:
        for d in dirs:
            if not d.is_dir():
                continue
            for exact in (ENGRAM_IQ4_FILE, "engram-iq4_nl.gguf", "engram-IQ4_NL.gguf"):
                if (d / exact).is_file():
                    return d / exact
            for f in sorted(d.glob("*.gguf")):
                low = f.name.lower()
                if "engram" in low and ("iq4_nl" in low or "iq4nl" in low):
                    return f
        return None

    def find_q8() -> Path | None:
        for d in dirs:
            if not d.is_dir():
                continue
            for exact in (ENGRAM_Q8_FILE, "engram-q8_0.gguf", "engram-Q8_0.gguf"):
                if (d / exact).is_file():
                    return d / exact
            for f in sorted(d.glob("*.gguf")):
                low = f.name.lower()
                if "engram" in low and "q8_0" in low:
                    return f
        return None

    def find_safetensors() -> Path | None:
        for d in dirs:
            if not d.is_dir():
                continue
            if all((d / shard).is_file() for shard in ENGRAM_SAFETENSORS_SHARDS):
                return d
            if (d / ENGRAM_SAFETENSORS_SHARDS[0]).is_file():
                return d / ENGRAM_SAFETENSORS_SHARDS[0]
        return None

    def find_any_gguf() -> Path | None:
        for d in dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.gguf")):
                if "engram" in f.name.lower():
                    return f
        return None

    order = [
        ("iq4_nl", find_iq4),
        ("q8_0", find_q8),
        ("mxfp8", find_safetensors),
        ("gguf", find_any_gguf),
    ]
    if preferred:
        pref = str(preferred).strip().lower()
        if pref in ("bf16", "safetensors"):
            pref = "mxfp8"
        order.sort(key=lambda pair: 0 if pair[0] == pref else 1)

    for fmt, finder in order:
        got = finder()
        if got is not None:
            return got, fmt
    return None, None


def dspark_sidecar(model_path: Path | str | None, data_dir: Path | str | None = None) -> Path | None:
    """Locate a local DSpark-3 MoE drafter GGUF beside the model or in `<data_dir>/models/deepseek41`."""
    dirs: list[Path] = []
    if model_path:
        p = Path(model_path)
        dirs.append(p.parent if p.suffix else p)
    if data_dir:
        dirs.append(Path(data_dir) / "models" / FAMILY)
    for d in dirs:
        if not d.is_dir():
            continue
        for fname in DSPARK_FILES:
            cand = d / fname
            if cand.is_file():
                return cand
        for f in sorted(d.glob("*.gguf")):
            if f.name.lower().startswith("dspark"):
                return f
    return None


def mmproj_sidecar(model_path: Path | str | None, data_dir: Path | str | None = None) -> Path | None:
    """Locate a local DeepSeek-V4.1 Vision mmproj GGUF (`mmproj-Q8_0.gguf` or `mmproj-BF16.gguf`)."""
    dirs: list[Path] = []
    if model_path:
        p = Path(model_path)
        dirs.append(p.parent if p.suffix else p)
    if data_dir:
        dirs.append(Path(data_dir) / "models" / FAMILY)
    for d in dirs:
        if not d.is_dir():
            continue
        for fname in MMPROJ_FILES:
            cand = d / fname
            if cand.is_file():
                return cand
        for f in sorted(d.glob("mmproj*.gguf")):
            if f.is_file():
                return f
    return None


def vision_device(vram_gb: float | None, *, unified: bool = False, choice: str | None = None) -> str:
    """Default Vision encoder placement: CPU (0 VRAM) on < 22 GB discrete cards, GPU on >= 24 GB / UMA."""
    if choice in ("cpu", "gpu"):
        return choice
    if unified:
        return "gpu"
    try:
        v = float(vram_gb) if vram_gb is not None else 0.0
    except (TypeError, ValueError):
        v = 0.0
    return "gpu" if v >= VISION_GPU_MIN_GIB else "cpu"


def reasoning_level(word: str | None) -> str:
    if word is None or word == "":
        return DEFAULT_REASONING
    return REASONING_ALIASES.get(str(word).strip().lower(), DEFAULT_REASONING)
