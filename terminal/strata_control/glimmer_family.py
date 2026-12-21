"""Meta Muse-Glimmer 1.5 30B (`strata-glimmer`) family metadata, quant catalog, and source helpers.

Ordering policy: ISTA-DASLab (GSQ-RCO) -> Unsloth -> Meta official INT4-Q4_K.
Single-line release flip: update `GSQ_REPO` (and `terminal/data/glimmer-sources.json`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FAMILY = "glimmer"
TAG = "glimmer-"
MODEL_NAME = "Muse-Glimmer-1.5-30B"
ARCH = "muse-glimmer"
SHAPE = "glimmer"
COMPONENT = "strata-glimmer"
EXE = "strata-glimmer.exe" if os.name == "nt" else "strata-glimmer"
TITLE = "Meta Muse-Glimmer 1.5 30B"
BY = "Meta Superintelligence Labs (GSQ-RCO, Unsloth, and Meta official GGUF packs)"
ORIGINAL_REPO = "meta-models/Muse-Glimmer-1.5-30B"

# ---- Single-place HF repo configuration ----
GSQ_REPO = "ca92cfea/tmp-dec-26-muse"  # release flip: replace with public repo URL
GSQ_REVISION = "e99b48ffd321dec929bb1ab7886468332db999dc"
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
UNSLOTH_REVISION = "3fd47b689ebdc2e160b537717cae869a85e1811a"
COMPANION_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
COMPANION_REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"

# ---- GSQ-RCO 4-pack (ISTA-DASLab, primary recommended tier) ----
GSQ_BUILDS = ("GSQ-RCO-2.5", "GSQ-RCO-2.75", "GSQ-RCO-3.0", "GSQ-RCO-3.25")
GSQ_FILENAMES = {
    "GSQ-RCO-2.5": "2.5.gguf",
    "GSQ-RCO-2.75": "2.75.gguf",
    "GSQ-RCO-3.0": "3.0.gguf",
    "GSQ-RCO-3.25": "3.25.gguf",
}
GSQ_FILES = {
    "2.5.gguf": (10_989_277_536, "2ad4e4bb40b3c44252bde5b238e32e053d8b84e620349af0b8fef2ee225540a8"),
    "2.75.gguf": (11_805_729_120, "78711220df6af32cb1cab769d7304132983660f74debf8588829c598ca2c75c3"),
    "3.0.gguf": (12_627_775_072, "6425add6653fcff182bd0dec87b5e47935e4a7b5d96d97afd2f50303d97af660"),
    "3.25.gguf": (13_442_362_976, "2fa3bab6ca626ffb2547f0017ffd635b9b6ee3fbda1a3d967cd38e9f98ad3418"),
}

# ---- Unsloth dynamic & standard GGUFs (verified from unsloth/Muse-Glimmer-1.5-30B-GGUF) ----
UNSLOTH_PRIMARY_BUILDS = ("NVFP4", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0", "BF16")
UNSLOTH_EXTENDED_BUILDS = (
    "UD-Q5_K_L",
    "UD-Q5_K_M",
    "UD-Q3_K_XL",
    "UD-IQ3_M",
    "UD-IQ3_XXS",
    "UD-Q2_K_XL",
    "UD-IQ2_M",
    "UD-IQ2_XS",
    "UD-IQ2_XXS",
)
UNSLOTH_BUILDS = UNSLOTH_PRIMARY_BUILDS + UNSLOTH_EXTENDED_BUILDS
UNSLOTH_FILENAMES = {
    "NVFP4": "Muse-Glimmer-1.5-30B-NVFP4.gguf",
    "UD-Q4_K_XL": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    "UD-Q5_K_XL": "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf",
    "UD-Q5_K_L": "Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf",
    "UD-Q5_K_M": "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf",
    "UD-Q6_K_XL": "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf",
    "Q8_0": "Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "BF16": "Muse-Glimmer-1.5-30B-BF16.gguf",
    "UD-IQ4_XS": "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
    "UD-Q3_K_XL": "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf",
    "UD-IQ3_M": "Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf",
    "UD-IQ3_XXS": "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
    "UD-Q2_K_XL": "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf",
    "UD-IQ2_M": "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf",
    "UD-IQ2_XS": "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf",
    "UD-IQ2_XXS": "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
}
UNSLOTH_FILE_BYTES = {
    "Muse-Glimmer-1.5-30B-NVFP4.gguf": 16_358_746_144,
    "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf": 15_686_273_120,
    "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf": 21_777_060_128,
    "Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf": 19_768_552_224,
    "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf": 19_194_299_168,
    "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf": 26_245_435_936,
    "Muse-Glimmer-1.5-30B-Q8_0.gguf": 29_612_982_336,
    "Muse-Glimmer-1.5-30B-BF16.gguf": 55_725_521_120,
    "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf": 15_678_766_368,
    "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf": 14_115_152_160,
    "Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf": 13_354_025_248,
    "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf": 13_124_419_872,
    "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf": 12_439_331_104,
    "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf": 12_251_578_656,
    "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf": 11_508_309_792,
    "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf": 10_740_580_128,
}
#: Friendly aliases (e.g. if a user asks for UD-Q4_K_M or UD-Q8_K_XL, map to the published Unsloth pack)
BUILD_ALIASES = {
    "2.5": "GSQ-RCO-2.5",
    "2.75": "GSQ-RCO-2.75",
    "3.0": "GSQ-RCO-3.0",
    "3.25": "GSQ-RCO-3.25",
    "UD-Q4_K_M": "UD-Q4_K_XL",
    "Q4_K_M": "UD-Q4_K_XL",
    "UD-Q8_K_XL": "Q8_0",
    "Q8_K_XL": "Q8_0",
}

# ---- Meta official target + shared DFlash-2 & ViT-G/14 companions ----
META_BUILDS = ("INT4-Q4_K",)
META_FILENAMES = {"INT4-Q4_K": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"}
META_FILE_BYTES = {
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": 15_686_273_440,
    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": 1_883_980_192,
    "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf": 1_664_293_760,
}

DFLASH_FILE = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DFLASH_FILES = (
    DFLASH_FILE,
    "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf",
    "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "dflash-Muse-Glimmer-1.5-30B-BF16.gguf",
)
MMPROJ_FILE = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
MMPROJ_FILES = (
    MMPROJ_FILE,
    "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
)

#: Ordered catalog: ISTA-DASLab GSQ-RCO -> Unsloth -> Meta official
BUILDS = GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS
ALL_BUILDS = GSQ_BUILDS + UNSLOTH_BUILDS + META_BUILDS
DEFAULT_BUILD = "GSQ-RCO-3.25"

MODEL_FILES = {**GSQ_FILENAMES, **UNSLOTH_FILENAMES, **META_FILENAMES}
FILE_BYTES = {
    **{k: v[0] for k, v in GSQ_FILES.items()},
    **UNSLOTH_FILE_BYTES,
    **META_FILE_BYTES,
}

BUILD_ABOUT = {
    "GSQ-RCO-2.5": "ISTA-DASLab GSQ-RCO 2.5 bpw (10.23 GiB): fits 12 GB GPUs cleanly and runs hybrid CPU+GPU FFN on 8-10 GB cards",
    "GSQ-RCO-2.75": "ISTA-DASLab GSQ-RCO 2.75 bpw (10.99 GiB): higher precision compact build for 12-16 GB cards",
    "GSQ-RCO-3.0": "ISTA-DASLab GSQ-RCO 3.0 bpw (11.76 GiB): full GPU + DFlash-2 on 16 GB cards (98.13% Golden-36 top-1)",
    "GSQ-RCO-3.25": "ISTA-DASLab GSQ-RCO 3.25 bpw (12.52 GiB): recommended 16-24 GB all-round build with DFlash-2 (KL 0.0097)",
    "NVFP4": "Unsloth NVFP4 (15.24 GiB): Blackwell native FP4 Tensor Core pack (98.91% Golden-36 top-1, KL 0.0041)",
    "UD-Q4_K_XL": "Unsloth Dynamic Q4_K_XL (14.61 GiB): 4-bit dynamic quant for 20-24 GB cards (98.83% top-1, KL 0.0063)",
    "UD-IQ4_XS": "Unsloth Dynamic IQ4_XS (14.60 GiB): compact 4-bit importance-matrix dynamic quant for 16-24 GB cards",
    "UD-Q5_K_XL": "Unsloth Dynamic Q5_K_XL (20.28 GiB): 5-bit dynamic quant for 24-32 GB cards",
    "UD-Q6_K_XL": "Unsloth Dynamic Q6_K_XL (24.44 GiB): near-lossless 6-bit build for 32 GB+ cards (99.70% top-1, KL 0.00034)",
    "Q8_0": "Unsloth Q8_0 (27.58 GiB): 8-bit reference-tier quant for 32 GB+ / UMA systems",
    "BF16": "Unsloth BF16 (51.90 GiB): full bfloat16 weights for 64-128 GB UMA / multi-GPU rigs",
    "INT4-Q4_K": "Meta official QAD INT4-Q4_K (14.61 GiB): official Meta quantized GGUF release",
}
for _ext in UNSLOTH_EXTENDED_BUILDS:
    _gib = UNSLOTH_FILE_BYTES[UNSLOTH_FILENAMES[_ext]] / (1024 ** 3)
    BUILD_ABOUT[_ext] = f"Unsloth Dynamic {_ext} ({_gib:.2f} GiB): community Muse-Glimmer 1.5 GGUF pack"

LICENSE_NOTE = "Apache-2.0 (+ Meta Muse Glimmer 1.5 USAGE_POLICY.md)"

# ---- Architecture & contract constants (MODEL-CARD-AUDIT.md) ----
LAYERS = 52
LOCAL_LAYERS = 39
GLOBAL_LAYERS = 13
HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
SLIDING_WINDOW = 2048
VOCAB = 202_048
DEFAULT_CONTEXT = 131_072
MAX_CONTEXT = 1_048_576
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
PARALLEL_CHOICES = (1, 2, 4, 8, 16, 32, 64)
PARALLEL_MAX = 64
DEFAULT_PARALLEL = 1

# ---- Control token IDs (official tokenizer.json) ----
BOS_ID = 200_000
EOS_ID = 200_001
EOM_ID = 200_007  # NEVER a stop token!
EOT_ID = 200_008
PAD_ID = 200_018
START_ID = 200_022
MESSAGE_ID = 200_023
IMAGE_START_ID = 200_080
IMAGE_END_ID = 200_081
IMAGE_ID = 200_090
VIDEO_ID = 200_091
PATCH_ID = 200_092
MASK_ID = 201_818
END_TEXTS = ("<|end_of_text|>", "<|eot|>")

# ---- Official model-card sampling & reasoning effort ----
SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
}
REASONING_LEVELS = ("low", "medium", "high", "xhigh")
DEFAULT_REASONING = "xhigh"
REASONING_STRENGTH = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
REASONING_ALIASES = {
    "low": "low",
    "minimal": "low",
    "none": "low",
    "off": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
}

VISION_CONFIG_KEY = "glimmer_mmproj"
VISION_DEVICE_KEY = "glimmer_vision_device"
DRAFT_CONFIG_KEY = "glimmer_draft"
VISION_FILE = MMPROJ_FILE
VISION_GIB = 1.55
DFLASH_GIB = 1.75
VISION_GPU_MIN_GIB = 23.5
SHOW_ENV = "STRATA_GLIMMER_SHOW"
SOURCE_ENV = "STRATA_GLIMMER_SOURCE"
KV_FORMATS = ("auto", "fp16", "q8_0", "q5_0", "q4_1", "nvfp4", "q4_0")
DEFAULT_KV = "auto"
DEFAULT_VISION = True
DEFAULT_DFLASH = True

BACKENDS = ("cuda", "hip", "sycl", "metal")
SHIPPED_BACKENDS = {
    "windows-x86_64": {"cuda": True, "hip": False, "sycl": False, "metal": False},
    "linux-x86_64": {"cuda": True, "hip": False, "sycl": False, "metal": False},
    "linux-aarch64": {"cuda": True, "hip": False, "sycl": False, "metal": False},
    "macos-arm64": {"cuda": False, "hip": False, "sycl": False, "metal": False},
}
_BACKEND_LABELS = {
    "cuda": "NVIDIA CUDA",
    "hip": "AMD ROCm / HIP",
    "sycl": "Intel Arc (SYCL)",
    "metal": "Apple Silicon (Metal)",
}

_SOURCES_PATH = Path(__file__).resolve().parent.parent / "data" / "glimmer-sources.json"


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
    plat = platform or host_platform()
    return bool(SHIPPED_BACKENDS.get(plat, {}).get(be, False))


def engine_offered(backend: str | None, feed=None, platform: str | None = None) -> bool:
    return backend_shipped(backend, platform)


def not_shipped_words(backend: str | None) -> str:
    be = str(backend or "cuda").lower()
    label = _BACKEND_LABELS.get(be, be)
    return f"Meta Muse-Glimmer 1.5 30B has no {label} engine in this release yet (Coming in a later version)."


def not_offered_words(backend: str | None, feed=None) -> str | None:
    return None if engine_offered(backend, feed) else not_shipped_words(backend)


def build_file(build: str) -> str:
    b = resolve_build(build) or build
    if b not in MODEL_FILES:
        raise KeyError(f"unknown Muse-Glimmer build: {build!r}")
    return MODEL_FILES[b]


def build_of_file(path: Path | str | None) -> str | None:
    if not path:
        return None
    name = Path(str(path)).name
    low = name.lower()
    for b, fname in MODEL_FILES.items():
        if fname.lower() == low:
            return b
    return None


def size_of(name: str) -> int | None:
    return FILE_BYTES.get(name)


def files_of(build: str, vision: bool = True, dflash: bool = True) -> list[str]:
    out = [build_file(build)]
    if vision:
        out.append(MMPROJ_FILE)
    if dflash:
        out.append(DFLASH_FILE)
    return out


def local_files(folder: Path | str | None) -> set[str]:
    if not folder:
        return set()
    p = Path(folder)
    if not p.is_dir():
        return set()
    known = set(FILE_BYTES) | set(DFLASH_FILES) | set(MMPROJ_FILES)
    return {f.name for f in p.iterdir() if f.is_file() and f.name in known}


def local_model_in(folder: Path | str, build: str | None = None) -> Path | None:
    p = Path(folder)
    if p.is_file():
        return p if (p.suffix.lower() == ".gguf" and not is_companion_path(p.name)) else None
    if not p.is_dir():
        return None
    if build:
        resolved = resolve_build(build)
        if resolved and (p / MODEL_FILES[resolved]).is_file():
            return p / MODEL_FILES[resolved]
    for b in ALL_BUILDS:
        cand = p / MODEL_FILES[b]
        if cand.is_file():
            return cand
    ggufs = [f for f in sorted(p.glob("*.gguf")) if f.is_file() and not is_companion_path(f.name)]
    return ggufs[0] if len(ggufs) == 1 else None


def vision_device(vram_gb: float | None, *, unified: bool = False, choice: str | None = None) -> str:
    if choice in ("cpu", "gpu"):
        return choice
    if unified:
        return "gpu"
    try:
        v = float(vram_gb) if vram_gb is not None else 0.0
    except (TypeError, ValueError):
        v = 0.0
    return "gpu" if v >= VISION_GPU_MIN_GIB else "cpu"


def urls_for(filename: str, src: str | None = None) -> list[str]:
    if src:
        return [f"{src.rstrip('/')}/{filename}"]
    override = source_override()
    if override:
        return [f"{override.rstrip('/')}/{filename}"]
    for b, fname in GSQ_FILENAMES.items():
        if fname == filename:
            return [f"https://huggingface.co/{gsq_repo()}/resolve/main/{filename}"]
    for b, fname in UNSLOTH_FILENAMES.items():
        if fname == filename:
            return [f"https://huggingface.co/{UNSLOTH_REPO}/resolve/main/{filename}"]
    return [f"https://huggingface.co/{COMPANION_REPO}/resolve/main/{filename}"]


def resolve_build(name: str | None) -> str | None:
    """Resolve canonical build ID from an alias or case-insensitive build name."""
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


def build_repo(build: str) -> tuple[str, str, str]:
    """Return `(repo, revision, filename)` for a canonical build ID."""
    b = resolve_build(build) or build
    if b in GSQ_FILENAMES:
        return gsq_repo(), GSQ_REVISION, GSQ_FILENAMES[b]
    if b in UNSLOTH_FILENAMES:
        return UNSLOTH_REPO, UNSLOTH_REVISION, UNSLOTH_FILENAMES[b]
    if b in META_FILENAMES:
        return COMPANION_REPO, COMPANION_REVISION, META_FILENAMES[b]
    raise KeyError(f"unknown Muse-Glimmer build: {build!r}")


def reasoning_level(word: str | None) -> str:
    if not word:
        return DEFAULT_REASONING
    return REASONING_ALIASES.get(str(word).strip().lower(), DEFAULT_REASONING)


def sources_doc() -> dict:
    try:
        return json.loads(_SOURCES_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"released": False, "gsq_repo": GSQ_REPO}


def gsq_repo() -> str:
    doc = sources_doc()
    repo = str(doc.get("gsq_repo") or "").strip()
    return repo or GSQ_REPO


def released() -> bool:
    return bool(sources_doc().get("released", False))


def source_override() -> str | None:
    env = (os.environ.get("STRATA_GLIMMER_SOURCE") or "").strip()
    return env or None


def shown(folder: Path | None = None) -> bool:
    if released() or source_override():
        return True
    if (os.environ.get("STRATA_GLIMMER_SHOW") or "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if folder and Path(folder).is_dir():
        for fname in MODEL_FILES.values():
            if (Path(folder) / fname).is_file():
                return True
    return False


def sources(build: str) -> list[str]:
    """Download URLs in priority order for `build`."""
    override = source_override()
    repo, _rev, fname = build_repo(build)
    if override:
        return [f"{override.rstrip('/')}/{fname}"]
    return [f"https://huggingface.co/{repo}/resolve/main/{fname}"]


def companion_url(filename: str) -> str:
    override = source_override()
    if override:
        return f"{override.rstrip('/')}/{filename}"
    return f"https://huggingface.co/{COMPANION_REPO}/resolve/main/{filename}"


def dflash_sidecar(model_path: Path | str | None, data_dir: Path | str | None = None) -> Path | None:
    """Locate a local DFlash-2 drafter GGUF beside the model or in `<data_dir>/models/glimmer`."""
    dirs: list[Path] = []
    if model_path:
        p = Path(model_path)
        dirs.append(p.parent if p.suffix else p)
    if data_dir:
        dirs.append(Path(data_dir) / "models" / FAMILY)
    for d in dirs:
        if not d.is_dir():
            continue
        for fname in DFLASH_FILES:
            cand = d / fname
            if cand.is_file():
                return cand
    return None


def mmproj_sidecar(model_path: Path | str | None, data_dir: Path | str | None = None) -> Path | None:
    """Locate a local ViT-G/14 mmproj GGUF beside the model or in `<data_dir>/models/glimmer`."""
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
    return None


def is_companion_path(name: str) -> bool:
    low = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return low.startswith(("dflash-", "mmproj-"))
