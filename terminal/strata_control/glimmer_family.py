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
GSQ_REPO = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
GSQ_REVISION = "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1"
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
UNSLOTH_REVISION = "3fd47b689ebdc2e160b537717cae869a85e1811a"
COMPANION_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
COMPANION_REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"

# ---- GSQ-RCO 4-pack + companions (ISTA-DASLab, primary recommended tier) ----
GSQ_BUILDS = ("GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
GSQ_FILENAMES = {
    "GSQ-RCO-IQ2_XS": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf",
    "GSQ-RCO-IQ2_S": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf",
    "GSQ-RCO-IQ3_XXS": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "GSQ-RCO-IQ3_S": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf",
}
#: Exact byte sizes and LFS SHA-256 digests from ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF @ GSQ_REVISION.
GSQ_FILES = {
    "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf": (10_989_277_440, "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484"),
    "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf": (11_805_729_024, "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0"),
    "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf": (12_627_774_976, "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"),
    "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf": (13_442_362_880, "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5"),
    "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf": (1_645_665_280, "c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076"),
    "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf": (2_055_298_080, "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107"),
    "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf": (3_852_786_720, "e2d4f01783e217eae84af452d05ffbaf069dedd753752cdf75d47b3f607867a1"),
}
#: Legacy preview filenames still recognised on disk for local adoption.
LEGACY_GSQ_FILENAMES = {
    "2.5.gguf": "GSQ-RCO-IQ2_XS",
    "2.75.gguf": "GSQ-RCO-IQ2_S",
    "3.0.gguf": "GSQ-RCO-IQ3_XXS",
    "3.25.gguf": "GSQ-RCO-IQ3_S",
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
UNSLOTH_FILES = {
    "Muse-Glimmer-1.5-30B-NVFP4.gguf": (16_358_746_144, "5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24"),
    "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf": (15_686_273_120, "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"),
    "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf": (21_777_060_128, "875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54"),
    "Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf": (19_768_552_224, "4f458a45a6bf5e9d58652ec482935ea43933432d017cec881510059433507ca4"),
    "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf": (19_194_299_168, "522167651d54599f1531eff28071d08617be6128256eb2079afae07f0662f349"),
    "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf": (26_245_435_936, "0ebdc4f468f57a18a26afb9bb1d62cef9afb8d98d88c2dc669a6632412606bfc"),
    "Muse-Glimmer-1.5-30B-Q8_0.gguf": (29_612_982_336, "3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f"),
    "Muse-Glimmer-1.5-30B-BF16.gguf": (55_725_521_120, "f370c4c7b51cf69b9e53070555a724067efb1e11ac64b324cc17e802dd953e87"),
    "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf": (15_678_766_368, "99ffe674d68fe1fa100f27b635cf7f75387f08a1660accad96a27609b89f412b"),
    "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf": (14_115_152_160, "8a52c27e22b8b87391d601a379ba122d27dc7e23b97ac7a477e85ea34cf8e5e0"),
    "Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf": (13_354_025_248, "35f3b01dde6e168d973ce8af4b6a7495acd92c4d05eb116af53f991168e71595"),
    "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf": (13_124_419_872, "918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1"),
    "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf": (12_439_331_104, "757a054e63a25605232c29a333909737d67536b99e1ba04416fdcd706ce95b26"),
    "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf": (12_251_578_656, "83973dd66f8775abfddc37c5cf19c84be5e5834fd07ae50c1cfbe0dcfacd5043"),
    "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf": (11_508_309_792, "156983ef904295d7f4d729ea319eb59c305b182d9c58dd7659a256675c2b8909"),
    "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf": (10_740_580_128, "e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339"),
}
UNSLOTH_FILE_BYTES = {k: v[0] for k, v in UNSLOTH_FILES.items()}
#: Friendly aliases (bpw shorthand 2.5/2.75/3.0/3.25, legacy GSQ-RCO-2.5..3.25, short IQ IDs, and Unsloth aliases)
BUILD_ALIASES = {
    "2.5": "GSQ-RCO-IQ2_XS",
    "2.50": "GSQ-RCO-IQ2_XS",
    "GSQ-RCO-2.5": "GSQ-RCO-IQ2_XS",
    "IQ2_XS": "GSQ-RCO-IQ2_XS",
    "2.75": "GSQ-RCO-IQ2_S",
    "GSQ-RCO-2.75": "GSQ-RCO-IQ2_S",
    "IQ2_S": "GSQ-RCO-IQ2_S",
    "3.0": "GSQ-RCO-IQ3_XXS",
    "3.00": "GSQ-RCO-IQ3_XXS",
    "GSQ-RCO-3.0": "GSQ-RCO-IQ3_XXS",
    "IQ3_XXS": "GSQ-RCO-IQ3_XXS",
    "3.25": "GSQ-RCO-IQ3_S",
    "3.24": "GSQ-RCO-IQ3_S",
    "GSQ-RCO-3.25": "GSQ-RCO-IQ3_S",
    "IQ3_S": "GSQ-RCO-IQ3_S",
    "UD-Q4_K_M": "UD-Q4_K_XL",
    "Q4_K_M": "UD-Q4_K_XL",
    "UD-Q8_K_XL": "Q8_0",
    "Q8_K_XL": "Q8_0",
}

# ---- Meta official target + legacy Meta companions ----
META_BUILDS = ("INT4-Q4_K",)
META_FILENAMES = {"INT4-Q4_K": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"}
META_FILES = {
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": (15_686_273_440, "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": (1_883_980_192, "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"),
    "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf": (1_664_293_760, "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"),
}
META_FILE_BYTES = {k: v[0] for k, v in META_FILES.items()}

# ---- Default DFlash-2 & Vision companions (hosted in ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) ----
DFLASH_FILE = "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
DFLASH_FILES = (
    DFLASH_FILE,
    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf",
    "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "dflash-Muse-Glimmer-1.5-30B-BF16.gguf",
)
MMPROJ_FILE = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
MMPROJ_BF16_FILE = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
MMPROJ_FILES = (
    MMPROJ_FILE,
    MMPROJ_BF16_FILE,
    "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
    "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
)

#: Ordered catalog: ISTA-DASLab GSQ-RCO -> Unsloth -> Meta official
BUILDS = GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS
ALL_BUILDS = GSQ_BUILDS + UNSLOTH_BUILDS + META_BUILDS
DEFAULT_BUILD = "GSQ-RCO-IQ3_S"

MODEL_FILES = {**GSQ_FILENAMES, **UNSLOTH_FILENAMES, **META_FILENAMES}
FILE_PINS = {**GSQ_FILES, **UNSLOTH_FILES, **META_FILES}
FILE_BYTES = {
    **{k: v[0] for k, v in GSQ_FILES.items()},
    **UNSLOTH_FILE_BYTES,
    **META_FILE_BYTES,
}

BUILD_ABOUT = {
    "GSQ-RCO-IQ2_XS": "ISTA-DASLab GSQ-RCO IQ2_XS (2.50 bpw, 10.23 GiB, 95.9% recovery): fits 12 GB GPUs cleanly and runs hybrid CPU+GPU FFN on 8-10 GB cards",
    "GSQ-RCO-IQ2_S": "ISTA-DASLab GSQ-RCO IQ2_S (2.75 bpw, 10.99 GiB, 98.1% recovery): higher precision compact build for 12-16 GB cards",
    "GSQ-RCO-IQ3_XXS": "ISTA-DASLab GSQ-RCO IQ3_XXS (3.00 bpw, 11.76 GiB, 99.7% recovery): full GPU + DFlash-2 on 16 GB cards",
    "GSQ-RCO-IQ3_S": "ISTA-DASLab GSQ-RCO IQ3_S (3.24 bpw, 12.52 GiB, 98.8% recovery): recommended 16-24 GB all-round build with DFlash-2",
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

BUILD_CREDIT = {
    **{b: "GSQ + RCO by IST Austria DASLab, Apache-2.0" for b in GSQ_BUILDS},
    **{b: "Unsloth Dynamic quantization, Apache-2.0" for b in UNSLOTH_BUILDS},
    "INT4-Q4_K": "Meta official GGUF, Apache-2.0",
}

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
VISION_GIB = 1.91
DFLASH_GIB = 1.53
VISION_GPU_MIN_GIB = 23.5
SHOW_ENV = "STRATA_GLIMMER_SHOW"
SOURCE_ENV = "STRATA_GLIMMER_SOURCE"
KV_FORMATS = ("auto", "fp16", "q8_0", "q5_0", "q4_1", "nvfp4", "q4_0")
DEFAULT_KV = "auto"
DEFAULT_VISION = True
DEFAULT_DFLASH = True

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
    plat = "macos-arm64" if (platform is None and be == "metal") else (platform or host_platform())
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
    return LEGACY_GSQ_FILENAMES.get(low)


#: Supported weight qtypes matching `engine/src/glimmer/glimmer_gguf.hpp:is_supported_weight_qtype`.
SUPPORTED_WEIGHT_QTYPES = frozenset({
    "F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M",
    "BF16", "MXFP4", "NVFP4", "Q2_0",
})


def infer_local_build(path: Path | str | None, tensor_types: dict[str, int] | None = None) -> str:
    """Map any local Muse-Glimmer GGUF (official, uncensored, MoE-4, or arbitrary quant) to its closest catalog build."""
    exact = build_of_file(path)
    if exact:
        return exact
    name = Path(str(path or "")).name.upper()
    for b in ALL_BUILDS:
        if b.upper() in name:
            return b
    for token, build in (
        ("NVFP4", "NVFP4"), ("BF16", "BF16"), ("Q8_0", "Q8_0"), ("Q6_K", "UD-Q6_K_XL"),
        ("Q5_K_XL", "UD-Q5_K_XL"), ("Q5_K_L", "UD-Q5_K_L"), ("Q5_K_M", "UD-Q5_K_M"), ("Q5_K", "UD-Q5_K_XL"),
        ("IQ4_XS", "UD-IQ4_XS"), ("IQ4_NL", "UD-IQ4_XS"), ("Q4_K_XL", "UD-Q4_K_XL"), ("Q4_K", "INT4-Q4_K"),
        ("IQ3_S", "GSQ-RCO-IQ3_S"), ("IQ3_XXS", "GSQ-RCO-IQ3_XXS"), ("IQ3_M", "UD-IQ3_M"), ("Q3_K", "UD-Q3_K_XL"),
        ("IQ2_S", "GSQ-RCO-IQ2_S"), ("IQ2_XS", "GSQ-RCO-IQ2_XS"), ("IQ2_XXS", "UD-IQ2_XXS"), ("IQ2_M", "UD-IQ2_M"),
        ("Q2_K", "UD-Q2_K_XL"), ("MXFP4", "NVFP4"), ("Q4_0", "INT4-Q4_K"), ("Q4_1", "INT4-Q4_K"),
        ("Q5_0", "UD-Q5_K_M"), ("Q5_1", "UD-Q5_K_M"), ("Q2_0", "UD-Q2_K_XL"),
    ):
        if token in name:
            return build
    if isinstance(tensor_types, dict) and tensor_types:
        non_norm = {k: v for k, v in tensor_types.items() if k not in ("F32", "F16")}
        dominant = max((non_norm or tensor_types).items(), key=lambda kv: kv[1])[0]
        by_qtype = {
            "NVFP4": "NVFP4", "MXFP4": "NVFP4", "BF16": "BF16", "Q8_0": "Q8_0", "Q6_K": "UD-Q6_K_XL",
            "Q5_K": "UD-Q5_K_XL", "Q5_0": "UD-Q5_K_M", "Q5_1": "UD-Q5_K_M",
            "Q4_K": "INT4-Q4_K", "Q4_0": "INT4-Q4_K", "Q4_1": "INT4-Q4_K",
            "IQ4_XS": "UD-IQ4_XS", "IQ4_NL": "UD-IQ4_XS",
            "IQ3_S": "GSQ-RCO-IQ3_S", "IQ3_XXS": "GSQ-RCO-IQ3_XXS", "Q3_K": "UD-Q3_K_XL",
            "IQ2_S": "GSQ-RCO-IQ2_S", "IQ2_XS": "GSQ-RCO-IQ2_XS", "IQ2_XXS": "UD-IQ2_XXS",
            "Q2_K": "UD-Q2_K_XL", "Q2_0": "UD-Q2_K_XL", "IQ1_S": "UD-IQ2_XXS", "IQ1_M": "UD-IQ2_XXS",
        }
        if dominant in by_qtype:
            return by_qtype[dominant]
    return "INT4-Q4_K"


def size_of(name: str) -> int | None:
    return FILE_BYTES.get(name)


def pin_of(name: str) -> tuple[int, str] | None:
    """Return `(bytes, sha256)` for a pinned Glimmer model or companion filename, else None."""
    return FILE_PINS.get(name)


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


def hf_base(repo: str, revision: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}"


def urls_for(filename: str, src: str | None = None) -> list[str]:
    if src:
        return [f"{src.rstrip('/')}/{filename}"]
    override = source_override()
    if override:
        return [f"{override.rstrip('/')}/{filename}"]
    if filename in GSQ_FILES:
        return [f"{hf_base(gsq_repo(), gsq_revision())}/{filename}"]
    if filename in UNSLOTH_FILES or filename in UNSLOTH_FILENAMES.values():
        return [f"{hf_base(UNSLOTH_REPO, UNSLOTH_REVISION)}/{filename}"]
    return [f"{hf_base(COMPANION_REPO, COMPANION_REVISION)}/{filename}"]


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
        return gsq_repo(), gsq_revision(), GSQ_FILENAMES[b]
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
        return {"released": False, "gsq_repo": GSQ_REPO, "gsq_revision": GSQ_REVISION}


def gsq_repo() -> str:
    doc = sources_doc()
    repo = str(doc.get("gsq_repo") or "").strip()
    return repo or GSQ_REPO


def gsq_revision() -> str:
    doc = sources_doc()
    rev = str(doc.get("gsq_revision") or "").strip()
    return rev or GSQ_REVISION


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
        for fname in (*MODEL_FILES.values(), *LEGACY_GSQ_FILENAMES):
            if (Path(folder) / fname).is_file():
                return True
    return False


def offered(folder: Path | None = None) -> bool:
    """True when Meta Muse-Glimmer 1.5 30B is offered in the model list (released in glimmer-sources.json, override, or local files)."""
    return shown(folder=folder)


def sources(build: str) -> list[str]:
    """Download URLs in priority order for `build`."""
    override = source_override()
    repo, rev, fname = build_repo(build)
    if override:
        return [f"{override.rstrip('/')}/{fname}"]
    return [f"{hf_base(repo, rev)}/{fname}"]


def companion_url(filename: str) -> str:
    override = source_override()
    if override:
        return f"{override.rstrip('/')}/{filename}"
    if filename in GSQ_FILES:
        return f"{hf_base(gsq_repo(), gsq_revision())}/{filename}"
    return f"{hf_base(COMPANION_REPO, COMPANION_REVISION)}/{filename}"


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
