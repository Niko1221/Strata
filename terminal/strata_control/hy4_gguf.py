"""Hy4.1-Flash GGUF builds of AngelSlim (AngelSlim/Hy4.1-flash-GGUF @ 6e4532ba75ed): verified sizes, SHA-256 locks,
Shard-2 Engram deduplication, 4-vendor support (CUDA, HIP, Metal, SYCL), companion DFly2.1 & Vision policy, and
memory-fit recommendations.

Sizes and SHA-256 are pinned from AngelSlim/Hy4.1-flash-GGUF at REVISION. Each complete build is two GGUF shards:
shard 1 holds the trunk and routed experts, shard 2 holds the shared FP8 E4M3 Engram table (`per_layer_token_embd.weight`,
63,360,616,128 bytes, identical across all Hy4.1 quants). Because Hy4.0's shard 2 has the EXACT same byte length with
a different SHA-256 (`ecd6a0ecd7f258...`), full SHA-256 verification is strictly enforced and Hy4.0 shards are rejected.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from pathlib import Path

FAMILY = "hy4-flash"
TITLE = "Tencent Hy4.1-Flash"
REPO = "AngelSlim/Hy4.1-flash-GGUF"
REVISION = "6e4532ba75ed34cb38480222dc72836f37a4693e"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
LICENSE_URL = f"https://huggingface.co/{REPO}/blob/main/LICENSE"

# Xylolabs public Hy4.1-Flash GGUF catalog (Plan 3 V1/V4, live-verified unauthenticated HTTP 206):
# shares a single IQ4_NL Engram Shard 2 (35,640,346,656 B = 33.19 GiB) across IQ2_M / IQ3_XXS / IQ3_S / IQ4_XS.
XYLOLABS_REPO = "Xylolabs/Hy4.1-flash-GGUF"
XYLOLABS_REVISION = "294459af476c7b05bf34aff01ce934d2f1cf25d5"
XYLOLABS_BASE = f"https://huggingface.co/{XYLOLABS_REPO}/resolve/{XYLOLABS_REVISION}"
XYLOLABS_SHARD2_BYTES = 35_640_346_656
XYLOLABS_SHARD2_SHA256 = "8162019e0e7ed4ee74157c704f2179a333ffc55ea8a1b0afdc9fe0efebe552e9"
XYLOLABS_ORDER = ("IQ2_M", "IQ3_XXS", "IQ3_S", "IQ4_XS")
ANGELSLIM_ORDER = ("IQ2_CH", "IQ2_AH", "Q4_K_M")

SUPPORTED_BACKENDS = ("cuda", "hip", "metal", "sycl")
SUPPORTED_VENDORS = ("nvidia", "amd", "apple", "intel")
TUNING_VERSION = "hy41-v1"
ENGINE_NOTE = "Hy4.1-Flash GGUF runs on NVIDIA (CUDA), AMD (HIP), Apple Silicon (Metal), and Intel Arc (SYCL)."

# Companion assets (verified Phase 0 byte counts & SHA-256s):
# Default Vision uses Q8_0 (`mmproj-Hy4.1-flash-Q8_0.gguf`, 784,523,840 B = 748 MiB, 441 tensors) from
# ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF so GPU users keep more VRAM for active experts (and zero Windows
# case-insensitive collision with legacy `mmproj-Hy4.1-flash-bf16.gguf`). Legacy `mmproj-Hy4.1-flash-bf16.gguf`
# remains pinned & auto-recognized when already present on disk.
COMPANION_REPO = "strata-engine/Hy4.1-Flash-Strata"
COMPANION_REVISION = "6b6d5cd2c49537889a02722ad0efda13324aa856"
DFLY_FILE = "Hy4.1-flash-DFly2.1-Q8_0.gguf"
DFLY_BYTES = 907_787_200
DFLY_SHA256 = "bfb88abf8474e5644080265ba4033d78e2c083beaf51155cb14d1c8c2d8bc48b"
GSQ_RCO_DFLY_FILE = "dfly-Hy4.1-flash-Q8_0.gguf"
GSQ_RCO_DFLY_BYTES = 910_535_456
GSQ_RCO_DFLY_SHA256 = "fc0a3f8a28edb5e52aee5bcb2f678ab033017c125cd5432222e6e6f3baaa210d"
#: Q8 DFly drafters eligible for automatic default selection/download (NEVER auto-select or download `dfly-Hy4.1-flash-BF16.gguf` or `dfly-BF16.gguf`).
DFLY_DEFAULT_FILES = (DFLY_FILE, GSQ_RCO_DFLY_FILE, "dfly-Q8_0.gguf")
#: All recognized DFly drafter filenames (includes explicit user-supplied BF16 drafters so they are classified as drafters, never trunks).
DFLY_ALT_FILES = (DFLY_FILE, GSQ_RCO_DFLY_FILE, "dfly-Q8_0.gguf", "dfly-BF16.gguf", "dfly-Hy4.1-flash-BF16.gguf")
VISION_FILE = "mmproj-Hy4.1-flash-Q8_0.gguf"
VISION_BYTES = 784_523_840
VISION_SHA256 = "b7b688b491010a5e28efe1caec5911851a6a2b707b655e852db141e82e08b01c"
VISION_BF16_FILE = "mmproj-Hy4.1-flash-bf16.gguf"
VISION_BF16_BYTES = 971_849_088
VISION_BF16_SHA256 = "1cd7c3b974424f76381ca7ccbf9f896adc6ee87cc0df5c2cf7c6f9e3b8cd2658"
VISION_ALT_FILES = (VISION_FILE, VISION_BF16_FILE)
COMPANION_SOURCE_ENV = "STRATA_HY4_COMPANION_SOURCE"

COMPANION_FILES: dict[str, tuple[int, str]] = {
    DFLY_FILE: (DFLY_BYTES, DFLY_SHA256),
    VISION_BF16_FILE: (VISION_BF16_BYTES, VISION_BF16_SHA256),
}

# Valid Hy4.1-Flash GGUF Engram table encodings (`per_layer_token_embd.weight`, d_engram = 96).
# Separate single-tensor Engram GGUFs (e.g. BF16 `ngram.gguf`, Xylolabs IQ4_NL Shard 2, Q8_0, F16, or AngelSlim FP8 E4M3)
# are accepted cleanly while legacy Hy4.0 FP8 Shard-2 SHAs are always strictly rejected.
VALID_ENGRAM_TYPES: dict[int, str] = {
    1: "F16",
    8: "Q8_0",
    20: "IQ4_NL",
    30: "BF16",
    43: "F8_E4M3",
}
ENGRAM_ROW_BYTES: dict[int, int] = {
    1: 192,    # 96 * 2 B (F16)
    8: 102,    # 3 blocks of 32 * 34 B (Q8_0)
    20: 54,    # 3 blocks of 32 * 18 B (IQ4_NL)
    30: 192,   # 96 * 2 B (BF16: GSQ-RCO ngram.gguf, [96, 660006416], 126.72 GB)
    43: 96,    # 96 * 1 B (FP8 E4M3: AngelSlim Shard 2, 63.36 GB)
}

# Official public ISTA-DASLab GSQ-RCO single-file trunk builds (live-verified unauthenticated HTTP 206):
# 4 single-file trunks sharing one BF16 Engram (`Hy4.1-flash-Engram-BF16.gguf`, 126.72 GB, local alias `ngram.gguf`)
# and one Q8 DFly2.1 drafter (`dfly-Hy4.1-flash-Q8_0.gguf`, 910.5 MB; NEVER auto-fetch `dfly-Hy4.1-flash-BF16.gguf`).
# The CN mirror currently only holds repo metadata files for this repo; keep primary host only until GGUFs are mirrored.
GSQ_RCO_REPO = "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF"
GSQ_RCO_REVISION = "d889a8ef40bc02a08db0719920607c095de81541"
GSQ_RCO_BASE = f"https://huggingface.co/{GSQ_RCO_REPO}/resolve/{GSQ_RCO_REVISION}"
VISION_REPO = GSQ_RCO_REPO
VISION_REVISION = GSQ_RCO_REVISION
GSQ_RCO_ENGRAM_FILE = "Hy4.1-flash-Engram-BF16.gguf"
GSQ_RCO_ENGRAM_ALIAS = "ngram.gguf"
GSQ_RCO_ENGRAM_BYTES = 126_721_232_160
GSQ_RCO_ENGRAM_SHA256 = "2062be9cf44f8295d9866d018d7be5da56154895097ddb2ff9807d0e75c3c6e6"
GSQ_RCO_ENGRAM_GB = 126.72
GSQ_RCO_ENGRAM_GIB = 118.02
GSQ_RCO_ENGRAM_TYPE = "BF16"
# Optional compact 33.19 GiB (35.64 GB) IQ4_NL Engram for GSQ-RCO (reuses verified public Xylolabs IQ4_NL Engram,
# saving ~91 GB download & ~85 GiB RAM/SSD footprint vs 118.02 GiB BF16).
GSQ_RCO_ENGRAM_IQ4_FILE = "Hy4.1-flash-Engram-IQ4_NL.gguf"
GSQ_RCO_ENGRAM_IQ4_BYTES = XYLOLABS_SHARD2_BYTES
GSQ_RCO_ENGRAM_IQ4_SHA256 = XYLOLABS_SHARD2_SHA256
GSQ_RCO_ENGRAM_IQ4_GB = 35.64
GSQ_RCO_ENGRAM_IQ4_GIB = 33.19
GSQ_RCO_ENGRAM_IQ4_TYPE = "IQ4_NL"
GSQ_RCO_ENGRAM_IQ4_URL = f"{XYLOLABS_BASE}/Hy4.1-flash-IQ2_M-00002-of-00002.gguf"
ENGRAM_QUANT_CHOICES = ("bf16", "iq4_nl")
GSQ_RCO_ORDER = ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-Q3_K_S")
GSQ_RCO_LEGACY_ALIASES = (
    "GSQ-RCO-2.25", "GSQ-RCO-2.75", "GSQ-RCO-3.0", "GSQ-RCO-3.5",
    "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K",
)
GSQ_RCO_CREDIT = "GSQ + RCO by IST Austria DASLab"
#: Exact pinned sizes and SHA-256s for official ISTA-DASLab GSQ-RCO Hy4.1-Flash GGUF files (Q8 DFly & Q8 Vision ONLY; no BF16 DFly).
GSQ_RCO_FILES: dict[str, tuple[int, str]] = {
    "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf": (44_406_053_824, "b1afd7fb9e3bfcc50945a8dd52e5e706f4a08acaf05372b4da9aa3d7b7971c13"),
    "Hy4.1-flash-GSQ-RCO-IQ2_S.gguf": (54_102_711_232, "b3b093420b9c453b904dd09fc6762d2b22be46415f9d75aaff179a60cdff9e4c"),
    "Hy4.1-flash-GSQ-RCO-Q2_K_XL.gguf": (58_929_880_000, "0ea47dfef878162704df95767803e2f8e0bcfcd368a6f648477e6c75e42fa3fe"),
    "Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf": (68_667_235_264, "a9174ebda6b92deacafd8a234a30793e71ce4594efac8f935b4b16d0234e01e5"),
    GSQ_RCO_ENGRAM_FILE: (GSQ_RCO_ENGRAM_BYTES, GSQ_RCO_ENGRAM_SHA256),
    GSQ_RCO_ENGRAM_IQ4_FILE: (GSQ_RCO_ENGRAM_IQ4_BYTES, GSQ_RCO_ENGRAM_IQ4_SHA256),
    GSQ_RCO_DFLY_FILE: (GSQ_RCO_DFLY_BYTES, GSQ_RCO_DFLY_SHA256),
    VISION_FILE: (VISION_BYTES, VISION_SHA256),
}
GSQ_RCO_BUILDS: dict[str, dict] = {
    "GSQ-RCO-IQ2_XXS": {
        "file": "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf",
        "alias": "GSQ-RCO-2.25",
        "bpw": 2.25,
        "trunk_gb": 44.41,
        "trunk_gib": 41.36,
        "shard1_gib": 41.36,
        "shard2_gib": GSQ_RCO_ENGRAM_GIB,
        "total_gib": round(41.36 + GSQ_RCO_ENGRAM_GIB, 2),
        "dense_gib": 6.50,
        "routed_gib": 34.86,
        "engram_file": GSQ_RCO_ENGRAM_FILE,
        "engram_type": GSQ_RCO_ENGRAM_TYPE,
        "engram_gb": GSQ_RCO_ENGRAM_GB,
        "engram_gib": GSQ_RCO_ENGRAM_GIB,
        "dfly_file": GSQ_RCO_DFLY_FILE,
        "single_file_trunk": True,
        "ram_need_gb": 48,
        "expert_types": ("Q1_0", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"),
        "dense_types": ("IQ4_XS", "Q4_K", "Q8_0", "BF16", "F32"),
        "output_type": "IQ3_S",
        "repo": GSQ_RCO_REPO,
        "revision": GSQ_RCO_REVISION,
        "credit": GSQ_RCO_CREDIT,
        "available": True,
        "label": "GSQ-RCO IQ2_XXS (2.25 bpw)",
        "about": "ISTA-DASLab GSQ-RCO 2.25 bpw single-file trunk (44.4 GB: Q1_0 + IQ2/IQ3 experts, IQ3_S lm_head) + shared BF16 Engram (126.7 GB SSD/RAM, downloaded once) + Q8 DFly2.1",
    },
    "GSQ-RCO-IQ2_S": {
        "file": "Hy4.1-flash-GSQ-RCO-IQ2_S.gguf",
        "alias": "GSQ-RCO-2.75",
        "bpw": 2.75,
        "trunk_gb": 54.10,
        "trunk_gib": 50.38,
        "shard1_gib": 50.38,
        "shard2_gib": GSQ_RCO_ENGRAM_GIB,
        "total_gib": round(50.38 + GSQ_RCO_ENGRAM_GIB, 2),
        "dense_gib": 6.80,
        "routed_gib": 43.58,
        "engram_file": GSQ_RCO_ENGRAM_FILE,
        "engram_type": GSQ_RCO_ENGRAM_TYPE,
        "engram_gb": GSQ_RCO_ENGRAM_GB,
        "engram_gib": GSQ_RCO_ENGRAM_GIB,
        "dfly_file": GSQ_RCO_DFLY_FILE,
        "single_file_trunk": True,
        "ram_need_gb": 64,
        "expert_types": ("Q1_0", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"),
        "dense_types": ("IQ4_XS", "Q4_K", "Q8_0", "BF16", "F32"),
        "output_type": "IQ4_XS",
        "repo": GSQ_RCO_REPO,
        "revision": GSQ_RCO_REVISION,
        "credit": GSQ_RCO_CREDIT,
        "available": True,
        "label": "GSQ-RCO IQ2_S (2.75 bpw)",
        "about": "ISTA-DASLab GSQ-RCO 2.75 bpw single-file trunk (54.1 GB: Q1_0 + IQ2/IQ3 experts, IQ4_XS lm_head) + shared BF16 Engram (126.7 GB SSD/RAM, downloaded once) + Q8 DFly2.1",
    },
    "GSQ-RCO-Q2_K_XL": {
        "file": "Hy4.1-flash-GSQ-RCO-Q2_K_XL.gguf",
        "alias": "GSQ-RCO-3.0",
        "legacy_aliases": ("GSQ-RCO-Q3_K_XXS", "GSQ-RCO-3.0"),
        "bpw": 3.0,
        "trunk_gb": 58.93,
        "trunk_gib": 54.88,
        "shard1_gib": 54.88,
        "shard2_gib": GSQ_RCO_ENGRAM_GIB,
        "total_gib": round(54.88 + GSQ_RCO_ENGRAM_GIB, 2),
        "dense_gib": 7.00,
        "routed_gib": 47.88,
        "engram_file": GSQ_RCO_ENGRAM_FILE,
        "engram_type": GSQ_RCO_ENGRAM_TYPE,
        "engram_gb": GSQ_RCO_ENGRAM_GB,
        "engram_gib": GSQ_RCO_ENGRAM_GIB,
        "dfly_file": GSQ_RCO_DFLY_FILE,
        "single_file_trunk": True,
        "ram_need_gb": 64,
        "expert_types": ("Q2_K", "Q3_K", "Q5_K"),
        "dense_types": ("IQ4_XS", "Q4_K", "Q8_0", "BF16", "F32"),
        "output_type": "Q3_K",
        "repo": GSQ_RCO_REPO,
        "revision": GSQ_RCO_REVISION,
        "credit": GSQ_RCO_CREDIT,
        "available": True,
        "label": "GSQ-RCO Q2_K_XL (3.00 bpw)",
        "about": "ISTA-DASLab GSQ-RCO 3.00 bpw single-file trunk (58.9 GB: Q2_K/Q3_K/Q5_K experts, Q3_K lm_head) + shared BF16 Engram (126.7 GB SSD/RAM, downloaded once) + Q8 DFly2.1",
    },
    "GSQ-RCO-Q3_K_S": {
        "file": "Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf",
        "alias": "GSQ-RCO-3.5",
        "legacy_aliases": ("GSQ-RCO-Q3_K", "GSQ-RCO-3.5"),
        "bpw": 3.5,
        "trunk_gb": 68.67,
        "trunk_gib": 63.95,
        "shard1_gib": 63.95,
        "shard2_gib": GSQ_RCO_ENGRAM_GIB,
        "total_gib": round(63.95 + GSQ_RCO_ENGRAM_GIB, 2),
        "dense_gib": 7.40,
        "routed_gib": 56.55,
        "engram_file": GSQ_RCO_ENGRAM_FILE,
        "engram_type": GSQ_RCO_ENGRAM_TYPE,
        "engram_gb": GSQ_RCO_ENGRAM_GB,
        "engram_gib": GSQ_RCO_ENGRAM_GIB,
        "dfly_file": GSQ_RCO_DFLY_FILE,
        "single_file_trunk": True,
        "ram_need_gb": 80,
        "expert_types": ("Q2_K", "Q3_K", "IQ4_XS", "Q4_K"),
        "dense_types": ("IQ4_XS", "Q5_K", "Q4_K", "Q8_0", "BF16", "F32"),
        "output_type": "Q4_K",
        "repo": GSQ_RCO_REPO,
        "revision": GSQ_RCO_REVISION,
        "credit": GSQ_RCO_CREDIT,
        "available": True,
        "label": "GSQ-RCO Q3_K_S (3.50 bpw)",
        "about": "ISTA-DASLab GSQ-RCO 3.50 bpw single-file trunk (68.7 GB: Q2_K/Q3_K/IQ4_XS/Q4_K experts, Q4_K lm_head) + shared BF16 Engram (126.7 GB SSD/RAM, downloaded once) + Q8 DFly2.1",
    },
}
GSQ_RCO_SHORT_FILENAMES: dict[str, str] = {
    "2.25.gguf": "GSQ-RCO-IQ2_XXS",
    "2.75.gguf": "GSQ-RCO-IQ2_S",
    "3.0.gguf": "GSQ-RCO-Q2_K_XL",
    "3.00.gguf": "GSQ-RCO-Q2_K_XL",
    "3.5.gguf": "GSQ-RCO-Q3_K_S",
    "3.50.gguf": "GSQ-RCO-Q3_K_S",
    "hy4.1-flash-gsq-rco-2.25.gguf": "GSQ-RCO-IQ2_XXS",
    "hy4.1-flash-gsq-rco-2.75.gguf": "GSQ-RCO-IQ2_S",
    "hy4.1-flash-gsq-rco-3.0.gguf": "GSQ-RCO-Q2_K_XL",
    "hy4.1-flash-gsq-rco-3.5.gguf": "GSQ-RCO-Q3_K_S",
    "hy4.1-flash-gsq-rco-iq2_xxs.gguf": "GSQ-RCO-IQ2_XXS",
    "hy4.1-flash-gsq-rco-iq2_s.gguf": "GSQ-RCO-IQ2_S",
    "hy4.1-flash-gsq-rco-q2_k_xl.gguf": "GSQ-RCO-Q2_K_XL",
    "hy4.1-flash-gsq-rco-q3_k_s.gguf": "GSQ-RCO-Q3_K_S",
    "hy4.1-flash-gsq-rco-q3_k_xxs.gguf": "GSQ-RCO-Q2_K_XL",
    "hy4.1-flash-gsq-rco-q3_k.gguf": "GSQ-RCO-Q3_K_S",
}
GSQ_RCO_ALIASES: dict[str, str] = {
    "2.25": "GSQ-RCO-IQ2_XXS",
    "2.25BPW": "GSQ-RCO-IQ2_XXS",
    "GSQ-2.25": "GSQ-RCO-IQ2_XXS",
    "GSQ-RCO-2.25": "GSQ-RCO-IQ2_XXS",
    "GSQ-RCO-IQ2_XXS": "GSQ-RCO-IQ2_XXS",
    "2.75": "GSQ-RCO-IQ2_S",
    "2.75BPW": "GSQ-RCO-IQ2_S",
    "GSQ-2.75": "GSQ-RCO-IQ2_S",
    "GSQ-RCO-2.75": "GSQ-RCO-IQ2_S",
    "GSQ-RCO-IQ2_S": "GSQ-RCO-IQ2_S",
    "3.0": "GSQ-RCO-Q2_K_XL",
    "3.00": "GSQ-RCO-Q2_K_XL",
    "3.0BPW": "GSQ-RCO-Q2_K_XL",
    "GSQ-3.0": "GSQ-RCO-Q2_K_XL",
    "GSQ-RCO-3.0": "GSQ-RCO-Q2_K_XL",
    "GSQ-RCO-3.00": "GSQ-RCO-Q2_K_XL",
    "GSQ-RCO-Q2_K_XL": "GSQ-RCO-Q2_K_XL",
    "GSQ-RCO-Q3_K_XXS": "GSQ-RCO-Q2_K_XL",
    "3.5": "GSQ-RCO-Q3_K_S",
    "3.50": "GSQ-RCO-Q3_K_S",
    "3.5BPW": "GSQ-RCO-Q3_K_S",
    "GSQ-3.5": "GSQ-RCO-Q3_K_S",
    "GSQ-RCO-3.5": "GSQ-RCO-Q3_K_S",
    "GSQ-RCO-3.50": "GSQ-RCO-Q3_K_S",
    "GSQ-RCO-Q3_K_S": "GSQ-RCO-Q3_K_S",
    "GSQ-RCO-Q3_K": "GSQ-RCO-Q3_K_S",
}

# Shared Hy4.1 Engram Shard-2 identity (63,360,616,128 B = 59.01 GiB FP8 E4M3)
SHARD2_BYTES = 63_360_616_128
SHARD2_SHA256 = "653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3"
SHARD2_SHARED_NAME = "Hy4.1-flash-engram-00002-of-00002.gguf"

# Legacy Hy4.0 Shard-2 SHA-256s: EXACT same byte length (63,360,616,128 B) but incompatible Engram weights!
HY40_SHARD2_SHAS: dict[str, str] = {
    "ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839": "Hy4.0 Q4_K_M_MTP_Q8_0",
    "e0d56c25696e2fa0b84bcc95430b390247af3a800d1676ebefa6c2e15431e870": "Hy4.0 Q4_K_M_MTP_Q8_0_Prune25",
}

DEFAULT_BUILD = "IQ2_CH"
COMPACT_BUILD = "IQ2_CH"
BALANCED_BUILD = "IQ2_AH"
FULL_BUILD = "Q4_K_M"
LESS_RAM_BUILD = "IQ2_CH"
ORDER = (*GSQ_RCO_ORDER, *ANGELSLIM_ORDER, *XYLOLABS_ORDER)
ALL_ORDER = ORDER

# Legacy Hy4.0 GGUF build names (no longer publicly offered; kept only for read-only recognition of old configs)
LEGACY_HY40_BUILDS = ("Q4_K_M_MTP_Q8_0", "Q4_K_M_MTP_Q8_0_Prune25")

#: file name -> (exact bytes, full SHA-256) for all 3 live complete AngelSlim Hy4.1-Flash GGUF pairs
FILES: dict[str, tuple[int, str]] = {
    "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf": (62_736_392_224, "283f4548832bbd049aaf1545ee720a39aac29398c9062b7ed921cc6d5514a360"),
    "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf": (SHARD2_BYTES, SHARD2_SHA256),
    "Hy4.1-flash-IQ2_AH-00001-of-00002.gguf": (71_635_656_736, "9f4e02f2e31e933ff8f4384ca05aef548299d25f1009e5733f51dc1f09a33313"),
    "Hy4.1-flash-IQ2_AH-00002-of-00002.gguf": (SHARD2_BYTES, SHARD2_SHA256),
    "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf": (104_986_517_536, "90a97ef815fa7373dc49783c30a3eaaaddc397e561904dc72ed07498047de111"),
    "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf": (SHARD2_BYTES, SHARD2_SHA256),
}

#: Xylolabs public Hy4.1-Flash GGUF files (Plan 3 V1/V4; pinned commit XYLOLABS_REVISION, HTTP 206 verified)
XYLOLABS_FILES: dict[str, tuple[int, str]] = {
    "Hy4.1-flash-IQ2_M-00001-of-00002.gguf": (56_261_024_768, "57e57de1b63b2c0392377abe67aa7a721e5cfc95503545994714ac5103c553ac"),
    "Hy4.1-flash-IQ2_M-00002-of-00002.gguf": (XYLOLABS_SHARD2_BYTES, XYLOLABS_SHARD2_SHA256),
    "Hy4.1-flash-IQ3_XXS-00001-of-00002.gguf": (64_886_610_944, "1c9241ef21b96a192b790d1af110e3cf7f11544cb67bcc65d0032612199e0cb7"),
    "Hy4.1-flash-IQ3_XXS-00002-of-00002.gguf": (XYLOLABS_SHARD2_BYTES, XYLOLABS_SHARD2_SHA256),
    "Hy4.1-flash-IQ3_S-00001-of-00002.gguf": (72_238_177_280, "1f7946114c3d1c31c5fcee4c3c3d2e734ff3a6a1d3b7f3d1f77e110f901a95a3"),
    "Hy4.1-flash-IQ3_S-00002-of-00002.gguf": (XYLOLABS_SHARD2_BYTES, XYLOLABS_SHARD2_SHA256),
    "Hy4.1-flash-IQ4_XS-00001-of-00002.gguf": (86_941_309_952, "69dafb70a892266aa5ba7dbe7216636fea349a03fa6b58d16ec4f4e721a2a835"),
    "Hy4.1-flash-IQ4_XS-00002-of-00002.gguf": (XYLOLABS_SHARD2_BYTES, XYLOLABS_SHARD2_SHA256),
}

#: Xylolabs Hy4.1-Flash GGUF builds (Plan 3 V1/V4/V5: smaller mixed-layer quants + 33.19 GiB IQ4_NL Engram)
XYLOLABS_BUILDS: dict[str, dict] = {
    "IQ2_M": {
        "about": "Xylolabs IQ2_M (44.9 GiB experts, KL 0.1084, top-1 93.6%): fits zero-SSD in 64 GB RAM + 16 GB VRAM or 48 GB RAM + 32 GB VRAM split",
        "ram_need_gb": 64,
        "routed_gib": 44.9,
        "shard1_gib": 52.40,
        "shard2_gib": 33.19,
        "total_gib": 85.59,
        "dense_gib": 7.5,
        "expert_types": ("IQ2_XXS", "IQ2_S", "IQ3_XXS", "Q2_K", "Q3_K", "BF16"),
        "ref_kl": 0.1084,
        "ref_top1_pct": 93.6,
        "quality_tier": "warning",
        "repo": XYLOLABS_REPO,
        "revision": XYLOLABS_REVISION,
        "label": "Xylolabs IQ2_M (2.5-bit)",
    },
    "IQ3_XXS": {
        "about": "Xylolabs IQ3_XXS (53.0 GiB experts, KL 0.0437, top-1 95.6%): fits zero-SSD in 64 GB RAM + 24 GB VRAM split",
        "ram_need_gb": 64,
        "routed_gib": 53.0,
        "shard1_gib": 60.43,
        "shard2_gib": 33.19,
        "total_gib": 93.62,
        "dense_gib": 7.5,
        "expert_types": ("IQ3_XXS", "IQ3_S", "IQ2_S", "Q3_K", "Q4_K", "BF16"),
        "ref_kl": 0.0437,
        "ref_top1_pct": 95.6,
        "quality_tier": "less-memory",
        "repo": XYLOLABS_REPO,
        "revision": XYLOLABS_REVISION,
        "label": "Xylolabs IQ3_XXS (3-bit compact)",
    },
    "IQ3_S": {
        "about": "Xylolabs IQ3_S (59.8 GiB experts, KL 0.0268, top-1 96.7%): 1.36–1.43x faster than Q4_K_M; fits zero-SSD in 64 GB RAM + 32 GB VRAM split",
        "ram_need_gb": 64,
        "routed_gib": 59.8,
        "shard1_gib": 67.28,
        "shard2_gib": 33.19,
        "total_gib": 100.47,
        "dense_gib": 7.5,
        "expert_types": ("IQ3_XXS", "IQ3_S", "IQ4_XS", "Q3_K", "Q4_K", "Q5_K", "BF16"),
        "ref_kl": 0.0268,
        "ref_top1_pct": 96.7,
        "quality_tier": "less-memory",
        "repo": XYLOLABS_REPO,
        "revision": XYLOLABS_REVISION,
        "label": "Xylolabs IQ3_S (3-bit fast)",
    },
    "IQ4_XS": {
        "about": "Xylolabs IQ4_XS (73.5 GiB experts, KL 0.0229, top-1 96.8%): Normal quality tier (KL <= 0.025), 1.12–1.16x faster than Q4_K_M; fits full in 96 GB RAM",
        "ram_need_gb": 96,
        "routed_gib": 73.5,
        "shard1_gib": 80.97,
        "shard2_gib": 33.19,
        "total_gib": 114.16,
        "dense_gib": 7.5,
        "expert_types": ("IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K", "Q6_K", "BF16"),
        "ref_kl": 0.0229,
        "ref_top1_pct": 96.8,
        "quality_tier": "normal",
        "repo": XYLOLABS_REPO,
        "revision": XYLOLABS_REVISION,
        "label": "Xylolabs IQ4_XS (4-bit normal)",
    },
}

#: Published Hy4.1-Flash GGUF builds (30x512 SWA ring KV = 1.70 GiB FP16 / <1.0 GiB Q8_0 @ 128K)
BUILDS: dict[str, dict] = {
    "IQ2_CH": {
        "about": "Compact tier (IQ2_XXS + IQ3_XXS routed experts, 41.44 GiB bank, 58.43 GiB shard 1): smallest footprint for 12–24 GB GPUs + 64 GB RAM, Arc Pro B70, and 64 GB unified rigs",
        "ram_need_gb": 64,
        "routed_gib": 41.44,
        "shard1_gib": 58.43,
        "shard2_gib": 59.01,
        "total_gib": 117.44,
        "dense_gib": 10.0,
        "expert_types": ("IQ2_XXS", "IQ3_XXS", "BF16"),
        "label": "Compact (IQ2_CH)",
    },
    "IQ2_AH": {
        "about": "Compact balanced tier (IQ2_XXS + Q4_K routed experts, 49.73 GiB bank, 66.72 GiB shard 1): strong quality-to-size balance for 64–96 GB Macs and 24–32 GB GPUs with 80–128 GB RAM",
        "ram_need_gb": 80,
        "routed_gib": 49.73,
        "shard1_gib": 66.72,
        "shard2_gib": 59.01,
        "total_gib": 125.73,
        "dense_gib": 10.0,
        "expert_types": ("IQ2_XXS", "Q4_K", "BF16"),
        "label": "Compact balanced (IQ2_AH)",
    },
    "Q4_K_M": {
        "about": "Closest to BF16 full quality (Q4_K + Q6_K routed experts, 83.35 GiB bank, 97.78 GiB shard 1): highest accuracy for 128 GB+ RAM / unified memory and 32–96 GB GPUs",
        "ram_need_gb": 128,
        "routed_gib": 83.35,
        "shard1_gib": 97.78,
        "shard2_gib": 59.01,
        "total_gib": 156.79,
        "dense_gib": 7.5,
        "expert_types": ("Q4_K", "Q6_K", "Q8_0", "BF16"),
        "label": "Closest to BF16 (Q4_K_M)",
    },
}

#: Pending builds cleanly wired as metadata hooks — disabled/unlisted until AngelSlim uploads shard 1
ALL_BUILDS: dict[str, dict] = {**GSQ_RCO_BUILDS, **BUILDS, **XYLOLABS_BUILDS}

PENDING_BUILDS: dict[str, dict] = {
    "Q3_K": {
        "available": False,
        "reason": "Awaiting AngelSlim shard 1 upload (Hy4.1-flash-Q3_K-00001-of-00002.gguf)",
        "shard2_file": "Hy4.1-flash-Q3_K-00002-of-00002.gguf",
        "shard2_bytes": SHARD2_BYTES,
        "shard2_sha256": SHARD2_SHA256,
        "expert_types": ("Q3_K", "Q4_K", "BF16"),
        "ram_need_gb": 96,
        "label": "Q3_K (coming soon)",
    },
    "SPARK-4Bit": {
        "available": False,
        "reason": "Awaiting AngelSlim SPARK-4Bit GGUF upload",
        "expert_types": ("NVFP4", "BF16"),
        "ram_need_gb": 128,
        "label": "SPARK-4Bit (coming soon)",
    },
    "SPARK-4Bit-Fast": {
        "available": False,
        "reason": "Awaiting AngelSlim SPARK-4Bit-Fast GGUF upload",
        "expert_types": ("NVFP4", "BF16"),
        "ram_need_gb": 128,
        "label": "SPARK-4Bit-Fast (coming soon)",
    },
}

# 30x512 SWA ring KV lifts Metal's old 33,792 context cap and scales cleanly up to 1M (1,048,576) across all vendors
CONTEXTS = (4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576)
DEFAULT_CONTEXT = 131072
MAX_CONTEXT = 1048576
METAL_MAX_CONTEXT = 1048576
DEFAULT_PARALLEL = 1
MAX_PARALLEL = 16
PARALLEL_CHOICES = (1, 2, 4, 8)
KV_CHOICES = ("int8", "fp16")
DEFAULT_KV = "int8"

# DFly2.1 drafter is ON by default (with adaptive backoff on tight cards); built-in blk.42 MTP is fallback
DEFAULT_DRAFTER = "dfly2.1"
DRAFTERS = ("auto", "dfly2.1", "mtp", "off")
VISION_MODES = ("auto", "cpu", "gpu")
VISION_GPU_VRAM_MIN_GIB = 22.0   # CPU (0 VRAM) default on discrete GPUs < 20-22 GB; GPU on >= 24 GB or UMA

# 30x512 SWA ring KV geometry: 12 sparse full-history MLA layers + 30 SWA-512 ring layers
SPARSE_LAYERS = 12
SWA_LAYERS = 30
SWA_WINDOW = 512
KV_BYTES_PER_SLOT = {"fp16": 1152, "int8": 672}   # 576*2 B FP16 vs 512*(34/32)+64*2 = 672 B Q8_0

_SHARD2_RE = re.compile(r"^Hy4\.1-flash-([A-Za-z0-9_.-]+)-00002-of-00002\.gguf$", re.IGNORECASE)
_ENGRAM_NAME_RE = re.compile(r"(?:^ngram\.gguf$|(?:^|[-_.])(?:ngram|engram)(?:[-_.]|$).*\.gguf$)", re.IGNORECASE)
_DFLY_NAME_RE = re.compile(r"(?:^dfly(?:[-_.][a-z0-9_.-]*)?\.gguf$|^hy4(?:\.1)?-flash[-_]?dfly[a-z0-9_.-]*\.gguf$)", re.IGNORECASE)
_GSQ_RCO_STEM_RE = re.compile(r"(?:^|[-_])gsq[-_]?rco[-_]?(iq2_xxs|iq2_s|q2_k_xl|q3_k_s|q3_k_xxs|q3_k|2\.25|2\.75|3\.00?|3\.50?)(?:bpw)?\.gguf$", re.IGNORECASE)


def is_two_level_template_build(build: object) -> bool:
    """True for Hy4.1-Flash builds carrying the official 2-level `tencent/Hy4.1-flash` chat template
    (`['no_think', 'high']`, `:opensource`): all ISTA-DASLab GSQ-RCO and Xylolabs builds.
    AngelSlim builds (`IQ2_CH`, `IQ2_AH`, `Q4_K_M`) carry the 4-level `:6124c78e` template."""
    canon = canonical(build)
    if canon is None:
        return False
    return canon in GSQ_RCO_BUILDS or canon in XYLOLABS_BUILDS


def default_kv(backend: str | None = None) -> str:
    """Metal MLA runs faster with FP16 KV (1.70 GiB @ 128K with 30x512 SWA rings); discrete backends default to Q8_0 (int8)."""
    return "fp16" if str(backend or "").lower() == "metal" else DEFAULT_KV


def swa_kv_gib(context: int = DEFAULT_CONTEXT, kv: str = "fp16") -> float:
    """Exact MLA KV cache size (GiB) with 30x512 SWA ring compaction:
    1.70 GiB FP16 / 0.99 GiB (< 1.0 GiB) Q8_0 at 128K (instead of 5.91 GiB without SWA rings)."""
    fmt = "int8" if str(kv or "").lower() in ("int8", "q8", "q8_0") else "fp16"
    row_b = KV_BYTES_PER_SLOT[fmt]
    total_b = (SPARSE_LAYERS * int(context) + SWA_LAYERS * SWA_WINDOW) * row_b
    return round(total_b / (2 ** 30), 3)


def default_vision_mode(vram_gib: float | None, *, unified: bool = False) -> str:
    """Standing Strata Vision invariant: CPU (0 VRAM) default on discrete GPUs < 20-22 GB, GPU on >= 24 GB / UMA."""
    if unified:
        return "gpu"
    if vram_gib is None:
        return "cpu"
    return "gpu" if float(vram_gib) >= VISION_GPU_VRAM_MIN_GIB else "cpu"


# runs_here is asked at every look at the model tables (hundreds of times in one `strata launch`), and on AMD each probe runs rocminfo (about a second with two
# cards): the answer is kept this long.  Another STRATA backend variable or saved choice asks again at once.
PROBE_SECONDS = 60.0
_PROBED: tuple | None = None                             # (what the answer depends on, when it was asked, the backend)


def runs_here() -> bool:
    """Whether Hy4.1-Flash GGUF can run on this computer: supported across all 4 GPU vendors (CUDA, HIP, Metal, SYCL)."""
    from strata_control import engine_component as ec
    global _PROBED
    try:
        key = (ec.detect_backend, os.environ.get(ec.ENV_BACKEND), ec.saved_backend(os.environ))
        now = time.monotonic()
        if _PROBED is None or _PROBED[0] != key or now - _PROBED[1] > PROBE_SECONDS:
            backend = ec.detect_backend()[0]
            _PROBED = (key, time.monotonic(), backend)
        return _PROBED[2] in SUPPORTED_BACKENDS
    except Exception:                                    # noqa: BLE001 - a probe that fails means backend not confirmed
        return False


def is_build(name: object) -> bool:
    return canonical(name) is not None


def is_angelslim_build(name: object) -> bool:
    return isinstance(name, str) and name in BUILDS


def is_xylolabs_build(name: object) -> bool:
    return isinstance(name, str) and name in XYLOLABS_BUILDS


def is_pending_build(name: object) -> bool:
    return isinstance(name, str) and name in PENDING_BUILDS


def is_gsq_rco_build(name: object) -> bool:
    return canonical_gsq_rco(name) is not None


def build_meta(name: object) -> dict:
    canon = canonical(name)
    if canon is None:
        raise KeyError(f"Unknown Hy4.1-Flash GGUF build: {name!r}")
    return ALL_BUILDS[canon]


def repo_of_build(name: object) -> tuple[str, str]:
    """Return `(repo, revision)` for any published Hy4.1-Flash GGUF build (ISTA-DASLab GSQ-RCO, AngelSlim, or Xylolabs)."""
    canon = canonical(name)
    if canon is not None and canon in GSQ_RCO_BUILDS:
        return GSQ_RCO_REPO, GSQ_RCO_REVISION
    if canon is not None and canon in XYLOLABS_BUILDS:
        return XYLOLABS_REPO, XYLOLABS_REVISION
    return REPO, REVISION


def repo_of_file(name: str) -> str:
    if name in COMPANION_FILES:
        return COMPANION_REPO
    if name in GSQ_RCO_FILES:
        return GSQ_RCO_REPO
    if name in XYLOLABS_FILES:
        return XYLOLABS_REPO
    return REPO


def license_url_of(build: object = None) -> str:
    if build is not None and is_gsq_rco_build(build):
        return f"https://huggingface.co/{GSQ_RCO_REPO}"
    if build is not None and is_xylolabs_build(canonical(build)):
        return f"https://huggingface.co/{XYLOLABS_REPO}"
    return LICENSE_URL


def dfly_file_of(build: object = None) -> str:
    """Q8 DFly2.1 drafter filename for `build` (`dfly-Hy4.1-flash-Q8_0.gguf` for GSQ-RCO, `Hy4.1-flash-DFly2.1-Q8_0.gguf` for AngelSlim/Xylolabs).
    NEVER returns a BF16 drafter."""
    return GSQ_RCO_DFLY_FILE if (build is not None and is_gsq_rco_build(build)) else DFLY_FILE


def normalize_engram_quant(value: object) -> str:
    """Normalize optional GSQ-RCO Engram precision choice: `'bf16'` (126.7 GB default) or `'iq4_nl'` (35.6 GB / 33.2 GiB)."""
    if value is None:
        return "bf16"
    low = str(value).strip().lower().replace("-", "_")
    if low in ("", "bf16", "full", "default"):
        return "bf16"
    if low in ("iq4_nl", "iq4", "iq4nl", "compact", "33gb", "33.2gb"):
        return "iq4_nl"
    raise ValueError(f"Unsupported Hy4.1-Flash Engram quant {value!r}; choose 'bf16' or 'iq4_nl'.")


def gsq_engram_spec(engram_quant: object = "bf16") -> tuple[str, int, str, float, float, str]:
    """Return `(filename, bytes, sha256, gb, gib, type_name)` for the selected GSQ-RCO Engram choice."""
    if normalize_engram_quant(engram_quant) == "iq4_nl":
        return (GSQ_RCO_ENGRAM_IQ4_FILE, GSQ_RCO_ENGRAM_IQ4_BYTES, GSQ_RCO_ENGRAM_IQ4_SHA256,
                GSQ_RCO_ENGRAM_IQ4_GB, GSQ_RCO_ENGRAM_IQ4_GIB, GSQ_RCO_ENGRAM_IQ4_TYPE)
    return (GSQ_RCO_ENGRAM_FILE, GSQ_RCO_ENGRAM_BYTES, GSQ_RCO_ENGRAM_SHA256,
            GSQ_RCO_ENGRAM_GB, GSQ_RCO_ENGRAM_GIB, GSQ_RCO_ENGRAM_TYPE)


def engram_pin_of(build: object, *, engram_quant: object = "bf16") -> tuple[int, str]:
    canon = canonical(build)
    if canon is not None and canon in GSQ_RCO_BUILDS:
        _fn, eb, es, _gb, _gib, _tp = gsq_engram_spec(engram_quant)
        return (eb, es)
    if canon is not None and canon in XYLOLABS_BUILDS:
        return (XYLOLABS_SHARD2_BYTES, XYLOLABS_SHARD2_SHA256)
    return (SHARD2_BYTES, SHARD2_SHA256)


def engram_gb_of(build: object, *, engram_quant: object = "bf16") -> float:
    return round(engram_pin_of(build, engram_quant=engram_quant)[0] / 1e9, 1)


def engram_type_of(build: object, *, engram_quant: object = "bf16") -> str:
    canon = canonical(build)
    if canon is not None and canon in GSQ_RCO_BUILDS:
        return gsq_engram_spec(engram_quant)[5]
    if canon is not None and canon in XYLOLABS_BUILDS:
        return "IQ4_NL"
    return "F8_E4M3"


def gsq_rco_released() -> bool:
    """True only once a verified public GSQ-RCO repo & revision are configured (zero private/temp URLs)."""
    return bool(GSQ_RCO_REPO and GSQ_RCO_REVISION)


def canonical_gsq_rco(name: object) -> str | None:
    """Resolve a GSQ-RCO build name, alias, or short filename (`GSQ-RCO-IQ2_XXS`, `GSQ-RCO-2.25`, `2.25.gguf`, ...) to its canonical ID."""
    if not name:
        return None
    raw = str(name).strip()
    low = raw.lower()
    if low in GSQ_RCO_SHORT_FILENAMES:
        return GSQ_RCO_SHORT_FILENAMES[low]
    up = raw.upper()
    if up in GSQ_RCO_BUILDS:
        return up
    if up in GSQ_RCO_ALIASES:
        return GSQ_RCO_ALIASES[up]
    return None


def gsq_rco_build_of_path(path: str | os.PathLike | None) -> str | None:
    """Recognize a local Hy4.1 GSQ-RCO single-file trunk by filename (`Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf`, `2.25.gguf`, ...)."""
    if not path:
        return None
    name = Path(str(path)).name.lower()
    if name in GSQ_RCO_SHORT_FILENAMES:
        return GSQ_RCO_SHORT_FILENAMES[name]
    m = _GSQ_RCO_STEM_RE.search(name)
    if m:
        token = m.group(1).upper()
        return canonical_gsq_rco(f"GSQ-RCO-{token}") or canonical_gsq_rco(token)
    return None


def gsq_rco_urls(build: str, *, include_engram: bool = True, dfly: bool = True, vision: bool = True,
                 engram_quant: object = "bf16", env: dict | None = None, shipped: Path | None = None) -> dict[str, str]:
    """Download URL map for an official ISTA-DASLab GSQ-RCO build: single-file trunk + shared BF16 (or optional
    33.2 GiB IQ4_NL) Engram + Q8 DFly2.1 (`dfly-Hy4.1-flash-Q8_0.gguf`, NEVER BF16) + Q8 Vision."""
    canon = canonical_gsq_rco(build)
    if canon is None or not gsq_rco_released():
        return {}
    meta = GSQ_RCO_BUILDS[canon]
    base = f"https://huggingface.co/{GSQ_RCO_REPO}/resolve/{GSQ_RCO_REVISION}"
    out: dict[str, str] = {meta["file"]: f"{base}/{meta['file']}"}
    if include_engram:
        efn = gsq_engram_spec(engram_quant)[0]
        out[efn] = GSQ_RCO_ENGRAM_IQ4_URL if efn == GSQ_RCO_ENGRAM_IQ4_FILE else f"{base}/{efn}"
    if dfly:
        out[GSQ_RCO_DFLY_FILE] = f"{base}/{GSQ_RCO_DFLY_FILE}"
    if vision:
        out[VISION_FILE] = f"{base}/{VISION_FILE}"
    return out


def is_legacy_build(name: object) -> bool:
    return isinstance(name, str) and any(name.lower() == b.lower() for b in LEGACY_HY40_BUILDS)


def canonical(name: object) -> str | None:
    """The published Hy4.1 GGUF build a typed name means (ISTA-DASLab GSQ-RCO + aliases, AngelSlim, or Xylolabs, any case), else None."""
    if not name:
        return None
    gsq = canonical_gsq_rco(name)
    if gsq is not None:
        return gsq
    low = str(name).strip().lower()
    for catalog in (BUILDS, XYLOLABS_BUILDS):
        hit = next((b for b in catalog if b.lower() == low), None)
        if hit is not None:
            return hit
    return None


def shard_names(build: str, *, engram_quant: object = "bf16") -> list[str]:
    canon = canonical(build) or build
    if canon in GSQ_RCO_BUILDS:
        return [GSQ_RCO_BUILDS[canon]["file"], gsq_engram_spec(engram_quant)[0]]
    return [f"Hy4.1-flash-{canon}-00001-of-00002.gguf", f"Hy4.1-flash-{canon}-00002-of-00002.gguf"]


def first_shard_name(build: str) -> str:
    return shard_names(build)[0]


def second_shard_name(build: str, *, engram_quant: object = "bf16") -> str:
    return shard_names(build, engram_quant=engram_quant)[1]


def is_shard2_name(name: str) -> bool:
    base = Path(str(name)).name
    return base == SHARD2_SHARED_NAME or bool(_SHARD2_RE.match(base))


def is_gsq_engram_name(name: str) -> bool:
    base = Path(str(name)).name.lower()
    return base in (GSQ_RCO_ENGRAM_FILE.lower(), GSQ_RCO_ENGRAM_IQ4_FILE.lower(), GSQ_RCO_ENGRAM_ALIAS.lower())


def is_engram_gguf_name(name: str) -> bool:
    """True for a standalone Hy4.1 Engram GGUF filename (`Hy4.1-flash-Engram-BF16.gguf`, `ngram.gguf`, `*engram*.gguf`, or `Hy4.1-flash-*-00002-of-00002.gguf`)."""
    base = Path(str(name)).name
    return is_shard2_name(base) or is_gsq_engram_name(base) or bool(_ENGRAM_NAME_RE.match(base))


def is_dfly_gguf_name(name: str) -> bool:
    """True for a Hy4.1 DFly drafter GGUF filename (`Hy4.1-flash-DFly2.1-Q8_0.gguf`, `dfly-Q8_0.gguf`, `dfly-BF16.gguf`, ...)."""
    base = Path(str(name)).name
    return base.lower() in {f.lower() for f in DFLY_ALT_FILES} or bool(_DFLY_NAME_RE.match(base))


def inspect_dfly_gguf(path: str | os.PathLike) -> dict | None:
    """Inspect a Hy4.1 DFly drafter GGUF header without loading tensor payloads.

    Supports DFly2.0 (schema v1), AngelSlim DFly2.1 (schema v2 with `dfly_logit_correction_*` tensors), and compact GSQ-RCO
    DFly2.1 (`dfly-Q8_0.gguf` / `dfly-BF16.gguf`, schema v2 with `dfly_correction_*` + `dfly_correction_scale.weight`,
    omitted shape-inferable metadata keys, and `ARR[I32]` / `ARR[U32]` / `ARR[I64]` / `ARR[U64]` layer arrays).
    Returns None if the file is not a valid Hy4.1 DFly GGUF.
    """
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".gguf":
        return None
    try:
        from tools.gguf_reader import GGUFFile
        draft = GGUFFile(p)
    except Exception:                                    # noqa: BLE001
        return None
    arch = draft.metadata.get("general.architecture")
    if arch not in ("hy_v4_next_dfly", "hy_v4_flash_dfly21"):
        return None
    if not draft.tensors or any(t.type_id not in (0, 1, 8, 30) for t in draft.tensors):
        return None
    # Validate integer layer arrays if present (accepts ARR[I32]/ARR[U32]/ARR[I64]/ARR[U64], rejects negatives).
    for arr_key in ("hy_v4_next_dfly.target_kv_layers", "hy_v4_next_dfly.target_index_layers"):
        vals = draft.metadata.get(arr_key)
        if vals is not None:
            if not isinstance(vals, list) or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in vals):
                return None
    tmap = {t.name: t for t in draft.tensors}
    standard_v2 = ("dfly_logit_correction_out.weight" in tmap)
    compact_v2 = ("dfly_correction_out.weight" in tmap and not standard_v2)
    schema_raw = draft.metadata.get("hy_v4_next_dfly.schema_version")
    if schema_raw is not None:
        try:
            schema_version = int(schema_raw)
        except (TypeError, ValueError):
            return None
    else:
        schema_version = 2 if (compact_v2 or standard_v2 or arch == "hy_v4_flash_dfly21") else 1
    bs_raw = draft.metadata.get("hy_v4_next_dfly.block_size")
    block_size: int | None = None
    if bs_raw is not None:
        try:
            block_size = int(bs_raw)
        except (TypeError, ValueError):
            return None
        if block_size < 2:
            return None
    low = p.name.lower()
    is_dfly21 = bool(
        arch == "hy_v4_flash_dfly21"
        or schema_version >= 2
        or (block_size is not None and block_size >= 8)
        or compact_v2
        or standard_v2
        or "dfly2.1" in low
        or "dfly21" in low
    )
    max_drafts = min(block_size - 1, 7) if block_size is not None else (7 if is_dfly21 else 5)
    # Infer shape-derived v2 metadata safely when omitted by compact GSQ-RCO or AngelSlim exports.
    corr_gate = tmap.get("dfly_correction_gate.weight") if compact_v2 else tmap.get("dfly_logit_correction_gate.weight")
    corr_scale = tmap.get("dfly_correction_scale.weight") if compact_v2 else tmap.get("dfly_logit_correction_slot_scale.weight")
    lc_len = draft.metadata.get("hy_v4_next_dfly.logit_correction_length")
    if lc_len is None and corr_gate is not None and len(corr_gate.shape) >= 2:
        lc_len = int(corr_gate.shape[1])
    lc_slots = draft.metadata.get("hy_v4_next_dfly.logit_correction_num_slots")
    if lc_slots is None and corr_scale is not None and corr_scale.shape:
        lc_slots = int(corr_scale.shape[0])
    return {
        "path": str(p),
        "arch": arch,
        "schema_version": schema_version,
        "compact_v2": compact_v2,
        "standard_v2": standard_v2,
        "is_dfly21": is_dfly21,
        "block_size": block_size,
        "max_drafts": max_drafts,
        "logit_correction_length": int(lc_len) if lc_len is not None else None,
        "logit_correction_num_slots": int(lc_slots) if lc_slots is not None else None,
        "matrix_types": sorted({t.type_name for t in draft.tensors if t.type_id in (1, 8, 30)}),
        "tensor_count": len(draft.tensors),
    }


def inspect_engram_gguf(path: str | os.PathLike) -> dict | None:
    """Read a GGUF header (bounded, zero weight reads) and return Engram metadata if `path` is a valid standalone
    Hy4.1 Engram GGUF (`per_layer_token_embd.weight` in BF16/F16/IQ4_NL/Q8_0/F8_E4M3, with no trunk `blk.*` tensors),
    else None."""
    p = Path(path)
    try:
        if not p.is_file():
            return None
        size = p.stat().st_size
        if size < 32:
            return None
        with p.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return None
        from tools.gguf_reader import GGUFFile
        gf = GGUFFile(p)
    except Exception:                                    # noqa: BLE001 - non-GGUF or unreadable file
        return None
    if not gf.tensors or len(gf.tensors) > 3:
        return None
    if any(t.name.startswith(("blk.", "block.")) for t in gf.tensors):
        return None
    engram_tensor = next((t for t in gf.tensors if t.name.startswith("per_layer_token_embd")), None)
    if engram_tensor is None:
        return None
    if engram_tensor.type_id not in VALID_ENGRAM_TYPES:
        return None
    return {
        "path": str(p),
        "bytes": size,
        "tensor": engram_tensor.name,
        "type_id": int(engram_tensor.type_id),
        "type_name": VALID_ENGRAM_TYPES[engram_tensor.type_id],
        "shape": list(engram_tensor.shape),
        "row_bytes": ENGRAM_ROW_BYTES.get(engram_tensor.type_id, 0),
    }


def _check_hy40_digest(name: str, digest: str, expected_sha256: str = SHARD2_SHA256) -> None:
    low = digest.strip().lower()
    if low in HY40_SHARD2_SHAS:
        legacy_name = HY40_SHARD2_SHAS[low]
        raise ValueError(
            f"Incompatible Hy4.0 Engram Shard 2 rejected ({name}, {legacy_name}, SHA-256 {low[:14]}...): "
            f"Hy4.0 and Hy4.1 Shard 2 have the exact same byte size ({SHARD2_BYTES:,} B) but different Engram weights. "
            f"Hy4.1-Flash requires Shard 2 SHA-256 {expected_sha256[:14]}..."
        )


def verify_engram_gguf(path: str | os.PathLike, *, expected_bytes: int | None = None,
                       expected_sha256: str | None = None, actual_sha256: str | None = None,
                       full_hash: bool = False) -> dict:
    """Validate any Hy4.1-Flash Engram GGUF (`BF16` `ngram.gguf`, `IQ4_NL` Xylolabs Shard 2, `Q8_0`, `F16`, or
    AngelSlim `F8_E4M3` Shard 2) without rejecting valid non-FP8 Engrams for not matching AngelSlim's FP8 SHA-256,
    while STILL strictly rejecting legacy Hy4.0 FP8 Shard-2 SHAs (`ecd6a0ecd7f258...` / `e0d56c25696e2f...`).

    Interactive launch/scan/plan_import calls stay O(1) header-only on multi-GB files (`full_hash=False`); full
    SHA-256 hashing runs only when `full_hash=True`, an explicit `expected_sha256` pin is passed, or the file is
    a small fixture (`<= 64 MiB`). Download/dedup verification continues to perform full SHA-256 via `verify_shard2()`.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Hy4.1-Flash Engram GGUF is missing: {p}")
    size = p.stat().st_size
    if actual_sha256 is not None:
        _check_hy40_digest(p.name, actual_sha256, expected_sha256 or SHARD2_SHA256)
    info = inspect_engram_gguf(p)
    if info is None:
        # Check Hy4.0 digest when explicitly provided/requested or on small fixtures (<= 64 MiB); never full-hash 63 GB interactively.
        if actual_sha256 is not None or expected_sha256 is not None or full_hash or size <= (64 << 20):
            digest = (actual_sha256 or file_sha256(p)).strip().lower()
            _check_hy40_digest(p.name, digest, expected_sha256 or SHARD2_SHA256)
        raise ValueError(
            f"Invalid Hy4.1-Flash Engram GGUF ({p.name}): expected a single-tensor GGUF with "
            f"`per_layer_token_embd.weight` in {', '.join(VALID_ENGRAM_TYPES.values())}."
        )
    if expected_bytes is not None and expected_bytes > 0 and size != expected_bytes:
        raise ValueError(
            f"Hy4.1-Flash Engram GGUF size mismatch for {p.name}: got {size:,} bytes, expected {expected_bytes:,} bytes."
        )
    digest: str | None = actual_sha256.strip().lower() if actual_sha256 else None
    # Keep interactive launch/scan/plan_import O(1) header-only on multi-GB files (63.36 GB FP8, 41.9 GB IQ4_NL,
    # 126.72 GB BF16): hash only when `full_hash=True`, explicit `expected_sha256` is given, or file <= 64 MiB.
    need_hash = (
        digest is None
        and (
            full_hash
            or expected_sha256 is not None
            or size <= (64 << 20)
        )
    )
    if need_hash:
        digest = file_sha256(p)
    if digest is not None:
        _check_hy40_digest(p.name, digest, expected_sha256 or SHARD2_SHA256)
        if expected_sha256 is not None and digest != expected_sha256.strip().lower():
            raise ValueError(
                f"Hy4.1-Flash Engram GGUF SHA-256 mismatch for {p.name}: got {digest[:14]}..., expected {expected_sha256[:14]}..."
            )
    catalog = "custom"
    if (digest == SHARD2_SHA256) or (size == SHARD2_BYTES and info["type_id"] == 43):
        catalog = "angelslim"
    elif (digest == XYLOLABS_SHARD2_SHA256) or (size == XYLOLABS_SHARD2_BYTES and info["type_id"] == 20):
        catalog = "xylolabs"
    elif (digest == GSQ_RCO_ENGRAM_SHA256) or (size == GSQ_RCO_ENGRAM_BYTES and info["type_id"] == 30) or info["type_id"] == 30:
        catalog = "gsq-rco"
    return {**info, "sha256": digest, "verified_catalog": catalog}


def companion_sources(env: dict | None = None, shipped: Path | None = None) -> list[str]:
    """Base URLs for companion DFly2.1 & Vision mmproj assets (empty until published or set via STRATA_HY4_COMPANION_SOURCE)."""
    import json
    env = os.environ if env is None else env
    out: list[str] = []
    override = (env.get(COMPANION_SOURCE_ENV) or "").strip().rstrip("/")
    if override.startswith(("http://", "https://")):
        out.append(override)
    src_file = shipped or (Path(__file__).resolve().parents[1] / "data" / "hy4-sources.json")
    try:
        data = json.loads(src_file.read_text(encoding="utf-8"))
        for item in (data.get("companion_sources") or []):
            base = (item.get("base") if isinstance(item, dict) else str(item)).strip().rstrip("/")
            if base.startswith(("http://", "https://")) and base not in out:
                out.append(base)
    except (OSError, ValueError):
        pass
    return out


def vision_sources(env: dict | None = None, shipped: Path | None = None) -> list[str]:
    """Base URLs for default Q8 Vision (`mmproj-Hy4.1-flash-Q8_0.gguf`): optional STRATA_HY4_COMPANION_SOURCE override,
    then official ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF pinned commit."""
    env = os.environ if env is None else env
    out: list[str] = []
    override = (env.get(COMPANION_SOURCE_ENV) or "").strip().rstrip("/")
    if override.startswith(("http://", "https://")):
        out.append(override)
    if GSQ_RCO_BASE not in out:
        out.append(GSQ_RCO_BASE)
    return out


def companion_url_of(name: str, env: dict | None = None, shipped: Path | None = None) -> str | None:
    """Download URL for a companion file (`mmproj-Hy4.1-flash-Q8_0.gguf`, `Hy4.1-flash-DFly2.1-Q8_0.gguf`, or legacy `mmproj-Hy4.1-flash-bf16.gguf`)."""
    if name == VISION_FILE:
        vbases = vision_sources(env=env, shipped=shipped)
        return f"{vbases[0]}/{name}" if vbases else None
    bases = companion_sources(env=env, shipped=shipped)
    return f"{bases[0]}/{name}" if (bases and name in COMPANION_FILES) else None


def files_of(build: str, vision: bool = True, *, dfly: bool = True, shard2_present: bool = False,
             engram_quant: object = "bf16", env: dict | None = None, shipped: Path | None = None) -> list[str]:
    """The files one choice needs, in download order: trunk/shard 1, Engram/shard 2 (omitted when deduplicated /
    already verified on disk), plus Q8 DFly2.1 drafter (on by default; NEVER BF16) and Q8 Vision mmproj (on by default)."""
    canon = canonical(build) or build
    shards = shard_names(canon, engram_quant=engram_quant)
    out = [shards[0]] if shard2_present else list(shards)
    has_comp_src = bool(companion_sources(env=env, shipped=shipped))
    if canon in GSQ_RCO_BUILDS:
        if dfly:
            out.append(GSQ_RCO_DFLY_FILE)
        if vision:
            out.append(VISION_FILE)
        return out
    if dfly and (DFLY_FILE in FILES or has_comp_src):
        out.append(DFLY_FILE)
    if vision:
        out.append(VISION_FILE)
    return out


def size_of(name: str) -> int | None:
    got = GSQ_RCO_FILES.get(name) or FILES.get(name) or XYLOLABS_FILES.get(name) or COMPANION_FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = GSQ_RCO_FILES.get(name) or FILES.get(name) or XYLOLABS_FILES.get(name) or COMPANION_FILES.get(name)
    return got[1] if got else None


def url_of(name: str, env: dict | None = None, shipped: Path | None = None) -> str:
    if name == GSQ_RCO_ENGRAM_IQ4_FILE:
        return GSQ_RCO_ENGRAM_IQ4_URL
    if name in COMPANION_FILES:
        c_url = companion_url_of(name, env=env, shipped=shipped)
        if c_url:
            return c_url
    if name in GSQ_RCO_FILES:
        return f"{GSQ_RCO_BASE}/{name}"
    if name in XYLOLABS_FILES:
        return f"{XYLOLABS_BASE}/{name}"
    return f"{BASE}/{name}"


def pins() -> dict[str, tuple[int, str]]:
    """The (bytes, sha256) of every pinned file (ISTA-DASLab GSQ-RCO + AngelSlim + Xylolabs + verified Phase 0 companions)."""
    return {**GSQ_RCO_FILES, **FILES, **XYLOLABS_FILES, **COMPANION_FILES}


def download_gb(build: str, vision: bool = True, *, dfly: bool = True, shard2_present: bool = False,
                engram_quant: object = "bf16") -> float:
    return round(sum(size_of(n) or 0 for n in files_of(build, vision, dfly=dfly, shard2_present=shard2_present,
                                                       engram_quant=engram_quant)) / 1e9, 1)


def model_gb(build: str) -> float:
    """The trunk / first shard, which sits in RAM and VRAM (the Engram table streams from SSD on demand)."""
    return round((size_of(first_shard_name(build)) or 0) / 1e9, 1)


def ram_need_gb(build: str) -> int:
    return int(build_meta(build)["ram_need_gb"])


def model_key(build: str) -> str:
    """"IQ2_CH" -> the lower-case model id in a run config's file name and tag: hy4-flash-iq2_ch."""
    canon = canonical(build) or build
    return f"{FAMILY}-{canon.lower()}"


def file_sha256(path: str | os.PathLike, *, chunk_bytes: int = 8 << 20) -> str:
    """Compute the full lowercase hex SHA-256 of `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def verify_shard2(path: str | os.PathLike, *, expected_bytes: int = SHARD2_BYTES, expected_sha256: str = SHARD2_SHA256,
                  actual_sha256: str | None = None) -> str:
    """Verify a Hy4.1 Engram Shard-2 / standalone Engram GGUF file.

    - Strictly rejects legacy Hy4.0 Shard 2 (`ecd6a0ecd7f258...` / `e0d56c25696e2f...`) with a clear error message
      so Hy4.0 and Hy4.1 Engram tables are never silently mixed.
    - When verifying with default AngelSlim parameters, valid non-FP8 Hy4.1 Engram GGUFs (`BF16` `ngram.gguf`,
      `IQ4_NL` Xylolabs Shard 2, `Q8_0`, `F16`) are accepted via header + Hy4.0 guard instead of being falsely
      rejected for not matching AngelSlim's FP8 Shard-2 SHA-256.
    - For AngelSlim FP8 Shard 2 or any explicit `(expected_bytes, expected_sha256)` pin, exact byte length and full
      SHA-256 verification remain strictly enforced.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Hy4.1-Flash Shard 2 is missing: {p}")
    size = p.stat().st_size
    if actual_sha256 is not None:
        _check_hy40_digest(p.name, actual_sha256, expected_sha256)
    default_pin = (expected_bytes == SHARD2_BYTES and expected_sha256.lower() == SHARD2_SHA256.lower())
    if default_pin and size != SHARD2_BYTES:
        info = inspect_engram_gguf(p)
        if info is not None and info["type_id"] in (1, 8, 20, 30):
            verified = verify_engram_gguf(p, actual_sha256=actual_sha256)
            return verified["sha256"] or f"gguf:{verified['type_name'].lower()}:{size}"
    if expected_bytes > 0 and size != expected_bytes:
        raise ValueError(
            f"Hy4.1-Flash Shard 2 size mismatch for {p.name}: got {size:,} bytes, expected {expected_bytes:,} bytes."
        )
    digest = (actual_sha256 or file_sha256(p)).strip().lower()
    _check_hy40_digest(p.name, digest, expected_sha256)
    if digest != expected_sha256.lower():
        raise ValueError(
            f"Hy4.1-Flash Shard 2 SHA-256 mismatch for {p.name}: got {digest[:14]}..., expected {expected_sha256[:14]}..."
        )
    return digest


def _done_mark_sha(path: Path, expected_sha256: str) -> str | None:
    """Return `expected_sha256` if `<path>.done` already records that exact verified SHA-256 and `path` has not been
    modified since the mark was written (avoids re-hashing 63-127 GB Engram tables on subsequent quant installs)."""
    if not expected_sha256:
        return None
    mark = path.with_name(path.name + ".done")
    try:
        if not mark.is_file():
            return None
        if path.stat().st_mtime_ns > mark.stat().st_mtime_ns + 2_000_000_000:
            return None
        text = mark.read_text(encoding="utf-8", errors="replace")
        if f"sha256 {expected_sha256}" in text:
            return expected_sha256
    except OSError:
        return None
    return None


def find_existing_shard2(folder: str | os.PathLike, *, verify: bool = True, expected_bytes: int = SHARD2_BYTES,
                         expected_sha256: str = SHARD2_SHA256) -> Path | None:
    """Locate an already-downloaded, valid Hy4.1 Shard 2 in `folder` (from any Hy4.1 quant or canonical shared name)
    so installing a second quant reuses it and saves 59 GiB on disk. Rejects Hy4.0 Shard 2 via full SHA-256."""
    base = Path(folder)
    if not base.is_dir():
        return None
    candidates: list[Path] = []
    shared = base / SHARD2_SHARED_NAME
    if shared.is_file():
        candidates.append(shared)
    for b in (*ANGELSLIM_ORDER, *XYLOLABS_ORDER):
        p = base / second_shard_name(b)
        if p.is_file() and p not in candidates:
            candidates.append(p)
    for p in sorted(base.glob("Hy4.1-flash-*-00002-of-00002.gguf")):
        if p.is_file() and p not in candidates:
            candidates.append(p)
    for cand in candidates:
        if cand.with_name(cand.name + ".part").exists():
            continue
        try:
            if expected_bytes > 0 and cand.stat().st_size != expected_bytes:
                continue
            if verify:
                verify_shard2(cand, expected_bytes=expected_bytes, expected_sha256=expected_sha256,
                              actual_sha256=_done_mark_sha(cand, expected_sha256))
            return cand
        except (OSError, ValueError):
            continue
    return None


def deduplicate_shard2(folder: str | os.PathLike, build: str, *, verify: bool = True,
                       expected_bytes: int = SHARD2_BYTES, expected_sha256: str = SHARD2_SHA256) -> Path | None:
    """Ensure `<folder>/Hy4.1-flash-<build>-00002-of-00002.gguf` reuses an existing verified Hy4.1 Shard 2 in `folder`
    via hardlink (or symlink fallback), avoiding a duplicate 59 GiB download and saving 59 GiB of disk space."""
    base = Path(folder)
    target = base / second_shard_name(build)
    if target.is_file() and not target.with_name(target.name + ".part").exists():
        if verify:
            verify_shard2(target, expected_bytes=expected_bytes, expected_sha256=expected_sha256,
                          actual_sha256=_done_mark_sha(target, expected_sha256))
        return target
    existing = find_existing_shard2(base, verify=verify, expected_bytes=expected_bytes, expected_sha256=expected_sha256)
    if existing is None:
        return None
    if existing.resolve() == target.resolve() if target.exists() else False:
        return target
    try:
        os.link(existing, target)
        return target
    except OSError:
        try:
            os.symlink(existing.name, target)
            return target
        except OSError:
            return existing


def find_existing_gsq_engram(folder: str | os.PathLike, *, verify: bool = True,
                             expected_bytes: int | None = None,
                             expected_sha256: str | None = None,
                             engram_quant: object = "bf16") -> Path | None:
    """Locate an already-downloaded, verified GSQ-RCO Engram (`Hy4.1-flash-Engram-BF16.gguf` / `ngram.gguf` for BF16,
    or `Hy4.1-flash-Engram-IQ4_NL.gguf` / verified Xylolabs IQ4_NL Shard 2 for `iq4_nl`) in `folder`."""
    base = Path(folder)
    if not base.is_dir():
        return None
    eq = normalize_engram_quant(engram_quant)
    efn, def_bytes, def_sha, _gb, _gib, _tp = gsq_engram_spec(eq)
    exp_b = def_bytes if expected_bytes is None else expected_bytes
    exp_s = def_sha if expected_sha256 is None else expected_sha256
    candidates: list[Path] = []
    if eq == "iq4_nl":
        for nm in (GSQ_RCO_ENGRAM_IQ4_FILE, *(second_shard_name(b) for b in XYLOLABS_ORDER)):
            p = base / nm
            if p.is_file() and p not in candidates:
                candidates.append(p)
        for p in sorted(base.glob("Hy4.1-flash-*-00002-of-00002.gguf")):
            if p.is_file() and p not in candidates:
                candidates.append(p)
    else:
        for nm in (GSQ_RCO_ENGRAM_FILE, GSQ_RCO_ENGRAM_ALIAS):
            p = base / nm
            if p.is_file() and p not in candidates:
                candidates.append(p)
    for cand in candidates:
        if cand.with_name(cand.name + ".part").exists():
            continue
        try:
            if exp_b > 0 and cand.stat().st_size != exp_b:
                continue
            if verify:
                cached = _done_mark_sha(cand, exp_s)
                verify_engram_gguf(cand, expected_bytes=exp_b, expected_sha256=exp_s,
                                   actual_sha256=cached, full_hash=(cached is None))
            return cand
        except (OSError, ValueError):
            continue
    return None


def deduplicate_gsq_engram(folder: str | os.PathLike, *, verify: bool = True,
                           expected_bytes: int | None = None,
                           expected_sha256: str | None = None,
                           engram_quant: object = "bf16") -> Path | None:
    """Ensure `<folder>/<engram_file>` reuses an existing verified GSQ-RCO Engram (BF16 or optional 33.2 GiB IQ4_NL)
    via hardlink/symlink without re-downloading."""
    base = Path(folder)
    eq = normalize_engram_quant(engram_quant)
    efn, def_bytes, def_sha, _gb, _gib, _tp = gsq_engram_spec(eq)
    exp_b = def_bytes if expected_bytes is None else expected_bytes
    exp_s = def_sha if expected_sha256 is None else expected_sha256
    target = base / efn
    if target.is_file() and not target.with_name(target.name + ".part").exists():
        if exp_b <= 0 or target.stat().st_size == exp_b:
            if verify:
                cached = _done_mark_sha(target, exp_s)
                verify_engram_gguf(target, expected_bytes=exp_b, expected_sha256=exp_s,
                                   actual_sha256=cached, full_hash=(cached is None))
            return target
    existing = find_existing_gsq_engram(base, verify=verify, expected_bytes=exp_b, expected_sha256=exp_s, engram_quant=eq)
    if existing is None:
        return None
    if target.exists() and existing.resolve() == target.resolve():
        return target
    try:
        os.link(existing, target)
        return target
    except OSError:
        try:
            os.symlink(existing.name, target)
            return target
        except OSError:
            return existing


def find_local_companion(folder: str | os.PathLike, filename: str) -> Path | None:
    """Return `<folder>/<filename>` if present and finished (no `.part`), else None.
    For `VISION_FILE`, also accepts an already-installed legacy `mmproj-Hy4.1-flash-bf16.gguf` on disk."""
    names = VISION_ALT_FILES if filename == VISION_FILE else (filename,)
    for nm in names:
        p = Path(folder) / nm
        try:
            if p.is_file() and p.stat().st_size > 0 and not p.with_name(p.name + ".part").exists():
                return p
        except OSError:
            continue
    return None


def is_default_dfly_candidate(path: str | os.PathLike) -> bool:
    """True when `path` is an eligible default Q8 DFly drafter (never auto-selects BF16/F16 drafters such as `dfly-BF16.gguf`)."""
    p = Path(path)
    low = p.name.lower()
    if any(tok in low for tok in ("bf16", "f16", "fp16")):
        return False
    if p.is_file():
        info = inspect_dfly_gguf(p)
        if info is not None and info.get("matrix_types") and "Q8_0" not in info["matrix_types"]:
            return False
    return True


def find_local_dfly(folder: str | os.PathLike, *, exclude: str | os.PathLike | None = None,
                    prefer: str | None = None) -> Path | None:
    """Auto-discover a local Q8 Hy4.1 DFly drafter GGUF in `folder`:
    preferred Q8 file (if set) -> `Hy4.1-flash-DFly2.1-Q8_0.gguf` -> `dfly-Hy4.1-flash-Q8_0.gguf` -> `dfly-Q8_0.gguf`
    -> any other non-BF16/non-F16 `dfly*.gguf`.
    Per owner policy, `dfly-Hy4.1-flash-BF16.gguf` / `dfly-BF16.gguf` is NEVER auto-selected (users may still pass `--dfly-model` explicitly)."""
    base = Path(folder)
    if not base.is_dir():
        return None
    excl = os.path.normcase(str(Path(exclude).absolute())) if exclude else None
    candidates: list[Path] = []
    ordered_defaults = ([prefer] if prefer else []) + list(DFLY_DEFAULT_FILES)
    for name in ordered_defaults:
        p = base / name
        if p.is_file() and p not in candidates:
            candidates.append(p)
    try:
        for p in sorted(base.glob("*.gguf"), key=lambda x: x.name.lower()):
            if p.is_file() and is_dfly_gguf_name(p.name) and p not in candidates:
                candidates.append(p)
    except OSError:
        pass
    for cand in candidates:
        if excl and os.path.normcase(str(cand.absolute())) == excl:
            continue
        try:
            if cand.stat().st_size > 0 and not cand.with_name(cand.name + ".part").exists() and is_default_dfly_candidate(cand):
                return cand
        except OSError:
            continue
    return None


def find_local_engram(folder: str | os.PathLike, *, model_path: str | os.PathLike | None = None,
                      verify: bool = True, raise_on_hy40: bool = True, full_hash: bool = False) -> Path | None:
    """Locate a separate Hy4.1 Engram GGUF beside a single-file trunk (e.g. GSQ-RCO `Hy4.1-flash-Engram-BF16.gguf`
    or local alias `ngram.gguf` in BF16, shared `Hy4.1-flash-engram-00002-of-00002.gguf`, `*engram*.gguf`, or an un-paired Shard 2).

    Accepts valid `BF16`, `IQ4_NL`, `Q8_0`, `F16`, and Hy4.1 `F8_E4M3` Engrams while strictly rejecting
    legacy Hy4.0 FP8 Shard-2 SHAs (propagating the Hy4.0 ValueError when `raise_on_hy40=True`)."""
    base = Path(folder)
    if not base.is_dir():
        return None
    excl = os.path.normcase(str(Path(model_path).absolute())) if model_path else None
    candidates: list[Path] = []
    # Priority 1: GSQ-RCO BF16 / optional IQ4_NL Engram and local alias `ngram.gguf`
    for exact in (GSQ_RCO_ENGRAM_FILE, GSQ_RCO_ENGRAM_IQ4_FILE, GSQ_RCO_ENGRAM_ALIAS, SHARD2_SHARED_NAME):
        p = base / exact
        if p.is_file() and p not in candidates:
            candidates.append(p)
    # Priority 2: any `*ngram*.gguf` or `*engram*.gguf`
    try:
        all_ggufs = sorted(base.glob("*.gguf"), key=lambda x: x.name.lower())
    except OSError:
        all_ggufs = []
    for p in all_ggufs:
        low = p.name.lower()
        if p.is_file() and p not in candidates and ("ngram" in low or "engram" in low):
            candidates.append(p)
    # Priority 3: Hy4.1 Shard-2 files (for single-file trunks paired with an AngelSlim/Xylolabs Shard 2)
    for p in all_ggufs:
        if p.is_file() and p not in candidates and is_shard2_name(p.name):
            candidates.append(p)

    hy40_error: ValueError | None = None
    for cand in candidates:
        if excl and os.path.normcase(str(cand.absolute())) == excl:
            continue
        if cand.with_name(cand.name + ".part").exists():
            continue
        try:
            if cand.stat().st_size <= 0:
                continue
        except OSError:
            continue
        if not verify:
            return cand
        try:
            verify_engram_gguf(cand, full_hash=full_hash)
            return cand
        except ValueError as exc:
            if "Hy4.0" in str(exc):
                hy40_error = exc
            continue
    if hy40_error is not None and raise_on_hy40:
        raise hy40_error
    return None


def gsq_rco_fit(build: str, ram_gb: float | None, vram_gb: float | None = None, *, unified: bool = False,
                platform: str | None = None, context: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
                vision: bool = True, vision_mode: str = "auto", engram_quant: object = "bf16") -> dict:
    """RAM/VRAM/SSD placement estimate for Hy4.1 GSQ-RCO single-file trunks (44/54/59/69 GB) + shared BF16 (118.02 GiB)
    or optional compact IQ4_NL (33.19 GiB) Engram table across Linux, Windows, macOS, and DGX Spark."""
    canon = canonical_gsq_rco(build)
    if canon is None:
        raise ValueError(f"Unknown Hy4.1 GSQ-RCO build: {build!r}")
    meta = GSQ_RCO_BUILDS[canon]
    eq = normalize_engram_quant(engram_quant)
    efn, _eb, _es, _egb, egib, etype = gsq_engram_spec(eq)
    plat = str(platform or sys.platform).lower()
    is_win = plat.startswith("win")
    is_mac = plat == "darwin"
    kv_eff = "fp16" if (is_mac and kv == DEFAULT_KV) else kv
    kv_gib = swa_kv_gib(context, kv_eff)
    eff_vmode = default_vision_mode(vram_gb, unified=unified) if vision_mode == "auto" else vision_mode
    vis_vram = 0.95 if (vision and eff_vmode == "gpu") else 0.0
    vis_ram = 0.95 if (vision and eff_vmode == "cpu") else 0.0
    engram_gib = float(egib)
    trunk_gib = float(meta["trunk_gib"])
    dense_gib = float(meta["dense_gib"])
    routed_gib = float(meta["routed_gib"])
    hot_engram_cache_gib = 0.90

    if not ram_gb:
        return {
            "build": canon,
            "file": meta["file"],
            "engram_file": efn,
            "engram_quant": eq,
            "engram_type": etype,
            "level": "unknown",
            "trunk_mode": "unknown",
            "engram_tier": "ssd_async",
            "trunk_vram_gib": 0.0,
            "trunk_ram_gib": 0.0,
            "trunk_ssd_gib": round(trunk_gib, 2),
            "engram_gib": engram_gib,
            "kv_gib": kv_gib,
            "vision_mode": eff_vmode,
            "unified": bool(unified),
            "platform": plat,
        }

    ram = float(ram_gb)
    vram = float(vram_gb or 0.0)
    os_reserve = (8.0 if is_win else 6.0) if not unified else (12.0 if is_mac else 10.0)
    wddm_floor = (1.1 if vram >= 11.0 else 0.65) if (is_win and not unified) else (0.5 if not unified else 0.0)

    if unified:
        pool = max(0.0, ram - os_reserve - kv_gib - (0.95 if vision else 0.0) - hot_engram_cache_gib)
        trunk_held = min(trunk_gib, pool)
        trunk_ssd = max(0.0, trunk_gib - trunk_held)
        leftover_for_engram = max(0.0, pool - trunk_held)
        if leftover_for_engram >= engram_gib + 4.0:
            engram_tier = "ram_resident"
            engram_ram = engram_gib
        elif leftover_for_engram >= 16.0:
            engram_tier = "hybrid_cache_ssd"
            engram_ram = round(min(engram_gib, leftover_for_engram * 0.5), 2)
        else:
            engram_tier = "ssd_async"
            engram_ram = hot_engram_cache_gib
        trunk_mode = "full_memory" if trunk_ssd <= 0.05 else ("near_resident_ssd" if trunk_ssd <= 5.0 else "ssd_stream")
        level = "ok" if trunk_ssd <= 0.05 else "tight"
        return {
            "build": canon,
            "file": meta["file"],
            "engram_file": efn,
            "engram_quant": eq,
            "engram_type": etype,
            "level": level,
            "trunk_mode": trunk_mode,
            "engram_tier": engram_tier,
            "trunk_vram_gib": round(trunk_held, 2),
            "trunk_ram_gib": 0.0,
            "trunk_ssd_gib": round(trunk_ssd, 2),
            "engram_ram_gib": round(engram_ram, 2),
            "engram_gib": engram_gib,
            "kv_gib": kv_gib,
            "vision_mode": eff_vmode,
            "unified": True,
            "platform": plat,
        }

    gpu_room = max(0.0, vram - dense_gib - kv_gib - vis_vram - wddm_floor)
    ram_room = max(0.0, ram - os_reserve - hot_engram_cache_gib - vis_ram)
    in_vram = min(routed_gib, gpu_room)
    in_ram = min(routed_gib - in_vram, ram_room)
    trunk_ssd = max(0.0, routed_gib - in_vram - in_ram)
    leftover_ram = max(0.0, ram_room - in_ram)
    if leftover_ram >= engram_gib + 8.0:
        engram_tier = "ram_resident"
        engram_ram = engram_gib
    elif leftover_ram >= 24.0:
        engram_tier = "hybrid_cache_ssd"
        engram_ram = round(min(engram_gib, leftover_ram * 0.5), 2)
    else:
        engram_tier = "ssd_async"
        engram_ram = hot_engram_cache_gib
    trunk_mode = "full_memory" if trunk_ssd <= 0.05 else ("near_resident_ssd" if trunk_ssd <= 5.0 else "ssd_stream")
    level = "ok" if trunk_ssd <= 0.05 else "tight"
    return {
        "build": canon,
        "file": meta["file"],
        "engram_file": efn,
        "engram_quant": eq,
        "engram_type": etype,
        "level": level,
        "trunk_mode": trunk_mode,
        "engram_tier": engram_tier,
        "trunk_vram_gib": round(in_vram, 2),
        "trunk_ram_gib": round(in_ram, 2),
        "trunk_ssd_gib": round(trunk_ssd, 2),
        "engram_ram_gib": round(engram_ram, 2),
        "engram_gib": engram_gib,
        "kv_gib": kv_gib,
        "vision_mode": eff_vmode,
        "unified": False,
        "platform": plat,
    }


def recommend_gsq_rco(ram_gb: float | None, vram_gb: float | None = None, *, unified: bool = False,
                      platform: str | None = None, context: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
                      vision: bool = True) -> dict:
    """Pick the highest-quality GSQ-RCO trunk (`GSQ-RCO-3.5` down to `GSQ-RCO-2.25`) whose trunk fits in memory
    without trunk SSD spill, falling back to `GSQ-RCO-2.25` when tight (Engram streams cleanly from NVMe)."""
    for cand in reversed(GSQ_RCO_ORDER):
        fit = gsq_rco_fit(cand, ram_gb, vram_gb, unified=unified, platform=platform, context=context, kv=kv, vision=vision)
        if fit["trunk_mode"] == "full_memory":
            return fit
    return gsq_rco_fit(GSQ_RCO_ORDER[0], ram_gb, vram_gb, unified=unified, platform=platform, context=context, kv=kv, vision=vision)


def recommend_v4(ram_gb: float | None, vram_gb: float | None = None, *, unified: bool = False,
                 ssd_store_available: bool = True) -> dict:
    """Plan 3 V4 RAM x VRAM quant advisor (mirrors engine/include/strata/hy4flash_gguf/quant_advisor.hpp).
    Reserves 16 GiB host RAM for OS/buffers/dense+KV and prefers zero-SSD fits before invoking S2.
    Returns dict: build, mode ('full'|'split'|'ssd_store'), tier ('normal'|'less-memory'|'warning'),
    expert_gib, ref_kl, ref_top1_pct, needs_ssd_store, resident_experts, source, note."""
    ram = float(ram_gb or 0.0)
    vram = float(vram_gb or 0.0) if vram_gb is not None else (ram if unified else 0.0)
    if unified:
        # X2: On 128 GB Macs/UMA, Metal's ~70% resident ceiling (~77 GiB after 12 GiB reserve) cannot hold
        # Q4_K_M (97.8 GiB) resident — Q4_K_M streams at ~8 tok/s vs ~25+ tok/s for resident quants.
        # Recommend resident GSQ-RCO Q2_K_XL / IQ2_S / IQ2_XXS (or AngelSlim IQ2_AH) on 128 GB UMA,
        # reserving Q4_K_M for >= 160 GB (192 GB / 256 GB / 512 GB) unified rigs.
        if ram >= 160.0:
            return {"build": "Q4_K_M", "mode": "full", "tier": "normal", "expert_gib": 83.4,
                    "ref_kl": 0.0136, "ref_top1_pct": 97.5, "needs_ssd_store": False,
                    "resident_experts": False, "source": "angelslim",
                    "note": "All experts fit resident in >=192 GB unified memory; IQ3_S optional for ~1.36-1.43x higher tok/s"}
        if ram >= 120.0:
            return {"build": "GSQ-RCO-Q2_K_XL", "mode": "full", "tier": "normal", "expert_gib": 47.9,
                    "ref_kl": 0.025, "ref_top1_pct": 96.5, "needs_ssd_store": False,
                    "resident_experts": False, "source": "gsq-rco",
                    "note": "Stays 100% resident on 128 GB Macs/UMA (3x faster than streaming Q4_K_M); GSQ-RCO-IQ2_S, GSQ-RCO-IQ2_XXS, and AngelSlim IQ2_AH also stay resident"}
        if ram >= 90.0:
            return {"build": "GSQ-RCO-IQ2_S", "mode": "full", "tier": "less-memory", "expert_gib": 43.6,
                    "ref_kl": 0.035, "ref_top1_pct": 96.0, "needs_ssd_store": False,
                    "resident_experts": False, "source": "gsq-rco",
                    "note": "GSQ-RCO-IQ2_S fits 96 GB unified memory resident (GSQ-RCO-IQ2_XXS also supported)"}
        if ram >= 60.0:
            return {"build": "IQ2_M", "mode": "full", "tier": "warning", "expert_gib": 44.9,
                    "ref_kl": 0.1084, "ref_top1_pct": 93.6, "needs_ssd_store": False,
                    "resident_experts": False, "source": "xylolabs",
                    "note": "IQ2_M fits 64 GB unified memory without SSD reads (GSQ-RCO-IQ2_XXS and IQ2_AH also supported)"}
        return {"build": "IQ2_CH", "mode": "ssd_store" if ssd_store_available else "full",
                "tier": "warning", "expert_gib": 41.5, "ref_kl": 0.2742, "ref_top1_pct": 88.6,
                "needs_ssd_store": bool(ssd_store_available), "resident_experts": False, "source": "angelslim",
                "note": "Tight unified pool: IQ2_CH with SSD store (S2)"}

    if ram >= 120.0:
        return {"build": "Q4_K_M", "mode": "full", "tier": "normal", "expert_gib": 83.4,
                "ref_kl": 0.0136, "ref_top1_pct": 97.5, "needs_ssd_store": False,
                "resident_experts": False, "source": "angelslim",
                "note": "All experts fit in RAM; IQ3_S optional for ~1.36-1.43x higher tok/s"}
    if ram >= 90.0:
        note = ("IQ4_XS fits full in RAM (or Q4_K_M in --resident-experts split mode)"
                if vram >= 22.0 else "IQ4_XS fits full in RAM with Normal quality tier (KL <= 0.025)")
        return {"build": "IQ4_XS", "mode": "full", "tier": "normal", "expert_gib": 73.5,
                "ref_kl": 0.0229, "ref_top1_pct": 96.8, "needs_ssd_store": False,
                "resident_experts": False, "source": "xylolabs", "note": note}
    if ram >= 60.0:
        if vram >= 30.0:
            return {"build": "IQ3_S", "mode": "split", "tier": "less-memory", "expert_gib": 59.8,
                    "ref_kl": 0.0268, "ref_top1_pct": 96.7, "needs_ssd_store": False,
                    "resident_experts": True, "source": "xylolabs",
                    "note": "IQ3_S fits cleanly in 32 GB VRAM + 64 GB RAM split with zero SSD reads"}
        if vram >= 22.0:
            return {"build": "IQ3_XXS", "mode": "split", "tier": "less-memory", "expert_gib": 53.0,
                    "ref_kl": 0.0437, "ref_top1_pct": 95.6, "needs_ssd_store": False,
                    "resident_experts": True, "source": "xylolabs",
                    "note": "IQ3_XXS split fits zero-SSD (IQ3_S also viable with Direct-IO SSD store)"}
        return {"build": "IQ2_M", "mode": "full", "tier": "warning", "expert_gib": 44.9,
                "ref_kl": 0.1084, "ref_top1_pct": 93.6, "needs_ssd_store": False,
                "resident_experts": False, "source": "xylolabs",
                "note": ("IQ2_M fits zero-SSD; IQ3_S available via Direct-IO SSD store for lower KL"
                         if ssd_store_available else "IQ2_M fits in 64 GB RAM without SSD reads")}
    if ram >= 44.0:
        if vram >= 30.0:
            return {"build": "IQ2_M", "mode": "split", "tier": "warning", "expert_gib": 44.9,
                    "ref_kl": 0.1084, "ref_top1_pct": 93.6, "needs_ssd_store": False,
                    "resident_experts": True, "source": "xylolabs",
                    "note": "IQ2_M fits in 32 GB VRAM + 48 GB RAM split"}
        if vram >= 22.0:
            return {"build": "IQ2_CH", "mode": "split", "tier": "warning", "expert_gib": 41.5,
                    "ref_kl": 0.2742, "ref_top1_pct": 88.6, "needs_ssd_store": False,
                    "resident_experts": True, "source": "angelslim",
                    "note": "IQ2_CH split fits zero-SSD (IQ2_M available with Direct-IO SSD store)"}
        return {"build": "IQ2_M", "mode": "ssd_store", "tier": "warning", "expert_gib": 44.9,
                "ref_kl": 0.1084, "ref_top1_pct": 93.6, "needs_ssd_store": True,
                "resident_experts": False, "source": "xylolabs",
                "note": "IQ2_M with Direct-IO SSD store (S2)"}
    return {"build": "IQ2_CH", "mode": "ssd_store", "tier": "warning", "expert_gib": 41.5,
            "ref_kl": 0.2742, "ref_top1_pct": 88.6, "needs_ssd_store": True,
            "resident_experts": False, "source": "angelslim",
            "note": "32 GB RAM: IQ2_CH with Direct-IO SSD store (do not use Q4_K_M on 32 GB RAM)"}


def v4_advisor_table(*, ssd_store_available: bool = True) -> list[dict]:
    """Return the Plan 3 V4 RAM x VRAM matrix rows (filtering out S2-only entries when ssd_store_available=False)."""
    rows: list[dict] = []
    for ram in (32, 48, 64, 96, 128):
        for vram in (16, 24, 32):
            rec = recommend_v4(ram, vram, ssd_store_available=ssd_store_available)
            if not ssd_store_available and rec["needs_ssd_store"]:
                continue
            rows.append({"ram_gb": ram, "vram_gb": vram, **rec})
    return rows


def recommend(ram_gb: float | None, vram_gb: float | None = None, *, unified: bool = False) -> str:
    """Auto-recommend the best Hy4.1-Flash GGUF build for this hardware:
      - `IQ2_CH`: 12–24 GB VRAM / 64 GB RAM (41.44 GiB routed bank — 2.0x less traffic than Q4_K_M)
      - `IQ2_AH`: 64–128 GB Mac (unified: stays 100% resident on 128 GB Mac at ~25.8 tok/s vs non-resident Q4_K_M ~8.1 tok/s, X2)
                  or 24–32 GB VRAM + 80+ GB RAM
      - `Q4_K_M`: 128 GB+ discrete RAM + 32–96 GB VRAM, or 192 GB+ unified memory (fits 100% resident)
    """
    ram = float(ram_gb or 0.0)
    vram = None if vram_gb is None else float(vram_gb)
    if not ram:
        return DEFAULT_BUILD
    if unified:
        if ram >= 160.0:
            return FULL_BUILD
        if ram >= 60.0:
            return BALANCED_BUILD
        return COMPACT_BUILD
    if ram >= 124.0 and (vram is None or vram >= 30.0):
        return FULL_BUILD
    if ram >= 80.0 and (vram is None or vram >= 24.0):
        return BALANCED_BUILD
    return COMPACT_BUILD


def fit_words(build: str, ram_gb: float | None, vram_gb: float | None = None, *, unified: bool = False,
              context: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV) -> dict:
    """How this PC meets `build`'s memory need (accounting for 30x512 SWA ring KV = 1.70 GiB FP16 / <1.0 GiB Q8_0 @ 128K):
    {"level": "ok" | "tight" | "unknown", "text": plain words, "suggest": a smaller build or None, "kv_gib": float}.
    A warning, never a refusal (the engine streams overflow experts from NVMe/SSD automatically)."""
    canon = canonical(build) or build
    meta = build_meta(canon)
    need = int(meta["ram_need_gb"])
    kv_gib = swa_kv_gib(context, kv)
    if not ram_gb:
        return {"level": "unknown", "text": "", "suggest": None, "kv_gib": kv_gib}
    ram = float(ram_gb)
    vram = float(vram_gb or 0.0)
    effective_pool = ram if unified else (ram + max(0.0, vram - kv_gib - 2.0))
    trunk_gib = float(meta.get("shard1_gib") or meta["trunk_gib"])
    candidates = ("GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_XXS") if canon in GSQ_RCO_BUILDS else ("IQ2_AH", "IQ2_CH")
    # X2: On unified Macs (e.g. 128 GB), Metal's resident ceiling (~70-78% of RAM minus 12 GiB reserve)
    # cannot hold Q4_K_M (97.8 GiB) resident. Only offer a smaller trunk inside the Mac budget.
    if unified and trunk_gib + 12.0 > ram * 0.78:
        suggest = None
        # The Metal reserve grows beyond 128K, outside mac_fit's fixed overhead estimate.
        if context <= DEFAULT_CONTEXT:
            from strata_control import mac_fit

            budget_gib = (mac_fit.gpu_budget_gb(ram) - mac_fit.OVERHEAD_GB) / mac_fit.GIB_GB
            for cand in candidates:
                size_gib = ALL_BUILDS[cand]["shard1_gib"]
                if size_gib < trunk_gib and size_gib <= budget_gib:
                    suggest = cand
                    break
        text = (f"{canon} ({trunk_gib:.1f} GiB trunk) exceeds the resident unified memory ceiling on {ram:.0f} GB "
                f"and will stream experts (slower).")
        if suggest:
            text += f" {suggest} fits the estimated resident budget."
        return {"level": "tight", "text": text, "suggest": suggest, "kv_gib": kv_gib}
    if ram >= need - 4 or effective_pool >= trunk_gib + 6.0:
        return {"level": "ok", "text": "", "suggest": None, "kv_gib": kv_gib}
    suggest = None
    for cand in candidates:
        if cand == canon:
            continue
        c_meta = ALL_BUILDS[cand]
        c_need = int(c_meta["ram_need_gb"])
        c_gib = float(c_meta.get("shard1_gib") or c_meta["trunk_gib"])
        if c_need < need and (ram >= c_need - 4 or effective_pool >= c_gib + 6.0):
            suggest = cand
            break
    if suggest is None:
        fallback = GSQ_RCO_ORDER[0] if canon in GSQ_RCO_BUILDS else COMPACT_BUILD
        if canon != fallback:
            suggest = fallback
    text = (f"{canon} wants about {need} GB of RAM and this PC has {ram:.0f} GB: the experts that do not fit are read from the SSD, which is slower."
            + (f" {suggest} needs about {ram_need_gb(suggest)} GB." if suggest else ""))
    return {"level": "tight", "text": text, "suggest": suggest, "kv_gib": kv_gib}


def local_files(folder: str | os.PathLike, build: str | None = None) -> dict[str, Path]:
    """The Hy4.1-Flash GGUF files already in `folder` at their published size (with shared Engram & Shard-2
    deduplication awareness) and no unfinished `.part` file beside them."""
    out: dict[str, Path] = {}
    base = Path(folder)
    for table in (GSQ_RCO_FILES, FILES, XYLOLABS_FILES, COMPANION_FILES):
        for name, (size, _sha) in table.items():
            path = base / name
            try:
                if path.is_file() and path.stat().st_size == size and not path.with_name(path.name + ".part").exists():
                    out[name] = path
            except OSError:
                continue
    # Local alias `ngram.gguf` at exact GSQ-RCO BF16 Engram size counts for shared Engram deduplication
    if GSQ_RCO_ENGRAM_FILE not in out:
        alias = base / GSQ_RCO_ENGRAM_ALIAS
        try:
            if alias.is_file() and alias.stat().st_size == GSQ_RCO_ENGRAM_BYTES and not alias.with_name(alias.name + ".part").exists():
                out[GSQ_RCO_ENGRAM_FILE] = alias
        except OSError:
            pass
    if build is not None:
        canon = canonical(build) or build
        wanted = set(shard_names(canon)) | {dfly_file_of(canon), VISION_FILE}
        if canon not in GSQ_RCO_BUILDS:
            # If another Hy4.1 build's Shard 2 from the same catalog is already present, report it for deduplication awareness
            s2_name = second_shard_name(canon)
            if s2_name not in out:
                eb, es = engram_pin_of(canon)
                existing_s2 = find_existing_shard2(base, verify=False, expected_bytes=eb, expected_sha256=es)
                if existing_s2 is not None:
                    out[s2_name] = existing_s2
        out = {k: v for k, v in out.items() if k in wanted}
    return out
