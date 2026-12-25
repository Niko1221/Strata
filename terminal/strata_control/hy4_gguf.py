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
import time
from pathlib import Path

FAMILY = "hy4-flash"
TITLE = "Tencent Hy4.1-Flash"
REPO = "AngelSlim/Hy4.1-flash-GGUF"
REVISION = "6e4532ba75ed34cb38480222dc72836f37a4693e"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
LICENSE_URL = f"https://huggingface.co/{REPO}/blob/main/LICENSE"

SUPPORTED_BACKENDS = ("cuda", "hip", "metal", "sycl")
SUPPORTED_VENDORS = ("nvidia", "amd", "apple", "intel")
TUNING_VERSION = "hy41-v1"
ENGINE_NOTE = "Hy4.1-Flash GGUF runs on NVIDIA (CUDA), AMD (HIP), Apple Silicon (Metal), and Intel Arc (SYCL)."

# Companion assets (verified Phase 0 byte counts & SHA-256s hosted at strata-engine/Hy4.1-Flash-Strata;
# base URL read from terminal/data/hy4-sources.json `companion_sources` or overridden via STRATA_HY4_COMPANION_SOURCE)
COMPANION_REPO = "strata-engine/Hy4.1-Flash-Strata"
COMPANION_REVISION = "6b6d5cd2c49537889a02722ad0efda13324aa856"
DFLY_FILE = "Hy4.1-flash-DFly2.1-Q8_0.gguf"
DFLY_BYTES = 907_787_200
DFLY_SHA256 = "bfb88abf8474e5644080265ba4033d78e2c083beaf51155cb14d1c8c2d8bc48b"
VISION_FILE = "mmproj-Hy4.1-flash-bf16.gguf"
VISION_BYTES = 971_849_088
VISION_SHA256 = "1cd7c3b974424f76381ca7ccbf9f896adc6ee87cc0df5c2cf7c6f9e3b8cd2658"
COMPANION_SOURCE_ENV = "STRATA_HY4_COMPANION_SOURCE"

COMPANION_FILES: dict[str, tuple[int, str]] = {
    DFLY_FILE: (DFLY_BYTES, DFLY_SHA256),
    VISION_FILE: (VISION_BYTES, VISION_SHA256),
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
ORDER = ("IQ2_CH", "IQ2_AH", "Q4_K_M")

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
    return isinstance(name, str) and name in BUILDS


def is_pending_build(name: object) -> bool:
    return isinstance(name, str) and name in PENDING_BUILDS


def is_legacy_build(name: object) -> bool:
    return isinstance(name, str) and any(name.lower() == b.lower() for b in LEGACY_HY40_BUILDS)


def canonical(name: object) -> str | None:
    """The published Hy4.1 GGUF build a typed name means (any case), else None."""
    low = str(name or "").strip().lower()
    return next((b for b in BUILDS if b.lower() == low), None)


def shard_names(build: str) -> list[str]:
    return [f"Hy4.1-flash-{build}-00001-of-00002.gguf", f"Hy4.1-flash-{build}-00002-of-00002.gguf"]


def first_shard_name(build: str) -> str:
    return shard_names(build)[0]


def second_shard_name(build: str) -> str:
    return shard_names(build)[1]


def is_shard2_name(name: str) -> bool:
    base = Path(str(name)).name
    return base == SHARD2_SHARED_NAME or bool(_SHARD2_RE.match(base))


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


def companion_url_of(name: str, env: dict | None = None, shipped: Path | None = None) -> str | None:
    """Download URL for a companion file (`Hy4.1-flash-DFly2.1-Q8_0.gguf` or `mmproj-Hy4.1-flash-bf16.gguf`), or None if not yet hosted."""
    bases = companion_sources(env=env, shipped=shipped)
    return f"{bases[0]}/{name}" if (bases and name in COMPANION_FILES) else None


def files_of(build: str, vision: bool = True, *, dfly: bool = True, shard2_present: bool = False,
             env: dict | None = None, shipped: Path | None = None) -> list[str]:
    """The files one choice needs, in download order: shard 1, shard 2 (omitted when deduplicated / already verified on disk),
    plus DFly2.1 drafter (on by default) and Vision mmproj (on by default) when a companion source is configured."""
    shards = shard_names(build)
    out = [shards[0]] if shard2_present else list(shards)
    has_comp_src = bool(companion_sources(env=env, shipped=shipped))
    if dfly and (DFLY_FILE in FILES or has_comp_src):
        out.append(DFLY_FILE)
    if vision and (VISION_FILE in FILES or has_comp_src):
        out.append(VISION_FILE)
    return out


def size_of(name: str) -> int | None:
    got = FILES.get(name) or COMPANION_FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = FILES.get(name) or COMPANION_FILES.get(name)
    return got[1] if got else None


def url_of(name: str, env: dict | None = None, shipped: Path | None = None) -> str:
    if name in COMPANION_FILES:
        c_url = companion_url_of(name, env=env, shipped=shipped)
        if c_url:
            return c_url
    return f"{BASE}/{name}"


def pins() -> dict[str, tuple[int, str]]:
    """The (bytes, sha256) of every pinned file (shards + verified Phase 0 companions), for setup's download check."""
    return {**FILES, **COMPANION_FILES}


def download_gb(build: str, vision: bool = True, *, dfly: bool = True, shard2_present: bool = False) -> float:
    return round(sum(size_of(n) or 0 for n in files_of(build, vision, dfly=dfly, shard2_present=shard2_present)) / 1e9, 1)


def model_gb(build: str) -> float:
    """The first shard, which is what sits in RAM and VRAM (the 59 GiB Engram shard streams from SSD on demand)."""
    return round((size_of(first_shard_name(build)) or 0) / 1e9, 1)


def ram_need_gb(build: str) -> int:
    return int(BUILDS[build]["ram_need_gb"])


def model_key(build: str) -> str:
    """"IQ2_CH" -> the lower-case model id in a run config's file name and tag: hy4-flash-iq2_ch."""
    return f"{FAMILY}-{build.lower()}"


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
    """Strictly verify a Hy4.1 Engram Shard-2 file by size AND full SHA-256.

    Explicitly rejects Hy4.0's same-size Shard 2 (`ecd6a0ecd7f258...` / `e0d56c25696e2f...`) with a clear error message
    so Hy4.0 and Hy4.1 Engram tables are never silently mixed.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Hy4.1-Flash Shard 2 is missing: {p}")
    size = p.stat().st_size
    if expected_bytes > 0 and size != expected_bytes:
        raise ValueError(
            f"Hy4.1-Flash Shard 2 size mismatch for {p.name}: got {size:,} bytes, expected {expected_bytes:,} bytes."
        )
    digest = (actual_sha256 or file_sha256(p)).strip().lower()
    if digest in HY40_SHARD2_SHAS:
        legacy_name = HY40_SHARD2_SHAS[digest]
        raise ValueError(
            f"Incompatible Hy4.0 Engram Shard 2 rejected ({p.name}, {legacy_name}, SHA-256 {digest[:14]}...): "
            f"Hy4.0 and Hy4.1 Shard 2 have the exact same byte size ({SHARD2_BYTES:,} B) but different Engram weights. "
            f"Hy4.1-Flash requires Shard 2 SHA-256 {expected_sha256[:14]}..."
        )
    if digest != expected_sha256.lower():
        raise ValueError(
            f"Hy4.1-Flash Shard 2 SHA-256 mismatch for {p.name}: got {digest[:14]}..., expected {expected_sha256[:14]}..."
        )
    return digest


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
    for b in ORDER:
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
                verify_shard2(cand, expected_bytes=expected_bytes, expected_sha256=expected_sha256)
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
            verify_shard2(target, expected_bytes=expected_bytes, expected_sha256=expected_sha256)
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


def find_local_companion(folder: str | os.PathLike, filename: str) -> Path | None:
    """Return `<folder>/<filename>` if present and finished (no `.part`), else None."""
    p = Path(folder) / filename
    try:
        if p.is_file() and p.stat().st_size > 0 and not p.with_name(p.name + ".part").exists():
            return p
    except OSError:
        return None
    return None


def recommend(ram_gb: float | None, vram_gb: float | None = None, *, unified: bool = False) -> str:
    """Auto-recommend the best Hy4.1-Flash GGUF build for this hardware:
      - `IQ2_CH`: 12–24 GB VRAM / 64 GB RAM (41.44 GiB routed bank — 2.0x less traffic than Q4_K_M)
      - `IQ2_AH`: 64–96 GB Mac (unified) or 24–32 GB VRAM + 80+ GB RAM
      - `Q4_K_M`: 128 GB+ RAM / unified memory + 32–96 GB VRAM
    """
    ram = float(ram_gb or 0.0)
    vram = None if vram_gb is None else float(vram_gb)
    if not ram:
        return DEFAULT_BUILD
    if unified:
        if ram >= 124.0:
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
    need = ram_need_gb(build)
    kv_gib = swa_kv_gib(context, kv)
    if not ram_gb:
        return {"level": "unknown", "text": "", "suggest": None, "kv_gib": kv_gib}
    ram = float(ram_gb)
    vram = float(vram_gb or 0.0)
    effective_pool = ram if unified else (ram + max(0.0, vram - kv_gib - 2.0))
    shard1_gib = float(BUILDS[build]["shard1_gib"])
    if ram >= need - 4 or effective_pool >= shard1_gib + 6.0:
        return {"level": "ok", "text": "", "suggest": None, "kv_gib": kv_gib}
    suggest = None
    for cand in ("IQ2_AH", "IQ2_CH"):
        if cand == build:
            continue
        if ram_need_gb(cand) < need and (ram >= ram_need_gb(cand) - 4 or effective_pool >= float(BUILDS[cand]["shard1_gib"]) + 6.0):
            suggest = cand
            break
    if suggest is None and build != COMPACT_BUILD:
        suggest = COMPACT_BUILD
    text = (f"{build} wants about {need} GB of RAM and this PC has {ram:.0f} GB: the experts that do not fit are read from the SSD, which is slower."
            + (f" {suggest} needs about {ram_need_gb(suggest)} GB." if suggest else ""))
    return {"level": "tight", "text": text, "suggest": suggest, "kv_gib": kv_gib}


def local_files(folder: str | os.PathLike, build: str | None = None) -> dict[str, Path]:
    """The Hy4.1-Flash GGUF files already in `folder` at their published size (with Shard-2 deduplication awareness)
    and no unfinished `.part` file beside them."""
    out: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in FILES.items():
        path = base / name
        try:
            if path.is_file() and path.stat().st_size == size and not path.with_name(path.name + ".part").exists():
                out[name] = path
        except OSError:
            continue
    # Companion files if present locally at their pinned size (or non-empty if unpinned)
    for comp, (c_size, _c_sha) in COMPANION_FILES.items():
        path = base / comp
        try:
            if path.is_file() and path.stat().st_size == c_size and not path.with_name(path.name + ".part").exists():
                out[comp] = path
        except OSError:
            continue
    if build is not None:
        wanted = set(shard_names(build)) | {DFLY_FILE, VISION_FILE}
        # If another Hy4.1 build's Shard 2 is already present, report it for deduplication awareness
        s2_name = second_shard_name(build)
        if s2_name not in out:
            existing_s2 = find_existing_shard2(base, verify=False)
            if existing_s2 is not None:
                out[s2_name] = existing_s2
        out = {k: v for k, v in out.items() if k in wanted}
    return out
