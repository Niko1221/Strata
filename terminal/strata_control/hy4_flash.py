"""Local hy4-flash launch configuration. The HTTP server and runtime supervisor stay shared."""
from __future__ import annotations

import math
import mmap
import os
import re
import subprocess
import sys
from pathlib import Path


PACK_FILES = ("index.txt", "dense.bin", "native_experts.txt", "engram_token_map.bin",
              "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
              "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja")

#: The start context when none is named: 128K, as for every model of Strata (owner, 2026-12-01; the person can always choose less).  With
#: 30x512 SWA ring KV compaction (1.70 GiB FP16 / <1.0 GiB Q8_0 at 128K), Metal's old 33,792 cap is lifted to 128K-256K+.
DEFAULT_CONTEXT = 131072
MAX_CONTEXT = 1048576
METAL_MAX_CONTEXT = 1048576
CONTEXT_STEPS = (1048576, 524288, 262144, 131072, 65536, 32768, 8192, 4096)
DEFAULT_FIT_CONTEXT_STEPS = (131072, 65536, 32768, 16384, 8192)
DEFAULT_PARALLEL = 1
MAX_PARALLEL = 16
PARALLEL_CHOICES = (1, 2, 4, 8)

VENDOR_TO_BACKEND = {"nvidia": "cuda", "amd": "hip", "apple": "metal", "intel": "sycl"}
SUPPORTED_VENDORS = tuple(VENDOR_TO_BACKEND)

RUNTIME_KEYS = (
    "STRATA_HY4_FLASH_MTP_GRAPH",
    "STRATA_HY4_FLASH_MTP_CACHE_ONLY",
)


_CAPABILITY_CACHE: dict[tuple[str, int, int], frozenset[str]] = {}


def runtime_capabilities(exe: str) -> set[str]:
    """Read compiled feature markers without starting CUDA or executing an old binary. The answer is remembered per file (path, size, mtime):
    an installed engine is several hundred MB and a launch asks several times."""
    try:
        st = os.stat(exe)
    except OSError:
        return set()
    key = (os.path.abspath(exe), st.st_size, st.st_mtime_ns)
    if key not in _CAPABILITY_CACHE:
        _CAPABILITY_CACHE[key] = frozenset(_read_capabilities(exe))
    return set(_CAPABILITY_CACHE[key])


def _read_capabilities(exe: str) -> set[str]:
    try:
        with open(exe, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return {name for name, marker in (
                ("sample", b"HY4_FLASH_GPU_SAMPLE enabled"),
                ("window", b"HY4_FLASH_WINDOW_SUPPLY initialized"),
                ("window_cpu", b"HY4_FLASH_WINDOW_CPU enabled"),
                ("window_borrow", b"prefill borrow: verify window drain failed"),
                ("device_residual", b"STRATA_HY4_FLASH_PREFILL_LM_R"),
                ("draft", b"HY4_FLASH_MTP_GRAPH captured"),
                ("conditional", b"window conditional body capture failed"),
                ("vision", b"hy4-flash requires a hy_v4_flash mmproj GGUF"),
                ("vision", b"arch=hy4flash-vision format=gguf"),
                ("vision", b"arch=hy4flash_vision format=gguf"),
                ("vision", b"images=1 version="),
                ("kv_q8", b"HY4_FLASH_KV_Q8 enabled"),
                ("kv_q8", b"HY4_KV_Q8"),
                ("kv_q8", b"kv=fp16,q8_0"),
                # the engine's own text, present only in a build with the Hy4-Flash GGUF engine (CUDA: -DSTRATA_BUILD_HY4_FLASH=ON,
                # Metal: -DSTRATA_BUILD_HY4_FLASH_METAL=ON, HIP: hy4_main.hip.cpp, SYCL: sy_main.cpp); a build without it has none
                ("gguf", b"HY4_FLASH_EXPERT_HOST mode="),
                ("gguf", b"hy4-flash requires a hy_v4_flash mmproj GGUF"),
                ("gguf", b"arch=hy4flash format=gguf"),
                ("gguf", b"formats=gguf"),
                ("gguf", b"strata-hy4-sycl"),
                ("sycl", b"backend=sycl"),
                ("sycl", b"strata-hy4-sycl"),
                ("hip", b"backend=hip"),
                ("hip", b"HY4_KV_Q8"),
                ("metal", b"STRATA_METAL_ARENA_GB"),
                ("dfly5", b"dfly: --draft-max exceeds the GGUF block size minus the anchor"),
                ("dfly21", b"dfly2.1"),
                ("dfly21", b"dfly21"),
                ("dfly", b"--draft dfly requires F16 or Q8_0 KV"),
                ("session_cache_dir", b"--session-cache-dir"),
                ("session_cache_max_gib", b"--session-cache-max-gib"),
                ("session_cache_slots", b"--session-cache-slots"),
                ("conversation_cache_dir", b"--conversation-cache-dir"),
            ) if data.find(marker) >= 0}
    except (OSError, ValueError):
        return set()


NO_GGUF_ENGINE = ("This Strata engine ({exe}) has no Hy4-Flash (GGUF) support. Hy4.1-Flash GGUF is supported on NVIDIA (CUDA), "
                  "AMD (HIP), Apple Silicon (Metal), and Intel Arc (SYCL) engines. Update Strata (`strata update`), or pass --engine-path "
                  "to a build with Hy4-Flash GGUF support enabled.")
NO_SUPPORTED_GPU = ("Hy4.1-Flash (GGUF) requires a supported GPU (NVIDIA CUDA, AMD HIP, Apple Metal, or Intel SYCL), and this computer "
                    "has no usable GPU{found}. Pick another model, or use a supported GPU.")
NO_NVIDIA_GPU = NO_SUPPORTED_GPU


def engine_variant(exe) -> str:
    """"cuda12" / "cuda13" / "" for the engine program of an installed engine package (its manifest's variant, else the CUDA version in its build id);
    "" for anything else (a source build has no manifest)."""
    try:
        from strata_control import engine_component as ec
        item = ec.read_manifest(Path(exe).parent)
        text = (item.variant or item.build_id or "").lower()
        return "cuda12" if "cuda12" in text else "cuda13" if "cuda13" in text else ""
    except Exception:                                    # noqa: BLE001 - no manifest, no variant
        return ""


def gguf_refusal(exe) -> str | None:
    """Why this engine program cannot run a Hy4-Flash GGUF, or None when it carries the Hy4 GGUF engine.
    Both CUDA 12 and CUDA 13 release engines build with -DSTRATA_BUILD_HY4_FLASH=ON, so any engine build
    missing the capability marker gets the standard update/rebuild message."""
    if "gguf" in runtime_capabilities(str(exe)):
        return None
    return NO_GGUF_ENGINE.format(exe=exe)


def cuda12_without_gguf() -> bool:
    """CUDA 12 release engines now build Hy4-Flash GGUF (-DSTRATA_BUILD_HY4_FLASH=ON), so CUDA 12 is no longer refused."""
    return False


def require_gguf_engine(s, src) -> None:
    """Refuse an engine build that does not carry the Hy4-Flash GGUF engine (the plan would otherwise promise a launch the engine cannot do).
    No engine found: nothing is said here, the usual "needs a local engine build" text follows when one is wanted."""
    exe = find_engine(s, src or Path(__file__).resolve().parents[1])
    why = gguf_refusal(exe) if exe is not None else None
    if why:
        raise ValueError(why)


def mtp_model_layout(path: str) -> tuple[bool, int]:
    """Return draft compatibility and the expert count recorded in this GGUF.
    Supports both Q8_0 (8) and BF16 (30) blk.42 MTP layouts (AngelSlim Hy4.1 GGUFs store blk.42 in BF16)."""
    from tools.gguf_reader import GGUFFile
    model = GGUFFile(model_file(path))
    meta = model.metadata
    prefix = f"blk.{int(meta.get('hy_v4_flash.block_count', 0))-1}."
    types = {t.name: t.type_id for t in model.tensors}
    supported = (meta.get("hy_v4_flash.nextn_predict_layers") == 1
            and meta.get("hy_v4_flash.attention.indexer.kpool") == 4
            and meta.get("hy_v4_flash.expert_used_count") == 16
            and types.get("token_embd.weight") in (8, 30)
            and types.get(prefix + "ffn_gate_exps.weight") in (8, 30))
    return supported, int(meta.get("hy_v4_flash.expert_count", 0))


def is_48g_4090(card: dict) -> bool:
    return (card.get("vendor") == "nvidia" and re.search(r"\bRTX 4090\b", card.get("name", ""), re.I) is not None
            and 45 <= float(card.get("vram_gb") or 0) <= 50)


#: Cards on which the working peak was measured above what trunk_reserve_gib() plus the prefill-chunk extra predicts, as
#: (name pattern, GiB to add).  NVIDIA A40 (GA102, sm_86, 45 GiB), engine built for sm_86, CUDA 12.8, int8 KV: the peak GPU
#: memory of a 4K or 16K prompt was pool + 13.52 GiB (chunk 1024, context 20000), pool + 12.48 (chunk 512) and pool + 15.74
#: (chunk 2048), against 12.9 / 11.9 / 15.1 from the formula (the card's 0.62 GiB driver share already taken off): the plan's
#: 32.85 GiB pool ended in "rope_norm: out of memory" at the 4K prompt, 30 GiB and below ran 4K and 16K.  The context and KV
#: terms of the formula matched the measurements (+0.52 GiB from 4.2K to 20K positions, +0.35 for fp16).  1.75 GiB leaves
#: 0.4 to 0.7 GiB of slack at those three chunk sizes.  The RTX A6000 is the same chip and the same kernels; it is listed on
#: that ground, not measured.
MEASURED_EXTRA_RESERVE_GIB = ((r"\bA40\b", 1.75), (r"\bRTX A6000\b", 1.75))


def measured_extra_reserve_gib(card: dict | None) -> float:
    name = (card or {}).get("name", "") or ""
    for pattern, extra in MEASURED_EXTRA_RESERVE_GIB:
        if re.search(pattern, name, re.I):
            return extra
    return 0.0


def wide_reserve_gib(s, vram: float) -> float:
    """Extra room for the prefill chunk the plan (or the person) chose."""
    chunk = str(s.extra.get("STRATA_HY4_FLASH_PREFILL_CHUNK", preferred_prefill_chunk(vram)))
    if chunk.isdecimal() and int(chunk) >= 2048:
        return PREFILL_2048_EXTRA_GIB
    if (chunk.isdecimal() and int(chunk) >= 1024) or chunk == "auto":
        return PREFILL_1024_EXTRA_GIB
    return 0.0


def fit_default_context(s, card, vram: float | None, pictures: bool, *, vision_mode: str = "gpu", backend: str | None = None) -> int:
    """The start context when none was named: DEFAULT_CONTEXT (128K) when the card holds its SWA ring KV cache and still leaves the expert pool
    at least MIN_EXPERT_VRAM_GIB, else the largest of DEFAULT_FIT_CONTEXT_STEPS that does. Vision in CPU mode consumes 0 VRAM."""
    if vram is None:
        return DEFAULT_CONTEXT
    # Only NVIDIA CUDA uses the launcher's prefill-chunk reserve heuristic (A3: AMD/Intel engines size their own workspaces).
    wide = wide_reserve_gib(s, vram) if backend in (None, "cuda") else 0.0
    vis_vram = 2.0 if (pictures and vision_mode == "gpu") else 0.0
    build = detect_build(s)
    for ctx in DEFAULT_FIT_CONTEXT_STEPS:
        s.context = ctx
        reserve = (trunk_reserve_gib(ctx, s.kv, build=build, vram_gib=vram, backend=backend) + vis_vram + measured_extra_reserve_gib(card) + wide + dfly_reserve_gib(s))
        if vram - reserve >= MIN_EXPERT_VRAM_GIB:
            return ctx
    return DEFAULT_FIT_CONTEXT_STEPS[-1]


def prefill_loan_profile(s, card, available: float):
    """Return (chunk, minimum pool, reserve credit) for discrete NVIDIA GPUs with layer-major prompt loan.
    Matches the CUDA engine's default (`STRATA_HY4_FLASH_PREFILL_BORROW=0`, F4): disabled unless explicitly opted in,
    and always disabled on unified memory (UMA) or split/exclusive GPU storage (`--resident-experts`)."""
    if (not card or card.get("vendor") != "nvidia" or card.get("uma") or s.resident_experts
            or str(s.extra.get("STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR", "1")) != "1"
            or str(s.extra.get("STRATA_HY4_FLASH_PREFILL_BORROW", "0")) != "1"):
        return None
    # Smaller cards need room for the largest layer plus the chosen chunk inside
    # the loan. At 16 GiB (no draft) 832 MiB of the legacy reserve is reusable.
    if 15 <= available <= 16.5 and s.mtp == "off":
        profile = (1024, 4.9, 0.8125)
    elif 22 <= available <= 24.5:
        profile = (2048, 7.4, 0.0)
    elif 30 <= available <= 32.5:
        profile = (2048, 7.4, 0.0)
    elif available >= 47:
        profile = (4096, 13.0, 0.0)
    else:
        return None
    requested = s.extra.get("STRATA_HY4_FLASH_PREFILL_CHUNK", profile[0])
    return profile if str(requested) == str(profile[0]) else None


def apply_runtime_defaults(cfg: dict, s, computer) -> None:
    """Apply minimal compatibility defaults after launch overrides; explicit settings always win.

    All per-architecture performance defaults (prefill chunk/superchunk, pipeline, CPU workers/split,
    pinned mmap, async MoE, GPU sampler, verify windows, auto Q8 KV) live in the C++ engines as the
    single source of truth. Only legacy built-in MTP42 graph toggles (still opt-in in CUDA serve.cpp /
    mtp.cu) are set here, strictly on CUDA when `--mtp` is enabled.
    """
    env = cfg.setdefault("env", {})
    previous = cfg.pop("hy4_flash_runtime_defaults", {})
    for key, value in previous.items():
        if key not in s.extra and env.get(key) == value:
            env.pop(key, None)
    selected = s.gpus or [0]
    card = next((c for c in computer.usable_gpus if len(selected) in (1, 2)
                 and int(c.get("index", -1)) == selected[0] and c.get("vendor") == "nvidia"), None)
    caps = (runtime_capabilities(cfg.get("exe", ""))
            if card is not None and len(selected) in (1, 2) and cfg.get("backend") == "cuda" else set())
    auto: dict[str, str] = {}

    def on(key: str, fallback: str = "0") -> bool:
        return str(env.get(key, fallback)) not in ("0", "", "None")

    mtp = s.mtp == "on"
    mtp_shape_ok = bool(mtp and "draft" in caps and s.model_path and mtp_model_layout(s.model_path)[0])
    if mtp_shape_ok:
        for key, enabled in (
            ("STRATA_HY4_FLASH_MTP_GRAPH", not on("STRATA_DF_PDL")),
            ("STRATA_HY4_FLASH_MTP_CACHE_ONLY", True),
        ):
            if key not in s.extra and key not in env and enabled:
                env[key] = auto[key] = "1"
    cfg["hy4_flash_runtime_defaults"] = auto


def _card_reported_free_vram_gib(card: dict) -> float | None:
    for key in ("free_vram_gb", "vram_free_gb"):
        val = card.get(key)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f) and f >= 0.0:
                    return f
            except (TypeError, ValueError):
                pass
    val_mib = card.get("vram_free_mib")
    if val_mib is not None:
        try:
            f = float(val_mib)
            if math.isfinite(f) and f >= 0.0:
                return f / 1024.0
        except (TypeError, ValueError):
            pass
    return None


def _drm_free_vram_gib(vendor_hex: str, index: int, *, sysfs_drm: Path | None = None) -> float | None:
    """Read free discrete VRAM (GiB) from Linux DRM sysfs (`mem_info_vram_total - mem_info_vram_used`)
    for Intel (`0x8086`, I16) or AMD (`0x1002`) without spawning a subprocess."""
    root = sysfs_drm if sysfs_drm is not None else Path("/sys/class/drm")
    if sysfs_drm is None and not sys.platform.startswith("linux"):
        return None
    try:
        entries = sorted(
            (p for p in root.iterdir() if re.fullmatch(r"card\d+", p.name)),
            key=lambda p: int(p.name[4:]),
        )
    except OSError:
        return None
    matches: list[float] = []
    for entry in entries:
        dev = entry / "device"
        try:
            if (dev / "vendor").read_text(encoding="utf-8").strip().lower() != vendor_hex:
                continue
            tot = int((dev / "mem_info_vram_total").read_text(encoding="utf-8").strip())
            used = int((dev / "mem_info_vram_used").read_text(encoding="utf-8").strip())
            if tot > 0:
                matches.append(max(0.0, float(tot - used)) / float(1 << 30))
        except (OSError, ValueError):
            continue
    if 0 <= index < len(matches):
        return matches[index]
    return matches[0] if len(matches) == 1 else None


def _intel_free_vram_gib(card: dict, *, sysfs_drm: Path | None = None) -> float | None:
    """Probe live free VRAM (GiB) on Intel Arc GPUs (I16): card field -> Linux DRM sysfs -> optional `xpu-smi`."""
    reported = _card_reported_free_vram_gib(card)
    if reported is not None:
        return reported
    idx = int(card.get("index") or 0)
    drm_free = _drm_free_vram_gib("0x8086", idx, sysfs_drm=sysfs_drm)
    if drm_free is not None:
        return drm_free
    if not card.get("driver"):
        return None
    import json as _json
    import shutil as _shutil
    if not _shutil.which("xpu-smi"):
        return None
    try:
        raw = subprocess.check_output(
            ["xpu-smi", "stats", "-d", str(idx), "-j"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        )
        data = _json.loads(raw)
        cap_gib = float(card.get("vram_gb") or 0)
        for item in (data.get("device_level") or []):
            if str(item.get("metrics_type") or "").upper() in ("XPUM_STATS_MEMORY_USED", "MEMORY_USED"):
                val = item.get("value")
                if val is not None and cap_gib > 0:
                    used_gib = float(val) / 1024.0
                    return max(0.0, cap_gib - used_gib)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None
    return None


def available_vram_gib(card: dict) -> float:
    # The catalog rounds the physical capacity to 0.1 GiB. NVML / DRM / xpu-smi free memory
    # already excludes the driver reservation included in the 4090 fit.
    capacity = float(card.get("vram_gb") or 0)
    if card.get("uma"):
        # A7: On UMA (e.g. Strix Halo with a small Windows BIOS carveout), use unified_gb when larger than carveout.
        unified_gb = float(card.get("unified_gb") or 0)
        eff_cap = max(capacity, unified_gb * 0.75) if unified_gb > 0 else capacity
        return max(0.0, eff_cap - 0.62)
    available = max(0.0, capacity - 0.62)
    own_strata_gb = 0.0
    try:
        raw_own = card.get("own_strata_vram_gb")
        if raw_own is not None and not isinstance(raw_own, bool):
            own_strata_gb = max(0.0, float(raw_own))
    except (TypeError, ValueError):
        own_strata_gb = 0.0
    vendor = str(card.get("vendor") or "").strip().lower()
    if vendor == "intel":
        measured_free = _intel_free_vram_gib(card)
        return min(available, measured_free + own_strata_gb) if measured_free is not None else available
    if vendor == "amd":
        reported = _card_reported_free_vram_gib(card)
        if reported is not None:
            return min(available, reported + own_strata_gb)
        drm_free = _drm_free_vram_gib("0x1002", int(card.get("index") or 0))
        return min(available, drm_free + own_strata_gb) if drm_free is not None else available
    if not card.get("driver"):
        return available
    try:
        measured = subprocess.check_output(
            ["nvidia-smi", "-i", str(card["index"]), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=3)
        return min(available, int(measured.strip()) / 1024 + own_strata_gb)
    except (OSError, ValueError, subprocess.SubprocessError):
        return available


def vision_shard(s) -> Path:
    configured = (
        s.extra.get("STRATA_HY4_FLASH_VISION_SHARD")
        or os.environ.get("STRATA_HY4_FLASH_VISION_SHARD")
        or getattr(s, "_base_vision_shard", None)
    )
    if configured:
        path = Path(configured).expanduser().absolute()
    elif s.model_path:
        folder = model_file(s.model_path).parent
        ggufs = sorted(p for p in folder.glob("mmproj*.gguf") if p.is_file())
        if not ggufs:
            raise ValueError(f"Missing hy4-flash mmproj GGUF in {folder}. Set STRATA_HY4_FLASH_VISION_SHARD to its path.")
        if len(ggufs) > 1:
            from strata_control import hy4_gguf
            preferred = [p for p in ggufs if p.name.lower() == hy4_gguf.VISION_FILE.lower()]
            if len(preferred) == 1:
                path = preferred[0]
            else:
                raise ValueError("Multiple mmproj GGUFs found; select one with STRATA_HY4_FLASH_VISION_SHARD.")
        else:
            path = ggufs[0]
    else:
        raise ValueError("hy4-flash pictures require the model and its vision shard.")
    if path.suffix.lower() != ".gguf":
        raise ValueError(f"hy4-flash pictures require a mmproj GGUF file: {path}")
    if not path.is_file():
        raise ValueError(f"Missing hy4-flash mmproj GGUF: {path}")
    return path


def dfly_companion_file(s) -> Path | None:
    """Auto-discover companion Q8 DFly drafter (`dfly-Hy4.1-flash-Q8_0.gguf`, `Hy4.1-flash-DFly2.1-Q8_0.gguf`,
    `dfly-Q8_0.gguf`) beside the model shard when present on disk (never auto-selects BF16 drafters)."""
    from strata_control import hy4_gguf
    if not s.model_path:
        return None
    try:
        model = Path(model_file(s.model_path))
    except (ValueError, TypeError, OSError):
        return None
    build = detect_build(s)
    prefer = hy4_gguf.dfly_file_of(build) if build else None
    return hy4_gguf.find_local_dfly(model.parent, exclude=model, prefer=prefer)


def engram_companion_file(s) -> Path | None:
    """Resolve an explicit `--engram <path>` OR auto-discover a sibling Engram GGUF (such as `ngram.gguf` in BF16)
    beside a single-file Hy4.1-Flash GGUF trunk (e.g. GSQ-RCO `2.25.gguf` / `2.75.gguf` / `3.0.gguf` / `3.5.gguf`).

    - Accepts valid `BF16`, `IQ4_NL`, `Q8_0`, `F16`, and Hy4.1 `F8_E4M3` Engram GGUFs without requiring them to
      match AngelSlim's FP8 Shard-2 SHA-256.
    - Strictly rejects legacy Hy4.0 FP8 Shard-2 SHAs (`ecd6a0ecd7f258...` / `e0d56c25696e2f...`).
    - Numbered 2-shard AngelSlim/Xylolabs pairs (`*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`) return None
      unless an explicit `--engram` was configured (the engines already open sibling shard 2 automatically).
    """
    from strata_control import hy4_gguf
    from strata_control.models import SHARD

    explicit = getattr(s, "engram_path", None) or (getattr(s, "extra", None) or {}).get("--engram")
    if explicit:
        path = Path(str(explicit)).expanduser().absolute()
        if not path.is_file():
            raise ValueError(f"Missing hy4-flash Engram GGUF: {path}")
        hy4_gguf.verify_engram_gguf(path)
        return path
    if not getattr(s, "model_path", None):
        return None
    try:
        model = Path(model_file(s.model_path))
    except (ValueError, TypeError, OSError):
        return None
    m = SHARD.fullmatch(model.name)
    if m and int(m.group(3)) >= 2:
        sib2 = model.with_name(f"{m.group(1)}-00002-of-{int(m.group(3)):05d}.gguf")
        if sib2.is_file():
            return None
    return hy4_gguf.find_local_engram(model.parent, model_path=model, verify=True, raise_on_hy40=True)


def resolve_vision_mode(s, card: dict | None) -> str:
    """Standing Strata Vision invariant: CPU (0 VRAM) default on discrete GPUs < 22 GB, GPU on >= 22 GB / UMA,
    with explicit `--vision-mode cpu|gpu` (or `--vision cpu|gpu`) override."""
    from strata_control import hy4_gguf
    explicit = s.extra.get("--vision-mode")
    if isinstance(explicit, str) and explicit.lower() in ("cpu", "gpu"):
        return explicit.lower()
    if s.vision in ("cpu", "gpu"):
        return s.vision
    unified = bool((card or {}).get("uma") or (card or {}).get("unified_gb") or (card or {}).get("vendor") == "apple")
    vram = float((card or {}).get("vram_gb") or 0) if card else None
    return hy4_gguf.default_vision_mode(vram, unified=unified)


def defaults(s, computer, src: Path | None = None):
    """Resolve supported choices across all 4 GPU vendors (CUDA, HIP, Metal, SYCL) before a plan or start.
    Baseline default is parallel=1 (C1) on all hardware for maximum C1 speed, hot VRAM experts, decode graphs, and DFly2.1;
    users may explicitly request higher concurrency with --parallel N (1..16)."""
    if s.parallel is not None and (not isinstance(s.parallel, int) or isinstance(s.parallel, bool) or not 1 <= s.parallel <= MAX_PARALLEL):
        raise ValueError(f"hy4-flash --parallel must be an integer between 1 and {MAX_PARALLEL} (default: 1).")
    require_gguf_engine(s, src)
    pictures = s.vision in ("on", "gpu", "cpu")
    if s.vision not in (None, "off", "on", "gpu", "cpu"):
        raise ValueError("hy4-flash pictures accept --vision on, off, cpu, or gpu.")
    if pictures:
        exe = find_engine(s, src or Path(__file__).resolve().parents[1])
        caps = runtime_capabilities(str(exe)) if exe else set()
        if "vision" not in caps:
            raise ValueError("hy4-flash pictures require an engine built with mmproj GGUF vision support.")
        vision_shard(s)
    # Auto-discover / validate separate Engram GGUF (e.g. GSQ-RCO `ngram.gguf` in BF16 beside a single-file trunk)
    found_engram = engram_companion_file(s)
    if found_engram is not None:
        s.engram_path = str(found_engram)
    # Auto-attach companion Q8 DFly drafter (`Hy4.1-flash-DFly2.1-Q8_0.gguf`, `dfly-Q8_0.gguf`) when present (never auto-selects `dfly-BF16.gguf`)
    if not s.dfly_model and s.mtp != "on" and s.drafting in (None, "auto", "dfly2.1"):
        found_dfly = dfly_companion_file(s)
        if found_dfly is not None:
            exe = find_engine(s, src or Path(__file__).resolve().parents[1])
            draft_caps = runtime_capabilities(str(exe)) if exe else set()
            if not exe or "dfly" in draft_caps or "dfly21" in draft_caps:
                s.dfly_model = str(found_dfly)
    dfly_is_v21 = False
    if s.dfly_model:
        if s.mtp == "on" or s.drafting not in (None, "auto", "dfly", "dfly2.1"):
            raise ValueError("--dfly-model selects the external drafter; remove the conflicting drafting choice")
        exe = find_engine(s, src or Path(__file__).resolve().parents[1])
        draft_caps = runtime_capabilities(str(exe)) if exe else set()
        if exe and "dfly" not in draft_caps and "dfly21" not in draft_caps:
            raise ValueError("--dfly-model requires an engine built with hy4-flash DFly and Q8_0 KV support")
        from strata_control import hy4_gguf
        path = Path(s.dfly_model).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Missing hy4-flash Dfly GGUF: {path}")
        dfly_info = hy4_gguf.inspect_dfly_gguf(path)
        if dfly_info is None:
            raise ValueError("--dfly-model needs a hy_v4_next_dfly / DFly2.1 GGUF (Q8_0 or BF16 matrices)")
        s.dfly_model = str(path)
        is_dfly21 = bool(dfly_info["is_dfly21"])
        dfly_is_v21 = is_dfly21
        cap_max_k = 7 if (is_dfly21 or "dfly21" in draft_caps) else 5
        max_k = min(int(dfly_info["max_drafts"]), cap_max_k) if dfly_info.get("block_size") is not None else cap_max_k
        # C4 (Rule 2.4): For DFly2.1 leave draft_tokens=None when unset so C++'s hardware-aware K auto-tuner
        # (e.g. K=3 offload vs K=7 resident) stands; legacy DFly2.0 keeps its K=3 default.
        if s.draft_tokens is None and not is_dfly21:
            s.draft_tokens = min(3, max_k)
        if s.draft_tokens is not None and not 1 <= s.draft_tokens <= max_k:
            raise ValueError(f"hy4-flash Dfly --draft-tokens must be 1..{max_k}")
        if not is_dfly21 and s.draft_tokens is not None and s.draft_tokens > 3 and "dfly5" not in draft_caps and "dfly21" not in draft_caps:
            raise ValueError("Rebuild the hy4-flash Dfly engine to use more than 3 draft tokens")
    elif s.drafting in ("dfly", "dfly2.1"):
        raise ValueError("--drafting dfly requires --dfly-model GGUF (or Hy4.1-flash-DFly2.1-Q8_0.gguf beside the model)")
    elif s.drafting not in (None, "off", "mtp", "auto"):
        raise ValueError("hy4-flash supports DFly2.1 or its built-in MTP drafter; DFlash2 is not supported.")
    if s.mtp == "off" and s.drafting == "mtp" or s.mtp == "on" and s.drafting == "off":
        raise ValueError("Conflicting hy4-flash MTP and drafting choices")
    mtp = s.mtp == "on" or s.drafting == "mtp"
    if s.draft_tokens is not None and not 1 <= s.draft_tokens <= 7:
        raise ValueError("hy4-flash --draft-tokens must be 1..7")
    if s.kv not in (None, *KV_FORMATS):
        raise ValueError("hy4-flash keeps its latent KV cache as int8 (Q8_0) or fp16; use --kv int8 or --kv fp16.")
    # #12341: Accept `--gpu-roles` cleanly by converting Main-first roles (`main` + optional `helper`) into
    # `s.gpus = [main, helper]`, and treat default `--split-engine auto` as a harmless no-op (only explicit
    # `--split-engine on` or non-skip `--tune` is rejected).
    if s.gpu_roles:
        main_ids = [int(k) for k, r in s.gpu_roles.items() if str(r).lower() == "main"]
        helper_ids = [int(k) for k, r in s.gpu_roles.items() if str(r).lower() == "helper"]
        if len(main_ids) != 1 or len(helper_ids) > 1:
            raise ValueError("hy4-flash --gpu-roles requires one main GPU and at most one helper GPU (e.g. 0=main,1=helper).")
        s.gpus = main_ids + helper_ids
        s.gpu_roles = None
    if s.tune != "skip" or s.split_engine not in (None, "auto", "off"):
        raise ValueError("hy4-flash does not use the Qwen tuner or split-engine; use --gpu N (or --gpu N,M) --tune skip --split-engine off.")
    if s.gpus and len(s.gpus) > 2:
        raise ValueError("hy4-flash supports one GPU or two NVIDIA/AMD GPUs (primary + peer); specify --gpu N or --gpu N,M.")
    if s.gpus and len(set(s.gpus)) != len(s.gpus):
        raise ValueError("hy4-flash --gpu indices must be distinct.")
    if "--expert-host" in s.extra:
        raise ValueError("The saved hy4-flash expert-host budget has been retired. Choose --resident-experts "
                         "for split GPU/RAM storage or --no-resident-experts for a full host copy.")
    if "STRATA_HY4_FLASH_EXPERT_HOST_GIB" in s.extra or "STRATA_HY4_FLASH_EXPERT_HOST_GIB" in os.environ:
        raise ValueError("Remove STRATA_HY4_FLASH_EXPERT_HOST_GIB and select the hy4-flash storage mode with --resident-experts.")
    advanced = {"--temp", "--top-k", "--top-p", "--repeat-penalty", "--repeat-last", "--seed", "--greedy",
                "--conversation-cache-mib", "--conversation-cache-slots", "--vision-mode", "--draft-window",
                "--kv-resident", "--engram", "--pool-workers", "--no-resident-experts",
                "--session-cache-dir", "--session-cache-max-gib", "--session-cache-slots"}
    hip_extra_allowed = {"--temperature", "--conversation-cache-gib", "--conversation-cache-dir"}
    for flag in s.extra:
        if flag.startswith("--") and flag not in advanced and flag not in hip_extra_allowed:
            raise ValueError(f"hy4-flash launch does not support --set {flag}; use its named launch options or hy4-flash environment settings.")
    if "--pool-workers" in s.extra:
        raw_pw = str(s.extra["--pool-workers"]).strip()
        try:
            pw_val = int(raw_pw)
        except ValueError as exc:
            raise ValueError(f"hy4-flash --set --pool-workers expects a positive integer, got {raw_pw!r}") from exc
        if pw_val <= 0:
            raise ValueError("--pool-workers must be a positive integer.")
    if s.resident_experts and _no_resident_experts_requested(s):
        raise ValueError("Conflicting --resident-experts and --no-resident-experts choices.")
    if "--session-cache-max-gib" in s.extra:
        raw_gib = str(s.extra["--session-cache-max-gib"]).strip()
        try:
            gval = float(raw_gib)
        except ValueError as exc:
            raise ValueError(f"hy4-flash --set --session-cache-max-gib expects a number, got {raw_gib!r}") from exc
        if not math.isfinite(gval) or gval < 0.0:
            raise ValueError("--session-cache-max-gib must be a finite, non-negative GiB budget.")
    if "--session-cache-slots" in s.extra:
        raw_slots = str(s.extra["--session-cache-slots"]).strip()
        try:
            sval = int(raw_slots)
        except ValueError as exc:
            raise ValueError(f"hy4-flash --set --session-cache-slots expects an integer, got {raw_slots!r}") from exc
        if sval < 0:
            raise ValueError("--session-cache-slots must be a non-negative integer.")
    preferred_vendor = getattr(computer, "engine_vendor", None)
    all_cards = [g for g in computer.usable_gpus if g.get("vendor") in SUPPORTED_VENDORS]
    cards = [g for g in all_cards if g.get("vendor") == preferred_vendor] if preferred_vendor in SUPPORTED_VENDORS else all_cards
    if not cards:
        cards = all_cards
    if (not cards or all(g.get("vendor") == "apple" for g in cards)) and sys.platform == "darwin":
        for flag in list(s.extra):
            if flag in hip_extra_allowed:
                raise ValueError(f"hy4-flash launch does not support --set {flag}; use its named launch options or hy4-flash environment settings.")
        _metal_defaults(s, src)
        return
    if not cards:
        others = [str(g.get("name") or g.get("vendor") or "GPU") for g in computer.usable_gpus]
        raise ValueError(NO_SUPPORTED_GPU.format(found=" (found: " + ", ".join(others) + ")" if others else ""))
    if not s.gpus:
        s.gpus = [int(cards[0].get("index", 0))]
    card = next((g for g in cards if int(g.get("index", 0)) == s.gpus[0]), None)
    if card is None:
        raise ValueError(f"hy4-flash GPU {s.gpus[0]} is not an available GPU.")
    if len(s.gpus) == 2:
        peer_card = next((g for g in cards if int(g.get("index", 0)) == s.gpus[1]), None)
        if peer_card is None:
            raise ValueError(f"hy4-flash peer GPU {s.gpus[1]} is not an available GPU.")
        # A14: AMD HIP supports dual-GPU expert split (`HY4_HIP_PEERS=1`, `--gpus 0,1`), while dual Intel Arc stays refused (I4).
        if not ((card.get("vendor") == "nvidia" and peer_card.get("vendor") == "nvidia")
                or (card.get("vendor") == "amd" and peer_card.get("vendor") == "amd")):
            raise ValueError("hy4-flash dual-GPU peer mode requires two NVIDIA CUDA or two AMD HIP GPUs.")
    if card.get("vendor") == "apple":
        for flag in list(s.extra):
            if flag in hip_extra_allowed:
                raise ValueError(f"hy4-flash launch does not support --set {flag}; use its named launch options or hy4-flash environment settings.")
        _metal_defaults(s, src)
        return
    # Guard/translate backend-specific --set CLI flags so AMD HIP & Intel SYCL never crash with ERR unknown flag (#95 P1-7).
    exe_probe = find_engine(s, src or Path(__file__).resolve().parents[1])
    exe_caps = runtime_capabilities(str(exe_probe)) if exe_probe else set()
    target_backend = VENDOR_TO_BACKEND.get(str(card.get("vendor") or "").lower(), "cuda")
    if "sycl" in exe_caps or (exe_probe is not None and "sycl" in Path(exe_probe).name.lower()):
        target_backend = "sycl"
    elif "hip" in exe_caps and target_backend == "cuda":
        target_backend = "hip"
    if target_backend == "hip":
        if "--temp" in s.extra:
            val = s.extra.pop("--temp")
            s.extra.setdefault("--temperature", val)
        if "--conversation-cache-mib" in s.extra:
            raw_mib = s.extra.pop("--conversation-cache-mib")
            try:
                gib = max(0.0, float(str(raw_mib).strip())) / 1024.0
            except ValueError as exc:
                raise ValueError(f"hy4-flash --set --conversation-cache-mib expects a number, got {raw_mib!r}") from exc
            s.extra.setdefault("--conversation-cache-gib", f"{gib:g}")
        if "--session-cache-max-gib" in s.extra:
            raw_sgib = s.extra.pop("--session-cache-max-gib")
            s.extra.setdefault("--conversation-cache-gib", str(raw_sgib).strip())
        hip_unsupported = {"--repeat-penalty", "--repeat-last", "--greedy", "--conversation-cache-slots"}
        for flag in s.extra:
            if flag in hip_unsupported:
                raise ValueError(f"hy4-flash on AMD HIP does not support --set {flag}; set sampling options per request or in Chat settings.")
    elif target_backend == "sycl":
        sycl_unsupported = {"--temp", "--temperature", "--top-k", "--top-p", "--repeat-penalty", "--repeat-last",
                            "--seed", "--greedy", "--conversation-cache-mib", "--conversation-cache-gib", "--conversation-cache-slots"}
        for flag in s.extra:
            if flag in sycl_unsupported:
                raise ValueError(f"hy4-flash on Intel SYCL does not support --set {flag}; set sampling options per request or in Chat settings.")
    else:
        for flag in s.extra:
            if flag in hip_extra_allowed:
                raise ValueError(f"hy4-flash launch does not support --set {flag}; use its named launch options or hy4-flash environment settings.")
    vmode = resolve_vision_mode(s, card)
    if pictures and "--vision-mode" not in s.extra:
        s.extra["--vision-mode"] = vmode
    vis_vram = 2.0 if (pictures and vmode == "gpu") else 0.0
    s.kv = kv_format(s, src)
    explicit_expert_vram = s.expert_vram is not None and not getattr(s, "_expert_vram_auto", False)
    if getattr(s, "_expert_vram_auto", False):
        s.expert_vram = None
    explicit_kv_resident = (
        (getattr(s, "kv_resident", None) is not None and not getattr(s, "_kv_resident_auto", False))
        or "--kv-resident" in s.extra
    )
    if getattr(s, "_kv_resident_auto", False):
        s.kv_resident = None
    vram = available_vram_gib(card) if (not explicit_expert_vram or s.mtp is None) else None
    if vram is not None and card.get("uma") and vram <= 0.0 and getattr(computer, "ram_gb", None):
        # A7: Strix Halo / UMA cards without reported vram_gb/unified_gb size from host unified RAM.
        vram = max(0.0, float(computer.ram_gb) * 0.75 - 0.62)
    if not s.context:
        s.context = fit_default_context(s, card, vram, pictures, vision_mode=vmode, backend=target_backend)
    draft_reserve = draft_workspace_gib(s.context, s.kv)
    build = detect_build(s)
    reserve = trunk_reserve_gib(s.context, s.kv, build=build, vram_gib=vram, backend=target_backend) + vis_vram + measured_extra_reserve_gib(card)
    wide_reserve = 0.0
    if vram is not None and target_backend == "cuda":
        wide_reserve = wide_reserve_gib(s, vram)
        reserve += wide_reserve
    auto_mtp = not s.dfly_model and s.mtp is None and s.drafting in (None, "auto")
    resolve_layout = auto_mtp or (mtp and s.draft_tokens is None)
    supported, expert_count = mtp_model_layout(s.model_path) if s.model_path and resolve_layout else (False, 0)
    reap25 = supported and expert_count == 384
    if auto_mtp and supported:
        # Compare expected decode cost with vs without GPU-resident MTP so tight cards do not lose speed
        # by starving their hot expert pool to hold the ~3.7 GiB draft layer.
        mtp_gib = mtp_weight_bytes(model_file(s.model_path)) / 2**30
        if explicit_expert_vram:
            mtp = (not mtp_host_experts(s) and vram - reserve - draft_reserve - mtp_gib >= s.expert_vram)
        else:
            pool_no_mtp = vram - reserve - dfly_reserve_gib(s)
            pool_with_mtp = pool_no_mtp - draft_reserve - mtp_gib
            mtp = (not mtp_host_experts(s) and
                   mtp_worth_enabling(pool_no_mtp, pool_with_mtp, build=build, expert_count=expert_count))
    s.parallel = int(s.parallel) if s.parallel is not None else DEFAULT_PARALLEL
    kv_res = resolve_kv_resident(s, vram, unified=bool(card.get("uma") or card.get("unified_gb")),
                                 backend=target_backend)
    if kv_res is not None:
        s.kv_resident = kv_res
        s._kv_resident_auto = not explicit_kv_resident
    else:
        s._kv_resident_auto = False
    s.vision, s.mtp, s.drafting, s.split_engine = (vmode if (pictures and s.vision in ("cpu", "gpu")) else ("on" if pictures else "off")), "on" if mtp else "off", "mtp" if mtp else "off", "off"
    if s.dfly_model:
        s.drafting = "dfly2.1" if dfly_is_v21 else "dfly"
    ada_draft = mtp and is_48g_4090(card) and supported
    if mtp and s.draft_tokens is None:
        cpu_window = (int(s.extra.get("STRATA_HY4_FLASH_CPU_MISS_MAX", "16") or 0) > 0
                      and str(s.extra.get("STRATA_HY4_FLASH_WINDOW", "1")) != "0")
        s.draft_tokens = 1 if reap25 or (ada_draft and not cpu_window) else 3
    if not explicit_expert_vram:
        # Compute accurate launcher estimate (for UI/doctor/plan display); Wave 1.1 omits `--expert-vram`
        # in `config()` when `_expert_vram_auto` is True so each C++ engine plans from real live VRAM.
        if mtp:
            reserve += draft_reserve
            host_key = "STRATA_HY4_FLASH_MTP_HOST_EXPERTS"
            if (host_key not in s.extra and host_key not in os.environ and
                    vram - reserve - mtp_weight_bytes(model_file(s.model_path)) / 2**30 < MIN_EXPERT_VRAM_GIB):
                # A 12 GiB card cannot also hold the draft experts: map them from host memory.
                s.extra[host_key] = "1"
            reserve += mtp_weight_bytes(model_file(s.model_path), host_experts=mtp_host_experts(s)) / 2**30
        need = reserve + dfly_reserve_gib(s)
        pool = vram - need
        profile = prefill_loan_profile(s, card, vram)
        if profile and pool + wide_reserve + profile[2] >= profile[1]:
            exe = find_engine(s, src or Path(__file__).resolve().parents[1])
            if exe is not None and "window_borrow" in runtime_capabilities(str(exe)):
                pool += wide_reserve + profile[2]
        if pool < 0 and not card.get("uma"):
            raise ValueError(_vram_fit_refusal(s, card, vram, need, vis_vram, wide_reserve, build, backend=target_backend))
        s.expert_vram = round(max(0.0, pool), 2)
        s._expert_vram_auto = True
    else:
        s._expert_vram_auto = False
    if not math.isfinite(s.expert_vram) or s.expert_vram < 0:
        raise ValueError("--expert-vram must be a finite, non-negative GiB budget.")


def _metal_defaults(s, src: Path | None) -> None:
    """The Apple-silicon choices: 30x512 SWA ring KV lifts the old 33,792 cap to 128K-256K+; supports DFly2.1, Vision, and --engram."""
    if not getattr(s, "engram_path", None):
        found_engram = engram_companion_file(s)
        if found_engram is not None:
            s.engram_path = str(found_engram)
    pictures = s.vision in ("on", "gpu", "cpu")
    if pictures:
        exe = find_engine(s, src or Path(__file__).resolve().parents[1])
        if not exe or "vision" not in runtime_capabilities(str(exe)):
            raise ValueError("This Metal engine was built without the hy4-flash vision tower; use --vision off.")
        vision_shard(s)
        if "--vision-mode" not in s.extra:
            s.extra["--vision-mode"] = s.vision if s.vision in ("cpu", "gpu") else "gpu"
    s.context = s.context or DEFAULT_CONTEXT
    # Official Metal MLA benchmark: FP16 KV (1.70 GiB @ 128K with 30x512 SWA rings) is faster than Q8_0 KV on Metal;
    # default Metal to FP16 unless the user explicitly requested int8 / q8_0.
    forced_kv = str(s.extra.get("STRATA_HY4_FLASH_KV", "")).lower()
    if s.kv is None and forced_kv not in ("q8_0", "q8"):
        s.kv = "fp16"
    else:
        s.kv = kv_format(s, src)
    if s.kv not in ("fp16", "int8"):
        raise ValueError("The Metal hy4-flash engine keeps its latent KV cache as fp16 or int8; use --kv fp16 or --kv int8.")
    mtp = s.mtp == "on" or s.drafting == "mtp"
    s.parallel = int(s.parallel) if s.parallel is not None else DEFAULT_PARALLEL
    s.vision = (s.vision if s.vision in ("cpu", "gpu") else "on") if pictures else "off"
    if s.dfly_model:
        from strata_control import hy4_gguf
        info_d = hy4_gguf.inspect_dfly_gguf(s.dfly_model)
        is_v21_m = bool(info_d["is_dfly21"]) if info_d is not None else (
            "dfly2.1" in Path(s.dfly_model).name.lower() or "dfly21" in Path(s.dfly_model).name.lower()
        )
        s.mtp = "off"
        s.drafting = "dfly2.1" if is_v21_m else "dfly"
    else:
        s.mtp, s.drafting = ("on", "mtp") if mtp else ("off", "off")
    s.split_engine = "off"
    s.gpus = s.gpus or [0]
    s.expert_vram = 0.0


def _source_builds(src: Path) -> list[Path]:
    """The engine programs a source checkout may hold (the names carry .exe on Windows, and a Visual Studio build sits in Release/)."""
    # #12158: Prefer `strata-hy4-gguf` when both legacy SQ (`strata-hy4`) and GGUF-native (`strata-hy4-gguf`)
    # targets exist side-by-side in the same build tree or component directory.
    names = (
        ("strata-hy4-gguf.exe", "strata-hy4-gguf", "strata-hy4.exe", "strata-hy4",
         "strata-hy4-sycl.exe", "strata-hy4-sycl", "strata.exe", "strata")
        if os.name == "nt"
        else ("strata-hy4-gguf", "strata-hy4", "strata-hy4-sycl", "strata")
    )
    folders = (src.parent / "engine/build", src.parent / "build", src / "build", src / "build/Release",
               src.parent / "engine/build/Release", src / "build-4090", src / "build-local-h20")
    return [folder / name for folder in folders for name in names]


def gguf_sibling_of(exe: Path | str | None) -> Path | None:
    """#12158 / #12611: Given a `strata-hy4[.exe]` binary in a dual-target package/build, return the sibling
    `strata-hy4-gguf[.exe]` when it exists with GGUF support."""
    if not exe:
        return None
    p = Path(exe)
    if not p.is_file():
        return None
    sib_names = ("strata-hy4-gguf.exe", "strata-hy4-gguf") if os.name == "nt" else ("strata-hy4-gguf",)
    if p.name.lower() in sib_names:
        return None
    for name in sib_names:
        cand = p.with_name(name)
        if cand.is_file() and os.access(cand, os.X_OK) and "gguf" in runtime_capabilities(str(cand)):
            return cand.resolve()
    return None


def installed_engine() -> Path | None:
    """The installed Hy4.1-Flash engine program for this computer: prefers the dedicated `strata-hy4` shape engine
    component (`shape_engine.HY4_SHAPE`, picking its `strata-hy4-gguf` sibling in dual SQ+GGUF packages) when
    installed, falling back to `strata-engine` (`strata.exe`/`strata`) for local/unified builds. Never downloads."""
    try:
        from strata_control import shape_engine as se
        exe = se.find(se.HY4_SHAPE).exe
        if exe.is_file():
            sib = gguf_sibling_of(exe)
            return sib if sib is not None else exe
    except Exception:                                    # noqa: BLE001 - fall back to main engine component
        pass
    try:
        from strata_control import engine_component as ec
        exe = ec.resolve().exe
        return exe if exe.is_file() else None
    except Exception:                                    # noqa: BLE001 - no usable installed engine: the caller says what to do
        return None


def find_engine(s, src: Path) -> Path | None:
    """The engine program for a Hy4-Flash GGUF start: --engine-path or STRATA_BIN when given (only that one), else a source build, else the
    installed engine component. When several exist, the first one that carries the Hy4 GGUF engine wins; when none does, the first one found is
    returned so the caller can refuse it by name (require_gguf_engine)."""
    explicit = s.engine_path or os.environ.get("STRATA_BIN")
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = _source_builds(src)
    found = [path for path in candidates if path.is_file() and os.access(path, os.X_OK)]
    if not explicit:
        installed = installed_engine()
        if installed is not None and installed.resolve() not in {p.resolve() for p in found}:
            found.append(installed)
    if not found:
        return None
    if len(found) > 1:
        for path in found:
            if "gguf" in runtime_capabilities(str(path)):
                return path.resolve()
    return found[0].resolve()


def engine_path(s, src: Path) -> Path:
    path = find_engine(s, src)
    if path is not None:
        s.engine_path = str(path)
        return path
    raise ValueError("hy4-flash needs an engine with Hy4-Flash GGUF support: install the NVIDIA engine (`strata update`), or use a local engine build "
                     "(pass --engine-path /path/to/build/strata; see the README build command).")


def model_file(path: str) -> Path:
    # Preserve shard filenames in symlinked snapshots for sibling discovery.
    from strata_control import hy4_gguf
    p = Path(path).expanduser().absolute()
    if p.is_dir():
        candidates = sorted(p.glob("*.gguf"))
        candidates = [
            f for f in candidates
            if not f.name.lower().startswith("mmproj")
            and not hy4_gguf.is_engram_gguf_name(f.name)
            and not hy4_gguf.is_dfly_gguf_name(f.name)
        ]
        from strata_control.models import SHARD
        candidates = [f for f in candidates if not SHARD.fullmatch(f.name) or
                      int(SHARD.fullmatch(f.name).group(2)) == 1]
        if len(candidates) > 1:
            non_engram = [f for f in candidates if hy4_gguf.inspect_engram_gguf(f) is None]
            if len(non_engram) == 1:
                candidates = non_engram
        if len(candidates) != 1:
            raise ValueError("For hy4-flash, pass --model-path to one GGUF file when the folder contains several models.")
        p = candidates[0]
    if not p.is_file():
        raise ValueError(f"hy4-flash model is missing: {p}")
    from strata_control.models import SHARD
    match = SHARD.fullmatch(p.name)
    if match:
        total = int(match.group(3))
        if not 1 <= int(match.group(2)) <= total:
            raise ValueError("Invalid hy4-flash GGUF shard numbering")
        for i in range(1, total + 1):
            sibling = p.with_name(f"{match.group(1)}-{i:05d}-of-{total:05d}.gguf")
            if not sibling.is_file():
                raise ValueError(f"hy4-flash model shard is missing: {sibling}")
        return p.with_name(f"{match.group(1)}-00001-of-{total:05d}.gguf")
    return p


_BUILD_FROM_NAME_RE = re.compile(r"hy4\.?1-flash-([A-Za-z0-9_.-]+?)(?:-000\d\d-of-000\d\d)?\.gguf$", re.IGNORECASE)


def detect_build(s) -> str | None:
    """Canonical Hy4.1-Flash GGUF build name (`IQ2_CH`, `IQ2_AH`, `Q4_K_M`, `GSQ-RCO-2.25`, ...) from `s.model` or filename, else None."""
    from strata_control import hy4_gguf
    cand = hy4_gguf.canonical(getattr(s, "model", None)) or hy4_gguf.canonical_gsq_rco(getattr(s, "model", None))
    if cand:
        return cand
    mp = getattr(s, "model_path", None)
    if mp:
        p = Path(str(mp))
        if p.is_dir():
            try:
                p = model_file(str(p))
            except (ValueError, OSError):
                pass
        gsq = hy4_gguf.gsq_rco_build_of_path(p)
        if gsq:
            return gsq
        m = _BUILD_FROM_NAME_RE.search(p.name)
        if m:
            cand = hy4_gguf.canonical(m.group(1))
            if cand:
                return cand
    return None


def quant_slug(s) -> str:
    """Per-quant directory/config slug (`iq2_ch`, `iq2_ah`, `q4_k_m`) so multiple quants in one folder never collide."""
    build = detect_build(s)
    if build:
        return build.lower()
    mp = getattr(s, "model_path", None)
    if mp:
        stem = re.sub(r"-000\d\d-of-000\d\d$", "", Path(str(mp)).stem, flags=re.IGNORECASE)
        slug = re.sub(r"[^a-z0-9_.-]+", "-", stem.lower()).strip("-")
        if slug and slug not in ("model", "renamed", "fixture"):
            return slug
    return "q4_k_m"


def header_fingerprint(path: Path) -> str:
    """Fast deterministic fingerprint of `(file_size, first 64 KiB of GGUF header)` to prevent cross-quant pack collisions."""
    import hashlib
    h = hashlib.sha256()
    try:
        st = path.stat()
        h.update(f"{st.st_size}:".encode("ascii"))
        with path.open("rb") as f:
            h.update(f.read(65536))
    except OSError:
        h.update(str(path).encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def pack_path(s) -> Path:
    if s.pack_path:
        s.pack_path = str(Path(s.pack_path).expanduser().resolve())
        return Path(s.pack_path)
    model = model_file(s.model_path)
    slug = quant_slug(s)
    beside_quant = model.parent / f"pack-{slug}"
    if beside_quant.is_dir():
        return beside_quant
    beside = model.parent / "pack"
    if beside.is_dir() and not getattr(s, "data_dir", None):
        return beside
    if not getattr(s, "data_dir", None):
        return beside_quant if detect_build(s) else beside
    return Path(s.data_dir).expanduser().resolve() / f"packs/hy4-flash-{slug}"


def missing_pack(pack: Path) -> list[str]:
    return [name for name in PACK_FILES if not (pack / name).is_file()]


_SESSION_DISABLED_TOKENS = frozenset({"off", "none", "0", "false"})


def is_session_cache_disabled(value) -> bool:
    return value is not None and str(value).strip().lower() in _SESSION_DISABLED_TOKENS


def session_cache_dir(s, environ=None) -> Path | None:
    """Resolve the default-ON 3-tier NVMe session spill directory (`<data_dir>/sessions/hy4-flash`),
    respecting `--data-dir`, `STRATA_DATA_DIR`, `STRATA_HOME`, and sandbox isolation (`paths.state_base`).
    Returns None only when the user explicitly opted out (`off` / `none` / `0` / `false`)."""
    env = os.environ if environ is None else environ
    extra = getattr(s, "extra", None) or {}
    explicit = extra.get("--session-cache-dir")
    if explicit is None:
        explicit = extra.get("--conversation-cache-dir")
    if explicit is not None:
        if is_session_cache_disabled(explicit):
            return None
        return Path(str(explicit)).expanduser().resolve()
    env_dir = extra.get("STRATA_HY4_FLASH_SESSION_DIR") or env.get("STRATA_HY4_FLASH_SESSION_DIR")
    if env_dir is not None and str(env_dir).strip() != "":
        if is_session_cache_disabled(env_dir):
            return None
        return Path(str(env_dir)).expanduser().resolve()
    data_dir = getattr(s, "data_dir", None)
    if data_dir:
        return Path(str(data_dir)).expanduser().resolve() / "sessions" / "hy4-flash"
    for key in ("STRATA_DATA_DIR", "STRATA_HOME"):
        val = env.get(key)
        if val and str(val).strip():
            return Path(str(val)).expanduser().resolve() / "sessions" / "hy4-flash"
    from strata_control import paths
    return paths.state_base(env) / "sessions" / "hy4-flash"


def session_cache_cli_args(s, backend: str, caps: set[str], environ=None) -> list[str]:
    """Emit backend-appropriate 3-tier session cache flags ONLY when the engine binary advertises them
    (so older engine binaries never fail with an unknown flag). Zero user env vars required.
    F8: When explicitly disabled (`off` / `none` / `0` / `false`), ALWAYS pass explicit `off` to AMD HIP
    as well as CUDA/SYCL/Metal so `hy4_convcache_3tier.h` never falls back to its default SSD folder."""
    extra = getattr(s, "extra", None) or {}
    sdir = session_cache_dir(s, environ=environ)
    out: list[str] = []
    if backend == "hip":
        if sdir is None:
            if "session_cache_dir" in caps:
                return ["--session-cache-dir", "off"]
            if "conversation_cache_dir" in caps:
                return ["--conversation-cache-dir", "off"]
            return out
        if "conversation_cache_dir" in caps:
            out += ["--conversation-cache-dir", str(sdir)]
            if "--conversation-cache-gib" in extra:
                out += ["--conversation-cache-gib", str(extra["--conversation-cache-gib"]).strip()]
            elif "--session-cache-max-gib" in extra:
                out += ["--conversation-cache-gib", str(extra["--session-cache-max-gib"]).strip()]
        elif "session_cache_dir" in caps:
            out += ["--session-cache-dir", str(sdir)]
        return out
    if "session_cache_dir" not in caps:
        return out
    if sdir is None:
        return ["--session-cache-dir", "off"]
    out += ["--session-cache-dir", str(sdir)]
    if "--session-cache-max-gib" in extra and "session_cache_max_gib" in caps:
        out += ["--session-cache-max-gib", str(extra["--session-cache-max-gib"]).strip()]
    if "--session-cache-slots" in extra and "session_cache_slots" in caps:
        out += ["--session-cache-slots", str(extra["--session-cache-slots"]).strip()]
    return out


def mtp_host_experts(s) -> bool:
    key = "STRATA_HY4_FLASH_MTP_HOST_EXPERTS"
    value = s.extra.get(key, os.environ.get(key, "0")).lower()
    if value in ("off", "unset", "none", "0"):
        return False
    if value != "1":
        raise ValueError(f"{key} must be 0 or 1")
    return True


def mtp_weight_bytes(path: Path, *, host_experts: bool = False) -> int:
    """GPU-resident bytes of the draft layer, measured from both shard directories."""
    from tools.gguf_reader import GGUFFile
    from strata_control.models import SHARD
    first = GGUFFile(path)
    blocks = first.metadata.get("hy_v4_flash.block_count", 0)
    count = first.metadata.get("hy_v4_flash.nextn_predict_layers", 0)
    if count != 1:
        raise ValueError("hy4-flash MTP requires one nextn layer in the GGUF")
    match = SHARD.fullmatch(path.name)
    files = [path] if not match else [path.with_name(f"{match.group(1)}-{i:05d}-of-{int(match.group(3)):05d}.gguf")
                                    for i in range(1, int(match.group(3))+1)]
    prefix = f"blk.{blocks-count}."
    mapped = {prefix + f"ffn_{role}_exps.weight" for role in ("gate", "up", "down")} if host_experts else set()
    return sum(t.expected_bytes() for p in files for t in (first if p == path else GGUFFile(p)).tensors
               if t.name.startswith(prefix) and t.name not in mapped)


# Headroom above the measured peak for allocator fragmentation and other processes.
VRAM_MARGIN_GIB = 0.25
# Minimum trunk expert pool floor (GiB) used for context fitting and host-mapped explicit MTP fallback.
MIN_EXPERT_VRAM_GIB = 2.0
# Routed expert bank sizes (GiB) for B1 cost-based MTP vs no-draft decision.
EXPERT_BANK_GIB: dict[str, float] = {
    "GSQ-RCO-IQ2_XXS": 34.86,
    "GSQ-RCO-IQ2_S": 43.58,
    "GSQ-RCO-Q2_K_XL": 47.88,
    "GSQ-RCO-Q3_K_S": 56.55,
    "GSQ-RCO-Q3_K_XXS": 47.88,
    "GSQ-RCO-Q3_K": 56.55,
    "GSQ-RCO-2.25": 34.86,
    "GSQ-RCO-2.75": 43.58,
    "GSQ-RCO-3.0": 47.88,
    "GSQ-RCO-3.5": 56.55,
    "IQ2_CH": 53.0,
    "IQ2_AH": 61.5,
    "IQ2_M": 44.9,
    "IQ3_XXS": 53.0,
    "IQ3_S": 59.8,
    "IQ4_XS": 73.5,
    "Q3_K": 71.0,
    "Q4_K_M": 95.0,
}


def recommend_quant(ram_gib: float | None, vram_gib: float | None = None, *, unified: bool = False,
                    ssd_store_available: bool = True) -> dict:
    """Plan 3 V4 RAM x VRAM quant advisor for the Hy4.1-Flash launcher."""
    from strata_control import hy4_gguf
    return hy4_gguf.recommend_v4(ram_gib, vram_gib, unified=unified, ssd_store_available=ssd_store_available)


def auto_kv_resident(vram_gib: float | None, ctx: int | None, *, unified: bool = False,
                     backend: str = "cuda", explicit: int | None = None) -> int | None:
    """Compute --kv-resident cells for Hy4.1-Flash:
    - Apple Metal UMA does not implement --kv-resident (returns None even when explicitly requested, warning cleanly).
    - Explicit value always wins on non-Metal backends (0 = off, >0 = resident cells).
    - A2 / Wave 1.1: AMD HIP and Intel SYCL manage KV residency inside their own engines (never force
      `--kv-resident 32768` on 16 GB AMD cards at 128K!).
    - On CUDA, returns tight-VRAM guidance for legacy callers while `config()` leaves auto-planning to C++."""
    be = str(backend or "").strip().lower()
    is_metal = be == "metal"
    if explicit is not None:
        val = int(explicit)
        if val < 0:
            raise ValueError("--kv-resident must be 0 or a positive token count.")
        if is_metal:
            print("[strata] hy4-flash on Apple Metal uses unified memory and ignores --kv-resident", flush=True)
            return None
        return val
    if unified or is_metal or be in ("hip", "sycl") or vram_gib is None:
        return None
    v = float(vram_gib)
    c = int(ctx or DEFAULT_CONTEXT)
    if c < 131072:
        return None
    if v <= 12.5:
        return min(c, 16384)
    if v <= 16.5:
        return min(c, 32768)
    if c >= 262144 and v <= 24.5:
        return min(c, 32768)
    return None


def resolve_kv_resident(s, vram_gib: float | None, *, unified: bool = False, backend: str = "cuda") -> int | None:
    """Resolve --kv-resident from LaunchSettings.kv_resident, --set --kv-resident=N, or auto tight-VRAM policy."""
    raw = getattr(s, "kv_resident", None)
    if raw is None and isinstance(getattr(s, "extra", None), dict) and "--kv-resident" in s.extra:
        val = str(s.extra["--kv-resident"]).strip()
        try:
            raw = int(val)
        except ValueError as e:
            raise ValueError(f"--kv-resident must be a whole number of tokens, not {val!r}") from e
    return auto_kv_resident(vram_gib, getattr(s, "context", None), unified=unified, backend=backend, explicit=raw)


def mtp_worth_enabling(pool_no_mtp: float, pool_with_mtp: float, *,
                       build: str | None = None, expert_count: int = 0) -> bool:
    """Cost/coverage-aware MTP gate (B1): enable GPU-resident MTP only when expected ms/tok beats plain decode
    by at least 2% after accounting for the expert-pool reduction and verify-window miss amplification."""
    if pool_with_mtp < MIN_EXPERT_VRAM_GIB or pool_no_mtp <= 0.0:
        return False
    bank = EXPERT_BANK_GIB.get(str(build or "").upper(), 95.0)
    reap = expert_count == 384
    if 0 < expert_count < 512:
        bank *= expert_count / 512.0
    hit_no = min(1.0, max(0.0, pool_no_mtp / bank)) ** 0.45
    hit_mtp = min(1.0, max(0.0, pool_with_mtp / bank)) ** 0.45
    t_base, t_miss = 10.0, 50.0
    t_plain = t_base + t_miss * (1.0 - hit_no)
    retained = pool_with_mtp / pool_no_mtp
    thrash = 1.0 + max(0.0, 0.60 - retained) * 1.1
    e_tok = 1.45 if reap else 1.85
    miss_mult = (1.20 if reap else 1.50) * thrash
    t_draft = 2.5 if reap else 4.0
    t_mtp = (t_base * 1.15 + t_draft + t_miss * miss_mult * (1.0 - hit_mtp)) / e_tok
    return t_mtp <= t_plain * 0.98


def _largest_fitting_context(vram: float, kv: str, build: str | None, extra_reserve: float, *, backend: str | None = None) -> int | None:
    for ctx in (131072, 65536, 32768, 16384, 8192, 4096):
        if vram - (trunk_reserve_gib(ctx, kv, build=build, vram_gib=vram, backend=backend) + extra_reserve) >= 0.0:
            return ctx
    return None


def _vram_fit_refusal(s, card, vram: float, need: float, vis_vram: float, wide_reserve: float, build: str | None, *, backend: str | None = None) -> str:
    """Helpful refusal when dense trunk + KV + reserve exceed free GPU VRAM (B5)."""
    extra = vis_vram + measured_extra_reserve_gib(card) + wide_reserve + dfly_reserve_gib(s)
    label = build or "hy4-flash"
    ctx_same = _largest_fitting_context(vram, s.kv or "fp16", build, extra, backend=backend)
    ctx_int8 = _largest_fitting_context(vram, "int8", build, extra, backend=backend) if (s.kv or "fp16") != "int8" else None
    ctx_iq2 = _largest_fitting_context(vram, "int8", "IQ2_CH", extra, backend=backend)
    hints: list[str] = []
    if ctx_same is not None:
        hints.append(f"use --context {ctx_same} (largest context that fits {label} on this GPU)")
    elif ctx_int8 is not None:
        hints.append(f"use --kv int8 --context {ctx_int8}")
    if ctx_iq2 is not None and (ctx_same is None or (build or "").upper() != "IQ2_CH"):
        hints.append(f"smallest quant that fits: IQ2_CH with --kv int8 --context {ctx_iq2}")
    if not hints:
        hints.append("this GPU needs at least ~6 GiB free VRAM for the smallest build (IQ2_CH at --context 4096)")
    return (f"hy4-flash ({label}, --context {s.context}, --kv {s.kv}) needs ~{need:.2f} GiB VRAM, "
            f"exceeding {vram:.2f} GiB available on this GPU. " + "; ".join(hints) +
            ". Pass --expert-vram 0 to force launch anyway.")
# `--kv` -> the engine's STRATA_HY4_FLASH_KV. With 30x512 SWA ring KV compaction:
# 12 full-history sparse layers grow linearly with context (12 * 1152 = 13,824 B/tok FP16 vs 12 * 672 = 8,064 B/tok Q8_0),
# while the 30 SWA layers stay fixed at 512 ring slots (17.7 MB FP16 / 10.3 MB Q8_0):
# 128K FP16 KV = 1.70 GiB, Q8_0 KV = 0.99 GiB (< 1.0 GiB), saving 4.20 GiB vs the old 42-layer full-ctx layout!
KV_FORMATS = {"int8": "q8_0", "fp16": "f16"}
SWA_SPARSE_LAYERS = 12
SWA_RING_LAYERS = 30
SWA_RING_WINDOW = 512
KV_ROW_BYTES = {"fp16": 1152, "int8": 672}
KV_SAVED_PER_TOKEN = {"int8": SWA_SPARSE_LAYERS * (1152 - 672), "fp16": 0}
KV_SAVED_PER_DRAFT_TOKEN = {"int8": 1152 - 672, "fp16": 0}
INDEXER_BYTES_PER_TOKEN = 5616


def swa_kv_gib(context: int = DEFAULT_CONTEXT, kv: str = "fp16") -> float:
    """Exact 30x512 SWA ring KV footprint in GiB (1.704 GiB FP16 / 0.994 GiB Q8_0 at 128K)."""
    row_b = KV_ROW_BYTES["int8" if kv in ("int8", "q8", "q8_0") else "fp16"]
    return round((SWA_SPARSE_LAYERS * int(context) + SWA_RING_LAYERS * SWA_RING_WINDOW) * row_b / 2**30, 3)


def kv_format(s, src: Path | None) -> str:
    """Resolve the effective latent format before budgeting memory for the selected engine."""
    forced = str(s.extra.get("STRATA_HY4_FLASH_KV", "")).lower()   # --set STRATA_HY4_FLASH_KV=..., which wins in the env
    requested = {"q8_0": "int8", "q8": "int8", "f16": "fp16", "fp16": "fp16"}.get(forced, s.kv)
    if requested == "fp16":
        return "fp16"
    exe = find_engine(s, src or Path(__file__).resolve().parents[1])
    if exe is not None and "kv_q8" in runtime_capabilities(str(exe)):
        return "int8"
    if requested == "int8" and exe is not None:
        raise ValueError(f"This hy4-flash engine does not support Q8_0 KV: {exe}. Select --kv fp16 or a Q8_0 build.")
    return requested or "fp16"


# Additional space above the fitted reserves to allow a wider prefill.
PREFILL_1024_EXTRA_GIB = 1.0
PREFILL_2048_EXTRA_GIB = 3.5


def preferred_prefill_chunk(available_gib: float) -> int:
    # #12199: Keep 2048-token chunk strictly for >= 47 GiB cards (48 GB 4090 / 96 GB PRO 6000);
    # 31-32 GiB cards (RTX 5090 / 4080 SUPER) stay at 1024 to avoid rope_norm OOM under large contexts.
    if 47 <= available_gib <= 48.0625 or available_gib >= 64:
        return 2048
    return 512 if available_gib <= 16 else 1024


# Per-quant dense trunk VRAM footprints (GiB):
# - M6 / A3 / I3: IQ2_CH / IQ2_AH store the dense trunk in BF16 (10.01 GiB) and auto-compress to Q8_0 (~7.10 GiB
#   with embedding in host RAM) below 36 GiB across NVIDIA CUDA, AMD HIP, Intel SYCL, and Apple Metal.
# - Q4_K_M stores the dense trunk quantized (7.45 GiB).
# - Unknown/generic model paths keep the legacy 9.65 GiB conservative baseline.
DENSE_TRUNK_GIB: dict[str, float] = {
    "GSQ-RCO-IQ2_XXS": 6.50,
    "GSQ-RCO-IQ2_S": 6.80,
    "GSQ-RCO-Q2_K_XL": 7.00,
    "GSQ-RCO-Q3_K_S": 7.40,
    "GSQ-RCO-Q3_K_XXS": 7.00,
    "GSQ-RCO-Q3_K": 7.40,
    "GSQ-RCO-2.25": 6.50,
    "GSQ-RCO-2.75": 6.80,
    "GSQ-RCO-3.0": 7.00,
    "GSQ-RCO-3.5": 7.40,
    "IQ2_CH": 10.01,
    "IQ2_AH": 10.01,
    "IQ2_M": 7.50,
    "IQ3_XXS": 7.50,
    "IQ3_S": 7.50,
    "IQ4_XS": 7.50,
    "Q4_K_M": 7.45,
}
DENSE_TRUNK_Q8_COMPRESSED_GIB = 7.10
DENSE_Q8_AUTO_COMPRESS_VRAM_GIB = 36.0
DEFAULT_DENSE_TRUNK_GIB = 9.65


def dense_trunk_gib(build: str | None = None, *, vram_gib: float | None = None, backend: str | None = None) -> float:
    """Dense trunk VRAM footprint (GiB) per quant:
    - IQ2_CH / IQ2_AH: 10.01 GiB BF16 on >= 36 GiB GPUs, or ~7.10 GiB compressed on < 36 GiB cards across
      NVIDIA (CUDA), AMD (HIP), Intel (SYCL), and Apple (Metal) (M6 / A3 / I3).
    - Q4_K_M: 7.45 GiB.
    - Generic/unknown build: 9.65 GiB baseline."""
    if not build:
        return DEFAULT_DENSE_TRUNK_GIB
    key = str(build).upper()
    if key in ("IQ2_CH", "IQ2_AH"):
        if (vram_gib is not None and float(vram_gib) < DENSE_Q8_AUTO_COMPRESS_VRAM_GIB
                and backend in (None, "cuda", "hip", "sycl", "metal")):
            return DENSE_TRUNK_Q8_COMPRESSED_GIB
        return DENSE_TRUNK_GIB[key]
    return DENSE_TRUNK_GIB.get(key, DEFAULT_DENSE_TRUNK_GIB)


def trunk_reserve_gib(context: int, kv: str, *, build: str | None = None, vram_gib: float | None = None, backend: str | None = None) -> float:
    """Dense trunk (per-quant) + 30x512 SWA ring KV + 12-layer DSA IndexPool working reserve (GiB)."""
    row_b = KV_ROW_BYTES["int8" if kv in ("int8", "q8", "q8_0") else "fp16"]
    kv_bytes = (SWA_SPARSE_LAYERS * context + SWA_RING_LAYERS * SWA_RING_WINDOW) * row_b
    idx_bytes = context * INDEXER_BYTES_PER_TOKEN
    return VRAM_MARGIN_GIB + dense_trunk_gib(build, vram_gib=vram_gib, backend=backend) + (kv_bytes + idx_bytes) / 2**30


def dfly_reserve_gib(s) -> float:
    # The drafter shares the target KV. Allow for its uploaded weights, fixed scratch
    # and one int32 key-position table spanning the requested context.
    # C1/C4: With default-ON `dfly_slim` (`Q8_0 -> Hybrid IQ4_NL`), Q8_0 DFly2.1 drops ~0.85 -> ~0.49 GiB (-0.36..-0.39 GiB).
    if not s.dfly_model:
        return 0.0
    p = Path(s.dfly_model)
    raw_bytes = p.stat().st_size
    slim_val = str((getattr(s, "extra", None) or {}).get(
        "STRATA_HY4_FLASH_DFLY_SLIM",
        os.environ.get("STRATA_HY4_FLASH_DFLY_SLIM", "1"),
    )).strip().lower()
    slim_on = slim_val not in ("0", "false", "off")
    is_bf16 = "bf16" in p.name.lower() or raw_bytes > int(1.2 * 2**30)
    if slim_on and not is_bf16 and raw_bytes >= (64 << 20):
        weight_bytes = int(raw_bytes * 56 // 100) + (16 << 20)
    else:
        weight_bytes = raw_bytes
    return (weight_bytes + 4 * (s.context or DEFAULT_CONTEXT)) / 2**30 + 0.125


def draft_workspace_gib(context: int, kv: str) -> float:
    return 0.12 + context * (20e3 - KV_SAVED_PER_DRAFT_TOKEN[kv]) / 2**30


def environment() -> dict[str, str]:
    """Default engine environment for serving.
    All per-architecture performance defaults live in the C++ engines (CUDA/HIP/SYCL/Metal)
    as the single source of truth; use launch --set to pass explicit overrides."""
    return {}


def serving_environment(mtp: bool) -> dict[str, str]:
    """Serving environment defaults (empty: C++ engines own all runtime defaults)."""
    _ = mtp
    return {}


#: Prefill positions a chunk covers on Apple silicon. A multiple of the indexer's kpool, which the engine
#: re-checks: a chunk ending inside a group leaves that group to be pooled by the next one.
METAL_PREFILL_CHUNK = 4096


def reasoning_level(word, *, build: str | None = None) -> str | None:
    """Map a launch --effort / --thinking word into the config `reasoning_effort` value for Hy4.1-Flash.
    Official 2-level builds (`tencent` / `ISTA-DASLab` GSQ-RCO / `Xylolabs`) accept only `none` (`no_think`) and `high`;
    4-level `AngelSlim` builds (`IQ2_CH`, `IQ2_AH`, `Q4_K_M`) also preserve `low` and `max`."""
    if word is None or word == "":
        return None
    if word is False:
        return "none"
    if word is True:
        return "high"
    low = str(word).strip().lower()
    if low in ("off", "none", "no_think", "no-think", "nothink", "false", "disabled", "no"):
        return "none"
    from strata_control import hy4_gguf
    two_level = hy4_gguf.is_two_level_template_build(build) if build else False
    if low in ("low", "minimal", "min"):
        return "high" if two_level else "low"
    if low in ("max", "maximum", "xhigh", "x-high", "extra-high"):
        return "high" if two_level else "max"
    if low in ("on", "true", "yes", "high", "medium", "med", "auto", "default"):
        return "high"
    return "high"


def _metal_config(s, src: Path, model, pack, mtp: bool) -> dict:
    """The Metal engine's command line. None of the CUDA serving environment applies here - those switches
    belong to src/hy4flash_gguf and this engine rejects the ones that would change its arithmetic - so only what a
    person passed with --set is forwarded.

    --expert-vram and --resident-experts are left out: this engine accepts and ignores them, and an argument
    that reads as a budget while having no effect is worse than its absence. --draft-tokens is left out too,
    so the engine's own default stands unless a person names one.
    """
    chunk = int(s.extra.get("HY4_FLASH_PREFILL_CHUNK", METAL_PREFILL_CHUNK))
    engram = engram_companion_file(s)
    args = ["--native", str(model), *(["--engram", str(engram)] if engram else []), "--pack", str(pack),
            "--context", str(s.context or DEFAULT_CONTEXT), "--prefill-chunk", str(chunk), "--serve"]
    # terminal/serve/server.py selects Hy4FlashPictures on `--vision-shard` being in these args, so this is also what
    # turns pictures on for the server side.
    if s.vision in ("on", "gpu", "cpu"):
        args += ["--vision-shard", str(vision_shard(s))]
        vmode = s.extra.get("--vision-mode") or (s.vision if s.vision in ("cpu", "gpu") else "gpu")
        if vmode in ("cpu", "gpu"):
            args += ["--vision-mode", vmode]
    if s.dfly_model:
        draft_kind = "dfly21" if s.drafting == "dfly2.1" else "dfly"
        args += ["--draft", draft_kind, "--draft-model", s.dfly_model]
        if s.draft_tokens is not None:
            args += ["--draft-tokens", str(s.draft_tokens)]
    elif mtp:
        args.append("--mtp")
        if s.draft_tokens is not None:
            args += ["--draft-tokens", str(s.draft_tokens)]
    else:
        # F13 (#7376): emit explicit `--draft off` so Metal serve.cpp never auto-discovers a companion DFly file.
        args += ["--draft", "off"]
    parallel = int(s.parallel) if s.parallel is not None else DEFAULT_PARALLEL
    if parallel > 1:
        args += ["--parallel", str(parallel)]
    exe = str(engine_path(s, src))
    caps = runtime_capabilities(exe)
    sess_args = session_cache_cli_args(s, "metal", caps)
    args += sess_args
    env = {k: str(v) for k, v in s.extra.items() if not k.startswith("--")}
    if session_cache_dir(s) is None and not sess_args:
        env.setdefault("STRATA_HY4_FLASH_SESSION_DIR", "off")
    if getattr(s, "kv_resident", None) is not None or "--kv-resident" in (getattr(s, "extra", None) or {}):
        print("[strata] hy4-flash on Apple Metal uses unified memory and ignores --kv-resident", flush=True)
    user_args = _strip_flags(_extract_user_args(s), {"--kv-resident", "--pool-workers", "--no-resident-experts"})
    auto_args = [a for a in args if a not in user_args]
    build = detect_build(s)
    mname = f"hy4-flash-{build.lower()}" if build else "hy4-flash-metal"
    effort = reasoning_level(getattr(s, "effort", None) or getattr(s, "thinking", None), build=build)
    return {"exe": exe, "cwd": str(src), "arch": "hy4-flash", "backend": "metal",
            "model_name": mname, "tokenizer": str(pack / "tokenizer"),
            **({"data_dir": str(Path(s.data_dir).expanduser().resolve())} if getattr(s, "data_dir", None) else {}),
            **({"hy4_gguf_build": build} if build else {}),
            **({"hy4_engram": str(engram)} if engram else {}),
            **({"reasoning_effort": effort} if effort is not None else {}),
            "header_fingerprint": header_fingerprint(model),
            "tuning_version": TUNING_VERSION, "auto_args": auto_args, "user_args": user_args,
            "args": args, "env": env, "kv": s.kv or "fp16",
            "gpu": s.gpus or [0], "parallel": parallel, "mtp": mtp, "mtp_resident_bytes": 0,
            "drafting": s.drafting if s.dfly_model else ("mtp" if mtp else "off"), "split_engine": "off"}


TUNING_VERSION = "hy41-v1"

#: Flags controlled by Strata's Hy4.1-Flash auto-tuner vs explicit user overrides.
_AUTO_TUNED_FLAGS = frozenset({
    "--context", "--expert-vram", "--kv", "--kv-resident", "--vision-mode", "--draft", "--draft-model", "--draft-max",
    "--draft-window", "--mtp", "--draft-tokens", "--resident-experts", "--prefill-chunk",
})


def _no_resident_experts_requested(s) -> bool:
    if getattr(s, "no_resident_experts", False):
        return True
    extra = getattr(s, "extra", None) or {}
    if "--no-resident-experts" not in extra:
        return False
    val = extra["--no-resident-experts"]
    if val is None or val is True:
        return True
    return str(val).strip().lower() not in ("0", "false", "off", "no")


def _extract_user_args(s) -> list[str]:
    """Record explicit user CLI/override flags separately from Strata-generated auto-defaults."""
    out: list[str] = []
    for k, v in (getattr(s, "extra", None) or {}).items():
        if str(k).startswith("--"):
            if str(k) == "--no-resident-experts":
                if _no_resident_experts_requested(s):
                    out.append("--no-resident-experts")
                continue
            out.append(str(k))
            if v is not None and str(v) != "":
                out.append(str(v))
    return out


def _flag_value(args: list[str], flag: str) -> str | None:
    try:
        idx = args.index(flag)
    except ValueError:
        return None
    if idx + 1 < len(args) and not str(args[idx + 1]).startswith("--"):
        return str(args[idx + 1])
    return None


def _strip_flags(args: list[str], flags: set[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        a = str(args[i])
        if a in flags:
            if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                i += 2
            else:
                i += 1
            continue
        out.append(a)
        i += 1
    return out


def migrate_stale_auto_defaults(cfg: dict, fresh_auto_args: list[str],
                                fresh_auto_env: dict[str, str] | None = None,
                                *, target_version: str = TUNING_VERSION) -> tuple[dict, bool]:
    """Auto-migrate stale Hy4.1-Flash auto-defaults when `cfg["tuning_version"] != target_version`.

    Replaces Strata-generated auto-tuned flags & env vars with `fresh_auto_args` / `fresh_auto_env` while
    preserving 100% of explicit `user_args` / `user_env` overrides! Returns `(updated_cfg, migrated)`.
    """
    if not isinstance(cfg, dict) or cfg.get("arch") != "hy4-flash":
        return cfg, False
    if cfg.get("tuning_version") == target_version:
        return cfg, False
    out = dict(cfg)
    old_args = [str(x) for x in (cfg.get("args") or [])]
    user_args = [str(x) for x in (cfg.get("user_args") or [])]
    # Flags the user explicitly customized stay untouched; all other auto-tuned flags refresh cleanly.
    user_flag_names = {a for a in user_args if a.startswith("--")}
    refresh_flags = set(_AUTO_TUNED_FLAGS) - user_flag_names
    preserved = _strip_flags(old_args, refresh_flags)
    # Append refreshed auto-default flags whose flag name is NOT in user_flag_names
    added: list[str] = []
    i = 0
    while i < len(fresh_auto_args):
        tok = str(fresh_auto_args[i])
        has_val = tok.startswith("--") and i + 1 < len(fresh_auto_args) and not str(fresh_auto_args[i + 1]).startswith("--")
        if tok in refresh_flags:
            added.append(tok)
            if has_val:
                added.append(str(fresh_auto_args[i + 1]))
        i += 2 if has_val else 1
    out["args"] = preserved + added
    out["auto_args"] = [str(x) for x in fresh_auto_args if str(x) not in user_flag_names]
    out["user_args"] = user_args
    if fresh_auto_env:
        old_env = dict(cfg.get("env") or {})
        user_env_keys = set(cfg.get("user_env") or [])
        merged_env = dict(old_env)
        for k, v in fresh_auto_env.items():
            if k not in user_env_keys:
                merged_env[k] = str(v)
        out["env"] = merged_env
    out["tuning_version"] = target_version
    return out, True


def speed_health(cfg: dict, telemetry: dict | None = None, *,
                 free_vram_gib: float | None = None,
                 total_vram_gib: float | None = None,
                 expected_vram_gib: float | None = None) -> dict:
    """Plain-English Speed Health & Bottleneck Diagnostics for Hy4.1-Flash (pilot).

    Turns existing engine telemetry + run config into a concise, actionable one-line summary and structured
    diagnostics (VRAM expert hit %, Engram tier, 30x512 SWA ring KV, DFly2.1 status, Vision placement, and
    other-app VRAM pressure warning).
    """
    tel = dict(telemetry or {})
    args = [str(x) for x in (cfg.get("args") or [])]
    ctx = int(_flag_value(args, "--context") or tel.get("context") or DEFAULT_CONTEXT)
    kv_raw = str(tel.get("kv_mode") or cfg.get("kv") or "int8").lower()
    kv_norm = "int8" if kv_raw in ("int8", "q8", "q8_0") else "fp16"
    kv_gib = swa_kv_gib(ctx, kv_norm)

    parts: list[str] = []
    warnings: list[str] = []

    # 1. Expert VRAM hit rate / spill tier
    hit_pct = tel.get("expert_vram_hit_pct")
    if hit_pct is None and tel.get("expert_hit_rate") is not None:
        r = float(tel["expert_hit_rate"])
        hit_pct = round(r * 100.0 if r <= 1.0 else r, 1)
    if hit_pct is not None:
        parts.append(f"VRAM experts: {hit_pct:.0f}% hit")
    elif _flag_value(args, "--expert-vram"):
        parts.append(f"VRAM experts: {_flag_value(args, '--expert-vram')} GiB pool")

    # 2. Engram tier (async NVMe vs RAM)
    engram_tier = str(tel.get("engram_tier") or "async NVMe")
    parts.append(f"Engram: {engram_tier}")

    # 3. 30x512 SWA ring KV mode
    kv_label = "Q8_0" if kv_norm == "int8" else "FP16"
    parts.append(f"KV: SWA ring {kv_gib:.2f} GiB {kv_label}")

    # 4. DFly2.1 status (ON / backoff / OFF)
    dfly_state = str(tel.get("dfly_state") or "").strip().lower()
    dfly_speedup = tel.get("dfly_speedup")
    if not dfly_state:
        drafting = str(cfg.get("drafting") or "").lower()
        if "dfly" in drafting or "--draft-model" in args:
            dfly_state = "on"
        elif drafting == "mtp" or "--mtp" in args:
            dfly_state = "mtp"
        else:
            dfly_state = "off"
    if dfly_state == "on":
        suffix = f" ({float(dfly_speedup):.1f}x)" if dfly_speedup else ""
        parts.append(f"DFly2.1: ON{suffix}")
    elif dfly_state == "backoff":
        parts.append("DFly2.1: backoff (tight VRAM)")
    elif dfly_state == "mtp":
        parts.append("Drafter: MTP")
    else:
        parts.append("DFly2.1: OFF")

    # 5. Vision placement
    if "--vision-shard" in args or "--vision" in args:
        vmode = str(tel.get("vision_mode") or _flag_value(args, "--vision-mode") or cfg.get("vision_mode") or "cpu").lower()
        parts.append("Vision: CPU (0 VRAM)" if vmode == "cpu" else "Vision: GPU")

    # 6. Other-app VRAM pressure warning
    other_gib = tel.get("other_apps_vram_gib")
    if other_gib is None and total_vram_gib is not None and free_vram_gib is not None:
        exp_free = float(expected_vram_gib) if expected_vram_gib is not None else max(0.0, float(total_vram_gib) - 1.0)
        delta = round(exp_free - float(free_vram_gib), 1)
        if delta >= 1.5:
            other_gib = delta
    if other_gib is not None and float(other_gib) >= 1.5:
        warnings.append(f"⚠ {float(other_gib):.1f} GiB VRAM used by other apps — hot experts spilling to RAM")

    summary = " · ".join(parts)
    if warnings:
        summary = f"{summary} · {' '.join(warnings)}"
    return {
        "ok": len(warnings) == 0,
        "summary": summary,
        "warnings": warnings,
        "metrics": {
            "expert_vram_hit_pct": hit_pct,
            "engram_tier": engram_tier,
            "kv_mode": f"swa_ring_{kv_norm}",
            "kv_gib": kv_gib,
            "context": ctx,
            "dfly_state": dfly_state,
            "dfly_speedup": float(dfly_speedup) if dfly_speedup is not None else None,
            "vision_mode": (_flag_value(args, "--vision-mode") or cfg.get("vision_mode")) if ("--vision-shard" in args or "--vision" in args) else "off",
            "other_apps_vram_gib": round(float(other_gib), 2) if other_gib is not None else 0.0,
        },
    }


def config(s, src: Path) -> dict:
    model, pack = model_file(s.model_path), pack_path(s)
    missing = missing_pack(pack)
    if missing:
        raise ValueError(f"hy4-flash pack {pack} is incomplete: {', '.join(missing)}")
    mtp = s.mtp == "on"
    # The ENGINE decides this, not the platform.  `defaults()` takes the Metal path only when there is
    # no CUDA card as well, so keying this on sys.platform alone made the two disagree: planning a CUDA
    # target on a Mac got CUDA defaults and a Metal config.  A Metal build is the one that reads the
    # unified-memory arena, so its own marker is the discriminator - the same rule the vision gate uses.
    if "metal" in runtime_capabilities(str(engine_path(s, src))):
        return _metal_config(s, src, model, pack, mtp)
    draft_bytes = mtp_weight_bytes(model, host_experts=mtp_host_experts(s)) if mtp else 0
    # Forward ONLY explicit user --set env overrides; all per-arch perf defaults live in C++.
    env = {k: str(v) for k, v in (getattr(s, "extra", None) or {}).items() if not str(k).startswith("--")}
    exe = str(engine_path(s, src))
    engram = engram_companion_file(s)
    pictures_on = s.vision in ("on", "gpu", "cpu")
    vision_args = ["--vision-shard", str(vision_shard(s))] if pictures_on else []
    vmode = s.extra.get("--vision-mode") or (s.vision if s.vision in ("cpu", "gpu") else None)
    if pictures_on and vmode in ("cpu", "gpu"):
        vision_args += ["--vision-mode", vmode]
    caps = runtime_capabilities(exe)
    backend = "cuda"
    if "sycl" in caps or "sycl" in Path(exe).name.lower():
        backend = "sycl"
    elif "hip" in caps:
        backend = "hip"
    else:
        try:
            from strata_control import engine_component as ec
            det = ec.detect_backend()[0]
            if det in ("cuda", "hip", "metal", "sycl"):
                backend = det
        except Exception:  # noqa: BLE001
            pass
    if backend == "sycl":
        draft_kind = "dfly21"
    elif backend == "hip":
        draft_kind = "dfly2.1"
    else:
        # CUDA `strata-hy4` / `strata` (`engine/src/hy4flash_gguf/engine.cpp`) strictly accepts `--draft dfly`
        # (or `suffix` / `dfly+suffix`) for both DFly2.0 and DFly2.1 schema v2 GGUF drafters.
        draft_kind = "dfly"
    parallel = int(s.parallel) if s.parallel is not None else DEFAULT_PARALLEL
    explicit_kv_res = (
        (getattr(s, "kv_resident", None) is not None and not getattr(s, "_kv_resident_auto", False))
        or "--kv-resident" in (getattr(s, "extra", None) or {})
    )
    kv_res = getattr(s, "kv_resident", None) if explicit_kv_res else None
    if kv_res is None and isinstance(getattr(s, "extra", None), dict) and "--kv-resident" in s.extra:
        try:
            kv_res = int(str(s.extra["--kv-resident"]).strip())
        except ValueError:
            kv_res = None
    if backend == "metal":
        if kv_res is not None:
            print("[strata] hy4-flash on Apple Metal uses unified memory and ignores --kv-resident", flush=True)
        kv_res = None
    # F11: route explicit `--pool-workers N` per backend (AMD HIP -> HY4_CPU_THREADS, NVIDIA CUDA ->
    # STRATA_HY4_FLASH_CPU_WORKERS, Intel SYCL -> --threads N). Never pass `--threads` to AMD/NVIDIA!
    pw_args: list[str] = []
    raw_pw = (getattr(s, "extra", None) or {}).get("--pool-workers")
    if raw_pw is not None and str(raw_pw).strip().isdigit() and int(str(raw_pw).strip()) > 0:
        pw_str = str(int(str(raw_pw).strip()))
        if backend == "hip":
            env.setdefault("HY4_CPU_THREADS", pw_str)
        elif backend == "cuda":
            env.setdefault("STRATA_HY4_FLASH_CPU_WORKERS", pw_str)
        elif backend == "sycl":
            pw_args = ["--threads", pw_str]
    kv_choice = s.kv or "fp16"
    kv_args: list[str] = []
    # Pass --kv CLI intent only (never force STRATA_HY4_FLASH_KV="f16" or HY4_KV_Q8="0" in env,
    # which would disable C++ tight-VRAM auto-Q8 KV protection or leak CUDA keys into HIP/SYCL).
    if s.kv == "int8":
        kv_args = ["--kv", "q8" if backend == "hip" else "q8_0"]
        if backend == "hip":
            env.setdefault("HY4_KV_Q8", "1")
    elif s.kv == "fp16" and "kv_q8" in caps:
        kv_args = ["--kv", "f16" if backend == "cuda" else "fp16"]
    # Wave 1.1 (P1 / A3 / A7 / I3): Single Source of Truth — omit `--expert-vram` unless the user explicitly
    # requested a budget so CUDA, AMD HIP (including Strix Halo UMA), and Intel SYCL size from live VRAM.
    emit_expert_vram = s.expert_vram is not None and not getattr(s, "_expert_vram_auto", False)
    expert_vram_args = ["--expert-vram", str(s.expert_vram)] if emit_expert_vram else []
    # Multi-GPU peer args: CUDA uses `--hy4-peer-device 1`, AMD HIP (A14) uses `--gpus 0,1` (main-first local ordinals).
    peer_args: list[str] = []
    if s.gpus and len(s.gpus) == 2:
        if backend == "cuda":
            peer_args = ["--hy4-peer-device", "1"]
        elif backend == "hip":
            peer_args = ["--gpus", "0,1"]
    # P1: Forward `--no-resident-experts` on CUDA when explicitly requested (e.g. overriding auto split mode).
    resident_args = (["--resident-experts"] if s.resident_experts else
                     ["--no-resident-experts"] if backend == "cuda" and _no_resident_experts_requested(s) else [])
    # F13 (#7376): Emit explicit `--draft off` when drafting is OFF so AMD, Intel, Metal, and CUDA engines
    # never silently auto-discover a companion DFly file and burn 0.5-1.2 GB VRAM.
    if s.dfly_model:
        draft_args = (["--draft", draft_kind, "--draft-model", s.dfly_model] +
                      (["--draft-max", str(s.draft_tokens)] if s.draft_tokens is not None else []) +
                      ["--draft-window", str(s.extra.get("--draft-window") or "confidence")])
    elif mtp:
        draft_args = ["--mtp", "--draft-tokens", str(s.draft_tokens or 3)]
    else:
        draft_args = ["--draft", "off"]
    sess_args = session_cache_cli_args(s, backend, caps)
    # F8: Belt-and-suspenders env opt-out when the user explicitly disabled session caching on HIP
    # (or when an older binary did not advertise the CLI flag).
    if session_cache_dir(s) is None and (backend == "hip" or not sess_args):
        env.setdefault("STRATA_HY4_FLASH_SESSION_DIR", "off")
    args = (["--native", str(model)] +
            (["--engram", str(engram)] if engram is not None else []) +
            ["--pack", str(pack), "--context", str(s.context or DEFAULT_CONTEXT)] +
            expert_vram_args +
            kv_args +
            (["--kv-resident", str(int(kv_res))] if kv_res is not None else []) +
            pw_args +
            peer_args +
            (["--parallel", str(parallel)] if parallel > 1 else []) +
            vision_args +
            resident_args +
            draft_args +
            sess_args)
    strip_user = {"--pool-workers"}
    if backend == "metal":
        strip_user.add("--kv-resident")
    if backend != "cuda":
        strip_user.add("--no-resident-experts")
    user_args = _strip_flags(_extract_user_args(s), strip_user)
    auto_args = [a for a in args if a not in user_args]
    build = detect_build(s)
    mname = f"hy4-flash-{build.lower()}" if build else "hy4-flash"
    effort = reasoning_level(getattr(s, "effort", None) or getattr(s, "thinking", None), build=build)
    return {"exe": exe, "cwd": str(src), "arch": "hy4-flash", "backend": backend,
            "model_name": mname, "tokenizer": str(pack / "tokenizer"),
            **({"data_dir": str(Path(s.data_dir).expanduser().resolve())} if getattr(s, "data_dir", None) else {}),
            **({"hy4_gguf_build": build} if build else {}),
            **({"hy4_engram": str(engram)} if engram is not None else {}),
            **({"kv_resident": int(kv_res)} if kv_res is not None else {}),
            **({"reasoning_effort": effort} if effort is not None else {}),
            "header_fingerprint": header_fingerprint(model),
            "tuning_version": TUNING_VERSION, "auto_args": auto_args, "user_args": user_args,
            "args": args,
            "env": env,
            "kv": kv_choice,
            **({"vision_mode": vmode} if pictures_on and vmode in ("cpu", "gpu") else {}),
            "gpu": s.gpus or [0], "parallel": parallel, "mtp": mtp, "mtp_resident_bytes": draft_bytes,
            "drafting": (s.drafting if s.drafting in ("dfly", "dfly2.1") else draft_kind) if s.dfly_model else ("mtp" if mtp else "off"), "split_engine": "off"}
