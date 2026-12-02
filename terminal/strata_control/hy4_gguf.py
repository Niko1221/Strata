"""The Hy4-Flash GGUF builds of AngelSlim (huggingface.co/AngelSlim/Hy4-flash-GGUF): their files (exact sizes and SHA-256), where they come from, and how much RAM a build wants.
Pure data and small helpers.  The engine side is strata_control/hy4_flash.py (the Strata engine's Hy4-Flash GGUF engine, NVIDIA CUDA builds only); the Strata-quantized `.strata` builds
of the same model are another family of files and another engine program (hy4_family.py).

Sizes and SHA-256 are from the repository's file listing at the pinned commit REVISION (the LFS object ids are the files' SHA-256).  Each build is two GGUF shards: the first holds the
trunk and the experts, the second the Engram table (read from the SSD on demand); both stay in one folder.  The picture reader is one more file, mmproj-Hy4-flash-bf16.gguf.
"""

from __future__ import annotations

import os
from pathlib import Path

FAMILY = "hy4-flash"                  # the display group: the same Models-page group as the `.strata` builds
REPO = "AngelSlim/Hy4-flash-GGUF"
REVISION = "c50d4dd30be42f2b91138e5731de0e2f32ad56b2"      # the commit the pins below were read at
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
LICENSE_URL = f"https://huggingface.co/{REPO}/blob/main/LICENSE"
ENGINE_NOTE = "Hy4-Flash GGUF runs on NVIDIA GPUs only in this release (the CUDA 13 engine)."
VISION_FILE = "mmproj-Hy4-flash-bf16.gguf"
DEFAULT_BUILD = "Q4_K_M_MTP_Q8_0"
LESS_RAM_BUILD = "Q4_K_M_MTP_Q8_0_Prune25"
ORDER = (DEFAULT_BUILD, LESS_RAM_BUILD)

#: file name -> (bytes, sha256)
FILES = {
    "Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf": (101_480_367_104, "7885e381b4b226e2bd7e709e3fd49685d24202f0836df83f5d0c43fd879cf4b0"),
    "Hy4-flash-Q4_K_M_MTP_Q8_0-00002-of-00002.gguf": (63_360_616_128, "ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839"),
    "Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00001-of-00002.gguf": (78_078_488_544, "3cc4190d4c20b1cde25967c296a7fe9fdd1c4b6e3eccf9da93a9561cfb5d7f05"),
    "Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00002-of-00002.gguf": (63_360_616_128, "e0d56c25696e2fa0b84bcc95430b390247af3a800d1676ebefa6c2e15431e870"),
    VISION_FILE: (1_044_397_440, "8c33a48ef57480abf4854126964058a2015b5da3b773b14c847c995cf8899bda"),
}

#: build -> what it is, and the host RAM it wants (GB).  The author's launch guide: the full build keeps a complete copy of the trunk experts in RAM (83.4 GiB) and says to allow at
#: least 128 GiB of available RAM; Prune25 drops a quarter of the experts ("reducing host RAM requirements"), about 96 GB.
BUILDS = {
    DEFAULT_BUILD: {
        "about": "the full expert set with built-in speculative decoding (MTP), Q4_K_M: for an NVIDIA card with 16 GB or more and about 128 GB of RAM (a PC with less reads part of it from the SSD, much slower)",
        "ram_need_gb": 128, "label": "GGUF full",
    },
    LESS_RAM_BUILD: {
        "about": "a quarter of the experts pruned, with built-in speculative decoding (MTP): needs less RAM (about 96 GB) and answers a little less well than the full build",
        "ram_need_gb": 96, "label": "GGUF less RAM",
    },
}
CONTEXTS = (8192, 16384, 32768, 65536, 131072)
DEFAULT_CONTEXT = 131072              # 128K, as for every model (owner, 2026-12-01)
KV_CHOICES = ("int8", "fp16")         # the engine's latent K/V formats (hy4_flash.KV_FORMATS); int8 is Q8_0
DEFAULT_KV = "int8"
DRAFTERS = ("auto", "mtp", "off")     # the Dfly drafter is a separate file and a launcher option; the app offers the built-in MTP or none


def runs_here() -> bool:
    """Whether the Hy4-Flash GGUF engine can run on this computer: it is built into the NVIDIA (CUDA) engines only, so the computer's engine family must be CUDA. The family is read the
    way the engine choice reads it (display adapters, nvidia-smi, STRATA_ENGINE_BACKEND); a computer that cannot say is treated as not having it, because an offer the installer
    then refuses is worse than a clear reason."""
    from strata_control import engine_component as ec
    try:
        return ec.detect_backend()[0] == "cuda"
    except Exception:                                    # noqa: BLE001 - a probe that fails means "not known to be NVIDIA"
        return False


def is_build(name: object) -> bool:
    return isinstance(name, str) and name in BUILDS


def canonical(name: object) -> str | None:
    """The build a typed name means (any case), else None."""
    low = str(name or "").strip().lower()
    return next((b for b in BUILDS if b.lower() == low), None)


def shard_names(build: str) -> list[str]:
    return [f"Hy4-flash-{build}-00001-of-00002.gguf", f"Hy4-flash-{build}-00002-of-00002.gguf"]


def first_shard_name(build: str) -> str:
    return shard_names(build)[0]


def files_of(build: str, vision: bool = True) -> list[str]:
    """The files one choice needs, in download order: the two shards, then the picture reader (on by default; `vision=False` leaves it out)."""
    out = shard_names(build)
    if vision:
        out.append(VISION_FILE)
    return out


def size_of(name: str) -> int | None:
    got = FILES.get(name)
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = FILES.get(name)
    return got[1] if got else None


def url_of(name: str) -> str:
    return f"{BASE}/{name}"


def pins() -> dict[str, tuple[int, str]]:
    """The (bytes, sha256) of every file, for setup's download check (setup.REPO_PINS)."""
    return dict(FILES)


def download_gb(build: str, vision: bool = True) -> float:
    return round(sum(size_of(n) or 0 for n in files_of(build, vision)) / 1e9, 1)


def model_gb(build: str) -> float:
    """The first shard, which is what has to sit in RAM and VRAM (the Engram shard is read from the SSD on demand)."""
    return round((size_of(first_shard_name(build)) or 0) / 1e9, 1)


def ram_need_gb(build: str) -> int:
    return int(BUILDS[build]["ram_need_gb"])


def model_key(build: str) -> str:
    """"Q4_K_M_MTP_Q8_0" -> the lower-case model id in a run config's file name and tag: hy4-flash-q4_k_m_mtp_q8_0."""
    return f"{FAMILY}-{build.lower()}"


def recommend(ram_gb: float | None) -> str:
    """The build to preselect: the full one, except on a PC that has about the less-RAM build's RAM but not the full build's."""
    if ram_gb and ram_gb < ram_need_gb(DEFAULT_BUILD) - 4 and ram_gb >= ram_need_gb(LESS_RAM_BUILD) - 4:
        return LESS_RAM_BUILD
    return DEFAULT_BUILD


def fit_words(build: str, ram_gb: float | None, vram_gb: float | None = None) -> dict:
    """How this PC meets the build's RAM need: {"level": "ok" | "tight" | "unknown", "text": plain words, "suggest": a build or None}.  A warning, never a refusal (the engine
    can read experts from the SSD, only slower)."""
    need = ram_need_gb(build)
    if not ram_gb:
        return {"level": "unknown", "text": "", "suggest": None}
    if ram_gb >= need - 4:                                          # 124 GB of a 128 GB PC counts: the system keeps a few
        return {"level": "ok", "text": "", "suggest": None}
    less = ram_need_gb(LESS_RAM_BUILD)
    suggest = LESS_RAM_BUILD if build != LESS_RAM_BUILD and ram_gb >= less - 4 else None
    text = (f"{build} wants about {need} GB of RAM and this PC has {ram_gb:.0f} GB: the experts that do not fit are read from the SSD, which is much slower."
            + (f" The less-RAM build ({LESS_RAM_BUILD}) needs about {less} GB." if suggest else ""))
    return {"level": "tight", "text": text, "suggest": suggest}


def local_files(folder: str | os.PathLike, build: str | None = None) -> dict[str, Path]:
    """The files of this family already in `folder` at exactly their published size, with no unfinished download beside them."""
    out: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in FILES.items():
        path = base / name
        try:
            if path.is_file() and path.stat().st_size == size and not path.with_name(path.name + ".part").exists():
                out[name] = path
        except OSError:
            continue
    if build is not None:
        wanted = set(files_of(build, True))
        out = {k: v for k, v in out.items() if k in wanted}
    return out
