"""Which drafter a model uses to guess ahead: DFlash2, MTP or none. One place, read by the Terminal and the app.

One drafter per run. The engine is started with the DFlash2 drafter or with the MTP layer, never with both (owner, 2026-11-02): the one that is not
chosen is not loaded, so its graphics memory goes to the expert cache.

The choice is the person's, and it is saved in the model's run config as ``"drafting"``: ``auto`` (the default), ``mtp``, ``dflash2`` or ``off``.
``strata launch --drafting ...`` writes it, the app's Models screen writes it, and ``serve/server.py`` applies it at every start (like ``"mtp": false``,
strata_control/draft_layer.py), so a setup run that rewrites the engine arguments cannot undo it. An older config that names both drafters (``--mtp`` and
``--draft dflash2``) starts with the one chosen.

  dflash2  ``--draft dflash2 --draft-model <pack> --draft-fallback none --mtp-draft-vocab <file> --spec 6 --draft-conf 0.35`` (``--spec 8`` on Strix Halo and on Blackwell cc 12.0 with >= 48 GB, whose conf is 0.55: window_for / big_blackwell) and no ``--mtp``: the DFlash2
           block drafter (incoai/Qwen3.8-Flash-Next-DFlash2, Q4_0 pack) for Qwen3.8-Flash-Next, Gyro and Unsloth's quantizations, with the window and confidence that measured best
           (RESULTS-DRAFT.md section 4); a ``--spec`` or ``--draft-conf`` the person set by hand (``user_args``) stays
  mtp      the model's own draft layer (``--mtp <folder>``) and none of the DFlash2 flags
  off      no draft layer and no DFlash2 (the same as ``"mtp": false``: the engine still looks ahead in the text with ``--spec``)
  auto     DFlash2 wherever the engine has it (DFLASH2_BACKENDS) and the model is Qwen3.8-Flash-Next, Gyro or an Unsloth quantization, the MTP everywhere else
  manual   leave the supplied engine arguments unchanged (for model-specific packs such as Qwen4)

Recommend, never force: a choice that cannot be applied (DFlash2 with several requests at once, no drafter file yet) does not stop the
start. The other drafter runs if it is on this computer, else none, and ``Decision.note`` says why in one short line. Nothing is loaded twice and the
engine never switches drafter mid-run.

A run config may also name its own DFlash2 pack instead of the pinned incoai/Flash-Next ones: ``"draft_model": "<path>"`` beside ``"drafting"``, or a
``"dflash2": {"pack": "<path>", "family": "<name>", "tap": "block-input"}`` block (custom_pack / custom_family / custom_tap). Naming the pack is the person's
assertion that this drafter is the one for this model, so the model-family gate (supported_model) does not apply to that config and the pack's own bytes are
what is checked (custom_pack_ok: there is no pin to compare a file made on this computer with). ``tap`` names which tensor of each target layer the pack
reads: ``output`` (the default, the pinned packs' completed layer output) or ``block-input`` (the next layer's input after its hyper-connection mix and
norm, just before attention: the RadixArk/Qwen4-DFlash2 checkpoint and SGLang's DFLASH taps), passed on as the engine's ``--draft-tap``. The pinned
Flash-Next flow is unchanged: a config without those keys reads, packs, fetches and starts exactly as before.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = ("auto", "mtp", "dflash2", "off")
DEFAULT_MODE = "auto"
LABELS = {"auto": "Auto (recommended)", "mtp": "MTP", "dflash2": "DFlash2", "off": "Off"}
DRAFTERS = ("mtp", "dflash2", "off")

#: The engine families that have the DFlash2 code (CMakeLists.txt STRATA_HAVE_DFLASH2). Auto picks DFlash2 on these; a computer with any other engine keeps the
#: MTP. Intel SYCL joined with the DF2-SYCL engine (Arc A750 measured: a tie with the MTP, section 8-9 of phaseA-tests/blackwell/RESULTS-DF2SYCL.md). Metal: the DF2-METAL engine.
DFLASH2_BACKENDS = ("cuda", "hip", "metal", "sycl")

#: Graphics memory each drafter takes on Qwen3.8-Flash-Next IQ3_S (GB; phaseA-tests/blackwell/RESULTS-DF2MEM.md section 1, l620, engine free memory at
#: the first graph capture): DFlash2 alone 890 MiB, the MTP layer 1082 MiB. The fit, the plan and the slot estimates use the one that is chosen.
#: `dflash2_selq4` is DFlash2 alone with the converted pack (the selector's codebooks as Q4_0 rows, 175 MiB less: the engine's drafter line 800 -> 625 MiB, section 16):
#: 715 MiB. vram_gb() says which of the two is the true figure on this computer. The apps keep copies of these numbers (app/host/server/native-parallel.mjs and
#: app/host/src/lib/native-fit.ts); app/host/tests/drafting.test.mjs reads this table and fails when they differ.
DRAFTER_MIB = {"dflash2": 890, "dflash2_selq4": 715, "mtp": 1082, "off": 0}
DRAFTER_GB = {name: int(mib / 10 + 0.5) / 100 for name, mib in DRAFTER_MIB.items()}      # 0.89, 0.72, 1.08, the figures the apps show (mib rounded half up to 10 MiB)

#: GPU architecture (what nvidia-smi's compute capability and the kernel driver report) -> card class
ARCH_CLASS = (
    (re.compile(r"^gfx1151$"), "strix_halo"),
    (re.compile(r"^gfx1150$"), "strix_point"),
    (re.compile(r"^gfx1103$"), "radeon_780m"),
    (re.compile(r"^gfx120[01]$"), "rdna4"),
    (re.compile(r"^sm_12\d$"), "blackwell"),
    (re.compile(r"^sm_86$"), "ampere"),
)


def card_class(archs: Any) -> str:
    """The class of the first card whose architecture the table knows (``sm_120``, ``gfx1151``...); ``other`` for an unknown or empty list."""
    for arch in ([archs] if isinstance(archs, str) else list(archs or [])):
        for pattern, name in ARCH_CLASS:
            if pattern.match(str(arch).strip().lower()):
                return name
    return "other"


# --------------------------------------------------------------------------------------------------- where the engine can run it
#
# The DFlash2 code (src/core/dflash2.cpp, src/kernels/cuda/dflash2.cu) is compiled into the engines of DFLASH2_BACKENDS (CMakeLists.txt, STRATA_HAVE_DFLASH2);
# the others have none, and a PC with no supported graphics card has no engine to run it. Where the code exists, three words say what was
# measured (DFlash2 against MTP, same prompts, same flags; the numbers are in the comment above SUGGESTED and in phaseA-tests/blackwell/RESULTS-DRAFT.md):
#   tested    measured on this kind of card: faster on some kinds of text, slower on others
#   slower    measured on this kind of card: slower on every prompt
#   untested  the engine has the code for this card but it was never measured on it

#: What the Terminal's Drafting step and the app's paragraph under the dropdown say (the same words; app/host/src/locales/df2-en.json, tests keep them equal).
#: The numbers are measured: l620, RTX PRO 5000, Qwen3.8-Flash-Next IQ3_S, DFlash2 `--spec 6 --draft-conf 0.35` against MTP (phaseA-tests/blackwell/RESULTS-DRAFT.md section 4).
EXPLAIN_NUMBERS = ("MTP is the default. DFlash2 is another way to guess the next words ahead, for Qwen3.8-Flash-Next only. On an RTX PRO 5000 it was 7.8% faster than MTP "
                   "on 19 short prompts and 1.1% faster on long thinking, and faster on 21 of 23 prompts. On the short prompts the answers were identical.")
EXPLAIN_LIMITS = "It downloads about 1.2 GB once, works with one graphics card and one request at a time, and uses MTP otherwise."

LINE_TESTED = "On graphics cards like yours, DFlash2 was faster than MTP on some kinds of text and slower on others in our tests."
LINE_SLOWER = "On graphics cards like yours, DFlash2 was slower than MTP in our tests."
LINE_UNTESTED = "DFlash2 has not been tested on your graphics card yet."
LINE_AUTO_MTP = "DFlash2 is off by default on this graphics card for now; choose it in Drafting to use it."      # a card in AUTO_MTP: Auto starts the MTP
LINE_METAL = "On your Mac, DFlash2 was faster than MTP on this model in our tests."      # a Mac and a set in SET_DEFAULTS whose default is DFlash2 (replaces "not tested" there)


@dataclass(frozen=True)
class Support:
    can_run: bool        # this engine build has the DFlash2 code for the card
    level: str           # none | tested | slower | untested
    line: str            # plain words for the person ("" when there is nothing to say)


_TESTED = {("cuda", "sm_120"), ("cuda", "sm_121"), ("hip", "gfx1151"), ("hip", "gfx1201"), ("sycl", "arc_a")}
_SLOWER = {("cuda", "sm_86")}


_HARDWARE: list = []
_HARDWARE_MISS: list = []          # (#5427) when the last lookup found no card; asked again after HARDWARE_MISS_S
HARDWARE_MISS_S = 5.0

# --- Intel: the SYCL path gives no architecture, so the card is told by its name (Windows display adapters) or its PCI id (Linux sysfs).
#   arc_a        Arc A-series, Alchemist: A3xx / A5xx / A7xx (the A750 was measured: RESULTS-DF2SYCL.md), PCI ids 0x56A0..0x56AF and the mobile 0x5690..0x5692
#   arc_a_pro    Arc Pro A-series (A40, A50, A60): not measured
#   arc_b        Arc B-series, Battlemage (B580, Pro B60, B65, B70...): not measured
#   intel_igpu   integrated graphics (UHD, Iris Xe, "Arc Graphics" of Core Ultra): not measured
_ARC_NAME = re.compile(r"\bArc\b(?:\(TM\))?\s*(Pro\s+)?([AB])\s?(\d{2,3})(?!\d)", re.I)


def sycl_arch_of_name(name: str) -> str:
    """The class of an Intel adapter from its Windows name: ``Intel(R) Arc(TM) A750 Graphics`` is ``arc_a``; ``intel_igpu`` for any other Intel name."""
    m = _ARC_NAME.search(str(name or ""))
    if not m:
        return "intel_igpu"
    pro, letter, number = bool(m.group(1)), m.group(2).upper(), int(m.group(3))
    if letter == "B":
        return "arc_b"
    return "arc_a" if not pro and number >= 300 else "arc_a_pro"   # A310 / A380 / A580 / A750 / A770 and the mobile A3xx-A7xx; A40 / A50 / A60 and every Pro are not measured


def sycl_arch_of_pci(driver: str, devid: str) -> str:
    """The class of an Intel card from its Linux driver and PCI device id (strata_control/intel_spec.py's cards): i915 ids 0x56A0.. are Alchemist, 0x56B0.. the Pro
    A-series, xe ids 0xE2xx Battlemage."""
    try:
        n = int(str(devid).lower().replace("0x", ""), 16)
    except ValueError:
        return "intel_igpu"
    if driver == "xe" and 0xE200 <= n <= 0xE2FF:
        return "arc_b"
    if driver in ("i915", "xe") and (0x5690 <= n <= 0x56AF or n == 0x56BE):
        return "arc_a"
    if driver in ("i915", "xe") and 0x56B0 <= n <= 0x56BF:
        return "arc_a_pro"
    return "intel_igpu"


def sycl_archs_present() -> list[str]:
    """One class (``arc_a`` ...) per Intel card: from the display adapters on Windows, from sysfs on Linux. Empty when neither can say."""
    from strata_control import engine_component, intel_spec
    found: list[str] = []
    if os.name == "nt":
        for adapter in engine_component.windows_display_adapters():
            if str(adapter.get("vendor", "")).lower() == "8086":
                found.append(sycl_arch_of_name(adapter.get("name", "")))
    else:
        for card in intel_spec.sysfs_cards():
            found.append(sycl_arch_of_pci(card.get("driver", ""), card.get("devid", "")))
    return found


def detect_hardware() -> tuple[str | None, list[str]]:
    """(engine family, card architectures) of this computer: ``("cuda", ["sm_120"])``, ``("hip", ["gfx1151"])``, ``("metal", [])``; ``(None, [])`` when
    nothing answers. A card that was found is looked up once. ``(None, [])`` is asked again at the next call: a service started at boot can look before
    the graphics driver answers. Read-only probes of tools that are already installed; never raises, never downloads."""
    if _HARDWARE:
        return _HARDWARE[0]
    if _HARDWARE_MISS and time.monotonic() - _HARDWARE_MISS[0] < HARDWARE_MISS_S:
        return None, []                                  # a miss a moment ago: the callers of one start do not each run the probes again
    backend: str | None = None
    archs: list[str] = []
    try:
        from strata_control import engine_component
        backend = engine_component.detect_backend()[0]
        archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        if backend == "sycl" and not archs:
            archs = sycl_archs_present()
    except Exception:                                    # noqa: BLE001 - an unknown computer is "no DFlash2", never an error
        pass
    if backend is not None:
        _HARDWARE.append((backend, archs))
        _HARDWARE_MISS.clear()
    else:
        _HARDWARE_MISS[:] = [time.monotonic()]
    return backend, archs


#: the card architectures of each engine family, by name (detect_hardware lists every vendor's cards a computer has)
_FAMILY_ARCH_PREFIX = {"cuda": "sm_", "hip": "gfx"}


def hardware_for(engine_backend: str | None, devices: Any = None) -> tuple[str | None, list[str]]:
    """#5109: detect_hardware() for a start whose config names its engine family (cfg["backend"]).  On a computer with an NVIDIA card beside the AMD
    card the engine serves from, detect_hardware() answers "cuda" with the NVIDIA card first, so the drafter's support line, card class and
    confidence were the idle NVIDIA card's.  The config's family wins, and only its own cards' architectures are kept (in detect_hardware's order).
    Without a known family (or for one whose cards are not named here): detect_hardware() unchanged.
    ``devices``: the NVIDIA cards the model runs on, as nvidia-smi numbers them (engine_component.cuda_devices_of_config).  With an older card
    beside the serving one (a Quadro P620 as GPU 0 for the display, the model on --gpu 1), the first card listed is not the one that drafts:
    only the named cards' architectures are kept, each read with its own nvidia-smi index (engine_component.cuda_archs_of).  None, numbers that
    are not cards of this computer, or a named card whose capability nvidia-smi does not give: every card, as before."""
    backend, archs = detect_hardware()
    want = str(engine_backend or "").strip().lower()
    prefix = _FAMILY_ARCH_PREFIX.get(want)
    if not prefix:
        if devices and not want and str(backend or "").lower() == "cuda":      # a run config without a "backend" key (the Terminal's own launches): the detected family
            from strata_control import engine_component
            cuda = [a for a in archs if str(a).lower().startswith("sm_")]
            return backend, (engine_component.cuda_archs_of(devices) or cuda) + [a for a in archs if not str(a).lower().startswith("sm_")]
        return backend, archs
    own = [a for a in archs if str(a).lower().startswith(prefix)]
    if want == "cuda" and devices:
        from strata_control import engine_component
        own = engine_component.cuda_archs_of(devices) or own
    return want, own


def hardware_of_config(cfg: Any, gpus: Any = None) -> tuple[str | None, list[str]]:
    """hardware_for() for a run config: its engine family and, on NVIDIA, the cards it runs the model on (``gpus``: this launch's own choice, over the config's)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    from strata_control import engine_component
    run = {**cfg, "gpu": [int(g) for g in gpus]} if gpus else cfg
    devices = engine_component.cuda_devices_of_config(run)
    return hardware_for(cfg.get("backend"), devices) if devices else hardware_for(cfg.get("backend"))   # no card named: the call as it was


def hardware_support(backend: str | None, archs: Any = None, model_name: str | None = None) -> Support:
    """Can the engine for this backend and card run DFlash2, and what was measured on it. ``backend`` is the engine family (cuda | hip | sycl | metal);
    ``archs`` the cards' architectures (``sm_120``, ``gfx1151``...), the first one counts like card_class does. ``model_name``: on Metal the answer is
    per set (SET_DEFAULTS): a set whose default is DFlash2 was measured; the others keep "not tested"."""
    make = str(backend or "").strip().lower()
    if make not in DFLASH2_BACKENDS:
        return Support(False, "none", "")
    first = ([archs] if isinstance(archs, str) else list(archs or []))
    arch = str(first[0]).strip().lower() if first else ""
    if (make, arch) in AUTO_MTP:
        return Support(True, "tested", LINE_AUTO_MTP)
    if make == "metal":
        entry = default_for(make, model_name)
        if entry is not None and entry.drafter == "dflash2":
            return Support(True, "tested", LINE_METAL)
    if (make, arch) in _TESTED:
        return Support(True, "tested", LINE_TESTED)
    if (make, arch) in _SLOWER and any(k[0] == make and k[1] == set_of(model_name) and v.drafter == "dflash2" for k, v in CLASS_DEFAULTS.items()):
        return Support(True, "tested", LINE_TESTED)               # a set whose default on this class of card is DFlash2 (CLASS_DEFAULTS): faster on some kinds of text, slower on others
    if (make, arch) in _SLOWER:
        return Support(True, "slower", LINE_SLOWER)
    return Support(True, "untested", LINE_UNTESTED)


# --------------------------------------------------------------------------------------------------- the drafter file
#
# incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0), pinned to one revision. The safetensors file is 1.2 GB; tools/dflash2_pack.py --q4_0 turns it, on the
# person's own computer, into the engine's runtime file (a Q4_0 pack, 522,458,112 bytes; the repository publishes only the bf16 file and we host nothing).
# The sizes and hashes are the repository's own for that revision: a download is refused if either differs. The pack itself is checked too: the same
# bytes come out on x86 Windows, x86 Linux and aarch64 Linux (numpy 2.3.3 and 2.5.3), so its size and SHA-256 are pinned and a pack that differs is deleted.
# A Q8 pack (760,353,792 bytes) made by an earlier Strata keeps working and is never fetched again; Q4_0 and Q8 ran the same speed (-0.3%, RESULTS-DRAFT.md).

REPO = "incoai/Qwen3.8-Flash-Next-DFlash2"
REVISION = "a22a1744e85c17364dcc54a6a420af7135d4c7f6"
LICENSE = "Apache-2.0"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"


HF_DEFAULT = "https://huggingface.co"


def base_url(endpoint: str | None = None, *, repo: str = REPO, revision: str = REVISION) -> str:
    """BASE_URL on the host the Hugging Face endpoint variable names, read at each fetch as setup and huggingface_hub read it (#5083: a
    mirror where the default host cannot be reached; the same rule as strata_control/pictures.py). The pinned revision and every file's
    SHA-256 are the same whichever host serves them."""
    base = (endpoint if endpoint is not None else (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or HF_DEFAULT)
    return f"{base}/{repo}/resolve/{revision}/"
FILES = (
    ("config.json", 1236, "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"),
    ("model.safetensors", 1206140008, "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f"),
)
DOWNLOAD_GB = 1.2            # what is fetched (the safetensors file)
PACK_GB = 0.52               # what stays on disk (the source file is removed after packing)
PACK_NAME = "qwen3.8-flash-next-dflash2.q4_0.pack"
PACK_BYTES = 522458112       # the Q4_0 pack tools/dflash2_pack.py --q4_0 makes from the pinned safetensors file, and its SHA-256
PACK_SHA256 = "cda40d62d0eb8f37ed6e272142641a1d2f0de4a32f9e14d0416e7a71534849f1"

# RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0), pinned to one revision for Qwen4-35B-A3B on NVIDIA (sm_75+).
# Kept under its own filenames in <data_dir>/dflash2/ so Qwen3.8-Flash-Next and Qwen4-35B-A3B coexist in one data folder.
QWEN4_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
QWEN4_REVISION = "e2d573467f835d61d460885e34eb2b0fdd52f187"
QWEN4_LICENSE = "Apache-2.0"


def qwen4_base_url(endpoint: str | None = None) -> str:
    """Base resolve URL for RadixArk/Qwen4-35B-A3B-Dflash2."""
    return base_url(endpoint, repo=QWEN4_REPO, revision=QWEN4_REVISION)


QWEN4_FILES = (
    ("config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    ("model.safetensors", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
)
QWEN4_DOWNLOAD_GB = 0.79
QWEN4_PACK_GB = 0.22
QWEN4_PACK_NAME = "qwen4-35b-a3b-dflash2.q4_0.pack"
QWEN4_PACK_BYTES = 405419008
QWEN4_PACK_SHA256 = "b7db0283da0ac68ee28a338876ca71216af285f958b65a2e5af6d4352d6d0476"
QWEN4_CONVERTED_NAME = "qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
QWEN4_CONVERTED_BYTES = 222655488
QWEN4_CONVERTED_SHA256 = "af02d7e35c0f6f48124096cd695a823e15ae10e3c3770e63493dc8475ab946c3"
# Packs built before 0.2.37 omit `cfg causal 1` in the DF2P index header; tensor payloads are byte-identical,
# so already-installed packs remain valid while freshly packed output must match the new SHA-256 (#10718).
QWEN4_PACK_SHA256_ACCEPTED = (
    QWEN4_PACK_SHA256,
    "0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29",
)
QWEN4_CONVERTED_SHA256_ACCEPTED = (
    QWEN4_CONVERTED_SHA256,
    "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b",
)
QWEN4_PACK_TARGET = {"hidden": 2048, "vocab": 248320, "taps": (19, 23, 27, 31, 35)}
QWEN4_TAP = "block-input"
QWEN4_DRAFTER_MIB = {"dflash2": 580, "dflash2_selq4": 405}
QWEN4_DRAFTER_GB = {name: int(mib / 10 + 0.5) / 100 for name, mib in QWEN4_DRAFTER_MIB.items()}
_MARK_QWEN4_GEOM = b"512-wide GEMM tiles"          # engine/src/core/dflash2.cpp Qwen4 DF2P geometry check
_MARK_DRAFT_TAP = b"--draft-tap"                   # engine/src/program/generate.cpp block-input tap support
# The same pack with the selector's two codebooks as Q4_0 rows (174 MiB less in graphics memory, ~88 expert slots; draft ms, acceptance and the committed text equal: RESULTS-DF2MEM.md
# section 15). The idea and the bytes are nazeshinjite's: the community GGUF https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF (Apache-2.0) stores the codebooks
# as Q4_0, and tools/dflash2_pack.py --q4_0-selector / --convert-selector writes exactly those bytes (selector_predecessor sha256 55f70049...ffd28, selector_successor
# 3b596669...a72d2 over the tensor bytes; checked equal to the GGUF's). We host nothing: setup / Load converts the verified Q4_0 pack above on this computer
# (drafting_fetch.convert_selector, no network, a second or two); the engine reads either pack and says "selector codebooks: Q4_0 rows" when it loads the converted one.
CONVERTED_NAME = "qwen3.8-flash-next-dflash2.q4_0-selq4.pack"
CONVERTED_BYTES = 339694592
PACK_BYTES_SELQ4 = CONVERTED_BYTES
CONVERTED_SHA256 = "4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd"
_MARK_SELQ4 = b"selector codebooks: Q4_0 rows"      # text of an engine that reads such a pack (src/core/dflash2.cpp)
# The tuned drafter (round 0216, DF-SHIP; phaseA-tests/round0215/RESULTS-DF2WS.md sections 15-20): the published weights, fine-tuned by Strata on the 4-bit targets' own
# outputs and packed as the Q4_0 + Q4_0-selector pack (the same format and size as CONVERTED_NAME, so no engine change). +11.4% accepted drafts on UD-Q4_K_XL and UD-IQ4_XS-v31;
# on Metal +4.5% / +3.4% output tokens per second against the stock pack at 0.5, greedy identity 120 of 120 per set, WITH --draft-conf 0.7 (at 0.5 it is a wash, and the
# stock pack is 5% worse at 0.7: the setting belongs to the pack). It is a file Strata hosts (the repository publishes only the bf16 file).
# Apache-2.0, modified by Strata: data/dflash2-tuned/ (LICENSE, NOTICE.md) ships with Strata and is copied beside the file when it is fetched.
TUNED_NAME = "qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"
TUNED_BYTES = 339694592
TUNED_SHA256 = "4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c"
TUNED_GB = 0.34
# The same tuned weights for an engine that reads only the bf16 selector codebooks (the SYCL 0.2.11 engine refuses the Q4_0-selector pack above): the Q4_0 pack of tools/dflash2_pack.py
# --q4_0 (the tool reproduces the stock Arc pack cda40d62... exactly from the stock weights). Its own name, size and SHA-256; the feed lists it for ["sycl"] only.
TUNED_BF16_NAME = "qwen3.8-flash-next-dflash2.strata1.q4_0-bf16sel.pack"
TUNED_BF16_BYTES = 522458112
TUNED_BF16_SHA256 = "34ca17fee701ff088b6069acc35a26661d237953f5d114be0a3f7dae3ec5cda9"
TUNED_BF16_GB = 0.52
#: Where it is hosted (owner 11-06, recommendation of the coordinator): a GitHub release asset of Niko1221/Strata, listed in the signed feed (strata-feed.json, feed key 5d1bc23a) as a
#: `drafters` entry (packaging/feed_tool.py pack-drafter, build-feed --drafters), so the app gets the feed's signature, offline handling and updates the same way as engine packages.
#: The entry's url is relative to the feed (flat release assets); the size and SHA-256 above are pinned in the code as well, so the feed can move the file but never swap its bytes.
#: Written alternative, not implemented: a Hugging Face repository under the owner's account (a resolve address of the pinned commit), fetched with the
#: same pins; it would need the one address below and loses the feed's signature.
TUNED_FEED_MEMBER = "drafters"
TUNED_BACKEND = "metal"                          # the engine family the feed entry must list
TUNED_URL_ENV = "STRATA_DFLASH2_TUNED_URL"       # tests and mirrors: a direct address (https, file:) of the same pinned bytes, instead of the feed
TUNED_LICENCE_FOLDER = "data/dflash2-tuned"        # LICENSE (Apache-2.0) and NOTICE.md, shipped in data/ with the draft vocabularies
TUNED_BASE = "incoai/Qwen3.8-Flash-Next-DFlash2 revision a22a1744e85c17364dcc54a6a420af7135d4c7f6"
LEGACY_PACK_NAME = "qwen3.8-flash-next-dflash2.q8.pack"      # what Strata 0.2.9 test builds packed: still used when it is the one on disk
VRAM_GB = DRAFTER_GB["dflash2"]   # graphics memory with the MTP layer not loaded and the bf16-selector pack: 890 MiB (RESULTS-DF2MEM.md); vram_gb() has the true figure for this computer
FOLDER = "dflash2"           # under the model data folder, next to ``mtp``
SPEC_WINDOW = 6              # --spec with DFlash2: the widest window of drafted words per round (measured best on Blackwell; the engine caps it per card)
WIDE_WINDOW = 8              # --spec on the two card classes whose engine cap (include/strata/core/draft_cap.hpp dflash2_auto_cap) is 8: Strix Halo and Blackwell cc 12.0 with >= 48 GB (window_for). The engine only ever lowers --spec to its cap, so every other card keeps SPEC_WINDOW
MTP_WINDOW = 4               # the MTP's usual --spec: the window it runs when DFlash2 falls back to it, unless the config names another
DRAFT_CONF = 0.35            # --draft-conf with DFlash2: the window ends where the chance that every draft so far holds falls below this (the card holds most experts)

# --draft-conf by how many expert slots the card holds once the drafter is on.  THE UNIT IS THE ENGINE'S SLOT (the "expert cache N slots" line of its log, one slot
# averaging 1.95 MiB of IQ3_S): an explicit --expert-cache N is a budget of N x the largest blob (2.54 MiB), which the engine turns into about 1.3 N slots
# (measured N = 300 .. 12,000 -> 384 .. 15,667 slots, ratio 1.28 .. 1.31; EXPERT_CACHE_SLOTS_PER_N below).
# Measured with DFlash2 ALONE (no MTP layer loaded: the drafter is the only one, as it is by default now) against the MTP at spec 4, equal VRAM, l620 mimic,
# IQ3_S, 6-turn chat with a rewind + 4 cold prompts, 300 greedy tokens, prompt cache 6, 3 paired rounds (RESULTS-DF2MEM.md section 12).  Gain over MTP by
# confidence 0.35 / 0.5 / 0.65 / 0.8 / 0.9, at the DFlash2 engine's slot count:
#     1,383 slots:  -4.2 / +3.1 / +7.1 / +9.3 / +8.7%      3,337:  -1.8 / +4.3 / +7.1 / +7.7 / +5.8%      6,629:  -0.5 / +3.6 / +6.9 / +5.2 / +2.6%
#     9,248 slots:  -0.5 / +5.9 / +3.9 / +2.6 / -0.1%      15,766:  +4.9 / +5.6 / +3.5 / -0.6 / -6.5%      (0.5 and 0.35 are level there: 3 of 3 pairs each)
# The older table here (DFlash2 +0.2 .. -10% against the MTP) charged the MTP layer's VRAM to the DFlash2 engine.
# Steps, rounded: the more experts come over PCIe, the dearer a row, the shorter the window should be.
CONF_STEPS = ((12000, 0.35), (7500, 0.5), (3000, 0.7), (0, 0.8))      # (engine slots at least, --draft-conf)
EXPERT_CACHE_SLOTS_PER_N = 1.3   # an explicit --expert-cache N holds about this many engine slots per N on the IQ3_S pack (1.28 at N = 1,000 .. 1.31 at N = 12,000)
MAX_SLOTS = 24576            # every (layer, expert) pair of Qwen3.8-Flash-Next
# A backend whose card class was measured on its own has ONE value that replaces the slot steps (they were calibrated on CUDA cards with 300 to 9,300 slots):
# Intel Arc (SYCL, A750 with 298 expert slots, IQ3_XXS, serve sweeps with suffix drafting on): 0.6 was the best of 0.35 / 0.6 / 0.8 and the other two lost 4 to 10%
# (RESULTS-DF2SYCL.md sections 6-8).
# Metal (M5 Max 128 GB, UD-Q4_K_XL, all experts mapped: the expert-cache slot count the CUDA steps read means nothing there), greedy 300 tokens, serve path, fresh engine per run,
# DFlash2 --spec 6 against MTP --spec 2, 3 interleaved rounds x 2 reps, six request kinds (phaseA-tests/round0215/RESULTS-MAC-OUT.md): conf 0.35 / 0.5 / 0.6 = +10.0 / +14.3 / +12.4% over all
# six kinds (0.5 faster than MTP on every kind in 3 of 3 rounds; the slot rule would have written 0.8 for the Mac's --expert-cache 64).
BACKEND_CONF = {"sycl": 0.6, "metal": 0.5}
# Large-VRAM Blackwell (cc 12.0 = sm_120, at least 48 GB: l620's RTX PRO 5000 72 GB; NOT the DGX Spark, sm_121, and not a consumer card under 48 GB, which were not measured): a window of 8 for every
# set (the engine cap is 8 there too, set-independent: window 8 alone at conf 0.35 was +0.5% on IQ3_S) and, for IQ3_S only (SetDefault.big_blackwell_conf in SET_DEFAULTS, owner/coordinator 11-08),
# conf 0.55. 11-08 sweep (phaseA-tests/df2r2/RESULTS-CONF.md), IQ3_S, 36 requests, 300 greedy tokens, 5 interleaved pairs against conf 0.35 / window 6: +2.4%, 5 of 5 pairs faster, output identical
# (conf 0.55 alone +1.1%). Only where every expert is resident (the first CONF_STEPS step), the case that was measured; the other sets on that card were not measured and keep 0.35.
BIG_CARD_BYTES = 48_000_000_000     # "48 GB" the way cards are sold (a 48 GB card reports about 47.5 GiB); the engine's kDflash2BigCardBytes is the same number
BLACKWELL_W8_BYTES = 15_000_000_000 # 15 GB line: RTX 5080 (16 GB), RTX 5090 (32 GB), RTX PRO 5000 (72 GB); engine's kDflash2BlackwellW8Bytes


@dataclass(frozen=True)
class TunedPack:
    """One tuned file: ``key`` is what SetDefault.pack names (``selq4`` = Q4_0 selector codebooks, the CUDA / HIP / Metal engines; ``bf16sel`` = bf16 selector codebooks, the SYCL engine)."""
    key: str
    name: str
    size: int
    sha256: str
    gb: float
    selector_q4: bool


def tuned_pack(variant: str | None = None) -> TunedPack:
    """The pin of a tuned file, read from the module's constants at call time."""
    if variant == "bf16sel":
        return TunedPack("bf16sel", TUNED_BF16_NAME, TUNED_BF16_BYTES, TUNED_BF16_SHA256, TUNED_BF16_GB, False)
    return TunedPack("selq4", TUNED_NAME, TUNED_BYTES, TUNED_SHA256, TUNED_GB, True)


@dataclass(frozen=True)
class SetDefault:
    """What Auto does for one model set on one engine family. ``drafter``: ``dflash2`` or ``mtp``. ``tuned``: DFlash2 starts with Strata's tuned pack (TUNED_NAME) where the pack is here and
    ``where`` holds. ``tuned_conf``: the ``--draft-conf`` that goes with the tuned pack, or None = the backend's OWN conf stays (CONF_STEPS / BACKEND_CONF: only the pack changes). ``where``:
    "" always (Metal); "resident" CUDA with every expert resident = the card the first CONF_STEPS step (conf 0.35) is for, or a shared-memory chip (sm_121, the Spark class); "gfx1151" Strix Halo;
    "arc_a" Intel Arc A-series (the class the A750 stands for). ``pack``: which tuned file (tuned_pack): ``selq4`` or, for the SYCL engine, ``bf16sel``."""
    drafter: str
    tuned: bool = False
    tuned_conf: float | None = None
    where: str = ""
    pack: str = "selq4"
    big_blackwell_conf: float | None = None     # the ``--draft-conf`` on the large-VRAM Blackwell class (big_blackwell: cc 12.0, >= 48 GB) with the tuned pack, for the sets measured there; None = the backend's own conf


#: Per (engine family, set) defaults, measured. THE ONE TABLE to switch a set either way. The set is the model_name without its "qwen3.8-flash-next-" prefix.
#: METAL (M5 Max, RESULTS-MAC-OUT.md / RESULTS-MAC-INT.md / RESULTS-DF2WS.md): DFlash2 --spec 6 over MTP --spec 2 is +12.7% on UD-Q4_K_XL and +9.2% on UD-IQ4_XS-v31 (5 interleaved pairs);
#: the tuned pack at conf 0.7 adds +4.5% / +3.4% over the stock pack at 0.5 (6 pairs per set, greedy identity 120/120). IQ3_S stays on the MTP until the owner says otherwise; to switch it:
#: ("metal", "iq3_s"): SetDefault("dflash2") (the stock pack at conf 0.5; the Mac setup then fetches the drafter for it too).
#: CUDA / HIP (owner 11-06 ~10:00; RESULTS-DFVAL.md, tuned pack at the box's CURRENT conf against the stock pack, 3 interleaved rounds, 24 requests an arm and round; DFlash2 is already their
#: Auto drafter, so only the pack changes and the conf stays what CONF_STEPS / the card class give): ONLY the cells that were measured are enabled:
#:   cuda "resident" (conf 0.35): IQ3_S l620 (RTX PRO 5000) x1.021 (3/3 rounds) and DGX Spark x1.032 / x1.048 (3/3, two runs); UD-IQ4_XS-v31 DGX Spark x1.050 (3/3). CUDA ids identical.
#:   hip gfx1151 (Strix Halo, conf 0.35): IQ3_S x1.037, UD-Q4_K_XL x1.043, UD-IQ4_XS x1.045 (3/3 each; the text differs by window length on HIP, as with any conf change); UD-IQ4_XS-v31 x1.046 (setup's config, budget 38, 3 rounds, 3/3: agent 1.075, chat 1.013, code 1.073, creative 1.030, json 1.066, tool 1.055).
#: SYCL / Intel Arc (owner 11-06 ~11:30 "Yes for Arc"; DF-VAL, A750 8 GB on p1006, SYCL 0.2.11, IQ3_XXS, 3 rounds, against the stock pack at Arc's 0.6 = 18.8 tok/s): the bf16-selector tuned pack
#: at 0.6 x1.054 (3/3 rounds), at 0.5 x1.063; MTP x0.995; the stock pack against itself x1.011. The SYCL engine refuses the selq4 pack, so Arc has its OWN file (``pack`` "bf16sel", TUNED_BF16_*)
#: and keeps BACKEND_CONF["sycl"] = 0.6. ONLY IQ3_XXS, the measured set; every other Arc set stays on the stock pack until it is measured.
#: NOT enabled: a 12 GB / streaming card (the CONF_STEPS 0.8 step: P2003 is still being measured), gfx1201 / R9700 (the DFlash2 prompt stall is open), SYCL / Arc (untested), several cards (not measured),
#: and the sets nobody measured on that platform (CUDA UD-Q4_K_XL, CUDA UD-IQ4_XS): each is one more line here once DF-VAL has the cell.
SET_DEFAULTS = {
    ("metal", "unsloth-ud-q4_k_xl"): SetDefault("dflash2", True, 0.7),
    ("metal", "unsloth-ud-iq4_xs-v31"): SetDefault("dflash2", True, 0.7),
    ("metal", "iq3_s"): SetDefault("mtp"),
    ("cuda", "iq3_s"): SetDefault("dflash2", True, None, "resident", big_blackwell_conf=0.55),
    ("cuda", "unsloth-ud-iq4_xs-v31"): SetDefault("dflash2", True, None, "resident"),
    ("hip", "iq3_s"): SetDefault("dflash2", True, None, "gfx1151"),
    ("hip", "unsloth-ud-q4_k_xl"): SetDefault("dflash2", True, None, "gfx1151"),
    ("hip", "unsloth-ud-iq4_xs"): SetDefault("dflash2", True, None, "gfx1151"),
    ("hip", "unsloth-ud-iq4_xs-v31"): SetDefault("dflash2", True, None, "gfx1151"),
    ("sycl", "iq3_xxs"): SetDefault("dflash2", True, None, "arc_a", "bf16sel"),
}
#: Per (engine family, set, card class) defaults for a class of CARD, read from the same slot count the confidence reads (owner 11-06 ~15:30 "1 yes"). Today one class: "streaming" = a CUDA card whose
#: engine slots are under the last-but-one CONF_STEPS step (3000), i.e. the step that gives conf 0.8: the 12 GB class (P2003, RTX 3060), where the experts stream and IQ3_S runs from the file cache.
#: A class entry beats the (backend, set) entry above for the cards of its class and changes nothing for any other card; ONE REMOVABLE ENTRY PER SET:
#:   IQ3_S -> Auto is the MTP: on the 12 GB card with the file cache the MTP beats DFlash2 by 12-44% (RTX2 t4b), DF-VAL saw up to 3.1x.
#:   UD-IQ4_XS-v31 -> Auto is DFlash2 with the tuned selq4 pack at the class's CURRENT conf (0.8, unchanged): with RTX2's file-tier fix (unbuffered reads) DFlash2 beats the MTP by about 6.5% (t8, 3 starts:
#:   agent +14.2%, code +12.9%, chat +7.3%, tool +2.1%, json -3.5%); DF-VAL, forced-fast: tuned at 0.8 x1.037 against the stock pack. THIS ENTRY DEPENDS ON RTX2's FILE-TIER FIX BEING IN THE SAME RELEASE.
#: Other sets on that class: unchanged (the general rule). Anything chosen by name (a saved "drafting", `--drafting`, the app's dropdown) wins over both.
CLASS_DEFAULTS = {
    ("cuda", "iq3_s", "streaming"): SetDefault("mtp", where="streaming"),
    ("cuda", "unsloth-ud-iq4_xs-v31", "streaming"): SetDefault("dflash2", True, None, "streaming"),
}
MODEL_PREFIX = "qwen3.8-flash-next-"

#: Cards where Auto starts the MTP instead of DFlash2 (owner 11-06 ~10:30), keyed (engine family, first architecture); the value is why. ONE ENTRY, delete it to put Auto back.
#: gfx1201 (RX 9070 / R9700 class): the open DFlash2 PROMPT STALL, 11 of 50 engines on 0.2.11 never got past the prompt, until PE-RDNA4's fix lands. Only Auto is affected: DFlash2 chosen
#: by name (the Drafting step, the app's dropdown, `--drafting dflash2`, a saved "drafting": "dflash2") still starts DFlash2, and every other card and platform is unchanged.
AUTO_MTP = {("hip", "gfx1201"): "the DFlash2 prompt stall (11 of 50 engines on 0.2.11); PE-RDNA4's fix is pending"}
#: Cards where Auto starts the MTP because it MEASURED faster than DFlash2 there (not a fault: DFlash2 named by the person still runs, and it may still stand in for a missing
#: MTP layer). Keyed like AUTO_MTP; a card-class entry (CLASS_DEFAULTS, e.g. the 12 GB streaming class's measured DFlash2 for UD-IQ4_XS-v31) still wins over this.
#: sm_86 (RTX 30 / A-series), MEASURED 2026-12-15 on boston's RTX A6000 sized to 24 GB (--vram-reserve-mib 24576, ~8.7K slots, conf 0.5 as the Control writes it), engine 0.1.81 (X'' fb649f5f43),
#: Flash-Next GSQ-RCO IQ3_S, 256 tokens, 3 interleaved rounds: decode at a 4K prompt MTP 86.9 / DFlash2 80.0 tok/s (x0.92; at conf 0.35 87.1 / 73.1), at 1K equal (no drafts there);
#: greedy ids identical with pinned flags. The support table's "slower" for sm_86 (_SLOWER) said the same; Auto did not follow it until now.
#: Keyed (engine family, first architecture, set): only the set that was measured; and only on a card whose memory is known and that is NOT of the streaming class (the measurement was a
#: resident card: ~8.7K slots); a card with no memory signal keeps the general rule.
AUTO_MTP_FASTER = {("cuda", "sm_86", "iq3_s"): "the MTP decoded faster than DFlash2 on an RTX A6000 at 24 GB (4K prompt: 86.9 against 80.0 tok/s)"}


def set_of(model_name: str | None) -> str:
    """The set a run config's model_name names: ``qwen3.8-flash-next-unsloth-ud-q4_k_xl`` is ``unsloth-ud-q4_k_xl``."""
    name = str(model_name or "").strip().lower()
    return name[len(MODEL_PREFIX):] if name.startswith(MODEL_PREFIX) else name


def default_for(backend: str | None, model_name: str | None) -> SetDefault | None:
    """The measured default of this set on this engine family (SET_DEFAULTS), or None when it was not decided (the general rule applies)."""
    return SET_DEFAULTS.get((str(backend or "").strip().lower(), set_of(model_name)))


def tuned_entry(backend: str | None, model_name: str | None) -> SetDefault | None:
    """The table entry when this set on this engine family uses the tuned pack at all (whether THIS card qualifies is tuned_applies)."""
    entry = default_for(backend, model_name)
    return entry if entry is not None and entry.drafter == "dflash2" and entry.tuned else None


def tuned_variant(backend: str | None, model_name: str | None) -> str | None:
    """Which tuned file this set on this engine family uses (``selq4`` / ``bf16sel``), or None: no tuned entry."""
    entry = tuned_entry(backend, model_name)
    return entry.pack if entry is not None else None


def tuned_conf_for(backend: str | None, model_name: str | None) -> float | None:
    """The ``--draft-conf`` the tuned pack runs at for this set (Metal 0.7), or None: no tuned entry, or the entry keeps the backend's own conf."""
    entry = tuned_entry(backend, model_name)
    return entry.tuned_conf if entry is not None else None


def first_arch(archs: Any) -> str:
    first = [archs] if isinstance(archs, str) else list(archs or [])
    return str(first[0]).strip().lower() if first else ""


def streaming_class(backend: str | None, archs: Any = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> bool:
    """Is this a CUDA card of the 12 GB / streaming class: the one card's memory is known (or the person gave an --expert-cache) and slots_of() is under the last-but-one CONF_STEPS step, so the
    confidence is the last step's (0.8)? The Spark (one memory pool) and several cards are not."""
    if str(backend or "").strip().lower() != "cuda" or first_arch(archs) == "sm_121":
        return False
    slots = slots_of(list(args or []), vram_mib)
    return slots is not None and slots < CONF_STEPS[-2][0]


def class_entry(backend: str | None, model_name: str | None, archs: Any = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> SetDefault | None:
    """The CLASS_DEFAULTS entry that holds for this start (the set on this engine family and the card's class), or None."""
    key = (str(backend or "").strip().lower(), set_of(model_name), "streaming")
    entry = CLASS_DEFAULTS.get(key)
    if entry is not None and streaming_class(backend, archs, args=args, vram_mib=vram_mib):
        return entry
    return None


#: The owner (2026-12-15, 0.2.32, "Auto = DFlash2 + menu"): the cards where Auto starts DFlash2 for the Coder (NAMED_ONLY_FAMILIES), keyed (engine family, first architecture) like
#: AUTO_MTP. Only the cards it was MEASURED faster on (decode, the same greedy answer): #5240 (RTX 4090, 45/45 agent tasks, +21-37% decode) and the 2026-12-15 Control-argv A/B
#: (phaseA-tests/pr0232/quants/coder_ab/). Every other card keeps the MTP under Auto; DFlash2 by name still runs the Coder everywhere DFlash2 runs.
AUTO_DFLASH2_NAMED = {("cuda", "sm_89"): "RTX 4090: DFlash2 measured faster than the MTP", ("cuda", "sm_120"): "RTX 50: DFlash2 measured faster than the MTP"}


def auto_dflash2_named(backend: str | None, archs: Any = None, model_name: str | None = None, family: str | None = None) -> bool:
    """Does Auto start DFlash2 for this named-only model (the Coder) on this card (AUTO_DFLASH2_NAMED)?"""
    named_only = (family is not None and family.lower() in NAMED_ONLY_FAMILIES) or (family is None and bool(model_name and _NAMED_ONLY_NAME.match(str(model_name))))
    return named_only and (str(backend or "").strip().lower(), first_arch(archs)) in AUTO_DFLASH2_NAMED


def auto_mtp_only(backend: str | None, archs: Any = None) -> bool:
    """Is this card one where Auto starts the MTP (AUTO_MTP)? Auto only: a DFlash2 asked for by name is not looked at here."""
    return (str(backend or "").strip().lower(), first_arch(archs)) in AUTO_MTP


def auto_mtp_faster(backend: str | None, archs: Any = None, model_name: str | None = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> bool:
    """Does Auto start the MTP for this set on this card because it measured faster there (AUTO_MTP_FASTER)? Only with a known card memory and outside the streaming class. Auto only."""
    if (str(backend or "").strip().lower(), first_arch(archs), set_of(model_name)) not in AUTO_MTP_FASTER:
        return False
    slots = slots_of(list(args or []), vram_mib)
    return slots is not None and not streaming_class(backend, archs, args=args, vram_mib=vram_mib)


def tuned_applies(backend: str | None, model_name: str | None, archs: Any = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> bool:
    """Does THIS start use the tuned pack? The set has a tuned entry and the entry's ``where`` holds, read from the signals the confidence already reads: CUDA "resident" = the engine slots of
    slots_of() (the person's --expert-cache, else the one card's memory ``vram_mib``) reach the first CONF_STEPS step (the step that gives 0.35), or the chip is the Spark (sm_121: one
    pool of memory, vram_mib is None by design); "gfx1151" = the first architecture is Strix Halo. A card whose memory is not known (several cards, a driver that does not answer) is not
    resident. Nothing here looks at the disk or the network."""
    klass = class_entry(backend, model_name, archs, args=args, vram_mib=vram_mib)
    if klass is not None:
        return klass.drafter == "dflash2" and klass.tuned          # the card class has its own rule for this set
    entry = tuned_entry(backend, model_name)
    if entry is None:
        return False
    if entry.where == "":
        return True
    arch = first_arch(archs)
    if entry.where == "gfx1151":
        return arch == "gfx1151"
    if entry.where == "arc_a":
        return arch == "arc_a"
    if entry.where == "resident":
        if arch == "sm_121":
            return True
        slots = slots_of(list(args or []), vram_mib)
        return slots is not None and slots >= CONF_STEPS[0][0]
    return False


SLOT_MIB = 1.95              # one expert slot of Qwen3.8-Flash-Next IQ3_S: the engine's "46.84 GiB for 24576 slots" (l620) and 23.87 GiB for 12570 (R9700)
SLOT_BASE_MIB = 3800         # dense weights and the engine's fixed buffers beyond vram_fit's own terms, from the R9700 start (128K context, 12570 slots on 32 GiB); it holds the draft layer's
                             # allowance, which is the DFlash2's own now that it is the only drafter (expected_slots takes nothing more off)
SLOT_RESERVE_MIB = 700       # the engine's default --vram-reserve-mib
DEFAULT_CONTEXT = 131072     # --max-context when the arguments name none (the 128K default)

#: model families (strata launch --family) the drafter was trained for and measured on: Qwen3.8-Flash-Next, its Gyro build and Unsloth's quantizations of the same weights
#: (UD-IQ4_XS, UD-Q4_K_XL...; DFlash2 numbers measured on UD-Q4_K_XL on Strix, R9700 and M5 Max). Not Swift (UkisAI's fine-tune), Coder (ISTA-DASLab's coding version) or NVFP4:
#: no DFlash2 acceptance numbers for them, they start the MTP.
SUPPORTED_FAMILIES = ("qwen", "gyro", "unsloth")
#: The model_name setup.py (and metal/setup_mac.py) write: f"{family name}-{model.lower()}": qwen3.8-flash-next-iq3_s, qwen3.8-flash-next-gyro-gyro-s,
#: qwen3.8-flash-next-unsloth-ud-q4_k_xl. (Coder is qwen3.8-flash-next-coder-iq1_m, NVFP4 qwen3.8-flash-next-nvfp4-nvfp4: neither matches.) Mirrored in
#: app/host/server/native-settings.mjs; tests/drafting.test.mjs keeps the two the same.
_SUPPORTED_NAME = re.compile(r"^qwen3\.8-flash-next(-gyro-[a-z0-9._-]+|-unsloth-[a-z0-9._-]+|-(q|iq|tq)\d[a-z0-9_.]*)?$", re.IGNORECASE)


#: #5240: models DFlash2 runs on only when the person chooses it by name (Auto keeps the MTP): the Coder (ISTA-DASLab's coding version of the same weights,
#: 256 of the 512 experts). Reporter's numbers (RTX 4090, stock pack): the same 45/45 agent tasks, 414 against 274 tasks an hour, decode +21-37%.
NAMED_ONLY_FAMILIES = ("coder",)
_NAMED_ONLY_NAME = re.compile(r"^qwen3\.8-flash-next-coder-[a-z0-9._-]+$", re.IGNORECASE)


def supported_model(model_name: str | None = None, family: str | None = None, *, named: bool = False,
                    pack: str | Path | None = None) -> bool:
    """DFlash2 is for Qwen3.8-Flash-Next only: by family when it is known (the Terminal), else by the run config's model name. ``named``: DFlash2 is the
    person's own choice, which also takes the Coder (NAMED_ONLY_FAMILIES, #5240). ``pack``: the run config names its own drafter file (custom_pack), which is
    the person's assertion that this is the drafter for this model: the family gate does not apply (the pack's own ``cfg`` lines carry the geometry the engine
    reads, so what can run it is the engine's answer, not a name)."""
    if pack:
        return True
    if family is not None:
        return family.lower() in SUPPORTED_FAMILIES or (named and family.lower() in NAMED_ONLY_FAMILIES)
    return bool(model_name and (_SUPPORTED_NAME.match(str(model_name)) or (named and _NAMED_ONLY_NAME.match(str(model_name)))))


# --------------------------------------------------------------------------------------------------- the model file itself
#
# A run config whose model_name does not match _SUPPORTED_NAME (a renamed file, a hand-written config, a feed model under its own name, no name at all) used to start the MTP with
# no word said, also when the file is Qwen3.8-Flash-Next and DFlash2 was the default for it. What decides now is what the file is: the architecture, the layer count, the hidden
# size and the vocabulary size in its GGUF header against what the drafter pack records (its ``cfg hidden / vocab / taps`` lines, tools/dflash2_pack.py).

TARGET_ARCH = "qwen4exp"                                    # general.architecture of the Qwen3.8-Flash-Next GGUFs (tools/gguf_writer.py)
#: What the drafter pack was made for, used when no pack is on this computer yet to read it from: ``cfg hidden 2560``, ``cfg vocab 248320``, ``cfg taps 5,15,25,35,45``
#: (the layers of the target it reads; the model needs more layers than the last tap).
PACK_TARGET = {"hidden": 2560, "vocab": 248320, "taps": (5, 15, 25, 35, 45)}
#: The model name a file that fits is treated as (the plain family name: no quantization, so no per-quantization table entry applies).
FILE_FITS_AS = "qwen3.8-flash-next"
#: Names the DFlash2 exclusions above stand for (Coder, NVFP4, Swift): a file under such a name stays out whatever its header says.
_EXCLUDED_NAME = re.compile(r"coder|nvfp4|swift", re.IGNORECASE)
_GGUF_HEAD = 1 << 20                                        # bytes of a GGUF read for its header (the keys are in the first few KB; the vocabulary's words are never read)
_PACK_HEAD = 1 << 16
_GGUF_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_facts(path: Any) -> dict[str, Any] | None:
    """What a GGUF file says about itself, from its first megabyte: ``arch`` (general.architecture), ``layers`` (<arch>.block_count), ``hidden`` (<arch>.embedding_length) and
    ``vocab`` (the number of tokenizer.ggml.tokens, read from the array's header: the words are not read). A part that is not there is None; None when the file is not a GGUF
    or cannot be read."""
    try:
        with open(path, "rb") as f:
            head = f.read(_GGUF_HEAD)
    except (OSError, TypeError, ValueError):
        return None
    if len(head) < 24 or head[:4] != b"GGUF":
        return None
    facts: dict[str, Any] = {"arch": None, "layers": None, "hidden": None, "vocab": None}
    try:
        pos = 16
        (n_kv,) = struct.unpack_from("<Q", head, pos)
        pos += 8
        for _ in range(min(n_kv, 4096)):
            (klen,) = struct.unpack_from("<Q", head, pos)
            pos += 8
            key = head[pos:pos + klen].decode("utf-8", "replace")
            pos += klen
            (vtype,) = struct.unpack_from("<I", head, pos)
            pos += 4
            if vtype == 8:                                  # a string
                (slen,) = struct.unpack_from("<Q", head, pos)
                pos += 8
                if key == "general.architecture":
                    facts["arch"] = head[pos:pos + slen].decode("utf-8", "replace")
                pos += slen
            elif vtype in (4, 5) and (key.endswith(".block_count") or key.endswith(".embedding_length")):
                (value,) = struct.unpack_from("<I" if vtype == 4 else "<i", head, pos)
                facts["layers" if key.endswith(".block_count") else "hidden"] = value
                pos += 4
            elif vtype in _GGUF_SCALAR:
                pos += _GGUF_SCALAR[vtype]
            elif vtype == 9:                                # an array: element type, count
                etype, count = struct.unpack_from("<IQ", head, pos)
                pos += 12
                if key == "tokenizer.ggml.tokens":
                    facts["vocab"] = count
                    break                                   # the words follow: everything wanted comes before them
                if etype in _GGUF_SCALAR:
                    pos += count * _GGUF_SCALAR[etype]
                elif etype == 8:                            # #6695: string arrays (general.tags, general.languages) before <arch>.block_count
                    if count > (len(head) - pos) // 8:
                        break
                    for _ in range(count):
                        (slen,) = struct.unpack_from("<Q", head, pos)
                        pos += 8 + slen
                        if pos > len(head):
                            break
                else:
                    break                                   # nested arrays before the tokens: not looked into
            else:
                break
            if pos > len(head):
                break
    except (struct.error, ValueError, OverflowError, MemoryError):        # a damaged header: no answer
        return None
    return facts if facts["arch"] else None


#: The model_name setup writes for a set of each family (setup.py's family names): f"{name}-{model.lower()}". Coder, Swift and NVFP4 are left out on purpose (no DFlash2 numbers).
_SET_NAME_PREFIX = {"qwen": "qwen3.8-flash-next", "unsloth": "qwen3.8-flash-next-unsloth", "gyro": "qwen3.8-flash-next-gyro"}
_known_names: dict[tuple[str, int, int], str | None] = {}


def known_name_of_file(args: list[Any]) -> str | None:
    """The model_name setup would have written for the file in --native when its header is EXACTLY one set of data/gguf_fingerprints.json (strata_control/models.py known_set_by_header: tensor count,
    payload bytes and expert formats over all shards; never the layout guess), so a renamed copy gets that set's table entry (tuned pack, confidence) as under its own name; None otherwise.
    Read once per file, size and time (the tensor directory of every shard is read: about a second)."""
    path = _flag_value(args, "--native")
    if not path:
        return None
    try:
        stat = Path(path).stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in _known_names:
            from strata_control import models
            found = models.known_set_by_header(path)
            prefix = _SET_NAME_PREFIX.get(found.split("/", 1)[0]) if found else None
            name = f"{prefix}-{found.split('/', 1)[1].lower()}" if prefix and found else None
            _known_names[key] = name if name and supported_model(name) else None
        return _known_names[key]
    except Exception:                                  # noqa: BLE001 - not known is the general defaults
        return None


def pack_target(data_dir: str | Path | None = None, pack: str | Path | None = None) -> dict[str, Any]:
    """What the drafter pack says it was made for (``hidden``, ``vocab``, ``taps`` from its ``cfg`` lines), else PACK_TARGET.  ``pack``: the file a run
    config names itself (custom_pack), read first: the geometry a custom drafter was made for is the one file_fit and the vocabulary check compare with."""
    want = dict(PACK_TARGET)
    candidates: list[Path] = [Path(pack)] if pack else []
    if data_dir:
        base = Path(data_dir) / FOLDER
        candidates += [base / name for name in (TUNED_NAME, TUNED_BF16_NAME, CONVERTED_NAME, PACK_NAME)]
    for candidate in candidates:
        try:
            with open(candidate, "rb") as f:
                head = f.read(_PACK_HEAD)
        except OSError:
            continue
        if len(head) < 12 or head[:4] != b"DF2P":
            continue
        (n,) = struct.unpack_from("<I", head, 8)
        for ln in head[12:12 + n].decode("utf-8", "replace").splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[0] == "cfg":
                try:
                    if parts[1] in ("hidden", "vocab"):
                        want[parts[1]] = int(parts[2])
                    elif parts[1] == "taps":
                        want["taps"] = tuple(int(x) for x in parts[2].split(","))
                except ValueError:
                    pass
        break
    return want


def file_fit(args: list[Any], data_dir: str | Path | None = None, pack: str | Path | None = None) -> str:
    """Is the model file in the engine arguments (``--native``) the one the drafter pack was made for? ``fits`` (Qwen3.8-Flash-Next's architecture, the pack's hidden size and
    vocabulary, more layers than the last tap), ``family`` (the same architecture, other sizes: a different model of that family), ``other`` (another architecture) or
    ``unknown`` (no file in the arguments, not a GGUF, or not readable).  ``pack``: the file a run config names itself, whose ``cfg`` lines are what the file is
    compared with (pack_target)."""
    path = _flag_value(args, "--native")
    facts = gguf_facts(path) if path else None
    if not facts:
        return "unknown"
    if facts["arch"] != TARGET_ARCH:
        return "other"
    want = pack_target(data_dir, pack)
    if facts["hidden"] == want["hidden"] and (facts["layers"] or 0) > max(want["taps"]) and facts["vocab"] in (None, want["vocab"]):
        return "fits"
    return "family"


def _here(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > (1 << 20)
    except OSError:
        return False


def pack_complete(path: str | Path, expected_bytes: int) -> bool:
    try:
        p = Path(path)
        return not p.is_symlink() and p.is_file() and p.stat().st_size == expected_bytes
    except OSError:
        return False


def target_path(data_dir: str | Path) -> Path:
    """Where a fetch writes the Q4_0 pack."""
    return Path(data_dir) / FOLDER / PACK_NAME


def converted_path(data_dir: str | Path) -> Path:
    """Where setup / Load writes the pack with the Q4_0 selector (beside the Q4_0 pack it was made from)."""
    return Path(data_dir) / FOLDER / CONVERTED_NAME


def tuned_path(data_dir: str | Path, variant: str | None = None) -> Path:
    """Where the tuned drafter lives (next to the stock packs); ``variant``: selq4 (default) or bf16sel."""
    return Path(data_dir) / FOLDER / tuned_pack(variant).name


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def converted_ok(data_dir: str | Path | None, *, size: int | None = None, sha256: str | tuple[str, ...] | None = None, name: str | None = None) -> bool:
    """Is the converted pack here and exactly the pinned bytes? A file of another size is refused at once; the SHA-256 (about a second) is checked when the
    file is new to us, and the answer is kept in a small marker beside it (size, time, hash) so a start reads one tiny file, not 340 MB. A missing, short,
    changed or corrupt file is simply "no": the Q4_0 pack with the bf16 selector is used. Reads only; nothing is written when the marker cannot be.
    ``sha256`` may be a single hex digest or a tuple of accepted digests."""
    if not data_dir:
        return False
    want_size = CONVERTED_BYTES if size is None else size
    want_sha = CONVERTED_SHA256 if sha256 is None else sha256
    accepted = (want_sha,) if isinstance(want_sha, str) else want_sha
    path = Path(data_dir) / FOLDER / (name or CONVERTED_NAME)
    try:
        stat = path.stat()
        if not path.is_file() or stat.st_size != want_size:
            return False
        marker = path.with_name(path.name + ".ok")
        try:
            known = json.loads(marker.read_text(encoding="utf-8"))
            if known.get("size") == stat.st_size and known.get("mtime_ns") == stat.st_mtime_ns and known.get("sha256") in accepted:
                return True
        except (OSError, ValueError):
            pass
        found = sha256_of(path)
        if found not in accepted:
            return False
        try:
            marker.write_text(json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": found}), encoding="utf-8")
        except OSError:
            pass
        return True
    except OSError:
        return False


def tuned_ok(data_dir: str | Path | None, variant: str | None = None) -> bool:
    """Is the tuned drafter here and exactly the pinned bytes (size, then SHA-256 once; the answer is kept in a marker beside it, as for the converted pack)? A short,
    changed or corrupt file is simply "no": the stock pack (or the MTP) is used. ``variant``: selq4 (default) or bf16sel."""
    pin = tuned_pack(variant)
    return converted_ok(data_dir, size=pin.size, sha256=pin.sha256, name=pin.name)


def uses_tuned(backend: str | None, model_name: str | None) -> bool:
    """Does this set on this engine family have a tuned-drafter entry (SET_DEFAULTS)? Entry level: whether this card qualifies is tuned_applies()."""
    return tuned_entry(backend, model_name) is not None


_selq4: dict[tuple[str, int, int], bool] = {}


def engine_reads_selector_q4(exe: str | os.PathLike[str] | None) -> bool:
    """Does the engine program at `exe` read a pack with Q4_0 selector codebooks? Read from the file's text (it is never started for this), once per path, size
    and time. An engine that is not known (no path) or that lacks the text gets the bf16-selector pack: an older engine would read the rows as garbage."""
    if not exe:
        return False
    try:
        path = Path(exe)
        stat = path.stat()
    except (OSError, ValueError):
        return False
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _selq4:
        try:
            with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                _selq4[key] = data.find(_MARK_SELQ4) >= 0
        except (OSError, ValueError):
            _selq4[key] = False
    return _selq4[key]


def uses_selector_q4(data_dir: str | Path | None, engine: str | os.PathLike[str] | None = None) -> bool:
    """Is this computer's DFlash2 start the one with the Q4_0 selector (the converted pack, 175 MiB less)? True when the installed engine reads such a pack and the drafter is
    (or will be, at setup / Load) the Q4_0 pack it is made from; a Q8 pack an earlier Strata made is never converted. An engine that is not known: False (the larger figure)."""
    if not engine or not engine_reads_selector_q4(engine):
        return False
    if data_dir and not _here(Path(data_dir) / FOLDER / PACK_NAME) and _here(Path(data_dir) / FOLDER / LEGACY_PACK_NAME):
        return False
    return True


def engine_has_selector_q4() -> bool:
    """Does the engine installed on this computer read the Q4_0-selector pack ("selector codebooks: Q4_0 rows": CUDA, HIP and Metal engines; not the SYCL one)? Setup, Load and
    `strata drafting fetch` make that pack only then: where the engine cannot read it the 340 MB file would never be used. No engine installed yet: False (made at the next Load)."""
    return engine_reads_selector_q4(installed_engine_exe())


def vram_gb(data_dir: str | Path | None = None, engine: str | os.PathLike[str] | None = None) -> float:
    """Graphics memory of DFlash2 alone on this computer, in GB: DRAFTER_GB["dflash2_selq4"] (0.72) with the converted pack, DRAFTER_GB["dflash2"] (0.89) otherwise. The fit,
    the plan text and the slot estimates say this number."""
    return DRAFTER_GB["dflash2_selq4" if uses_selector_q4(data_dir, engine) else "dflash2"]


def installed_engine_exe(backend: str | None = None) -> Path | None:
    """The engine program of the newest installed engine component for this computer's backend (None: not found). A quick folder scan, nothing is hashed or started."""
    try:
        from strata_control import engine_component as ec
        found, _ = ec.scan(None)
        backend = (backend or detect_hardware()[0] or "").lower()   # #5109: a caller that knows the config's family passes it
        best = [c for c in found if not backend or str(c.backend).split(":")[0].lower() == backend] or list(found)
        best.sort(key=lambda c: ec._version_key(c.version), reverse=True)
        return best[0].exe if best and best[0].exe.is_file() else None
    except Exception:                                    # noqa: BLE001 - informational: an unknown engine means the larger figure
        return None


def pack_path(data_dir: str | Path, engine: str | os.PathLike[str] | None = None, *, model_name: str | None = None, backend: str | None = None, tuned: bool | None = None) -> Path:
    """The pack the engine is started with: the converted pack (Q4_0 selector) when it is here, verified, and `engine` is a program that reads it; else the Q4_0 pack, else
    a Q8 pack an earlier Strata made (no download for it), else where the Q4_0 pack will be. The tuned pack comes first where this set has one (SET_DEFAULTS), it is here and
    verified, and `engine` reads the Q4_0 selector (it is that format): the stock pack stays the fallback. `tuned`: whether this card qualifies (tuned_applies; None = the entry alone)."""
    if tuned is None:
        tuned = uses_tuned(backend, model_name)
    variant = tuned_variant(backend, model_name) or "selq4"
    if tuned and variant == "bf16sel" and tuned_ok(data_dir, variant):
        return tuned_path(data_dir, variant)                       # the bf16-selector file: any engine that runs DFlash2 reads it
    if engine is not None and tuned and variant == "selq4" and tuned_ok(data_dir) and engine_reads_selector_q4(engine):
        return tuned_path(data_dir)
    if engine is not None and converted_ok(data_dir) and engine_reads_selector_q4(engine):
        return converted_path(data_dir)
    for name in (PACK_NAME, LEGACY_PACK_NAME):
        if _here(Path(data_dir) / FOLDER / name):
            return Path(data_dir) / FOLDER / name
    # D1 (0.2.16 retest): only the smaller prepared file was copied in (an offline computer).  For an engine that reads it, it is a complete
    # drafter: the 522 MB file beside it is not needed.  (With `engine` given the line above already chose it.)
    if engine is None and converted_ok(data_dir) and engine_has_selector_q4():
        return converted_path(data_dir)
    return target_path(data_dir)


def pack_ready(data_dir: str | Path | None, pack: str | Path | None = None) -> bool:
    """Is a drafter file for this start on the computer? The stock selection for the model's data folder, or ``pack``: the exact file a run config names
    (custom_pack), whose own size, index and SHA-256 are checked (custom_pack_ok), never the pinned pack's bytes."""
    if pack is not None:
        return custom_pack_ok(pack)
    try:
        return bool(data_dir) and _here(pack_path(data_dir))
    except OSError:
        return False


_QWEN4_MODEL_RE = re.compile(r"(?:^|/)qwen4-35b-a3b(?:$|[-_.])", re.IGNORECASE)
_qwen4_df2_caps: dict[tuple[str, int, int], bool] = {}


def is_qwen4_model(model_name: str | None = None, family: str | None = None, *,
                   args: list[Any] | None = None, cfg: dict[str, Any] | None = None) -> bool:
    """Is this model Qwen4-35B-A3B (.strata or GGUF)?"""
    fam = str(family or (cfg or {}).get("family") or "").strip().lower()
    if fam in ("qwen4-35b-a3b", "qwen4exp_q4_lite", "q4_lite"):
        return True
    if model_name and _QWEN4_MODEL_RE.search(str(model_name).strip()):
        return True
    if isinstance(cfg, dict):
        if str(cfg.get("arch") or "").strip().lower() == "qwen4exp_q4_lite":
            return True
        exe_ref = str(cfg.get("exe") or "").replace("\\", "/").lower()
        if exe_ref == "component:strata-q4-lite" or exe_ref.startswith("component:strata-q4-lite/") or exe_ref.rsplit("/", 1)[-1].startswith("strata-q4-lite"):
            return True
        if cfg.get("model_name") and _QWEN4_MODEL_RE.search(str(cfg["model_name"]).strip()):
            return True
    items = [str(a) for a in (args if args is not None else ((cfg or {}).get("args") or []))]
    for flag in ("--model", "--native"):
        val = _flag_value(items, flag)
        if not val:
            continue
        base = val.replace("\\", "/").rsplit("/", 1)[-1]
        if base.lower().startswith("qwen4-35b-a3b-") or base.lower().startswith("trunk40"):
            return True
        if flag == "--native":
            facts = gguf_facts(val)
            if facts and facts.get("arch") == TARGET_ARCH and facts.get("hidden") == 2048 and facts.get("layers") in (40, 41):
                return True
    return False


def qwen4_sm_number(archs: Any) -> int | None:
    """Compute capability integer (e.g. 75, 86, 89, 120, 121) of the first CUDA architecture in `archs`, or None."""
    arch = first_arch(archs)
    if not arch:
        return None
    m = re.match(r"^(?:sm_)?(\d+)(?:\.(\d))?$", arch)
    if not m:
        return None
    val = int(m.group(1))
    if m.group(2) is not None and val < 20:
        val = val * 10 + int(m.group(2))
    return val


#: 0.2.33 (owner: everyone can select DFlash2): Pascal and Volta run Qwen4 DFlash2 on the released CUDA 12 engine (its kernels' dp4a / scalar paths below sm_80).
#: Measured by lane QUANTS (KQV, QUANTS-RESULTS.md "DFlash2 on Pascal / Volta"): Tesla P40 (sm_61) and V100 (sm_70), GSQ-RCO-Q4_K_S, greedy ids identical to MTP
#: and to plain decoding on six cases, 391 and the picture right, no OOM at 131072. Speed against MTP: P40 -16% (d16k -24%), V100 +3% short / -8% d16k.
#: Opened for DFlash2 chosen by name only: Auto stays the MTP on every Qwen4 card (choice_of), so nothing a 0.2.32 Auto start runs changes.
QWEN4_OLD_NVIDIA_SM = (60, 61, 70)


def qwen4_cuda_arch_ok(backend: str | None, archs: Any = None) -> bool:
    """Qwen4 DFlash2 CUDA architecture gate: NVIDIA CUDA sm_75+ (Turing, Ampere, Ada, Hopper, Blackwell, DGX Spark), and Pascal / Volta (QWEN4_OLD_NVIDIA_SM) on the CUDA 12 engine."""
    if str(backend or "").strip().lower() != "cuda":
        return False
    first = first_arch(archs)
    if not first:
        return True
    sm = qwen4_sm_number(archs)
    return sm is not None and (sm >= 75 or sm in QWEN4_OLD_NVIDIA_SM)


#: AMD-ONE (0.2.33): RDNA4 (gfx1200 / gfx1201), where DFlash2 is exact at every window: R9700 Ultra on the main `strata` engine, greedy ids the same as the MTP in 60 of 60
#: (round, context) pairs, windows 4 to 8.  On RDNA3 / 3.5 (RX 7900 XT, Strix Halo) a verify window of 6 or more rows gives other greedy ids (7900: --spec 6 5 of 12, --spec 8
#: 7 of 12 pairs differ; Strix Halo 3 of 8 and 10 of 10), window 4 is exact: those classes are capped (QWEN4_HIP_DF2_CLASSES).
QWEN4_HIP_DF2_ARCHS = ("gfx1200", "gfx1201")
#: Owner, 0.2.33: "make sure everyone can select DFlash2 if they want".  DFlash2 by NAME on every AMD class whose answer is the plain engine's, at the widest verify window
#: that keeps it (Auto does not change: MTP or plain, never DFlash2 on AMD).  Class -> (the archs, the widest exact DFlash2 window):
#:   gfx12 (RDNA4, R9700): 6, as before (60 of 60 pairs the MTP's ids, windows 4 to 8);
#:   gfx11 (RDNA3 / 3.5: RX 7900, gfx1100-1103, Strix gfx1150 / gfx1151): 5 (window 4: 7900 12 of 12, Strix 8 of 8; window 5: 7900 24 of 24, Strix 24 of 24, 3 rounds x d0 / d4k / d8k / d16k
#:          at conf 0.35 and 0.55; windows 6 and 8 change ids there).  Speed vs MTP S3: 7900 w5 x1.02 / x1.05 / x1.03 / x0.99, Strix w5 about x1.07 at d0, x0.97 at d16k;
#:   gfx103 (RDNA2: RX 6000, gfx1030-1032): 6 (RX 6700 XT Compact, windows 4 and 6 the MTP's ids in 48 of 48 pairs; window 8 not measured).  It loads and works but is slower than the MTP there
#:          (w6c55 x0.99 / x0.94 / x0.92 / x0.91 vs MTP S3 at d0 / d4k / d8k / d16k), and Auto on that card is plain (the spill rule): offered by name only, as everywhere on AMD.
QWEN4_HIP_DF2_CLASSES = {
    "gfx12": (("gfx1200", "gfx1201"), 6),
    "gfx11": (("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151"), 5),
    "gfx103": (("gfx1030", "gfx1031", "gfx1032"), 6),
}


def _qwen4_hip_df2_archs(archs: Any) -> list[str]:
    """The HIP archs that decide DFlash2 for Qwen4: an integrated chip (engine_component.HIP_IGPU_ARCHS) beside a card with memory of its own does not count."""
    found = [str(a).strip().lower().split(":", 1)[0] for a in ([archs] if isinstance(archs, str) else list(archs or [])) if str(a).strip()]
    try:
        from strata_control.engine_component import HIP_IGPU_ARCHS as igpu
    except Exception:                                    # noqa: BLE001
        igpu = ()
    return [a for a in found if a not in igpu] or found


def qwen4_hip_df2_window(archs: Any) -> int | None:
    """The widest DFlash2 window whose greedy ids are the plain engine's on every deciding HIP card (QWEN4_HIP_DF2_CLASSES), None where DFlash2 is not offered (an arch
    of no class, or none that can be read)."""
    found = _qwen4_hip_df2_archs(archs)
    wins = [next((w for members, w in QWEN4_HIP_DF2_CLASSES.values() if a in members), None) for a in found]
    return min(wins) if found and all(w is not None for w in wins) else None


def qwen4_arch_ok(backend: str | None, archs: Any = None) -> bool:
    """Qwen4 DFlash2 backend/architecture gate: NVIDIA CUDA sm_75+, Intel Arc SYCL, Apple silicon (Metal), or an AMD class of QWEN4_HIP_DF2_CLASSES, gated by the binary
    capability probe (engine_reads_qwen4_dflash2: a Mac engine from before MAC-DF2 has no Qwen4 geometry marker and is not offered it)."""
    be = str(backend or "").strip().lower()
    if be in ("sycl", "metal"):
        return True
    if be == "hip":
        return qwen4_hip_df2_window(archs) is not None
    return qwen4_cuda_arch_ok(be, archs)


def engine_reads_qwen4_dflash2(exe: str | os.PathLike[str] | None) -> bool:
    """Does the installed engine binary at `exe` report Qwen4 DFlash2 capability?
    - `strata` (every build; 0.2.34: the .strata tiers run on it too, no package holds `strata-q4-lite`): binary carries both `--draft-tap` and the 512-wide Qwen4 DF2P geometry loader (`512-wide GEMM tiles`).
    - `exe is None`: True (no binary to reject; hardware gate `qwen4_cuda_arch_ok` decides)."""
    if not exe:
        return True
    text = str(exe)
    try:
        from strata_control import engine_component as ec
        if ec.is_reference(text):
            resolved = ec.resolve_reference(text)
            if resolved is None:
                return True
            path = Path(resolved)
        else:
            path = Path(text)
        stat = path.stat()
    except (OSError, ValueError):
        return True
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _qwen4_df2_caps:
        return _qwen4_df2_caps[key]
    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            ok = data.find(_MARK_QWEN4_GEOM) >= 0 and data.find(_MARK_DRAFT_TAP) >= 0
    except (OSError, ValueError):
        ok = False
    _qwen4_df2_caps[key] = ok
    return ok


def installed_qwen4_engine_exe(model_name: str | None = None, backend: str | None = None,
                               components: str | Path | None = None) -> Path | None:
    """The installed Qwen4 engine binary (`strata-q4-lite` for .strata tiers on CUDA/HIP, `strata` for GGUF builds), or None."""
    try:
        from strata_control import engine_component as ec, qwen4_family, shape_engine
        be = str(backend or detect_hardware()[0] or "cuda").strip().lower()
        build = qwen4_family.build_of_model_name(model_name) or qwen4_family.default_build_for(be, components)
        program = qwen4_family.program_for(build, be)
        have = shape_engine.installed(qwen4_family.SHAPE, components)
        if have:
            cand = ec.program_path(have[-1].exe, program)
            if cand.is_file():
                return cand
        if program == qwen4_family.GGUF_PROGRAM:
            return installed_engine_exe(be)
    except Exception:                                    # noqa: BLE001
        pass
    return None


#: Per-SM support level for Qwen4 DFlash2 on NVIDIA (measured 5-pair interleaved A/Bs against MTP default across
#: sm_120 RTX PRO 6000 / RTX 5090 / RTX 5080, sm_89 RTX 4090, and sm_86 RTX 3060 12 GB).
QWEN4_TESTED_ARCHS = {"sm_120", "sm_89", "sm_86", "sm_70", "gfx1201", "gfx1100", "gfx1150", "gfx1151"}      # sm_70 (V100, 0.2.33 KQV): +3% short, -8% at 16K; gfx1201 / gfx1100 / gfx1151: AMD-ONE (R9700 Ultra, RX 7900, Strix Halo); gfx1150: GFX1150 (Radeon 890M, GSQ DFlash2 window 5: the same greedy ids as the 0.1.80 local build at window 6, 3 of 3)
QWEN4_SLOWER_ARCHS: set[str] = {"sm_60", "sm_61", "gfx1030", "gfx1031", "gfx1032"}                # Pascal (P40, 0.2.33 KQV): -16% after 4K, -24% at 16K against MTP; RDNA2 (AMD-ONE): slower than the MTP
QWEN4_GGUF_WINDOW = 6
QWEN4_GGUF_CONF = 0.35
#: A Mac (Metal, M5 Max; both routes run `strata`): the window is 4.  Measured MAC-DF2 2026-12-15: on the .strata tier (Compact) a window of 5 or more verifies in the engine's multi-row path and
#: the greedy ids can differ from the plain decode (the same flip appears with the MTP at --spec 6, so it is the engine's window, not the drafter); 4 and below were identical on every case.
QWEN4_METAL_WINDOW = 4
QWEN4_METAL_CONF = 0.35


def qwen4_hardware_support(backend: str | None, archs: Any = None, model_name: str | None = None, *,
                           engine: str | os.PathLike[str] | None = None) -> Support:
    """Can this computer run Qwen4 DFlash2, and what was measured on this card? NVIDIA CUDA sm_75+ or Intel Arc SYCL with a capable engine."""
    if not qwen4_arch_ok(backend, archs):
        return Support(False, "none", "")
    exe = installed_qwen4_engine_exe(model_name, backend) if engine is None else engine
    if exe is not None and not engine_reads_qwen4_dflash2(exe):
        return Support(False, "none", "")
    if str(backend or "").strip().lower() == "metal":
        return Support(True, "tested", LINE_TESTED)               # MAC-DF2, M5 Max, both Mac routes: about as fast as the MTP, faster on some text and slower on others
    arch = first_arch(archs)
    if arch in QWEN4_TESTED_ARCHS:
        return Support(True, "tested", LINE_TESTED)
    if arch in QWEN4_SLOWER_ARCHS:
        return Support(True, "slower", LINE_SLOWER)
    return Support(True, "untested", LINE_UNTESTED)


def qwen4_target_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / FOLDER / QWEN4_PACK_NAME


def qwen4_converted_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / FOLDER / QWEN4_CONVERTED_NAME


def qwen4_pack_ok(data_dir: str | Path | None) -> bool:
    return converted_ok(data_dir, size=QWEN4_PACK_BYTES, sha256=QWEN4_PACK_SHA256_ACCEPTED, name=QWEN4_PACK_NAME)


def qwen4_converted_ok(data_dir: str | Path | None) -> bool:
    return converted_ok(data_dir, size=QWEN4_CONVERTED_BYTES, sha256=QWEN4_CONVERTED_SHA256_ACCEPTED, name=QWEN4_CONVERTED_NAME)


#: #10459: Qwen4-35B-A3B DFlash2 Q4_0 selector codebooks (`--q4_0-selector`) save ~174 MiB VRAM but cost
#: -4.2 pp draft acceptance and -7.0% decode speed vs BF16 selector codebooks. Default to BF16 selector on
#: >= 16 GB discrete GPUs and unified-memory hosts; keep Q4_0 selector only on tight <= 12 GB discrete cards.
QWEN4_SELQ4_MAX_VRAM_MIB = 14.0 * 1024


def qwen4_engine_reads_selq4(exe: str | os.PathLike[str] | None = None) -> bool:
    """Does the `strata` engine (`_MARK_SELQ4`) natively read Q4_0 selector codebooks?"""
    if not exe:
        return True
    return engine_reads_selector_q4(exe)


def qwen4_wants_selq4(exe: str | os.PathLike[str] | None = None, *, vram_mib: float | None = None,
                      backend: str | None = None, archs: Any = None) -> bool:
    """Whether Qwen4-35B-A3B DFlash2 should prefer the Q4_0-selector pack over the BF16-selector pack (#10459).
    Uses BF16 selector by default on >= 16 GB cards and unified memory (Metal / Strix Halo / DGX Spark);
    uses Q4_0 selector only on tight <= 12 GB discrete cards where ~174 MiB VRAM matters more."""
    be = str(backend or "").strip().lower()
    if be == "metal":
        return False
    arch_words = {str(a).strip().lower() for a in (archs or ())}
    if arch_words & {"sm_121", "gfx1151", "gfx1150", "gfx1103"}:
        return False
    if vram_mib is None:
        return False
    try:
        if float(vram_mib) >= QWEN4_SELQ4_MAX_VRAM_MIB:
            return False
    except (TypeError, ValueError):
        return False
    return qwen4_engine_reads_selq4(exe)


def qwen4_pack_path(data_dir: str | Path, engine: str | os.PathLike[str] | None = None, *,
                    vram_mib: float | None = None, backend: str | None = None, archs: Any = None) -> Path:
    if qwen4_wants_selq4(engine, vram_mib=vram_mib, backend=backend, archs=archs):
        if qwen4_converted_ok(data_dir):
            return qwen4_converted_path(data_dir)
        if qwen4_pack_ok(data_dir) or _here(qwen4_target_path(data_dir)):
            return qwen4_target_path(data_dir)
        return qwen4_converted_path(data_dir)
    if qwen4_pack_ok(data_dir) or _here(qwen4_target_path(data_dir)):
        return qwen4_target_path(data_dir)
    if qwen4_converted_ok(data_dir) and qwen4_engine_reads_selq4(engine):
        return qwen4_converted_path(data_dir)
    if qwen4_converted_ok(data_dir):
        return qwen4_converted_path(data_dir)
    return qwen4_target_path(data_dir)


def qwen4_pack_ready(data_dir: str | Path | None, engine: str | os.PathLike[str] | None = None) -> bool:
    if not data_dir:
        return False
    if qwen4_pack_ok(data_dir):
        return True
    if qwen4_converted_ok(data_dir) and qwen4_engine_reads_selq4(engine):
        return True
    return False


def qwen4_vram_gb(data_dir: str | Path | None = None, engine: str | os.PathLike[str] | None = None, *,
                  vram_mib: float | None = None, backend: str | None = None, archs: Any = None) -> float:
    use_selq4 = qwen4_wants_selq4(engine, vram_mib=vram_mib, backend=backend, archs=archs)
    if not use_selq4 and data_dir and not qwen4_pack_ok(data_dir) and qwen4_converted_ok(data_dir) and qwen4_engine_reads_selq4(engine):
        use_selq4 = True
    return QWEN4_DRAFTER_GB["dflash2_selq4" if use_selq4 else "dflash2"]


def qwen4_window_for(backend: str | None, archs: Any = None, vram_mib: float | None = None,
                     slots: int | float | None = None) -> int:
    """Measured `--spec` window width for Qwen4-35B-A3B DFlash2 on NVIDIA (`sm_75+`):
    - `strata` (the GGUF build and, 0.2.34, every .strata tier; the 5 / 0.5 of `strata-q4-lite` went with it): 6 (`--spec 6 --draft-conf 0.35`, 14..15/15 workload wins across sm_120, sm_89, and 12 GB sm_86).
    AMD (`hip`): never wider than the class's widest exact window (QWEN4_HIP_DF2_CLASSES: gfx12 6, gfx11 5, gfx103 6).  Mac (`metal`): QWEN4_METAL_WINDOW."""
    be = str(backend or "").strip().lower()
    if be == "metal":
        return QWEN4_METAL_WINDOW
    w = QWEN4_GGUF_WINDOW
    if be == "hip":
        cap = qwen4_hip_df2_window(archs)
        if cap is not None:
            w = min(w, cap)
    return w


def qwen4_conf_for(backend: str | None, archs: Any = None, vram_mib: float | None = None,
                   slots: int | float | None = None) -> float:
    """Measured `--draft-conf` for Qwen4-35B-A3B DFlash2 on NVIDIA: 0.35 on `strata` (0.2.34: every build; the 0.5 of `strata-q4-lite` went with it)."""
    if str(backend or "").strip().lower() == "metal":
        return QWEN4_METAL_CONF
    return QWEN4_GGUF_CONF


def default_data_dir() -> Path | None:
    try:
        from strata_cli.launch.catalog import Catalog
        return Catalog().data_dir()
    except Exception:                                    # noqa: BLE001
        return None


#: A run config may name its own DFlash2 pack: ``"draft_model": "<path>"`` beside ``"drafting"``, or the block
#: ``"dflash2": {"pack": "<path>", "family": "<name>"}``.  The pinned incoai/Flash-Next packs are the default; a named pack is a file
#: tools/dflash2_pack.py made from another checkpoint (or one copied in), and the config that names it is the person's word that it is the
#: drafter for this model.  ``family`` is a word for the record (``qwen4``, ``qwen3``...): the geometry the engine reads is in the pack's
#: own ``cfg`` lines, so a family here gates nothing.
def custom_pack(cfg: dict[str, Any] | None) -> Path | None:
    """The DFlash2 pack this run config names itself, or None: ``"draft_model": "<path>"``, or ``"dflash2": {"pack": "<path>"}`` (the block wins when
    both are written; ``"dflash2": "<path>"`` is taken as its short form).  ``~`` is expanded; a relative path is relative to the folder the server is
    started in, as every other path in a run config is.  None for anything else (no key, an empty value, a block without ``pack``)."""
    if not isinstance(cfg, dict):
        return None
    block = cfg.get("dflash2")
    raw: Any = None
    if isinstance(block, dict):
        raw = block.get("pack")
    elif isinstance(block, str):
        raw = block
    if not raw:
        raw = cfg.get("draft_model")
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return Path(text).expanduser()
    except (OSError, ValueError):
        return None


def custom_family(cfg: dict[str, Any] | None) -> str | None:
    """The family word a config gives beside its own pack (``"dflash2": {"family": "qwen4"}``), or None.  For the record and the log only: naming the
    pack is what bypasses the model-family gate (supported_model), and what the engine can read is decided by the pack's own ``cfg`` lines."""
    block = cfg.get("dflash2") if isinstance(cfg, dict) else None
    text = str((block or {}).get("family") or "").strip() if isinstance(block, dict) else ""
    return text or None


#: Which tensor of each target layer a drafter pack reads (the engine's --draft-tap; the pack's ``cfg taps`` are the target layer ids either way):
#:   output       the layer's completed output (the mean over the hyper-connection streams): the incoai/Flash-Next pack, every pinned set, the default
#:   block-input  the input of the NEXT layer, after its hyper-connection mix and per-stream norm, just before attention: the RadixArk/Qwen4-DFlash2
#:                checkpoint and SGLang's DFLASH taps (vLLM captures it at layer+1, shape [tokens, hidden])
TAP_STYLES = ("output", "block-input")


def custom_tap(cfg: dict[str, Any] | None) -> str | None:
    """The tap style a config gives for its own pack (``"dflash2": {"tap": "block-input"}``, or ``"draft_tap"`` beside ``"draft_model"``), or None for the
    default (output).  A word this module does not know is None too: the default tap runs, so a typo cannot end a start (the engine's ``--draft-tap``
    refuses a word it does not know when the flag is written by hand in ``user_args``)."""
    if not isinstance(cfg, dict):
        return None
    block = cfg.get("dflash2")
    raw = block.get("tap") if isinstance(block, dict) else None
    if not raw:
        raw = cfg.get("draft_tap")
    text = str(raw or "").strip().lower()
    return text if text in TAP_STYLES else None


_PACK_MAGIC = b"DF2P"             # tools/dflash2_pack.py: "DF2P", u32 version 1, u32 index length, the index, then the tensors
_PACK_INDEX_MAX = 4 << 20         # an index of 81 tensors is ~9 KB; anything past a few MiB is not this format


def custom_pack_ok(path: str | Path | None) -> bool:
    """Is this the complete DF2P v1 pack a run config names: the magic, the version, an index whose every tensor lies inside the file, and (once) the
    file's SHA-256 recorded in a marker beside it, so a start after that reads one tiny file instead of the pack (converted_ok's rule, for a file nobody
    pinned).  The size and the hash are the person's own: there is no repository pin to compare them with, so what is checked is that the file is whole and
    that it has not changed under the same name since it was last looked at.  Nothing is written when the marker cannot be; a missing, short, cut or
    unreadable file is simply "no".  Never raises."""
    if not path:
        return False
    try:
        p = Path(path)
        stat = p.stat()
        if not p.is_file() or stat.st_size <= (1 << 20):
            return False
        with p.open("rb") as f:
            head = f.read(12)
            if len(head) != 12 or head[:4] != _PACK_MAGIC:
                return False
            version, index_len = struct.unpack_from("<II", head, 4)
            if version != 1 or index_len <= 0 or index_len > _PACK_INDEX_MAX or 12 + index_len > stat.st_size:
                return False
            index = f.read(index_len)
        if len(index) != index_len:
            return False
        end = 0
        for line in index.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) >= 7 and parts[0] == "t":      # t <name> <dtype> <rows> <cols> <offset> <bytes>
                end = max(end, int(parts[5]) + int(parts[6]))
        if end <= 0 or 12 + index_len + end > stat.st_size:
            return False
        marker = p.with_name(p.name + ".ok")
        try:
            known = json.loads(marker.read_text(encoding="utf-8"))
            if known.get("size") == stat.st_size and known.get("mtime_ns") == stat.st_mtime_ns and known.get("sha256"):
                return True
        except (OSError, ValueError):
            pass
        digest = sha256_of(p)
        try:
            marker.write_text(json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}), encoding="utf-8")
        except OSError:
            pass
        return True
    except (OSError, ValueError, struct.error):
        return False


#: AMD chips that share the system memory (serve/server.py HIP_IGPU_ARCHS: the same list): no card memory to read.
IGPU_ARCHS = ("gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c")


def card_vram_mib(cfg: dict[str, Any], backend: str | None, archs: Any = None) -> float | None:
    """Memory in MiB of the ONE card a start of this run config would use (NVML / amdgpu sysfs), for tuned_applies at fetch time (setup, Load, the app's plan): the same answer as serve/server.py
    drafting_vram_mib gives the start. None for several cards, a shared-memory chip (sm_121, Strix Halo and the other APUs) or a card that does not answer. Never raises."""
    try:
        arch = first_arch(archs)
        if arch == "sm_121" or arch in IGPU_ARCHS:
            return None
        from strata_control import gpu_roles
        roles, _ = gpu_roles.saved_roles(cfg)
        raw = cfg.get("gpu")
        numbers = [int(str(x).strip()) for x in (raw if isinstance(raw, (list, tuple)) else str(raw).split(",")) if raw not in (None, "") and str(x).strip() != ""]
        indices = numbers if (roles is None or numbers) else list(gpu_roles.engine_order(roles))
        if len(indices) > 1:
            return None
        from serve.telemetry import gpu_reader
        reader = gpu_reader((indices or [0])[0], amd=(backend == "hip"), intel=(backend == "sycl"))
        if not reader.ok():
            return None
        from serve import telemetry as _tm
        if isinstance(reader, _tm._Metal):                   # (M2) a Mac's total is the Metal working set: no live registry read for it
            total = _tm.metal_working_set()
            return float(int(total) >> 20) if total else None
        total = reader.read().get("mem_total")
        return float(int(total) >> 20) if total else None
    except Exception:                                    # noqa: BLE001 - an unreadable card means "not known to be resident"
        return None


def drafter_ready(data_dir: str | Path | None, model_name: str | None = None, backend: str | None = None,
                  pack: str | Path | None = None) -> bool:
    """Is a drafter file for this start on the computer: a stock pack (pack_ready), or, where the set has a tuned entry, the verified tuned pack; with
    ``pack`` the exact file a run config names itself (custom_pack_ok), and nothing else."""
    try:
        if pack is not None:
            return custom_pack_ok(pack)
        return pack_ready(data_dir) or (bool(data_dir) and uses_tuned(backend, model_name) and tuned_ok(data_dir, tuned_variant(backend, model_name)))
    except OSError:
        return False


# --------------------------------------------------------------------------------------------------- a decision


@dataclass
class Decision:
    asked: str                   # what the person chose (auto | mtp | dflash2 | off)
    drafter: str                 # what the engine is started with: mtp | dflash2 | off
    note: str = ""               # plain words when the choice could not be applied; "" otherwise
    flags: tuple[str, ...] = ()  # engine flags added
    vocab: str = ""              # log line (not shown to the person): which draft vocabulary file a DFlash2 start uses and why; "" for the other drafters


def normalize(value: Any) -> str:
    text = str(value if value is not None else DEFAULT_MODE).strip().lower()
    return text if text in MODES or text == "manual" else DEFAULT_MODE


#: Does the engine in this release run DFlash2 when it serves (the app and `strata launch`)? On this branch it does: `--draft dflash2` works with --serve for one
#: card or a layer split over several cards, one request at a time (src/program/generate.cpp); --batch (several requests at once on one card) and --pipeline-windows cannot. A parked or
#: edited conversation starts the drafter with an empty context (a log line; the answers are the same). Flip back to False to hide the choice again.
ENGINE_SERVES_DFLASH2 = True

#: Why another drafter (or none) runs when the one chosen cannot: a closed set of short reasons, each one is a sentence in the interface catalog in all
#: nine languages (the line is "Drafting: MTP (<reason>)", app/host/src/locales/df2-<lang>.json and en.json).
DIDNT_FIT = "DFlash2 didn't fit"
NOT_HERE = "DFlash2 isn't available in this mode"
NOT_SUPPORTED = "DFlash2 is for Qwen3.8-Flash-Next only"
NOT_DOWNLOADED = "the DFlash2 drafter isn't downloaded yet"
NOT_THIS_CARD = "DFlash2 isn't available on this graphics card"
NO_MTP = "the MTP drafter isn't downloaded yet"
NONE_HERE = "no drafter is downloaded yet"
QWEN4_PLAIN = "Auto: this model's experts don't all fit the card, and plain decoding is faster there; Drafting MTP turns it on"
QWEN4_PLAIN_HIP = "Auto: this model's experts don't all fit the card, and on AMD the draft layer brings no speed there; Drafting MTP turns it on"      # (qwen4_fit.HIP_SPILL_PLAIN_WHY)
QWEN4_PLAIN_SYCL = "On Intel Arc, plain decoding with lookup is as fast as the draft layer for this build; Drafting MTP turns it on"      # (INT-0178: what Auto means on Intel, qwen4_fit.mtp_auto_off_build)
QWEN4_PLAIN_SYCL_UNKNOWN = "On Intel Arc, Auto starts this build with plain decoding with lookup; Drafting MTP turns the draft layer on"      # (the card's memory is not known)


def qwen4_plain_note(backend: str | None, model_name: str | None = None, vram_mib: float | None = None) -> str:
    """The words of an Auto that starts plain.  CUDA: the experts do not all fit the card (QWEN4_PLAIN).  Intel Arc: the true reason of that build and card: the build does not fit the card with the draft layer
    (QWEN4_SYCL_NOFIT, a named MTP is not started either), or it fits and plain decoding with lookup is as fast as the draft layer (every Unsloth build, Ultra: QWEN4_PLAIN_SYCL), or the card is not known."""
    if str(backend or "").strip().lower() == "hip":
        return QWEN4_PLAIN_HIP
    if str(backend or "").strip().lower() != "sycl":
        return QWEN4_PLAIN
    if not vram_mib:
        return QWEN4_PLAIN_SYCL_UNKNOWN
    return QWEN4_SYCL_NOFIT if qwen4_sycl_nofit(backend, model_name, vram_mib, "mtp") else QWEN4_PLAIN_SYCL


FETCH_HINT = "Run strata drafting fetch to get the DFlash2 drafter now."
DIDNT_START = "DFlash2 didn't start"          # Auto picked DFlash2, the engine ended before it was ready, and the start was repeated once with the MTP (serve/server.py)
NOT_SERVED = NOT_HERE
SHORT_OF_VRAM = "the cards were short of memory"   # the engine ended before it was ready for lack of graphics memory: the start was repeated once with no drafter (serve/server.py), never with the MTP
#: Request slots (2 or more requests at once) with the MTP layer loaded but no ``--batch-mtp``: the slots draft nothing and only a single request drafts. This reason is the whole line after
#: "Drafting: " (``line`` prints it as it is, not inside "MTP (...)"); ``slots_draft_nothing`` says when it is true.
NONE_IN_SLOTS = "none in parallel slots (one token per request and step); a single request still drafts"
REASONS = (DIDNT_FIT, NOT_HERE, NOT_SUPPORTED, NOT_DOWNLOADED, NOT_THIS_CARD, NO_MTP, NONE_HERE, DIDNT_START, SHORT_OF_VRAM, NONE_IN_SLOTS)
#: The server's line for a DFlash2 start whose request slots draft too (a drafter per request slot, guesses only in the rows the slots leave spare); ``slot_drafts_run`` says when.
SLOT_DRAFTS_LINE = "Drafting: DFlash2, one guess window per request slot (spare rows only)"


def line(drafter: str, reason: str = "") -> str:
    """``Drafting: DFlash2``, ``Drafting: MTP (DFlash2 isn't available in this mode)``, ``Drafting: off (no drafter is downloaded yet)``, ``Drafting: none in parallel slots (...)``."""
    if reason == NONE_IN_SLOTS:
        return f"Drafting: {NONE_IN_SLOTS}"
    word = {"mtp": "MTP", "dflash2": "DFlash2", "off": "off"}.get(drafter, drafter)
    return f"Drafting: {word} ({reason})" if reason else f"Drafting: {word}"


def merged_args(cfg: dict[str, Any]) -> list[str]:
    """The config's engine arguments with the person's own ``user_args`` over them, as the server merges them at a start (what slots_draft_nothing reads)."""
    args = [str(a) for a in cfg.get("args") or []]
    if cfg.get("user_args"):
        from strata_control import user_args
        args = user_args.merge(args, cfg["user_args"])
    return args


def merged_env(cfg: dict[str, Any] | None) -> dict[str, str]:
    """The process environment with the config's ``env`` map over it, as ``server.child_env`` builds it for the engine."""
    env = dict(os.environ)
    raw = cfg.get("env") if isinstance(cfg, dict) else None
    if isinstance(raw, dict):
        for k, v in raw.items():
            env[str(k)] = str(v)
    return env


def _env_value(env: Mapping[str, Any] | None, name: str, default: str = "") -> str:
    src = os.environ if env is None else env
    val = src.get(name)
    return default if val is None else str(val)


def slots_draft_nothing(args: list[Any], slots: int | float | None = 0, env: Mapping[str, Any] | None = None) -> bool:
    """Do this start's request slots draft nothing? Yes for 2 or more requests at once with no ``--batch-mtp`` (and no ``STRATA_BATCH_MTP``, no ``--pipeline-windows``) in the arguments:
    the engine runs the slots with one token per request and step, and only a single request drafts. (Called for a start that runs the MTP layer: the slots' own DFlash2 drafts are
    ``slot_drafts_run``; with ``--batch-mtp`` the slots carry MTP drafts and the usual line stays.)"""
    items = [str(a) for a in args or []]
    if request_count(items, slots) < 2 or "--batch-mtp" in items or "--pipeline-windows" in items:
        return False
    return _env_value(env, "STRATA_BATCH_MTP", "0") in ("", "0")


def batch_mtp_dropped(args: list[Any], slots: int | float | None = 0, stages: int = 1, env: Mapping[str, Any] | None = None) -> bool:
    """Will the engine run this start's request slots with NO drafts although ``--batch-mtp`` is in the arguments? Yes on a layer split (``stages``: the cards of the split) of
    2 or more requests when the slots are pipelined in groups: without a group count the engine pipelines by default (the most groups, at most one per stage, that divide the
    slots: batch_groups.hpp ``auto_groups``) and switches ``--batch-mtp`` off (``resolve``: ``mtp_dropped``); with a group count above 1 (or ``auto``) the pipelined groups
    carry no slot drafts either. Not when the groups would be 1 (``--batch-groups 1``, or the slots do not divide), with ``STRATA_BATCH_MTP_SERIAL`` or ``--adapt-async 1`` (the
    serial windows draft), or with ``STRATA_PIPED_MTP`` (the opt-in drafts in the pipelined groups: not claimed here). The single request still drafts (NONE_IN_SLOTS)."""
    items = [str(a) for a in args or []]
    if "--batch-mtp" not in items and _env_value(env, "STRATA_BATCH_MTP", "0") in ("", "0"):
        return False
    n = request_count(items, slots)
    if stages < 2 or n < 2 or "--pipeline-windows" in items:
        return False
    if _env_value(env, "STRATA_PIPED_MTP") not in ("", "0"):
        return False
    given = _flag_value(items, "--batch-groups")
    if given is not None:
        return given.strip().lower() != "1"
    if max([d for d in range(2, min(stages, n) + 1) if n % d == 0] or [1]) < 2:
        return False
    if _env_value(env, "STRATA_BATCH_MTP_SERIAL", "0") not in ("", "0") or _flag_value(items, "--adapt-async") == "1":
        return False
    return True


def slot_drafts_run(args: list[Any], slots: int | float | None = 0, split: bool = False, env: Mapping[str, Any] | None = None) -> bool:
    """Does a DFlash2 start draft in its request slots too (``--draft dflash2 --batch N``, a drafter per slot)? Yes for 2 or more requests at once, unless ``STRATA_BATCH_DF2=0`` (the way back,
    as the engine reads it), a layer split (``split`` or ``--layer-split``: its slots draft only where they run as one group, not decided here) or ``--pipeline-windows``."""
    items = [str(a) for a in args or []]
    if split or request_count(items, slots) < 2 or "--layer-split" in items or "--pipeline-windows" in items:
        return False
    return _env_value(env, "STRATA_BATCH_DF2") != "0"


def mtp_line(reason: str) -> str:
    return line("mtp", reason)


# --------------------------------------------------------------------------------------------------- what the installed engine takes

#: How an engine wants the draft vocabulary of a DFlash2-alone start (no MTP layer). The app must never send a flag the engine it starts does not have
#: (the Gyro-S start on engine 0.1.55.2 ended with exit code 2: that engine takes `--mtp DIR` for DIR/draft_vocab.bin and does not accept `--mtp-draft-vocab` alone).
FORM_FILE = "vocab-file"         # --mtp-draft-vocab FILE is enough (rc1 and later)
FORM_DIR = "mtp-dir"             # --mtp DIR, for DIR/draft_vocab.bin; the MTP layer is still not loaded (--draft-fallback none)
FORM_NONE = "unsupported"        # no --draft-fallback in the engine: it cannot run DFlash2 without the MTP layer at all
#: Text the engine program carries, read from the file (it is never started for this): the start message of --draft dflash2 names what it needs.
_MARK_FILE = b"--mtp-draft-vocab FILE (or --mtp DIR"
_MARK_SYCL_FILE = b"--mtp-draft-vocab FILE  opt-in:"
_MARK_DIR = b"--spec 2 or more and --mtp DIR (for DIR/draft_vocab.bin)"
_MARK_FALLBACK = b"--draft-fallback"
_forms: dict[tuple[str, int, int], str | None] = {}
_taps_known: dict[tuple[str, int, int], bool] = {}


def knows_draft_tap(exe: str | os.PathLike[str] | None) -> bool:
    """Does the engine program at `exe` take `--draft-tap`?  True when it cannot be told (no path or unreadable: the usual flags), False only for a
    readable program without the option (engines from before 2026-12-04).  Read once per path, size and time."""
    if not exe:
        return True
    try:
        path = Path(exe)
        stat = path.stat()
    except (OSError, ValueError):
        return True
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _taps_known:
        try:
            with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                _taps_known[key] = data.find(_MARK_DRAFT_TAP) >= 0
        except (OSError, ValueError):
            _taps_known[key] = True
    return _taps_known[key]


def engine_form(exe: str | os.PathLike[str] | None) -> str | None:
    """How the engine program at `exe` takes the DFlash2-alone vocabulary: FORM_FILE, FORM_DIR, FORM_NONE, or None when it cannot be told (no path, the file is
    unreadable, or it has the flag but says nothing we know: the usual form is used then). The program is read once per path, size and time and the answer kept."""
    if not exe:
        return None
    try:
        path = Path(exe)
        stat = path.stat()
    except (OSError, ValueError):
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _forms:
        _forms[key] = _read_form(path)
    return _forms[key]


def _read_form(path: Path) -> str | None:
    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data.find(_MARK_FILE) >= 0 or data.find(_MARK_SYCL_FILE) >= 0:
                return FORM_FILE
            if data.find(_MARK_DIR) >= 0:
                return FORM_DIR
            return None if data.find(_MARK_FALLBACK) >= 0 else FORM_NONE
    except (OSError, ValueError):                 # unreadable, or an empty file (mmap refuses it)
        return None


#: Intel Arc, a .strata tier (Compact / Balanced / Ultra): the SYCL strata-q4-lite parser takes `--draft --draft-model --draft-conf --draft-tap --draft-vocab --draft-cap --dflash2` but NOT the `--draft-fallback none`
#: and `--mtp-draft-vocab FILE` that engine_flags() writes (it answers "unknown option --draft-fallback", exit 2), although its `--features` says dflash2=1.  So a DFlash2 picked by name on such an engine starts what Auto
#: starts for that build (the draft layer where Auto uses it, else plain + lookup) and says so.  Decided from the program itself (engine_form), not from the backend alone: a SYCL engine that has the flags gets DFlash2.
QWEN4_SYCL_TIER_DF2 = "DFlash2 is not available for the Strata builds on Intel Arc yet"
QWEN4_SYCL_TIER_DF2_MTP = QWEN4_SYCL_TIER_DF2 + "; this start uses the draft layer (MTP) instead"
QWEN4_SYCL_TIER_DF2_PLAIN = QWEN4_SYCL_TIER_DF2 + "; this start is plain with lookup, as Auto starts this build on this card"


def sycl_tier_df2_unflagged(backend: str | None, engine: str | os.PathLike[str] | None, tier: bool) -> bool:
    """Intel Arc only: is this a .strata tier whose engine program (the one that will start) lacks the flags of a DFlash2-alone start (engine_form == FORM_NONE)?  An engine nobody can read (no path, a reference that does
    not resolve, an unreadable file) is not known to lack them: False, what it did before.  Never raises."""
    if not tier or not engine or str(backend or "").strip().lower() != "sycl":
        return False
    try:
        text = str(engine)
        from strata_control import engine_component as ec
        if ec.is_reference(text):
            resolved = ec.resolve_reference(text)
            if resolved is None:
                return False
            text = str(resolved)
        return engine_form(text) == FORM_NONE
    except Exception:                                      # noqa: BLE001
        return False


def engine_flags(pack: str | Path, vocab: str | Path | None = None, form: str | None = None,
                 tap: str | None = None, engine: str | os.PathLike[str] | None = None) -> tuple[str, ...]:
    """The engine arguments of a DFlash2 start: the drafter, its file, no MTP layer, the draft vocabulary, the window and the confidence. The vocabulary is
    `--mtp-draft-vocab FILE`, or for an engine that only knows `--mtp DIR` (`form` FORM_DIR) the folder that holds it: the MTP layer is still not loaded.
    `tap`: which tensor of each target layer the pack reads (TAP_STYLES); None is the engine's own choice and adds no flag, ``block-input``
    adds ``--draft-tap block-input`` (a config-named pack whose checkpoint was trained on the layer input).  An explicit ``output`` (the config's or the
    person's own word) is passed as ``--draft-tap output``: the engine picks block-input by itself for a Qwen4 pack when the flag is missing (#8806), and an
    explicit choice must hold.  Only an `engine` known to lack the flag (an engine from before 2026-12-04) gets no flag; there output is its only tap anyway."""
    where: tuple[str, ...] = ()
    if vocab:
        where = ("--mtp", str(Path(vocab).parent)) if form == FORM_DIR else ("--mtp-draft-vocab", str(vocab))
    extra: tuple[str, ...] = ("--draft-tap", tap) if tap in TAP_STYLES and (tap != "output" or knows_draft_tap(engine)) else ()
    return ("--draft", "dflash2", "--draft-model", str(pack), "--draft-fallback", "none", *where, "--spec", str(SPEC_WINDOW), "--draft-conf", f"{DRAFT_CONF:g}", *extra)


def blackwell_w8(backend: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> bool:
    """Desktop Blackwell cc 12.0 (sm_120) with at least 15 GB VRAM and normal expert cache: engine cap is 8 (dflash2_blackwell_w8)."""
    if str(backend or "").strip().lower() != "cuda" or first_arch(archs) != "sm_120" or not vram_mib or slots is None:
        return False
    return vram_mib * 1048576 >= BLACKWELL_W8_BYTES and slots >= 3000


def big_blackwell(backend: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> bool:
    """Is this start on the large-VRAM Blackwell class (the window of 8, and the sets' big_blackwell_conf): CUDA, the first card's architecture sm_120 (cc 12.0; the Spark is sm_121), the one card's memory ``vram_mib``
    at least BIG_CARD_BYTES (None = several cards or unknown: no), and ``slots`` in the all-resident step (None counts as unknown: no)? Mirrors the engine's dflash2_big_blackwell."""
    if str(backend or "").strip().lower() != "cuda" or first_arch(archs) != "sm_120" or not vram_mib or slots is None:
        return False
    return vram_mib * 1048576 >= BIG_CARD_BYTES and slots >= CONF_STEPS[0][0]


def big_blackwell_conf_for(backend: str | None, model_name: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> float | None:
    """The ``--draft-conf`` this set has on the large-VRAM Blackwell class (SetDefault.big_blackwell_conf), or None: not that class, or a set nobody measured there (it keeps the slot rule's 0.35)."""
    entry = tuned_entry(backend, model_name)
    return entry.big_blackwell_conf if entry is not None and big_blackwell(backend, archs, vram_mib, slots) else None


def window_for(backend: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> int:
    """The ``--spec`` of a DFlash2 start: WIDE_WINDOW (8) on Strix Halo (HIP gfx1151, engine cap 8) and on desktop Blackwell cc 12.0 with >= 15 GB (blackwell_w8),
    SPEC_WINDOW (6) everywhere else, so no other card's effective window changes."""
    if str(backend or "").strip().lower() == "hip" and first_arch(archs) == "gfx1151":
        return WIDE_WINDOW
    return WIDE_WINDOW if blackwell_w8(backend, archs, vram_mib, slots) else SPEC_WINDOW


def conf_for(backend: str | None, slots: int | float | None) -> float:
    """The ``--draft-conf`` for this engine family and a card that holds ``slots`` experts: the backend's own value (BACKEND_CONF) when it has one, else the slot steps."""
    own = BACKEND_CONF.get(str(backend or "").strip().lower())
    return own if own is not None else conf_for_slots(slots)


def conf_for_slots(slots: int | float | None) -> float:
    """The ``--draft-conf`` for a card that holds ``slots`` experts (CONF_STEPS); DRAFT_CONF when the number is unknown."""
    if slots is None:
        return DRAFT_CONF
    for at_least, conf in CONF_STEPS:
        if slots >= at_least:
            return conf
    return CONF_STEPS[-1][1]


def expected_slots(vram_mib: float, args: list[Any]) -> int:
    """The ENGINE slots a card of ``vram_mib`` MiB is expected to hold with the drafter on, the same arithmetic as strata_control/vram_fit.py (the card, the
    runtime's gap, the dense weights, the KV session of ``--max-context`` / ``--kv``, the prompt buffers, the reserve; the draft layer's allowance in the base
    is the DFlash2's own now, it is the only drafter), over one slot of the pack (pack_slot_mib). An estimate good to about 10% (two engine starts); the steps
    of CONF_STEPS are wider."""
    from strata_control import vram_fit
    ctx = _flag_value(args, "--max-context")
    ctx = int(ctx) if ctx and ctx.isdigit() else DEFAULT_CONTEXT
    kv = _flag_value(args, "--kv") or "int8"
    reserve = _flag_value(args, "--vram-reserve-mib")
    reserve = int(reserve) if reserve and reserve.isdigit() else SLOT_RESERVE_MIB
    prefill = _flag_value(args, "--prefill")
    # "auto:N" is a ceiling the engine stays under: it lends the prompt buffers from the expert slots and picks the chunk by the card, so its N is not a buffer
    # that sits beside the slots (#5252: --prefill auto:32768 was priced as 21.6 GiB of buffers, 442 slots against the engine's 8,158, and --draft-conf 0.8).
    # A plain "auto" and an "auto:N" both come to what auto came to on the 8 GB card; only a number is a chunk the person asked for.
    chunk = vram_fit.chunk_of(prefill if prefill else "auto")
    # (--kv-resident is not priced here: the base below was measured on starts that had it, RTX 4080 SUPER 2,710 slots; pricing it raised that start to 3,035.)
    # SLOT_BASE_MIB is the baseline that holds the draft layer (the MTP's ~1.08 GiB, measured); DFlash2 is now the ONLY drafter, so that allowance pays for its own
    # 0.89 GiB (measured: "drafter 799 MiB" + its head's staging, 890 MiB beside the engine without one; 192 MiB less than the MTP layer): nothing more is taken off.
    free = (float(vram_mib) - vram_fit.GAP_OTHER_MIB - SLOT_BASE_MIB - vram_fit.session_mib(ctx, kv) - vram_fit.HEAD_MIB - reserve
            - (vram_fit.PROMPT_BASE_MIB + vram_fit.PROMPT_PER_TOKEN_MIB * chunk))
    return max(0, min(MAX_SLOTS, int(free / pack_slot_mib(args))))


_NATIVE_TOTAL = re.compile(r"\bn_expert (\d+), total (\d+)")


def pack_slot_mib(args: list[Any]) -> float:
    """MiB of one engine slot for the pack ``--pack`` names. A native-experts pack (Unsloth, i-quant, NVFP4) gives its expert bytes in the first line of
    native_experts.txt, over n_expert per layer and one line per layer: UD-Q4_K_XL is 77,017,907,200 bytes over 512 x 48, 2.99 MiB a slot, as its engine
    logs it ("expert cache 2710 slots, 7.90 GiB" on a 16 GB card). The ISTA-DASLab i-quant packs have the file too: IQ3_S 1.952 MiB (SLOT_MIB, the set the
    steps were measured on), IQ3_XXS 1.665 MiB. A pack without the file (the canonical Q2_0 pack), or no --pack, is priced at SLOT_MIB.
    Only a slot of at least SLOT_MIB is priced at its own size: a smaller one (IQ3_XXS, the 2-bit sets) would raise the estimate and lower the step, and that
    direction is not measured on those sets yet (coordinator 11-16), so they keep SLOT_MIB, today's pricing."""
    pack = _flag_value(args, "--pack")
    try:
        lines = (Path(pack) / "native_experts.txt").read_text(encoding="utf-8", errors="replace").splitlines() if pack else []
    except OSError:
        lines = []
    head = _NATIVE_TOTAL.search(lines[0]) if lines else None
    layers = sum(1 for line in lines[1:] if line.strip() and not line.startswith("#"))
    if head is None or not layers or not int(head.group(1)):
        return SLOT_MIB
    return max(SLOT_MIB, int(head.group(2)) / (int(head.group(1)) * layers) / 2 ** 20)


def slots_of(args: list[Any], vram_mib: float | None = None) -> int | None:
    """How many expert slots this start holds: the person's own ``--expert-cache N``, else the estimate for the card (``vram_mib``), else None."""
    given = _flag_value(args, "--expert-cache")
    if given is not None and given.isdigit():
        return min(MAX_SLOTS, int(int(given) * EXPERT_CACHE_SLOTS_PER_N))   # N is a budget of largest blobs; the steps are in the engine's slots
    if vram_mib:
        return expected_slots(vram_mib, args)
    return None


#: How many requests at once get DFlash2 slot drafts by default (see slot_drafts_by_default). l620, RTX PRO 5000 72 GB, IQ3_S, every expert resident, 32 requests x 3 passes a start
#: (phaseA-tests/par/RESULTS-PAR-DRAFT.md, blocks 4 and 5), requests per minute: 2 clients: queued on one stream 65.4, slots with no drafts 60.0, MTP slot drafts 68.4, DFlash2 slot drafts 69.1;
#: 3 clients (two starts each): queued 64.3, slots with no drafts 74.1 / 73.3, DFlash2 slot drafts 73.5 / 74.5 (level, so 3 is not in the list);
#: 4 clients: queued 64.5, slots with no drafts 82.9, MTP slot drafts 80.6, DFlash2 slot drafts 78.8. From 3 requests on, plain slots stay what a start gets.
SLOT_DRAFT_REQUESTS = (2,)


def request_count(args: list[Any], slots: int | float | None = 0) -> int:
    """How many requests at once this start serves: ``slots`` (the config's ``parallel``) or the number after ``--batch`` / ``--slots`` / ``--parallel``, whichever is larger; 0 = one at a time."""
    n = int(slots) if isinstance(slots, (int, float)) and not isinstance(slots, bool) else 0
    for flag in ("--batch", "--slots", "--parallel"):
        value = _flag_value(args, flag)
        if value is not None and value.isdigit():
            n = max(n, int(value))
    return n


def slot_drafts_by_default(mode: Any, *, backend: str | None, archs: Any = None, vram_mib: float | None = None, args: list[Any] | None = None, slots: int | float | None = 0,
                           split: bool = False, drafter_here: bool = True, env: Mapping[str, Any] | None = None) -> bool:
    """Does Auto start the request slots with DFlash2 slot drafts (``--draft dflash2 --draft-model <pack> --batch N``, one drafter per slot, no MTP layer loaded) instead of the MTP
    and slots with no drafts? Yes when ALL of these hold, the class that was measured and nothing else: the choice is Auto; the start serves 2 requests at once (SLOT_DRAFT_REQUESTS);
    one CUDA card of the large-VRAM Blackwell class holding every expert (big_blackwell: sm_120, at least 48 GB, the first CONF_STEPS step; None for several cards and for the Spark's
    shared memory); no layer split; the DFlash2 drafter is on this computer (``drafter_here``); and the person has not chosen otherwise: no ``--batch-mtp`` or ``--pipeline-windows`` in
    the arguments, ``STRATA_BATCH_MTP`` not set, ``STRATA_BATCH_DF2=0`` not set (the way back, as the engine reads it). Every other class (AMD, the Spark, Strix, Metal, Arc, several
    cards, a streaming card) and every other request count keep their rule as it was: the MTP loaded and slots with no drafts, or what the person named. A start that serves one request
    at a time never comes here."""
    if normalize(mode) != "auto" or split or not drafter_here:
        return False
    items = [str(a) for a in args or []]
    if any(a in items for a in ("--layer-split", "--batch-mtp", "--pipeline-windows")):
        return False
    if _env_value(env, "STRATA_BATCH_MTP", "0") not in ("", "0") or _env_value(env, "STRATA_BATCH_DF2") == "0":
        return False
    if request_count(items, slots) not in SLOT_DRAFT_REQUESTS:
        return False
    return big_blackwell(backend, archs, vram_mib, slots_of(strip_mtp_flags(strip_draft_flags(items)), vram_mib))


def blocked_by(args: list[Any], *, split: bool = False, slots: int = 0, named: bool = False, backend: str | None = None, slot_drafts: bool = False) -> bool:
    """Does this start have something DFlash2 does not run beside: several requests at once (``--batch``, ``--slots``, ``--parallel``; per-slot DFlash2 drafts are on by
    default only for a layer split whose slots run as one group and are opt-in on one card, so the MTP's ``--batch-mtp`` is the measured choice there) or
    ``--pipeline-windows``. A layer split over several cards is NOT in the list any more (owner, 2026-11-02: the 0.1.56 engine runs ``--draft dflash2
    --draft-fallback none`` on a layer split, one request at a time; paired decode 1.014 against the MTP, CI 0.994-1.033, 2 x RTX PRO 6000, RESULTS-DF2MGPU.md):
    ``split`` and a ``--layer-split`` argument are accepted and ignored so the callers keep working. The caller says what it adds later (``slots``); the arguments are looked at too.

    ``named``: the person chose DFlash2 by name (owner, 2026-11-03: "we want users to have a choice to pick whatever they want"). Several requests at once are then their word
    too, and the engine serves them with a drafter per request (``--draft dflash2 --batch N``, the slot drafts); only ``--pipeline-windows`` (the MTP's speculative next window,
    which DFlash2 has no counterpart for) still blocks. Auto never passes ``named``: it keeps the MTP for several requests.
    The Metal engine has no per-request drafters (generate.cpp batch_df2_wanted), so DFlash2 beside request slots there would draft nothing and the person would not know: on
    Metal (``backend``) the old rule stays and a DFlash2 chosen with several requests is the MTP with the usual reason.

    ``slot_drafts``: Auto on the class whose slot drafts are the default (slot_drafts_by_default says so; the caller asks it): the same as ``named`` for the request slots."""
    items = [str(a) for a in args or []]
    if str(backend or "").lower().split(":")[0] == "sycl":
        # #5747: the Intel engine runs DFlash2 for one card and one request at a time only (sycl/src/program/generate.cpp refuses a
        # layer split, --batch slots and --pipeline-windows at start, "--draft dflash2 is for one card and one request at a time"), so
        # nothing it refuses is planned there, also not by name: a planned start the engine refuses cost a failed boot per restart
        return bool(split or slots > 1 or any(a in items for a in ("--batch", "--slots", "--parallel", "--pipeline-windows",
                                                                     "--layer-split", "--split-device")))
    if (named or slot_drafts) and str(backend or "").lower() != "metal":
        return "--pipeline-windows" in items
    return bool(slots > 1 or any(a in items for a in ("--batch", "--slots", "--pipeline-windows", "--parallel")))


def _sycl_host_path(value: str) -> Path:
    """#5395: an Intel (SYCL) run config written by sycl/setup_intel.py names the engine's container paths: the folder above the
    Strata checkout (or STRATA_SYCL_ROOT) is mounted at /work (setup_intel.MOUNT, strata-sycl.sh). A check made here on the host
    looks at the same file through that mount; any other path, or a /work path that exists on this computer, is taken as it is.
    Only for checks: the engine's own arguments keep the container's paths.
    0.2.17: the mount was the folder above the checkout up to 0.2.16 and is the checkout itself since the layout move (setup_intel.MOUNT),
    so an Intel config written by an earlier Strata names /work paths relative to the folder above the checkout: STRATA_SYCL_ROOT, the
    checkout and the folder above it are each tried, and the first one that holds the file is the answer (the checkout's, when none does)."""
    folder = Path(value)
    if value.startswith("/work/") and not folder.exists():
        rest = value[len("/work/"):]
        checkout = Path(__file__).resolve().parents[1].parent
        roots = [Path(os.environ["STRATA_SYCL_ROOT"])] if os.environ.get("STRATA_SYCL_ROOT") else []
        roots += [checkout, checkout.parent]
        for root in roots:
            try:
                if (root / rest).exists():
                    return root / rest
            except OSError:
                continue
        return roots[0] / rest
    return folder


def mtp_ready(args: list[Any]) -> bool | None:
    """Is the MTP layer this start would load on this computer? ``--mtp <folder>`` with its ``experts.bin`` (or, on a Mac, ``mtp-q2_0.gguf`` beside the folder).
    None (not known, taken as there) when the arguments name no layer at all (an Intel route, or a layer switched off) or a draft depth instead of a folder (Qwen3.6's
    ``--mtp 4``: that layer is its own). A DFlash2-only install keeps ``--mtp <folder>`` in the saved arguments for a later switch to the MTP, so the folder is looked at."""
    items = [str(a) for a in args or []]
    if "--mtp" not in items:
        return None
    value = _flag_value(args, "--mtp")
    if value is None or value.isdigit():
        return None
    folder = _sycl_host_path(value)
    try:
        return (folder / "experts.bin").is_file() or (folder.parent / "mtp-q2_0.gguf").is_file()
    except OSError:
        return False


VOCAB_NAME = "draft_vocab.bin"


#: The subsets a person can choose in setup (``--draft-vocab``), by name: the files Strata ships in data/ (setup.DRAFT_VOCABS names the same ones).
VOCAB_FILES = {"cjk": VOCAB_NAME, "en": "draft_vocab_en.bin", "cyrillic": "draft_vocab_cyrillic.bin", "fr": "draft_vocab_fr.bin", "latin": "draft_vocab_latin.bin", "arabic": "draft_vocab_arabic.bin"}
#: The sha256 of the 27-Han-token subset up to 0.1.26 (setup.OLD_DRAFT_VOCABS): a copy that is any shipped subset may be replaced by the person's later choice, a made-by-hand one never.
OLD_VOCAB_SHA256 = {"369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25"}


def shipped_vocab(choice: str | None = None) -> Path:
    """The draft vocabulary Strata ships with (``data/draft_vocab.bin``, also in the packaged Control), or the shipped subset named ``choice`` (cjk, en, cyrillic, fr)."""
    return Path(__file__).resolve().parents[1] / "data" / VOCAB_FILES.get(choice or "cjk", VOCAB_NAME)


# --------------------------------------------------------------------------------------------------- the vocabulary by the computer's language
#
# DFlash2 proposes tokens only from the draft vocabulary. The default one (cjk) holds English, code and every Chinese / Japanese / Korean token and misses 46% of the tokens of a Russian answer
# and 20-26% of German, Spanish, French and Polish ones. Measured on l620 (RESULTS-DRAFT-VOCAB.md): `cyrillic` gives Russian +26%, `latin` (English + the tokens of de / es / fr / pl text) +8 to +12%
# on those four, both within 0.3% of the default on English and code; either file costs 12-16% on Chinese and Japanese. So with no choice saved, the file follows the computer's languages, and
# anything that could mean Chinese, Japanese or Korean keeps the default (the costs are lopsided: the wrong file on CJK text costs far more than the right one gains elsewhere).

#: Language codes by the script their text is written in (the ones the vocabulary files cover: Cyrillic, Arabic, and the Latin script beyond English). Anything else (English, Hebrew, Hindi, Thai,
#: Greek...) says nothing.
_CJK_LANGS = frozenset("zh ja ko yue cmn wuu hak nan gan lzh".split())
_CYRILLIC_LANGS = frozenset("ru uk be bg mk sr kk ky tg mn tt ba cv ce os sah ab av kv udm".split())
_ARABIC_LANGS = frozenset("ar fa ur ps sd ckb ug prs".split())
_LATIN_LANGS = frozenset(("de fr es pt it nl pl cs sk sl hr bs ro hu sv da nb nn no fi et lv lt tr vi id ms ca gl eu af sq is ga cy mt fil tl sw "
                          "lb fo gd br oc rm eo la uz az tk hsb dsb ast an co fy sc se smn nds wa ln zu xh st tn yo ig ha so mg haw mi sm to").split())
_CJK_SCRIPTS = frozenset("hans hant hani jpan kore hang hira kana bopo".split())


def script_of_language(tag: Any) -> str:
    """The script group a language tag (``ru-RU``, ``ar-SA``, ``sr-Latn-RS``, ``de_DE.UTF-8``, ``sr_RS@latin``, ``zh-Hans``) says: ``cjk``, ``cyrillic``, ``arabic``, ``latin`` (a Latin-script language other than English) or ``""`` (English, another
    script, ``C`` / ``POSIX``, nothing readable)."""
    text = str(tag or "").strip()
    if not text:
        return ""
    low = text.lower()
    if low in ("c", "posix") or low.startswith(("c.", "posix.")):
        return ""
    modifier = ""
    if "@" in low:
        low, modifier = low.split("@", 1)
    low = low.split(".", 1)[0]
    parts = [p for p in low.replace("_", "-").split("-") if p]
    if not parts:
        return ""
    lang, scripts = parts[0], parts[1:]
    if any(p in _CJK_SCRIPTS for p in scripts) or lang in _CJK_LANGS:
        return "cjk"
    if "cyrl" in scripts or modifier == "cyrillic":
        return "cyrillic"
    if "arab" in scripts or modifier == "arabic":
        return "arabic"
    if "latn" in scripts or modifier == "latin":
        return "" if lang == "en" else "latin"
    if lang in _CYRILLIC_LANGS:
        return "cyrillic"
    if lang in _ARABIC_LANGS:
        return "arabic"
    if lang in _LATIN_LANGS:
        return "latin"
    return ""


def vocab_for_languages(ui: Any = (), region: Any = (), keyboards: Any = ()) -> tuple[str, str]:
    """(choice, language): the draft vocabulary for the computer's language signals, ``cjk`` (the default file) or ``cyrillic`` or ``latin``, and the language that decided ("" for the default). Each argument is a list of
    language tags: ``ui`` the display / interface languages, ``region`` the regional format (user locale), ``keyboards`` the installed keyboard-layout languages.
      any Chinese, Japanese or Korean signal anywhere -> the default;
      else a Cyrillic signal, or a Latin-script non-English signal, picks that file; when both kinds are present the first one in the UI languages wins, then the regional format, then the keyboards;
      no signal at all, English only, ``C`` / ``POSIX``, other scripts -> the default."""
    groups = [[(script_of_language(t), str(t)) for t in (g or ())] for g in (ui, region, keyboards)]
    seen = {s for g in groups for s, _ in g if s}
    if not seen or "cjk" in seen:
        return "cjk", ""
    for g in groups:
        for script, tag in g:
            if script:
                return script, tag.replace("_", "-").split(".", 1)[0].split("@", 1)[0].split("-", 1)[0].lower()
    return "cjk", ""


def _windows_names(call) -> list[str]:
    try:
        return [x for x in call() if x]
    except Exception:                        # noqa: BLE001 - a signal that cannot be read says nothing
        return []


def os_language_signals(env: Any = None, system: str | None = None) -> dict[str, list[str]]:
    """Every language signal this computer gives cheaply and locally: ``ui``, ``region``, ``keyboards`` (lists of tags). Linux and anywhere an environment is set: LANGUAGE, LC_ALL, LC_MESSAGES, LANG (display) and
    LC_CTYPE, LC_TIME, LC_NUMERIC, LC_MONETARY (regional); Windows: the preferred UI languages, the user locale and the installed keyboard layouts (kernel32 / user32 through ctypes); the Mac: the preferred
    languages and the locale from the user's global preferences file. A read that fails gives nothing for that signal; there is no waiting and no network."""
    from strata_control import sysinfo         # (the platform module's own call asks WMI with no timeout on Windows)
    env = os.environ if env is None else env
    system = system or sysinfo.system()
    ui: list[str] = []
    region: list[str] = []
    keyboards: list[str] = []
    try:
        ui += [x for x in str(env.get("LANGUAGE", "")).split(":") if x]
        ui += [str(env.get(k, "")) for k in ("LC_ALL", "LC_MESSAGES", "LANG") if env.get(k)]
        region += [str(env.get(k, "")) for k in ("LC_CTYPE", "LC_TIME", "LC_NUMERIC", "LC_MONETARY") if env.get(k)]
    except Exception:                        # noqa: BLE001
        pass
    if system == "Windows":
        ui_w, region_w, kb_w = _windows_languages()
        ui, region, keyboards = ui_w + ui, region_w + region, kb_w
    elif system == "Darwin":
        try:
            import plistlib
            with open(Path.home() / "Library" / "Preferences" / ".GlobalPreferences.plist", "rb") as fh:
                prefs = plistlib.load(fh)
            ui = [str(x) for x in prefs.get("AppleLanguages") or []] + ui
            if prefs.get("AppleLocale"):
                region = [str(prefs["AppleLocale"])] + region
        except Exception:                    # noqa: BLE001
            pass
    return {"ui": ui, "region": region, "keyboards": keyboards}


def computer_language_signals() -> dict[str, list[str]]:
    """The signals of THIS computer (os_language_signals with its own environment); the one name the tests replace so that no result depends on the language of the box that runs them."""
    return os_language_signals()


def _windows_languages() -> tuple[list[str], list[str], list[str]]:
    """(UI languages, user locale, keyboard-layout languages) as locale names on Windows, each read on its own so one failure leaves the others."""
    ui: list[str] = []
    region: list[str] = []
    keyboards: list[str] = []
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
    except Exception:                        # noqa: BLE001
        return ui, region, keyboards

    def locale_name(langid: int) -> str:
        buf = ctypes.create_unicode_buffer(85)
        return buf.value if k32.LCIDToLocaleName(langid & 0xFFFF, buf, 85, 0) > 0 else ""

    try:
        count = wintypes.ULONG(0)
        size = wintypes.ULONG(0)
        if k32.GetUserPreferredUILanguages(0x8, ctypes.byref(count), None, ctypes.byref(size)) and size.value:
            raw = ctypes.create_unicode_buffer(size.value)
            if k32.GetUserPreferredUILanguages(0x8, ctypes.byref(count), raw, ctypes.byref(size)):
                ui = [x for x in ctypes.wstring_at(ctypes.addressof(raw), size.value).split("\x00") if x]
    except Exception:                        # noqa: BLE001
        pass
    if not ui:
        try:
            ui = [x for x in (locale_name(k32.GetUserDefaultUILanguage()),) if x]
        except Exception:                    # noqa: BLE001
            pass
    try:
        buf = ctypes.create_unicode_buffer(85)
        if k32.GetUserDefaultLocaleName(buf, 85) > 0 and buf.value:
            region = [buf.value]
    except Exception:                        # noqa: BLE001
        pass
    try:
        u32 = ctypes.windll.user32
        u32.GetKeyboardLayoutList.restype = ctypes.c_int
        n = u32.GetKeyboardLayoutList(0, None)
        if 0 < n <= 64:
            layouts = (ctypes.c_void_p * n)()
            got = u32.GetKeyboardLayoutList(n, layouts)
            keyboards = [x for x in (locale_name(int(layouts[i] or 0) & 0xFFFF) for i in range(max(0, got))) if x]
    except Exception:                        # noqa: BLE001
        pass
    return ui, region, keyboards


def vocab_ids_fit(path: Path, n_vocab: int | None = None) -> bool:
    """Is this file a draft vocabulary of the model's tokenizer: whole int32 ids, none below zero or past the vocabulary (the drafter pack's own vocabulary size, 248,320 for Qwen3.8-Flash-Next)?"""
    import array
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    if not data or len(data) % 4:
        return False
    ids = array.array("i")
    ids.frombytes(data)
    if sys.byteorder == "big":
        ids.byteswap()
    return min(ids) >= 0 and max(ids) < (n_vocab or PACK_TARGET["vocab"])


def locale_unsupported_script(signals: dict[str, list[str]] | None = None) -> bool:
    """F7/D1: True when the computer's primary UI language is a real non-English script that none of Strata's
    short draft vocabularies cover (e.g. Thai, Hindi, Hebrew, Greek), so MTP should score the full vocab instead
    of restricting to an English/CJK shortlist."""
    try:
        sig = signals if signals is not None else computer_language_signals()
    except Exception:  # noqa: BLE001
        return False
    ui = list((sig or {}).get("ui") or ())
    if not ui:
        return False
    first = str(ui[0] or "").strip().lower()
    if not first or first in ("c", "posix") or first.startswith(("c.", "posix.")):
        return False
    if script_of_language(first):
        return False
    lang = first.replace("_", "-").split(".", 1)[0].split("@", 1)[0].split("-", 1)[0]
    return bool(lang) and lang != "en"


def auto_vocab(cfg: dict, args: list[str], current: Path | None, form: str | None, data_dir: str | Path | None = None,
               signals: dict[str, list[str]] | None = None, pack: str | Path | None = None) -> tuple[Path | None, str]:
    """(file, line) for a DFlash2 start: the draft vocabulary file and one log line saying which and why. The person's own choice always wins and is kept as it was: ``draft_vocab`` saved in the run config (setup
    ``--draft-vocab``, also when it is the default one) or ``--mtp-draft-vocab`` in the arguments. Otherwise the file follows the computer's languages (vocab_for_languages) when the engine takes the file by name
    (FORM_FILE, or an engine nobody can tell: the usual form), the shipped file is here and fits this model's vocabulary; anything else is today's default, said nothing about. Nothing is written to the config: it is worked out at every start.
    ``pack``: the file a run config names itself, whose own vocabulary the shipped subset must fit (pack_target)."""
    name = lambda p: Path(p).name if p else "none"       # noqa: E731
    saved = cfg.get("draft_vocab")
    if saved or _flag_value(args, "--mtp-draft-vocab") or _flag_value(cfg.get("user_args") or [], "--mtp-draft-vocab"):
        return current, f"draft vocabulary: {name(current)} (set by you)"
    if form not in (None, FORM_FILE) or current is None:           # (None: the engine program is not known: the usual form, the file by name)
        return current, f"draft vocabulary: {name(current)} (the default)"
    try:
        sig = signals if signals is not None else computer_language_signals()
        choice, language = vocab_for_languages(sig.get("ui"), sig.get("region"), sig.get("keyboards"))
    except Exception:                        # noqa: BLE001 - no answer means the default
        choice, language = "cjk", ""
    if choice != "cjk":
        picked = shipped_vocab(choice)
        if picked.is_file() and vocab_ids_fit(picked, pack_target(data_dir, pack)["vocab"]):
            return picked, f"draft vocabulary: {picked.name} (by this computer's language: {language})"
    return current, f"draft vocabulary: {name(current)} (the default)"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vocab_target(data_dir: str | Path) -> Path:
    """Where the DFlash2 install keeps its copy of the draft vocabulary: next to the pack, so an install that never downloaded the MTP layer has one."""
    return Path(data_dir) / FOLDER / VOCAB_NAME


def refresh_vocab(data_dir: str | Path | None, choice: str = "cjk") -> Path | None:
    """Put the subset the person chose in setup (``--draft-vocab``) beside the DFlash2 pack, where a DFlash2 start reads it when the MTP folder has none. The copy is made when
    it is missing and replaced when it is a shipped subset other than the chosen one (a later choice, or an install from before the choice reached DFlash2); a subset made by hand
    stays. Same rule as setup.refresh_draft_vocab for the MTP folder. None when it cannot be had."""
    if not data_dir:
        return None
    target = vocab_target(data_dir)
    try:
        new = shipped_vocab(choice)
        if not new.is_file():
            return provide_vocab(data_dir)
        if target.is_file() and target.stat().st_size > 0:
            old = _sha256(target)
            shipped_hashes = OLD_VOCAB_SHA256 | {_sha256(shipped_vocab(c)) for c in VOCAB_FILES if shipped_vocab(c).is_file()}
            if old == _sha256(new) or old not in shipped_hashes:
                return target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(new.read_bytes())
        tmp.replace(target)
        return target
    except OSError:
        return None


def provide_vocab(data_dir: str | Path | None, choice: str | None = None) -> Path | None:
    """Make sure the DFlash2 folder holds the draft vocabulary (a local copy of the file Strata ships; no network). Called by the drafter's fetch and by
    setup's DFlash2 step, so a fresh install that selected only DFlash2 has everything the engine needs. None when it cannot be had.
    Without ``choice`` a copy that is there is never touched (the fetch must not undo the person's setup choice); with it (setup) see refresh_vocab."""
    if not data_dir:
        return None
    if choice is not None:
        return refresh_vocab(data_dir, choice)
    target = vocab_target(data_dir)
    try:
        if target.is_file() and target.stat().st_size > 0:
            return target
        source = shipped_vocab()
        if not source.is_file():
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(source.read_bytes())
        tmp.replace(target)
        return target
    except OSError:
        return None


def vocab_path(args: list[Any], data_dir: str | Path | None = None) -> Path | None:
    """The draft vocabulary DFlash2 reads its draft head from: the person's own ``--mtp-draft-vocab``, else the one in the model's MTP folder (the subset the
    person chose in setup), else the copy the DFlash2 install keeps, else the default subset Strata ships. None when none of them is on this computer."""
    given = _flag_value(args, "--mtp-draft-vocab")
    if given and Path(given).is_file():
        return Path(given)
    folder = _flag_value(args, "--mtp")
    if folder and not folder.isdigit() and (Path(folder) / VOCAB_NAME).is_file():
        return Path(folder) / VOCAB_NAME
    if data_dir and vocab_target(data_dir).is_file():
        return vocab_target(data_dir)
    shipped = shipped_vocab()
    return shipped if shipped.is_file() else None


def can_run_dflash2(model_name: str | None, family: str | None, backend: str | None, archs: Any = None, *, named: bool = False,
                    pack: str | Path | None = None) -> bool:
    """Is this model one the drafter was made for (``named``: or one it runs on when chosen by name, the Coder; ``pack``: or one a run config names its own
    drafter file for), and does this computer's engine have the DFlash2 code? (The disk and the mode of the start are not looked at.)"""
    return bool(supported_model(model_name, family, named=named, pack=pack) and ENGINE_SERVES_DFLASH2 and backend is not None and hardware_support(backend, archs).can_run)


def canonical_pack(args: list[Any] | None = None) -> bool:
    """#7090: does ``--pack`` in these engine arguments name the canonical pack: a folder with experts.bin and no native_experts.txt (setup builds it for Q2_0 on a CPU with
    AVX-512, tools/strata_pack.py)? The engine's DFlash2 refuses such a pack ("it needs a native pack") and, with no MTP to draft instead, ends the start. No --pack, a folder that
    is not there or one that is empty or half built (neither file) is not known: False."""
    pack = _flag_value(list(args or []), "--pack")
    if not pack:
        return False
    try:
        folder = Path(pack)
        return (folder / "experts.bin").is_file() and not (folder / "native_experts.txt").is_file()
    except OSError:
        return False


#: Owner decision 2026-12-03 09:05: Qwen IQ2_XS and IQ3_S on an Intel Arc on Windows default to FAST mode (DFlash2, --spec 6), the same as Linux Arc, so this is False; plain decode stays available (below).
#: Intel Arc (the SYCL engine), Qwen3.8-Flash-Next IQ2_XS and IQ3_S: True = Auto is NO drafter, the plain decode QFN-B70 gated on the B70.  With DFlash2 (Auto's pick wherever the engine has it) the Windows run starts with
#: `--spec 6` and the drafter (decode 77-114 tok/s, about twice plain, acceptance 90 %), which was not gated: speculation with this pack is not bit-equal to plain decode (near-tie flips from token 56 to 185 with spec 2).
#: ONE switch: False (now) = Auto is DFlash2 on Intel (speed); True = plain decode by default (exact).  The person can name a drafter or Off in Settings either way: with Off a Windows Intel IQ2_XS / IQ3_S install is written
#: with `--suffix-draft 0` (strata_cli/launch/adopt.py), which is the plain decode (a 2-token window, no draft proposed).
INTEL_PLAIN_BY_DEFAULT = False
#: The platforms it applies to (sys.platform prefixes).  Windows only for now: that is where the B70 gate measured it and where the app's Load put DFlash2 on without a gate.  Linux Arc keeps its tuned
#: DFlash2 default for IQ3_S (CLASS_DEFAULTS, tests/terminal/test_drafting_tuned.py); add "linux" here, and update those tests, if the owner wants the plain decode there too.
INTEL_PLAIN_PLATFORMS = ("win",)
INTEL_PLAIN_PACKS = re.compile(r"^qwen3\.8-flash-next-(iq2_xs|iq3_s)$")


def _host_platform() -> str:
    return sys.platform


def qwen4_auto_plain(backend: str | None, model_name: str | None, vram_mib: float | None) -> bool:
    """Does Auto mean no drafter for this Qwen4 build on this card: the build is in qwen4_fit.MTP_AUTO_OFF_BUILDS (Ultra), the engine is CUDA and the card (the ONE card of the start, MiB; None = not known,
    several cards or a shared-memory chip: not known to be short) holds less than the Control's own fit number for the whole build.  Only Auto: Drafting MTP by name always starts the drafter.
    Intel Arc (sycl) has its own rule (qwen4_fit.mtp_auto_off_build): plain unless the build is a GSQ-RCO build or Compact / Balanced AND the card holds it; a card not known counts as not holding it.
    AMD (hip) too: a .strata tier whose experts spill out of the card is plain (qwen4_fit.HIP_SPILL_PLAIN_WHY)."""
    if str(backend or "").strip().lower() == "sycl":
        try:
            from strata_control import qwen4_family, qwen4_fit
            build = qwen4_family.build_of_model_name(model_name)
            return build is not None and qwen4_fit.mtp_auto_off_build(build, float(vram_mib) / 1024.0 if vram_mib else None, "sycl") is not None
        except Exception:                                  # noqa: BLE001
            return False
    if not vram_mib:
        return False
    try:
        from strata_control import qwen4_family, qwen4_fit
        build = qwen4_family.build_of_model_name(model_name)
        return build is not None and qwen4_fit.mtp_auto_off_build(build, float(vram_mib) / 1024.0, backend) is not None
    except Exception:                                      # noqa: BLE001 - an unreadable name or table means "not known to be short"
        return False


QWEN4_SYCL_NOFIT = "the draft layer is off for this build on this card: it does not fit in video memory, and on Intel Arc that changes the answers"


def qwen4_sycl_nofit(backend: str | None, model_name: str | None, vram_mib: float | None, drafter: str) -> bool:
    """Intel Arc only: MTP named by the person is not started for a Qwen4 build that does not fit the card (qwen4_fit.sycl_drafter_unfit; GATE-INTEL 2026-12-08).
    Adaptive DFlash2 stays ON under spill on Intel Arc Battlemage (0.2.37: verified 128/128 exact parity and +87% decode speedup under spill).
    Unknown video memory: False (what it did before).  Never raises."""
    if str(backend or "").strip().lower() != "sycl" or not vram_mib or str(drafter or "").strip().lower() == "dflash2":
        return False
    try:
        from strata_control import qwen4_family, qwen4_fit
        build = qwen4_family.build_of_model_name(model_name)
        return build is not None and qwen4_fit.sycl_drafter_unfit(build, float(vram_mib) / 1024.0, "mtp")
    except Exception:                                      # noqa: BLE001
        return False


def intel_plain(backend: str | None, model_name: str | None) -> bool:
    """Does Auto mean no drafter for this model on this engine (INTEL_PLAIN_BY_DEFAULT): the SYCL engine, one of INTEL_PLAIN_PACKS, on a platform of INTEL_PLAIN_PLATFORMS."""
    return bool(INTEL_PLAIN_BY_DEFAULT and str(backend or "").strip().lower() == "sycl" and _host_platform().startswith(INTEL_PLAIN_PLATFORMS)
                and INTEL_PLAIN_PACKS.match(str(model_name or "").strip().lower()))


def qwen4_r9700_win_split_blocks_df2(backend: str | None, archs: Any, args: list[Any] | None = None, *,
                                     split: bool = False, platform: str | None = None) -> bool:
    """#10020: Dual-R9700 (gfx1201) under Windows with DFlash2 + --layer-split crashes on the first request,
    while MTP works. Check --layer-split in args (or split=True), never card count (idle cards appear in archs)."""
    plat = _host_platform() if platform is None else platform
    if not str(plat or "").lower().startswith("win"):
        return False
    if str(backend or "").strip().lower() != "hip":
        return False
    items = [str(a) for a in (args or ())]
    if not (split or "--layer-split" in items):
        return False
    cards = [archs] if isinstance(archs, str) else list(archs or ())
    return any(str(a).strip().lower() == "gfx1201" for a in cards)


def qwen4_sycl_auto_dflash2(backend: str | None, archs: Any = None, *, engine: str | os.PathLike[str] | None = None) -> bool:
    """U1 (Intel Arc Battlemage): Auto enables DFlash2 for single-chat Qwen4 starts (-30% to -36% latency resident, +87% under spill, 100% lossless).
    Explicit non-Battlemage Intel archs (Alchemist acm-*/arc_a, Skylake, Xe3) stay on MTP/plain."""
    if str(backend or "").strip().lower() != "sycl":
        return False
    cards = [archs] if isinstance(archs, str) else list(archs or ())
    low = [str(c).strip().lower() for c in cards if str(c).strip()]
    if low and any(a.startswith(("acm-", "arc_a", "skl-", "xe3", "ptl")) for a in low):
        return False
    return bool(ENGINE_SERVES_DFLASH2 and qwen4_arch_ok(backend, archs) and engine_reads_qwen4_dflash2(engine))


#: L5: Per-card / per-backend default drafter table for Qwen4-35B-A3B under Auto.
#: Each entry is `(backend, arch_prefixes, drafter)` checked in order before the generic MTP fallback:
#: - Intel Battlemage (`bmg`) on SYCL -> DFlash2 (U1: verified faster both resident and under spill, 100% lossless).
#: - Intel Alchemist / other (`acm`, `skl`, `xe3`) on SYCL -> MTP (or plain when build spills via `qwen4_auto_plain`).
#: - NVIDIA CUDA (Blackwell/Ada/Ampere/Turing/GB10) and AMD HIP (RDNA4/RDNA3/RDNA3.5/RDNA2) -> MTP when build fits
#:   (backed off to plain `"off"` on tight spill cards via `qwen4_auto_plain`), and Apple Metal -> MTP.
QWEN4_CARD_DRAFTER_TABLE: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("sycl", ("bmg-", "bmg_"), "dflash2"),
    ("sycl", ("acm-", "arc_a", "skl-", "xe3", "ptl"), "mtp"),
    ("cuda", ("sm_120", "sm_121", "sm_100", "sm_90", "sm_89", "sm_86", "sm_80", "sm_75"), "mtp"),
    ("hip", ("gfx120", "gfx115", "gfx110", "gfx103"), "mtp"),
    ("metal", (), "mtp"),
)


def qwen4_card_drafter(backend: str | None, archs: Any = None, *, model_name: str | None = None,
                       vram_mib: float | None = None, args: list[Any] | None = None,
                       engine: str | os.PathLike[str] | None = None) -> str:
    """L5: Choose the Auto drafter for Qwen4-35B-A3B from `QWEN4_CARD_DRAFTER_TABLE` + tight-card spill rules."""
    be = str(backend or "").strip().lower()
    cards = [archs] if isinstance(archs, str) else list(archs or ())
    low_archs = [str(c).strip().lower() for c in cards if str(c).strip()]
    if be == "sycl" and qwen4_sycl_auto_dflash2(be, archs, engine=engine):
        return "dflash2"
    chosen = "mtp"
    for row_be, prefixes, drafter in QWEN4_CARD_DRAFTER_TABLE:
        if row_be != be:
            continue
        if not prefixes or any(a.startswith(prefixes) for a in low_archs):
            chosen = drafter
            break
    if chosen == "dflash2":
        if qwen4_r9700_win_split_blocks_df2(be, archs, args) or not (
            ENGINE_SERVES_DFLASH2 and qwen4_arch_ok(be, archs) and engine_reads_qwen4_dflash2(engine)
        ):
            chosen = "mtp"
    if chosen == "mtp" and qwen4_auto_plain(be, model_name, vram_mib):
        return "off"
    return chosen


def choice_of(mode: Any, *, model_name: str | None = None, family: str | None = None, backend: str | None = None, archs: Any = None,
              args: list[Any] | None = None, vram_mib: float | None = None, canonical: bool | None = None,
              pack: str | Path | None = None, engine: str | os.PathLike[str] | None = None) -> str:
    """The drafter the choice means for this model on this computer, before anything is looked up on disk: ``dflash2``, ``mtp`` or ``off``. Auto is DFlash2 wherever
    the engine has it (DFLASH2_BACKENDS) and the model is one it was made for, the MTP everywhere else and for a set whose entry in SET_DEFAULTS says MTP; DFlash2 asked for by name
    where it cannot run is MTP. Auto is also the MTP on a canonical pack (#7090; ``canonical`` says so for a pack that is not built yet, None reads ``--pack`` in ``args``):
    the engine's DFlash2 needs a native pack.  ``pack``: the drafter file this run config names itself (custom_pack): the model-family gate does not apply."""
    asked = normalize(mode)
    if asked == "off":
        return "off"
    if asked in ("mtp", "dflash2") and pack is None and is_qwen4_model(model_name, family, args=args) and qwen4_sycl_nofit(backend, model_name, vram_mib, asked):
        return "off"                                          # Intel Arc, the build does not fit the card with that drafter: plain + lookup (QWEN4_SYCL_NOFIT)
    if asked == "mtp":
        return "mtp"
    if pack is None and is_qwen4_model(model_name, family, args=args):
        if asked == "auto":
            return qwen4_card_drafter(backend, archs, model_name=model_name, vram_mib=vram_mib, args=args, engine=engine)
        if asked != "dflash2":
            return "mtp"
        if qwen4_r9700_win_split_blocks_df2(backend, archs, args):
            return "mtp"
        return "dflash2" if (ENGINE_SERVES_DFLASH2 and qwen4_arch_ok(backend, archs)
                             and engine_reads_qwen4_dflash2(engine)) else "mtp"
    if asked == "auto" and intel_plain(backend, model_name):
        return "off"                                          # Intel Arc IQ2_XS / IQ3_S: the plain decode that was gated (INTEL_PLAIN_BY_DEFAULT)
    if asked == "auto" and str(backend or "").strip().lower() != "metal" and (canonical_pack(args) if canonical is None else canonical):
        return "mtp"                                          # the canonical pack (the AVX-512 Q2_0): DFlash2 would end the start (#7090)
    entry = default_for(backend, model_name)
    if asked == "auto" and entry is not None and entry.drafter == "mtp":
        return "mtp"                                          # a set whose measured default on this engine family is the MTP (SET_DEFAULTS)
    if asked == "auto" and auto_mtp_only(backend, archs):
        return "mtp"                                          # a card where Auto keeps the MTP for now (AUTO_MTP)
    klass = class_entry(backend, model_name, archs, args=args, vram_mib=vram_mib)
    if asked == "auto" and klass is not None and klass.drafter == "mtp":
        return "mtp"                                          # this set on this class of card (CLASS_DEFAULTS)
    if asked == "auto" and klass is None and auto_mtp_faster(backend, archs, model_name, args=args, vram_mib=vram_mib):
        return "mtp"                                          # a card where the MTP measured faster than DFlash2 (AUTO_MTP_FASTER, sm_86); a class entry still wins
    named = asked == "dflash2" or (asked == "auto" and auto_dflash2_named(backend, archs, model_name, family))      # the Coder on a card where Auto is DFlash2 (AUTO_DFLASH2_NAMED)
    return "dflash2" if can_run_dflash2(model_name, family, backend, archs, named=named, pack=pack) else "mtp"


def decide(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
           backend: str | None = None, archs: Any = None, mtp_here: bool | None = None, blocked: bool = False, vocab_here: bool = True,
           args: list[Any] | None = None, vram_mib: float | None = None, slots_none: bool = False, pack: str | Path | None = None,
           mtp_dropped: bool = False, tap: str | None = None, engine: str | os.PathLike[str] | None = None) -> Decision:
    """The drafter a start uses. Never raises. ``slots_none`` (slots_draft_nothing of the start's arguments and request count; False when the caller cannot know it): the reason for a
    DFlash2 that is not available here is NONE_IN_SLOTS instead of NOT_HERE, so the plan says what the server says. One drafter, never two. A choice that cannot be applied becomes the other drafter when that one is on this computer,
    else none, with a note in plain words. ``mtp_here`` says whether the MTP layer is on disk (None: not known, taken as there), ``blocked`` that this start is a layer
    split or has several requests at once (see blocked_by), ``vocab_here`` that the draft vocabulary DFlash2 needs is there. ``klass`` is not used any more (Auto
    does not depend on the kind of card) and stays only so the callers keep working. ``pack`` pins the person's own runtime file instead of the automatic selection
    (a run config's own DFlash2 pack, custom_pack): its exact file is what must be there, and its presence also lifts the model-family gate. ``tap``: which tensor of
    each target layer that pack reads (TAP_STYLES; ``block-input`` adds ``--draft-tap block-input``)."""
    asked = normalize(mode)
    if asked == "off":
        return Decision(asked, "off")
    if pack is None and is_qwen4_model(model_name, family, args=args):
        have_mtp = mtp_here is not False
        if asked in ("mtp", "dflash2") and qwen4_sycl_nofit(backend, model_name, vram_mib, asked):
            return Decision(asked, "off", QWEN4_SYCL_NOFIT)       # Intel Arc: the build does not fit the card with that drafter: plain + lookup, and the person is told
        if asked != "dflash2":
            if asked == "auto" and qwen4_sycl_auto_dflash2(backend, archs, engine=engine) and not blocked and vocab_here and qwen4_pack_ready(data_dir, engine):
                q4_pack = qwen4_pack_path(data_dir, engine, vram_mib=vram_mib, backend=backend, archs=archs)
                return Decision(asked, "dflash2", flags=engine_flags(q4_pack, tap=tap or QWEN4_TAP, engine=engine))
            if asked == "auto" and qwen4_auto_plain(backend, model_name, vram_mib):
                return Decision(asked, "off", qwen4_plain_note(backend, model_name, vram_mib))
            return Decision(asked, "mtp") if have_mtp else Decision(asked, "off", NONE_HERE)
        if not qwen4_arch_ok(backend, archs):
            return Decision(asked, "mtp", NOT_THIS_CARD) if have_mtp else Decision(asked, "off", NONE_HERE)
        if qwen4_r9700_win_split_blocks_df2(backend, archs, args):
            return Decision(asked, "mtp", NOT_HERE) if have_mtp else Decision(asked, "off", NONE_HERE)
        if not (ENGINE_SERVES_DFLASH2 and engine_reads_qwen4_dflash2(engine)):
            return Decision(asked, "mtp", NOT_SERVED) if have_mtp else Decision(asked, "off", NONE_HERE)
        reason = NOT_HERE if (blocked or not vocab_here) else NOT_DOWNLOADED if not qwen4_pack_ready(data_dir, engine) else ""
        if not reason:
            q4_pack = qwen4_pack_path(data_dir, engine, vram_mib=vram_mib, backend=backend, archs=archs)
            return Decision(asked, "dflash2", flags=engine_flags(q4_pack, tap=tap or QWEN4_TAP, engine=engine))
        return Decision(asked, "mtp", reason) if have_mtp else Decision(asked, "off", NONE_HERE)
    if asked == "auto" and intel_plain(backend, model_name):
        return Decision(asked, "off")                         # no drafter, no note: it is what Auto means here
    want = choice_of(asked, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib, pack=pack, engine=engine)
    have_mtp = mtp_here is not False
    # DFlash2 stands in for a missing MTP layer wherever it may run on this card: also where Auto picks the MTP for the card class (the 12 GB card with IQ3_S), so a
    # start never goes without a drafter while one is on disk; not where Auto keeps the MTP because DFlash2 stalls there (AUTO_MTP, gfx1201)
    # (and never as the stand-in for a chosen MTP either: owner 11-15, a chosen drafter stays chosen and its fallback must be safe on the card; DFlash2 named by
    # itself is the person's own choice and is not looked at here)
    runnable = can_run_dflash2(model_name, family, backend, archs, named=asked == "dflash2" or (asked == "auto" and auto_dflash2_named(backend, archs, model_name, family)),
                               pack=pack) and not (asked != "dflash2" and auto_mtp_only(backend, archs))
    if asked != "dflash2" and str(backend or "").strip().lower() != "metal" and canonical_pack(args):
        runnable = False                            # #7090: not a stand-in on a canonical pack either (the engine refuses it: "it needs a native pack"); the start goes without a drafter, and the safety net fetches the MTP

    def ready() -> bool:
        return pack_ready(None, pack) if pack is not None else drafter_ready(data_dir, model_name, backend)

    if want == "dflash2":
        reason = NOT_HERE if (blocked or not vocab_here) else NOT_DOWNLOADED if not ready() else ""
        if reason == NOT_HERE and (slots_none or mtp_dropped):
            reason = NONE_IN_SLOTS
        if not reason:
            return Decision(asked, "dflash2", flags=engine_flags(pack if pack is not None else pack_path(data_dir), tap=tap, engine=engine))
        return Decision(asked, "mtp", reason) if have_mtp else Decision(asked, "off", NONE_HERE)
    # the MTP: asked for, or all there is where DFlash2 cannot run
    if have_mtp:
        why = ""
        if asked == "dflash2":                      # named, and it cannot run on this model or this computer
            why = NOT_SUPPORTED if not supported_model(model_name, family, named=True, pack=pack) else NOT_SERVED if not ENGINE_SERVES_DFLASH2 else NOT_THIS_CARD
        elif mtp_dropped:                           # --batch-mtp on a layer split whose slots are pipelined: the engine drops it, the slots draft nothing (batch_mtp_dropped)
            why = NONE_IN_SLOTS
        return Decision(asked, "mtp", why)
    # the layer is not on this computer: DFlash2 instead when it can run and its pack is here (said), else none (said)
    if runnable and not blocked and vocab_here and ready():
        return Decision(asked, "dflash2", NO_MTP, engine_flags(pack if pack is not None else pack_path(data_dir), tap=tap, engine=engine))
    return Decision(asked, "off", NONE_HERE)


ONE_REQUEST_NOTE = "DFlash2 answers one request at a time, so Strata set this model to one request at a time."
#: setup could not fetch the MTP layer because the computer is offline (tools/mtp_fetch.py OFFLINE) and the start has no other drafter (owner, 11-15).
#: The app shows the same words (app/host/server/native-control.mjs installMtpLayer).
MTP_OFFLINE_NOTE = "There is no internet connection, so the draft layer can't be downloaded now. The model starts without it."


def wants_one_request(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, backend: str | None = None,
                      archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None, pack: str | Path | None = None,
                      **_ignored: Any) -> bool:
    """The choice means DFlash2 on this model and computer (named, or Auto where the engine has it; ``pack``: or the run config names its own drafter file): the model
    then starts with one request at a time, because the engine's request slots (``--batch``, which Strata fills in by itself on a card with room) are not filled in
    beside it. A number of requests the person chose stays as they chose it: with DFlash2 named the start runs DFlash2 with that many (a drafter per request), with Auto
    it loads the MTP and says so; the callers check that."""
    return choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib, pack=pack) == "dflash2"


def needs_conversion(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
                     backend: str | None = None, archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None,
                     pack: str | Path | None = None, engine: str | os.PathLike[str] | None = None, **_ignored: Any) -> bool:
    """Would this choice use DFlash2, is the Q4_0 pack here, and is the converted pack (Q4_0 selector) not made yet? (Then setup / Load makes it, locally, once.)
    False for a run config that names its own pack: the conversion is the pinned pack's, and a custom file is used as it is."""
    if pack is not None:
        return False
    if is_qwen4_model(model_name, family, args=args):
        return (choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib, engine=engine) == "dflash2"
                and qwen4_wants_selq4(engine, vram_mib=vram_mib, backend=backend, archs=archs)
                and bool(data_dir) and qwen4_pack_ok(data_dir) and not qwen4_converted_ok(data_dir))
    return (choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2"
            and bool(data_dir) and _here(Path(data_dir) / FOLDER / PACK_NAME) and not converted_ok(data_dir))


def needs_pack(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
               backend: str | None = None, archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None,
               pack: str | Path | None = None, engine: str | os.PathLike[str] | None = None, **_ignored: Any) -> bool:
    """Would this choice use the DFlash2 drafter if its file were here, and is it not here yet? (Then it is fetched before the start, once.)  Never for a run config
    that names its own pack: the person supplies that file, nothing is fetched for it (a missing one is said by the start's own line, not downloaded over)."""
    if pack is not None:
        return False
    if is_qwen4_model(model_name, family, args=args):
        return (choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib, engine=engine) == "dflash2"
                and not qwen4_pack_ready(data_dir, engine))
    return choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2" and not drafter_ready(data_dir, model_name, backend)


def needs_tuned(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
                backend: str | None = None, archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None,
                pack: str | Path | None = None, **_ignored: Any) -> bool:
    """Would this choice use DFlash2 with the tuned drafter (this set has an entry in SET_DEFAULTS) and is that file not here yet? (Setup, Load and `strata drafting fetch`
    fetch it, once; offline they skip it and the stock pack or the MTP runs.)  Never for a run config that names its own pack: the tuned files are the pinned sets'."""
    if pack is not None:
        return False
    return (choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2"
            and tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib) and bool(data_dir) and not tuned_ok(data_dir, tuned_variant(backend, model_name)))


def needs_mtp(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, backend: str | None = None,
              archs: Any = None, mtp_here: bool | None = None, args: list[Any] | None = None, vram_mib: float | None = None, **_ignored: Any) -> bool:
    """Would this choice use the MTP layer, and is it not on this computer yet? (A new install fetches only the drafter it will use; this is what a later switch
    to the MTP fetches, once.)"""
    return choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "mtp" and mtp_here is False


#: The engine options of the DFlash2 drafter; none of them goes with the MTP.
DRAFT_FLAGS = {"--draft": True, "--draft-model": True, "--draft-conf": True, "--draft-mtp-spec": True, "--draft-fallback": True, "--draft-cap": True,
               "--draft-rule": True, "--draft-mtp-min-p": True, "--draft-tap": True}
#: The engine options of the MTP layer; none of them goes with DFlash2 (``--mtp-max-t`` is left: DFlash2 reads it too).
MTP_ONLY_FLAGS = {"--mtp": True, "--mtp-q4": True, "--mtp-hnorm": True, "--mtp-window": True, "--mtp-draft-vocab": True, "--spec-min-p": True, "--spec-long-ctx": True, "--batch-mtp": False}


def _strip(args: list[Any], table: dict[str, bool]) -> list[str]:
    out: list[str] = []
    items = [str(a) for a in args]
    i = 0
    while i < len(items):
        if items[i] in table:
            i += 2 if table[items[i]] and i + 1 < len(items) and not items[i + 1].startswith("--") else 1
            continue
        out.append(items[i])
        i += 1
    return out


def strip_draft_flags(args: list[Any]) -> list[str]:
    """The arguments without the DFlash2 drafter's options (``--draft``, ``--draft-model``, ``--draft-fallback``, ``--draft-conf``... and their values)."""
    return _strip(args, DRAFT_FLAGS)


def strip_mtp_flags(args: list[Any]) -> list[str]:
    """The arguments without the MTP layer's options (``--mtp``, ``--mtp-q4``, ``--spec-min-p``, ``--batch-mtp``... and their values)."""
    return _strip(args, MTP_ONLY_FLAGS)


def data_dir_of(args: list[Any]) -> Path | None:
    """The model data folder an argument list belongs to: `--pack <data>/packs/<tag>`, `--mtp <data>/mtp/rt`, or `--model` / `--native` under `<data>/models/...`."""
    items = [str(a) for a in args]
    for flag, up in (("--pack", 2), ("--mtp", 2)):
        if flag in items and items.index(flag) + 1 < len(items):
            path = Path(items[items.index(flag) + 1])
            if flag == "--mtp" and path.name.isdigit():
                continue
            if flag == "--pack" and path.name == "pack" and len(path.parents) > 1 and path.parents[1].name in ("metal", "main"):
                # a .strata tier's converted files (qwen4_family.metal_paths / main_paths): <data>/models/<family>/<metal|main>/<tier>/pack, not <data>/packs/<tag>
                for parent in path.parents:
                    if parent.name.lower() == "models" and parent.parent != parent and parent.parent != parent.parent.parent:
                        return parent.parent
            cand = path.parents[up - 1] if len(path.parents) >= up else None
            return cand if (cand is not None and cand != cand.parent) else None
    for flag in ("--model", "--native", "--ple-gguf"):
        if flag in items and items.index(flag) + 1 < len(items):
            path = Path(items[items.index(flag) + 1])
            for parent in path.parents:
                if parent.name.lower() == "models" and parent.parent != parent and parent.parent != parent.parent.parent:
                    return parent.parent
    return None


def _flag_value(args: list[Any], flag: str) -> str | None:
    items = [str(a) for a in args or []]
    return items[items.index(flag) + 1] if flag in items and items.index(flag) + 1 < len(items) else None


def _without_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def _pack_target(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("rb") as f:
            head = f.read(_PACK_HEAD)
    except OSError:
        return None
    if len(head) < 12 or head[:4] != b"DF2P":
        return None
    (n,) = struct.unpack_from("<I", head, 8)
    facts = {}
    for ln in head[12:12 + n].decode("utf-8", "replace").splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0] == "cfg":
            try:
                if parts[1] in ("hidden", "vocab"):
                    facts[parts[1]] = int(parts[2])
                elif parts[1] == "taps":
                    facts["taps"] = tuple(int(x) for x in parts[2].split(","))
            except ValueError:
                pass
    return facts


def q4_lite_draft_mode(cfg: dict[str, Any], family: str | None = None, slots: int | float | None = 0) -> str | None:
    """An explicit DFlash2 pack for a Qwen4-35B target. Stock Flash-Next packs do not apply to this geometry."""
    mine = cfg.get("user_args") or []
    args = cfg.get("args") or []

    def option(flag: str) -> str | None:
        return _flag_value(mine, flag) or _flag_value(args, flag)

    mode = normalize(cfg.get("drafting"))
    pack = option("--draft-model")
    if not pack or (mode == "auto" and option("--draft") != "dflash2"):
        return None
    if mode == "auto" and request_count(args, slots) > 1:
        return None  # Auto keeps MTP / plain when parallel > 1 (owner, 2026-12-16: the default)
    if mode == "auto":  # --draft dflash2 was given explicitly
        mode = "dflash2"
    if any(str(value or "").lower() in ("q4_lite", "qwen4exp_q4_lite") for value in
           (family, cfg.get("family"), cfg.get("geometry"), cfg.get("arch"), cfg.get("model_name"))):
        return mode
    if cfg.get("exe") == "component:strata-q4-lite" or re.search(r"(?:^|/)qwen4-35b-a3b(?:$|[-_.])", str(cfg.get("model_name") or ""), re.I):
        return mode
    native = option("--native")
    directory = Path(cfg.get("cwd") or ".")
    facts = gguf_facts(directory / native) if native else None
    if facts:
        return mode if facts["arch"] == TARGET_ARCH and facts["hidden"] == 2048 and facts["layers"] in (40, 41) else None
    if TARGET_ARCH in (cfg.get("arch"), family, cfg.get("family")):
        target = _pack_target(directory / pack)
        if target and target.get("hidden") == 2048 and target.get("taps") == (19, 23, 27, 31, 35):
            return mode
    return None


def apply(cfg: dict[str, Any], *, klass: str = "other", data_dir: str | Path | None = None, family: str | None = None,
          backend: str | None = None, archs: Any = None, vram_mib: float | None = None, split: bool = False, slots: int = 0,
          engine: str | os.PathLike[str] | None = None, stages: int = 1) -> Decision:
    """Put the config's ``"drafting"`` choice on its engine arguments (in place): ONE drafter's options and none of the other's. DFlash2: no ``--mtp``, no MTP option,
    ``--draft dflash2 --draft-model <pack> --draft-fallback none --mtp-draft-vocab <file> --spec W --draft-conf C`` (W = window_for: 8 on Strix Halo and on cc 12.0 with >= 48 GB, else 6); the person's own ``--spec`` or ``--draft-conf``
    in ``user_args`` stays, as does an explicit ``--draft-model`` path. C is 0.35 where the card holds most experts and higher where fewer slots fit (conf_for_slots): from the person's own ``--expert-cache N``,
    else from ``vram_mib``, the memory of the one card (None: several cards, a shared-memory chip, unknown: 0.35). MTP: the arguments without any DFlash2 option.
    ``off``: neither (the draft layer's own switch, ``"mtp": false``). ``slots`` says that this start serves several requests at
    once: with Auto that is the MTP, said in one line (except the one class of slot_drafts_by_default: 2 requests on one large Blackwell card holding every expert, where it is
    DFlash2 with a drafter per request); with DFlash2 chosen by name it is DFlash2 with a drafter per request (blocked_by ``named``; ``split``, a layer
    split over several cards, is ignored: DFlash2 runs on it). A config from before this rule that names both drafters starts with the one chosen.
    A config that names its own DFlash2 pack (``"draft_model"`` / ``"dflash2": {"pack": ...}``, custom_pack) uses that exact file, whatever the model is
    called or which family it is: the family gate does not apply, the pinned pack, the tuned fallbacks and the conversion are not consulted, and its file is
    checked by custom_pack_ok (whole, unchanged) instead of against the pinned bytes. ``"dflash2": {"tap": "block-input"}`` (or ``"draft_tap"``) adds
    ``--draft-tap block-input``: the pack reads the next layer's input after its hyper-connection mix and norm (a Qwen4-style checkpoint), not the layer
    output the pinned packs read. Nothing else about the start changes: the window, the confidence and the vocabulary keep their usual rules (a ``--spec`` /
    ``--draft-conf`` / ``--mtp-draft-vocab`` in ``user_args`` stays the person's own).
    `engine` is the engine program that will start (None: not known, the usual flags): an engine that only takes `--mtp DIR` for the vocabulary gets that
    (still without the MTP layer), and an engine without `--draft-fallback` gets no DFlash2 flag at all (the MTP, said in one line)."""
    args = [str(a) for a in cfg.get("args") or []]
    if normalize(cfg.get("drafting")) == "manual":
        # The caller supplies all draft flags, including a model-specific pack.
        return Decision("manual", "dflash2" if _flag_value(args, "--draft") == "dflash2" else "mtp")
    if cfg.get("split_engine_note") and _flag_value(args, "--draft") == "dflash2":   # the all-cards split engine started with DFlash2 as its drafter (split_engine.split_config): its flags are its own, nothing is added or taken out
        return Decision("dflash2", "dflash2")
    mine = cfg.get("user_args") or []
    q4_mode = q4_lite_draft_mode(cfg, family, slots=slots)
    if q4_mode == "dflash2" and custom_pack(cfg) is not None and not _flag_value(mine, "--draft-model"):
        # #10841: a previous launch can leave --draft-model in args; validate the config's own pack below, as on first start.
        q4_mode = None
    if q4_mode is not None:
        from . import user_args
        args = user_args.merge(args, cfg.get("user_args"))
        if q4_mode in ("off", "mtp"):
            base = strip_draft_flags(args)
            cfg["args"] = strip_mtp_flags(base) if q4_mode == "off" else base
            cfg["mtp"] = q4_mode == "mtp"
            return Decision(q4_mode, q4_mode)
        form = engine_form(engine)
        if backend == "sycl" and form == FORM_FILE:
            from . import qwen4_family

            if qwen4_family.is_main_converted_config(cfg, args):
                cards = [archs] if isinstance(archs, str) else archs or ()
                arch_ok = {str(card).strip().lower() for card in cards} == {"arc_b"}
                blocked = blocked_by(args, split=split, slots=slots, named=True, backend=backend)
                pack = _flag_value(args, "--draft-model")
                vocab = _flag_value(args, "--mtp-draft-vocab") or vocab_path(args, data_dir)
                if arch_ok and engine_reads_qwen4_dflash2(engine) and not blocked and pack and vocab:
                    tap = custom_tap(cfg) or _flag_value(args, "--draft-tap") or QWEN4_TAP
                    flags = list(engine_flags(pack, vocab, form, tap=tap, engine=engine))
                    flags[flags.index("--spec") + 1] = str(QWEN4_GGUF_WINDOW)
                    flags[flags.index("--draft-conf") + 1] = f"{QWEN4_GGUF_CONF:g}"
                    base = _without_flag(strip_mtp_flags(args), "--draft")
                    if _flag_value(mine, "--spec") is None:
                        base = _without_flag(base, "--spec")
                    if _flag_value(mine, "--draft-conf") is None:
                        base = _without_flag(base, "--draft-conf")
                    cfg["args"] = user_args.merge(flags, base)
                    return Decision("dflash2", "dflash2", flags=tuple(flags))
                cfg["args"] = strip_draft_flags(args)
                reason = NOT_THIS_CARD if not arch_ok else NOT_SERVED if not engine_reads_qwen4_dflash2(engine) else NOT_HERE
                return Decision("dflash2", "mtp", reason)
        hip_ok = backend == "hip" and qwen4_hip_df2_window(archs) is not None
        if (backend not in ("cuda", "sycl") and not hip_ok) or form == FORM_NONE:   # CUDA, SYCL, and supported Radeon classes (QWEN4_HIP_DF2_CLASSES)
            cfg["args"] = strip_draft_flags(args)
            return Decision("dflash2", "mtp", NOT_THIS_CARD if (backend not in ("cuda", "sycl") and not hip_ok) else NOT_SERVED)
        pack = _flag_value(args, "--draft-model")
        head = (cfg.get("env") or {}).get("STRATA_DF2_HEAD", os.getenv("STRATA_DF2_HEAD", ""))
        vocab = None
        if not str(head).startswith("n") and not (_flag_value(args, "--mtp-draft-vocab") or _flag_value(args, "--mtp")):
            vocab = vocab_path(args, data_dir)
        tap = custom_tap(cfg) or (_flag_value(mine, "--draft-tap") or _flag_value(args, "--draft-tap") or None)
        flags = engine_flags(pack, vocab, form, tap=tap, engine=engine)
        cfg["args"] = user_args.merge(list(flags), _without_flag(args, "--draft"))
        return Decision("dflash2", "dflash2", flags=flags)
    pinned_pack = _flag_value(mine, "--draft-model")     # the person's own drafter file, in either place: the config's keys or --draft-model in user_args
    name = cfg.get("model_name")
    named_pack = custom_pack(cfg) or (Path(pinned_pack) if pinned_pack else None)     # a named pack is the person's assertion: the family gate does not apply
    fit = ""
    if not supported_model(name, family, pack=named_pack):
        # the name is not one setup writes: what the FILE is decides (a renamed Flash-Next file, a hand-written config, a feed model under its own name); Coder, NVFP4 and Swift stay out by name
        fit = file_fit(args, data_dir, pack=named_pack) if family is None and not _EXCLUDED_NAME.search(str(name or "")) else ""
        if fit == "fits":
            name = known_name_of_file(args) or FILE_FITS_AS        # a file that is exactly a known set gets that set's table entry; any other the general defaults
    named = normalize(cfg.get("drafting")) == "dflash2" or (normalize(cfg.get("drafting")) == "auto" and auto_dflash2_named(backend, archs, name, family))     # the Coder under Auto on an AUTO_DFLASH2_NAMED card
    if not supported_model(name, family, named=named, pack=named_pack):     # another model: its drafting is not this choice's business (Swift, NVFP4, Qwen3.6, the Coder under Auto elsewhere...)
        asked = normalize(cfg.get("drafting"))
        if asked == "off" or cfg.get("mtp") is False:            # no drafter for this model (its draft layer is off, or a feed model whose entry says drafter: none): say so, start none
            # "mtp": false: the server's own draft-layer step takes the layer out (and says so); "drafting": "off" alone: taken out here
            if cfg.get("mtp") is False:
                cfg["args"] = strip_draft_flags(args)
                note = '"mtp": false in the config; remove it to use DFlash2' if asked == "dflash2" else ""
                return Decision(asked, "off", note)
            no_draft = strip_draft_flags(args)
            stripped = strip_mtp_flags(no_draft)
            cfg["args"] = stripped
            # #7970/#8009: name stripped MTP options when no Qwen4 draft-layer sidecar key is active to re-add them
            note = ""
            if len(stripped) != len(no_draft) and not cfg.get("qwen4_mtp"):
                dropped = [tok for tok in no_draft if tok.startswith("--") and tok not in stripped]
                if dropped:
                    note = f'drafting is off; dropped {", ".join(dict.fromkeys(dropped))}'
            return Decision(asked, "off", note)
        if asked in ("mtp", "dflash2") and is_qwen4_model(name, family, args=args, cfg=cfg) and qwen4_sycl_nofit(backend, name, vram_mib, asked):
            cfg["mtp"] = False                                    # Intel Arc: the build does not fit the card with the drafter the person named: plain + lookup, never a drafter that changes the answers
            cfg["args"] = strip_mtp_flags(strip_draft_flags(args))
            return Decision(asked, "off", QWEN4_SYCL_NOFIT)
        if (asked == "dflash2" or (asked == "auto" and qwen4_sycl_auto_dflash2(backend, archs, engine=engine))) and is_qwen4_model(name, family, args=args, cfg=cfg):
            data = Path(data_dir) if data_dir else (data_dir_of(args) or default_data_dir())
            form = engine_form(engine)
            vocab = vocab_path(args, data)
            if form == FORM_DIR and vocab is not None and vocab.name != VOCAB_NAME:
                vocab = None
            clean_args = strip_draft_flags(args)
            blocked_q4 = (blocked_by(clean_args, split=split, slots=slots, named=asked == "dflash2", backend=backend)
                          or qwen4_r9700_win_split_blocks_df2(backend, archs, clean_args, split=split)
                          or form == FORM_NONE)
            q4_mtp_here = True if cfg.get("qwen4_mtp") else mtp_ready(args)
            tap = custom_tap(cfg) or _flag_value(mine, "--draft-tap") or QWEN4_TAP
            decision = decide(asked, model_name=name, family=family, data_dir=data, backend=backend, archs=archs,
                              mtp_here=q4_mtp_here, blocked=blocked_q4, vocab_here=vocab is not None,
                              args=strip_mtp_flags(clean_args), vram_mib=vram_mib, tap=tap, engine=engine)
            if decision.drafter == "dflash2" and data is not None:
                pack = qwen4_pack_path(data, engine, vram_mib=vram_mib, backend=backend, archs=archs)
                base = strip_mtp_flags(clean_args)
                vocab, vocab_line = auto_vocab(cfg, args, vocab, form, data)
                decision.vocab = vocab_line
                flags = list(engine_flags(pack, vocab, form, tap=tap, engine=engine))
                kept_conf = _flag_value(mine, "--draft-conf")
                held = slots_of(base, vram_mib)
                conf_val = qwen4_conf_for(backend, archs, vram_mib, held)
                win_val = qwen4_window_for(backend, archs, vram_mib, held)
                flags[flags.index("--draft-conf") + 1] = kept_conf if kept_conf is not None else f"{conf_val:g}"
                kept_spec = _flag_value(mine, "--spec")
                if kept_spec is None:
                    flags[flags.index("--spec") + 1] = str(win_val)
                    base = _without_flag(base, "--spec")
                elif _flag_value(base, "--spec") == kept_spec:
                    i = flags.index("--spec")
                    del flags[i:i + 2]
                else:
                    # #11127: apply the user's --spec pin even when base has no --spec (or a stale one).
                    base = _without_flag(base, "--spec")
                    flags[flags.index("--spec") + 1] = kept_spec
                cfg["args"] = base + flags
                return decision
            cfg["args"] = clean_args
            if decision.drafter == "off":
                cfg["mtp"] = False
                cfg["args"] = strip_mtp_flags(clean_args)
            return decision
        if asked == "dflash2":
            cfg["args"] = strip_draft_flags(args)
            return Decision(asked, "mtp", NOT_SUPPORTED)
        if fit == "family":                                       # a Qwen3.8-Flash-Next-family file the drafter was not made for (other sizes): the MTP, and the person is told
            cfg["args"] = strip_draft_flags(args)
            return Decision(asked, "mtp", NOT_SUPPORTED)
        if asked == "auto" and qwen4_auto_plain(backend, name, vram_mib):             # Qwen4 Ultra on a CUDA card that cannot hold its experts: Auto starts it plain (qwen4_fit.MTP_AUTO_OFF_BUILDS); a named MTP still wins
            cfg["mtp"] = False
            cfg["args"] = strip_mtp_flags(strip_draft_flags(args))
            return Decision(asked, "off", qwen4_plain_note(backend, name, vram_mib))
        return Decision(asked, "mtp")
    mtp_here = mtp_ready(args)
    vocab = vocab_path(args, data_dir)
    form = engine_form(engine)
    if form == FORM_DIR and vocab is not None and vocab.name != VOCAB_NAME:
        vocab = None                                          # `--mtp DIR` can only name DIR/draft_vocab.bin
    mode = cfg.get("drafting")
    if cfg.get("mtp") is False and normalize(mode) == "auto":
        mode = "off"                                          # "Draft layer (MTP)" turned off by the person, and no drafter chosen since: no drafter
    tap = custom_tap(cfg) or (_flag_value(mine, "--draft-tap") or None)     # which tensor of each target layer the pack reads (block-input for a Qwen4-style checkpoint)
    env = merged_env(cfg)
    slot_drafts = slot_drafts_by_default(mode, backend=backend, archs=archs, vram_mib=vram_mib, args=args, slots=slots, split=split,
                                         drafter_here=vocab is not None and form != FORM_NONE and (pack_ready(None, named_pack) if named_pack is not None else drafter_ready(data_dir, name, backend)),
                                         env=env)
    decision = decide(mode, model_name=name, family=family, data_dir=data_dir, backend=backend, archs=archs,
                      mtp_here=mtp_here, blocked=blocked_by(strip_draft_flags(args), split=split, slots=slots, named=normalize(mode) == "dflash2", backend=backend, slot_drafts=slot_drafts) or form == FORM_NONE,
                      vocab_here=vocab is not None, args=strip_mtp_flags(strip_draft_flags(args)), vram_mib=vram_mib,
                      slots_none=slots_draft_nothing(args, slots, env=env), pack=named_pack, tap=tap,     # request slots with no --batch-mtp draft nothing: say that, not "DFlash2 isn't available in this mode" (MTP slot drafts keep that line)
                      mtp_dropped=batch_mtp_dropped(args, slots, stages, env=env))                # --batch-mtp on a layer split with pipelined groups: the engine drops it, same line
    pack = None
    fallback_tuned = False                                    # the tuned pack stands in for a missing stock pack (#5810): the stock pack's conf, not the tuned pack's measured one
    if decision.drafter == "dflash2":
        qualifies = tuned_applies(backend, name, archs, args=strip_mtp_flags(strip_draft_flags(args)), vram_mib=vram_mib)
        pack = named_pack if named_pack is not None else pack_path(data_dir, engine, model_name=name, backend=backend, tuned=qualifies)
        if named_pack is None and not qualifies and Path(pack) != tuned_path(data_dir, tuned_variant(backend, name)) and not pack_ready(data_dir):
            # #5810: the stock pack is the one for this start and it is not here, but the set's tuned pack is (setup fetched it for a start that held more
            # experts): the other DFlash2 pack of the set, before the MTP or no drafter (owner: the drafter stays on)
            other = pack_path(data_dir, engine, model_name=name, backend=backend, tuned=True)
            if Path(other) == tuned_path(data_dir, tuned_variant(backend, name)):
                pack, fallback_tuned = other, True
        if named_pack is None and Path(pack) != tuned_path(data_dir, tuned_variant(backend, name)) and not pack_ready(data_dir):         # (only the tuned pack is here and this engine cannot read it: no drafter file for it)
            decision = Decision(decision.asked, "mtp", NOT_DOWNLOADED) if mtp_here is not False else Decision(decision.asked, "off", NONE_HERE)
    if decision.drafter == "off":
        no_draft = strip_draft_flags(args)
        stripped = strip_mtp_flags(no_draft)
        cfg["args"] = stripped
        cfg["mtp"] = False
        if not decision.note and normalize(cfg.get("drafting")) == "off" and len(stripped) != len(no_draft) and not cfg.get("qwen4_mtp"):
            dropped = [tok for tok in no_draft if tok.startswith("--") and tok not in stripped]
            if dropped:
                decision = Decision(decision.asked, "off", f'drafting is off; dropped {", ".join(dict.fromkeys(dropped))}')
    elif decision.drafter == "mtp":
        cfg["args"] = strip_draft_flags(args)
        if cfg.get("drafting") is not None and normalize(cfg.get("drafting")) != "off" and cfg.get("mtp") is False:
            cfg["mtp"] = True                                 # an explicit drafter choice overrides an older "mtp": false
    else:
        base = strip_mtp_flags(strip_draft_flags(args))
        vocab, vocab_line = auto_vocab(cfg, args, vocab, form, data_dir, pack=named_pack)         # the person's own choice, else the computer's language, else the default
        decision.vocab = vocab_line
        flags = list(engine_flags(pack, vocab, form, tap=tap, engine=engine))
        kept_conf = _flag_value(mine, "--draft-conf")
        tuned_conf = tuned_conf_for(backend, name) if Path(pack) == tuned_path(data_dir, tuned_variant(backend, name)) and not fallback_tuned else None     # Metal: the conf the tuned pack was measured with; CUDA / HIP: None, the backend's own conf stays
        held = slots_of(base, vram_mib)
        q4_custom = is_qwen4_model(name, family, args=args, cfg=cfg)
        tuned_here = Path(pack) == tuned_path(data_dir, tuned_variant(backend, name)) and not fallback_tuned
        card_conf = big_blackwell_conf_for(backend, name, archs, vram_mib, held) if tuned_here else None      # large-VRAM Blackwell, IQ3_S, tuned pack: the measured 0.55; Strix keeps 0.35 and only widens the window
        default_conf = qwen4_conf_for(backend, archs, vram_mib, held) if q4_custom else (tuned_conf if tuned_conf is not None else card_conf if card_conf is not None else conf_for(backend, held))
        flags[flags.index("--draft-conf") + 1] = kept_conf if kept_conf is not None else f"{default_conf:g}"
        kept_spec = _flag_value(mine, "--spec")
        if kept_spec is None:
            # #10841: Qwen4 custom packs use Qwen4 window caps (e.g., max 5 on RX 7000 / Strix Halo where 6+ diverges)
            default_win = qwen4_window_for(backend, archs, vram_mib, held) if q4_custom else window_for(backend, archs, vram_mib, held)
            flags[flags.index("--spec") + 1] = str(default_win)
            base = _without_flag(base, "--spec")              # the DFlash2 window; the person's own --spec stays
        elif _flag_value(base, "--spec") == kept_spec:
            i = flags.index("--spec")
            del flags[i:i + 2]
        else:
            # #11127: apply the user's --spec pin even when base has no --spec (or a stale one).
            base = _without_flag(base, "--spec")
            flags[flags.index("--spec") + 1] = kept_spec
        cfg["args"] = base + flags
    return decision


# --------------------------------------------------------------------------------------------------- what the engine said

_ON = re.compile(r"DFlash2 drafter on\b|sfnx: DFlash2 on card 0\b")      # (the second line is the all-cards split engine's)


def fallback_note(log_text: str) -> str:
    """From one engine start's log: ``Drafting: MTP (DFlash2 didn't fit)`` when the engine fell back from DFlash2, else ``""``. The engine
    names the reason in its own words; two are told apart: no room in graphics memory, and a mode this build does not support."""
    text = str(log_text or "")
    if _ON.search(text):
        return ""
    if "--draft dflash2" not in text:
        return ""
    low = text.lower()
    if "it is for one card and the cli run" in low or "needs a native pack" in low or "it needs --mtp" in low or "dflash2 is single-slot" in low:
        reason = NOT_HERE
    else:
        reason = DIDNT_FIT
    if "falling back to plain decode" in low:
        return line("off", reason)
    return mtp_line(reason)


#: A load that is not the person's own asks the signed feed for the tuned drafter at most this often when the answer was "nothing" (strata_control/drafting_fetch.py keeps the mark).
RETRY_AFTER_S = 12 * 3600
MISS_MARK = ".tuned-feed-miss"


def recent_miss(data_dir: str | Path) -> bool:
    """Did the feed have nothing for the tuned drafter within the last RETRY_AFTER_S seconds (the mark `drafting_fetch` leaves)?"""
    try:
        return time.time() - (Path(data_dir) / FOLDER / MISS_MARK).stat().st_mtime < RETRY_AFTER_S
    except OSError:
        return False


def fetch_hint(decision: Decision, *, model_name: str | None, backend: str | None, archs: Any = None, data_dir: str | Path | None, args: list[Any] | None = None,
               vram_mib: float | None = None) -> str:
    """The line after "Drafting: off (no drafter is downloaded yet)": only when the choice is DFlash2 or Auto on a set with a tuned drafter and a load has just
    found the feed empty (a recent miss mark), so the person knows `strata drafting fetch` asks again now. "" in every other case."""
    if decision.drafter != "off" or decision.note != NONE_HERE or normalize(decision.asked) not in ("auto", "dflash2") or not data_dir:
        return ""
    if not tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib) or not recent_miss(data_dir):
        return ""
    return FETCH_HINT


def summary_line(decision: Decision, engine_note: str = "") -> str:
    """The line the Terminal and the app show: what drafts."""
    if engine_note:
        return engine_note
    if decision.note:
        return line(decision.drafter, decision.note)
    return f"Drafting: {LABELS.get(decision.drafter, decision.drafter) if decision.drafter != 'mtp' else 'MTP'}"


# --------------------------------------------------------------------------------------------------- what a start did

_pending_note = ""


def remember_note(note: str) -> None:
    """The server calls this when it builds the engine arguments: why the choice was not applied, for the engine that starts next."""
    global _pending_note
    _pending_note = note or ""


def take_note() -> str:
    global _pending_note
    note, _pending_note = _pending_note, ""
    return note


def engine_info(args: list[Any], log_text: str = "", note: str = "") -> dict[str, str]:
    """The facts of one engine start for /metrics and the apps: ``drafting`` (mtp | dflash2 | dspark | off) and ``drafting_note`` (plain words, or ""): the one drafter this
    start loads (``--draft dflash2`` without ``--mtp``, Glimmer's ``--draft FILE.gguf``, ``--draft dspark``, ``--mtp`` without ``--draft``), and why it is not the one asked for. The engine's own log wins over the choice."""
    items = [str(a) for a in args]
    if ("--draft", "dfly") in zip(items, items[1:]):
        disabled = ("--draft-max", "0") in zip(items, items[1:])
        return {"drafting": "off" if disabled else "dfly", "drafting_note": ""}
    asked_dflash2 = any(items[i] == "--draft" and i + 1 < len(items) and items[i + 1] == "dflash2" for i in range(len(items)))
    asked_dspark = any(items[i] == "--draft" and i + 1 < len(items) and items[i + 1] == "dspark" for i in range(len(items)))
    fell_back = fallback_note(log_text) if asked_dflash2 else ""
    drafter = "mtp" if "--mtp" in items else "off"
    glimmer_file = any(flag == "--draft" and value.lower().endswith(".gguf") for flag, value in zip(items, items[1:]))   # Glimmer names its DFlash-2 file here; a file it cannot load ends the start
    if glimmer_file or (asked_dflash2 and not fell_back):
        drafter = "dflash2"
    elif asked_dspark and "Skipping DSpark drafter" not in str(log_text or ""):
        drafter = "dspark"
    text = fell_back or (line(drafter, note) if note else "")
    return {"drafting": drafter, "drafting_note": text}
