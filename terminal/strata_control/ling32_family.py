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
#: The MTP sidecar (L32-MTP): the upstream model's own multi-token-prediction layer (layer 42), re-encoded with Strata's codecs, as a second small `.strata` file next to the model.  The
#: engine drafts with it (`--mtp FILE --spec mtp --spec-adaptive`, INFO `spec=mtp`) and verifies in one batch: greedy output is identical to a plain run (16 of 16 golden prompts, K = 1..4
#: and adaptive); the sampling gate passed.  ON by default in every tier (the owner, 2026-12-01), in the default download set; `--mtp off` turns it off.  EXCEPT on a discrete card of 12 GB or less
#: (`ling32_fit.mtp_small_card`): there it is off by default and not downloaded or counted, because the file takes room the expert pool needs; `--mtp on` still forces it.  The planner counts the
#: sidecar's memory whenever it is on.  No speed figure is written into any text of the launcher: the measurements are still moving.
MTP_FILE = "Ling-3.2-Air-MTP.strata"            # the default: S2 experts + S6 non-expert + a 110 MB S2 draft head, 0.99 GB
DEFAULT_MTP = True                              # the family default: nothing said = ON in every tier except a discrete card of 12 GB or less (ling32_fit.mtp_wanted); `--mtp off` always turns it off
<<<<<<< Updated upstream
<<<<<<< Updated upstream
MTP_MODES = ("auto", "on", "off")                # `--mtp auto` (the default): the ENGINE decides at start (`--mtp-auto FILE`: tier A or unified memory loads the sidecar, tier C never, tier B when the card holds 4500 experts or more and the link is 16 GB/s or more, else only over 32 GB/s); `on` forces it, `off` leaves it out
DEFAULT_MTP_MODE = "auto"
MTP_AUTO_MIN_LINK_GBPS = 32.0                    # the engine's kMtpAutoMinLinkGbps (ling32_tier_planner.hpp), the rule when the card's pool size is not known: between PCIe 4.0 x16 (24.4 GB/s measured) and PCIe 5.0 x16 (45 GB/s and more)
MTP_AUTO_MIN_LINK_WITH_POOL_GBPS = 16.0          # kMtpAutoMinLinkWithPoolGbps (f-ling32-int 81e5e72729): with the pool size known only a floor (PCIe 3.0 x16 measures about 12 GB/s)
MTP_AUTO_MIN_CARD_EXPERTS = 4500                 # kMtpAutoMinCardExperts: experts on the card (pool slots + card prefix x 40) from which a 2-token verify pays in tier B (22 % of the 20480 routed experts; R9700 5958 slots on, 3090 / 4090 about 4000 off)
=======
MTP_MODES = ("auto", "on", "off")                # `--mtp auto` (the default): the ENGINE decides at start (`--mtp-auto FILE`: tier A or unified memory loads the sidecar, tier C never, tier B only over a link of 32 GB/s or more); `on` forces it, `off` leaves it out
DEFAULT_MTP_MODE = "auto"
MTP_AUTO_MIN_LINK_GBPS = 32.0                    # the engine's kMtpAutoMinLinkGbps (ling32_tier_planner.hpp): between PCIe 4.0 x16 (24.4 GB/s measured) and PCIe 5.0 x16 (45 GB/s and more)
>>>>>>> Stashed changes
=======
MTP_MODES = ("auto", "on", "off")                # `--mtp auto` (the default): the ENGINE decides at start (`--mtp-auto FILE`: tier A or unified memory loads the sidecar, tier C never, tier B only over a link of 32 GB/s or more); `on` forces it, `off` leaves it out
DEFAULT_MTP_MODE = "auto"
MTP_AUTO_MIN_LINK_GBPS = 32.0                    # the engine's kMtpAutoMinLinkGbps (ling32_tier_planner.hpp): between PCIe 4.0 x16 (24.4 GB/s measured) and PCIe 5.0 x16 (45 GB/s and more)
>>>>>>> Stashed changes
MTP_MODE_KEY = "ling32_mtp_mode"                 # the run config's word next to the path: "auto" (also when the key is absent) or "on"; no path = off
PLAN_TIER_KEY = "ling32_plan_tier"               # the tier the launcher's plan gave ("A" / "B" / "C"): what `auto` does with an engine that cannot decide by itself (no `mtp_auto=1` in its --info line)
#: What a run config says: "ling32_mtp": the sidecar's path.  The engine flags (`--mtp FILE --spec mtp --spec-adaptive`) are made from it at the start (serve/ling32_kind.py), NOT kept in the
#: arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer (doctor, discovery, drafting) and would try to fetch that.
MTP_CONFIG_KEY = "ling32_mtp"
MTP_SPEC_BLOCK_KEY = "ling32_spec_block"         # an optional ceiling for the adaptive K (the engine's default is 4, the one measured)
#: The final sidecar (L32-MTP): {file name: (bytes, sha256)}; it joins `FILES` below, the download set.  There is no larger S4 variant (+0.66 GB for 0.6 points of acceptance and a slower draft step).
#: Where it is hosted is not decided: with no source (`sources()`) it is used where it is on the disk.
MTP_PINS: dict[str, tuple[int, str]] = {"Ling-3.2-Air-MTP.strata": (990_724_096, "049a033704ea10716521759387fafca84527fb1157e19cff478a3f7d5a34089d")}
MTP_LICENSE = {"spdx": "MIT",
               "attribution": ("Derived from the MTP (multi-token prediction) layer of inclusionAI/Ling-3.2-air (Hugging Face revision ff099487f6f57165e6fa9386ad61fddfafc78b76), licensed MIT "
                               "as declared in the model card; re-encoded with Strata's codecs.")}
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
<<<<<<< Updated upstream
BACKENDS = ("cuda", "hip", "metal", "sycl")   # engine backends that exist: NVIDIA, AMD (HIP, Windows and Linux), Apple (Metal), Intel Arc (SYCL, Windows and Linux: ships in 0.2.25)
#: THE Intel switch: True since the owner / coordinator decision of 2026-12-03 (Ling on Intel ships in 0.2.25; engine gated by L32-SYCL on the Arc Pro B70, f-ling32-sycl efddd28358).  False would give an Intel
#: PC "no Intel engine yet" (setup and launcher).  True: Intel is a normal backend of the family (setup installs the `ling32` engine component of backend `sycl`, the launcher says nothing against it,
#: BACKEND_MATRIX lists windows-x86_64 for sycl).  The program's flags are ENGINE_FLAGS["sycl"] (none) / MTP_ENGINE_FLAGS["sycl"]; MTP stays off by default on Intel until SYCL_MTP_VERIFIED.  The release switch
#: of the model itself is a different word: data/ling32-sources.json "released".
SYCL_ENGINE_SHIPPED = True
=======
BACKENDS = ("cuda", "hip", "metal")   # engine backends that exist: NVIDIA, AMD (HIP, Windows and Linux), Apple (Metal); no Intel (SYCL) engine yet
#: THE Intel switch: False until L32-SYCL's engine package is in the feed.  False: an Intel PC gets "no Intel engine yet" (setup and launcher).  True: Intel is a normal backend of the
#: family (setup installs the `ling32` engine component of backend `sycl`, the launcher says nothing against it).  The program's flags are ENGINE_FLAGS["sycl"] / MTP_ENGINE_FLAGS["sycl"] (to be
#: confirmed by L32-SYCL).  The release switch of the model itself is a different word: data/ling32-sources.json "released".
SYCL_ENGINE_SHIPPED = False
<<<<<<< Updated upstream
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes


def sycl_available() -> bool:
    return bool(SYCL_ENGINE_SHIPPED)


<<<<<<< Updated upstream
<<<<<<< Updated upstream
#: The CPU picture encoder's cost grows with the number of patches squared (a full-HD photo ~24 s and a 12 MP photo up to ~85 s on an M5 Max), so on a backend that reads pictures on the
#: processor the engine is told to downscale a big picture to about one megapixel (~1000 embeddings, ~6 s on an M5 Max).  The GPU encoder (CUDA, HIP) is uncapped: the model's own limit.
#: SYCL has no GPU encoder today.  The Metal engine encodes pictures on the GPU (L32-METAL-VIS 22ff409079, in f-ling32-int 79a36f3f18: a full-HD photo 2 s, a 4 MP photo 7 s instead of 22 s and 81 s on the CPU), so the Mac
#: is no longer in this list and has no cap; an engine that says `vision=cpu` (or a `--vision-device cpu`) still gets it.  A person's own `--vision-max-pixels` always wins.
CPU_ENCODER_MAX_PIXELS = 1_000_000
CPU_ENCODER_BACKENDS = ("sycl",)
VISION_PIXELS_FLAG = "--vision-max-pixels"
CPU_ENCODER_NOTE = "Pictures are read on the processor with this engine, so a big picture is downscaled to about 1 megapixel before the model sees it (a photo of 12 megapixels would take over a minute)."


def uses_cpu_encoder(backend, args=None, planned_device: str | None = None, engine_vision: str | None = None) -> bool:
    """Will the engine read pictures on the processor.  A `--vision-device cpu` always (it forces the CPU encoder).  Else the engine's own word when it gives one (`vision=gpu|cpu` in its `--info --kv` line: a Metal engine with the GPU encoder
    says gpu and loses the cap).  Else by backend and plan: SYCL until its engine says otherwise (CPU_ENCODER_BACKENDS), or the planner's device word `cpu` (a card under 24 GiB on CUDA / HIP)."""
    a = [str(x) for x in (args or [])]
    if "--vision-device" in a and a.index("--vision-device") + 1 < len(a) and a[a.index("--vision-device") + 1] == "cpu":
        return True
    if engine_vision in ("gpu", "cpu"):
        return engine_vision == "cpu"
    return str(backend or "").lower() in CPU_ENCODER_BACKENDS or planned_device == "cpu"


def with_pixel_cap(args, backend, planned_device: str | None = None, engine_vision: str | None = None) -> list:
    """`args` plus `--vision-max-pixels 1000000` when pictures are on (`--vision FILE`), the engine reads them on the processor and the person gave no cap of their own."""
    out = list(args)
    if "--vision" in [str(x) for x in out] and VISION_PIXELS_FLAG not in [str(x) for x in out] and uses_cpu_encoder(backend, out, planned_device, engine_vision):
        out += [VISION_PIXELS_FLAG, str(CPU_ENCODER_MAX_PIXELS)]
    return out


=======
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes
#: What L32-SYCL ran the real model on (2026-12-02): the Arc Pro B70 (Windows: golden gate, speed).  The Arc A750 ran the kernels and the memory tier on fixtures only; the engine is built for
#: Battlemage (bmg_g31 ahead of time) and Alchemist (acm_g10) and carries SPIR-V that any Intel GPU compiles at the first start (the first start is slower).  Anything else: "unverified".
SYCL_TESTED = ("b70",)
SYCL_BUILT_FOR = ("a750", "a770", "a580", "a380", "b580", "b570", "b60", "b50")
<<<<<<< Updated upstream
<<<<<<< Updated upstream
#: MTP on the Intel engine: verified (L32-SYCL's forced B70 gate, 2026-12-03: draft ids identical 30/30, 3.1 tokens per verify, slot-0 acceptance 0.90).  True: Intel gets the same `--mtp-auto` plus the adaptive
#: controller as every backend (it turns the draft on only where it pays: on the 32 GB-RAM devcloud2 box, tier C, a verify costs 233 ms against 72.7 ms plain, so it runs plain there; a B70 with the RAM for tier B can
#: gain).  False would start an Intel card without MTP unless `--mtp on` is given.
SYCL_MTP_VERIFIED = True


#: Where the Intel engine reads pictures, as the saved config says it: "auto" leaves the choice to the engine (its `--info --kv` `vision=gpu|cpu` word; the cap is lifted for gpu), "cpu" writes
#: `--vision-device cpu`.  The memory plan counts the reader on the processor either way.  Set to "cpu" if the frozen package's planner and the launcher's plan disagree about the ~1600 MiB the GPU encoder takes
#: (a B70 at chunk 2048 could then run out of VRAM on a big picture): one word.
SYCL_VISION_DEVICE = "auto"
=======
#: MTP on the Intel engine: ported, its accept kernel passes, the real sidecar was not run there yet.  False: an Intel card starts without MTP unless `--mtp on` is given.
SYCL_MTP_VERIFIED = False
>>>>>>> Stashed changes
=======
#: MTP on the Intel engine: ported, its accept kernel passes, the real sidecar was not run there yet.  False: an Intel card starts without MTP unless `--mtp on` is given.
SYCL_MTP_VERIFIED = False
>>>>>>> Stashed changes


def sycl_support(name) -> tuple[str, str]:
    """(level, words) of an Intel Arc card by its name: "tested" (the model ran on it), "built" (the engine has code for the family, never run with this model) or "unverified"."""
    low = str(name or "").lower().replace(" ", "")
    if any(f"{t}" in low for t in SYCL_TESTED):
        return "tested", f"{name}: tested with this model"
    if any(t in low for t in SYCL_BUILT_FOR):
        return "built", f"{name}: the engine is built for this card family but was not run on it with this model yet"
    return "unverified", f"{name or 'this Intel card'}: not tested with this model; the engine compiles its kernels for it at the first start"
#: The fast-path arguments of each engine program (the launcher writes them into the run config).  CUDA: the tuned set of the P1 / P2 measurements.  HIP: the CUDA-tuned `--tc` / `--tc-moe` /
#: `--mla-kernel` are not repeated (the engine's own choice for AMD is the measured one: P4 ran its goldens with no flags); `--graph` is the one that was checked on HIP.  Metal (`ling32-metal`):
#: no tiers, no tuning flags, no pictures.
ENGINE_FLAGS = {"cuda": ["--tc", "16", "--tc-moe", "128", "--graph", "--mla-kernel", "simt"], "hip": ["--graph"], "metal": [], "sycl": []}
#: The engine flags that turn the MTP sidecar on, besides `--mtp FILE`: the same on every backend since the Metal program's command line was aligned (L32-METAL f9fbc1d186:
#: `--version`, `--info FILE --kv` with mtp=1, `--spec mtp [--spec-adaptive]`; `--mtp FILE` alone only names the sidecar).  A Metal engine from before that commit takes `--spec-k K`.
MTP_ENGINE_FLAGS = {"cuda": ["--spec", "mtp", "--spec-adaptive"], "hip": ["--spec", "mtp", "--spec-adaptive"], "metal": ["--spec", "mtp", "--spec-adaptive"], "sycl": ["--spec", "mtp", "--spec-adaptive"]}
#: AMD cards by gfx name: run in P4 (goldens, speed) / compiled only / anything else.  A Mac keeps the whole model in memory (about 84 GiB resident, P6: no tiers), so it is best on a 128 GB-class Mac (a recommendation, not a minimum).
HIP_TESTED = ("gfx1151", "gfx1201")
#: the release packages are built for these (tools/packaging/ling32/build_linux.sh / build_windows.py default HIP list: RDNA2 gfx103x run the float kernels, RDNA3 gfx110x share one WMMA path, Strix
#: Point gfx1150, RDNA4 gfx1200); never run with this model yet.  Owner 2026-12-02: RDNA2 and RDNA3 are targets with full support, so a card here starts without a switch, with one honest line.
HIP_COMPILED = ("gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1200")
HIP_RELEASE_ARCHS = tuple(sorted(HIP_COMPILED + HIP_TESTED))                      # what a HIP package of the release holds code for
METAL_MIN_RAM_GIB = 120.0      # the RAM that Ling is RECOMMENDED to have on a Mac, as the OS reports it (a 128 GB Mac shows 128 GiB): a recommendation only, the owner decided on 2026-12-02 that there is no hard minimum ("anyone can load it, it is just best with at least 128 GB"): below it the installer and the launcher warn and go on.  L32-METAL measured 91.4 GiB resident at 128K context and chunk 4096 (m1002, Metal working-set limit 107.5 GiB); the model buffers alone are 81.5 GiB.  One constant: setup.py and the launcher read it


def metal_min_ram_words() -> str:
    """The Mac memory class in words ("128 GB"), from METAL_MIN_RAM_GIB rounded up to a multiple of 16: the texts of the launcher and the installer say it, so changing the constant changes them."""
    return f"{-(-int(METAL_MIN_RAM_GIB) // 16) * 16} GB"


def metal_ram_below_advice(ram_gib) -> bool:
    """True when the Mac's memory is known and below the recommendation (an unknown amount gives no warning)."""
    try:
        r = float(ram_gib or 0.0)
    except (TypeError, ValueError):
        return False
    return 0.0 < r < METAL_MIN_RAM_GIB


def metal_ram_advice() -> str:
    """The one sentence of the Mac memory warning (installer, launcher and engine say it the same way)."""
    return f"Ling runs best on a Mac with {metal_min_ram_words()} or more; with less memory it may not load or be very slow."


def backend_of(*, hip: bool = False, darwin: bool = False, sycl: bool = False) -> str:
    """The engine backend of this computer: "metal" on a Mac, "hip" with an AMD card, "sycl" for Intel (no engine), else "cuda"."""
    return "metal" if darwin else "sycl" if sycl else "hip" if hip else "cuda"


def hip_support(arch) -> tuple[str, str]:
    """(level, words) of an AMD card by its gfx name (`gcnArchName`, "gfx1151" or "gfx1151:sramecc-:xnack-"): "tested", "compiled" (built for it, never run on it) or "unsupported"."""
    name = str(arch or "").split(":")[0].lower()
    if name in HIP_TESTED:
        return "tested", f"{name}: tested with this model"
    if name in HIP_COMPILED:
        return "compiled", f"{name}: the engine is built for this card but was not run on it with this model yet"
    return "unsupported", (f"{name or 'this AMD card'}: no tested engine build (Ling-3.2-Air ran on Radeon RX 9070 and Strix Halo class cards; older cards use slow fallback kernels or may not start)")

#: file name -> (bytes, sha256)
FILES = {
    MODEL_FILE: (86_845_456_384, "856c29768eda280d7a2b29e593e8c74188d6e4b34aab73bc698a47e14fb06be1"),
    VISION_FILE: (869_351_424, "e09f3f9e259f23ef19c2f3a9a0043b19eade26eb491baebd623d02588fe02709"),
    MTP_FILE: MTP_PINS[MTP_FILE],
}
BUILD_ABOUT = {BUILD: "the one build, reads pictures too: runs on any PC with an NVIDIA card; how fast depends on how much of it fits your video memory and RAM (the rest is read from the SSD)"}
LICENSE_NOTE = "inclusionAI's base model terms (the model card of inclusionAI/Ling-3.2-air); the MTP sidecar (in the default download set) is MIT, derived from that model's own MTP layer (revision ff099487)"


def build_file(build: str = BUILD) -> str:
    if build != BUILD:
        raise KeyError(build)
    return MODEL_FILE


def files_of(build: str | None = None, vision: bool = DEFAULT_VISION, mtp: bool = DEFAULT_MTP) -> list[str]:
    """The files one choice needs, in download order: the model, the Vision shard and the MTP sidecar when wanted.  (`build` is there so the call reads like the other families' files_of(build, vision).)"""
    if build not in (None, BUILD):
        raise KeyError(build)
    return [MODEL_FILE] + ([VISION_FILE] if vision else []) + ([MTP_FILE] if mtp else [])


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
    is {"kind": "http" | "http-parts", "base": url, "files": {name: [urls]}?}.  A file nobody lists falls back to base + "/" + name.  Empty when nothing is configured: the family is then offered
    only for files already on the disk.  Never raises on a bad file."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("ling32_source"))
    if env.get(SOURCE_ENV):
        out += _normalise(env[SOURCE_ENV])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:        # THE release switch: the shipped sources count only when this one word is true
            out += _normalise(data.get("sources"))
    except (OSError, ValueError):
        pass
    return out


def released(shipped: Path | None = None) -> bool:
    """Is Ling-3.2-Air released: the one switch in data/ling32-sources.json (`"released": true`).  Released: the model is in every model list and its shipped sources are used.  Not released: it is
    listed only when a source is configured by hand (STRATA_LING32_SOURCE, the config key) or its files are on the disk, or with STRATA_LING32_SHOW=1 (tests)."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def _normalise(item) -> list[dict]:
    if isinstance(item, str):
        if item.startswith("parts+") and item[6:].startswith(("http://", "https://", "file://")):          # "parts+<base>": a source that holds the model as parts (the Hugging Face repo)
            return [{"kind": "http-parts", "base": item[6:].rstrip("/"), "files": {}}]
        return [{"kind": "http", "base": item.rstrip("/"), "files": {}}] if item.startswith(("http://", "https://")) else []
    if isinstance(item, dict):
        base = str(item.get("base") or "").rstrip("/")
        files = item.get("files") if isinstance(item.get("files"), dict) else {}
        if base.startswith(("http://", "https://")) or files:
            kind = item.get("kind") if item.get("kind") in ("http", "http-parts") else "http"
            return [{"kind": kind, "base": base, "files": files}]
        return []
    if isinstance(item, list):
        return [x for sub in item for x in _normalise(sub)]
    return []


#: A source of kind "http-parts" holds a file bigger than `PART_BYTES` as parts (`split -b 42G`: <name>.part-aa, .part-ab, ...; the way the Hy4 family is hosted on Hugging Face, which advises about
#: 50 GB a file); a file of at most one part is kept whole under its own name.  Setup downloads the parts one at a time and joins them, so the disk holds the file plus one part.
PART_BYTES = 42 * 2 ** 30


def part_count(name: str) -> int:
    """How many parts of PART_BYTES a file has at an "http-parts" source (1: whole, no suffix)."""
    size = size_of(name) or 0
    return max(1, -(-size // PART_BYTES))


def urls_for(name: str, source: dict) -> list[str]:
    """The URLs of one file at one source (several for parts, joined in order by the downloader)."""
    listed = (source.get("files") or {}).get(name)
    if listed:
        return [listed] if isinstance(listed, str) else list(listed)
    base = source.get("base") or ""
    if not base:
        return []
    if source.get("kind") == "http-parts" and part_count(name) > 1:
        return [f"{base}/{name}.part-{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(part_count(name))]
    return [f"{base}/{name}"]


def part_sizes(total: int, part_bytes: int | None = None) -> list[int]:
    """The sizes of the parts of a file of `total` bytes (`split -b`: every part `part_bytes` long, the last one the rest)."""
    pb = int(part_bytes or PART_BYTES)
    n = max(1, -(-int(total) // pb))
    return [min(pb, int(total) - i * pb) for i in range(n)]


def join_resume(joining, sizes: list[int]) -> int:
    """How many parts a half-made `joining` file already holds, for a run that was stopped: parts are appended whole, so the file is cut back to the end of the last whole part (a part that was
    being appended when the stop came is dropped and fetched again).  A file longer than all the parts is not ours: it is removed.  Returns the number of whole parts in it (0 when there is no file)."""
    joining = Path(joining)
    if not joining.is_file():
        return 0
    have = joining.stat().st_size
    if have > sum(sizes):
        joining.unlink()
        return 0
    n, end = 0, 0
    for s in sizes:
        if end + s > have:
            break
        end += s
        n += 1
    if have != end:
        with open(joining, "r+b") as f:
            f.truncate(end)
    if n == 0:
        joining.unlink(missing_ok=True)
    return n


def append_part(joining, part, *, chunk: int = 16 << 20) -> int:
    """Append one whole part to `joining` and flush it to disk; returns the bytes appended.  The caller removes the part afterwards, so the disk holds the joined file plus one part."""
    n = 0
    with open(part, "rb") as src, open(joining, "ab") as out:
        while True:
            block = src.read(chunk)
            if not block:
                break
            out.write(block)
            n += len(block)
        out.flush()
        os.fsync(out.fileno())
    return n


def join_parts(parts, dst, *, keep_parts: bool = False, chunk: int = 16 << 20) -> Path:
    """Join the downloaded parts of one file (in the order given) into `dst`: each part is appended and then removed, so the disk holds the file plus one part.  The result is written under
    a temporary name and moved into place when every part is in, so a stop in the middle never leaves a short `dst` that looks whole."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".joining")
    with open(tmp, "wb") as out:
        for part in parts:
            with open(part, "rb") as src:
                while True:
                    block = src.read(chunk)
                    if not block:
                        break
                    out.write(block)
            out.flush()
            if not keep_parts:
                try:
                    Path(part).unlink()
                    Path(str(part) + ".done").unlink(missing_ok=True)
                except OSError:
                    pass
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, dst)
    return dst


def mtp_pin(name: str) -> tuple[int, str] | None:
    """The pinned (bytes, sha256) of a sidecar file, or None when it is not pinned (then any size is taken)."""
    return MTP_PINS.get(name)


def mtp_license(path: str | os.PathLike | None = None) -> dict:
    """The sidecar's licence as a person is shown it: {"spdx", "attribution", "text"?, "build"?}.  Read from the file's own manifest (Section 0: top-level `license` {spdx, text, attribution}
    and `build`) when this Python can unpack it; else the family's own words (MTP_LICENSE)."""
    out = dict(MTP_LICENSE)
    if path is not None:
        try:
            from strata_control import strata_manifest
            head = strata_manifest.read_header(Path(path))
            manifest = strata_manifest.read_manifest(Path(path), head)
            lic = manifest.get("license") if isinstance(manifest.get("license"), dict) else {}
            for key in ("spdx", "text", "attribution"):
                if isinstance(lic.get(key), str) and lic[key].strip():
                    out[key] = lic[key].strip()
            if isinstance(manifest.get("build"), str):
                out["build"] = manifest["build"]
        except Exception:                            # noqa: BLE001 - no zstd here, a damaged file: the family's words stand
            pass
    return out


def find_mtp(model: str | os.PathLike | None, extra_dirs=()) -> Path | None:
    """The sidecar next to the model (or in one of `extra_dirs`): `Ling-3.2-Air-MTP.strata`.  A file whose size is pinned is taken only at its pinned size."""
    dirs = ([Path(model).parent] if model else []) + [Path(d) for d in extra_dirs]
    for name in (MTP_FILE,):
        for d in dirs:
            p = d / name
            try:
                if not p.is_file():
                    continue
                pin = mtp_pin(name)
                if pin is not None and p.stat().st_size != pin[0]:
                    continue
                return p
            except OSError:
                continue
    return None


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
