"""The Intel Arc card in the desktop app (the model setup of Strata Control, tools/strata_mcp.py and setup.py in their CONTROL mode).

The Terminal (`strata launch`) sets an Arc up in two steps (strata_cli/launch/runner.py adopt_prepared_files): `setup.py --prepare-pack` makes the pack
from the model's GGUF files, and strata_cli/launch/adopt.py writes the run config, with the engine named as the component (`component:strata-engine`).
Intel cards do not download models: the files must be on the computer. The app's install job did neither step: it ran setup.py's normal NVIDIA / AMD
path, which stops with "no NVIDIA GPU found (nvidia-smi did not answer)" (0.2.13 and 0.2.12, found by QAGUI-LIN on an Arc A750).

This module is the part both tools/strata_mcp.py (which engine the install is for; the card list) and setup.py (`--backend sycl` in CONTROL mode)
share. NVIDIA and AMD are never touched: an Arc is added to the card list only when this PC has no usable NVIDIA or AMD card, and the engine
Strata Control itself would pick (strata_control/engine_component.py detect_backend) is the Intel one.
"""

from __future__ import annotations

import sys
from pathlib import Path

#: What the install says when an Arc card is chosen and the model's files are not on the computer (the Terminal's own sentence, "Intel cards do not
#: download models yet", in the app's words: the picker's entry is "Use your own GGUF…").
NO_DOWNLOAD = ("Strata can't download this model for an Intel Arc card on this computer yet. Choose \"Use your own GGUF…\" and pick the folder that holds the model's "
               ".gguf files; Strata prepares them for this card.")

#: The families the run config can be written for (strata_cli/launch/adopt.py FAMILIES): the Qwen3.8-Flash-Next sizes, Swift, Coder, Gyro and Unsloth's sets.
def families() -> tuple:
    from strata_cli.launch import adopt
    return tuple(adopt.FAMILIES)


def can_set_up(family: str, family_def: dict | None = None) -> bool:
    """An Arc run config can be written for this family: one of families(), a native .strata/GGUF family (Hy4-Flash, Inkling-2-Mini, Qwen4-35B-A3B, Muse-Glimmer, DeepSeek-V4.1-Flash-1214), or a model of the signed feed."""
    fd = family_def or {}
    return family in families() or family in ("hy4-flash", "inkling-2-mini", "qwen4-35b-a3b", "glimmer", "deepseek41") or bool(fd.get("feed") or fd.get("hy4") or fd.get("inkling") or fd.get("qwen4") or fd.get("glimmer") or fd.get("dsv41"))


def model_files_in(folder, family: str, family_def: dict | None = None) -> list:
    """The model's GGUF files in `folder` when the whole set is there (every shard; Gyro: its one file; a feed model: its shards or its one file), else []."""
    from pathlib import Path
    from strata_cli.launch import adopt
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return adopt.model_files(folder, family, family_def)


def can_download(family: str, model: str | None = None, family_def: dict | None = None, platform: str | None = None) -> bool:
    """Does Strata download this model's files for an Intel Arc card on this PC.  Ling-3.2-Air, Inkling-2-Mini, Hy4-Flash and Qwen4-35B-A3B download through their own installs (setup.py install_ling32_air / install_inkling2 /
    install_hy4_flash / install_qwen4, the same steps as for NVIDIA and AMD) wherever their Arc route runs.  The GGUF families (Qwen3.8-Flash-Next, Swift, Coder, Gyro, Unsloth) download from the pinned sources of setup.py
    (fetch_gguf_shards) where their Arc route runs for this pack: Linux every pack, Windows the gated ones (QWEN_SYCL_WINDOWS_PACKS, only the qwen and coder families); a model of the signed feed has no such
    source here and stays on "use your own files".  Never raises."""
    try:
        fd = family_def or {}
        kind = ("ling32" if family == "ling-3.2-air" or fd.get("ling32") else "inkling" if family == "inkling-2-mini" or fd.get("inkling")
                else "hy4" if family == "hy4-flash" or fd.get("hy4") else "qwen4" if family == "qwen4-35b-a3b" or fd.get("qwen4")
                else "nemochonk" if family == "nemochonk" or fd.get("nemochonk")
                else "glimmer" if family == "glimmer" or fd.get("glimmer")
                else "dsv41" if family == "deepseek41" or fd.get("dsv41") else "qwen")
        if kind != "qwen":
            return route_here(kind, platform)
        if fd.get("feed"):
            return False
        return route_here("qwen", platform, model, family)
    except Exception:                                          # noqa: BLE001
        return False


def supported_here(platform: str | None = None) -> bool:
    """The Intel Arc engines of the Qwen families ship for Linux x86_64 only (no Windows or Mac package in the feed)."""
    return (platform or sys.platform).startswith("linux")


#: THE Windows Intel switches, one per model family (0.2.25 scope, owner / coordinator 2026-12-03): Ling-3.2-Air has its own (ling32_family.SYCL_ENGINE_SHIPPED); Inkling-2-Mini ships on the Windows B70 (INK-B70 gated
#: f-ink-b70 e3b494577a on devcloud2: all five packs identical); Qwen3.8-Flash-Next waits for QFN-B70's B70 gate (flip when it passes); Hy4-Flash only if a gated Windows Intel engine exists.  Linux is on for all.
INKLING_SYCL_WINDOWS_SHIPPED = True
QWEN_SYCL_WINDOWS_SHIPPED = True
HY4_SYCL_WINDOWS_SHIPPED = True
QWEN4_SYCL_WINDOWS_SHIPPED = True
#: The Qwen packs that ship on Windows Intel, each with its drafting (QFN-B70's gates on the B70 with the shipping package, coordinator decision 2026-12-03): Coder IQ1_M is bit-identical to the first Windows build on
#: 7 of 7 prompts with --spec 2 and with spec off, so it runs with --spec 2 and the suffix drafter on (True; 64 tok/s decode).  IQ2_XS and IQ3_S are deterministic (45-51 and 39-45 tok/s) but --spec 2 with the drafter
#: is not bit-equal to plain decode on them (near-tie flips from token 56 to 185), so they run plain: False = `--spec 2 --suffix-draft 0` (the engine refuses a native pack without a spec window, T >= 2; with the suffix drafter
#: off a 2-token window is allocated, no draft is ever proposed and it decodes one token per step: the arm QFN-B70 measured as "spec off").  Q2_0 and IQ3_XXS stay off.
QWEN_SYCL_WINDOWS_PACKS = {"IQ1_M": True, "IQ2_XS": False, "IQ3_S": False}


#: The families whose packs QWEN_SYCL_WINDOWS_PACKS names: Qwen3.8-Flash-Next (IQ2_XS, IQ3_S) and its Coder (IQ1_M).  Swift, Gyro and Unsloth have packs of the same names but were not gated.
QWEN_SYCL_WINDOWS_FAMILIES = ("qwen", "coder")


#: The Intel architectures the Windows Qwen4 (q4_lite) SYCL package is built ahead of time for, and so the cards route_here offers
#: Windows Intel Qwen4 on.  bmg-g31 (Arc Pro B70 / B65) is the maintainers' tested card since 0.1.78; bmg-g21 (B580 / B570 / B50 / B60)
#: is community-enabled: same Battlemage device family and the same AOT build flags, but NOT measured on real G21 hardware yet, so the
#: first G21 package should be treated as unverified until a B580 run is reported.  The feed row must list the same archs
#: (feed.engine_fit_reasons matches the card against the package's `archs`; a package with a SPIR-V fallback would not need this list).
QWEN4_SYCL_WINDOWS_ARCHS = ("bmg-g31", "bmg-g21")


#: The Intel card's architecture by PCI device id, as the Windows SYCL packages name it (the feed's `archs`: bmg-g31 = Arc Pro B70 / B65, bmg-g21 = B580 / B570 / B50 / B60, acm-g10 / acm-g11 = the A-series; INTEL_ARC of
#: strata_cli/launch/catalog.py lists the same ids).  Any other Intel display adapter (a processor's graphics, a part this table does not know) is "intel-other".  Control 0.1.78 (the Intel engine update): the Windows
#: SYCL packages are built ahead of time for the architectures they list (no SPIR-V fallback), so Windows Intel Qwen4 needs a card the package names (engine_fit_reasons matches the card against the row,
#: route_here gates the offer; QWEN4_SYCL_WINDOWS_ARCHS).
INTEL_DEVICE_ARCH = {0xe223: "bmg-g31", 0xe222: "bmg-g31",
                     0xe20b: "bmg-g21", 0xe20c: "bmg-g21", 0xe212: "bmg-g21", 0xe221: "bmg-g21", 0xe211: "bmg-g21",
                     0x56a0: "acm-g10", 0x56a1: "acm-g10", 0x56a2: "acm-g10", 0x5690: "acm-g10", 0x56be: "acm-g10",
                     0x56a5: "acm-g11", 0x56a6: "acm-g11"}

# Skylake GT2 display IDs, including the HD 530. The current Intel Linux compute runtime starts at Gen12.
LINUX_SKYLAKE_GT2_IDS = {"0x1912", "0x1916", "0x191a", "0x191b", "0x191d", "0x191e"}


def intel_arch_of(device) -> str:
    """The architecture token of an Intel display adapter's PCI device id (int or "0xe223"): see INTEL_DEVICE_ARCH.  Never raises."""
    try:
        did = device if isinstance(device, int) else int(str(device), 16)
    except (TypeError, ValueError):
        return "intel-other"
    if did in INTEL_DEVICE_ARCH:
        return INTEL_DEVICE_ARCH[did]
    if 0xe200 <= did <= 0xe2ff:
        return "bmg-g21"                                       # an unknown Battlemage id: not the G31 the package is built for
    if 0x5690 <= did <= 0x56c1:
        return "acm-g10"
    if 0xb080 <= did <= 0xb08f:
        return "xe3-ptl"
    return "intel-other"


# Built-in Intel Arc / Xe integrated GPU PCI IDs on Windows (Meteor Lake, Arrow Lake, Lunar Lake, Core Ultra iGPUs).
# Their Windows driver reports ~half of system RAM (~16-19 GB) as adapter memory in the registry, which previously
# caused `windows_arc_cards` to list the integrated chip as a discrete 19 GB card ahead of a discrete Arc A770 (#12563).
_WINDOWS_INTEL_IGPU_IDS = frozenset({
    0x7d40, 0x7d41, 0x7d45, 0x7d51, 0x7d55, 0x7d60, 0x7d67, 0x7dd5,
    0x6420, 0x64a0, 0x64b0,
})


def is_windows_intel_igpu(adapter: dict) -> bool:
    """True when a Windows Intel display adapter is built-in processor graphics rather than a discrete Arc card (#12563)."""
    if str(adapter.get("vendor") or "").lower() != "8086":
        return False
    did = adapter.get("device")
    if did is not None:
        try:
            did_int = did if isinstance(did, int) else int(str(did), 16)
        except (TypeError, ValueError):
            did_int = None
        if did_int is not None:
            if did_int in _WINDOWS_INTEL_IGPU_IDS:
                return True
            if intel_arch_of(did_int) != "intel-other":
                return False
            return True
    name = str(adapter.get("name") or "").lower()
    if any(tok in name for tok in ("uhd", "iris", "hd graphics")):
        return True
    # Discrete Intel Arc cards always include a model number (A3xx/A5xx/A7xx/B5xx/B6x/B7x/Pro).
    # Built-in Core Ultra iGPUs are named "Intel(R) Arc(TM) Graphics" or "Arc 130V/140V/130T/140T".
    import re
    if "arc" in name:
        if re.search(r"\b(?:pro\s+b\d|a[357]\d{2}|b[567]\d{1,2})\b", name):
            return False
        if re.search(r"\b(?:1[34]0[vt]|graphics)\b", name):
            return True
    return False


def windows_intel_archs(adapters=None) -> list[str]:
    """The architecture tokens of every Intel (vendor 8086) display adapter of this Windows PC, in adapter order, duplicates kept out; [] when there is none or the probe fails.
    When both a discrete Intel Arc card and a built-in Intel iGPU (`intel-other`) are present, omit `intel-other` so feed matching checks the discrete card (#12563)."""
    try:
        if adapters is None:
            from strata_control import engine_component as ec
            adapters = ec.windows_display_adapters()
        out: list[str] = []
        for ad in adapters:
            if str(ad.get("vendor")) == "8086":
                arch = intel_arch_of(ad.get("device"))
                if arch not in out:
                    out.append(arch)
        discrete = [a for a in out if a != "intel-other"]
        return discrete if discrete else out
    except Exception:                                          # noqa: BLE001
        return []


def linux_intel_archs(root: str = "/sys/class/drm") -> list[str]:
    """The Intel display architectures in card order, with duplicates removed. A missing Intel device ID gives
    ``intel-other`` when another Intel card was identified. An empty list means no Intel device ID was read."""
    try:
        out: list[str] = []
        unreadable = False
        for card in sorted(Path(root).glob("card[0-9]*"), key=lambda p: (len(p.name), p.name)):
            if "-" in card.name:
                continue
            try:
                if (card / "device" / "vendor").read_text().strip().lower() != "0x8086":
                    continue
            except OSError:
                continue
            try:
                did = (card / "device" / "device").read_text().strip().lower()
            except OSError:
                unreadable = True
                continue
            arch = "skl-gt2" if did in LINUX_SKYLAKE_GT2_IDS else intel_arch_of(did)
            if arch not in out:
                out.append(arch)
        if unreadable and out and "intel-other" not in out:
            out.append("intel-other")
        return out
    except Exception:                                          # noqa: BLE001
        return []


def route_here(kind: str, platform: str | None = None, model: str | None = None, family: str | None = None, adapters=None) -> bool:
    """Can the Intel Arc route of this model family (`kind`: "ling32", "inkling", "hy4", "qwen") run on this PC: Linux yes; Windows by the family's switch; a Mac never.  Never raises."""
    plat = platform or sys.platform
    if plat == "darwin" or not (plat.startswith("linux") or plat.startswith("win")):
        return False
    if kind == "nemochonk":                                        # on every platform: NemoChonk has no Intel Arc row in 0.2.35
        from strata_control import nemochonk_family
        return nemochonk_family.backend_shipped("sycl")
    if kind == "glimmer":
        from strata_control import glimmer_family
        return glimmer_family.backend_shipped("sycl")
    if kind == "dsv41":
        from strata_control import dsv41_family
        host = "windows-x86_64" if plat.startswith("win") else "macos-arm64" if plat == "darwin" else "linux-x86_64"
        return dsv41_family.backend_shipped("sycl", host)
    if plat.startswith("linux"):
        return True
    if not plat.startswith("win"):
        return False
    try:
        if kind == "qwen" and model and (str(model) not in QWEN_SYCL_WINDOWS_PACKS or (family and str(family) not in QWEN_SYCL_WINDOWS_FAMILIES)):     # Windows: the packs QFN-B70 gated, no others
            return False
        if kind == "qwen4" and not any(a in QWEN4_SYCL_WINDOWS_ARCHS for a in windows_intel_archs(adapters)):   # Windows Qwen4 runs on the engine built for QWEN4_SYCL_WINDOWS_ARCHS: any other Intel card sees what 0.2.29 said
            return False
        from strata_control import ling32_family
        if kind == "nemochonk":
            from strata_control import nemochonk_family
            return nemochonk_family.backend_shipped("sycl")      # no Intel Arc row in 0.2.35 (nemochonk_family.SYCL_LATER_WORDS); STRATA_NEMOCHONK_BACKENDS=sycl is the developer's way in
        return {"ling32": bool(ling32_family.sycl_available()), "inkling": bool(INKLING_SYCL_WINDOWS_SHIPPED), "hy4": bool(HY4_SYCL_WINDOWS_SHIPPED),
                "qwen4": bool(QWEN4_SYCL_WINDOWS_SHIPPED), "qwen": bool(QWEN_SYCL_WINDOWS_SHIPPED)}.get(kind, False)
    except Exception:                                          # noqa: BLE001
        return False


def cards_supported_here(platform: str | None = None) -> bool:
    """Is an Intel Arc card part of this computer's hardware report: Linux (the SYCL engines), and Windows when at least one family's Windows Intel engine ships (route_here); never macOS (#12563)."""
    plat = platform or sys.platform
    if plat == "darwin" or not (plat.startswith("linux") or plat.startswith("win")):
        return False
    if plat.startswith("linux"):
        return True
    return any(route_here(k, plat) for k in ("ling32", "inkling", "hy4", "qwen", "glimmer"))


def family_kind(md: dict | None) -> str:
    """The route kind of a model-table entry (strata_mcp): "ling32", "inkling", "hy4", "qwen4", "nemochonk", "glimmer", "dsv41" or "qwen" (every other family)."""
    md = md or {}
    return "ling32" if md.get("ling32") else "inkling" if md.get("inkling") else "hy4" if md.get("hy4") else "qwen4" if md.get("qwen4") else "nemochonk" if md.get("nemochonk") else "glimmer" if md.get("glimmer") else "dsv41" if md.get("dsv41") else "qwen"


def windows_arc_cards(adapters=None) -> list[dict]:
    """The Intel Arc cards (discrete, with their own memory) of this Windows PC, from the display adapters' registry entries (engine_component.windows_display_adapters): vendor 8086, "Arc"
    in the name, 4 GB of memory or more, excluding built-in Intel Arc Graphics iGPUs whose Windows driver reports shared system memory (#12563).
    Never raises: a failed probe lists nothing.  `adapters`: a mocked list (tests)."""
    try:
        if adapters is None:
            from strata_control import engine_component as ec
            adapters = ec.windows_display_adapters()
        cards = []
        for ad in adapters:
            if (ad.get("vendor") == "8086"
                    and "arc" in str(ad.get("name", "")).lower()
                    and float(ad.get("vram_gb") or 0) >= 4.0
                    and not is_windows_intel_igpu(ad)):
                cards.append({"vendor": "intel", "name": str(ad["name"]), "vram_gb": float(ad["vram_gb"]), "usable": True, "index": len(cards)})
        return cards
    except Exception:                                          # noqa: BLE001 - a probe that fails lists nothing
        return []


def igpu_cards(root: str = "/sys/class/drm", platform: str | None = None) -> list[dict]:
    """Supported Intel Xe/Xe2/Xe3 integrated GPUs on Linux (U6), empty on non-Linux."""
    if not str(platform or sys.platform).startswith("linux"):
        return []
    from strata_cli.launch.catalog import intel_igpu_cards
    return intel_igpu_cards(root)


def arc_cards(root: str = "/sys/class/drm", platform: str | None = None) -> list[dict]:
    """The Intel Arc cards of this computer, as the Terminal lists them: Linux from the kernel's device list (strata_cli/launch/catalog.py intel_arc_cards), Windows from the display adapters
    (windows_arc_cards): vendor "intel", name, vram_gb (the card's own memory where it can be read, else the PCI id table's figure), usable True."""
    if str(platform or sys.platform).startswith("win"):
        return windows_arc_cards()
    from strata_cli.launch.catalog import intel_arc_cards
    return intel_arc_cards(root)


def engine_is_intel() -> bool:
    """Is the engine this computer's Strata Control would use the Intel one (SYCL)? The same decision the engine download makes (strata_control/
    engine_component.py detect_backend: STRATA_ENGINE_BACKEND, the saved choice, then the cards)."""
    from strata_control import engine_component as ec
    return ec.detect_backend()[0] == "sycl"


def cards_to_add(nvidia: list[dict], amd: list[dict], *, platform: str | None = None, cards=None, intel_engine=None) -> list[dict]:
    """The Arc cards to put in the hardware report beside `nvidia` and `amd`: none when either make has a usable card (those PCs are exactly what they
    were), none off Linux, none when the engine is not the Intel one. Never raises: a probe that fails adds nothing."""
    if not cards_supported_here(platform):
        return []
    if any(g.get("usable") for g in nvidia) or any(g.get("usable") for g in amd):
        return []
    plat = platform or sys.platform
    cards, intel_engine = cards or (windows_arc_cards if plat.startswith("win") else arc_cards), intel_engine or engine_is_intel
    try:
        found = cards()
        if not found or not intel_engine():
            return []
    except Exception:                                          # noqa: BLE001 - the hardware page never breaks over this
        return []
    return [dict(c) for c in found]
