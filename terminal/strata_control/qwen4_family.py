"""The Qwen4-35B-A3B family: its files (exact sizes and SHA-256), its engine component, its defaults and its sources.  Pure data and small helpers; the fit rule is qwen4_fit.py.

Qwen's Qwen4-35B-A3B (model_type qwen4_moe: 40 layers, a full-attention layer every 4th and three GDN layers between, 256 experts top-8, PLE n-gram embeddings, one MTP layer, a 27-layer
vision tower) as Strata's own `.strata` v1.2 quantization in three builds (Compact, Balanced, Ultra), plus the files that go with it: the PLE n-gram table as a GGUF (Q4 or Q8_0), the
MTP sidecar, the Vision shard and the Loop file.  The engine is the shape engine of the `q4_lite` geometry: component `strata-q4-lite` (strata_control/shape_engine.py), a compile of
the Strata engine program, so its command line is the Strata engine's.  Sizes and hashes are the owner's SHA256SUMS.txt of 2026-12-04 (the files at the model folder, checked with sha256).

THE ENGINE'S COMMAND LINE IS NOT FINAL.  Q4-CORE publishes the real flags in phaseA-tests/qwen4/CORE-API.md; until then `ENGINE_FILE_FLAGS` below is the single place that names how each
file is handed to the engine (every consumer builds its arguments through `engine_args()`), so the real flags change one table.

Download sources: the shipped list is the Hugging Face repo strata-engine/Qwen4-35B-A3B-Strata (private until the publish step; Q4-INTAKE uploads it) and the switch `released` in
data/qwen4-sources.json is false: with it false the family is offered only for files on the disk, a source set by hand (config key "qwen4_source", environment STRATA_QWEN4_SOURCE) or
STRATA_QWEN4_SHOW=1.  Never the owner's R2 bucket: that one is internal.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


def gguf_reader_folder(data: Path, own_folder: Path, filename: str) -> Path | None:
    """#8658: the reader cache, never inside the folder holding the person's model files."""
    own = own_folder.resolve()
    for candidate in (data / "models" / FAMILY, data / "picture-readers" / FAMILY):
        if not candidate.resolve().is_relative_to(own) and not (candidate / filename).resolve().is_relative_to(own):
            return candidate
    return None


def gguf_local_reader(folder: Path, model: str, mapped: Path | None = None, verify=None) -> tuple[Path | None, bool]:
    """#8658: find the user's reader or a size-matched parent; verify the latter when starting."""
    name, size, sha = gguf_files(model)["mmproj"]
    local = mapped if mapped and mapped.is_file() else folder / Path(name).name
    if not local.is_file() or local.with_name(local.name + ".part").exists():
        candidates = sorted(p for p in folder.glob("mmproj-*.gguf") if p.is_file())
        local = candidates[0] if candidates else local
    if local.is_file() and not local.with_name(local.name + ".part").exists():
        return local, False
    parent = folder.parent / Path(name).name
    try:
        if parent.is_file() and not parent.with_name(parent.name + ".part").exists() and parent.stat().st_size == size:
            if verify is None or verify(parent, size) == sha:
                return parent, True
    except OSError:
        pass
    return None, False


from strata_control import qwen4_fit

FAMILY = "qwen4-35b-a3b"
TAG = "qwen4-35b-a3b-"                # run config file: strata-qwen4-35b-a3b-compact.json (the usual strata-<tag><model>.json)
#: the run config's "arch"; the feed family of the shape is `qwen4exp_q4_lite` (shape_engine.family_of), and the arch is the same word so serve and Control tell the model by it
ARCH = "qwen4exp_q4_lite"
SHAPE = "q4_lite"                     # the engine component is the shape q4_lite: component:strata-q4-lite (strata_control/shape_engine.py)
COMPONENT = "strata-q4-lite"
#: ONE component, two programs in its folder (packaging decision 2026-12-04): `strata` is the qwen4exp engine at the q4_lite geometry (the Unsloth GGUF build) and `strata-q4-lite` is SHIP's
#: standalone host (the owner's .strata builds Compact / Balanced / Ultra; `strata-q4-lite --version` prints `strata-q4-lite <version>`). The run config's exe names the one its source needs.
GGUF_PROGRAM = "strata"
STRATA_PROGRAM = "strata-q4-lite"
#: The first component version that holds STRATA_PROGRAM: 0.2.26 stamps ONE engine version, 0.1.74, on every engine and on Control (the coordinator's decision, as 0.2.25 stamped 0.1.73), the shape
#: component strata-q4-lite included.  An older installed component says "needs a newer engine" for the .strata builds even when the file is there (engine_has_program).
QWEN4_STRATA_ENGINE_MIN = "0.1.74"


def program_file(program: str) -> str:
    """The program's file name on this platform: "strata" -> "strata.exe" on Windows."""
    return program + (".exe" if os.name == "nt" else "")


EXE = program_file(GGUF_PROGRAM)                             # the GGUF build's program (shape_engine.exe_name("q4_lite"))
STRATA_EXE = program_file(STRATA_PROGRAM)


#: THE program table: which program of the component a build runs on, by (source, backend).  The GGUF build and every Mac build run on `strata` (the qwen4exp engine at q4_lite: on a Mac the
#: .strata tiers are converted to a dense GGUF plus the .strata experts, see METAL_* below); the .strata tiers on NVIDIA and AMD run on the standalone host `strata-q4-lite`.
#: ONE ENGINE (owner decision 2026-12-14, release 0.2.32): on NVIDIA (cuda), Intel Arc (sycl) and Mac (metal) every .strata tier runs on `strata`; the packages of those backends no longer hold `strata-q4-lite`.
#: AMD (hip) too since 0.2.34 (owner 2026-12-16: "remove the lite engine, transition all from lite engine to the main one"): strata-q4-lite is in no package.
PROGRAM_BY_SOURCE_BACKEND = {("strata", "cuda"): GGUF_PROGRAM, ("strata", "hip"): GGUF_PROGRAM, ("strata", "metal"): GGUF_PROGRAM, ("strata", "sycl"): GGUF_PROGRAM,
                             ("gguf", "cuda"): GGUF_PROGRAM, ("gguf", "hip"): GGUF_PROGRAM, ("gguf", "metal"): GGUF_PROGRAM, ("gguf", "sycl"): GGUF_PROGRAM}
#: THE backends whose package still holds `strata-q4-lite` and whose .strata tiers can still run on it: none since 0.2.34 (AMD was the last one, owner 2026-12-16).  No switch, saved config or failure path may
#: pick it (uses_main_converter answers True for every tier on CUDA / HIP / SYCL, and a Mac converts the tier and runs `strata` by uses_metal_converter).  Only a SAVED config that still names the program runs it
#: until the one-time move rewrites it (saved_route_env).
Q4LITE_BACKENDS: tuple = ()


#: THE ROUTE of a Qwen4-35B-A3B `.strata` tier (Compact / Balanced / Ultra): the main `strata` engine (converting the small dense half to a GGUF while reading Section 4 experts in place from the `.strata` file) or the
#: standalone `strata-q4-lite`.  ONE ENGINE (owner decision 2026-12-14, end state of release 0.2.32): on NVIDIA (cuda) and Intel Arc (sycl) every tier runs on the main `strata`, always: no fit rule, no RAM rule, no v2 / v3
#: rule, no picture rule, no several-requests rule, and the packages of those backends no longer hold `strata-q4-lite`.  A Mac (metal) converts the tier and runs `strata` too (uses_metal_converter).  AMD (hip) since
#: 0.2.34: every card class, one request or several (0.2.33 kept strata-q4-lite for the card classes outside its gate, for several requests at once and for STRATA_QWEN4_ON_MAIN=0; owner 2026-12-16: all of it to main).
#: STRATA_QWEN4_ON_MAIN is RETIRED (0.2.34): no code reads it any more; the name stays here only so the settings register and old notes can point at it.
QWEN4_ON_MAIN_ENV = "STRATA_QWEN4_ON_MAIN"
MAIN_BACKENDS = ("cuda", "hip", "sycl")
MAIN_DEFAULT_BACKENDS = ("cuda", "hip", "sycl")
#: (until 0.2.31 an installed v2 Compact / Balanced kept strata-q4-lite and a tier that fitted the card did too; measured 2026-12-10 / 12-14 on the oneeng-0232 engine, tok/s, prompt 4K / 16K, decode short / 1K / 4K / 16K:
#:   RTX 5070 12 GB, Windows, v2 Compact:  main 3311 / 3493, 117.7 / 127.2 / 161.3 / 175.6   q4-lite 1561 / 1521, 130.2 / 128.9 / 119.2 / 115.0
#:   RTX 5090 whole card (fits), Linux:   v2 Compact main 11304 / 11033, 316.2 / 319.1 / 428.3 / 511.6   q4-lite 8365 / 7712, 318.2 / 299.7 / 308.8 / 314.7
#:                                         v2 Balanced main 10783 / 10397, 319.7 / 320.2 / 383.3 / 360.8   q4-lite 7927 / 7316, 318.1 / 290.8 / 297.9 / 277.4
#:   RTX 5090 held at 16 GB, v2 Compact (fits):  main 7855 / -, 340.0 / 328.2 / 443.1 / 504.2   q4-lite 8370 / 7685, 338.0 / 319.9 / 308.8 / 319.2
#: The owner accepted the short-decode loss on a 12 GB card for the prompt and long-context gains.)
#: Several requests at once (`"parallel": N`, the engine's `--batch N` batch slots, written by the generic server path, up to MAIN_PARALLEL_MAX): the OFFER of the choice stays on the backends of MAIN_PARALLEL_BACKENDS (NVIDIA,
#: and AMD since 0.2.34, where strata-q4-lite's `--parallel` offered it before: the choice is kept, its default stays one request there, MAIN_PARALLEL_DEFAULT_ONE; Intel Arc: no slots measured on the main route), the ROUTE no longer depends on it (a tier on Intel Arc with parallel > 1 runs on `strata`; the slot flags are withheld there, INTEL_TIER_WITHHELD_FLAGS).  ONE-ENG/PAR 2026-12-14, RTX 4090 24 GB, Linux, v3 Compact, the real server,
#: greedy, 200 tokens, N chats started together, engine 2375a58ced (the slots' K/V mapped on demand, the page-locked tier fixes of cf424a1c4b).  Aggregate tok/s with the prompt read (1K / 8K prompt), per-chat decode tok/s at 1K, N = 2 / 3 / 4:
#:   whole card   main 182/89, 218/94, 239/95 ; 117, 96, 80      strata-q4-lite 170/84, 214/98, 245/103 ; 105, 88, 79
#:   held to 16 GB  main 145/76, 163/62, 181/82 ; 95, 73, 64     strata-q4-lite 120/46, 123/40, 120/36 ; 80, 58, 45
#:   held to 12 GB  main 106/63, 117/66, 122/66 ; 71, 54, 42     strata-q4-lite 51/15, 56/16, 43/13 ; 40, 28, 15
#: (before the on-demand slot K/V the main route fell to 62 aggregate and 17 tok/s a chat at N = 4: docs/QWEN4_35B.md, "Several requests at once on the main route").
MAIN_PARALLEL_BACKENDS = ("cuda", "hip")
#: the backends where nobody's choice means ONE request on the main route (the released AMD default of strata-q4-lite, parallel_for): a person may still ask for more
MAIN_PARALLEL_DEFAULT_ONE = ("hip",)
MAIN_PARALLEL_MAX = 8      # the engine's batch window holds eight rows without a layer split (docs/BATCHING.md); a larger request is capped there, with its own line


_ARC_VRAM: dict = {}


def arc_vram_gib() -> float | None:
    """The video memory (GiB) of the Intel Arc card Qwen4 runs on, for the route rule: the largest usable discrete Arc card of this PC (intel_app.arc_cards: Linux from the kernel's device list, Windows from the display
    adapters); asked once per 30 s; None when none is found or the probe fails."""
    import time
    now = time.monotonic()
    hit = _ARC_VRAM.get("v")
    if hit is not None and now - hit[0] < 30.0:
        return hit[1]
    value = None
    try:
        from strata_control import intel_app
        sizes = [float(c.get("vram_gb") or 0.0) for c in intel_app.arc_cards() if c.get("usable", True)]
        value = max(sizes) if sizes and max(sizes) > 0 else None
    except Exception:                                        # noqa: BLE001 - not judged
        value = None
    _ARC_VRAM["v"] = (now, value)
    return value


def route_vram_gib(backend=None, device=None) -> float | None:
    """The video memory (GiB) of the card a start uses, for the route rule: NVIDIA by nvidia-smi (card_vram_gib), Intel Arc by its own card list (arc_vram_gib; the install passes the card it chose, every caller that does
    not - the update, Load, the app's and the TUI's previews - reads it here); None for any other backend or when it cannot be read."""
    be = str(backend or "cuda").strip().lower()
    if be == "sycl":
        return arc_vram_gib()
    if be != "cuda":
        return None
    return card_vram_gib(device)


def route_ram_gib() -> float | None:
    """The physical RAM (GiB) of this PC for the route rule (psutil); None when it cannot be read (the RAM is then not judged)."""
    try:
        import psutil
        return float(psutil.virtual_memory().total) / (1 << 30)
    except Exception:                                        # noqa: BLE001
        return None


#: Does the main `strata` route read pictures on this backend?  NVIDIA and AMD: yes (strata-vision runs beside it).  Intel Arc: yes, but only with an engine package that really holds the reader (the CPU
#: `strata-vision` of the SYCL q4_lite package, capability word `strata_vision`): MAIN_ROUTE_PICTURES_NEEDS_FLAG names the backends whose package must declare ENGINE_CAPABILITY_FLAGS["main_pictures"]
#: (package_engine.py writes it into a q4_lite SYCL package that carries strata-vision).  ONE ENGINE (owner, 2026-12-14): there is no q4-lite on Intel, so a SYCL package from before the reader (0.1.79, 0.1.80)
#: still runs the tier on the main `strata`, with pictures OFF (vision_ready says no for it: no `--vision`, no reader, the existing "pictures are off" lines) until the engine is updated to a package that holds the reader.
MAIN_ROUTE_PICTURES = {"cuda": True, "hip": True, "sycl": True}
MAIN_ROUTE_PICTURES_NEEDS_FLAG = ("sycl",)
#: Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): all backends (CUDA, HIP, SYCL, Metal) default to GPU Vision
#: on demand (0 MiB idle VRAM, immediate post-encode release), falling back to CPU automatically if the package only
#: carries CPU `strata-vision` or if GPU OOMs. Explicit `--vision cpu` / `--vision-mode cpu` is always honored.
MAIN_ROUTE_CPU_READER = ()
#: the AMD/Intel GPU reader of an engine package and the CPU reader beside it (the same program without a GPU runtime)
GPU_TO_CPU_READER = {"strata-vision-hip": "strata-vision", "strata-vision-sycl": "strata-vision"}


def cpu_reader_of(exe):
    """The CPU picture reader for a reader path or "component:..." reference: a GPU reader (GPU_TO_CPU_READER) becomes the `strata-vision` beside it, with the same
    extension and folder; anything else is returned as it is (str when it was given as str)."""
    if exe is None:
        return None
    text = str(exe)
    cut = max(text.rfind("/"), text.rfind("\\"), text.rfind(":"))
    head, name = text[:cut + 1], text[cut + 1:]
    stem, ext = (name[:-4], name[-4:]) if name.lower().endswith(".exe") else (name, "")
    cpu = GPU_TO_CPU_READER.get(stem.lower())
    if cpu is None:
        return exe
    out = head + cpu + ext
    return Path(out) if isinstance(exe, Path) else out


def main_route_reads_pictures(backend=None, components=None) -> bool:
    """Does the main `strata` route read pictures on this backend with the engine that is installed (or is about to be installed: engine_declares_for)?  The table's word, and on a backend of
    MAIN_ROUTE_PICTURES_NEEDS_FLAG the engine package's own declaration of the reader."""
    be = str(backend or "cuda").strip().lower()
    if not MAIN_ROUTE_PICTURES.get(be, True):
        return False
    if be in MAIN_ROUTE_PICTURES_NEEDS_FLAG:
        return engine_declares_for(ENGINE_CAPABILITY_FLAGS["main_pictures"], components, be)
    return True


def main_reader_kind(backend=None, *, vram_gb: float | None = None, unified: bool = False) -> str:
    """"cpu" or "gpu": the reader the "vision" section of a main-route config starts (setup's VISION table has the picture budget of each).
    Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): CUDA, HIP, SYCL, and Metal all default to GPU via vision_reader.default_mode
    (setup falls back cleanly to CPU `strata-vision` if a HIP/SYCL engine folder does not ship the GPU reader binary)."""
    be = str(backend or "cuda").strip().lower()
    if be in MAIN_ROUTE_CPU_READER:
        return "cpu"
    if be == "metal":
        return "gpu"
    from strata_control import vision_reader
    make = "amd" if be == "hip" else "intel" if be == "sycl" else "nvidia" if be == "cuda" else ""
    return vision_reader.default_mode(vram_gb, make, unified=unified)


def config_pictures(cfg, args=None) -> bool:
    """Does this saved run config read pictures (`--vision` in its arguments or a "vision" section)?  What the route rule asks on Intel Arc."""
    if not isinstance(cfg, dict):
        return DEFAULT_VISION
    arg_list = [str(a) for a in (args if args is not None else (cfg.get("args") or []))]
    return "--vision" in arg_list or bool(cfg.get("vision"))


def has_q4lite(backend=None) -> bool:
    """Does this backend's package still hold `strata-q4-lite` (and may a tier still run on it)?  No backend since 0.2.34 (Q4LITE_BACKENDS is empty); kept for the callers."""
    return str(backend or "cuda").strip().lower() in Q4LITE_BACKENDS


#: The marker saved_route_env puts on a saved run config whose exe is still `strata-q4-lite`: only a dict that carries it keeps a tier on that program (no package holds it since 0.2.34, so such a start
#: runs only while an older engine folder still has it, or says it does not).  The move to the main route (qwen4_move) removes the reason: it rewrites the config for `strata`.
SAVED_Q4LITE_ENV = "STRATA_QWEN4_SAVED_ROUTE_Q4LITE"


def saved_q4lite(env: dict | None) -> bool:
    """Does this route env (saved_route_env) say "a saved config that still runs on strata-q4-lite"?"""
    return isinstance(env, dict) and str(env.get(SAVED_Q4LITE_ENV) or "") == "1"


#: AMD, 0.2.33 (owner: "AMD one engine"): the HIP card classes whose 0.2.33 gate passed on the main `strata` (the Control's own argv after the real move, ids, golden top-1 / KL vs BF16, speed vs strata-q4-lite 0.1.81,
#: a picture, 20 starts without a fault; notes-amd-one.md "0.2.33 AMD gate").  Since 0.2.34 (owner 2026-12-16: no case stays on strata-q4-lite) it no longer decides a route: every AMD card runs a tier on the main
#: `strata`.  It stays as the record of which classes were gated (the tests and the release notes read it).
#:   gfx12  R9700 Ultra: prompt x1.13 / x1.29 vs q4-lite 0.1.81 (3326 / 3580 vs 2930 / 2778 tok/s at 4K / 16K), decode x0.94 / x1.03 / x0.90 (d0 / d4k / d16k: the no-kv-grow cost, next-update list);
#:          golden vs BF16 top-1 0.97587 / KL 0.016016 (0.2.32 engine 0.97691 / 0.015002); 20 / 20 starts; owner 2026-12-15 "Move it, fast kernel on".
#:   gfx103 RX 6700 XT Compact (the Control's plain argv, the spill rule): prompt x2.87 / x3.13, decode x1.27 / x2.02 / x2.29 vs q4-lite 0.1.81; greedy ids the 0.2.32 engine's (no WMMA tile on RDNA2);
#:          20 / 20 starts.
#:   gfx11  RX 7900 XT Compact: prompt x1.15 / x1.40, decode x1.09 / x0.99 / x1.00; golden top-1 0.94549 / KL 0.077974 (0.2.32 engine 0.94531 / 0.076268); 20 / 20 starts.
#:          Strix Halo Ultra (Windows): prompt x1.36 / x1.48, decode x1.03 / x1.08 / x0.98 (Compact x1.44 / x1.50, x0.93 / x1.05 / x0.92); golden 0.97656 / 0.014937 (0.97639 / 0.015229); 20 / 20 starts.
#:   gfx1150 Radeon 890M (Windows, 0.2.34, owner 2026-12-16 "transition all from lite engine to the main one": the route rule sends no Qwen4 case to strata-q4-lite; q4-lite's
#:          numbers are the target main has to reach).  GSQ-RCO-IQ3_S on main vs the owner's local 0.1.80: ids SAME x3, golden top-1 0.95868 / KL 0.046023 (0.1.80: 0.95972 / 0.045225),
#:          prompt x0.98 / x0.99, decode x1.02 / x0.99 / x1.06.  Compact main vs q4-lite 0.1.83: prompt x0.70 / x0.71 (x1.48 / x1.55 with the iGPU prompt set), decode x0.79 / x0.97 / x0.89
#:          (the open main-engine gap, notes-gfx1150.md).
QWEN4_HIP_MAIN_CLASSES = {
    "gfx12": ("gfx1200", "gfx1201"),
    "gfx11": ("gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151"),           # the archs the rx7900 / halo / Windows rdna3 / strixpoint packages are built for
    "gfx103": ("gfx1030", "gfx1031", "gfx1032"),                     # the archs the rx6000 packages are built for
}


def main_route_default(build=None, backend=None, *, vram_gib=None, ctx=None, model_bytes=None, ram_gib=None, env: dict | None = None, components=None, pictures: bool | None = None, archs=None) -> bool:
    """The route rule: True for a .strata tier on CUDA, HIP and SYCL (MAIN_DEFAULT_BACKENDS), always (one engine: owner decision 2026-12-14, AMD 2026-12-16; no fit, RAM, v2 / v3, picture, card-class or
    several-requests carve-out); False for any build that is not a tier and for any other backend.  The keyword arguments (`vram_gib` ... `archs`) are the old rule's inputs and are kept so every caller still
    compiles; none of them is read any more."""
    if build not in BUILDS:
        return False
    return str(backend or "cuda").strip().lower() in MAIN_DEFAULT_BACKENDS


def qwen4_on_main_enabled(env: dict | None = None, components=None, *, build=None, backend=None, vram_gib=None, ctx=None, model_bytes=None, ram_gib=None, pictures: bool | None = None) -> bool:
    """Is the Qwen4 `.strata`-on-main-`strata` route active for this tier on this backend?  Always for a tier on CUDA / HIP / SYCL (main_route_default): no package holds `strata-q4-lite` and no switch sends a tier
    there (STRATA_QWEN4_ON_MAIN is retired, 0.2.34).  ONE exception: a SAVED run config that still names `strata-q4-lite` (saved_route_env marks it, SAVED_Q4LITE_ENV) keeps running there as saved until the move to the
    main route has been made (an older engine folder of that PC still holds the program, or the start says it does not): that is a start that already has its route, not a pick."""
    if saved_q4lite(env):
        return False
    return main_route_default(build, backend, env=env, components=components)


def uses_main_converter(build=None, backend=None, *, env: dict | None = None, components=None, parallel: int = 1, vram_gib=None, ctx=None, model_bytes=None, ram_gib=None, pictures: bool | None = None) -> bool:
    """Is this build a `.strata` tier running on the main `strata` engine on CUDA / HIP / SYCL (converted dense GGUF + in-place `.strata` experts)?  True for every tier there (one engine, owner decision 2026-12-14,
    AMD 2026-12-16: no package holds `strata-q4-lite`; the several-requests choice reaches the main route's batch slots on NVIDIA and AMD, and is withheld on Intel); False for a saved config that still names
    `strata-q4-lite` (not moved yet).  A Mac is not here: uses_metal_converter.  `parallel`, `vram_gib`, `ctx`, `model_bytes`, `ram_gib` and `pictures` are the old rules' inputs, kept for the callers; nothing reads them."""
    if build not in BUILDS:
        return False
    be = str(backend or "cuda").strip().lower()
    if be not in MAIN_BACKENDS:
        return False
    return qwen4_on_main_enabled(env=env, components=components, build=build, backend=be)


def program_for(build=None, backend=None, *, env: dict | None = None, components=None, parallel: int = 1, vram_gib=None, ctx=None, model_bytes=None, ram_gib=None, pictures: bool | None = None) -> str:
    """The program of the component this build runs on for this backend (no backend means cuda; an unknown build is the GGUF build's `strata`).  The route rule's inputs (vram_gib, ctx, model_bytes, ram_gib) are
    uses_main_converter's."""
    if uses_main_converter(build, backend, env=env, components=components, parallel=parallel, vram_gib=vram_gib, ctx=ctx, model_bytes=model_bytes, ram_gib=ram_gib, pictures=pictures):
        return GGUF_PROGRAM
    if build in BUILDS and saved_q4lite(env) and str(backend or "cuda").strip().lower() in MAIN_BACKENDS:
        return STRATA_PROGRAM                                  # a saved config that still names strata-q4-lite (not moved yet): the program it was written for
    src = "strata" if build in BUILDS else "gguf"
    return PROGRAM_BY_SOURCE_BACKEND.get((src, str(backend or "cuda").lower()), GGUF_PROGRAM)


#: The engine programs the package of the shape component holds on each backend: `strata` alone everywhere (cuda, sycl and metal since the owner's one-engine decision of 2026-12-14, hip since 0.2.34), and every
#: .strata tier runs on it.  tools/test_qwen4_offered_builds.py pins this table to the packaging scripts.  A .strata tier is offered on a backend only when the package holds the program it runs on (`strata`).
PACKAGE_PROGRAMS = {"cuda": (GGUF_PROGRAM,), "hip": (GGUF_PROGRAM,), "metal": (GGUF_PROGRAM,), "sycl": (GGUF_PROGRAM,)}


def sycl_tiers_platform() -> bool:
    """Kept for the callers and tests: the Intel Arc tiers are offered on Windows and Linux (they run on `strata` now, no SYCL q4-lite port decides)."""
    return sys.platform in ("win32", "linux")


def package_has_program(program: str, backend=None, components=None) -> bool:
    """Does the engine package of this backend hold `program`?  `strata` is in every package.  `strata-q4-lite` in none since 0.2.34 (Q4LITE_BACKENDS is empty): the installed engine would say so itself (engine_has_program);
    else the PACKAGE_PROGRAMS table of what the packaging builds.  (Until 0.2.31 an Intel Arc tier was listed only for an engine that declared ENGINE_CAPABILITY_FLAGS["sycl_tiers"]: no SYCL q4-lite port is built now.)"""
    if program != GGUF_PROGRAM and not has_q4lite(backend):
        return False                                          # cuda / sycl / metal packages hold no strata-q4-lite, whatever an old engine folder on the disk still has
    if program != GGUF_PROGRAM and engine_has_program(components, program) is True:       # an installed engine that holds it: offered whatever the table says
        return True
    return program in PACKAGE_PROGRAMS.get(str(backend or "cuda").lower(), (GGUF_PROGRAM,))        # an old engine without it keeps the tiers listed: the Models page says "needs a newer engine" and updates


#: the UD quants a Mac offers only with an engine that has Q4-METAL2's changes (ENGINE_FEATURE_MIN["metal_q5_q8"]); CUDA / HIP run them on the released engines (Q4-UD's matrix)
METAL_NEW_ENGINE_QUANTS = ("UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL")


METAL_STREAM_FREE_GB = 6.0           # the RAM a Mac keeps for the system and the engine's windows beyond the quant's own files (UD-Q4_K_XL: 22 + 11.5 GB of files, about 40 GB)


def metal_ud_hidden(build, backend, ram_gb, components=None) -> bool:
    """Is this UD quant hidden on this Mac?  Only with the released Metal engine (< ENGINE_FEATURE_MIN["metal_q5_q8"]): its streaming path is broken, so a quant that does not fit the RAM resident is not
    offered (Q4-METAL2: UD-Q4_K_XL under about 40 GB stops with 'blk.40. has no routed experts').  False for an unknown RAM, for another backend and with the 0.1.74.1 engine."""
    if str(backend or "").lower() != "metal" or build not in GGUF_BUILDS or not ram_gb or engine_has("metal_q5_q8", components):
        return False
    try:
        files_gb = (qwen4_fit.gguf_trunk_bytes(build) + qwen4_fit.gguf_ple_bytes(build)) / 1e9
        return float(ram_gb) < files_gb + METAL_STREAM_FREE_GB
    except Exception:                                        # noqa: BLE001 - not judged: offered
        return False


def gsq_hidden(build, backend=None, components=None, *, public: bool | None = None) -> str | None:
    """Why a GSQ-RCO build (ISTA-DASLab's GGUFs, GSQ_BUILDS) is not offered here, one plain sentence, or None when it is (and for every other build: never hidden by this).  The engine holds the types of these files on
    NVIDIA, AMD and Intel Arc, and GSQ-RCO-IQ3_XXS / GSQ-RCO-IQ3_S on Metal too (GGUF_QUANTS[...]["backends"]); an installed engine older than ENGINE_FEATURE_MIN["gsq_rco"] has no kernels for their IQ2 downs.  The Q2_K_XL build's routed types are all covered by the same source files; a user has hardware-run it on CUDA (RTX 5070 Ti, engine 0.1.79), but it is still untested on AMD.  An unknown backend counts as NVIDIA (no backend: cuda); no engine installed
    is not judged (the install fetches the current one).  UD-Q4_K_M is not a GSQ-RCO build but is hidden here too from an app whose tables do not name it (APP_FEATURE_MIN["ud_q4_k_m"])."""
    if build == "UD-Q4_K_M" and app_too_old("ud_q4_k_m"):
        return f"UD-Q4_K_M needs Strata app {APP_FEATURE_MIN['ud_q4_k_m']} or newer"
    if build in ATOMIC_BUILDS:
        if str(backend or "cuda").lower() != "cuda":
            return "AtomicChat Uncensored GGUF builds have been validated on CUDA only."
        if app_too_old("atomic"):
            return f"{build} needs Strata app {APP_FEATURE_MIN['atomic']} or newer"
    if build not in GSQ_BUILDS:
        return None
    be = str(backend or "cuda").lower()
    if build in KQ_BUILDS and not (KQ_PUBLIC if public is None else public):      # the kquants' repo is private until its makers publish it: never offered (setup takes them only from files on the disk: public=True judges the rest)
        return f"{GGUF_QUANTS[build]['title']}: {KQ_NOT_PUBLIC}"
    if be not in kq_backends(build, components):
        return f"{GGUF_QUANTS[build]['title']} is not offered on {_BACKEND_WORDS.get(be, be)}: its engine has no kernels for these files' expert types yet"
    if app_too_old("gsq_rco"):                               # the 0.2.28 app: Terminal only (APP_FEATURE_MIN)
        return f"GSQ-RCO builds need Strata app {APP_FEATURE_MIN['gsq_rco']} or newer"
    if build in KQ_BUILDS and app_too_old("gsq_kq"):                            # ISTA-DASLab's kquants: in the app's tables from 0.2.32, the Terminal has them with Control
        return f"{GGUF_QUANTS[build]['title']} needs Strata app {APP_FEATURE_MIN['gsq_kq']} or newer"
    if build in ABL_BUILDS and app_too_old("gsq_abl"):                          # SC117's abliterated builds (#9579): in the app's tables from 0.2.31, the Terminal has them with Control
        return f"{GGUF_QUANTS[build]['title']} needs Strata app {APP_FEATURE_MIN['gsq_abl']} or newer"
    if build in UKIS_BUILDS and app_too_old("gsq_ukis"):                        # UkisAI's Swift builds (#9455): in the app's tables from 0.2.31, the Terminal has them with Control
        return f"{GGUF_QUANTS[build]['title']} needs Strata app {APP_FEATURE_MIN['gsq_ukis']} or newer"
    if build in ABIRAY_BUILDS and app_too_old("abiray"):                        # Abiray's uncensored GSQ-RCO K-quant builds (#10494): in the app's tables from 0.2.37, the Terminal has them with Control
        return f"{GGUF_QUANTS[build]['title']} needs Strata app {APP_FEATURE_MIN['abiray']} or newer"
    if build == "GSQ-RCO-Q2_K_XL" and app_too_old("gsq_rco_q2kxl"):          # the 0.2.29 app does not know this build (its tables name three GSQ-RCO builds): Terminal only until app 0.2.30
        return f"GSQ-RCO-Q2_K_XL needs Strata app {APP_FEATURE_MIN['gsq_rco_q2kxl']} or newer"
    return gsq_engine_too_old(build, be, components)


#: THE line when the installed engine is older than a gated build's minimum (gsq_engine_need): the list hides the build with it, and setup stops with it when the engine it has just installed is
#: still older (a lagging feed): the same words in the Terminal and the app.
ENGINE_TOO_OLD = "This build needs engine {need} or newer; update Strata first"


def gsq_engine_need(build, backend=None) -> str | None:
    """The first engine a GSQ-RCO build runs on, on this backend (None: not a gated build).  The kquants: ENGINE_FEATURE_MIN["gsq_kq"] on CUDA / HIP / SYCL, METAL_KQ_ENGINE on a Mac; the other
    GSQ-RCO builds: ENGINE_FEATURE_MIN["gsq_rco"]."""
    if build not in GSQ_BUILDS:
        return None
    if build in KQ_BUILDS or build in ABIRAY_BUILDS:
        return ENGINE_FEATURE_MIN["metal_kquants"] if str(backend or "cuda").lower() == "metal" else ENGINE_FEATURE_MIN["gsq_kq"]
    return ENGINE_FEATURE_MIN["gsq_rco"]


def gsq_engine_too_old(build, backend=None, components=None) -> str | None:
    """ENGINE_TOO_OLD when an engine IS installed and is older than gsq_engine_need, else None (no engine installed: not judged, the install brings the current one; an unreadable version: not judged).
    Setup asks it again right after its engine step (qwen4_gguf_engine_gate), so an install never finishes on an engine below the row's minimum."""
    need = gsq_engine_need(build, backend)
    if not need:
        return None
    try:
        version = installed_engine_version(components)
        from strata_control import engine_component as ec
        if version and ec._version_key(version) < ec._version_key(need):
            return ENGINE_TOO_OLD.format(need=need)
    except Exception:                                        # noqa: BLE001 - not judged: offered
        pass
    return None


def kq_backends(build, components=None) -> tuple:
    """The backends a GSQ-RCO build is offered on: its row's "backends"; a kquants build keeps "metal" only while a Mac engine version is named for them (ENGINE_FEATURE_MIN["metal_kquants"]; None = never
    on a Mac).  An installed engine older than that version is judged by gsq_engine_too_old (one line: update Strata), not here."""
    row = GGUF_QUANTS.get(build, {})
    out = tuple(row.get("backends") or ("cuda", "hip", "sycl", "metal"))
    if build in KQ_BUILDS and "metal" in out and not ENGINE_FEATURE_MIN.get("metal_kquants"):
        out = tuple(b for b in out if b != "metal")
    return out


def offered_builds(backend=None, components=None, ram_gb=None, *, env: dict | None = None) -> tuple:
    """The builds this backend's engine can run, in the order the lists show them: the .strata tiers whose program the package holds, then the UD GGUF builds (their program, `strata`, is in every package)."""
    ggufs = tuple(g for g in GGUF_BUILDS if GGUF_QUANTS.get(g, {}).get("menu", True) is not False and not gsq_hidden(g, backend, components))          # C1: hidden ("menu": False) rows are known/adoptable but not added to menus
    if str(backend or "").lower() == "metal" and not engine_has("metal_q5_q8", components):
        ggufs = tuple(g for g in ggufs if g not in METAL_NEW_ENGINE_QUANTS and not metal_ud_hidden(g, backend, ram_gb, components))          # the released Metal engine: Q8_K_XL gives NaN, Q5 / Q6 and a quant that streams stop (0.1.74.1 fixes both)
    tiers = tuple(b for b in BUILDS if package_has_program(program_for(b, backend, env=env, components=components), backend, components))
    if str(backend or "").lower() == "sycl":
        if intel_tier_hidden(backend):
            tiers = ()                                         # an Intel card the tiers were never run on (Arc A-series): the UD builds only (intel_tier_hidden says why)
        return ggufs + tiers                                   # Intel Arc: the UD builds come first (recommended), the tiers follow as options
    return tiers + ggufs


def default_build_for(backend=None, components=None) -> str:
    """The build a list opens on and a setup without --model takes:
    - Intel Arc (`sycl`): UD-Q4_K_XL (tiers follow as options).
    - NVIDIA (`cuda`, B1 / GG-08): Unsloth Dynamic v3.5 GGUF fallback (`UD-IQ3_XXS`, with `qwen4_fit.recommend` picking memory-matched `UD-IQ3_XXS` / `UD-Q4_K_S` / `UD-Q5_K_XL` when VRAM/RAM is known; `.strata` tiers remain available in the menu).
    - AMD (`hip`) & Apple Silicon (`metal`): Compact `.strata` tier (or UD-Q4_K_XL where only GGUF builds run)."""
    offered = offered_builds(backend, components)
    be = str(backend or "cuda").lower()
    if be == "sycl":
        return GGUF_BUILD if GGUF_BUILD in offered else offered[0]
    if be == "cuda":
        return "UD-IQ3_XXS" if "UD-IQ3_XXS" in offered else (GGUF_BUILD if GGUF_BUILD in offered else offered[0])
    return DEFAULT_BUILD if DEFAULT_BUILD in offered else offered[0]


def uses_standalone_host(build=None, backend=None, *, env: dict | None = None, components=None, parallel: int = 1) -> bool:
    """Does this build run on the standalone `strata-q4-lite` (only a SAVED .strata config that still names it and is not moved yet: no backend has it since 0.2.34)?  False for the GGUF build, for every build on cuda / hip / sycl / metal, and for tiers running on main `strata`."""
    return program_for(build, backend, env=env, components=components, parallel=parallel) == STRATA_PROGRAM


def uses_metal_converter(build=None, backend=None) -> bool:
    """Is this build a .strata tier on a Mac (converted at install: METAL_* below, runs on `strata`)?"""
    return build in BUILDS and str(backend or "").lower() == "metal"


def exe_reference(build=None, backend=None, *, env: dict | None = None, components=None, parallel: int = 1) -> str:
    """The run config's `exe` of a build: "component:strata-q4-lite" for a build that runs on the component's own program `strata` (the GGUF build, every build on a Mac, and tiers on main `strata`: byte-identical to what
    setup wrote before), "component:strata-q4-lite/strata-q4-lite" only for a saved config that still runs the standalone host (no route writes it since 0.2.34)."""
    from strata_control import engine_component as ec
    program = program_for(build, backend, env=env, components=components, parallel=parallel)
    return ec.program_reference(COMPONENT, "" if program == GGUF_PROGRAM else program)


def q4lite_exe_reference() -> str:
    """"component:strata-q4-lite/strata-q4-lite": the run config's exe of the standalone host, on any backend.  No route writes it since 0.2.34; only the launcher's adoption of a folder of the
    person's own .strata files does, as the shape the move to the main engine reads (qwen4_move.of_config) and converts right after."""
    from strata_control import engine_component as ec
    return ec.program_reference(COMPONENT, STRATA_PROGRAM)


def program_of(exe) -> str:
    """Which program a run config's exe asks for: "strata-q4-lite" (a .strata build), "strata" (the plain reference or a path to it), "" for something else."""
    from strata_control import engine_component as ec
    text = str(exe or "")
    if ec.is_reference(text):
        name, program = ec.split_reference(text)
        return (program or GGUF_PROGRAM) if name == COMPONENT else ""
    base = text.replace("\\", "/").rsplit("/", 1)[-1].lower()
    base = base[:-4] if base.endswith(".exe") else base
    return base if base in (GGUF_PROGRAM, STRATA_PROGRAM) else ""


def engine_has_program(components=None, program: str = STRATA_PROGRAM) -> bool | None:
    """Does the installed q4_lite component hold `program` (and, once QWEN4_STRATA_ENGINE_MIN is set, is it that version or newer)?  None when no component is installed here (nothing to
    judge: the install fetches it), False when the newest installed one lacks it: the Models panel then says "needs a newer engine" for a .strata build.  Reads the manifests only, never raises."""
    try:
        from strata_control import engine_component as ec, shape_engine
        have = shape_engine.installed(SHAPE, components)
        if not have:
            return None
        newest = have[-1]
        if not ec.program_path(newest.exe, program).is_file():
            return False
        if QWEN4_STRATA_ENGINE_MIN and ec._version_key(newest.version) < ec._version_key(QWEN4_STRATA_ENGINE_MIN):
            return False
        return True
    except Exception:                                        # noqa: BLE001 - a missing or damaged folder: not judged
        return None


def tier_engine_ready(build=None, backend=None, components=None, *, env: dict | None = None) -> bool | None:
    """Does the installed q4_lite engine hold what a .strata tier needs on this backend?  A saved config not moved yet, on `strata-q4-lite`: the program is in the folder (engine_has_program).  Every tier on cuda / hip / sycl (one engine, owner
    2026-12-14): the engine declares ENGINE_CAPABILITY_FLAGS["strata_on_main"], the main route the tier runs on; an older engine does not, and the Models page says "needs a newer engine" and offers the update.
    None when the build is not a tier, the tier is on a Mac (the converted GGUF runs on any Metal engine) or no engine is installed yet (the install fetches the current one)."""
    try:
        if build not in BUILDS:
            return None
        be = str(backend or "cuda").strip().lower()
        if uses_standalone_host(build, be, env=env, components=components):
            return engine_has_program(components)
        if not uses_main_converter(build, be, env=env, components=components):
            return None
        from strata_control import shape_engine
        if not shape_engine.installed(SHAPE, components):
            return None
        return engine_declares(ENGINE_CAPABILITY_FLAGS["strata_on_main"], components, backend=be)
    except Exception:                                        # noqa: BLE001 - not judged
        return None


def engine_reader_path(components=None) -> Path | None:
    """The picture reader program (`strata-vision`) of the newest installed q4_lite engine package, None when none is installed or it holds no reader.  Reads the folder only, never raises."""
    try:
        from strata_control import engine_component as ec, shape_engine
        have = shape_engine.installed(SHAPE, components)
        if not have:
            return None
        path = ec.program_path(have[-1].exe, "strata-vision")
        return path if path.is_file() else None
    except Exception:                                        # noqa: BLE001
        return None


TITLE = "Qwen Qwen4-35B-A3B"
BY = "Strata's own quantization of Qwen's model"
BUILDS = ("Compact", "Balanced", "Ultra")
DEFAULT_BUILD = "Compact"
#: the PLE n-gram table: a GGUF the engine reads beside the model.  Q4 is the default, Q8_0 when the RAM allows (qwen4_fit.ple_for)
PLE_KINDS = ("Q4", "Q8")
DEFAULT_PLE = "Q4"
FILE_PREFIX = "Qwen4-35B-A3B-"
MODEL_FILES = {"Compact": "Qwen4-35B-A3B-Compact.strata", "Balanced": "Qwen4-35B-A3B-Balanced.strata", "Ultra": "Qwen4-35B-A3B-Ultra.strata"}
PLE_FILES = {"Q4": "Qwen4-35B-A3B-PLE-Q4.gguf", "Q8": "Qwen4-35B-A3B-PLE-Q8_0.gguf"}
MTP_FILE = "Qwen4-35B-A3B-MTP.strata"
VISION_FILE = "Qwen4-35B-A3B-Vision.strata"
LOOP_FILE = "Qwen4-35B-A3B-Loop.safetensors"
#: Loop (2 steps): the model's recurrent-depth adapter (147 MB).  When it is on, the engine runs a 2-step recurrent-depth pass (thinks each word twice: slower, a little closer to the original model).  OFF by
#: default; optional and small: the file is fetched and handed to the engine ONLY when Loop is on.  Shown only for Qwen4 with Strata's own quant.  CLI: `--loop on|off`, run config key `qwen4_loop`.
DEFAULT_LOOP = False
LOOP_STEPS = 2
LOOP_CONFIG_KEY = "qwen4_loop"          # the run config's path of the Loop file when Loop is on (absent = off)
LOOP_WORDS = "Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking."      # the one sentence of the Loop info popover in the app
#: the Loop file's format is strata_dual_coda_loop_v1 with bypass_effort_off = true: when Effort is Off the engine bypasses the loop, so the option has no effect there (Q4-LOOP sends the flags)
LOOP_BYPASS_EFFORT_OFF = True
LOOP_HELP = LOOP_WORDS
#: THE Loop table: is Loop (2 steps) supported for a SOURCE of the model on a BACKEND of the engine?  ONE table, every use reads it (loop_ready): setup, `strata launch`, the catalog row, serve, the app
#: (which mirrors it once in app/host/server/qwen4.mjs and once in app/host/src/lib/qwen4.ts; the host test parses this dict and pins the three together).  False = "coming": Loop is shown disabled
#: ("Loop (2 steps) - coming soon"), `--loop on` warns once and behaves as off (no qwen4_loop key, no --loop-adapter / --loop-passes / --loop-coda / --loop-direct-t1 arguments, no Loop file download).
#: Sources: "strata" = the Compact / Balanced / Ultra .strata builds on the standalone strata-q4-lite host; "gguf" = UD-Q4_K_XL on the qwen4exp engine.  Loop runs ONLY on the qwen4exp engine, so
#: ("gguf", "cuda") is True (Q4-LOOP is merged: the CUDA Loop of the qwen4exp engine) and so is ("gguf", "metal") (the Metal Loop, #7776 and the dual-coda file); ("strata", "cuda") is True since
#: Q4-LOOP's strata-q4-lite --serve Loop (INFO loop=1 loop_passes=2, INT #48: an engine older than that rejects the per-request loop_passes key, so the server sends it only when the INFO says so).
# ("strata", "hip"): runtime evidence is the R9700 (RDNA4) only; RDNA2 / RDNA3 / gfx1151 are compile-checked (Q4-HIP, rx6000 / rx7900 / halo / rx9070 builds of strata-q4-lite with q4_loop.cu), see INT-0226.md.
# ("gguf", "hip"): the main `strata` engine's HIP q4_lite build compiles the Loop in (STRATA_WITH_LOOP in cmake/strata_geometry.cmake: q4_lite + STRATA_ENABLE_HIP; the loop adapter's kernels and the
# q4lite loop sources go through the hip_compat shim as HIP), and the GGUF build runs on the main engine there.  Run-time token parity against the CUDA build per card family is the open check: record it
# (docs/COMMUNITY_BENCHMARKS.md) before calling a family measured.
LOOP_READY = {("strata", "cuda"): True, ("strata", "hip"): True, ("strata", "metal"): True,
              ("gguf", "cuda"): True, ("gguf", "hip"): True, ("gguf", "metal"): True}
#: Loop for a .strata tier on the MAIN route, by backend, where it differs from the GGUF build's row (a main-route tier runs the same `strata` with --loop-adapter, so it reads ("gguf", backend) otherwise).
MAIN_TIER_LOOP_READY = {"hip": True}
LOOP_MTP_NOTE = "The draft layer is off while Loop (2 steps) is on."
LOOP_ONE_REQUEST_NOTE = "Loop (2 steps) runs one request at a time."
LOOP_COMING_NOTE = "Loop (2 steps) is coming: its engine support is not in this release yet, so it stays off."
LOOP_COMING_LABEL = "Loop (2 steps) - coming soon"
_BACKEND_WORDS = {"cuda": "an NVIDIA card", "hip": "an AMD card", "metal": "a Mac", "sycl": "an Intel Arc card"}


def loop_source(build) -> str:
    """The Loop table's source of a build: "gguf" for UD-Q4_K_XL, "strata" for every other build."""
    return "gguf" if build in GGUF_QUANTS else "strata"


def loop_ready(build, backend=None, *, env: dict | None = None, components=None) -> bool:
    """Does the engine support Loop for this build on this backend (LOOP_READY)?  An unknown build or backend is False; no backend means "cuda"."""
    if build not in ALL_BUILDS and build not in GGUF_QUANTS:
        return False
    be = str(backend or "cuda").lower()
    if uses_main_converter(build, be, env=env, components=components):
        if be in MAIN_TIER_LOOP_READY:
            return bool(MAIN_TIER_LOOP_READY[be])
        return bool(LOOP_READY.get(("gguf", be), False))
    if sycl_tier(build, backend):
        return bool(STRATA_SYCL_READY["loop"])
    return bool(LOOP_READY.get((loop_source(build), be), False))


def loop_coming_note(build=None, backend=None) -> str:
    """The line for `--loop on` that does not count yet: LOOP_COMING_NOTE, naming the model and the card when they are known."""
    if build in ALL_BUILDS and str(backend or "").lower() in _BACKEND_WORDS:
        return f"Loop (2 steps) is coming: its engine support is not in this release yet for {build} on {_BACKEND_WORDS[str(backend).lower()]}, so it stays off."
    return LOOP_COMING_NOTE


def loop_coda(build) -> str:
    """The `--loop-coda` of a build: "compact" ONLY for the Compact .strata build; "universal" for Balanced, Ultra and the GGUF build (UD-Q4_K_XL), and for anything unknown (the default)."""
    return "compact" if str(build or "") == "Compact" else "universal"


def loop_engine_args(path, build=None, backend=None, *, env: dict | None = None, components=None) -> list[str]:
    """The engine's arguments with Loop ON (Q4-LOOP's real flags): `--loop-adapter <Loop file> --loop-passes 2 --loop-coda universal|compact`.  NEVER `--loop-direct-t1`: no engine takes it (the `strata`
    engine exits 2 on it, the standalone host skips it); it is the Python server's own option, which serve/qwen4_kind.loop_direct_default turns on from the config's Loop key (the server then sends
    loop_passes=1 for requests with thinking disabled; the Loop file has bypass_effort_off = true).  Loop OFF passes nothing at all.  The engine clamps the lookup window itself."""
    if not path:
        return []
    be = str(backend or "").strip().lower()
    if loop_source(build) == "strata" and be != "metal" and not uses_main_converter(build, be or "cuda", env=env, components=components):   # a .strata tier on a Mac or main `strata` runs qwen4exp: the GGUF spelling below, with the tier's coda (compact only for Compact)
        # the standalone strata-q4-lite engine (cuda / hip): the SAME names as the GGUF engine (--loop-adapter F --loop-passes 2); never --loop-coda (auto: compact on the
        return [ENGINE_FILE_FLAGS["loop"], str(path), ENGINE_LOOP_STEPS_FLAG, str(LOOP_STEPS)]      # Compact tier, universal otherwise: the engine decides)
    return [ENGINE_FILE_FLAGS["loop"], str(path), ENGINE_LOOP_STEPS_FLAG, str(LOOP_STEPS), ENGINE_LOOP_CODA_FLAG, loop_coda(build)]


# ---- parallel requests on the .strata builds (strata-q4-lite --parallel N; Q4-CORE's continuous batching, branch f-0226-q4-par): READY-TO-FILL, nothing is passed until the engine head is merged ----
#: The Parallel choice of the .strata builds on the standalone host (NVIDIA and AMD; a Mac's .strata tier and the GGUF build run on the `strata` program and keep one request at a time).  `--parallel N` (aliases
#: --batch / --slots) is in the host's flag table but written ONLY when STRATA_BUILD_FLAG_READY["parallel"] says the engine takes it (flip it to True when INT merges Q4-CORE's head; the engine says what it runs
#: in its INFO line, batch_slots=K with K <= N).  The engine facts: MTP is used only while ONE slot is active; Loop on = ONE slot (this table forces 1).
#: 0.2.27: the engine takes it (Q4-CORE, f-0227-q4-batch merged).  The menu goes to 64 (measured: Compact 64 slots 600 tok/s aggregate on 24 GB and 48 GB); the DEFAULT is capped at 16 (a speed choice: above it
#: a reply gets under 12 tok/s); a person may ask for more, and the start says "replies get slower" (and "experts move to RAM" when the experts and the slots no longer fit the card).
PARALLEL_CHOICES = (1, 2, 4, 8, 16, 32, 64)
PARALLEL_MAX = 64
PARALLEL_DEFAULT_CAP = 16
#: THE default number of requests (Q4-CORE's measured rule, A6000, int8 K/V): N0 = clamp(1 + floor((V - W - 0.625) / S(C)), 1, 16) with V = the card's free GiB after the trunk (`parallel_free_gib`), W = the GiB of the
#: tier's experts, 0.625 = the engine's 640 MiB floor, S(C) = 0.105 + max(0.078, 0.0107 * C) GiB a slot for a planned context of C thousand tokens (mixers' state 108 MiB, K/V 11 MiB a 1K tokens, a 2 MiB chunk a pool
#: mapped from the start).  Balanced 24 GB: 9 at 8K, 4 at 32K; Compact 24 GB: 16; Compact 12 GB: 1-3; Ultra 24 GB: 1 (it spills even at one slot); every 48 GB card: 16.
PARALLEL_EXPERT_GIB = {"Compact": 8.0, "Balanced": 18.2, "Ultra": 23.3}
PARALLEL_ENGINE_FLOOR_GIB = 0.625
PARALLEL_SLOT_BASE_GIB = 0.105
PARALLEL_SLOT_MIN_KV_GIB = 0.078
PARALLEL_SLOT_KV_GIB_PER_K = 0.0107
#: The card's free GiB after the trunk as the engine prints it ("card free before"): measured 9.0 on a 12 GB, 20.5 on a 24 GB, 43.6 on a 48 GB card; in between by straight line, above 48 GB at 0.96 a GB, below 12 GB 3 GB under the card.
PARALLEL_FREE_BY_CARD = ((12.0, 9.0), (24.0, 20.5), (48.0, 43.6))
PARALLEL_FLAGS = ("--parallel", "--batch", "--slots")      # the engine's spellings (the Python server's arguments scan knows the same three)


#: ENGINE FEATURES BY INSTALLED VERSION (0.2.28 ships with the released engines; the flags below are new in the engine head and the released strata-q4-lite "rejects any flag it does not know with exit 2").
#: A feature is on when the table above says so (a development engine) OR the newest installed q4_lite component is this version or newer; an engine that cannot be read counts as the released one.
#: When the feed delivers 0.1.75 engines the features switch on by themselves, with no Control update.
#: THE version of the first Mac engine whose host gate takes the kquants' Q2_K / Q3_K experts (the 0.2.32 Metal engine, quants-0232 c54d8792fb; the engine-component.json version).  An installed older Mac
#: engine refuses their files at load ("layer 0's experts are Q2_K/IQ4_XS (ggml types 10/23), which this engine has no GPU kernels for"), so a Mac with one is not offered them; no engine installed =
#: offered (the install brings the current one).  None would hide them on every Mac.
METAL_KQ_ENGINE = "0.1.81"
ENGINE_FEATURE_MIN = {"parallel": "0.1.75", "ram_reserve": "0.1.75", "context_1m": "0.1.75", "vision": "0.1.75", "metal_q5_q8": "0.1.74.1", "gsq_rco": "0.1.76", "exact_defaults": "0.1.76",
                      "gsq_kq": "0.1.81", "metal_kquants": METAL_KQ_ENGINE, "rtx30_exact": "0.1.83", "hip_linux_kv_grow": "0.1.84", "metal_kqp": "0.1.84", "kqp_default": "0.1.84", "kqp_r9700": "0.1.84"}
#: metal_kqp: the Mac engine of 0.2.34 (components 0.1.84) is the first with STRATA_KQP_METAL (joint multi-slot prefill, the wide verify / batch window of a W>=16 build); the Control turns it on by default only with that engine AND a package
#: whose BUILD.json / manifest says "verify_max_t" >= KQP_METAL_MIN_WINDOW (kqp_metal_engine_ready).
#: kqp_default / kqp_r9700: the engine of 0.2.34 (components 0.1.84) is the first with the KQP switches (int-0234).  The X2 packages are 0.1.84 too, so the version alone does not turn them on: serve/kqp_default.py also needs the
#: package's BUILD.json "verify_max_t" (128 for NVIDIA and Intel B70; R9700: 64 or no key = the rx9070 package's own W=64, then this version decides).  A newer X4 version number only moves this line.
#: nv_fast: the per-tier NVIDIA speed defaults (NV_FAST_DEFAULTS) were measured on the engine of 0.2.34 (components 0.1.84); an older engine keeps the released behaviour.
#: (its own statement, so a branch that adds another key to the table above merges without touching this line)
ENGINE_FEATURE_MIN["nv_fast"] = "0.1.84"
#: hip_linux_kv_grow: the engine of 0.2.34 (components 0.1.84) is the first with the Linux HIP elastic K/V grow order; the Control adds --kv-grow on the Linux hip main route (hip_linux_main_kv_grow) only from here on.
#: rtx30_exact: the engine of 0.2.33 (components 0.1.83) is the first one with the RTX 30 (sm_86) switches (STRATA_RTX30_Q4_EXACT); an older engine ignores the name, so the Control adds it only from here on.
#: gsq_kq: the kquants (KQ_BUILDS) run on the engine of 0.2.32 (components 0.1.81) or newer: its Q2_K / Q3_K / Q2_0 expert pairs on CUDA, HIP and SYCL are the ones the kquants were tested with (an older engine is not offered them).
#: metal_kquants: METAL_KQ_ENGINE (the kquants rows list "metal"; kq_backends drops it on a Mac whose installed engine is older).
#: parallel / ram_reserve / context_1m / vision are the CUDA and HIP engines' (strata-q4-lite, 0.1.75 and newer; a 0.1.74.1 HIP engine is the released engine plus one fix and has none of them; `vision` = the
#: picture reader of a .strata tier, `--vision Vision.strata`: the released engines exit 2 on it).  metal_q5_q8 is the Mac
#: package's: 0.1.74.1 = the released 0.1.74 Metal engine + the hyper-connection kernel fix (UD-Q8_K_XL is NaN without it) + the 40-block streaming / arena plan fix (a UD quant that streams on a Mac stops
#: with "metal stream: blk.40. has no routed experts" without it).  The version is the component manifest's (engine-component.json), never the binary's --version text, and compares part by part: 0.1.74.1 > 0.1.74, < 0.1.75.
#: A Mac with the released engine under METAL_STREAM_FREE_GB of RAM beyond a quant's files is not offered that quant (it would stream): see metal_ud_hidden.
#:
#: CAPABILITY FLAGS (not versions): a feature only a specific engine port can serve is declared by the engine itself, in the "features" of its engine-component.json (a list of words, or a {word: 1} object).
#: sycl_tiers = "strata_tiers": the word of the SYCL `strata-q4-lite` port (L32-SYCL) that served the Intel Arc .strata tiers until 0.2.31.  RETIRED as an offer rule (owner, 2026-12-14: one engine): the Intel tiers run on
#: `strata` now, so no word decides whether Intel lists them (package_has_program).  The word stays in the table so an older package that still declares it is read without a surprise; no new package writes it.
#: main_pictures = "strata_vision": the SYCL q4_lite package holds the CPU picture reader `strata-vision`, so the main `strata` route reads pictures there (MAIN_ROUTE_PICTURES_NEEDS_FLAG).  package_engine.py
#: writes it into a q4_lite sycl package that carries the reader; the SYCL packages before it (0.1.79, 0.1.80) declare no such word: their tier runs on the main `strata` with pictures off.
ENGINE_CAPABILITY_FLAGS = {"sycl_tiers": "strata_tiers", "strata_on_main": "strata_on_main", "q4s_tier": "strata_q4s_tier", "spec_long_ctx": "strata_spec_long_ctx", "main_pictures": "strata_vision"}


#: WHAT THE ENGINE OF THIS CONTROL DECLARES, for a decision taken BEFORE that engine is on the disk (a fresh install: the Pictures screen, the model list, the route preview; the install itself installs the engine first and then
#: reads the real manifest).  package_engine.py writes `strata_on_main` into every q4_lite package of this generation (cuda / hip / sycl); `strata_tiers` is the SYCL port's own word (only a port that serves) and is NEVER assumed.
#: Used only while no q4_lite engine is installed; an installed engine always speaks for itself.
PLANNED_ENGINE_FEATURES = ("strata_on_main",)
#: ... per backend, what THIS release's packages declare (package_engine.py writes strata_on_main into every q4_lite package of cuda / hip / sycl; no new SYCL package carries the q4-lite port, so strata_tiers is not planned).
#: Used when no feed is kept.
PLANNED_FEATURES_BY_BACKEND = {"cuda": ("strata_on_main", "strata_q4s_tier", "strata_spec_long_ctx"), "hip": ("strata_on_main",), "sycl": ("strata_on_main", "strata_vision")}
#: the first q4_lite engine version that declares strata_on_main (the Control that has the route default ships engines of this generation); an older feed entry that carries no `features` is judged by it
PLANNED_MAIN_ENGINE_MIN = "0.1.79"


def _port_fits_this_pc() -> bool:
    """Would the 0.1.79 SYCL port (built for bmg-g31) be offered to this PC by the feed's own rule?  False when the card is known not to fit; True when it fits or cannot be told apart (no card list)."""
    try:
        from strata_control import feed as feedmod, updater
        hw = updater.detect_hardware()
        if hw.get("backend") != "sycl":
            return True
        pkg = feedmod.EnginePackage(version="0.1.79", platform=str(hw.get("platform") or ""), backend="sycl", variant="port", archs=("bmg-g31",), min_driver={}, min_runtime=None, build_id="generation",
                                    url="", format="tar.gz", size=1, sha256="0" * 64, manifest_sha256="0" * 64, installed_bytes=1, shape="q4_lite")
        return not feedmod.engine_fit_reasons(pkg, hw)
    except Exception:                                        # noqa: BLE001 - not judged: fits
        return True


def planned_features(components=None, backend=None) -> set:
    """The capability words of the q4_lite engine this PC is about to install: the `features` of the entry the last verified feed (kept locally) offers for this PC; an entry that carries none (an older feed): the SYCL
    `port` variant is the serving port (strata_tiers + strata_on_main), another entry of PLANNED_MAIN_ENGINE_MIN or newer declares strata_on_main; an older entry declares nothing.  No kept feed: PLANNED_ENGINE_FEATURES (the
    engine of this Control's generation).  A kept feed with no engine for this PC: nothing (so an Intel card the feed has no tier package for lists none).  Never raises."""
    try:
        from strata_control import shape_engine
        pkg = shape_engine.planned_package(SHAPE, components)
        if pkg is None:
            from strata_control import feed_models
            if feed_models.cached_feed(components) is not None:
                return set()
            words = set(PLANNED_FEATURES_BY_BACKEND.get(str(backend or "").lower(), PLANNED_ENGINE_FEATURES))
            if "strata_tiers" in words and not _port_fits_this_pc():
                words.discard("strata_tiers")
            return words
        if pkg.features is not None:
            return set(pkg.features)
        if pkg.backend == "sycl" and str(pkg.variant or "").lower() == "port":
            return {"strata_tiers", "strata_on_main"}
        from strata_control import engine_component as ec
        return {"strata_on_main"} if ec._version_key(str(pkg.version)) >= ec._version_key(PLANNED_MAIN_ENGINE_MIN) else set()
    except Exception:                                        # noqa: BLE001
        return set(PLANNED_FEATURES_BY_BACKEND.get(str(backend or "").lower(), PLANNED_ENGINE_FEATURES))


def engine_declares_for(flag: str, components=None, backend=None, *, exe=None) -> bool:
    """engine_declares for a decision about ONE backend: the installed engine's manifest when there is one, else what the engine this PC is about to install declares on that backend (planned_features)."""
    try:
        from strata_control import shape_engine
        if exe is not None:
            return engine_declares(flag, components, exe=exe)
        if shape_engine.installed(SHAPE, components):
            return engine_declares(flag, components, backend=backend)
        return flag in planned_features(components, backend)
    except Exception:                                        # noqa: BLE001
        return False


def _features_declares(features, flag: str) -> bool:
    if isinstance(features, dict):
        return str(features.get(flag)) not in ("", "0", "None", "False", "false")
    return flag in [str(x) for x in features or []]


def _manifest_for_exe(exe, have):
    """Find the raw manifest dict for a concrete engine executable path, matching installed packages or its sibling engine-component.json."""
    if not exe or str(exe).startswith("component:"):
        return None
    try:
        exe_parent = os.path.normcase(os.path.abspath(str(Path(str(exe)).parent)))
    except Exception:                                        # noqa: BLE001
        return None
    for item in have:
        root = getattr(item, "root", None)
        if root is not None:
            try:
                if os.path.normcase(os.path.abspath(str(root))) == exe_parent:
                    return getattr(item, "raw", None) or {}
            except Exception:                                # noqa: BLE001
                pass
    manifest = Path(str(exe)).parent / "engine-component.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:                                    # noqa: BLE001
            pass
    return None


def _active_installed(have, components=None):
    """The pinned q4_lite package when one is pinned and installed, else the newest installed package (have[-1])."""
    try:
        from strata_control import engine_component as ec, shape_engine
        pinned = ec.pinned_folder(shape_engine.root(SHAPE, components))
        if pinned:
            for item in have:
                root = getattr(item, "root", None)
                if root is not None and Path(root).name == pinned:
                    return item
    except Exception:                                        # noqa: BLE001
        pass
    return have[-1]


def engine_declares(flag: str, components=None, backend=None, *, exe=None) -> bool:
    """Does the active (resolved `exe`, pinned, or newest installed) q4_lite engine declare the capability word `flag` in its engine-component.json ("features": a list of words or a {word: 1} object)?
    With `backend`: the newest engine of THAT backend --
    a PC can hold engines for several graphics cards, and a decision about one card is the one of its own backend (a package that names no backend counts for every one).
    With NO q4_lite engine installed yet: what the engine this Control installs declares (PLANNED_ENGINE_FEATURES), so a fresh install judges pictures, the draft layer and the route like the installed one will;
    the install flow reads the real manifest as soon as the engine is in (setup.install_qwen4 installs it first).  False when the manifest has none.  Never raises."""
    try:
        from strata_control import engine_component as ec, shape_engine
        have = shape_engine.installed(SHAPE, components)
        if exe is not None:
            raw = _manifest_for_exe(exe, have)
            if raw is not None:
                return _features_declares(raw.get("features"), flag)
        if backend:
            family, _variant = ec.split_backend(backend)
            mine = [item for item in have if getattr(item, "backend", None) == family]
            have = mine or have                        # no engine of that backend (or one that names none): the newest installed, as before
        if not have:
            return flag in planned_features(components, backend)
        chosen = _active_installed(have, components)
        features = (getattr(chosen, "raw", None) or {}).get("features")
        return _features_declares(features, flag)
    except Exception:                                        # noqa: BLE001
        return False


#: APP FEATURES BY APP VERSION: the Strata app (STRATA_APP_VERSION, which the desktop shell passes to the host and through it to Control) that shows a feature right.  0.1.76 ships
#: to the 0.2.28 app without an app update (owner 12-07: "GSQ-RCO via the Terminal now, in the app with the next app release"): that app lists GSQ-RCO under its raw name, shows
#: Drafting "Off" while the draft layer runs and offers no Loop for it.  The next app shows them with no Control change.
APP_FEATURE_MIN = {"gsq_rco": "0.2.29", "gsq_rco_q2kxl": "0.2.30", "ud_q4_k_m": "0.2.31", "gsq_abl": "0.2.31", "gsq_ukis": "0.2.31", "gsq_kq": "0.2.32", "ple_choice": "0.2.32", "atomic": "0.2.37", "abiray": "0.2.37"}          # gsq_rco_q2kxl: GSQ-RCO-Q2_K_XL is in the app tables from 0.2.30; the 0.2.29 app never lists it, the Terminal does.  ud_q4_k_m: the same for UD-Q4_K_M, from 0.2.31 (the 0.2.30 app was built without it)


def app_too_old(feature: str, environ=None) -> str | None:
    """The app version Control runs for when that app is older than APP_FEATURE_MIN[feature] (an unreadable value counts as old), else None: no app (the Terminal, which never
    sets STRATA_APP_VERSION) or a new enough one."""
    env = os.environ if environ is None else environ
    given = str(env.get("STRATA_APP_VERSION") or "").strip()
    if not given:
        return None
    parts = given.split(".")
    if 2 <= len(parts) <= 4 and all(p.isdigit() for p in parts):
        from strata_control import engine_component as ec
        if ec._version_key(given) >= ec._version_key(APP_FEATURE_MIN[feature]):
            return None
    return given


def installed_engine_version(components=None) -> str | None:
    """The version of the newest installed q4_lite component (the engine a start uses), None when none is installed or it cannot be read.  Never raises."""
    try:
        from strata_control import shape_engine
        have = shape_engine.installed(SHAPE, components)
        return str(have[-1].version) if have else None
    except Exception:                                        # noqa: BLE001
        return None


def engine_has(feature: str, components=None) -> bool:
    """Is `feature` (a key of ENGINE_FEATURE_MIN) in the installed engine?  False when the version is not known: the released engines are the safe answer (an unknown flag ends a start with exit 2)."""
    try:
        from strata_control import engine_component as ec
        version = installed_engine_version(components)
        return bool(version) and ec._version_key(version) >= ec._version_key(ENGINE_FEATURE_MIN[feature])
    except Exception:                                        # noqa: BLE001
        return False


#: ---- STRATA_KQP_METAL on by default on a Mac (owner 2026-12-17; KQP-MAC, M5, W=64 build, GSQ-RCO-Q4_K_S, Control server, 251 + 128 tokens: off --parallel 8 -> on --parallel 64: C16 x1.27, C64 x1.89, C64 TTFT 18.0 -> 4.3 s;
#: ids equal off / on; footprint 26 -> 49 GB).  Qwen4 starts on the Metal engine only (the measured model); the person's own value of the name (the environment or the config's env, 0 included) always wins.
KQP_METAL_ENV = "STRATA_KQP_METAL"
KQP_METAL_MIN_WINDOW = 64            # the package's compiled verify / batch window (BUILD.json "verify_max_t", engine/metal/CMakeLists.txt STRATA_WINDOW_MAX_T); the release packages are 8
KQP_METAL_OFF_WORDS = ("", "0", "false", "off", "no")


def engine_verify_max_t(components=None) -> int:
    """The compiled verify / batch window of the newest installed q4_lite engine: "verify_max_t" in its manifest, else in the BUILD.json beside its binary.  0 when neither says (a build without the key is W=8)."""
    try:
        from strata_control import shape_engine
        have = shape_engine.installed(SHAPE, components)
        if not have:
            return 0
        newest = have[-1]
        value = (getattr(newest, "raw", None) or {}).get("verify_max_t")
        if value is None:
            value = json.loads((Path(newest.root) / "BUILD.json").read_text(encoding="utf-8-sig")).get("verify_max_t")
        return max(0, int(value))
    except Exception:                                        # noqa: BLE001 - not readable: not wide
        return 0


def kqp_metal_engine_ready(components=None) -> bool:
    """Does the installed Mac engine have STRATA_KQP_METAL's wide path: its version (ENGINE_FEATURE_MIN["metal_kqp"]) AND a window of KQP_METAL_MIN_WINDOW or more (engine_verify_max_t)?"""
    return engine_has("metal_kqp", components) and engine_verify_max_t(components) >= KQP_METAL_MIN_WINDOW


def kqp_metal_person_value(cfg=None, env: dict | None = None) -> str | None:
    """The person's own STRATA_KQP_METAL: the config's env (it overrides the process's in the engine's start), else the process environment; None when neither names it."""
    ce = (cfg or {}).get("env") if isinstance((cfg or {}).get("env"), dict) else {}
    have = os.environ if env is None else env
    value = ce.get(KQP_METAL_ENV, have.get(KQP_METAL_ENV))
    return None if value is None else str(value)


def mac_qwen4_start(cfg=None, *, platform_name: str | None = None) -> bool:
    """A Qwen4 start on the Metal engine of a Mac (the model the slot price was measured on)."""
    if (platform_name or sys.platform) != "darwin" or not isinstance(cfg, dict):
        return False
    if str(cfg.get("backend") or "").strip().lower() != "metal":
        return False
    ref = cfg.get("exe")
    return cfg.get("arch") == ARCH or (isinstance(ref, str) and ref.startswith(f"component:{COMPONENT}"))


def kqp_metal_state(cfg=None, *, env: dict | None = None, components=None, platform_name: str | None = None) -> str:
    """"off" (not a Qwen4 Mac start, or the person said 0), "person" (the person said 1: their value is passed as it is), "default" (unset, and the engine has the feature AND a wide window: the Control sets it), "unset" (nothing sets it)."""
    if not mac_qwen4_start(cfg, platform_name=platform_name):
        return "off"
    value = kqp_metal_person_value(cfg, env)
    if value is not None:
        return "off" if value.strip().lower() in KQP_METAL_OFF_WORDS else "person"
    return "default" if kqp_metal_engine_ready(components) else "unset"


def kqp_metal_default_env(cfg=None, *, env: dict | None = None, components=None, platform_name: str | None = None) -> dict[str, str]:
    """{STRATA_KQP_METAL: "1"} for a Qwen4 Mac start whose engine has it and a wide window, the person naming nothing; {} otherwise.  Never raises."""
    try:
        return {KQP_METAL_ENV: "1"} if kqp_metal_state(cfg, env=env, components=components, platform_name=platform_name) == "default" else {}
    except Exception:                                        # noqa: BLE001
        return {}


def mac_model_gb(cfg=None, args=None) -> float | None:
    """The installed size (GB) of what a Qwen4 Mac start keeps in memory: the model file its arguments name (the GGUF's trunk view or the converted tier), else the build's pinned size, plus the draft layer when --mtp is on; None when the build is not known."""
    a = [str(x) for x in (args if args is not None else (cfg or {}).get("args") or [])]
    build = build_of_config(cfg, a)
    n = None
    if build in BUILDS:
        n = mac_build_bytes(build)                           # a .strata tier on a Mac: `--native <Tier>.gguf` is only the converted dense half (a few GB); its experts are mapped from the .strata: the pinned size counts both (QA-MAC 2026-12-17: the file size priced Compact at 5 GB, 4 slots at 36 GB)
    else:
        path = model_arg(a)
        try:
            if path and Path(path).is_file():
                n = Path(path).stat().st_size                # a GGUF quant: the file (its trunk view) is what the engine maps
        except OSError:
            n = None
        if n is None:
            n = mac_build_bytes(build)
    if not n:
        return None
    return n / 1e9 + (qwen4_fit.MTP_BYTES / 1e9 if "--mtp" in a else 0.0)


def mac_build_bytes(build) -> int | None:
    """The bytes a build keeps in a Mac's memory (the pinned sizes): a .strata tier = its experts + the converted dense GGUF (metal_pool_gib without its K/V and work memory), a GGUF quant = its trunk view; None for an unknown build."""
    if build in BUILDS:
        return qwen4_fit.BUILD_BYTES[build] - qwen4_fit.STRATA_TRUNK_BYTES + qwen4_fit.METAL_DENSE_BYTES[build]
    if build in GGUF_QUANTS:
        return GGUF_QUANTS[build].get("trunk_view") or GGUF_QUANTS[build]["shard1"][1]
    return None


def metal_parallel_offered(build=None, *, env: dict | None = None, components=None) -> bool:
    """Is the Parallel choice offered for this build on a Mac?  The same gate as the Control's default (kqp_metal_engine_ready: engine 0.1.84 or newer AND verify_max_t >= 64), the person's STRATA_KQP_METAL=0 (the environment) turns it off."""
    if build not in ALL_BUILDS:
        return False
    value = kqp_metal_person_value(None, env)
    if value is not None and value.strip().lower() in KQP_METAL_OFF_WORDS:
        return False
    return kqp_metal_engine_ready(components)


def metal_parallel_cap(build, ram_gb, ctx=None, kv=None) -> int:
    """The requests a Mac holds with this build at this context (qwen4_fit.mac_slots_max, 1 to 64); 1 when the memory or the build is not known."""
    return qwen4_fit.mac_slots_max(ram_gb, (mac_build_bytes(build) or 0) / 1e9, ctx, kv or KV_DEFAULT["gguf"]) or 1


def metal_parallel_choices(build, ram_gb, ctx=None, kv=None) -> list[int]:
    """The Parallel menu of a Mac: PARALLEL_CHOICES up to what its memory holds (metal_parallel_cap); [1] when that is one."""
    cap = metal_parallel_cap(build, ram_gb, ctx, kv)
    return [c for c in PARALLEL_CHOICES if c <= cap] or [1]


def mac_slots_max(cfg=None, args=None, *, ram_gb: float | None = None) -> int | None:
    """The batch slots this Mac holds (qwen4_fit.mac_slots_max: 1 to 64, None when the memory or the model is not known), from its memory (mac_fit.mac_info) and this start's model, context and K/V format."""
    a = [str(x) for x in (args if args is not None else (cfg or {}).get("args") or [])]
    if ram_gb is None:
        try:
            from strata_control import mac_fit
            ram_gb = mac_fit.mac_info().get("ram_gb")
        except Exception:                                    # noqa: BLE001
            ram_gb = None
    ctx = int(a[a.index("--max-context") + 1]) if "--max-context" in a and a.index("--max-context") + 1 < len(a) and a[a.index("--max-context") + 1].isdigit() else None
    kv = a[a.index("--kv") + 1] if "--kv" in a and a.index("--kv") + 1 < len(a) else KV_DEFAULT["gguf"]
    return qwen4_fit.mac_slots_max(ram_gb, mac_model_gb(cfg, a), ctx, kv)


#: Strix Halo (HIP `gfx1151` integrated) switch: ON by default when unset/empty (matching engine/include/strata/core/halo_q4.hpp).
HALO_Q4_ENV = "STRATA_HALO_Q4"
STRIX_HALO_ARCH = "gfx1151"
CALIBRATED_PROFILE_FILE = Path(__file__).resolve().parents[1] / "data" / "qwen4_strp_ranks.bin"


def halo_env_truthy(value) -> bool:
    """The engine's explicit-value rule (include/strata/core/halo_env.hpp): empty, 0, false, off and no (any case) are off, anything else is on."""
    return value is not None and str(value).strip().lower() not in ("", "0", "false", "off", "no")


def halo_q4_env_on(env: dict | None = None) -> bool:
    """Is the Strix Halo Qwen4 switch (`STRATA_HALO_Q4`) enabled?
    X3: aligns with engine/include/strata/core/halo_q4.hpp (`halo_q4_requested`): unset/empty defaults to ON on matched
    Strix Halo; explicit 0/false/off/no disables it."""
    val = (os.environ if env is None else env).get(HALO_Q4_ENV)
    if val is None or str(val).strip() == "":
        return True
    return halo_env_truthy(val)


def _hip_archs_detected(archs=None) -> list[str]:
    """HIP GPU architectures visible on this PC (normalized to base `gfxNNNN`). Never raises."""
    if archs is not None:
        return [str(a).strip().lower().split(":", 1)[0] for a in archs if str(a).strip()]
    try:
        from strata_control import engine_component as ec
        found = ec.hip_archs_present()
        if not found and os.name != "nt":
            found = ec.hip_archs_from_pci()
        return [str(a).strip().lower().split(":", 1)[0] for a in (found or []) if str(a).strip()]
    except Exception:                                        # noqa: BLE001 - unreadable hardware: never claim Strix Halo
        return []


def is_strix_halo(backend=None, *, env: dict | None = None, archs=None) -> bool:
    """True only when the target is a HIP AMD Strix Halo (`gfx1151` integrated) with no non-Strix-Halo GPU mixed in."""
    if backend is not None:
        if str(backend).strip().lower() != "hip":
            return False
    elif archs is None:
        try:
            from strata_control import engine_component as ec
            if ec.detect_backend(env)[0] != "hip":
                return False
        except Exception:                                    # noqa: BLE001
            return False
    detected = _hip_archs_detected(archs)
    return bool(detected) and all(a == STRIX_HALO_ARCH for a in detected) and _strix_halo_cards_ok()



#: EXACT BY DEFAULT for the .strata builds (owner, 2026-12-07): the Control sets the engine's EXACT switches in the engine's environment (serve/qwen4_kind.with_exact_default_env) on the two cards where
#: they were measured against the released engine: a matched Strix Halo (Radeon 8060S) and a discrete RDNA3 gfx1100 (RX 7900 XT / XTX; RX 7900 GRE 16 GB mp=40 is excluded by rdna23_match_props, #10593).  EXACT = the same greedy answers and golden top-1 / KL
#: inside the band as the switch off (see STRATA_HALO_Q4_EXACT / STRATA_RDNA23_EXACT in docs/SETTINGS.md); the engine itself stays opt-in for a bare command line.
HALO_EXACT_ENV = {"STRATA_HALO_Q4": "1", "STRATA_HALO_Q4_EXACT": "1"}
RDNA23_EXACT_ENV = {"STRATA_RDNA23": "1", "STRATA_RDNA23_EXACT": "1"}
XTX_Q4_ENV = {"STRATA_XTX_Q4": "1"}
RDNA3_EXACT_ARCH = "gfx1100"
RDNA2_GGUF_EXACT_ARCHS = ("gfx1030", "gfx1031")  # X5: RX 6700-6950 XT (Navi 21/22); now safely decoupled from R4 in C++


def _is_rx7900_xtx_card() -> bool:
    """True when the detected HIP gfx1100 card is specifically an RX 7900 XTX (96 CUs / 48 WGPs / >=22 GiB)."""
    try:
        from strata_control import engine_component as ec
        if _on_windows():
            adapters = [a for a in ec.windows_display_adapters() if a.get("vendor") == "1002"]
            for a in adapters:
                name = str(a.get("name") or "").lower()
                if "7900 xtx" in name:
                    return True
            return False
        cards = ec.hip_cards_present()
        if not cards:
            return False
        for c in cards:
            if str(c.get("arch") or "").lower().split(":", 1)[0] != RDNA3_EXACT_ARCH:
                continue
            name = str(c.get("name") or "").lower()
            cus = int(c.get("cus") or 0)
            vram = float(c.get("vram_gb") or 0.0)
            if "7900 xtx" in name or (cus in (48, 96) and vram >= 22.0):
                return True
        return False
    except Exception:  # noqa: BLE001
        return False


def exact_default_env(backend=None, *, env: dict | None = None, archs=None, components=None, is_gguf: bool = False) -> dict[str, str]:
    """The engine environment a Qwen4 build gets by default on HIP (engine >= ENGINE_FEATURE_MIN["exact_defaults"]):
    - Matched Strix Halo (`gfx1151`): `{STRATA_HALO_Q4: "1", STRATA_HALO_Q4_EXACT: "1"}`
    - RX 7900 XTX (`gfx1100`) on GGUF (X5): `{STRATA_XTX_Q4: "1"}`
    - RX 7900 XT (`gfx1100`, excluding RX 7900 GRE #10593): `{STRATA_RDNA23: "1", STRATA_RDNA23_EXACT: "1"}`
    - RDNA2 (`gfx1030`/`gfx1031`, RX 6700-6950 XT) on GGUF (X5): `{STRATA_RDNA23: "1", STRATA_RDNA23_EXACT: "1"}`
    User-provided keys in `env` (`=0` included) always win. Never raises."""
    try:
        if str(backend or "").strip().lower() != "hip" or not engine_has("exact_defaults", components):
            return {}
        have = os.environ if env is None else env
        detected = _hip_archs_detected(archs)
        if not detected:
            return {}
        if all(a == STRIX_HALO_ARCH for a in detected):
            # F4: Strix Halo GGUFs run in the engine's fast default mode (fast K-build prompt kernels, int8 Q4_K_S,
            # fast router, +1.67 GiB memory); only `.strata` tiers request HALO_EXACT_ENV.
            if is_gguf:
                return {}
            return {} if any(k in have for k in HALO_EXACT_ENV) or not _strix_halo_cards_ok() else dict(HALO_EXACT_ENV)
        rdna_names = (*RDNA23_EXACT_ENV, *XTX_Q4_ENV)
        if all(a == RDNA3_EXACT_ARCH for a in detected):
            if any(k in have for k in rdna_names) or not _rdna3_exact_cards_ok():
                return {}
            if is_gguf and _is_rx7900_xtx_card():
                return dict(XTX_Q4_ENV)
            return dict(RDNA23_EXACT_ENV)
        if is_gguf and all(a in RDNA2_GGUF_EXACT_ARCHS for a in detected):
            return {} if any(k in have for k in rdna_names) else dict(RDNA23_EXACT_ENV)
        return {}
    except Exception:                                        # noqa: BLE001
        return {}


#: EXACT BY DEFAULT on the RTX 30 cards that hold the model (owner, 2026-12-16: "on for RTX 30 cards with 20 GB+"): the Control sets STRATA_RTX30_Q4_EXACT=1 (the engine's bit-exact kernels, no lossy part: never
#: STRATA_RTX30_Q4 / STRATA_RTX30_Q4_PF_EXP) when the ONE card of the start is a discrete Ampere GA10x (compute capability 8.6: RTX 3090 / 3090 Ti, RTX A5000 / A6000) with at least 20 GiB.  Measured on a 3090: the same kernels,
#: the same greedy answers at an equal expert set, decode +4..+5% on the resident kquant; a 12 GB RTX 3060 loses prefill with it, so smaller cards get nothing.  A name of the pair in the environment (the person's shell
#: or the config's env, STRATA_RTX30_Q4_EXACT=0 included) leaves it alone.  Needs an engine of ENGINE_FEATURE_MIN["rtx30_exact"] or newer.
RTX30_EXACT_ENV = {"STRATA_RTX30_Q4_EXACT": "1"}
RTX30_EXACT_NAMES = ("STRATA_RTX30_Q4", "STRATA_RTX30_Q4_EXACT")
RTX30_EXACT_ARCH = "sm_86"
RTX30_EXACT_MIN_MIB = 20 * 1024


def rtx30_exact_card(cfg=None, *, cards=None) -> dict | None:
    """The ONE NVIDIA card a start of this run config uses, when it is a discrete sm_86 card of at least RTX30_EXACT_MIN_MIB: {"index", "name", "mib"}; None for anything else: another architecture (sm_89 RTX 40,
    sm_80 / sm_87 / sm_120 ...), a smaller card, several cards (a split is not measured), no card named while the PC has several (the engine's own default card is not known here), a card nvidia-smi cannot read.
    cards: [{"arch": "sm_86", "mib": 24576, "name": "..."}] in nvidia-smi order (tests); None reads nvidia-smi.  Never raises."""
    try:
        from strata_control import engine_component as ec
        present = ec.cuda_cards_present() if cards is None else list(cards)
        if not present:
            return None
        named = ec.cuda_devices_of_config(cfg) if isinstance(cfg, dict) else None
        if named:
            if len(named) != 1 or not (0 <= named[0] < len(present)):
                return None
            index = named[0]
        elif len(present) == 1:
            index = 0
        else:
            return None
        card = present[index]
        if str(card.get("arch") or "") != RTX30_EXACT_ARCH or int(card.get("mib") or 0) < RTX30_EXACT_MIN_MIB:
            return None
        return {"index": index, "name": str(card.get("name") or ""), "mib": int(card["mib"])}
    except Exception:                                        # noqa: BLE001
        return None


def rtx30_exact_default_env(cfg=None, *, env: dict | None = None, components=None, cards=None) -> dict[str, str]:
    """{STRATA_RTX30_Q4_EXACT: "1"} for a Qwen4 start on one discrete sm_86 card of 20 GiB or more (rtx30_exact_card) with an engine that has it (ENGINE_FEATURE_MIN["rtx30_exact"]), {} everywhere else.
    env is the environment the start already has (the process's and the config's): STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT in it, whatever its value (=0 included), is the person's choice and nothing is added.  Never raises."""
    try:
        if str((cfg or {}).get("backend") or "cuda").strip().lower() != "cuda" or not engine_has("rtx30_exact", components):
            return {}
        have = os.environ if env is None else env
        if any(k in have for k in RTX30_EXACT_NAMES):
            return {}
        return dict(RTX30_EXACT_ENV) if rtx30_exact_card(cfg, cards=cards) else {}
    except Exception:                                        # noqa: BLE001
        return {}


#: FASTER BY DEFAULT where measured (owner, 2026-12-17: "an optimization that is faster with quality within noise and stable goes ON by default"; and only where it helps: per tier, not per card).
#: One row per (switch, card architecture, builds it was measured on).  The Control sets the switch in the engine's environment for a Qwen4 start of one of those builds on ONE NVIDIA card of that architecture;
#: every other build, card, split or backend gets nothing, and a name of NV_FAST_NAMES in the environment (the person's shell or the config's env, =0 included) leaves the start alone.
#:   STRATA_SM120_PERF / sm_120 / Compact: lane FASTSET, RTX 5080, rc-0234 engine 0.1.84, 3 interleaved rounds: prompt 4K +1.7 %, writing +0.2..+6.3 %; 36-probe golden vs BF16 top-1 0.94549 / KL 0.074973
#:     against 0.94462 / 0.075058 and 0.94444 / 0.074653 for the default run twice (inside the band).  Only on the engine's measured desktop SKUs (strata/core/nv8211.hpp sm120_sku: RTX PRO 6000 / 5090 / 5080):
#:     on any other 12.0 card (5070, 5070 Ti, 5060, laptops) the engine ignores STRATA_SM120_PERF=1 anyway, so the Control does not set it there and their start environment stays exactly as before.
#: Row: (switch, architecture, builds, card name words: the card's nvidia-smi name must hold one of them and no "Laptop" / "Mobile"; () = any card of the architecture)
NV_FAST_DEFAULTS = (
    ("STRATA_SM120_PERF", "sm_120", ("Compact",), ("RTX 5080", "RTX 5090", "RTX PRO 6000")),
)
#: the engine's switches of the #8211 parts (strata/core/nv8211.hpp): any of them set by the person means the Control adds none
NV_FAST_NAMES = ("STRATA_NV8211", "STRATA_SM120_PERF", "STRATA_SM120_5070", "STRATA_SM120_UNMEASURED", "STRATA_SM121_PERF", "STRATA_SM89_PERF", "STRATA_SM86_PERF")


def nv_fast_card(cfg=None, *, cards=None) -> dict | None:
    """The ONE NVIDIA card a start of this run config uses: {"index", "arch", "name", "mib"}; None for several cards (a split is not measured), no card named while the PC has several, a card nvidia-smi
    cannot read.  cards: [{"arch": "sm_120", "mib": 16303, "name": "..."}] in nvidia-smi order (tests); None reads nvidia-smi.  Never raises."""
    try:
        from strata_control import engine_component as ec
        present = ec.cuda_cards_present() if cards is None else list(cards)
        if not present:
            return None
        named = ec.cuda_devices_of_config(cfg) if isinstance(cfg, dict) else None
        if named:
            if len(named) != 1 or not (0 <= named[0] < len(present)):
                return None
            index = named[0]
        elif len(present) == 1:
            index = 0
        else:
            return None
        card = present[index]
        arch = str(card.get("arch") or "")
        return {"index": index, "arch": arch, "name": str(card.get("name") or ""), "mib": int(card.get("mib") or 0)} if arch else None
    except Exception:                                        # noqa: BLE001
        return None


def nv_fast_default_env(cfg=None, args=None, *, env: dict | None = None, components=None, cards=None) -> dict[str, str]:
    """{switch: "1"} of the NV_FAST_DEFAULTS row that matches this Qwen4 start (its build and its one NVIDIA card's architecture) with an engine that has it (ENGINE_FEATURE_MIN["nv_fast"]); {} everywhere else.
    env is the environment the start already has: a name of NV_FAST_NAMES in it, whatever its value, is the person's choice and nothing is added.  Never raises."""
    try:
        if str((cfg or {}).get("backend") or "cuda").strip().lower() != "cuda" or not engine_has("nv_fast", components):
            return {}
        have = os.environ if env is None else env
        if any(k in have for k in NV_FAST_NAMES):
            return {}
        # a K-quant parallel switch in force (STRATA_KQP_*, any value but empty / 0): the two were not measured together, so nothing is added (KQP-TAKE keeps the mirror guard)
        if any(str(k).startswith("STRATA_KQP_") and str(v).strip() not in ("", "0") for k, v in have.items()):
            return {}
        build = build_of_config(cfg, args)
        card = nv_fast_card(cfg, cards=cards)
        if not build or not card:
            return {}
        cname = card["name"].lower()

        def named(words):
            return not words or (any(w.lower() in cname for w in words) and "laptop" not in cname and "mobile" not in cname)
        return {name: "1" for name, arch, builds, words in NV_FAST_DEFAULTS if arch == card["arch"] and build in builds and named(words)}
    except Exception:                                        # noqa: BLE001
        return {}


#: the engine's card guard (q4lite/q4_halo.hpp): gfx1151, integrated, 40 CUs (Linux) / 20 WGPs (Windows).  The 8050S (32 CUs / 16 WGPs) and the 8040S are gfx1151 too and get nothing.
STRIX_HALO_CARD_CUS = (20, 40)


def _on_windows() -> bool:
    return os.name == "nt"


def _strix_halo_cards_ok() -> bool:
    """Is every gfx1151 card of this PC one the engine's guard accepts (Radeon 8060S, 40 CUs)?  Windows: the adapter's name says 8060S (the PCI ID 0x1586 is shared with the 8050S / 8040S).
    Linux: the kernel driver's topology gives 40 (or 20) CUs.  False when it cannot be read: the Control then adds nothing and the engine decides alone.  Never raises."""
    try:
        from strata_control import engine_component as ec
        if _on_windows():
            adapters = [a for a in ec.windows_display_adapters() if a.get("vendor") == "1002" and ec.WIN_AMD_UMA_IDS.get(a.get("device")) == STRIX_HALO_ARCH]
            return bool(adapters) and all("8060s" in str(a.get("name") or "").lower() for a in adapters)
        cards = [c for c in ec.hip_cards_present() if str(c.get("arch") or "").lower().split(":", 1)[0] == STRIX_HALO_ARCH]
        return bool(cards) and all(c.get("cus") in STRIX_HALO_CARD_CUS for c in cards)
    except Exception:                                        # noqa: BLE001
        return False


def _rdna3_exact_cards_ok() -> bool:
    """#10593: align Control's default STRATA_RDNA23 check with the engine's rdna23_match_props: RX 7900 GRE
    (gfx1100, 80 CUs / mp=40, 16 GB VRAM) is refused by the engine, so do not claim/set EXACT default on it.
    Returns True when card details cannot be read (so tests mocking only archs keep working)."""
    try:
        from strata_control import engine_component as ec
        if _on_windows():
            adapters = [a for a in ec.windows_display_adapters() if a.get("vendor") == "1002"]
            for a in adapters:
                name = str(a.get("name") or "").lower()
                if "7900 gre" in name:
                    return False
            return True
        cards = [c for c in ec.hip_cards_present() if str(c.get("arch") or "").lower().split(":", 1)[0] == RDNA3_EXACT_ARCH]
        if not cards:
            return True
        for c in cards:
            name = str(c.get("name") or "").lower()
            cus = c.get("cus")
            vram_gb = c.get("vram_gb")
            if "7900 gre" in name or cus in (40, 80):
                return False
            if isinstance(vram_gb, (int, float)) and 0 < vram_gb < 18.0:
                return False
        return True
    except Exception:                                        # noqa: BLE001
        return True


_HALO_ACTIVE_CACHE: dict = {}


def halo_cache_clear() -> None:
    """Forget the cached hardware answer of halo_q4_active() (tests; the hardware does not change within a process)."""
    _HALO_ACTIVE_CACHE.clear()


def halo_q4_active(backend=None, *, env: dict | None = None, archs=None) -> bool:
    """True only when `STRATA_HALO_Q4=1` is set AND the target is a HIP Strix Halo (`gfx1151`).
    Off by default: returns False immediately when the env var is unset (no hardware probe)."""
    if not halo_q4_env_on(env):
        return False
    if backend is None and env is None and archs is None:   # the views of STRATA_SERVE_FLAGS ask on every iteration: probe the hardware once
        key = os.environ.get(HALO_Q4_ENV)
        if key not in _HALO_ACTIVE_CACHE:
            _HALO_ACTIVE_CACHE[key] = is_strix_halo()
        return _HALO_ACTIVE_CACHE[key]
    return is_strix_halo(backend, env=env, archs=archs)


def _strix_halo_vram_gib() -> float | None:
    """Total GPU/UMA memory (GiB) of a Strix Halo (`gfx1151`) device, read-only via `engine_component`; None when unreadable."""
    try:
        from strata_control import engine_component as ec
        if os.name == "nt":
            vrams = [float(a.get("vram_gb") or 0.0) for a in ec.windows_display_adapters()
                     if a.get("vendor") == "1002" and (ec.WIN_AMD_UMA_IDS.get(a.get("device")) == STRIX_HALO_ARCH
                                                       or ec.gfx_from_name(a.get("name", "")) == STRIX_HALO_ARCH)]
            best = max(vrams, default=0.0)
            return best if best > 0 else None
        cards = [c for c in ec.hip_cards_present() if str(c.get("arch") or "").lower().split(":", 1)[0] == STRIX_HALO_ARCH]
        best = max((float(c.get("vram_gb") or 0.0) for c in cards), default=0.0)
        return best if best > 0 else None
    except Exception:                                        # noqa: BLE001
        return None


def strata_parallel_ready(backend=None, *, env: dict | None = None, archs=None) -> bool:
    """Does the standalone strata-q4-lite take `--parallel`?  False until Q4-CORE's continuous batching is merged (STRATA_BUILD_FLAG_READY["parallel"]), an installed engine >= 0.1.75, or `STRATA_HALO_Q4=1` on HIP Strix Halo."""
    if bool(STRATA_BUILD_FLAG_READY.get("parallel")) or engine_has("parallel"):
        return True
    return halo_q4_active(backend or "cuda", env=env, archs=archs)


def strata_vision_ready() -> bool:
    """Does the standalone strata-q4-lite read pictures (`--vision Vision.strata`)?  The table's word (a development engine) or the installed engine's version (ENGINE_FEATURE_MIN["vision"]): the released
    engines exit 2 on `--vision`, so they read none and a start passes none (the person is told once).  The host's tables stay False: the app learns it from the Control."""
    return bool(STRATA_BUILD_FLAG_READY.get("vision")) or engine_has("vision")


def parallel_offered(build=None, backend=None, *, env: dict | None = None, archs=None) -> bool:
    """Is the Parallel choice offered for this build on this backend?  A tier on the main route on NVIDIA and AMD (main_parallel_offered: its `--batch N` slots; AMD since 0.2.34, where the choice was
    strata-q4-lite's `--parallel` before); or a saved .strata config that still runs on the standalone host (not moved yet), once that engine takes the flag."""
    if str(backend or "").lower() == "sycl":
        return False                                          # Intel Arc: no slots until a gate says so
    if str(backend or "").lower() == "metal":
        return metal_parallel_offered(build, env=env)          # a Mac: STRATA_KQP_METAL's engine gate (0.1.84+, verify_max_t >= 64); the slots are the server's `--batch N` (serve/server_parts/engines.parallel_args), never `--parallel N`
    return (uses_standalone_host(build, backend, env=env, parallel=2) and strata_parallel_ready(backend=backend, env=env, archs=archs)) or main_parallel_offered(build, backend, env=env)


def main_parallel_offered(build=None, backend=None, *, env: dict | None = None, components=None) -> bool:
    """Does this tier run on the main `strata` engine with the choice of several requests at once (its `--batch N` slots)?  A tier whose route is main (uses_main_converter, judged for one request: the route rule is the
    same for N) on a backend of MAIN_PARALLEL_BACKENDS."""
    be = str(backend or "cuda").strip().lower()
    return be in MAIN_PARALLEL_BACKENDS and uses_main_converter(build, be, env=env, components=components)


def parallel_free_gib(vram_gib) -> float:
    """The card's free GiB after the trunk (PARALLEL_FREE_BY_CARD); 0.0 for an unknown card."""
    gb = float(vram_gib or 0.0)
    if gb <= 0:
        return 0.0
    pts = PARALLEL_FREE_BY_CARD
    if gb < pts[0][0]:
        return max(0.0, gb - 3.0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if gb <= x1:
            return y0 + (y1 - y0) * (gb - x0) / (x1 - x0)
    return pts[-1][1] + (gb - pts[-1][0]) * 0.96


UNIFIED_CARD_WORDS = ("gb10", "gb200", "thor", "tegra", "grace")      # NVIDIA cards that share the memory with the CPU: no discrete video memory to keep free


def card_is_unified(device=None) -> bool:
    """Is the NVIDIA device a shared-memory chip (GB10 and the like: nvidia-smi name)?  False when it cannot be read: a discrete card is what the fit rules assume."""
    try:
        from strata_control import engine_component
        names = engine_component._smi_query("name")
        index = int(device) if device is not None else 0
        name = str(names[index] if 0 <= index < len(names) else names[0]).lower()
        return any(w in name for w in UNIFIED_CARD_WORDS)
    except Exception:                                         # noqa: BLE001
        return False


def card_vram_gib(device=None, *, models=None) -> float | None:
    """The total video memory (GiB) of the NVIDIA card a start uses (nvidia-smi memory.total, asked once per 30 s through engine_component); None when it cannot be read.  `models`: the lines per card (tests)."""
    if models is None:
        try:
            from strata_control import engine_component
            models = engine_component._smi_query("memory.total")
        except Exception:                                     # noqa: BLE001 - not judged: no default above one request
            return None
    try:
        index = int(device) if device is not None else 0
        words = str(models[index] if 0 <= index < len(models) else models[0]).split()
        return float(words[0]) / 1024.0 if words else None
    except (IndexError, TypeError, ValueError):
        return None


def parallel_slot_gib(ctx=None) -> float:
    """S(C): the GiB one more slot takes at a planned context (None: the default context)."""
    c = float(ctx or qwen4_fit.DEFAULT_CONTEXT) / 1024.0
    return PARALLEL_SLOT_BASE_GIB + max(PARALLEL_SLOT_MIN_KV_GIB, PARALLEL_SLOT_KV_GIB_PER_K * c)


def parallel_default(build=None, vram_gib=None, ctx=None) -> int:
    """N0, the default number of requests for a .strata tier on a card of `vram_gib` GiB at a planned context (PARALLEL_* above); 1 for an unknown card or build."""
    w = PARALLEL_EXPERT_GIB.get(build or "")
    v = parallel_free_gib(vram_gib)
    if w is None or v <= 0:
        return 1
    n = 1 + int((v - w - PARALLEL_ENGINE_FLOOR_GIB) // parallel_slot_gib(ctx))
    return max(1, min(PARALLEL_DEFAULT_CAP, n))


def parallel_for(build=None, vram_gib=None, ctx=None, loop_on=False, backend=None, *, env: dict | None = None, archs=None) -> int:
    """The number of requests a start asks for when nobody chose one: 1 when Loop is on (Loop runs one request at a time), for a build that is not on the standalone host or while the engine has no slots; else the rule's
    (an AMD card is not measured: 1 there, a person can still ask, also under `STRATA_HALO_Q4=1` on a Strix Halo; NVIDIA: the fitted number, at most MAIN_PARALLEL_MAX)."""
    if loop_on or not parallel_offered(build, backend, env=env, archs=archs):
        return 1
    if str(backend or "cuda").strip().lower() in MAIN_PARALLEL_DEFAULT_ONE:
        return 1   # AMD keeps the released one request (strata-q4-lite's default there; the main route's slots are offered, not chosen for the person); a person's N is honoured
    if main_parallel_offered(build, backend, env=env):
        # a tier on the main route (NVIDIA; owner 2026-12-14, one engine): the fitted default of the q4-lite rule, capped at what the engine's batch window holds (MAIN_PARALLEL_MAX).  ONE-ENG/PAR measured main --batch
        # at or above q4-lite at N = 2..4 (MAIN_PARALLEL_BACKENDS comment).  The rule's inputs are q4-lite's (experts resident on the card, one slot of K/V + GDN state), used as they are: they are the conservative
        # side for the main route (its experts spill to RAM and the slots' K/V is mapped on demand), so a card that holds the tier gets the same N as before, a card that does not gets 1-3 (12 GB Compact: 3,
        # inside the measured 2..4), an unknown card 1.
        return min(parallel_default(build, vram_gib, ctx), MAIN_PARALLEL_MAX)
    if str(backend or "cuda").lower() != "cuda":
        return 1   # an AMD card keeps the released one request, also under STRATA_HALO_Q4=1 (REVIEW-STRIX M8: a 128K multi-slot start was never shown; --parallel N is still honoured when a person asks)
    return parallel_default(build, vram_gib, ctx)


def parallel_note(build, n, vram_gib=None, ctx=None) -> str | None:
    """The one plain line a start says when a person asked for more requests than the default: replies get slower, and the experts move to RAM when they and the slots no longer fit the card; None otherwise."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return None
    if n <= 1 or n <= parallel_default(build, vram_gib, ctx) and n <= PARALLEL_DEFAULT_CAP:
        return None
    words = f"{n} requests at once: each reply gets slower"
    w, v = PARALLEL_EXPERT_GIB.get(build or ""), parallel_free_gib(vram_gib)
    if w is not None and v > 0 and w + PARALLEL_ENGINE_FLOOR_GIB + (n - 1) * parallel_slot_gib(ctx) > v:
        words += ", and some experts move to RAM"
    return words + "."


def parallel_args(n, build=None, backend=None, loop_on=False, *, env: dict | None = None, archs=None) -> list[str]:
    """`["--parallel", N]` for a .strata build's start when the engine takes it, Loop is off and N > 1 (clamped to PARALLEL_MAX); [] otherwise (one request at a time is the engine's default)."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return []
    if str(backend or "").lower() == "metal":
        return []                                             # a Mac's slots are the server's generic `--batch N`, never the standalone host's `--parallel N`
    if loop_on or n <= 1 or not parallel_offered(build, backend, env=env, archs=archs) or main_parallel_offered(build, backend, env=env):
        return []                                             # (a tier on the main route gets its slots from the server's generic `--batch N`, serve/server_parts/engines.py parallel_args: never `--parallel N` of the standalone host)
    return [STRATA_BUILD_FLAGS["parallel"], str(min(n, PARALLEL_MAX))]


def loop_drops_mtp(build, backend=None, loop=None, *, env: dict | None = None, components=None) -> bool:
    """Does the Loop stand in for the draft layer?  Yes on the GGUF build (CUDA, Metal: Q4-LOOP has not run the MTP drafter together with --loop-adapter on the `strata` engine), on a .strata tier
    running on main `strata` (CUDA / HIP / SYCL), and on a .strata tier on the standalone strata-q4-lite (the engine turns it off with the Loop); NOT on a .strata tier on a Mac (measured: MTP works there with the Loop).
    The start has no `--mtp` and, where it needs one (the GGUF pack), the plain `--spec 2`.  `loop` is the Loop file's path or None (Loop off: nothing changes)."""
    return bool(loop) and loop_ready(build, backend, env=env, components=components) and (is_gguf_build(build) or uses_standalone_host(build, backend, env=env, components=components) or uses_main_converter(build, backend, env=env, components=components))



#: Q4-INTAKE vendors these (the tiktoken tokenizer and the chat template of the HF repo); the names are provisional until it reports
TOKENIZER_FILE = "tokenizer.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"
#: the tokenizer files, in the folder tokenizer/ of the Hugging Face repo (copied unchanged from Qwen/Qwen4-35B-A3B rev 849378c8 tokenizer-compat/, Q4-INTAKE 2026-12-04), pinned (bytes, sha256).
#: Strata reads tokenizer.json (Tokenizer.from_hf, pre="qwen35"), tokenizer_config.json, chat_template.jinja and generation_config.json (the stop ids 248046 / 248044); tiktoken.model is reference only.
TOKENIZER_DIR = "tokenizer"
TOKENIZER_FILES = {
    "tokenizer.json": (13_305_274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "tokenizer_config.json": (8_645, "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9"),
    "chat_template.jinja": (11_897, "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"),
    "generation_config.json": (201, "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
}
TOKENIZER_PRE = "qwen35"
TOKENIZER_FIT_NAMES = tuple(TOKENIZER_FILES)
DEFAULT_CONTEXT = qwen4_fit.DEFAULT_CONTEXT
CONTEXTS = qwen4_fit.CONTEXTS
MAX_CONTEXT = qwen4_fit.MAX_CONTEXT
#: Thinking on / off follows the template's think tags (Q4-INTAKE reports them): `--thinking on|off` sets the default of the start, a request can still ask the other way.  Off until INTAKE says.
THINKING = ("off", "on")
DEFAULT_THINKING = "off"
#: Qwen4's thinking has EFFORT LEVELS (owner's golden probes, bf16_evals): off / low / high / xhigh.  The setting is an Effort picker, not a plain on/off: the CLI word is `--effort off|low|high|xhigh`
#: (and the run config key `effort`), the app menu says Off / Low / High / X-High.  The chat template decides how each level is passed (Q4-INTAKE reports it); EFFORT_TEMPLATE_VALUE is the one table
#: of what a level becomes in the template's variables (None = INTAKE has not said yet, serve then passes the level word itself).  `thinking on` means High, `thinking off` means Off.
EFFORTS = ("off", "low", "high", "xhigh")
DEFAULT_EFFORT = "high"                      # the model's own default (the template defaults to high; every one of the owner's BF16 evals ran high; Q4-INTAKE 2026-12-04).  Off and Low stay in the menu.
EFFORT_WORDS = {"off": "Off", "low": "Low", "high": "High", "xhigh": "X-High"}
EFFORT_CONFIG_KEY = "effort"
EFFORT_TEMPLATE_VALUE: dict = {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}   # the template writes `Reasoning effort is set to <word>.`; off also means enable_thinking=false (serve/qwen4_dialect.py)
EFFORT_FROM_THINKING = {"off": "off", "on": "high"}
THINKING_WRITTEN_KEY = "ui_thinking_written"


def effort_keys(effort: str) -> dict:
    """The keys setup and `strata launch` write for a level: `effort`, the plain `thinking` switch beside it, and `ui_thinking_written`, the switch as it was written.  serve reads `thinking: off` as the
    person's own word (stronger than `effort`) only when it differs from `ui_thinking_written`; a switch that is still the one setup wrote is only the level's shadow (an older app saves `effort` alone,
    so after Off -> High the written `thinking: off` must not win)."""
    switch = "off" if effort == "off" else "on"
    return {EFFORT_CONFIG_KEY: effort, "thinking": switch, THINKING_WRITTEN_KEY: switch}


def effort_of(word) -> str | None:
    """A person's word (case, "x-high", "extra high", thinking on / off, true / false) as one of EFFORTS, None for anything else."""
    w = str(word if word is not None else "").strip().lower().replace("_", "-").replace(" ", "-")
    w = {"x-high": "xhigh", "extra-high": "xhigh", "extrahigh": "xhigh", "none": "off", "false": "off", "true": "on", "medium": None}.get(w, w)
    if w in EFFORTS:
        return w
    return EFFORT_FROM_THINKING.get(w)
#: MTP (the model's own multi-token-prediction layer, the sidecar file): Auto (the engine decides at start), On (forced), Off.  Like Ling's.
DEFAULT_MTP = True
MTP_MODES = ("auto", "on", "off")
DEFAULT_MTP_MODE = "auto"
MTP_MODE_KEY = "qwen4_mtp_mode"       # the run config's word next to the path: "auto" (also when absent) or "on"; no path = off
MTP_CONFIG_KEY = "qwen4_mtp"          # the run config's path of the sidecar (serve turns it into the engine's flags; like Ling's `ling32_mtp`)
DEFAULT_VISION = True                 # pictures are in the default download set (the Vision shard)
BACKENDS = ("cuda", "hip", "metal", "sycl")   # NVIDIA, AMD (discrete + Strix Halo), Apple and Intel Arc / Battlemage (SYCL)
#: How each companion file is handed to the engine: {role: flag}.  PROVISIONAL, one table (CORE-API.md decides): the model is the engine's `--native` file like the other .strata families, the
#: PLE table is `--ple-gguf` (the flag the Flash-Next engine already has), the sidecar `--mtp`, the picture shard `--vision`.  Loop's flags are Q4-LOOP's real ones (f-0226-q4-loop):
#: `--loop-adapter FILE --loop-passes 2 --loop-coda universal|compact` and, with Loop on, the server's `--loop-direct-t1`.
ENGINE_FILE_FLAGS = {"model": "--native", "ple": "--ple-gguf", "mtp": "--mtp", "vision": "--vision", "loop": "--loop-adapter"}
ENGINE_LOOP_STEPS_FLAG = "--loop-passes"      # the number of passes (2; 3 also works, costs more: keep 2)
ENGINE_LOOP_CODA_FLAG = "--loop-coda"         # compact | universal (loop_coda(build))
ENGINE_LOOP_DIRECT_FLAG = "--loop-direct-t1"  # the Python SERVER's flag, never an engine argument (kept here only so Loop off and a stale config strip it)
LOOP_DIRECT_CONFIG_KEY = "loop_direct_t1"   # the run config key the server reads (true while Loop is on: requests with Effort Off send loop_passes=1)
ENGINE_LOOP_FLAGS = (ENGINE_FILE_FLAGS["loop"], ENGINE_LOOP_STEPS_FLAG, ENGINE_LOOP_CODA_FLAG, ENGINE_LOOP_DIRECT_FLAG)   # every Loop flag: stripped together when Loop is off
ENGINE_FLAGS_VERIFIED = True          # ENGINE_FILE_FLAGS is the table of the GGUF build on the qwen4exp engine (Q4-GGUF ran the real model with it); the .strata builds have STRATA_BUILD_FLAGS below
#: THE command line of the standalone strata-q4-lite engine, for the SOURCE "strata" (the Compact / Balanced / Ultra .strata builds): Q4-CORE's CORE-API.md section 0 (2026-12-04).  The engine
#: rejects any flag it does not know with exit 2, so a flag is written ONLY when STRATA_BUILD_FLAG_READY says the engine takes it.  The GGUF build (UD-Q4_K_XL) runs on the qwen4exp engine and
#: keeps ENGINE_FILE_FLAGS above (--native, --ctx is --max-context there).
STRATA_BUILD_FLAGS = {"model": "--model", "ple": "--ple-gguf", "ctx": "--max-ctx", "device": "--device", "mtp": "--mtp", "spec": "--spec", "vision": "--vision", "loop": ENGINE_FILE_FLAGS["loop"], "loop_passes": ENGINE_LOOP_STEPS_FLAG, "parallel": "--parallel"}
#: which flags the strata-q4-lite engine takes today (CORE-API.md section 0): flip each to True when CORE-API.md / `strata-q4-lite --version` says it is there.  mtp (+ --spec K): the MTP worker, ETA
#: 11:30; vision: after text + Loop; loop: Q4-LOOP's strata spelling `--loop 2 --loop-file PATH`; serve: the engine's `--serve` (SHIP worker), without which a strata build cannot be started by Strata.
STRATA_BUILD_FLAG_READY = {"model": True, "ple": True, "ctx": True, "device": True, "mtp": True, "vision": False, "loop": True, "serve": True, "parallel": False}
#: what a .strata tier takes on a Mac (Metal): converted at install and run on `strata` (qwen4exp), so the draft layer (`--mtp <rt> --spec 2`) and pictures (Vision.strata converted to the mmproj, the Metal
#: tower) work today; Loop is coming (LOOP_READY).  ONE table, mirrored in app/host/server/qwen4.mjs and src/lib/qwen4.ts (the host test parses this dict and pins the three).
STRATA_METAL_READY = {"mtp": True, "vision": True, "loop": True}
STRATA_SPEC_ARGS = ["--spec", "2"]            # with --mtp <MTP.strata> on a strata build: K = 2, what the lanes measured (Q4-CORE #53/#56: A6000 Compact 1.35x, R9700 1.59x, 3060 1.08-1.12x); the engine raises the VRAM reserve to 1000 MiB by itself
STRATA_LOOP_ALIASES = ("--loop", "--loop-file")  # the engine's own short spelling (`--loop 2 --loop-file F`): accepted by it, never written by us, but stripped like the rest
ALL_LOOP_FLAGS = ENGINE_LOOP_FLAGS + STRATA_LOOP_ALIASES        # every Loop flag of either spelling: stripped together when Loop is off or not ready



#: THE flags of `strata-q4-lite --serve` (SHIP, GATE-Q4-SERVE; any other flag exits 2): {flag: values taken}.  Aliases the engine accepts: --native = --model, --max-context = --max-ctx, --gpu = --device.
STRATA_DFLASH2_FLAGS = ("--draft", "--draft-model", "--draft-fallback", "--draft-tap", "--draft-conf", "--draft-cap", "--mtp-draft-vocab")
STRATA_COMING_NOTE = "Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now."


def coming_note(build=None, backend=None) -> str:
    """The Terminal's line for what the engine of this build does not take yet: the draft layer and picture reading (both), or only one of them (the draft layer is ready on every backend now, so on
    CUDA and HIP only picture reading is left)."""
    mtp, vis = mtp_ready(build, backend), vision_ready(build, backend)
    if mtp and not vis:
        return "Coming with the engine: picture reading is not in the engine for this build yet. It stays off for now."
    if vis and not mtp:
        return "Coming with the engine: the draft layer (MTP) is not in the engine for this build yet. It stays off for now."
    return STRATA_COMING_NOTE


METAL_COMING_NOTE = "Picture reading is off for this build on this Mac: the tool that prepares it is not in this Strata, or it did not finish. Everything else works."


#: Drafting (MTP), Loop and Read pictures for a .strata tier on Intel Arc, as the HOST mirrors it (QWEN4_STRATA_SYCL_READY; the host test pins them).  ONE ENGINE (owner, 2026-12-14): a tier on Intel runs on the main
#: `strata` (no SYCL q4-lite is packaged), whose answers are the ones that count: the draft layer yes, Loop no (LOOP_READY has no sycl row), pictures yes with a package that holds the CPU reader (main_route_reads_pictures,
#: the word `strata_vision`).  Only a saved config that still names the retired SYCL strata-q4-lite port reads this table in Python.
STRATA_SYCL_READY = {"mtp": True, "vision": True, "loop": False}
INTEL_TIER_NOTE = "Slower prompt reading on Intel for now."

#: Which Intel Arc cards get the .strata tiers (0.2.32).  A tier on Intel runs on the main `strata`'s Q4S path. That path was built and checked on Battlemage only: the
#: Arc Pro B70 (bmg-g31) runs it, and the Windows SYCL package holds GPU code for bmg-g31 alone (no SPIR-V fallback).  The Linux package is JIT from SPIR-V, so it can start on an
#: Arc A-series (Alchemist, acm-g10 / acm-g11), but nobody has run a tier there. Those cards have no FP64 units: ocloc cannot even build the engine's double kernels for them
#: ahead of time. 0.2.31 offered the tiers only where the SYCL port was built for the card (bmg-g31).  So a PC whose Intel cards are known
#: and none is a Battlemage one is not offered the tiers; it keeps the UD GGUF builds (UD-Q4_K_XL is the recommendation on Intel anyway).  A card list that cannot be read
#: keeps the offer (the install then decides, as before).
INTEL_TIER_ARCH_PREFIX = "bmg-"
INTEL_TIER_CARD_NOTE = ("The Compact, Balanced and Ultra builds need an Intel Arc B-series card; this PC's {card} runs the UD builds "
                        "(UD-Q4_K_XL is the one to choose).")


def intel_card_archs() -> list:
    """The architecture tokens of this PC's Intel cards (intel_app: Windows from the display adapters, Linux from /sys/class/drm), [] when none can be read.  Tests patch this."""
    try:
        from strata_control import intel_app
        return intel_app.windows_intel_archs() if sys.platform.startswith("win") else intel_app.linux_intel_archs()
    except Exception:                                          # noqa: BLE001
        return []


def intel_tier_hidden(backend=None, archs=None) -> str | None:
    """Why the .strata tiers are not offered on this PC's Intel Arc card, one plain sentence, or None (offered; also for every other backend and when the card list cannot be read)."""
    if str(backend or "").lower() != "sycl":
        return None
    found = list(intel_card_archs() if archs is None else archs)
    if not found or any(str(a).startswith(INTEL_TIER_ARCH_PREFIX) for a in found):
        return None
    card = "Intel Arc A-series card" if any(str(a).startswith("acm-") for a in found) else "Intel graphics"
    return INTEL_TIER_CARD_NOTE.format(card=card)


#: The flags the Intel Arc .strata port does not take (L32-SYCL, B70: no --serve, no --parallel / --kv / --ram-reserve-mib / --vram-reserve; an unknown option ends the start): never passed for a tier on sycl, whoever wrote them.
INTEL_TIER_WITHHELD_FLAGS = ("--kv", "--vram-reserve", "--parallel", "--batch", "--slots", "--ram-reserve-mib")


def sycl_tier(build, backend=None) -> bool:
    """A .strata tier on an Intel Arc card?"""
    return build in BUILDS and str(backend or "").lower() == "sycl"


def mtp_ready(build, backend=None, *, env: dict | None = None, components=None) -> bool:
    """Does the engine take the MTP sidecar for this build?  The GGUF build: yes (its drafter runtime); a .strata tier on a Mac: yes (the Metal drafter, `--mtp <rt> --spec 2`, Q4-METAL); a .strata
    tier on main `strata` (CUDA / HIP / SYCL): yes (`<D>/mtp/rt` with Q4S experts); a .strata tier on the standalone host: STRATA_BUILD_FLAG_READY["mtp"] (yes since Q4-CORE's MTP work: `--mtp <MTP.strata> --spec 2`)."""
    if uses_metal_converter(build, backend):
        return bool(STRATA_METAL_READY["mtp"])
    if uses_main_converter(build, backend, env=env, components=components):
        return True
    if sycl_tier(build, backend):
        return bool(STRATA_SYCL_READY["mtp"])
    return True if build in GGUF_QUANTS else bool(STRATA_BUILD_FLAG_READY["mtp"]) if build in BUILDS else False


def dflash2_ready(build, backend=None, archs=None, components=None) -> bool:
    """Is DFlash2 speculative drafting offered for this Qwen4 build on this PC?
    Offered on NVIDIA (`cuda`, `sm_75+`) and Intel Arc (`sycl`), gated on the capability reported by the installed engine binary
    (`strata-q4-lite --features` -> `dflash2=1` for .strata tiers; `strata` Qwen4 DF2P + `--draft-tap` for GGUF builds).
    When no engine component is installed yet, True on NVIDIA `sm_75+` and Intel `sycl` (the install fetches the current engine)."""
    if build not in ALL_BUILDS and build not in GGUF_QUANTS:
        return False
    from strata_control import drafting, engine_component as ec, shape_engine
    be = str(backend or "cuda").strip().lower()
    if not drafting.qwen4_arch_ok(be, archs):
        return False
    try:
        have = shape_engine.installed(SHAPE, components)
        if not have:
            return True
        program = program_for(build, be)
        cand = ec.program_path(have[-1].exe, program)
        if not cand.is_file():
            return False
        return drafting.engine_reads_qwen4_dflash2(cand)
    except Exception:                                        # noqa: BLE001
        return True


#: 0.2.33 (owner: "make sure everyone can select DFlash2 if they want"): the Drafting menu lists DFlash2 for every Qwen4 build on every backend.
#: Where this PC cannot run it (dflash2_ready False), the entry is shown disabled with ONE of these lines (dflash2_reason), never hidden.
#: The lines follow the gates only (drafting.qwen4_arch_ok and the engine's capability): when a gate opens for a card class (AMD per gfx class,
#: the Mac, older NVIDIA), dflash2_ready turns True there and the line is gone without an edit here.
DF2_REASON_AMD = "DFlash2 isn't on this AMD card yet."
DF2_REASON_MAC = "DFlash2 isn't on Mac yet."                    # not returned since MAC-DF2 (a Mac without it has an old engine: DF2_REASON_ENGINE); kept for the app's df28 text
DF2_REASON_OLD_NVIDIA = "DFlash2 isn't tested on cards older than the RTX 20 series yet."
DF2_REASON_ENGINE = "This engine can't run DFlash2 yet; update the engine."
DF2_REASON_OTHER = "DFlash2 isn't available on this card yet."


def dflash2_reason(build, backend=None, archs=None, components=None) -> str | None:
    """Why DFlash2 cannot be chosen for this Qwen4 build on this PC, in one plain line; None where it can (dflash2_ready) or for a name that is not a Qwen4 build."""
    if build not in ALL_BUILDS and build not in GGUF_QUANTS:
        return None
    if dflash2_ready(build, backend, archs, components):
        return None
    from strata_control import drafting
    be = str(backend or "cuda").strip().lower()
    if be == "metal":
        return DF2_REASON_ENGINE                         # MAC-DF2 (0.2.33): every Mac passes the gate; only a Mac engine without the Qwen4 geometry marker (before 0.1.83) cannot run it
    if be == "hip":
        return DF2_REASON_AMD
    if be == "cuda":
        sm = drafting.qwen4_sm_number(archs)
        if sm is not None and sm < 75:
            return DF2_REASON_OLD_NVIDIA
        return DF2_REASON_ENGINE                         # the card passes the gate: only the installed engine lacks the capability
    if be == "sycl":
        return DF2_REASON_ENGINE
    return DF2_REASON_OTHER


#: Where DFlash2 can be chosen but was measured slower than the MTP on this kind of card (drafting.QWEN4_SLOWER_ARCHS: Pascal, 0.2.33 KQV P40 -16% / -24% at 16K): the menu says so.
DF2_HINT_SLOWER = "DFlash2 is usually slower than MTP on this card."


def dflash2_hint(build, backend=None, archs=None, components=None) -> str | None:
    """One line beside a DFlash2 entry that CAN be chosen here but was measured slower than the MTP on this class of card; None elsewhere (and where it cannot run: dflash2_reason says why)."""
    if build not in ALL_BUILDS or str(backend or "cuda").strip().lower() != "cuda":
        return None
    from strata_control import drafting
    if drafting.first_arch(archs) not in drafting.QWEN4_SLOWER_ARCHS:
        return None
    return DF2_HINT_SLOWER if dflash2_ready(build, backend, archs, components) else None


def vision_ready(build, backend=None, *, env: dict | None = None, components=None) -> bool:
    """Does the engine read pictures for this build?  The GGUF build: yes (strata-vision with the mmproj); a .strata tier on a Mac or main `strata`: yes (Vision.strata converted to the mmproj);
    a .strata tier on the standalone host: only with an engine that has it (strata_vision_ready: the table or the installed engine >= ENGINE_FEATURE_MIN["vision"])."""
    if uses_metal_converter(build, backend):
        return bool(STRATA_METAL_READY["vision"])
    if uses_main_converter(build, backend, env=env, components=components):
        return main_route_reads_pictures(backend, components)          # Intel Arc: only with a package that holds strata-vision (it declares "strata_vision")
    if sycl_tier(build, backend):
        return bool(STRATA_SYCL_READY["vision"])
    return True if build in GGUF_QUANTS else strata_vision_ready() if build in BUILDS else False



def model_arg(args) -> str | None:
    """The model file an engine argument list names: the value of `--model` (a .strata build) or `--native` (the GGUF build's trunk view), else None."""
    a = [str(x) for x in (args or [])]
    for flag in (STRATA_BUILD_FLAGS["model"], ENGINE_FILE_FLAGS["model"]):
        if flag in a[:-1]:
            return a[a.index(flag) + 1]
    return None
LICENSE_NOTE = "Qwen's base model terms (the model card of Qwen/Qwen4-35B-A3B, Hugging Face revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d)"
HF_REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"

#: file name -> (bytes, sha256)
FILES = {
    "Qwen4-35B-A3B-Compact.strata": (15_262_613_504, "8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7"),      # .strata v3 (QAT, 2026-12-10); the v2 file is FILES_V2
    "Qwen4-35B-A3B-Balanced.strata": (24_869_666_816, "ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044"),     # .strata v3 (QAT, 2026-12-10); the v2 file is FILES_V2
    "Qwen4-35B-A3B-Ultra.strata": (28_078_309_376, "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438"),
    "Qwen4-35B-A3B-MTP.strata": (375_226_368, "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"),      # 2026-12-07: made from Qwen's new draft layer (revision e45bb952), PTQ only (lane MTP-1207); the earlier one: FILES_EARLIER
    "Qwen4-35B-A3B-Vision.strata": (893_190_144, "950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0"),
    "Qwen4-35B-A3B-Loop.safetensors": (147_355_424, "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"),
    "Qwen4-35B-A3B-PLE-Q8_0.gguf": (21_760_423_792, "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56"),
    "Qwen4-35B-A3B-PLE-Q4.gguf": (11_520_226_288, "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60"),
}
#: files whose bytes were replaced under the SAME local name and size: name -> the SHA-256 values of the earlier files.  An installed copy that is one of these is fetched again once (setup.qwen4_refresh_sidecar,
#: strata_control/drafter_source.sidecar_state); the new file is checked by FILES' value before it takes the old one's place.
FILES_EARLIER = {"Qwen4-35B-A3B-MTP.strata": ("a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2",)}       # the co-trained sidecar of 2026-12-04 (Qwen's earlier draft layer)
#: where a file is on the default source when that is NOT its local name.  The new sidecar is a new file in the repo (the old one stays for the Controls that pin it): same local name, same size.
REMOTE_NAMES = {"Qwen4-35B-A3B-MTP.strata": "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
                "Qwen4-35B-A3B-Compact.strata": "Qwen4-35B-A3B-Compact-v3.strata", "Qwen4-35B-A3B-Balanced.strata": "Qwen4-35B-A3B-Balanced-v3.strata"}      # .strata v3: new names on the repo, the v2 files stay for the Controls that pin them
#: THE EARLIER FILES (.strata v2 of Compact and Balanced): valid, runnable installs next to the v3 pins.  Same local name as v3; told apart by size (and by the finish mark's SHA-256).  An installed v2 file is
#: never fetched again on its own and never called broken; it is offered the v3 update (tier_update), and only that update replaces it.  NOT FILES_EARLIER (a file of the same size that is fetched again by itself).
FILES_V2 = {
    "Qwen4-35B-A3B-Compact.strata": (11_489_329_152, "57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829"),
    "Qwen4-35B-A3B-Balanced.strata": (22_636_199_936, "8f2ee55fe78b42653909e2d21caa8a120e7e9cf055b4af30506b2beca1340be7"),
}
TIER_V2_NAME = "v2"
TIER_V3_NAME = "v3"
UPDATE_DISK_MARGIN_BYTES = 3_000_000_000          # free disk kept beyond the new file while it downloads beside the old one
UPDATE_TEMP_SUFFIX = ".v3-update"                 # <model file>.v3-update.part / .v3-update: the download of the new file, next to the old one
UPDATE_OLD_SUFFIX = ".v2-old"                     # the old file while the new one is moved in (put back when the move fails)


def accepted_pins(name: str) -> list[tuple[int, str, str]]:
    """Every (size, sha256, "v3"|"v2") a file of this local name is accepted at: the current pin first, then the earlier one (FILES_V2).  Empty for a name that is not a pinned file."""
    out = []
    if name in FILES:
        out.append((FILES[name][0], FILES[name][1], TIER_V3_NAME if name in FILES_V2 else "current"))
    if name in FILES_V2:
        out.append((FILES_V2[name][0], FILES_V2[name][1], TIER_V2_NAME))
    return out


def size_matches(name: str, size) -> bool:
    """Is `size` the size of an accepted file of this name (the current pin or the earlier v2 one)?"""
    try:
        return any(int(size) == p[0] for p in accepted_pins(name))
    except (TypeError, ValueError):
        return False


def generation_of(name: str, size) -> str | None:
    """"v3" (the current file of a tier that has an earlier one), "current" (any other pinned file), "v2" (the earlier file), None (not an accepted size)."""
    try:
        for s, _sha, gen in accepted_pins(name):
            if int(size) == s:
                return gen
    except (TypeError, ValueError):
        pass
    return None


def pin_for_file(name: str, path) -> tuple[int, str] | None:
    """The (size, sha256) an installed file is checked against: the pin whose size the file has (v3 or v2); the current pin when it has neither size (a partial or wrong file is judged against the new one)."""
    try:
        have = Path(path).stat().st_size
    except OSError:
        have = None
    for s, sha, _gen in accepted_pins(name):
        if have == s:
            return s, sha
    got = FILES.get(name)
    return (got[0], got[1]) if got else None


def v2_mark_state(text) -> str:
    """What a finish mark (the text of <file>.done) says about a v2 file: "v2" (it holds the v2 SHA-256 of either tier), "none" (no mark or no SHA-256 in it: a hand-copied or older file, taken by its size),
    "other" (it holds a SHA-256 that is none of the v2 files: not Strata's v2 file, left alone)."""
    t = str(text or "")
    if "sha256 " not in t:
        return "none"
    return "v2" if any(f"sha256 {sha}" in t for _s, sha in FILES_V2.values()) else "other"
BUILD_ABOUT = {
    "AD-Uncensored-IQ2_XXS": "AtomicChat Qwen4 Uncensored v6 IQ2_XXS GGUF with the IQ4_NL word table (CUDA)",
    "AD-Uncensored-IQ2_XS": "AtomicChat Qwen4 Uncensored v6 IQ2_XS GGUF with the IQ4_NL word table (CUDA)",
    "AD-Uncensored-IQ3_S": "AtomicChat Qwen4 Uncensored v6 IQ3_S GGUF with the IQ4_NL word table (CUDA)",
    "AD-Uncensored-IQ4_XS": "AtomicChat Qwen4 Uncensored v6 IQ4_XS GGUF with the Q5_1 word table (CUDA)",
    "AD-Uncensored-Q4_K_M": "AtomicChat Qwen4 Uncensored v6 Q4_K_M GGUF with the Q5_1 word table (CUDA)",
    "AD-Uncensored-Q5_K_M": "AtomicChat Qwen4 Uncensored v6 Q5_K_M GGUF with the Q5_1 word table (CUDA)",
    "AD-Uncensored-Q6_K": "AtomicChat Qwen4 Uncensored v6 Q6_K GGUF with the Q8_0 word table (CUDA)",
    "AD-Uncensored-Q8_0": "AtomicChat Qwen4 Uncensored v6 Q8_0 GGUF with the Q8_0 word table (CUDA)",

    "UD-Q4_K_XL": "Unsloth's UD-Q4_K_XL GGUF of the model (community-supported); prepared for the engine at install",
    "UD-IQ4_XS": "Unsloth's UD-IQ4_XS GGUF of the model (community-supported): faster, fits fully on a 24 GB card; prepared for the engine at install",
    "UD-IQ3_XXS": "Unsloth's UD-IQ3_XXS GGUF of the model (community-supported): the smallest, for 12 to 16 GB cards; prepared for the engine at install",
    "UD-IQ2_XS": "Unsloth's UD-IQ2_XS GGUF of the model (community-supported): compact 2-bit build for 12 to 16 GB cards; prepared for the engine at install",
    "UD-IQ2_S": "Unsloth's UD-IQ2_S GGUF of the model (community-supported): 2-bit build; prepared for the engine at install",
    "UD-IQ2_M": "Unsloth's UD-IQ2_M GGUF of the model (community-supported): 2-bit build; prepared for the engine at install",
    "UD-Q2_K_XL": "Unsloth's UD-Q2_K_XL GGUF of the model (community-supported): compact 2-bit K-quant with strong Golden-36 accuracy; prepared for the engine at install",
    "UD-IQ3_S": "Unsloth's UD-IQ3_S GGUF of the model (community-supported): 3-bit build; prepared for the engine at install",
    "UD-Q3_K_XL": "Unsloth's UD-Q3_K_XL GGUF of the model (community-supported): 3-bit K-quant build; prepared for the engine at install",
    "UD-IQ4_NL": "Unsloth's UD-IQ4_NL GGUF of the model (community-supported): 4-bit IQ4_NL build; prepared for the engine at install",
    "UD-Q4_K_S": "Unsloth's UD-Q4_K_S GGUF of the model (community-supported): 4-bit K-quant build; prepared for the engine at install",
    "UD-Q5_K_S": "Unsloth's UD-Q5_K_S GGUF of the model (community-supported): 5-bit K-quant build; prepared for the engine at install",
    "UD-Q5_K_M": "Unsloth's UD-Q5_K_M GGUF of the model (community-supported): 5-bit K-quant build; prepared for the engine at install",
    "UD-Q6_K": "Unsloth's UD-Q6_K GGUF of the model (community-supported): 6-bit K-quant build; prepared for the engine at install",
    "Q8_0": "Unsloth's Q8_0 GGUF of the model (community-supported): 8-bit build; prepared for the engine at install",
    "UD-Q5_K_XL": "Unsloth's UD-Q5_K_XL GGUF of the model (community-supported); prepared for the engine at install",
    "UD-Q6_K_XL": "Unsloth's UD-Q6_K_XL GGUF of the model (community-supported); prepared for the engine at install",
    "UD-Q8_K_XL": "Unsloth's UD-Q8_K_XL GGUF of the model (community-supported); prepared for the engine at install",
    "UD-Q4_K_M": "Unsloth's UD-Q4_K_M GGUF of the model (community-supported): a little smaller than UD-Q4_K_XL; prepared for the engine at install",
    "GSQ-RCO-IQ2_S": "ISTA-DASLab's GSQ-RCO IQ2_S GGUF of the model, 2.75 bits per weight (community-supported): the smallest, for 16 GB cards; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-Q2_K_XL": "ISTA-DASLab's GSQ-RCO Q2_K_XL GGUF of the model, 3.00 bits per weight (community-supported): compact K-quant mix for 12 to 16 GB cards; has its own Dec-7 draft layer; prepared for the engine at install",
    "GSQ-RCO-IQ3_XXS": "ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF of the model, 3.25 bits per weight (community-supported): the best quality of ISTA's small builds; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-IQ3_S": "ISTA-DASLab's GSQ-RCO IQ3_S GGUF of the model, 3.50 bits per weight (community-supported): the largest of ISTA's builds, for 24 GB cards or more; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-IQ3_XXS-abliterated": "SC117's abliterated (uncensored) GSQ-RCO IQ3_XXS GGUF of the model, 3.25 bits per weight (community-made): ISTA's IQ3_XXS with fewer refusals; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-IQ2_S-abliterated": "SC117's abliterated (uncensored) GSQ-RCO IQ2_S GGUF of the model, 2.75 bits per weight (community-made): ISTA's IQ2_S with fewer refusals, for 12 to 16 GB cards; has its own draft layer; prepared for the engine at install",
    "UkisAI-GSQ-RCO-IQ2_S": "UkisAI's Swift fine-tune as a GSQ-RCO IQ2_S GGUF, 2.75 bits per weight (community-supported): the smallest, for 16 GB cards; has its own draft layer; prepared for the engine at install",
    "UkisAI-GSQ-RCO-Q2_K_XL": "UkisAI's Swift fine-tune as a GSQ-RCO Q2_K_XL GGUF, 3.00 bits per weight (community-supported): compact K-quant mix for 12 to 16 GB cards; has its own draft layer; prepared for the engine at install",
    "UkisAI-GSQ-RCO-IQ3_XXS": "UkisAI's Swift fine-tune as a GSQ-RCO IQ3_XXS GGUF, 3.25 bits per weight (community-supported): the best quality of the small builds; has its own draft layer; prepared for the engine at install",
    "UkisAI-GSQ-RCO-IQ3_S": "UkisAI's Swift fine-tune as a GSQ-RCO IQ3_S GGUF, 3.50 bits per weight (community-supported): the largest, for 24 GB cards or more; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-Q3_K_XXS": "ISTA-DASLab's GSQ-RCO K-quant Q3_K_XXS GGUF of the model, 3.0 bits per weight (community-supported): small, for 16 GB cards; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-Q3_K": "ISTA-DASLab's GSQ-RCO K-quant Q3_K GGUF of the model, 3.5 bits per weight (community-supported): a balance of size and quality for 16 to 24 GB cards; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-Q3_K_XL": "ISTA-DASLab's GSQ-RCO K-quant Q3_K_XL GGUF of the model, 4.0 bits per weight (community-supported): higher quality, for 24 GB cards; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-Q4_K_S": "ISTA-DASLab's GSQ-RCO K-quant Q4_K_S GGUF of the model, 4.5 bits per weight (community-supported): the best quality of their builds, for 24 GB cards or more; has its own draft layer; prepared for the engine at install",
    "GSQ-RCO-Q4_K_S-abliterated": "Abiray's abliterated (uncensored) GSQ-RCO K-quant Q4_K_S GGUF of the model, 4.5 bits per weight (community-made): ISTA's Q4_K_S with fewer refusals; has its own draft layer; prepared for the engine at install",
    "Compact": "the smallest build: for a 12 to 16 GB graphics card, or a Mac or PC with limited memory",
    "Balanced": "the middle build: for a 24 GB graphics card",
    "Ultra": "the best quality: for a card of 32 GB or more",
}

# ---- the fourth build: Unsloth's UD-Q4_K_XL GGUF (owner, 2026-12-04), run by the SAME strata-q4-lite engine through community PR #7774's path ----
#: ALL VALUES HERE ARE PROVISIONAL until lane Q4-GGUF sends the exact repo, revision, sizes and sha256 (a size or sha of None = not pinned yet: any size is taken, nothing is verified by hash).
#: ONE table.  The files: the model in two shards (shard 2 holds the PLE table, per_layer_token_embd 11.5 GB IQ4_NL, which the engine reads with --ple-gguf), the MTP sidecar
#: MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (setup builds the engine's rt file from it with tools/mtp_qwen4_rt.py) and mmproj-BF16.gguf for pictures.  Install runs tools/qwen4_split_gguf.py (it writes a
#: 40-block trunk view, trunk40.gguf) and then iq_pack.  Engine argv: --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf <shard 2>, plus --mtp <rt> --spec 4.
GGUF_BUILDS = ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q4_K_M",
               "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL",
               "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q6_K", "Q8_0",
               "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S",
               "GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated",
               "UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S",
               "GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S",
               "AD-Uncensored-IQ2_XXS", "AD-Uncensored-IQ2_XS", "AD-Uncensored-IQ3_S", "AD-Uncensored-IQ4_XS", "AD-Uncensored-Q4_K_M", "AD-Uncensored-Q5_K_M", "AD-Uncensored-Q6_K", "AD-Uncensored-Q8_0",
               "GSQ-RCO-Q4_K_S-abliterated")      # All 42 verified non-mixed Qwen4 GGUF builds synced with GGUF_QUANTS (#12678; UD-IQ1_S/UD-IQ1_M/UD-IQ2_XXS excluded per #11171 unequal gate/up quant types)
#: 0.1.76 (lane ISTA + Intel SYCL): ISTA-DASLab's Dec-7 GSQ-RCO GGUFs, appended after the six: their own repo (revision 57c1c9fe6aeb68330d48cbe970f17e514896ba88, the files with Qwen's new draft layer), the PLE table of Unsloth's Q8_0 shard (same bytes as ISTA's
#: ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf), the updated Dec-7 MTP draft layer is block blk.40 inside the file.  Offered on NVIDIA, AMD and Intel Arc (SYCL) with an engine >= ENGINE_FEATURE_MIN["gsq_rco"].
ATOMIC_BUILDS = tuple(g for g in GGUF_BUILDS if g.startswith("AD-Uncensored-"))
#: Abiray's abliterated GSQ-RCO K-quant GGUFs (#10494, Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF, Apache-2.0): ISTA's Q4_K_S 911-tensor layout with 78 middle-layer writers abliterated, Dec-7 blk.40 in-file, and Unsloth's Q8_0 PLE shard 2. Opt-in only.
ABIRAY_BUILDS = ("GSQ-RCO-Q4_K_S-abliterated",)
GSQ_BUILDS = tuple(g for g in GGUF_BUILDS if "GSQ-RCO-" in g)                                  # the GSQ-RCO builds (ISTA's four, SC117's two abliterated, UkisAI's four Swift, ISTA's four K-quants, Abiray's uncensored Q4_K_S)
#: SC117's abliterated GSQ-RCO GGUFs (SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF, Apache-2.0): ISTA's IQ3_XXS / IQ2_S shard 1 with 78 middle-layer writers (L8-L33) changed to lower refusals and every other
#: tensor, the Dec-7 draft layer blk.40 included, byte-identical to ISTA's (same size, same layout: the trunk view, the in-file drafter and the PLE table are ISTA's).  Opt-in only: never recommended by the fit rule.
ABL_BUILDS = ("GSQ-RCO-IQ3_XXS-abliterated", "GSQ-RCO-IQ2_S-abliterated")
#: UkisAI's Swift fine-tune as GSQ-RCO GGUFs (ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF, Apache-2.0), on ISTA's allocation: the same 911 tensors, types and offsets as ISTA's IQ3_XXS and IQ2_S (checked on the headers).
#: The build ids are "UkisAI-GSQ-RCO-<quant>", not "Swift-GSQ-RCO-<quant>": "swift-" is the tag of the Qwen3.8-Flash-Next Swift 1.5 family (setup.py FAMILIES["swift"], custom_models.FAMILY_TAGS, the app's short names),
#: so no build id, model id or config name of this family can ever start with a Flash-Next family tag.  The files stay named Swift-Qwen4-35B-A3B-GSQ-RCO-* as UkisAI published them.
UKIS_BUILDS = ("UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S")
#: 0.2.32: ISTA-DASLab's GSQ-RCO "kquants" (K-quant expert mixes: Q2_K / Q3_K / Q4_K / IQ4_XS and Strata's own Q2_0, ggml 42), the same 911-tensor layout as the other GSQ-RCO files (blk.40 = the
#: in-file draft layer, Q4_K; shard 2 = the model's PLE table, which is not in their repo: the pinned Q8_0 table, as the ISTA rows).  THE REPO IS ONE CONSTANT: every row reads KQ_REPO / KQ_REVISION, and every file is
#: pinned by size and SHA-256, so the same files under another repo need only these two lines changed.  KQ_PUBLIC: the repo is private until the makers publish it; while False the four builds are never offered
#: (gsq_hidden says why) and setup takes them only from files already on the disk (--gguf-dir): the released app never downloads from a private repo, and no token is ever used or stored by Strata.
KQ_BUILDS = ("GSQ-RCO-Q3_K_XXS", "GSQ-RCO-Q3_K", "GSQ-RCO-Q3_K_XL", "GSQ-RCO-Q4_K_S")
KQ_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
KQ_REVISION = "fb2076cf859b596140ca665b2f51b4d5ed91568d"     # ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (public; lastModified 2026-12-15T17:29:42.000Z): the four shard-1 files
KQ_PUBLIC = True
KQ_NOT_PUBLIC = "this build is not published yet; it is offered once its makers publish the files"
#: The kquants' own picture reader (mmproj-Qwen4-35B-A3B-BF16.gguf in KQ_REPO): tensor-identical to the pinned Unsloth mmproj-BF16.gguf (same 334 tensors, types, offsets and data bytes; only general.name, the tags and
#: two keys differ, 96 bytes of header).  Never downloaded (the pinned Unsloth file is); accepted where the person already has it (model_scan, --gguf-dir).
KQ_MMPROJ_ALT = ("mmproj-Qwen4-35B-A3B-BF16.gguf", 902_822_048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a")
#: Official Unsloth F16 picture reader (mmproj-F16.gguf in GGUF_REPO at GGUF_REVISION): never downloaded (mmproj-BF16.gguf is), accepted locally where present.
GGUF_MMPROJ_F16_ALT = ("mmproj-F16.gguf", 899_283_200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")
GGUF_BUILD = "UD-Q4_K_XL"                                     # the default GGUF build (the old single name: every caller that names no quant means this one)
GGUF_TITLE = "UD-Q4_K_XL (Unsloth GGUF)"
ALL_BUILDS = BUILDS + GGUF_BUILDS
GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"                   # public Hugging Face, never re-hosted
GGUF_REVISION = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"   # 2026-12-29 Unsloth Dynamic v3.5 update (PLE shard 2 and mmproj byte-identical to 252c8a4e / 85a51187; earlier 252c8a4e and 85a51187 shard 1 files remain accepted locally via GGUF_SHARD1_ALT / GGUF_FILES_EARLIER); setup.py builds the file addresses from the repo, this revision and the path
#: THE per-quant table (all Unsloth rows, including UD-Q8_K_XL, use Dynamic v3.5 GGUF_REVISION e1bd2361; earlier 2026-12-07 252c8a4e and 2026-12-04 85a51187 shard 1 files remain accepted in GGUF_SHARD1_ALT / GGUF_FILES_EARLIER without re-downloading).  Only shard 1 differs per quant: (local name, bytes, sha256 = the HF LFS oid, checked after the download).  `trunk_view` is the
#: size of the prepared trunk view (qwen4_split_gguf) and `pack` the iq_pack output, `extra_gb` the disk the install writes beyond the download (trunk view + pack + the drafter runtime), `vram_min_gib` the
#: card that holds the trunk (below it the rest streams from RAM: a warning, never a block), `top1`/`kl` the golden probe against BF16.  trunk_view for UD-IQ4_XS is an ESTIMATE (not run); every other number was measured.
GGUF_QUANTS = {
    "AD-Uncensored-IQ2_XXS": {"title": "AD-Uncensored-IQ2_XXS (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-IQ2_XXS"], "top1": None, "kl": None,
        "vram_min_gib": 14.8, "extra_gb": 14.6, "ple": "IQ4_NL", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf", 11_619_170_592, "826c0e808837462bef133e96af5e3d32d36ad73d2b55aa73287af796e2ae1597"), "remote": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"},
    "AD-Uncensored-IQ2_XS": {"title": "AD-Uncensored-IQ2_XS (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-IQ2_XS"], "top1": None, "kl": None,
        "vram_min_gib": 15.8, "extra_gb": 15.7, "ple": "IQ4_NL", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf", 12_709_689_632, "ea8aebb0039f5473b6c36191a45b71465df6c14935201aea24a77a38cac508ba"), "remote": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"},
    "AD-Uncensored-IQ3_S": {"title": "AD-Uncensored-IQ3_S (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-IQ3_S"], "top1": None, "kl": None,
        "vram_min_gib": 22.2, "extra_gb": 22.6, "ple": "IQ4_NL", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf", 19_568_091_424, "62aff77b4b3e26b23c6e1e50c3e9eb6f185585a4b9d5f2361789377de966d0dc"), "remote": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"},
    "AD-Uncensored-IQ4_XS": {"title": "AD-Uncensored-IQ4_XS (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-IQ4_XS"], "top1": None, "kl": None,
        "vram_min_gib": 25.1, "extra_gb": 25.6, "ple": "Q5_1", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf", 22_629_933_344, "75b95aff33b71cbe5d90eb971aa3e98864f77eb46bb27321ff096f10f5f51135"), "remote": "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"},
    "AD-Uncensored-Q4_K_M": {"title": "AD-Uncensored-Q4_K_M (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-Q4_K_M"], "top1": None, "kl": None,
        "vram_min_gib": 26.8, "extra_gb": 27.5, "ple": "Q5_1", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf", 24_496_398_624, "0348b2cef11d8364a3c24da4ff85bcedda56e1d2bf32a8c6920f3045b107eb82"), "remote": "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"},
    "AD-Uncensored-Q5_K_M": {"title": "AD-Uncensored-Q5_K_M (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-Q5_K_M"], "top1": None, "kl": None,
        "vram_min_gib": 30.3, "extra_gb": 31.3, "ple": "Q5_1", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf", 28_292_243_744, "59f5ab174851114b90f556ecd40520cbaa04dd2053b5c89bf5bdc78f9cff57bc"), "remote": "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf"},
    "AD-Uncensored-Q6_K": {"title": "AD-Uncensored-Q6_K (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-Q6_K"], "top1": None, "kl": None,
        "vram_min_gib": 34.2, "extra_gb": 35.4, "ple": "Q8_0", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf", 32_381_690_144, "1567876b00be7705c993669d9df6244cf72d26de0f6803975e30d577c119768b"), "remote": "Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf"},
    "AD-Uncensored-Q8_0": {"title": "AD-Uncensored-Q8_0 (AtomicChat GGUF)", "hint": BUILD_ABOUT["AD-Uncensored-Q8_0"], "top1": None, "kl": None,
        "vram_min_gib": 39.6, "extra_gb": 41.2, "ple": "Q8_0", "mtp_in_file": True, "backends": ("cuda",),
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "revision": "c2fc3f679f1b67e461fb304a25985f73804dfbf5",
        "shard1": ("Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf", 38_232_744_224, "66e3792b6bfccd284bc29cf8d59f436e01962caef4c3bb77940f2a4e09c14e98"), "remote": "Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"},
    "UD-Q4_K_XL": {"title": "UD-Q4_K_XL (Unsloth GGUF)", "hint": "the default Unsloth pick", "top1": 0.9769, "kl": 0.0153, "vram_min_gib": 25.4, "extra_gb": 27.0, "trunk_view": 24_125_226_112, "pack": 782_000_000,
                   "shard1": ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 25_096_552_544, "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce")},
    "UD-IQ4_XS": {"title": "UD-IQ4_XS (Unsloth GGUF)", "hint": "faster, fits fully on a 24 GB card", "top1": 0.9705, "kl": 0.0207, "vram_min_gib": 21.4, "extra_gb": 23.0, "trunk_view": 20_000_000_000, "pack": 800_000_000,
                  "shard1": ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20_516_282_464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832")},
    "UD-IQ3_XXS": {"title": "UD-IQ3_XXS (Unsloth GGUF)", "hint": "compact 3-bit Unsloth build, fits whole on 20 GB cards", "top1": 0.9644, "kl": 0.0337, "vram_min_gib": 18.5, "extra_gb": 19.5, "trunk_view": 16_728_177_792, "pack": 819_744_211,
                   "shard1": ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17_301_864_544, "0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4")},
    # 0.2.27 (Q4-UD) / C2: corrected real VRAM hints from GGUF metadata (Section 3: UD-Q5_K_XL 28.0, UD-Q6_K_XL 30.4, UD-Q8_K_XL 38.8, UD-Q4_K_M 24.3).
    "UD-Q5_K_XL": {"title": "UD-Q5_K_XL (Unsloth GGUF)", "hint": "higher quality, fits whole on 32 GB cards", "top1": 0.9792, "kl": 0.0128, "vram_min_gib": 28.0, "extra_gb": 30.0, "trunk_view": 27_130_969_216, "pack": 819_744_320, "ple": "Q5_1",
                   "shard1": ("Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf", 27_838_636_640, "22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3")},
    "UD-Q6_K_XL": {"title": "UD-Q6_K_XL (Unsloth GGUF)", "hint": "near-lossless, fits whole on 32-48 GB cards", "top1": 0.9783, "kl": 0.0122, "vram_min_gib": 30.4, "extra_gb": 32.5, "trunk_view": 29_535_837_312, "pack": 819_744_331, "ple": "Q8_0",
                   "shard1": ("Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", 30_450_999_392, "106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33")},
    # F22: Unsloth Dynamic v3.5 (e1bd2361) for UD-Q8_K_XL; prior v2 (252c8a4e, 40.53 GB) and 85a51187 remain accepted in GGUF_SHARD1_ALT with zero re-download.
    "UD-Q8_K_XL": {"title": "UD-Q8_K_XL (Unsloth GGUF)", "hint": "the highest quality Unsloth publishes", "top1": 0.9797, "kl": 0.0120, "vram_min_gib": 38.8, "extra_gb": 44.5, "trunk_view": 38_811_802_752, "pack": 3_629_897_138, "ple": "Q8_0",
                   "shard1": ("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", 41_651_081_312, "2a199b175fe27557ead317ce53982960ea8c9d507fa35cee965664155fe572de")},
    "UD-Q4_K_M": {"title": "UD-Q4_K_M (Unsloth GGUF)", "hint": "a little smaller than UD-Q4_K_XL", "top1": None, "kl": None, "vram_min_gib": 24.3, "extra_gb": 26.0, "trunk_view": 23_070_448_768, "pack": 819_997_076,
                  "shard1": ("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23_664_328_800, "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433")},
    # ISTA-DASLab's GSQ-RCO files (lane ISTA, 0.1.76; PR #8499's R9700 numbers: engine VRAM with all 10,240 experts 13.2 / 15.2 GiB without the drafter, +0.7 GiB with it).  Row keys the six UD rows do not have:
    #   repo / revision / remote  where shard 1 is (ISTA's repo, the file in its root); shard 2, the picture reader stay Unsloth's (same bytes: the Q8_0 table, mmproj-BF16)
    #   mtp_in_file               the draft layer is blk.40 of shard 1 (tools/qwen4_mtp_rt.py --experts native), no download; mtp_bytes is its runtime on the card (576 MiB)
    #   mtp_patch                 2026-12-07: ISTA-DASLab put Qwen's new draft layer into the files (revision 57c1c9fe; shard1 above is the NEW file).  The draft layer, blk.40, is the last stretch of shard 1, from "offset" to the end of the file, and nothing else changed:
    #                             a file downloaded before (SHA-256 "old_sha256") is brought to the new one by fetching only that stretch (tools/gsq_mtp_patch.py, setup.qwen4_gguf_upgrade_shard1), the whole file checked by its new SHA-256
    #   run_env                   run config "env" entries setup writes for this build only (gguf_run_env): STRATA_SPEC_COST=1 on the IQ2_S and IQ3_S rows (positive on both; mixed on IQ3_XXS: R9700 code -0.8%, 1K prompt -1.6%, 16K prompt -0.9%, so that row has none) (the cost-aware MTP window; serve/server.py applies the config's env over the process environment)
    #   split_args                extra arguments of tools/qwen4_split_gguf.py (the one-line switch for `--iq1s-as-iq1m`: [] = IQ1_S is read natively, which the CUDA and HIP engines of this tree do)
    #   backends                  where the engine takes the file's types (qwen4_intake.BACKEND_LISTS: cuda, hip and sycl (the SYCL port got the IQ2 / IQ1_S kernels of these files in 0.1.78); metal lacks IQ2_XXS/IQ2_XS/IQ2_S down and IQ1_S gate/up)
    #   ple_extra                 more PLE tables the engine reads for this build (ISTA's recommended BF16 table, 40.96 GB; Strata downloads the Q8_0 one)
    # trunk_view / pack / mtp_bytes are MEASURED on the R9700 box (lane ISTA real check, 2026-12-07: trunk views 12,899,605,824 / 15,051,128,128 B, pack 1.8 GB, drafter runtime 497 MB on disk and 545-576 MiB of VRAM); top1 / kl are not measured.
    "GSQ-RCO-IQ2_S": {"title": "GSQ-RCO-IQ2_S (ISTA-DASLab GGUF)", "hint": "ISTA-DASLab's smallest, 2.75 bits per weight, with its own draft layer", "top1": None, "kl": None, "vram_min_gib": 14.0, "extra_gb": 15.5,
                      "trunk_view": 12_899_605_824, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 2.75,
                      "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "57c1c9fe6aeb68330d48cbe970f17e514896ba88", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                      "split_args": [], "metal_split_args": ["--iq1s-as-iq1m"], "run_env": {"STRATA_SPEC_COST": "1"}, "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                      "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13_386_391_840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
                      "remote": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                      "mtp_patch": {"offset": 12_899_599_648, "old_sha256": "69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3"}},
    # GSQ-RCO-Q2_K_XL: ISTA's 3.00 bpw K-quant mix.  A build that was never offered before the Dec-7 files, so there is no old file to patch (no "mtp_patch"); the same file bytes at revision 44ffdcf79f
    # and at 57c1c9fe (checked: LFS oid and size of shard 1 equal).  backends = cuda, hip, sycl: statically supported on all three (its routed types are IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S / IQ3_XXS / Q4_K gate/up and the same down set minus one type); a user has hardware-run it on CUDA (RTX 5070 Ti, engine 0.1.79); no AMD run yet; it was sycl-only (Intel Arc) in Control 0.1.78.
    "GSQ-RCO-Q2_K_XL": {"title": "GSQ-RCO-Q2_K_XL (ISTA-DASLab GGUF)", "hint": "ISTA-DASLab's 3.00 bits per weight K-quant mix, with its own Dec-7 draft layer", "top1": None, "kl": None, "vram_min_gib": 15.0, "extra_gb": 16.5,
                        "trunk_view": 13_976_141_120, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.00,
                        "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "57c1c9fe6aeb68330d48cbe970f17e514896ba88", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                        "split_args": [], "backends": ("cuda", "hip", "sycl"), "ple_extra": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                        "shard1": ("Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf", 14_462_927_136, "a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8"),
                        "remote": "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"},
    "GSQ-RCO-IQ3_XXS": {"title": "GSQ-RCO-IQ3_XXS (ISTA-DASLab GGUF)", "hint": "ISTA-DASLab's 3.25 bits per weight, with its own draft layer", "top1": None, "kl": None, "vram_min_gib": 16.0, "extra_gb": 17.5,
                        "trunk_view": 15_051_128_128, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.25,
                        "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "57c1c9fe6aeb68330d48cbe970f17e514896ba88", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                        "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                        "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15_537_914_144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
                        "remote": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                        "mtp_patch": {"offset": 15_051_121_952, "old_sha256": "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"}},
    # GSQ-RCO-IQ3_S (ISTA's largest build, 3.50 bpw): gate/up IQ3_S 27, IQ3_XXS 7, IQ2_XXS 2, IQ2_S 2, IQ2_XS 1, IQ1_M 1; down IQ3_S 37, IQ3_XXS 2, IQ2_S 1; output Q6_K; no IQ1_S.  Every type is one of the
    # IQ2_S / IQ3_XXS files' (no new type pair for the kernels).  trunk_view = the header's trunk data 16,116,150,784 B + 11,012,928 B of header (as for the other two: an estimate until the first install measures it);
    # vram_min_gib / extra_gb scale from the IQ3_XXS measurement (15.2 GiB engine VRAM with all 10,240 experts; IQ3_S holds about 1.1 GiB more expert bytes).
    "GSQ-RCO-IQ3_S": {"title": "GSQ-RCO-IQ3_S (ISTA-DASLab GGUF)", "hint": "ISTA-DASLab's 3.50 bits per weight, with its own draft layer", "top1": None, "kl": 0.045, "vram_min_gib": 18.0, "extra_gb": 19.5,
                      "trunk_view": 16_127_163_712, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.50,
                      "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "57c1c9fe6aeb68330d48cbe970f17e514896ba88", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                      "split_args": [], "run_env": {"STRATA_SPEC_COST": "1"}, "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "ple_options": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                      "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_613_949_728, "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"),
                      "remote": "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                      "mtp_patch": {"offset": 16_127_157_536, "old_sha256": "8f6eca998b30c253110c9916abcdc6d3ce659e771036feed1d918c92e92beb6e"}},
    # SC117's abliterated builds (ABL_BUILDS): the same sizes, types and layout as ISTA's IQ3_XXS / IQ2_S rows above (checked: shard 1 is the same number of bytes, blk.40 the same Dec-7 draft layer), so their
    # trunk_view / pack / mtp numbers are those rows'.  Pinned at SC117's revision a2172b7e (2026-12-07, after the draft-layer sync); no "mtp_patch": no earlier file of these was ever offered.  Measured by a
    # community tester (issue #9237, RTX 4080 SUPER, IQ3_XXS): refusals on 24 gray-area prompts 14 -> 1, a 45-task check 135/135 like ISTA's, the same speed.  Not measured by the maintainers.
    "GSQ-RCO-IQ3_XXS-abliterated": {"title": "GSQ-RCO-IQ3_XXS uncensored (SC117 GGUF)", "hint": "uncensored: ISTA-DASLab's IQ3_XXS with fewer refusals, by SC117", "top1": None, "kl": None, "vram_min_gib": 16.0, "extra_gb": 17.5,
                            "trunk_view": 15_051_128_128, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.25, "maker": "SC117",
                            "repo": "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF", "revision": "a2172b7ef252d1e0a0b533fe8dfb5d57c03cbc6f", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                            "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "abliterated by SC117 from ISTA-DASLab's GSQ-RCO file (made with GSQ and RCO at IST Austria)",
                            "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf", 15_537_914_144, "8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3"),
                            "remote": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"},
    "GSQ-RCO-IQ2_S-abliterated": {"title": "GSQ-RCO-IQ2_S uncensored (SC117 GGUF)", "hint": "uncensored: ISTA-DASLab's IQ2_S with fewer refusals, by SC117", "top1": None, "kl": None, "vram_min_gib": 14.0, "extra_gb": 15.5,
                          "trunk_view": 12_899_605_824, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 2.75, "maker": "SC117",
                          "repo": "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF", "revision": "a2172b7ef252d1e0a0b533fe8dfb5d57c03cbc6f", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                          "split_args": [], "metal_split_args": ["--iq1s-as-iq1m"], "run_env": {"STRATA_SPEC_COST": "1"}, "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "abliterated by SC117 from ISTA-DASLab's GSQ-RCO file (made with GSQ and RCO at IST Austria)",
                          "shard1": ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf", 13_386_391_840, "e3a5937bda38d3fed42c6897b32abb40c56faf837e9403c5be98881319bd0c38"),
                          "remote": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf"},
    # UkisAI's Swift fine-tune of Qwen4-35B-A3B (released 2026-12-11): the same per-tensor allocation and tensor
    # types as the ISTA rows above, so the same kernels, the same drafter path and the same split; only shard 1
    # differs (100 re-quantized attention tensors) and the repository names it "Swift-". No mtp_patch: the Swift
    # files always carried their draft layer (blk.40), so there is no earlier published file to bring forward.
    "UkisAI-GSQ-RCO-IQ2_S": {"title": "UkisAI-GSQ-RCO-IQ2_S (Swift, UkisAI GGUF)", "hint": "UkisAI's Swift fine-tune, 2.75 bits per weight (community-supported): the smallest, for 16 GB cards, with its own draft layer", "top1": None, "kl": None, "vram_min_gib": 14.0, "extra_gb": 15.5,
                            "trunk_view": 12_899_605_760, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 2.75,
                            "repo": "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "e7d39139c8de44ba535ae9b10c56bfa34870f160", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                            "split_args": [], "metal_split_args": ["--iq1s-as-iq1m"], "run_env": {"STRATA_SPEC_COST": "1"}, "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "fine-tuned by UkisAI on the GSQ-RCO allocation made at IST Austria",
                            "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13_386_391_776, "ede972df797c4b04be5bda5da2061659e2cd2254f02fdad20a13bde3e605c351"),
                            "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"},
    "UkisAI-GSQ-RCO-Q2_K_XL": {"title": "UkisAI-GSQ-RCO-Q2_K_XL (Swift, UkisAI GGUF)", "hint": "UkisAI's Swift fine-tune, 3.00 bits per weight K-quant mix (community-supported): compact mix for 12 to 16 GB cards, with its own draft layer", "top1": None, "kl": None, "vram_min_gib": 15.0, "extra_gb": 16.5,
                            "trunk_view": 13_976_141_056, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.00,
                            "repo": "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "e7d39139c8de44ba535ae9b10c56bfa34870f160", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                            "split_args": [], "backends": ("sycl",), "ple_extra": ("BF16",), "credit": "fine-tuned by UkisAI on the GSQ-RCO allocation made at IST Austria",
                            "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf", 14_462_927_072, "37cf8b02c016857770d81d35972101ca27f08c6a6652ff1df576fdd6610c6ea4"),
                            "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"},
    "UkisAI-GSQ-RCO-IQ3_XXS": {"title": "UkisAI-GSQ-RCO-IQ3_XXS (Swift, UkisAI GGUF)", "hint": "UkisAI's Swift fine-tune, 3.25 bits per weight (community-supported): the best quality of the small builds, with its own draft layer", "top1": None, "kl": None, "vram_min_gib": 16.0, "extra_gb": 17.5,
                            "trunk_view": 15_051_128_064, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.25,
                            "repo": "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "e7d39139c8de44ba535ae9b10c56bfa34870f160", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                            "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "fine-tuned by UkisAI on the GSQ-RCO allocation made at IST Austria",
                            "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15_537_914_080, "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c"),
                            "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"},
    "UkisAI-GSQ-RCO-IQ3_S": {"title": "UkisAI-GSQ-RCO-IQ3_S (Swift, UkisAI GGUF)", "hint": "UkisAI's Swift fine-tune, 3.50 bits per weight (community-supported): the largest, for 24 GB cards or more, with its own draft layer", "top1": None, "kl": None, "vram_min_gib": 18.0, "extra_gb": 19.5,
                            "trunk_view": 16_127_163_648, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.50,
                            "repo": "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "e7d39139c8de44ba535ae9b10c56bfa34870f160", "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                            "split_args": [], "run_env": {"STRATA_SPEC_COST": "1"}, "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "credit": "fine-tuned by UkisAI on the GSQ-RCO allocation made at IST Austria",
                            "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_613_949_664, "b1e11fac9c155611f1815ef5e7c1e5fc375a7864184326e544e711fa6b310de3"),
                            "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"},
    # ISTA-DASLab's kquants (KQ_BUILDS, 0.2.32): repo / revision are KQ_REPO / KQ_REVISION (one place).  Read from the published headers (HTTP ranges, 2026-12-14): data_start 11,006,752 B in all four, blk.40 (the draft
    # layer, Q4_K, 486,792,192 B) is the last stretch of each file.  trunk_view = blk.40's start + 6,176 B, the difference every measured ISTA row shows (an ESTIMATE until an install measures it); vram_min_gib / extra_gb
    # scale from the measured ISTA rows by trunk size; bpw is ISTA's own scale (linear in trunk size: it gives their IQ2_S / IQ3_XXS / IQ3_S labels exactly).  Expert types (gate+up / down): Q3_K_XXS Q2_K / Q2_0 /
    # Q3_K / Q4_K, Q3_K Q3_K / Q2_K / Q2_0 / Q4_K / Q5_K, Q3_K_XL Q3_K / IQ4_XS / Q2_K / Q4_K, Q4_K_S IQ4_XS / Q4_K / Q3_K / Q2_K.  CUDA, HIP and SYCL have kernels for every pair (tools/qwen4_intake.py's tables);
    # Metal: the Q2_K / Q3_K expert kernels were always there, the 0.2.32 Mac engine's host gate takes them (quants-0232 c54d8792fb; an older one refuses the file at load: ENGINE_FEATURE_MIN["metal_kquants"]).  `ple_options`: the PLE tables a person may choose instead of the row's own ("BF16": GGUF_PLE_OPTIONS).
    "GSQ-RCO-Q3_K_XXS": {"title": "GSQ-RCO-Q3_K_XXS (ISTA-DASLab GGUF)", "hint": "ISTA-DASLab's K-quant build, 3.0 bits per weight: small, for 16 GB cards, with its own draft layer", "top1": None, "kl": 0.086, "vram_min_gib": 15.0, "extra_gb": 16.5, "maker": "ISTA-DASLab",
                         "trunk_view": 13_973_740_864, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.00, "repo": KQ_REPO, "revision": KQ_REVISION, "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                         "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "ple_options": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                         "shard1": ("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf", 14_460_526_880, "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe"),
                         "remote": "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf"},
    "GSQ-RCO-Q3_K": {"title": "GSQ-RCO-Q3_K (ISTA-DASLab GGUF)", "hint": "the build ISTA recommends (3.5 bpw K-quant): balanced size and quality, with its own draft layer", "top1": None, "kl": 0.050, "vram_min_gib": 18.0, "extra_gb": 19.5, "maker": "ISTA-DASLab",
                     "trunk_view": 16_127_950_144, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.50, "repo": KQ_REPO, "revision": KQ_REVISION, "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                     "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "ple_options": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                     "shard1": ("Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf", 16_614_736_160, "9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5"),
                     "remote": "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf"},
    "GSQ-RCO-Q3_K_XL": {"title": "GSQ-RCO-Q3_K_XL (ISTA-DASLab GGUF)", "hint": "ISTA-DASLab's K-quant build, 4.0 bits per weight: higher quality, for 20 to 24 GB cards, with its own draft layer", "top1": None, "kl": 0.034, "vram_min_gib": 20.0, "extra_gb": 21.5, "maker": "ISTA-DASLab",
                        "trunk_view": 18_285_919_552, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 4.00, "repo": KQ_REPO, "revision": KQ_REVISION, "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                        "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "ple_options": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                        "shard1": ("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf", 18_772_705_568, "4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad"),
                        "remote": "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf"},
    "GSQ-RCO-Q4_K_S": {"title": "GSQ-RCO-Q4_K_S (ISTA-DASLab GGUF)", "hint": "ISTA's closest to the original (4.5 bpw K-quant): fits whole on 24 GB cards, with its own draft layer", "top1": None, "kl": 0.021, "vram_min_gib": 22.0, "extra_gb": 23.5, "maker": "ISTA-DASLab",
                       "trunk_view": 20_437_597_504, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 4.50, "repo": KQ_REPO, "revision": KQ_REVISION, "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20,
                       "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"), "ple_extra": ("BF16",), "ple_options": ("BF16",), "credit": "made with GSQ and RCO at IST Austria",
                       "shard1": ("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", 20_924_383_520, "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374"),
                       "remote": "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"},
    # Abiray's abliterated GSQ-RCO Q4_K_S (#10494, Apache-2.0): same 911-tensor layout & Dec-7 blk.40 as ISTA's GSQ-RCO-Q4_K_S, with 78 middle-layer tensors (L8-L33) abliterated. Opt-in only.
    "GSQ-RCO-Q4_K_S-abliterated": {"title": "GSQ-RCO-Q4_K_S uncensored (Abiray GGUF)", "hint": "uncensored: ISTA-DASLab's Q4_K_S with fewer refusals, by Abiray", "top1": None, "kl": None, "vram_min_gib": 22.0, "extra_gb": 23.5,
                                   "trunk_view": 20_571_815_296, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 4.50,
                                   "repo": "Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF", "revision": "8146eb9103ec713fe1b0d34d8d3e93a90283e2ff",
                                   "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20, "split_args": [], "backends": ("cuda", "hip", "sycl", "metal"),
                                   "ple_extra": ("BF16",), "ple_options": ("BF16",), "credit": "abliterated by Abiray from ISTA-DASLab GSQ-RCO Q4_K_S",
                                   "shard1": ("Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", 21_058_601_312, "de83b22e482e4c86be8ced560180c8e177bca1e5a4c06b07ba148cc7d8d47c89"),
                                   "remote": "Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"},
    # C1 (Wave 1) / #12233 / #12678: 12 additional verified non-mixed official Unsloth Dynamic v3.5 builds (e1bd2361; UD-IQ1_S/UD-IQ1_M/UD-IQ2_XXS excluded per #11171 mixed gate/up layers).
    "UD-IQ2_XS": {"title": "UD-IQ2_XS (Unsloth GGUF)", "hint": "compact 2-bit Unsloth build", "menu": True, "top1": 0.9401, "kl": 0.0718, "vram_min_gib": 14.6, "extra_gb": 14.5, "ple": "IQ4_NL",
                  "shard1": ("Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", 12_999_819_360, "b8c795d710b3c5c52a2546948237c2816d2b968ac1555ff6e357e85b265fbbad")},
    "UD-IQ2_S": {"title": "UD-IQ2_S (Unsloth GGUF)", "hint": "2-bit Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 15.6, "extra_gb": 15.5, "ple": "IQ4_NL",
                 "shard1": ("Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf", 14_020_075_616, "b3564a9210e118b22a3062d741ab28a8e1038f6a94ae9b8e0ae3217cb368f8c4")},
    "UD-IQ2_M": {"title": "UD-IQ2_M (Unsloth GGUF)", "hint": "2-bit Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 16.5, "extra_gb": 16.5, "ple": "IQ4_NL",
                 "shard1": ("Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf", 15_092_736_096, "8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd")},
    "UD-Q2_K_XL": {"title": "UD-Q2_K_XL (Unsloth GGUF)", "hint": "2-bit K-quant Unsloth build", "menu": True, "top1": 0.9604, "kl": 0.0382, "vram_min_gib": 17.5, "extra_gb": 17.5, "ple": "IQ4_NL",
                   "shard1": ("Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", 16_161_538_144, "ba1ed0ef5fb65487e798b3cda07960e525329a6de4f99370507962f0cf124e70")},
    "UD-IQ3_S": {"title": "UD-IQ3_S (Unsloth GGUF)", "hint": "3-bit Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 19.5, "extra_gb": 19.5, "ple": "IQ4_NL",
                 "shard1": ("Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", 18_365_120_608, "2a4b83f05d1f335012f9dc1368c8ddfc7ab409d4a00361c6fe8931e075be80bf")},
    "UD-Q3_K_XL": {"title": "UD-Q3_K_XL (Unsloth GGUF)", "hint": "3-bit K-quant Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 20.5, "extra_gb": 21.0, "ple": "IQ4_NL",
                   "shard1": ("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", 19_360_743_520, "00a6fed8ad4548162940ba7e112ab9150f416fd452da5b78394bfc043aa9b5be")},
    "UD-IQ4_NL": {"title": "UD-IQ4_NL (Unsloth GGUF)", "hint": "4-bit IQ4_NL Unsloth build (#8340)", "menu": True, "top1": None, "kl": None, "vram_min_gib": 22.5, "extra_gb": 23.0, "ple": "IQ4_NL",
                  "shard1": ("Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf", 21_581_766_752, "4bf992f33edca0846495fd2ca4cf2ebd1bebca039447bebeb0d990d816b6d119")},
    "UD-Q4_K_S": {"title": "UD-Q4_K_S (Unsloth GGUF)", "hint": "4-bit K-quant Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 23.5, "extra_gb": 24.0, "ple": "IQ4_NL",
                  "shard1": ("Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf", 22_655_508_576, "abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080")},
    "UD-Q5_K_S": {"title": "UD-Q5_K_S (Unsloth GGUF)", "hint": "5-bit K-quant Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 26.2, "extra_gb": 27.5, "ple": "Q5_1",
                  "shard1": ("Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf", 25_898_205_792, "e65c5fe755ffb60147fd533a185d310a0a25d09237537dd8081a0d8595401f46")},
    "UD-Q5_K_M": {"title": "UD-Q5_K_M (Unsloth GGUF)", "hint": "5-bit K-quant Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 27.4, "extra_gb": 28.5, "ple": "Q5_1",
                  "shard1": ("Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf", 27_017_822_816, "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d")},
    "UD-Q6_K": {"title": "UD-Q6_K (Unsloth GGUF)", "hint": "6-bit K-quant Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 29.1, "extra_gb": 31.0, "ple": "Q8_0",
                "shard1": ("Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", 29_186_981_984, "803fa804febe849e9a649f688b158fd1aeaf2a47e4a2a73379987f08e8948745")},
    "Q8_0": {"title": "Q8_0 (Unsloth GGUF)", "hint": "8-bit Unsloth build", "menu": True, "top1": None, "kl": None, "vram_min_gib": 37.5, "extra_gb": 40.5, "ple": "Q8_0",
             "shard1": ("Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 38_232_743_776, "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04")},
}
#: the PLE tables an ISTA build also reads (row key "ple_extra"): name -> (bytes, sha256, the path in ISTA's repo).  The engine takes BF16 (engine/src/kernels/ngram.cpp kPleFormats); Strata never downloads it.
GGUF_PLE_EXTRA = {"BF16": ("Qwen4-35B-A3B-ngram-BF16.gguf", 40_960_917_696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49", "ngram/Qwen4-35B-A3B-ngram-BF16.gguf")}
#: ENGINE_FEATURE_MIN["gsq_rco"] is the first engine that has the IQ2_XXS / IQ2_XS / IQ2_S down and IQ1_S gate/up kernels of the GSQ-RCO files (the released 0.1.75.2 refuses their IQ2 downs at start: "layer 0's experts are
#: IQ2_XS/IQ2_S (ggml types 17/22), which this engine has no GPU kernels for").  An engine that is installed and older hides the three builds (gsq_hidden); no engine installed (the install brings the current one) does not.
#: THE PLE table shards (shard 2 of the Unsloth GGUFs), by the table's type: key -> (local name, bytes, sha256 = the HF LFS oid, the repo path).  IQ4_NL is the old shard 2 of the Q2-Q4 quants (the name it always had, so an
#: existing UD-Q4_K_XL install is complete); the Q5_1 table is the Q5_K_{S,M,XL} one and the Q8_0 table the Q6_K / Q6_K_XL / Q8_K_XL / Q8_0 one.  Byte-identical across the quants that share a type: one local name,
#: fetched from the first quant's folder.  The engine's PLE reader takes all three (engine/src/kernels/ngram.cpp kPleFormats); the fit rule counts the bigger table (qwen4_fit.gguf_ple_bytes).
GGUF_PLE_SHARDS = {
    "IQ4_NL": ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
    "Q5_1": ("Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf", 15_360_344_256, "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e", "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf"),
    "Q8_0": ("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e", "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"),
}
GGUF_DEFAULT_PLE = "IQ4_NL"


def gguf_ple_kind(build=None) -> str:
    """The PLE table type of a quant (a key of GGUF_PLE_SHARDS): IQ4_NL unless the row says otherwise."""
    return GGUF_QUANTS.get(build if build in GGUF_QUANTS else GGUF_BUILD, {}).get("ple", GGUF_DEFAULT_PLE)


#: 0.2.32 (owner): the PLE table a person may CHOOSE in place of a build's own one, on the rows that name it in "ple_options" (the kquants and GSQ-RCO-IQ3_S).  The table is the model's own (any Qwen4-35B-A3B
#: GGUF reads any of them); BF16 is the checkpoint's values at full precision: ISTA-DASLab's ngram/Qwen4-35B-A3B-ngram-BF16.gguf (GGUF_PLE_EXTRA["BF16"]: name, bytes, sha256, path) from their PUBLIC repo at this
#: revision.  `role`: the file role setup fetches it under (beside "shard2", the build's own table).  `mirrors`: other (repo, revision, path) that hold the SAME bytes (same size and SHA-256; a .part is continued
#: across them); none yet.  The engine reads BF16 on every backend (engine/src/kernels/ngram.cpp kPleFormats); no engine gate.
GGUF_PLE_OPTIONS = {"BF16": {"role": "ple_bf16", "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "revision": "57c1c9fe6aeb68330d48cbe970f17e514896ba88", "mirrors": ()}}
#: the run config's key for the choice, and the words of the choice (setup --ple default|bf16, the Terminal menu, the app's Models page): "default" = the build's own table, "bf16" = the full-precision one.
#: A config without the key means "default".  Changing it downloads only the table that is missing; the other one stays on the disk (Strata never deletes a model file by itself).
PLE_CHOICE_KEY = "qwen4_ple"
PLE_CHOICES = ("default", "bf16")
PLE_CHOICE_KIND = {"bf16": "BF16"}
PLE_CHOICE_LABELS = {"default": "Standard word table", "bf16": "Full-precision word table"}
#: THE one line of what the full-precision table buys (coordinator-approved text, 2026-12-14).  Measured (golden KL against BF16, lane QUANTS): GSQ-RCO-Q4_K_S 0.02146 with the Q8_0 table, 0.02033 with BF16 on CUDA (-5.3%; -1.6% on HIP)
#: GSQ-RCO-Q3_K_XXS 0.0982 / 0.0991 (no change).  One string: change it here when new builds are measured.
PLE_BF16_LINE = "Slightly closer to the original model on the larger builds (up to a few percent on Q4_K_S), no change on the smallest."
PLE_CHOICE_HINT = PLE_BF16_LINE
#: one plain line when this PC cannot keep the BF16 table in memory (the fit rule's "drive" with that table): it still runs, the table is read from the disk.  Recommend and warn, never hide or force.
#: Measured (lane QUANTS): read from the SSD, decoding is unchanged and reading a 1K-4K prompt is 21-23% slower; kept in RAM the table adds about 18 GB of RSS.  Never on a Mac: the Mac engine always reads
#: the table from the SSD and the M5 Max shows no cost (Q4_K_S decode 115 / 114 tok/s, prompt 3,206 / 3,028 tok/s).
PLE_BF16_STREAM_LINE = "On this PC it is read from the disk: replies start a little slower."


def gguf_ple_options(build=None) -> tuple:
    """The PLE tables a person may choose for this build (keys of GGUF_PLE_OPTIONS), () for a build without the choice."""
    return tuple(k for k in (GGUF_QUANTS.get(build, {}).get("ple_options") or ()) if k in GGUF_PLE_OPTIONS)


def gguf_ple_choice(build=None, word=None) -> str:
    """The choice a word means for this build: "bf16" when asked ("bf16" / "BF16") and the build offers it, else "default" (an empty word, "default", "q8_0", or a build without the choice)."""
    w = str(word or "").strip().lower()
    return w if w in PLE_CHOICE_KIND and PLE_CHOICE_KIND[w] in gguf_ple_options(build) else "default"


def gguf_ple_role(build=None, choice=None) -> str:
    """The file role of the PLE table this build runs with for the choice: "shard2" (its own table) or the option's role ("ple_bf16")."""
    c = gguf_ple_choice(build, choice)
    return GGUF_PLE_OPTIONS[PLE_CHOICE_KIND[c]]["role"] if c != "default" else "shard2"


def ple_download_extra_bytes(build, choice, have) -> int:
    """THE figure of what choosing word table `choice` changes the download by (the app's option and total, the TUI notice and Download list, setup's question and line all use it): setup fetches
    the chosen table INSTEAD of the build's own (install_qwen4_gguf's roles), so it is the chosen table's size minus the build's own, each counted only when `have(role)` says it is not on the disk
    yet.  Negative when the chosen one is there and the build's own is not; 0 for the build's own table or a build without the choice."""
    role = gguf_ple_role(build, gguf_ple_choice(build, choice))
    if role == "shard2":
        return 0
    files = gguf_files(build)
    return (0 if have(role) else int(files[role][1])) - (0 if have("shard2") else int(files["shard2"][1]))


def ple_have_in(build, dirs):
    """`have(role)` for ple_download_extra_bytes: the role's file in one of `dirs` (or its ngram/) at its pinned size."""
    def have(role) -> bool:
        name, size = gguf_files(build)[role][:2]
        name = str(name).rsplit("/", 1)[-1]
        for d in dirs:
            if not d:
                continue
            for p in (Path(d) / name, Path(d) / "ngram" / name):
                try:
                    if p.is_file() and p.stat().st_size == size:
                        return True
                except OSError:
                    pass
        return False
    return have


def ple_have_own(build, dirs):
    """`have(role)` for the person's own folders: ple_have_in, and for the build's own table (shard 2) also the names setup's own-folder lookup takes (setup.qwen4_gguf_own_file): another quant's
    file 2 of 2, ISTA's link name, the n-gram tables."""
    plain = ple_have_in(build, dirs)

    def have(role) -> bool:
        if plain(role):
            return True
        if role != "shard2":
            return False
        names = {n for n, _b, _s in gguf_ple_files_of(build)} | {"Qwen4-35B-A3B-ngram-Q8_0.gguf"}
        for d in dirs:
            if not d:
                continue
            try:
                if any(p.is_file() for p in Path(d).glob("Qwen4-35B-A3B-*-00002-of-00002.gguf")) or any(p.is_file() for p in Path(d).glob("Swift-Qwen4-35B-A3B-*-00002-of-00002.gguf")):
                    return True
                if any((Path(d) / n).is_file() or (Path(d) / "ngram" / n).is_file() for n in names):
                    return True
            except OSError:
                pass
        return False
    return have


def ple_extra_words(extra_bytes: int, total_bytes: int | None = None) -> str:
    """The option's download words, never below +0.  With the standard choice's download total (`total_bytes`), the extra is the difference of the two totals as they are SHOWN (whole GB), so
    the numbers a person sees add up (the coordinator, 12-15: 39 -> 59 GB beside "+19"); the app does the same (lib/qwen4.ts wordTableShownExtra)."""
    if total_bytes is None:
        return f"+{max(0, extra_bytes) / 1e9:.0f} GB download"
    whole = lambda b: int(round(max(0, b) / 1e9, 1) + 0.5)                  # as the app shows a total: Control's figure to 0.1 GB, then whole GB half up (Math.round)
    shown = whole(total_bytes + extra_bytes) - whole(total_bytes)
    return f"+{max(0, shown)} GB download"


def ple_choice_words(build=None) -> list[dict]:
    """The choice as the Terminal menu and the app list it: [{id, label, kind, bytes}] (the build's own table first), [] for a build without the choice."""
    if not gguf_ple_options(build):
        return []
    own = GGUF_PLE_SHARDS[gguf_ple_kind(build)]
    out = [{"id": "default", "label": PLE_CHOICE_LABELS["default"], "kind": gguf_ple_kind(build), "bytes": int(own[1])}]
    for word, kind in PLE_CHOICE_KIND.items():
        if kind in gguf_ple_options(build):
            out.append({"id": word, "label": PLE_CHOICE_LABELS[word], "kind": kind, "bytes": int(GGUF_PLE_EXTRA[kind][1])})
    return out
#: the files every quant shares, by role -> (local name, bytes, sha256).  Shard 2 (the PLE / n-gram table, IQ4_NL) is BYTE-IDENTICAL in all three quants: ONE local name and one download per folder (it keeps the
#: name it always had, so an existing UD-Q4_K_XL install is already complete); the picture reader is one file at the repo root; `mtp` is Unsloth's optional sidecar (the drafter is built, see GGUF_MTP_CHAIN).
#: `shard1` here is the DEFAULT build's (the old single-build name; gguf_files(build) swaps in another quant's).
GGUF_FILES = {
    "shard1": GGUF_QUANTS[GGUF_BUILD]["shard1"],
    "shard2": ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),     # the PLE / n-gram table (IQ4_NL), the same bytes in every quant
    "mtp": ("mtp-Qwen4-35B-A3B-Q8_0.gguf", 2_006_805_984, "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"),
    "mmproj": ("mmproj-BF16.gguf", 902_822_144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"),
}
#: earlier published Unsloth GGUF hashes (2026-12-04, HF rev 85a51187 / mirror rev 0cf55b45) whose bytes changed under the SAME file name and size when Unsloth updated blk.40 on 2026-12-07 (rev 252c8a4e).
#: For Unsloth builds, qwen4_split_gguf.py drops blk.40.* and the drafter comes from HF_REVISION, so blk.0..39 is byte-identical and an earlier shard 1 is accepted without re-downloading 17-40 GB.
GGUF_FILES_EARLIER = {
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": ("c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",),
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": ("513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",),
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf": ("5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb",),
    "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf": ("763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a",),
    "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf": ("078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d",),
    "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf": ("fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7",),
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": ("e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76",),
    "mtp-Qwen4-35B-A3B-Q8_0.gguf": ("397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89",),
}
#: #12233: alternate published Unsloth shard-1 pins (bytes, sha256) accepted for already-downloaded local files without re-downloading.
#: Includes pre-v3.5 (2026-12-07 rev 252c8a4e and 2026-12-04 rev 85a51187) pins for all builds updated to Dynamic v3.5 (e1bd2361),
#: including UD-Q8_K_XL (primary download at v3.5 e1bd2361; prior 252c8a4e / 85a51187 local files accepted without re-downloading).
GGUF_SHARD1_ALT: dict[str, tuple[tuple[int, str], ...]] = {
    "UD-Q4_K_XL": (
        (24_719_106_144, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
        (24_719_106_144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
    ),
    "UD-IQ3_XXS": (
        (17_214_963_808, "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"),
        (17_214_963_808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb"),
    ),
    "UD-Q8_K_XL": (
        (40_530_169_952, "30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8"),
        (40_530_169_952, "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7"),
    ),
    "UD-IQ2_XS": (
        (12_954_108_000, "790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155"),
    ),
    "UD-Q2_K_XL": (
        (16_161_538_144, "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406"),
    ),
    "UD-IQ3_S": (
        (18_288_935_008, "f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b"),
    ),
    "UD-Q3_K_XL": (
        (19_360_743_520, "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810"),
    ),
    "UD-Q6_K": (
        (29_186_981_984, "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a"),
    ),
}
#: where a file is in the repo (the local name is the last part: every file lands beside the others).  Shard 2 is fetched from the UD-Q4_K_XL folder for every quant (identical bytes, one local name).
GGUF_REMOTE = {"shard1": GGUF_BUILD + "/" + GGUF_FILES["shard1"][0], "shard2": GGUF_BUILD + "/" + GGUF_FILES["shard2"][0], "mtp": "MTP/" + GGUF_FILES["mtp"][0], "mmproj": GGUF_FILES["mmproj"][0]}
#: extra disk the install needs beyond the download of the default build (see GGUF_QUANTS[...]["extra_gb"]): the trunk view 24.1 GB, the pack 0.78 GB and the MTP runtime
GGUF_INSTALL_EXTRA_GB = GGUF_QUANTS[GGUF_BUILD]["extra_gb"]
GGUF_TRUNK_VIEW = "trunk40.gguf"                             # written by tools/qwen4_split_gguf.py beside the shards
GGUF_MTP_RT = "mtp-rt"                                       # the drafter runtime the engine reads (built at install by the BF16 route below)
#: THE drafter of the GGUF build (#7779's BF16 route, owner 2026-12-04): built at install from the public Qwen repo at the PINNED revision (HF_REVISION), only the `mtp.*` tensors by range requests (resumable, never
#: R2): tools/mtp_fetch.py fetch -> tools/mtp_pack.py --experts q8_0 -> tools/mtp_rt.py -> <folder>/mtp-rt (923 MiB).  K of `--spec K` is 3 on every card (qwen4_fit.MTP_SPEC_DEFAULT).  Unsloth's 1.95 GB MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf is no longer downloaded.
MTP_REPO = "Qwen/Qwen4-35B-A3B"                              # the public repo (setup.py makes the URL: <host>/<repo>/resolve/<HF_REVISION>/)
GGUF_MTP_CHAIN = ("tools/mtp_fetch.py", "tools/mtp_pack.py", "tools/mtp_rt.py")
#: the GSQ-RCO builds' drafter (GGUF_QUANTS[...]["mtp_in_file"]): blk.40 of shard 1, packed as it is (Q4_K, 576 MiB on the card): tools/qwen4_mtp_rt.py --gguf <shard 1> --out <folder>/mtp-rt-blk40 --experts native, then the
#: draft vocabulary (setup.refresh_draft_vocab).  Its own folder name: the BF16-route runtime of the Unsloth builds (mtp-rt) is another drafter and stays what it is.
GGUF_MTP_RT_FILE = "mtp-rt-blk40"
GGUF_MTP_RT_SIDECAR = "mtp-rt-sidecar"
MTP_SIDECAR_ENV = "STRATA_QWEN4_MTP_SIDECAR"
MTP_SIDECAR_CONFIG_KEY = "qwen4_mtp_sidecar"
MTP_SIDECAR_KINDS = ("rt", "gguf", "safetensors", "strata")
GGUF_MTP_FILE_TOOL = "tools/qwen4_mtp_rt.py"
GGUF_MTP_WORKDIR = "mtp-bf16"                                # the fetched tensors and the packed GGUF: temporary, removed once the runtime is built
GGUF_MTP_PACKED = "mtp-q8_0.gguf"
MTP_SPEC_CONFIG_KEY = "qwen4_mtp_spec"                       # the run config's K of `--spec K` (an int; setup and the launcher write it from the card, serve uses it, default 3)
MTP_MIN_P_CONFIG_KEY = "qwen4_mtp_min_p"                     # the run config's `--spec-min-p` with the drafter (a number in [0, 1]; setup writes none, default 0.5)
MTP_Q4_CONFIG_KEY = "qwen4_mtp_q4"                           # the run config's `--mtp-q4` word for the GGUF build's drafter (head | proj | all; setup writes none, SYCL keeps its measured pair)
MTP_DRAFT_VOCAB_CONFIG_KEY = "qwen4_draft_vocab"             # the run config's draft-vocabulary subset name for the drafter (en | latin | cjk | fr | cyrillic | arabic: drafting.VOCAB_FILES; setup writes none)
GGUF_SPLIT_TOOL = "tools/qwen4_split_gguf.py"
GGUF_MTP_TOOL = "tools/mtp_qwen4_rt.py"
GGUF_PACK_NAME = "pack-UD-Q4_K_XL"                           # the iq_pack output folder of the default build (data/packs/<tag>), the engine's --pack; gguf_pack_name(build) for the others
GGUF_PROFILE_FILE = "expert-profile-40x256.bin"              # a uniform 40-layer x 256-expert STRP profile (write_uniform_profile): tools/make_profile.py is hard-wired to 48 layers
#: the engine's start flags that Q4-GGUF ran the real model with (strata --serve --pack P --native T --native-dense-gguf T --ple-gguf SHARD2 --expert-profile F --expert-cache auto --prefill 4096
#: --max-context N --kv fp16 --vram-reserve-mib 512 --spec 2).  A native pack needs --spec >= 2 even for plain decode.  With MTP: --mtp <rt> --spec 4 --spec-min-p 0.5 in place of --spec 2.
GGUF_RUN_ARGS = ["--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512"]
HALO_GGUF_RUN_ARGS = ["--expert-cache", "auto", "--prefill", "auto", "--vram-reserve-mib", "512"]


#: R9700-DEC (0.2.34): the GGUF builds (GSQ-RCO, the K-quants, Unsloth UD) grow their K/V with the chat (--kv-grow) on HIP where the main route's .strata tiers do
#: (hip_main_kv_grow: Windows), without --kv-resident N (which turns --kv-grow off).  CUDA keeps the streamed K/V (--kv-resident at 64K+) for now: on an RTX 5070 Ti the
#: elastic or the whole 128K K/V decoded 14-24 % slower than --kv-resident 32768 at 0-16K (an engine item for 0.2.35); on an R9700 the elastic K/V is the fastest.  Before, no GGUF start had it on any backend, so the K/V took the whole --max-context up front (890M, GSQ-RCO-IQ3_S: 131072 against
#: 32768 cost prompt -7 %, writing -8 to -17 %).  The engine keeps it off by itself where it cannot run (no expert profile, --kv-resident N at 64K+, a layer split, --batch).
GGUF_KV_GROW_BACKENDS: tuple = ()
#: ... and on HIP only the TESTED card class: the Radeon 890M (gfx1150, UMA, Windows), GSQ-RCO-IQ3_S at 131072: prompt x1.15 / x1.37 at 4K / 16K, writing x1.11 / x1.14 / x1.13
#: at 0 / 4K / 16K against the 0.2.33 start.  A discrete R9700 (gfx1201, Windows), GSQ-RCO-Q4_K_S (fits, 10240 slots): writing x0.77 (0.1.83 engine) / x0.83 (lane-cell
#: scorer off) at 16K against --kv-resident 32768, prompt x1.05 (an engine item for 0.2.35: the GGUF route's elastic K/V at depth; the .strata main route on the same card
#: has no such cost), so discrete cards keep the 0.2.33 start.  Strix Halo (gfx1151) and the other integrated chips keep it too until each has its own A/B.
GGUF_KV_GROW_HIP_ARCHS = ("gfx1150",)


def gguf_kv_grow(backend=None, platform=None, *, archs=None) -> bool:
    """True where a GGUF build starts with --kv-grow: GGUF_KV_GROW_BACKENDS, and hip where hip_main_kv_grow says so (Windows) and every deciding HIP card (integrated chips
    beside a card with memory of its own left out, as hip_main_default does) is of GGUF_KV_GROW_HIP_ARCHS.  No card read: False.  Never raises."""
    be = str(backend or "cuda").strip().lower()
    if be in GGUF_KV_GROW_BACKENDS:
        return True
    if be != "hip" or not hip_main_kv_grow(platform):
        return False
    try:
        found = _hip_archs_detected(archs)
        try:
            from strata_control.engine_component import HIP_IGPU_ARCHS as igpu
        except Exception:                                    # noqa: BLE001
            igpu = ()
        found = [a for a in found if a not in igpu] or found
        return bool(found) and all(a in GGUF_KV_GROW_HIP_ARCHS for a in found)
    except Exception:                                        # noqa: BLE001
        return False


def _with_kv_grow(args: list[str]) -> list[str]:
    """`args` with --kv-grow before --prefill (appended when there is none); unchanged when it is there."""
    if "--kv-grow" in args:
        return list(args)
    i = args.index("--prefill") if "--prefill" in args else len(args)
    return list(args[:i]) + ["--kv-grow"] + list(args[i:])


def gguf_run_args(backend=None, *, env: dict | None = None, archs=None, platform=None) -> list[str]:
    """The GGUF build's run flags: `GGUF_RUN_ARGS` everywhere; under `STRATA_HALO_Q4=1` on HIP Strix Halo (`gfx1151`), `--prefill auto` replaces `--prefill 4096`;
    --kv-grow where gguf_kv_grow says so."""
    base = list(HALO_GGUF_RUN_ARGS) if halo_q4_active(backend or "cuda", env=env, archs=archs) else list(GGUF_RUN_ARGS)
    return _with_kv_grow(base) if gguf_kv_grow(backend, platform, archs=archs) else base
GGUF_PLAIN_SPEC = ["--spec", "2"]
GGUF_SPEC_MIN_P = "0.5"                                      # `--spec-min-p` with --mtp <rt>; K is qwen4_fit.mtp_spec_k(card) and the config's qwen4_mtp_spec (default 3)
GGUF_SPEC_DEFAULT_K = 3


def gguf_spec_args(k=None, min_p=None) -> list[str]:
    """The speculative flags of the GGUF build with the drafter: `--spec K --spec-min-p P` (P the config's qwen4_mtp_min_p when it is a number in [0, 1], else the 0.5 default)."""
    p = float(min_p) if isinstance(min_p, (int, float)) and not isinstance(min_p, bool) else None
    word = f"{p:g}" if p is not None and 0.0 <= p <= 1.0 else GGUF_SPEC_MIN_P
    return ["--spec", str(int(k) if k else GGUF_SPEC_DEFAULT_K), "--spec-min-p", word]
GGUF_ABOUT = "Unsloth's UD-Q4_K_XL GGUF of the model, community-supported (the same engine reads it); setup prepares it for the engine, which takes a few minutes"


# ---- the Mac install of the .strata tiers (Q4-METAL, INT #36): the tier's dense half is converted to a qwen4exp GGUF, the routed experts stay in the .strata (read through the key qwen4exp.strata_experts),
#: and the engine is `strata` (Metal).  Everything is made once, under the tier's own folder D = <models>/qwen4-35b-a3b/metal/<tier>/:
#:   D/<Tier>.gguf            qwen4_strata_to_gguf.py --strata <Tier>.strata --hf-dir D/hf --ple-gguf <PLE> --out D/<Tier>.gguf   (the .strata must stay where it is: its path is in the GGUF)
#:   D/mtp/mtp-q2_0.gguf      qwen4_mtp_strata_to_gguf.py --strata MTP.strata --out D/mtp/mtp-q2_0.gguf   and the folder D/mtp/rt (the engine reads the GGUF next to the rt folder it is given)
#:   D/pack/                  iq_pack.py --gguf D/<Tier>.gguf --out D/pack --compat-bf16, then qwen4_strata_pack_fix.py D/pack
#:   D/profile.bin            the neutral 40 x 256 expert profile (the same STRP bytes as write_uniform_profile)
#:   D/hf/                    the layout the converter reads: tokenizer-compat/{tokenizer.json, tokenizer_config.json, chat_template.jinja} and generation_config.json
#:   D/vision/mmproj-Qwen4-35B-A3B-Vision.gguf   qwen4_vision_strata_to_gguf.py --strata Qwen4-35B-A3B-Vision.strata --out <that file> (about 1 s, 0.9 GB, tensor-identical to Unsloth's mmproj-BF16.gguf, so the
#:                            existing picture reader takes it: the config's "vision" section {exe: strata-vision, mmproj, model: D/<Tier>.gguf, gpu: true} and a bare --vision in the engine args)
METAL_TOOLS = {"to_gguf": "tools/qwen4_strata_to_gguf.py", "mtp_to_gguf": "tools/qwen4_mtp_strata_to_gguf.py", "pack_fix": "tools/qwen4_strata_pack_fix.py", "iq_pack": "tools/iq_pack.py",
               "vision_to_gguf": "tools/qwen4_vision_strata_to_gguf.py"}
METAL_VISION_GGUF = "mmproj-Qwen4-35B-A3B-Vision.gguf"
METAL_SUBDIR = "metal"                                       # <models>/qwen4-35b-a3b/metal/<tier>/
METAL_MTP_GGUF = "mtp-q2_0.gguf"
METAL_PROFILE_FILE = "profile.bin"
#: the engine's start line on a Mac (Q4-METAL): strata --pack D/pack --native D/<Tier>.gguf --native-dense-gguf D/<Tier>.gguf --ple-gguf <PLE> --expert-profile D/profile.bin --expert-cache 64
#: --mmap-experts --prefill auto --spec 2 [--mtp D/mtp/rt] --max-context N; the environment below is part of the recipe (measured on an M5 Max).
METAL_RUN_ARGS = ["--expert-cache", "64", "--mmap-experts", "--prefill", "auto"]
METAL_SPEC_ARGS = ["--spec", "2"]
METAL_ENV = {"STRATA_METAL_STREAM": "0", "STRATA_HC_Q8": "0", "STRATA_PREFILL_CPU_SHARE": "0"}
#: the tokenizer files the converter reads, by name, and where each sits in its HF directory (the repo's tokenizer/ folder is flat, the converter wants tokenizer-compat/ for three of them)
HF_DIR_LAYOUT = {"tokenizer.json": "tokenizer-compat/tokenizer.json", "tokenizer_config.json": "tokenizer-compat/tokenizer_config.json",
                 "chat_template.jinja": "tokenizer-compat/chat_template.jinja", "generation_config.json": "generation_config.json"}


def strip_conversion_subdir(folder, build: str | None = None, *, subdirs: tuple[str, ...] | None = None) -> Path:
    """#12220: unwind any trailing `main/<tier>` or `metal/<tier>` (including `main/<tier>-<source_id>`)
    conversion directory segments so re-preparing an already-converted config never nests
    `main/balanced/main/balanced`."""
    p = Path(folder)
    tiers = {b.lower() for b in BUILDS}
    if build:
        tiers.add(str(build).strip().lower())
    sub_set = {s.lower() for s in (subdirs if subdirs is not None else (MAIN_SUBDIR, METAL_SUBDIR))}
    while True:
        parent = p.parent
        if parent == p:
            break
        leaf = p.name.lower()
        tier_match = leaf in tiers or any(leaf.startswith(t + "-") for t in tiers)
        if parent.name.lower() in sub_set and tier_match:
            grand = parent.parent
            if grand == parent:
                break
            p = grand
        else:
            break
    return p


def metal_paths(models_folder, build: str) -> dict:
    """Every file of the Mac install of one tier, as paths: {"dir", "gguf", "pack", "profile", "mtp_dir", "mtp_gguf", "mtp_rt", "hf"}."""
    d = strip_conversion_subdir(models_folder, build) / METAL_SUBDIR / build.lower()
    return {"dir": d, "gguf": d / (build + ".gguf"), "pack": d / "pack", "profile": d / METAL_PROFILE_FILE, "mtp_dir": d / "mtp", "mtp_gguf": d / "mtp" / METAL_MTP_GGUF,
            "mtp_rt": d / "mtp" / "rt", "hf": d / "hf", "vision_dir": d / "vision", "mmproj": d / "vision" / METAL_VISION_GGUF}


def metal_engine_args(paths: dict, ple, ctx=None, vision: bool = False, loop=None, build=None) -> list[str]:
    """The engine's arguments of a .strata tier on a Mac: the converted GGUF as trunk and dense half, the pack, the PLE table, the neutral profile, `--spec 2`.  The MTP runtime is NOT here: it is the run
    config's `qwen4_mtp` key (serve adds `--mtp <rt>` at the start, so Auto / On / Off decide).  NEVER a `--kv`: the Metal window keeps the K/V cache in int8 only and ignores the flag (Q4-METAL).
    `vision`: the bare `--vision` (the picture reader itself is the config's "vision" section, metal_vision_section), like the GGUF build and Flash-Next."""
    out = ["--pack", str(paths["pack"]), "--native", str(paths["gguf"]), "--native-dense-gguf", str(paths["gguf"]), "--ple-gguf", str(ple), "--expert-profile", str(paths["profile"]), *METAL_RUN_ARGS,
           *METAL_SPEC_ARGS]
    if loop:                                                  # Loop (2 steps): `--loop-adapter F --loop-passes 2 --loop-coda compact|universal`; MTP stays on with it on Metal
        out += loop_engine_args(loop, build, "metal")
    if vision:
        out += ["--vision"]
    if ctx:
        out += ["--max-context", str(qwen4_fit.clamp_context(build, ctx))]        # the .strata tiers: up to qwen4_fit.MAX_CONTEXT_STRATA
    return out


def metal_vision_section(reader, paths: dict, max_tokens: int) -> dict:
    """The run config's "vision" section of a Mac tier: the picture reader program `strata-vision` of the engine package, the mmproj converted from Vision.strata, the converted model (opened vocab-only)
    and the Metal tower on (`gpu`: true is the Mac build's default)."""
    return {"exe": str(reader), "mmproj": str(paths["mmproj"]), "model": str(paths["gguf"]), "gpu": True, "max_tokens": int(max_tokens)}


# ---- the main-engine (`strata`) route for `.strata` tiers on CUDA / HIP / SYCL (every tier since 0.2.34; the engine declares capability "strata_on_main") ----
#: Everything is prepared once under D = <models>/qwen4-35b-a3b/main/<tier>/:
#:   D/<Tier>.gguf            qwen4_strata_to_gguf.py (Q4S_ROT=0, un-rotated dense GGUF + qwen4exp.strata_experts pointing at <Tier>.strata)
#:   D/pack/                  iq_pack.py --compat-bf16, then qwen4_strata_pack_fix.py D/pack --q4s --strata <Tier>.strata (native_experts.txt v6)
#:   D/profile.bin            calibrated hot-expert STRP v1 profile (CALIBRATED_PROFILE_FILE or .strata expert_hot_order, uniform fallback)
#:   D/mtp/rt/                qwen4_mtp_strata_rt.py --strata MTP.strata --out D/mtp/rt (dense.bin/dense.txt + experts.txt format=q4s, zero experts.bin copy)
#:   D/vision/mmproj-...gguf  qwen4_vision_strata_to_gguf.py --strata Vision.strata --out D/vision/mmproj-Qwen4-35B-A3B-Vision.gguf
MAIN_SUBDIR = "main"
MAIN_TOOLS = {**METAL_TOOLS, "mtp_rt": "tools/qwen4_mtp_strata_rt.py"}
MAIN_ENV = {"STRATA_PREFILL_CPU_SHARE": "auto"}
MAIN_RUN_ARGS = ["--ple-io", "direct", "--expert-cache", "auto", "--kv-grow", "--prefill", "4096"]
#: AMD-ONE item 6 (0.2.33): the hip main route starts WITHOUT --kv-grow.  With it, starts on an RX 7900 XT ended with a GPU memory fault ("hipMemMap failed: an illegal
#: memory access"): 1 run in 33 at the default grow step, 1 to 4 runs in 15 when the K/V grows often (STRATA_KV_GROW_INIT=1024 STEP=512): the first write into a K/V chunk the
#: engine has just mapped (hipMemMap + hipMemSetAccess both succeeded) faults, the same symptom engine/src/core/layer.cpp documents on the R9700.  Not a race (it stays with
#: AMD_SERIALIZE_KERNEL=3 / AMD_SERIALIZE_COPY=3), not the trim, the expert cache's adapt or the SDMA engine, and no in-engine workaround tried cured it (map every pool first,
#: set access again, device syncs): a ROCm virtual-memory issue.  Without --kv-grow: 0 faults in 27 runs.  The price (the K/V is allocated for the whole context up front, so
#: the expert cache is smaller): R9700 Ultra decode x0.934, prompt x0.92 (10079 against 10240 expert slots); Strix Halo Ultra decode x1.011, 4K prompt x0.961; RX 7900 XT Compact equal.
HIP_MAIN_NO_KV_GROW = True
#: R9700-DEC (0.2.34): Windows keeps --kv-grow on the hip main route.  On a Windows R9700 (driver 32.0.31044.16, the desktop on the card) the elastic K/V grew and gave its
#: slots back in 16 of 16 fresh starts (short -> 16K -> short -> 32K -> short -> 4K, Ultra, also with STRATA_KV_GROW_INIT=1024 STEP=512), and in 10 of 10 on a Radeon 890M
#: (GFX1150, up to 30K), no fault; Ultra decode d0 / d4k 162.6 / 166.9 against 150.8 / 154.8 tok/s (9011 against 8262 expert slots), golden within margins (top-1 0.97760
#: against 0.97726, KL 0.015011 against 0.015325).  Every Windows hip main-route card gets it (no per-arch rule).
HIP_MAIN_KV_GROW_PLATFORMS = ("win32",)
#: R9700-DEC (0.2.34): Linux gets it back on the TESTED class only, and only with an engine that has the Linux HIP grow order (components 0.1.84: layer.cpp pool_grow zeroes only the
#: arrays that must start at zero; generate.cpp kvg_ensure syncs and uploads the expert residency table before the expert chunks are unmapped).  RX 7900 XT (gfx1100), Balanced, AMD-ONE
#: argv, fresh starts of p4k x4 + p16k x4: the 0.1.83 engine faulted in 5 of 30 starts, the fixed engine in 0 of 30 (three blocks of 10, the real gfx1100 build).  Speed, the
#: same card and tier, 3 interleaved rounds, the K/V up front (as Linux ran before) against --kv-grow: 4K prompt 1839.3 -> 1925.4 tok/s (x1.047), decode at the start of a chat
#: 73.1 -> 81.6 (x1.116), at 16K 99.2 -> 97.9 (x0.987: the grown K/V has taken expert slots back, the owner's "when the K/V rises the experts decrease").
#: Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102) only: Strix Halo on Linux (gfx1151, hipMemUnmap #7884), the R9700 on Linux (gfx1200 / gfx1201) and RDNA2 stay without --kv-grow
#: until they are tested.  A 0.1.83 engine never gets it (the fault is in that engine).
HIP_LINUX_KV_GROW_ARCHS = ("gfx1100", "gfx1101", "gfx1102")
MAIN_SPEC_ARGS = ["--spec", "2"]


def hip_main_kv_grow(platform=None) -> bool:
    """True where the hip main route starts with --kv-grow on every card (HIP_MAIN_KV_GROW_PLATFORMS; `platform` is sys.platform when not given)."""
    return (platform or sys.platform) in HIP_MAIN_KV_GROW_PLATFORMS


def hip_linux_main_kv_grow(platform=None, *, archs=None, components=None) -> bool:
    """Linux: does the hip main route start with --kv-grow?  True only when every deciding HIP card (integrated chips beside a card with memory of its own left out, as
    hip_main_default does) is of HIP_LINUX_KV_GROW_ARCHS and the installed engine has the Linux HIP grow order (ENGINE_FEATURE_MIN["hip_linux_kv_grow"]); an engine whose
    version cannot be read, or no card read, gives False.  Never raises."""
    if not str(platform or sys.platform).startswith("linux"):
        return False
    try:
        found = _hip_archs_detected(archs)
        try:
            from strata_control.engine_component import HIP_IGPU_ARCHS as igpu
        except Exception:                                    # noqa: BLE001
            igpu = ()
        found = [a for a in found if a not in igpu] or found
        return bool(found) and all(a in HIP_LINUX_KV_GROW_ARCHS for a in found) and engine_has("hip_linux_kv_grow", components)
    except Exception:                                        # noqa: BLE001
        return False


def main_run_args(backend=None, platform=None, *, archs=None, components=None) -> list[str]:
    """The main route's fixed run arguments for this backend: MAIN_RUN_ARGS, without --kv-grow on hip (HIP_MAIN_NO_KV_GROW) except where hip_main_kv_grow or
    hip_linux_main_kv_grow says so."""
    be = str(backend or "cuda").strip().lower()
    if be == "hip" and HIP_MAIN_NO_KV_GROW and not (hip_main_kv_grow(platform) or hip_linux_main_kv_grow(platform, archs=archs, components=components)):
        return [a for a in MAIN_RUN_ARGS if a != "--kv-grow"]
    return list(MAIN_RUN_ARGS)
#: ONE-ENG: the MTP depth of the main route on these backends when the engine declares ENGINE_CAPABILITY_FLAGS["spec_long_ctx"]: --spec 3 (two drafts) below a prompt of
#: N tokens, one draft from there (the engine's --spec-long-ctx N; the verified tokens are the same as with --spec 2, only the speed differs).  Measured (tok/s at d0 / 1K / 2K / 3K /
#: 4K / 8K / 16K; --spec 2 against this): RTX 5070 v2 Compact 112.2 / 118.0 / 137.0 / 171.7 / 161.7 / 156.4 / 165.0 against 130.7 / 125.3 / 146.0 / 170.2 / 161.8 / 176.9 / 175.9;
#: Tesla P100 v3 Compact 54.6 / 54.0 / 56.2 / 65.9 / 60.1 / 56.8 / 57.7 against 62.9 / 59.5 / 59.7 / 62.2 / 59.6 / 57.1 / 58.2.  A K the config names (qwen4_mtp_spec) wins.
#: AMD-ONE (hip): --spec 3 at every context (N None: no --spec-long-ctx, so no engine word is needed; every main engine takes --spec 3).  Measured with the Control's argv, pictures
#: off, 3 interleaved rounds, greedy ids the same as --spec 2 in every (round, context) pair: RX 7900 XT Compact d0 / 1K / 2K / 4K / 16K 108.1 / 103.2 / 113.2 / 131.7 / 104.7 against
#: 128.5 / 120.3 / 119.8 / 134.3 / 112.4; RX 6700 XT Compact 43.4 / 47.3 / 58.2 / 62.8 / 46.0 against 46.0 / 50.8 / 61.9 / 64.7 / 47.0; Strix Halo 8060S (Windows) Ultra
#: 63.6 / 60.2 / 62.3 / 73.8 / 65.9 against 75.2 / 69.5 / 66.3 / 77.2 / 71.5; R9700 Ultra d0 / 4K / 16K about 110.7 / 117.9 / 111.9 against 133 / 128 / 121.
#: AMD-ONE (0.2.33): --spec 4 on gfx11 / gfx12 ("hip-wmma": every HIP card of the PC is an RDNA3 / RDNA3.5 / RDNA4 part), --spec 3 on any other HIP card or one the Control cannot read.
#: Measured on engine w4 (the batched verify-window router on by default), the Control's argv, 3 interleaved rounds, greedy ids the same as --spec 3 in every (round, context) pair;
#: tok/s at d0 / d4k / d8k / d16k, --spec 3 against --spec 4: RX 7900 XT Compact 131.5 / 129.2 / 119.2 / 115.4 against 142.6 / 141.7 / 121.0 / 116.1 (w3; w4: 138.2 / 136.3 / - / 120.9 against
#: 152.2 / 151.1 / - / 124.1); R9700 Ultra 148.4 / 145.7 / 145.3 / 134.0 against 162.8 / 157.7 / 154.6 / 134.9; Strix Halo Ultra 76.9 / 78.9 / 77.3 / 72.8 against 83.8 / 78.3 / 81.1 / 73.9.
#: RX 6700 XT (gfx1031) stays at 3: --spec 4 x1.057 / x0.968 / x0.99 / x0.915.  Wider than 4 is not used on gfx11: a verify window of 6+ rows there gives other greedy ids (7900 and Strix Halo).
MAIN_SPEC_DEEP = {"cuda": ("3", "3072"), "hip": ("3", None), "hip-wmma": ("4", None)}
HIP_WMMA_ARCH = re.compile(r"^gfx1(1[05]|20)[0-9]$")      # gfx1100-gfx1103, gfx1150-gfx1152 (RDNA3 / 3.5), gfx1200 / gfx1201 (RDNA4)
MAIN_DISK_HEADROOM_BYTES = 5_000_000_000      # 5 GB headroom required above conversion outputs
MAIN_PACK_OVERHEAD_BYTES = 100_000_000        # pack/ + profile.bin (< 0.1 GB)
MAIN_MTP_RT_BYTES = 120_000_000               # dense.bin (~70-100 MB; zero 240 MB experts.bin copy on disk)
MAIN_VISION_MMPROJ_BYTES = qwen4_fit.GGUF_MMPROJ_BYTES


def main_source_id(source_path) -> str:
    """Short stable identifier for a local `.strata` source file so distinct files of the same tier do not collide under `--data-dir`."""
    import hashlib
    resolved = str(Path(source_path).expanduser().resolve())
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]


def main_paths(models_folder, build: str, *, out_dir=None, source_id: str | None = None) -> dict:
    """Every file of the CUDA/HIP/SYCL main-engine conversion of one `.strata` tier:
    {"dir", "hf", "gguf", "pack", "profile", "mtp_dir", "mtp_rt", "vision_dir", "mmproj"}."""
    leaf = f"{build.lower()}-{source_id}" if (out_dir is not None and source_id) else build.lower()
    base = Path(out_dir) if out_dir is not None else strip_conversion_subdir(models_folder, build)
    d = base / MAIN_SUBDIR / leaf
    return {
        "dir": d,
        "hf": d / "hf",
        "gguf": d / (build + ".gguf"),
        "pack": d / "pack",
        "profile": d / METAL_PROFILE_FILE,
        "mtp_dir": d / "mtp",
        "mtp_rt": d / "mtp" / "rt",
        "vision_dir": d / "vision",
        "mmproj": d / "vision" / METAL_VISION_GGUF,
    }


def _gguf_strata_experts_path(gguf: Path, scan_bytes: int = 192 << 20) -> str | None:
    """Read `qwen4exp.strata_experts` from a converted dense GGUF header (length-prefixed UTF-8 string).
    Returns None when absent or unreadable."""
    key = b"qwen4exp.strata_experts"
    try:
        with open(gguf, "rb") as f:
            head = b""
            read = 0
            while read < scan_bytes:
                chunk = f.read(8 << 20)
                if not chunk:
                    return None
                head += chunk
                read += len(chunk)
                at = head.find(key)
                if at >= 0:
                    p = at + len(key)
                    if len(head) < p + 12 + 4096:
                        head += f.read(8192)
                    vtype = int.from_bytes(head[p:p + 4], "little")
                    n = int.from_bytes(head[p + 4:p + 12], "little")
                    if vtype != 8 or not 0 < n < 8192:
                        return None
                    return head[p + 12:p + 12 + n].decode("utf-8", "replace")
                head = head[-len(key):]
    except OSError:
        return None
    return None


def _legacy_main_matches(gguf: Path, source_path) -> bool:
    """Return False when a legacy `<source_folder>/main/<build>` conversion carries a conflicting source identity."""
    if source_path is None:
        return True
    try:
        from strata_control import prepared_files
        if prepared_files.source_state(gguf, Path(source_path)) == "changed":
            return False
    except Exception:                                        # noqa: BLE001
        pass
    named = _gguf_strata_experts_path(gguf)
    if named:
        try:
            named_p = Path(named).expanduser()
            if not named_p.is_absolute() and not named.startswith(("/", "\\")):
                named_p = gguf.parent / named_p
            a = os.path.normcase(str(named_p.resolve()))
            b = os.path.normcase(str(Path(source_path).expanduser().resolve()))
            if a != b:
                return False
        except (OSError, ValueError):
            pass
    return True


def main_paths_for(source_folder, build: str, *, data_dir=None, source_path=None) -> dict:
    """Resolve main-engine conversion paths: reuse an existing `<source_folder>/main/<build>` conversion in place
    when its required output is present and its source identity does not conflict with `source_path`,
    otherwise write fresh `--model-path` prepared data into `data_dir` when a separate `data_dir` is given."""
    in_source = main_paths(source_folder, build)
    separate_data = False
    if data_dir is not None:
        try:
            separate_data = Path(data_dir).expanduser().resolve() != Path(source_folder).expanduser().resolve()
        except OSError:
            separate_data = True
    has_gguf = in_source["gguf"].is_file() and in_source["gguf"].stat().st_size > 0
    if has_gguf and (not separate_data or _legacy_main_matches(in_source["gguf"], source_path)):
        return in_source
    if separate_data:
        sid = main_source_id(source_path) if source_path is not None else None
        return main_paths(source_folder, build, out_dir=Path(data_dir) / "packs" / FAMILY, source_id=sid)
    return in_source


def main_disk_need_bytes(build: str, *, mtp: bool = True, vision: bool = True) -> int:
    """Local disk bytes needed to prepare `build` for the main `strata` engine (excluding the 5 GB headroom)."""
    dense = qwen4_fit.METAL_DENSE_BYTES.get(build, qwen4_fit.METAL_DENSE_BYTES[DEFAULT_BUILD])
    return int(dense + MAIN_PACK_OVERHEAD_BYTES + (MAIN_MTP_RT_BYTES if mtp else 0) + (MAIN_VISION_MMPROJ_BYTES if vision else 0))


def main_disk_check(models_folder, build: str, *, mtp: bool = True, vision: bool = True, free_bytes: int | None = None, backend: str | None = None) -> tuple[bool, str | None]:
    """Check whether free disk space at `models_folder` is at least `main_disk_need_bytes(...) + 5 GB`.
    Returns `(True, None)` when sufficient, or `(False, plain_sentence)` when short so the caller stays cleanly on `strata-q4-lite`."""
    import shutil
    need = main_disk_need_bytes(build, mtp=mtp, vision=vision)
    required = need + MAIN_DISK_HEADROOM_BYTES
    if free_bytes is None:
        probe_dir = Path(models_folder)
        while not probe_dir.exists() and probe_dir != probe_dir.parent:
            probe_dir = probe_dir.parent
        try:
            free_bytes = shutil.disk_usage(probe_dir).free
        except OSError:
            return True, None
    if int(free_bytes) < required:
        msg = (
            f"Not enough free disk space to prepare {build} for the main strata engine "
            f"(need {required / 1e9:.1f} GB including 5 GB headroom, {free_bytes / 1e9:.1f} GB free); "
            + (f"staying on {STRATA_PROGRAM}." if has_q4lite(backend) else "free some disk space and run it again.")          # one engine: only AMD has another engine to stay on, and nobody else reads its name
        )
        return False, msg
    return True, None


def _profile_from_strata_hot_order(strata_path, n_layer: int = 40, n_expert: int = 256) -> bytes | None:
    """Extract `expert_hot_order` from a `.strata` manifest (if present) and encode as STRP v1 bytes, or None."""
    import struct
    try:
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import qwen4_strata_reader as q4s
        s = q4s.Strata(str(strata_path))
        try:
            order = s.manifest.get("expert_hot_order")
        finally:
            try:
                s.mm.close()
            except Exception:
                pass
            try:
                s.f.close()
            except Exception:
                pass
        if not isinstance(order, list) or len(order) != n_layer * n_expert:
            return None
        ranked: list[tuple[int, int]] = []
        table = [[-1] * n_expert for _ in range(n_layer)]
        for slot, item in enumerate(order):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                l, e = int(item[0]), int(item[1])
            elif isinstance(item, int):
                l, e = divmod(item, n_expert)
            else:
                return None
            if not (0 <= l < n_layer and 0 <= e < n_expert) or table[l][e] != -1:
                return None
            ranked.append((l, e))
            table[l][e] = slot
        buf = bytearray(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
        for l, e in ranked:
            buf.extend(struct.pack("<HH", l, e))
        for l in range(n_layer):
            buf.extend(struct.pack("<%di" % n_expert, *table[l]))
        return bytes(buf)
    except Exception:                                        # noqa: BLE001 - optional hot order
        return None


def write_main_profile(out_path, strata_path=None, n_layer: int = 40, n_expert: int = 256, *, calibrated_path: Path | str | None = None) -> str:
    """Write the STRP v1 expert profile for the main-engine `.strata` route so VRAM always pre-fills the hottest experts first:
    1) copies `CALIBRATED_PROFILE_FILE` (`terminal/data/qwen4_strp_ranks.bin`) if present and valid;
    2) else extracts `expert_hot_order` from `strata_path` if provided;
    3) else falls back to `write_uniform_profile`.
    Returns which source was written: "calibrated", "strata", or "uniform"."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    calibrated = load_calibrated_profile(n_layer, n_expert, path=calibrated_path)
    if calibrated is not None:
        tmp = out.with_name(out.name + ".part")
        tmp.write_bytes(calibrated)
        os.replace(tmp, out)
        return "calibrated"
    if strata_path is not None:
        from_strata = _profile_from_strata_hot_order(strata_path, n_layer=n_layer, n_expert=n_expert)
        if from_strata is not None:
            tmp = out.with_name(out.name + ".part")
            tmp.write_bytes(from_strata)
            os.replace(tmp, out)
            return "strata"
    write_uniform_profile(out, n_layer=n_layer, n_expert=n_expert)
    return "uniform"


def main_engine_args(
    paths: dict,
    ple,
    *,
    ctx=None,
    kv=None,
    vision: bool = False,
    loop=None,
    build=None,
    backend=None,
    mtp_rt=None,
    spec_k=None,
) -> list[str]:
    """The engine's arguments of a `.strata` tier on the main `strata` engine (CUDA / HIP / SYCL):
    --pack <pack> --native <gguf> --native-dense-gguf <gguf> --ple-gguf <ple> --expert-profile <profile>
    --ple-io direct --expert-cache auto --kv-grow --prefill 4096 [--kv <int8|...>] [--loop-adapter ... --loop-passes 2 --loop-coda ...]
    [--vision] [--mtp <mtp_rt> --spec <K> | --spec 2] [--max-context N].
    Note: `strata` takes bare `--vision` while `cfg["vision"]` passes `--mmproj <mmproj>` to `strata-vision`."""
    be = str(backend or "cuda").strip().lower()
    out = [
        "--pack", str(paths["pack"]),
        "--native", str(paths["gguf"]),
        "--native-dense-gguf", str(paths["gguf"]),
        "--ple-gguf", str(ple),
        "--expert-profile", str(paths["profile"]),
        *main_run_args(be),
    ]
    if kv_flag_wanted(be):
        kv_word_s = str(kv or "").strip().lower()
        out += ["--kv", kv_word_s if kv_ready(GGUF_BUILD, kv_word_s) else kv_default(GGUF_BUILD)]
    if loop:
        out += loop_engine_args(loop, build, be, env={QWEN4_ON_MAIN_ENV: "1"})
    if vision:
        out += ["--vision"]
    if mtp_rt and not loop:
        out += mtp_engine_args(mtp_rt, "auto", main=True, spec_k=spec_k)
    else:
        out += list(MAIN_SPEC_ARGS)
    if ctx:
        out += ["--max-context", str(int(ctx))]
    return out


def main_vision_section(reader, paths: dict, max_tokens: int, *, gpu: bool = True, cpu_exe=None) -> dict:
    """The run config's "vision" section of a `.strata` tier on the main `strata` engine:
    `strata-vision-hip` (GPU, with `cpu_exe` fallback) or `strata-vision` (CPU) with the converted `mmproj-Qwen4-35B-A3B-Vision.gguf` and dense GGUF."""
    exe = reader if gpu else cpu_reader_of(reader)
    out = {"exe": str(exe), "mmproj": str(paths["mmproj"]), "model": str(paths["gguf"]), "gpu": bool(gpu), "max_tokens": int(max_tokens)}
    if gpu and cpu_exe:
        out["cpu_exe"] = str(cpu_exe)
    return out


def build_hf_dir(found: dict, hf) -> Path:
    """The directory the converter reads, made from the flat tokenizer files: `found` is {file name: path}; each is copied to its place in HF_DIR_LAYOUT under `hf` (a copy already there is kept)."""
    import shutil
    hf = Path(hf)
    for name, rel in HF_DIR_LAYOUT.items():
        dst = hf / rel
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found[name], dst)
    return hf


# ---- the K/V cache format (owner 2026-12-04; Q4-KV's measurements on UD-Q4_K_XL, A6000, 36 probes, KL against fp16: int8 0.0070, k8v4 0.0101, q4_0 0.0113; int8 prefill at 32K 3604 tok/s against 2841) ----
#: ONE table per source: the formats the engine takes for the GGUF build (qwen4exp engine) and for the .strata builds (the standalone strata-q4-lite host allocates fp16 for --max-ctx: no flag).  The
#: .strata list gains a word when Q4-KV reports a --kv-style flag.  k8v8 is not offered.  The memory per format is qwen4_fit.KV_BYTES_PER_TOKEN.
#: Q4-KV's final data (branch f-0226-q4-kv, tables in phaseA-tests/qwen4/KV-FORMATS.md): every format works on BOTH engines, the GGUF `strata` and the standalone `strata-q4-lite` (.strata builds).  KL against fp16 on
#: UD-Q4_K_XL: int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; decode speed is equal, int8 reads the prompt faster on the GGUF engine.  The engines' own default without --kv is fp16, so Strata passes `--kv`.
KV_CHOICES = {"gguf": ["int8", "fp16", "k8v4", "fp8", "q4_0"], "strata": ["int8", "fp16", "k8v4", "fp8", "q4_0"]}
KV_DEFAULT = {"gguf": "int8", "strata": "int8"}                 # int8 on every VRAM class, both paths (owner's choice, 2026-12-04): the engines' own default without --kv is fp16, so Strata passes --kv
#: a format the engine does not take, per (source, word): offered, written and passed only where True.  ONE table, mirrored by the app host (server/qwen4.mjs QWEN4_KV_READY; the host test parses this).
#: Q4-KV is merged into int-0226 (f-0226-q4-kv 9ac2b10705): `--kv fp16|int8|fp8|k8v4|q4_0` on both engines.  The standalone strata-q4-lite crashed on the four non-fp16 formats on any real prompt (gdn_conv_l2_multi illegal memory
#: access); the fix is f-0226-q4-kvfix e79432dd9c (INT #50, verified on all five at short and 32K prompts), so every entry is True.  A False entry turns a format off everywhere (choices, default, argv, serve's flag gate): an
#: engine package from before the fix is switched off the same way (the four "strata" entries).
KV_READY = {("gguf", "fp16"): True, ("gguf", "int8"): True, ("gguf", "k8v4"): True, ("gguf", "q4_0"): True, ("gguf", "fp8"): True,
            ("strata", "fp16"): True, ("strata", "int8"): True, ("strata", "k8v4"): True, ("strata", "q4_0"): True, ("strata", "fp8"): True}
#: a format that only some backends take: {word: backends}
KV_BACKENDS = {"fp8": ("cuda",)}
#: a backend whose engine has only some formats, for BOTH sources: the Metal window stores K/V as int8 and nothing else, and `--kv` is ignored there (Q4-METAL).  The panel shows the single value (the select is
#: disabled), the Terminal offers only int8, and setup, the launcher and serve write and pass no `--kv` on a Mac (kv_flag_wanted).  The memory term is the int8 bytes.
KV_BACKEND_CHOICES = {"metal": ["int8"]}
KV_BACKEND_NOTES = {"metal": "On a Mac the context memory is int8 (the only format the Mac engine has)."}


def kv_flag_wanted(backend=None) -> bool:
    """Is `--kv` written and passed for this backend?  Not on a Mac: the Metal engine ignores it, so it stays out of the argv and the config."""
    return str(backend or "").strip().lower() not in KV_BACKEND_CHOICES
KV_WORDS = {"int8": "same quality as fp16, faster prompt reading", "k8v4": "less memory for long context", "q4_0": "less memory for long context", "fp16": "the reference, most memory",
            "fp8": "like int8, slightly less exact; NVIDIA first"}
#: the K/V format of a start that names none steps down this way (never to fp8, never to fp16) when the chosen context does not fit: qwen4_fit.KV_STEP_ORDER, the one list
STRATA_KV_FLAG = "--kv"                                          # the standalone host's flag: it takes it once ANY format but fp16 is ready (fp16 is what it allocates without the flag)


def kv_ready(build, word) -> bool:
    """Does the engine of this build's source take this K/V format today (KV_READY)?  A word nobody lists is not ready."""
    return bool(KV_READY.get((loop_source(build), str(word or "").strip().lower()), False))


def kv_choices(build, backend=None) -> list[str]:
    """The K/V formats offered for this build on this backend: the source's list, minus a format whose readiness entry is False and a format this backend does not take (no backend means cuda)."""
    src = loop_source(build)
    be = str(backend or "cuda").lower()
    if be in KV_BACKEND_CHOICES:                             # a Mac: the Metal engine has int8 and nothing else, whatever the other engines' readiness says
        return list(KV_BACKEND_CHOICES[be])
    return [k for k in KV_CHOICES[src] if KV_READY.get((src, k), False) and be in KV_BACKENDS.get(k, (be,))]


def kv_default(build) -> str:
    """The K/V format of a start that names none: int8 where the engine takes it (the GGUF build; the .strata builds once KV_READY says so), else fp16 (what the engine allocates without a flag)."""
    word = KV_DEFAULT[loop_source(build)]
    return word if kv_ready(build, word) else "fp16"


def strata_kv_flag_ready() -> bool:
    """Does the standalone strata-q4-lite take `--kv` at all?  Only once a format other than fp16 is ready for the .strata builds: before that the host has the flag in no build and rejects it (exit 2)."""
    return any(KV_READY.get(("strata", k), False) for k in KV_CHOICES["strata"] if k != "fp16")


def strata_kv_args(kv, build=None, backend=None) -> list[str]:
    """`["--kv", X]` for a .strata build's start when the host takes the flag and X is ready for it (an unknown or not-ready word becomes the build's default); [] before then, and on a Mac (the Metal engine
    ignores the flag: kv_flag_wanted)."""
    if not strata_kv_flag_ready() or not kv_flag_wanted(backend) or sycl_tier(build, backend):          # Intel Arc tiers: the SYCL .strata port takes no --kv (L32-SYCL), so none is passed
        return []
    word = str(kv or "").strip().lower()
    return [STRATA_KV_FLAG, word if kv_ready(build or DEFAULT_BUILD, word) else kv_default(build or DEFAULT_BUILD)]


#: The video memory (MB) strata-q4-lite keeps free on a Windows card that drives a display (WDDM).  The engine's own default is 640 MB: with another app using about 1.4 GB of video memory the
#: display driver pages (ELASTIC's RTX 5070 run: prompt reading 3.5 s -> 29-44 s, decode halved once); 1536 was stable in every run and costs about 7% of decode on a clean card.  The engine's
#: existing flag `--vram-reserve` (MB, q4_main.cpp), not the newer `-mib` spelling.  Linux, Mac, a TCC / headless card and an explicit `--vram-reserve` of the person keep the engine's default.
WDDM_VRAM_RESERVE_MB = 1536
VRAM_RESERVE_FLAG = "--vram-reserve"


def wddm_card(device=None, *, windows: bool | None = None, models=None) -> bool:
    """Is the NVIDIA card this start uses a Windows display card (nvidia-smi's driver model WDDM, as against TCC / MCDM headless)?  Only on Windows; False when nvidia-smi cannot say.  `device`: the engine's
    --device index (None: the first card; with one card the answer is that card's).  `models`: the driver-model lines per card (default: asked once per 30 s through engine_component)."""
    if not (os.name == "nt" if windows is None else windows):
        return False
    if models is None:
        try:
            from strata_control import engine_component
            models = engine_component._smi_query("driver_model.current")
        except Exception:                                     # noqa: BLE001 - not judged: the engine's default
            return False
    kinds = [str(m).strip().upper() for m in models or []]
    if not kinds:
        return False
    try:
        index = int(device) if device is not None else 0
    except (TypeError, ValueError):
        index = 0
    return (kinds[index] if 0 <= index < len(kinds) else kinds[0]) == "WDDM"


def vram_reserve_args(backend=None, device=None, *, windows: bool | None = None, models=None) -> list[str]:
    """`["--vram-reserve", "1536"]` for a .strata build on a Windows display card (NVIDIA), else [] (the engine's default of 640 MB).  A Mac, Linux, a TCC / headless card and an AMD card are left alone."""
    if str(backend or "cuda").strip().lower() != "cuda" or not wddm_card(device, windows=windows, models=models):
        return []
    return [VRAM_RESERVE_FLAG, str(WDDM_VRAM_RESERVE_MB)]


# ---- the GGUF build on a Windows PC: the memory the system keeps (#8413) ----
#: The engine's own Windows rule for an unset reserve keeps 1280 / 960 / 640 MiB of video memory free on a 16 / 10-12 / 6-8 GB display card (WDDM pages GPU memory to RAM below the floor, #6128 / #5915; a Radeon with
#: no number at all keeps 2560, #1376), and with `--ram-keep-gib W` (the env STRATA_RAM_KEEP_GIB) it loads the pinned expert arena only if W GiB of RAM stay free after it.  A number on the command line turns the
#: video-memory rules off.  GGUF_RUN_ARGS wrote 512 for every OS (measured on Linux; on Windows the engine's own ledger ends such a start about 320 MiB free, where it paged in #1376), and a start from the Terminal passed no RAM
#: to keep at all: on a 16 GB card with 31 GB of RAM (#8413) the engine pinned its arena and the conversation cache until the PC was out of RAM.  So a Windows start of the GGUF build on a discrete card (a) raises that 512 to
#: the engine's own floor for the card (wddm_reserve_floor_mib: 1280 on a 16 GB card, which #8387 measured stable on a 9070 XT, where 1536 with the CPU prompt share was not; the Radeon's 2560 is untested, so it is not used;
#: a number the person set is kept), (b) asks the engine to keep RAM free (RAM_KEEP_ENV, the app's "Leave room for my work" rule: a fifth of the RAM, 5 to 8 GiB) and (c) keeps the conversation cache's RAM floor at the same number.
GGUF_VRAM_RESERVE_MIB = 512                       # the number GGUF_RUN_ARGS writes (the first start of the GGUF build on a Linux A6000)
RAM_KEEP_ENV = "STRATA_RAM_KEEP_GIB"              # the engine's name for it (0.1.56 and newer; an older engine ignores an environment variable it does not know)
RAM_KEEP_MIN_GIB = 5
RAM_KEEP_MAX_GIB = 8
RAM_KEEP_FLOOR_FLAG = "--conversation-cache-min-free-mib"
#: the person's own choice of how the RAM is used: any of these in the arguments means no default of ours (the engine reads them first)
RAM_OWN_FLAGS = ("--ram-keep-gib", "--resident-budget-gib", "--ram-experts-gb", "--resident-experts", "--mmap-experts", "--ssd-experts")
NO_MEMORY_GUARD_ENV = "STRATA_NO_QWEN4_MEMORY_GUARD"      # =1: the start is as it was before #8413 (for a person who sizes the memory by hand)


def ram_keep_gib(ram_gib) -> int:
    """The RAM (GiB) a Windows start of the GGUF build asks the engine to keep free: a fifth of the PC's RAM rounded up, never under 5 or over 8 (7 at 31 GB).  The same rule as the app's ramKeepGib
    (app/host/server/native-resources.mjs).  0 when the RAM is not known."""
    try:
        ram = float(ram_gib or 0.0)
    except (TypeError, ValueError):
        return 0
    if ram <= 0:
        return 0
    return int(min(RAM_KEEP_MAX_GIB, max(RAM_KEEP_MIN_GIB, -(-ram * 0.2 // 1))))


def wddm_reserve_floor_mib(vram_gib) -> int | None:
    """The video memory (MiB) the engine's own Windows rule keeps free on a discrete card of `vram_gib` GiB (engine/include/strata/core/low_vram_rules.hpp wddm_vram_safety_floor_mib, below which Windows pages GPU
    memory to RAM): 1280 from 15 GiB, 960 from 9.5 GiB, 640 from 5.5 GiB; None for a smaller card or an unknown size (the 512 stays)."""
    try:
        gib = float(vram_gib or 0.0)
    except (TypeError, ValueError):
        return None
    if gib >= 15.0:
        return 1280
    if gib >= 9.5:
        return 960
    if gib >= 5.5:
        return 640
    return None


def raised_default_vram_reserve(args, vram_gib, mine=None) -> tuple[list, int | None]:
    """(args, mib): `args` with the `--vram-reserve-mib 512` that GGUF_RUN_ARGS wrote raised to the engine's own Windows floor for this card (wddm_reserve_floor_mib), and that floor, or (args, None) when nothing
    changed: another number, a number the person set (`mine`, the user_args flags), a card of an unknown or small size.  A raise never lowers a number."""
    out = [str(a) for a in (args or [])]
    flag = "--vram-reserve-mib"
    floor = wddm_reserve_floor_mib(vram_gib)
    if floor is None or flag not in out[:-1] or flag in [str(a) for a in (mine or [])]:
        return out, None
    at = out.index(flag) + 1
    if out[at].strip() != str(GGUF_VRAM_RESERVE_MIB) or floor <= GGUF_VRAM_RESERVE_MIB:
        return out, None
    out[at] = str(floor)
    return out, floor


def kv_word(word, build, backend=None) -> tuple[str, str | None]:
    """(format, note): the person's word when this build takes it, else the build's default with one plain note (None when there is nothing to say: no word, or a word that is fine)."""
    default = kv_default(build)
    w = str(word or "").strip().lower()
    be = str(backend or "").strip().lower()
    if be in KV_BACKEND_CHOICES:                             # a Mac: int8 is the only format there is (both sources), said in the one plain line
        only = KV_BACKEND_CHOICES[be][0]
        return only, (None if not w or w == only else KV_BACKEND_NOTES[be])
    if not w:
        return default, None
    choices = kv_choices(build, backend)
    if w in choices:
        return w, None
    if w in KV_CHOICES[loop_source(build)]:                  # a format of this source that its engine (or this backend) does not take yet
        return default, f"--kv {w}: the engine for this build does not take that K/V format yet, so {default} is used"
    return default, f"--kv {w} is not a K/V format of this build (choose {', '.join(choices)}): {default} is used"


def is_gguf_build(build) -> bool:
    return build in GGUF_QUANTS


def _quant(build) -> str:
    """The quant a caller means: an unknown or empty build is the default GGUF build (the old single name)."""
    return build if build in GGUF_QUANTS else GGUF_BUILD


def unsloth_has_post_dec7_blk40(path: str | os.PathLike, build: str | None = None) -> bool:
    """A21 (#8486/#8618): True when an on-disk Unsloth GGUF shard 1 is a post-Dec-7 build whose embedded
    `blk.40` draft layer can be extracted offline. Rejects pre-Dec-7 files listed in GGUF_FILES_EARLIER."""
    p = Path(path)
    if not p.is_file():
        return False
    # Check GGUF header for any blk.40. tensor name without reading the full multi-GB file.
    has_blk40 = False
    try:
        with open(p, "rb") as f:
            head = f.read(4 * 1024 * 1024)
        if head[:4] != b"GGUF":
            return False
        has_blk40 = b"blk.40." in head
    except OSError:
        return False
    if not has_blk40:
        return False
    q = _quant(build) if build else (build_of_gguf_file(p) or "")
    row = GGUF_QUANTS.get(q)
    if not row:
        return True
    name, expected_size, expected_sha = row["shard1"]
    earlier = set(GGUF_FILES_EARLIER.get(name, ()))
    valid_shas = {s for _n, _sz, s in gguf_shard1_pins(q) if s and s not in earlier}
    if expected_sha:
        valid_shas.add(expected_sha)
    # Check a sidecar .done / mark file first (fast path, avoids hashing 20-40 GB unnecessarily)
    try:
        mark = p.with_name(p.name + ".done")
        if mark.is_file():
            mtxt = mark.read_text(encoding="utf-8", errors="ignore")
            if any(h in mtxt for h in valid_shas):
                return True
            if any(h in mtxt for h in earlier):
                return False
    except OSError:
        pass
    # If earlier pre-Dec-7 hashes exist for this filename and size matches a pre-Dec-7/252c8a4e size, compute SHA-256 to be certain.
    if earlier:
        try:
            st = p.stat()
            earlier_sizes = {expected_size} | {sz for sz, h in GGUF_SHARD1_ALT.get(q, ()) if h in earlier}
            if st.st_size in earlier_sizes:
                import hashlib as _hl
                h = _hl.sha256()
                with open(p, "rb") as f:
                    while True:
                        chunk = f.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                digest = h.hexdigest()
                if digest in earlier:
                    return False
                return not valid_shas or digest in valid_shas
        except OSError:
            return False
    return True


def gguf_shard1_pins(build=None) -> list[tuple[str, int, str]]:
    """Every accepted `(name, size, sha256)` pin for shard 1 of `build`: the current download pin first,
    followed by any alternate published Unsloth revisions in `GGUF_SHARD1_ALT` (#12233)."""
    q = _quant(build)
    primary = gguf_files(q)["shard1"]
    name = primary[0]
    out: list[tuple[str, int, str]] = [primary]
    seen = {(primary[1], primary[2])}
    for alt_size, alt_sha in GGUF_SHARD1_ALT.get(q, ()):
        if (alt_size, alt_sha) not in seen:
            out.append((name, alt_size, alt_sha))
            seen.add((alt_size, alt_sha))
    return out


def gguf_pin_for_size(build=None, role: str = "shard1", actual_size: int | None = None) -> tuple[str, int, str, tuple[str, ...]] | None:
    """Resolve `(name, size, sha256, alt_shas)` for an on-disk GGUF file of `actual_size` bytes:
    matches the primary pin first, then any size-matched alternate revision in `GGUF_SHARD1_ALT` (#12233).
    Returns None when `actual_size` does not match any pinned revision for `role`."""
    q = _quant(build)
    entry = gguf_files(q).get(role)
    if not entry or actual_size is None:
        return None
    name, psize, psha = entry
    if psize is not None and int(actual_size) == int(psize):
        same_size_alts = list(gguf_earlier_shas(q, role))
        if role == "shard1":
            for alt_size, alt_sha in GGUF_SHARD1_ALT.get(q, ()):
                if alt_size == psize and alt_sha != psha and alt_sha not in same_size_alts:
                    same_size_alts.append(alt_sha)
        return name, psize, psha, tuple(same_size_alts)
    if role == "shard1":
        matches = [(sz, h) for sz, h in GGUF_SHARD1_ALT.get(q, ()) if int(sz) == int(actual_size)]
        if matches:
            alt_shas = [h for _sz, h in matches[1:]]
            for h in GGUF_FILES_EARLIER.get(name.rsplit("/", 1)[-1], ()):
                if h != matches[0][1] and h not in alt_shas:
                    alt_shas.append(h)
            return name, matches[0][0], matches[0][1], tuple(alt_shas)
    return None


def gguf_files(build=None) -> dict:
    """role -> (local name, bytes, sha256) of one quant: the shared files plus that quant's shard 1."""
    out = dict(GGUF_FILES)
    q = _quant(build)
    if q != GGUF_BUILD:
        out["shard1"] = GGUF_QUANTS[q]["shard1"]
    out["shard2"] = GGUF_PLE_SHARDS[gguf_ple_kind(q)][:3]          # the PLE table of this quant (IQ4_NL / Q5_1 / Q8_0: not the same file in every quant)
    for kind in gguf_ple_options(q):                                 # a table the person may choose in its place (the kquants, GSQ-RCO-IQ3_S: "ple_bf16")
        out[GGUF_PLE_OPTIONS[kind]["role"]] = GGUF_PLE_EXTRA[kind][:3]
    return out


def gguf_earlier_shas(build=None, role="shard1") -> tuple[str, ...]:
    """Earlier published SHA-256 values accepted for one role of a Qwen4 GGUF build (Unsloth's 2026-12-04 shard 1 whose blk.0..39 trunk is byte-identical to 2026-12-07, plus same-size prior Unsloth revisions).  Empty for GSQ-RCO shard 1 (which upgrades blk.40 via mtp_patch) and for unchanged shared files."""
    q = _quant(build)
    if q in GSQ_BUILDS and role == "shard1":
        return ()
    entry = gguf_files(q).get(role)
    if not entry:
        return ()
    out = list(GGUF_FILES_EARLIER.get(entry[0].rsplit("/", 1)[-1], ()))
    if role == "shard1":
        psize, psha = entry[1], entry[2]
        for alt_size, alt_sha in GGUF_SHARD1_ALT.get(q, ()):
            if alt_size == psize and alt_sha != psha and alt_sha not in out:
                out.append(alt_sha)
    return tuple(out)


def mtp_sidecar_choice(cli_path=None, *, env: dict | None = None, own_mtp=None) -> tuple[Path | None, str | None]:
    """Resolve an explicit standalone MTP sidecar path and its source by precedence:
    1) CLI `--mtp-sidecar PATH` ("cli"),
    2) environment `STRATA_QWEN4_MTP_SIDECAR` ("env"),
    3) `--gguf-file mtp=PATH` ("gguf-file").
    Empty or whitespace-only values are ignored.  Returns (None, None) when no explicit sidecar was requested."""
    for raw, source in (
        (cli_path, "cli"),
        ((os.environ if env is None else env).get(MTP_SIDECAR_ENV), "env"),
        (own_mtp, "gguf-file"),
    ):
        text = str(raw).strip() if raw is not None else ""
        if text:
            return Path(os.path.expanduser(text)), source
    return None, None


def validate_mtp_sidecar(path: str | os.PathLike, *, gguf: bool = True, metal: bool = False) -> tuple[str | None, str | None]:
    """Validate an explicit standalone Qwen4 MTP sidecar path and return (kind, error).
    `kind` is one of MTP_SIDECAR_KINDS ("rt", "gguf", "safetensors", "strata") on success, or None with a plain error string."""
    import struct
    p = Path(os.path.expanduser(str(path)))
    if not p.exists():
        return None, f"MTP sidecar does not exist: {p}"
    if p.is_dir():
        if metal:
            if (p.parent / METAL_MTP_GGUF).is_file():
                return "rt", None
            return None, f"MTP runtime folder {p} has no {METAL_MTP_GGUF} beside it (required on Mac Metal)"
        if not gguf:
            return None, f"a .strata build expects an MTP .strata sidecar file, not a directory ({p})"
        if (p / "dense.bin").is_file():
            return "rt", None
        return None, f"MTP runtime folder {p} does not contain dense.bin"
    if not p.is_file():
        return None, f"MTP sidecar is neither a file nor a directory: {p}"
    try:
        size = p.stat().st_size
    except OSError as e:
        return None, f"cannot read MTP sidecar {p}: {e.strerror or e}"
    if size <= 0:
        return None, f"MTP sidecar file is empty: {p}"
    suffix = p.suffix.lower()
    if suffix == ".gguf":
        if not gguf or metal:
            return None, f"{p.name}: a standalone .gguf MTP sidecar is only supported for non-Metal GGUF builds"
        try:
            with open(p, "rb") as f:
                magic = f.read(4)
        except OSError as e:
            return None, f"cannot read MTP sidecar {p}: {e.strerror or e}"
        if magic != b"GGUF":
            return None, f"{p.name} is not a valid GGUF file (missing GGUF magic header)"
        return "gguf", None
    if suffix == ".safetensors":
        if not gguf or metal:
            return None, f"{p.name}: a standalone .safetensors MTP sidecar is only supported for non-Metal GGUF builds"
        if size < 8:
            return None, f"{p.name} is not a valid safetensors file (too small)"
        try:
            with open(p, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                if hdr_len <= 0 or hdr_len > (64 << 20) or 8 + hdr_len > size:
                    return None, f"{p.name} is not a valid safetensors file (invalid header length)"
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return None, f"{p.name} is not a valid safetensors file (unreadable JSON header)"
        if not isinstance(hdr, dict) or not hdr:
            return None, f"{p.name} is not a valid safetensors file (empty tensor header)"
        return "safetensors", None
    if suffix == ".strata":
        if gguf and not metal:
            return None, f"{p.name}: a GGUF build expects a .gguf/.safetensors MTP sidecar or a runtime folder containing dense.bin, not a .strata file"
        return "strata", None
    return None, f"unsupported MTP sidecar format {p.name!r} (expected a .gguf, .safetensors, .strata file, or a runtime folder holding dense.bin)"


def mtp_sidecar_pack_args(path: str | os.PathLike, out_dir: str | os.PathLike, kind: str) -> list[str]:
    """Arguments for tools/qwen4_mtp_rt.py when packing an explicit standalone MTP sidecar file."""
    if kind == "gguf":
        return ["--gguf", str(path), "--out", str(out_dir), "--experts", "native"]
    if kind == "safetensors":
        return ["--safetensors", str(path), "--out", str(out_dir), "--experts", "q8_0"]
    raise ValueError(f"MTP sidecar kind {kind!r} does not need qwen4_mtp_rt.py packing")


def gguf_remote(build=None) -> dict:
    """role -> the path of the file in the repo, for one quant (shard 2 is the same bytes in every folder of the same PLE type: one fetch)."""
    q = _quant(build)
    out = dict(GGUF_REMOTE)
    out["shard1"] = GGUF_QUANTS[q].get("remote") or q + "/" + gguf_files(q)["shard1"][0]          # a GSQ-RCO file is in the root of ISTA's repo, an Unsloth quant in its own folder
    out["shard2"] = GGUF_PLE_SHARDS[gguf_ple_kind(q)][3]
    for kind in gguf_ple_options(q):
        out[GGUF_PLE_OPTIONS[kind]["role"]] = GGUF_PLE_EXTRA[kind][3]
    return out


def gguf_source(build=None, role="shard1") -> tuple[str, str]:
    """(repo, revision) a file of a GGUF build is fetched from: a row's own for its shard 1 (the GSQ-RCO builds: ISTA-DASLab's repo, or a build pinned to an earlier Unsloth revision), Unsloth's GGUF_REPO / GGUF_REVISION for everything else (the PLE table and the
    picture reader are Unsloth's files for every build)."""
    row = GGUF_QUANTS[_quant(build)]
    if role == "shard1" and (row.get("repo") or row.get("revision")):
        return row.get("repo") or GGUF_REPO, row.get("revision") or ("main" if row.get("repo") else GGUF_REVISION)
    for opt in GGUF_PLE_OPTIONS.values():                            # a PLE table chosen in place of the build's own (BF16: ISTA-DASLab's public repo)
        if role == opt["role"]:
            return opt["repo"], opt["revision"]
    return GGUF_REPO, GGUF_REVISION


def gguf_mtp_in_file(build=None) -> bool:
    """Is the draft layer of this build the block blk.40 inside shard 1 (the GSQ-RCO files: tools/qwen4_mtp_rt.py --experts native, no download) and not the BF16 route (GGUF_MTP_CHAIN)?"""
    return bool(GGUF_QUANTS[_quant(build)].get("mtp_in_file"))


def gguf_mtp_rt_name(build=None) -> str:
    """The folder name of this build's draft-layer runtime: `mtp-rt` (the BF16 route, every Unsloth build, what every earlier install wrote) or `mtp-rt-blk40` (a build whose draft layer is in its own file)."""
    return GGUF_MTP_RT_FILE if gguf_mtp_in_file(build) else GGUF_MTP_RT


def gguf_split_args(build=None, backend=None) -> list[str]:
    """Extra arguments of tools/qwen4_split_gguf.py for this build ([] on CUDA/HIP/SYCL where IQ1_S is read natively; on Metal,
    or macOS when backend is omitted, rows with `metal_split_args` pass `--iq1s-as-iq1m` so routed IQ1_S gate/up experts are
    bit-exactly transcoded to IQ1_M for Metal's IQ1_M kernels)."""
    row = GGUF_QUANTS[_quant(build)]
    out = [str(a) for a in row.get("split_args") or []]
    be = str(backend).strip().lower() if backend is not None else ("metal" if sys.platform == "darwin" else "")
    if be == "metal":
        for a in row.get("metal_split_args") or ():
            s = str(a)
            if s not in out:
                out.append(s)
    return out


def gguf_run_env(build=None) -> dict[str, str]:
    """The run config's "env" entries setup writes for this build ({} for every Unsloth build and every .strata build): the "run_env" of the GSQ-RCO-IQ2_S and GSQ-RCO-IQ3_S rows (STRATA_SPEC_COST=1, the engine's cost-aware MTP window: it only
    changes which drafts are attempted, every draft is verified; R9700 and RTX 5090 A/Bs of lane ISTA, texts byte-identical).  An unknown build is the default build's: nothing."""
    return {str(k): str(v) for k, v in (GGUF_QUANTS[_quant(build)].get("run_env") or {}).items()}


#: every env name a row's "run_env" writes: setup run again keeps a value the person put there instead of the one it generated (setup.carry_over)
RUN_ENV_KEYS = frozenset(k for _row in GGUF_QUANTS.values() for k in (_row.get("run_env") or {}))


def build_for_shard1(name: str, size: int | None = None):
    """The GGUF build whose published shard 1 is this file: its name, and any pinned size (current or
    earlier published Unsloth revision) when both are known. The install flow already pins every shard;
    an adopted folder is matched against the same pins instead of a second table."""
    for build in GGUF_QUANTS:
        try:
            pins = gguf_shard1_pins(build)
        except Exception:                                         # noqa: BLE001 - a build without a pin is simply not a match
            continue
        if not pins or pins[0][0] != name:
            continue
        if size:
            known_sizes = {int(p[1]) for p in pins if p[1]}
            if known_sizes and int(size) not in known_sizes:
                continue
        return build
    return None


def gguf_ple_file(build, folder):
    """The per-layer n-gram table of `build` that is actually in `folder`, or None. The published table is a file of its own and
    its name is not a contract: any pinned file of this build that is there wins, then any GGUF whose header holds only
    per_layer_token_embd.weight."""
    from pathlib import Path as _Path
    here = _Path(folder)
    for name, _size, _sha in gguf_ple_files_of(build):
        candidate = here / name
        if candidate.is_file():
            return candidate
    try:
        from strata_control import models as _models
    except Exception:                                             # noqa: BLE001
        return None
    for item in sorted(here.glob("*.gguf")):
        if _models._is_ple_table(item):                            # noqa: SLF001 - the one definition of "this file is the table"
            return item
    return None


def gguf_ple_files_of(build=None) -> list[tuple]:
    """Every PLE table file the engine reads for this build, the pinned one first: [(name, bytes, sha256)] (the row's "ple" shard, then its "ple_extra" tables)."""
    q = _quant(build)
    out = [GGUF_PLE_SHARDS[gguf_ple_kind(q)][:3]]
    out += [GGUF_PLE_EXTRA[k][:3] for k in GGUF_QUANTS[q].get("ple_extra") or ()]
    return out


def gguf_pack_name(build=None) -> str:
    return "pack-" + _quant(build)


def gguf_trunk_view(build=None) -> str:
    """The prepared trunk view's file name: `trunk40.gguf` for the default build (what every earlier install wrote), `trunk40-<quant>.gguf` for another, so two quants share one folder."""
    q = _quant(build)
    return GGUF_TRUNK_VIEW if q == GGUF_BUILD else GGUF_TRUNK_VIEW.replace(".gguf", "-" + q + ".gguf")


def gguf_title(build=None) -> str:
    return GGUF_QUANTS[_quant(build)]["title"]


def gguf_about(build=None, backend=None) -> str:
    q = _quant(build)
    if q in ATOMIC_BUILDS:
        return BUILD_ABOUT[q]
    if q in ABL_BUILDS:
        return mac_draft_words(f"SC117's abliterated (uncensored) {q[:-len('-abliterated')].replace('GSQ-RCO-', 'GSQ-RCO ')} GGUF of the model, {GGUF_QUANTS[q]['credit']}, community-made (the same engine reads it, with the draft layer that is in the file); setup prepares it for the engine, which takes a few minutes", q, backend)
    if q in GSQ_BUILDS:
        return mac_draft_words(f"ISTA-DASLab's {q.replace('GSQ-RCO-', 'GSQ-RCO ')} GGUF of the model, {GGUF_QUANTS[q]['credit']}, community-supported (the same engine reads it, with the draft layer that is in the file); setup prepares it for the engine, which takes a few minutes", q, backend)
    return f"Unsloth's {q} GGUF of the model, community-supported (the same engine reads it); setup prepares it for the engine, which takes a few minutes"


#: A GSQ-RCO build's draft layer on a Mac: the Metal engine does not use the file's own blk.40; it drafts with Qwen's separate draft layer file, Qwen4-35B-A3B-MTP.strata (MTP_FILE), which setup provides
#: there (qwen4_gguf_metal_mtp; downloaded into Strata's folder when the person's own folder lacks it).  The row texts say what is true on each platform (mac_draft_words).
MAC_GSQ_DRAFT = {"has its own Dec-7 draft layer": "drafts with the separate draft layer file on a Mac ({gb} GB, downloaded)",
                 "has its own draft layer": "drafts with the separate draft layer file on a Mac ({gb} GB, downloaded)",
                 "with its own draft layer": "drafting with the separate draft layer file on a Mac ({gb} GB, downloaded)",
                 "with the draft layer that is in the file": "drafting with the separate draft layer file on a Mac ({gb} GB, downloaded)"}


def mac_draft_words(text: str, build, backend=None) -> str:
    """`text` as it is true on this backend: on a Mac a GSQ-RCO build's "own draft layer" words become the separate file's (MAC_GSQ_DRAFT); everything else unchanged."""
    if build not in GSQ_BUILDS or str(backend or "").lower() != "metal":
        return text
    gb = f"{size_of(MTP_FILE) / 1e9:.2f}"
    for old, new in MAC_GSQ_DRAFT.items():
        text = text.replace(old, new.format(gb=gb))
    return text


def build_about(build, backend=None) -> str:
    """BUILD_ABOUT[build] as it is true on this backend (mac_draft_words)."""
    return mac_draft_words(BUILD_ABOUT.get(build, ""), build, backend)


def gguf_hint(build, backend=None) -> str | None:
    """A GGUF row's short hint (GGUF_QUANTS[...]["hint"]) as it is true on this backend (mac_draft_words)."""
    hint = GGUF_QUANTS.get(build, {}).get("hint")
    return mac_draft_words(hint, build, backend) if hint else hint


def build_of_gguf_file(path) -> str | None:
    """"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" (or the trunk view of a quant) -> "UD-IQ4_XS"; shard 2 and the picture reader name no quant; None for anything else."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    for b in GGUF_QUANTS:
        if name == GGUF_QUANTS[b]["shard1"][0] or name == gguf_trunk_view(b):
            return b
    return None


def gguf_files_of(vision: bool = DEFAULT_VISION, mtp: bool = False, build=None) -> list[str]:
    """The file names of the GGUF build, in download order: shard 1, shard 2 (the PLE table), then the picture reader.  The drafter is NOT a download any more (it is built at install from the Qwen repo,
    GGUF_MTP_CHAIN): `mtp=True` adds Unsloth's own 1.95 GB sidecar GGUF, an optional role kept defined for a person who wants that file."""
    order = ["shard1", "shard2"] + (["mmproj"] if vision else []) + (["mtp"] if mtp else [])
    files = gguf_files(build)
    return [files[r][0] for r in order]


def load_calibrated_profile(n_layer: int = 40, n_expert: int = 256, *, path: Path | str | None = None) -> bytes | None:
    """Read and validate the bundled calibrated STRP v1 profile (`terminal/data/qwen4_strp_ranks.bin`). Returns None if absent or invalid."""
    import struct
    src = Path(path) if path is not None else CALIBRATED_PROFILE_FILE
    want = n_layer * n_expert
    expected_len = 24 + want * 8
    try:
        raw = src.read_bytes()
    except OSError:
        return None
    if len(raw) != expected_len:
        return None
    magic, ver, nl, ne, slots, n_ranked = struct.unpack_from("<4s5I", raw, 0)
    if magic != b"STRP" or ver != 1 or nl != n_layer or ne != n_expert or slots != want or n_ranked != want:
        return None
    return raw


#: SHA-256 of the stock uniform 40 x 256 STRP v1 profile produced by `write_uniform_profile`.
UNIFORM_PROFILE_40X256_SHA256 = "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c"

#: The off switch of the calibrated expert profile (owner, 2026-12-16: "on by default, with an off switch"): STRATA_QWEN4_STRP_PROFILE=0 (also off / false / no) in the shell setup or Load runs in.
#: Off: setup does not publish the calibrated profile and does not migrate a uniform one; a profile that is already there is never touched in either direction.
STRP_PROFILE_ENV = "STRATA_QWEN4_STRP_PROFILE"


def strp_profile_on(env: dict | None = None) -> bool:
    """Is the calibrated GGUF expert profile published / migrated on a CUDA install?  Yes unless STRATA_QWEN4_STRP_PROFILE is 0 / off / false / no (env: the process's when None).  Never raises."""
    try:
        have = os.environ if env is None else env
        return str(have.get(STRP_PROFILE_ENV, "")).strip().lower() not in ("0", "off", "false", "no")
    except Exception:                                        # noqa: BLE001
        return True


def _uniform_profile_bytes(n_layer: int = 40, n_expert: int = 256) -> bytes:
    """Build the uniform STRP v1 profile bytes in memory (same layout as `write_uniform_profile`)."""
    import struct
    ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    parts = [b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked))]
    parts.extend(struct.pack("<HH", l, e) for l, e in ranked)
    parts.extend(struct.pack("<%di" % n_expert, *table[l]) for l in range(n_layer))
    return b"".join(parts)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Publish bytes atomically via sibling `.part` + `os.replace` (matches `write_main_profile`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def is_uniform_profile_file(path, n_layer: int = 40, n_expert: int = 256) -> bool:
    """Return True if `path` is an existing file whose exact bytes match the generated uniform STRP v1 profile."""
    import hashlib
    p = Path(path)
    expected_len = 24 + n_layer * n_expert * 8
    try:
        if not p.is_file() or p.stat().st_size != expected_len:
            return False
        raw = p.read_bytes()
    except OSError:
        return False
    if n_layer == 40 and n_expert == 256:
        return hashlib.sha256(raw).hexdigest() == UNIFORM_PROFILE_40X256_SHA256
    return raw == _uniform_profile_bytes(n_layer, n_expert)


def ensure_gguf_profile(
    path,
    *,
    backend=None,
    env: dict | None = None,
    archs=None,
    n_layer: int = 40,
    n_expert: int = 256,
    calibrated_path: Path | str | None = None,
) -> str:
    """Ensure the GGUF expert-cache STRP v1 profile exists at `path` for `backend`.
    On CUDA (`backend` is None / "" / "cuda") for the 40 x 256 Qwen4 geometry:
    - Fresh install: atomically publishes `load_calibrated_profile` (`terminal/data/qwen4_strp_ranks.bin`),
      falling back to the uniform STRP profile when missing or corrupt.
    - Existing file matching the generated uniform SHA-256: atomically migrates it to the calibrated profile.
    - Any existing custom, learned, or already-calibrated profile: preserved untouched.
    On SYCL / HIP / Metal: preserves existing behavior (if missing, delegates to `write_uniform_profile`;
    never modifies an existing file).
    Returns `"calibrated"`, `"migrated"`, `"uniform"`, or `"existing"`."""
    out = Path(path)
    be = str(backend or "cuda").strip().lower()
    if be == "sycl":
        # U1 (#11100): fresh and existing Intel Arc installs with the stock uniform 40x256 profile get the calibrated profile (+5% decode, preserving custom/learned profiles).
        calibrated = load_calibrated_profile(n_layer, n_expert, path=calibrated_path) if (n_layer == 40 and n_expert == 256) else None
        if out.is_file():
            if calibrated is not None and is_uniform_profile_file(out, n_layer=n_layer, n_expert=n_expert):
                try:
                    _atomic_write_bytes(out, calibrated)
                except OSError:
                    try:
                        out.with_name(out.name + ".part").unlink()
                    except OSError:
                        pass
                    return "existing"
                return "migrated"
            return "existing"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_uniform_profile(out, n_layer=n_layer, n_expert=n_expert, backend=backend, env=env, archs=archs, calibrated_path=calibrated_path)
        if calibrated is not None:
            return "calibrated"
        return "uniform"
    if be != "cuda":
        if out.is_file():
            return "existing"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_uniform_profile(out, n_layer=n_layer, n_expert=n_expert, backend=backend, env=env, archs=archs, calibrated_path=calibrated_path)
        if n_layer == 40 and n_expert == 256 and halo_q4_active(backend, env=env, archs=archs):
            if load_calibrated_profile(n_layer, n_expert, path=calibrated_path) is not None:
                return "calibrated"
        return "uniform"

    if not strp_profile_on(env):                              # STRATA_QWEN4_STRP_PROFILE=0: no calibrated profile is published or migrated; the 0.2.32 behaviour (uniform profile when none exists, an existing file untouched)
        if out.is_file():
            return "existing"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_uniform_profile(out, n_layer=n_layer, n_expert=n_expert, backend=backend, env=env, archs=archs, calibrated_path=calibrated_path)
        return "uniform"

    calibrated = load_calibrated_profile(n_layer, n_expert, path=calibrated_path) if (n_layer == 40 and n_expert == 256) else None
    if out.is_file():
        if calibrated is not None and is_uniform_profile_file(out, n_layer=n_layer, n_expert=n_expert):
            try:
                _atomic_write_bytes(out, calibrated)
            except OSError:                                   # Windows: the file is open in a running engine (os.replace: PermissionError / sharing violation): the uniform profile keeps working, the next setup tries again
                try:
                    out.with_name(out.name + ".part").unlink()
                except OSError:
                    pass
                return "existing"
            return "migrated"
        return "existing"
    if calibrated is not None:
        _atomic_write_bytes(out, calibrated)
        return "calibrated"
    _atomic_write_bytes(out, _uniform_profile_bytes(n_layer, n_expert))
    return "uniform"


def kqp_spill_active(env: dict | None = None) -> bool:
    """True when opt-in STRATA_KQP_SPILL=1 is enabled in `env` (or os.environ)."""
    e = os.environ if env is None else env
    v = str(e.get("STRATA_KQP_SPILL", "")).strip()
    return bool(v) and v != "0"


def write_uniform_profile(path, n_layer: int = 40, n_expert: int = 256, *, backend=None, env: dict | None = None, archs=None, calibrated_path: Path | str | None = None) -> None:
    """A uniform expert-cache profile (STRP v1): pairs interleaved across layers, expert-major (every layer's expert 0, then expert 1, ...).  The same bytes as Q4-GGUF's q4g_profile.py (81,944 B at 40 x 256).
    On Intel Arc (`sycl`), under `STRATA_HALO_Q4=1` on HIP Strix Halo (`gfx1151`), or under opt-in `STRATA_KQP_SPILL=1`, writes the calibrated STRP v1 ranking from `terminal/data/qwen4_strp_ranks.bin` (falling back to the uniform profile if absent)."""
    import struct
    if n_layer == 40 and n_expert == 256 and (str(backend or "").strip().lower() == "sycl" or halo_q4_active(backend, env=env, archs=archs) or kqp_spill_active(env)):
        calibrated = load_calibrated_profile(n_layer, n_expert, path=calibrated_path)
        if calibrated is not None:
            with open(path, "wb") as f:
                f.write(calibrated)
            return
    ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    with open(path, "wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
        for l, e in ranked:
            f.write(struct.pack("<HH", l, e))
        for l in range(n_layer):
            f.write(struct.pack("<%di" % n_expert, *table[l]))


#: Qwen4's KV is small (10 attention layers, 2 KV heads: 0.67 GiB at 32K in fp16, 2.7 GiB at 128K), so streaming it to RAM does not pay below 64K: measured on an A6000 held to a 12 GB budget,
#: UD-Q4_K_XL at 32K, --kv-resident 16384 gave 160 more expert slots (3,660 to 3,820) but cost 17 % of the prefill speed (2,719 to 2,243 tok/s, fp16 K/V).  The Unsloth rule applies from 64K up.
KV_RESIDENT_MIN_CTX = 65536


def kv_resident_args(vram_gb, ram_gb, ctx, *, unified: bool = False, kv: str = "fp16", backend=None, parallel: int = 1,
                     gpu_count: int = 1, per_card_vram_gb: float | None = None) -> list[str]:
    """Q4-ELASTIC + universal multi-slot KV spill: on a discrete card with at least 16 GB of RAM the older KV pages
    of a long context (C1 >= 64K) or high-concurrency multi-slot run stream to pinned RAM (`--kv-resident N`), so VRAM
    stays with the hot MoE expert cache across CUDA, HIP, and Intel SYCL.
    S4-serve: on >= 2 chats and >= 24 GB per-card VRAM, drop `--kv-resident` so the shared K/V pool stays on GPU.
    #12406: checks per-card VRAM (not summed aggregate multi-GPU VRAM) so 2x16 GB 1M configs keep --kv-resident 32768."""
    p = max(1, int(parallel or 1))
    if not vram_gb or not ram_gb or not ctx or (p <= 1 and int(ctx) < KV_RESIDENT_MIN_CTX):
        return []
    cards_n = max(1, int(gpu_count or 1))
    card_vram = float(per_card_vram_gb) if per_card_vram_gb is not None else (float(vram_gb) / float(cards_n) if cards_n > 1 else float(vram_gb))
    if p >= 2 and card_vram >= 24.0:
        return []
    from strata_control import gpu_fit
    n = gpu_fit.unsloth_kv_resident_default(float(vram_gb), float(ram_gb), int(ctx), kv=kv, uma=bool(unified), parallel=p,
                                            gpu_count=cards_n, per_card_vram_gb=card_vram)
    return ["--kv-resident", str(int(n))] if n else []


#: C3 (#9232/#9817): valid tensor counts for Qwen4-35B-A3B GGUF files (882 trunk-only, 911 2-shard w/ blk.40, 912 single-file bundle w/ PLE).
VALID_GGUF_TENSOR_COUNTS = frozenset({882, 911, 912})


def validate_gguf_header_before_copy(path: str | os.PathLike, backend: str = "cuda") -> dict:
    """C3 (#9232/#9817/#11171): inspect a Qwen4 GGUF header BEFORE copying 13-39 GB.

    Checks:
    - valid GGUF magic & header
    - qwen4exp / q4_lite geometry when metadata is present
    - supports 882 (trunk-only), 911 (standard 2-shard + blk.40), and 912 (single-file bundle w/ PLE) tensor counts
    - refuses any layer where `ffn_gate_exps` and `ffn_up_exps` differ in quant type (#11171) BEFORE copying
    Returns a dict: `{"ok", "error", "errors", "tensor_count", "single_file_bundle", "has_blk40", "mixed_gate_up_layers", "known_tensor_layout", "path"}`.
    """
    import re as _re
    p = Path(path)
    info: dict = {
        "ok": False, "error": None, "errors": [], "path": str(p),
        "tensor_count": 0, "tensors": 0, "single_file_bundle": False,
        "has_blk40": False, "mixed_gate_up_layers": [], "known_tensor_layout": False,
    }
    if not p.is_file():
        info["errors"] = [f"{p} does not exist"]
        info["error"] = info["errors"][0]
        return info
    try:
        tools_dir = Path(__file__).resolve().parents[1] / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import gguf_reader as G  # noqa: E402
        with open(p, "rb") as f:
            if f.read(4) != b"GGUF":
                info["errors"] = [f"{p.name} is not a valid GGUF file"]
                info["error"] = info["errors"][0]
                return info
        hdr = G.GGUFFile(p)
    except Exception as exc:  # noqa: BLE001
        info["errors"] = [f"could not read GGUF header of {p.name}: {exc}"]
        info["error"] = info["errors"][0]
        return info

    errors: list[str] = []
    md = dict(getattr(hdr, "metadata", None) or {})
    tensors = list(getattr(hdr, "tensors", None) or [])
    info["tensors"] = len(tensors)
    info["tensor_count"] = len(tensors)
    arch = str(md.get("general.architecture") or "").strip().lower()
    if arch and arch != "qwen4exp":
        errors.append(f"unexpected GGUF architecture {arch!r} (expected 'qwen4exp')")
    per_layer: dict[int, dict[str, tuple[int, str]]] = {}
    for t in tensors:
        name = str(getattr(t, "name", ""))
        ty = int(getattr(t, "type_id", getattr(t, "type", -1)))
        tn = str(getattr(t, "type_name", None) or getattr(G, "TYPES", {}).get(ty, str(ty)))
        if name == "per_layer_token_embd.weight":
            info["single_file_bundle"] = True
        if name.startswith("blk.40."):
            info["has_blk40"] = True
        m = _re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx < 40:
                per_layer.setdefault(layer_idx, {})[m.group(2)] = (ty, tn)
    mixed: list[int] = []
    for lidx, roles in sorted(per_layer.items()):
        g = roles.get("gate")
        u = roles.get("up")
        if g is not None and u is not None and g[0] != u[0]:
            mixed.append(lidx)
            errors.append(
                f"blk.{lidx}: ffn_gate_exps ({g[1]}) and ffn_up_exps ({u[1]}) have unequal quant types "
                f"(#11171; refused before copying)"
            )
    info["mixed_gate_up_layers"] = mixed
    info["known_tensor_layout"] = len(tensors) in VALID_GGUF_TENSOR_COUNTS
    info["errors"] = errors
    info["ok"] = len(errors) == 0
    info["error"] = "; ".join(errors) if errors else None
    return info


def supports_direct_native(backend: str | None) -> bool:
    """C4 (#11090): CUDA, HIP, and SYCL engines split merged GGUF tensors on load (gguf_reader.hpp:582-644),
    avoiding the 14-39 GB duplicate trunk copy. Metal keeps the split copy."""
    return str(backend or "cuda").strip().lower() in ("cuda", "hip", "sycl")


def read_gguf_split_meta(path: str | os.PathLike) -> dict | None:
    """Bounded, header-only read of a GGUF file's split metadata (`split.no`, `split.count`,
    `split.tensors.count`) and header `tensor_count`. Decodes all GGUF integer scalar types
    (including UINT16 for `split.no`/`split.count` and INT32/UINT32/UINT64 for `split.tensors.count`).
    Returns None when the file cannot be parsed as a full GGUF header (e.g. missing or stub file)."""
    import struct as _struct
    p = Path(path)
    try:
        from strata_control.gguf_preflight import _Reader, MAX_METADATA_KEYS, MAX_TENSORS
        with open(p, "rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size < 24:
                return None
            r = _Reader(stream, size)
            if r.take(4) != b"GGUF":
                return None
            version, tensors, keys = r.u32(), r.u64(), r.u64()
            if version not in (2, 3) or tensors > MAX_TENSORS or keys > MAX_METADATA_KEYS:
                return None
            want_int = {"split.no", "split.count", "split.tensors.count"}
            int_fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
            meta: dict[str, int] = {}
            for _ in range(keys):
                key = r.string(capture=True)
                kind = r.u32()
                if key in want_int and kind in int_fmts:
                    fmt = int_fmts[kind]
                    meta[key] = int(_struct.unpack(fmt, r.take(_struct.calcsize(fmt)))[0])
                else:
                    r.value(kind)
            return {
                "tensor_count": int(tensors),
                "split_no": meta.get("split.no"),
                "split_count": meta.get("split.count"),
                "split_tensors_count": meta.get("split.tensors.count"),
            }
    except Exception:                                        # noqa: BLE001 - unreadable / tiny stub file
        return None


def split_shards_header_mismatch(shard1: str | os.PathLike) -> str | None:
    """#12271: verify that sibling split GGUF shards (`...-00001-of-MMMMM.gguf` .. `MMMMM`) have
    consistent split metadata matching the C++ loader (`gguf_reader.hpp`).

    Unsloth's `engram/set_split.py` sets `split.no=1`, `split.count=2` on standalone BF16 PLE/engram
    shards while leaving a stale `split.tensors.count` (e.g. 882 vs shard-1's 912) or omitting it,
    which causes `--direct-native` multi-shard open to fail in `GgufModel::open`.
    Returns a plain mismatch description if shards disagree, else None."""
    p = Path(shard1)
    name = p.name
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name)
    if not m:
        return None
    no, total = int(m.group(1)), int(m.group(2))
    if total < 2 or no < 1 or no > total:
        return None
    prefix = name[: m.start()]
    suffix = f"-of-{total:05d}.gguf"
    sibs = [p.parent / f"{prefix}-{i:05d}{suffix}" for i in range(1, total + 1)]
    if not all(s.is_file() for s in sibs):
        return None
    metas = [read_gguf_split_meta(s) for s in sibs]
    if any(meta is None for meta in metas):
        return None
    for idx, (sib, meta) in enumerate(zip(sibs, metas)):
        sc = meta.get("split_count")
        if sc is not None and sc != total:
            return f"{sib.name} declares split.count={sc} (expected {total})"
        sn = meta.get("split_no")
        if sn is not None and sn != idx:
            return f"{sib.name} declares split.no={sn} (expected {idx})"
    t0 = metas[0].get("split_tensors_count")
    if t0 is not None:
        for sib, meta in zip(sibs[1:], metas[1:]):
            ti = meta.get("split_tensors_count")
            if ti is None or ti != t0:
                return (
                    f"split.tensors.count mismatch between {sibs[0].name} ({t0}) and "
                    f"{sib.name} ({'missing' if ti is None else ti})"
                )
        total_listed = sum(int(meta["tensor_count"]) for meta in metas)
        if total_listed != t0:
            return f"split tensor count sum mismatch (shards list {total_listed} tensors vs split.tensors.count={t0})"
    else:
        non_null = [(sib.name, meta["split_tensors_count"]) for sib, meta in zip(sibs, metas) if meta.get("split_tensors_count") is not None]
        if non_null and len({v for _, v in non_null}) > 1:
            return f"inconsistent split.tensors.count across shards ({', '.join(f'{n}={v}' for n, v in non_null)})"
    return None


def split_shards_complete(shard1: str | os.PathLike, *, planned_names=None) -> bool:
    """Match engine `strata::gguf_split_paths` (`gguf_split.hpp:23-49`) and `GgufModel::open`
    (`gguf_reader.hpp:755-761`): a GGUF named `...-NNNNN-of-MMMMM.gguf` requires every sibling
    `00001..MMMMM` beside it on disk AND matching split metadata (`split.tensors.count`, `split.no`,
    `split.count`). When a sibling is missing or carries a mismatched `split.tensors.count` (e.g.
    Unsloth's `engram/set_split.py` BF16 engram shard, #12271), direct-native loading would fail,
    so install falls back cleanly to `qwen4_split_gguf.py` (single-file `trunk40-*.gguf` + `--ple-gguf`)."""
    p = Path(shard1)
    name = p.name
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name)
    if not m:
        return True
    no, total = int(m.group(1)), int(m.group(2))
    if total < 1 or no < 1 or no > total:
        return True
    planned = {Path(x).name for x in (planned_names or ()) if x}
    prefix = name[: m.start()]
    suffix = f"-of-{total:05d}.gguf"
    for i in range(1, total + 1):
        sib = f"{prefix}-{i:05d}{suffix}"
        if sib in planned:
            continue
        if not (p.parent / sib).is_file():
            return False
    if split_shards_header_mismatch(p) is not None:
        return False
    return True


def link_or_use_ple(src_ple: str | os.PathLike, dst_ple: str | os.PathLike) -> Path:
    """C4 (#11090/#11305): hard-link an existing PLE table beside the model (0 extra disk bytes); if hard linking
    fails (cross-drive or filesystem without hard links), use `src_ple` in-place instead of copying 11.5-21.8 GB."""
    src, dst = Path(src_ple), Path(dst_ple)
    if dst.is_file():
        return dst
    if src.resolve() == dst.resolve():
        return src
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
        return dst
    except OSError:
        return src


def find_reusable_ple_table(search_dirs, preferred_kind: str | None = None, *, preferred_name: str | None = None, want_size: int | None = None, verify_hash: bool = False) -> Path | None:
    """C4/F12 (#11305/#10943): locate an existing pinned PLE table (IQ4_NL, Q5_1, Q8_0, BF16) across model folders
    by exact pinned size (and optional SHA-256) so 11.5-21.8 GB is never downloaded twice — and NEVER hard-link a
    wrong-size table (e.g., an 11.5 GB IQ4_NL table under a 21.8 GB Q8_0 filename)."""
    order = []
    target_size = int(want_size) if want_size and int(want_size) > 0 else None
    if preferred_name:
        for v in (*GGUF_PLE_SHARDS.values(), *GGUF_PLE_EXTRA.values()):
            if v[0] == preferred_name:
                order.append(v[:3])
                if target_size is None and v[1]:
                    target_size = int(v[1])
    if preferred_kind and preferred_kind in GGUF_PLE_SHARDS:
        if GGUF_PLE_SHARDS[preferred_kind][:3] not in order:
            order.append(GGUF_PLE_SHARDS[preferred_kind][:3])
        if target_size is None and GGUF_PLE_SHARDS[preferred_kind][1]:
            target_size = int(GGUF_PLE_SHARDS[preferred_kind][1])
    elif preferred_kind and preferred_kind in GGUF_PLE_EXTRA:
        if GGUF_PLE_EXTRA[preferred_kind][:3] not in order:
            order.append(GGUF_PLE_EXTRA[preferred_kind][:3])
        if target_size is None and GGUF_PLE_EXTRA[preferred_kind][1]:
            target_size = int(GGUF_PLE_EXTRA[preferred_kind][1])
    for k, v in GGUF_PLE_SHARDS.items():
        if v[:3] not in order:
            order.append(v[:3])
    for v in GGUF_PLE_EXTRA.values():
        if v[:3] not in order:
            order.append(v[:3])
    by_size = {int(sz): (name, sha) for name, sz, sha in order if sz}
    if target_size is not None:
        # F12: strictly require exact target byte size whenever kind, name, or size was requested.
        if target_size in by_size:
            by_size = {target_size: by_size[target_size]}
        else:
            by_size = {target_size: (preferred_name or "", "")}
    candidates: list[Path] = []
    for d in search_dirs or ():
        if not d:
            continue
        base = Path(d)
        if not base.is_dir():
            continue
        for sub in (base, base / "ngram"):
            if not sub.is_dir():
                continue
            try:
                for p in sub.iterdir():
                    if p.is_file() and p.suffix.lower() == ".gguf":
                        st_sz = p.stat().st_size
                        if st_sz in by_size:
                            candidates.append(p)
            except OSError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda p: (0 if (preferred_name and p.name == preferred_name) else 1, p.name.lower()))
    if not verify_hash:
        return candidates[0]
    import hashlib as _hl
    for p in candidates:
        exp_sha = by_size[p.stat().st_size][1]
        if not exp_sha:
            continue
        h = _hl.sha256()
        with open(p, "rb") as f:
            while True:
                blk = f.read(8 * 1024 * 1024)
                if not blk:
                    break
                h.update(blk)
        if h.hexdigest() == exp_sha:
            return p
    return None


def gguf_engine_args(trunk, ple_shard, *, pack=None, profile=None, mtp_rt=None, vision=None, loop=None, ctx=None, kv=None, spec_k=None, vram_gb=None, ram_gb=None, unified: bool = False, backend=None, parallel: int = 1, direct_native: bool = False, dense_gguf=None, gpu_count: int = 1, per_card_vram_gb: float | None = None) -> list[str]:
    """The engine's arguments of the GGUF build: `--native <model>` (plus `--native-dense-gguf` when using a split trunk view
    or explicit W1 light dense file; C4 drops `--native-dense-gguf` when `direct_native=True` and `dense_gguf is None`),
    `--ple-gguf <shard 2>`, `--mtp <rt> --spec K`, and `--kv-resident N` (dropped on >=2 chats & >=24 GB per S4)."""
    out = (["--pack", str(pack)] if pack else []) + ["--native", str(trunk)]
    if dense_gguf is not None:
        out += ["--native-dense-gguf", str(dense_gguf)]
    elif not direct_native:
        out += ["--native-dense-gguf", str(trunk)]
    out += ["--ple-gguf", str(ple_shard)]
    if profile:
        out += ["--expert-profile", str(profile)]
    out += gguf_run_args(backend)
    if kv_flag_wanted(backend):
        out += ["--kv", kv if kv_ready(GGUF_BUILD, kv) else kv_default(GGUF_BUILD)]          # the K/V format (default int8: same quality as fp16, faster prompt reading); a format not ready (fp8 for now) becomes the default
    out += loop_engine_args(loop, GGUF_BUILD)             # the GGUF build's coda is universal
    if vision:
        out += ["--vision"]                      # a bare flag: the picture reader is the run config's "vision" section (strata-vision with the mmproj), as for Flash-Next
    out += (([ENGINE_FILE_FLAGS["mtp"], str(mtp_rt)] + gguf_spec_args(spec_k)) if mtp_rt and not loop_drops_mtp(GGUF_BUILD, backend, loop) else GGUF_PLAIN_SPEC)      # Loop on: no --mtp (loop_drops_mtp)
    if ctx:
        out += ["--max-context", str(int(ctx))]
        if not gguf_kv_grow(backend):          # R9700-DEC: where the K/V grows on the card (--kv-grow), it is not streamed to RAM: the engine turns --kv-grow off beside --kv-resident N
            out += kv_resident_args(vram_gb, ram_gb, ctx, unified=unified, kv=kv if kv in KV_CHOICES["gguf"] else KV_DEFAULT["gguf"], backend=backend, parallel=parallel, gpu_count=gpu_count, per_card_vram_gb=per_card_vram_gb)
    return out

#: every file the family knows (any build, the PLE tables, the sidecar, the Vision shard, the Loop file)
ALL_FILES = tuple(FILES)


def build_file(build: str = DEFAULT_BUILD) -> str:
    try:
        return MODEL_FILES[build]
    except KeyError:
        raise KeyError(build) from None


def ple_file(ple: str = DEFAULT_PLE) -> str:
    try:
        return PLE_FILES[ple]
    except KeyError:
        raise KeyError(ple) from None


def ple_on_disk(wanted: str, asked, present) -> tuple[str, str | None]:
    """(table, note): the PLE table a setup run of a .strata build uses.  The one the person named (`asked`) is theirs.  Otherwise the recommended one (`wanted`), unless it is not on the disk and the other
    table is: the two are interchangeable (Q8_0 is the better of the two, Q4 starts and serves as well), so a PC that already holds a complete table is never sent to download the other one: a re-plan after
    an update chose Q8_0, the 21.8 GB download then failed, and a model that had been working did not start (#8196).  `present(file name)` says whether that file is on the disk, whole.  `note` is one
    plain sentence when the table changed, else None."""
    if asked or wanted not in PLE_FILES:
        return (asked or wanted), None
    if present(PLE_FILES[wanted]):
        return wanted, None
    for other in PLE_KINDS:
        if other != wanted and present(PLE_FILES[other]):
            return other, f"the {other} PLE table is already on this computer, so it is used and the {wanted} one is not downloaded"
    return wanted, None


def files_of(build: str | None = None, vision: bool = DEFAULT_VISION, mtp: bool = DEFAULT_MTP, ple: str | None = None, loop: bool = DEFAULT_LOOP) -> list[str]:
    """The files one choice needs, in download order: the model, the PLE table, then the Vision shard, the MTP sidecar and the Loop file when wanted (Loop only when on).  `build` None is the default build."""
    build = build or DEFAULT_BUILD
    ple = ple or DEFAULT_PLE
    return [build_file(build), ple_file(ple)] + ([VISION_FILE] if vision else []) + ([MTP_FILE] if mtp else []) + ([LOOP_FILE] if loop else [])


def size_of(name: str) -> int | None:
    got = FILES.get(name)
    return got[0] if got else None


def size_in(folder, name: str) -> int | None:
    """The size a file of this name is expected at in : the earlier v2 size when that is the file there (a valid install), else the current pin."""
    try:
        have = (Path(folder) / name).stat().st_size
    except OSError:
        have = None
    return have if (have is not None and generation_of(name, have) == TIER_V2_NAME) else size_of(name)


def tier_update(folder, build: str | None) -> dict | None:
    """Is an earlier (.strata v2) Compact or Balanced installed in `folder` and the v3 file available for it?  The answer for the "update available: v3" mark of the app and the Terminal:
    {"build", "name", "path", "from": "v2", "to": "v3", "old_bytes", "new_bytes", "sha256": the v3 pin's}, or None (no such file, already v3, another size, a mark that names another file, a partial file).
    The v2 file is a valid install: nothing here changes it, and no other part of Strata fetches v3 on its own.  Cheap: one stat and the small finish mark."""
    if build not in BUILDS:
        return None
    name = MODEL_FILES[build]
    if name not in FILES_V2:
        return None
    p = Path(folder) / name
    try:
        if not p.is_file() or p.stat().st_size != FILES_V2[name][0] or p.with_name(p.name + ".part").exists():
            return None
        try:
            mark = p.with_name(p.name + ".done").read_text(encoding="utf-8", errors="replace")
        except OSError:
            mark = ""
        if v2_mark_state(mark) == "other":
            return None
    except OSError:
        return None
    return {"build": build, "name": name, "path": str(p), "from": TIER_V2_NAME, "to": TIER_V3_NAME, "old_bytes": FILES_V2[name][0], "new_bytes": FILES[name][0], "sha256": FILES[name][1]}


def tier_update_hint(build: str | None, backend=None, vram_gib=None, ctx=None, pictures: bool | None = None) -> str | None:
    """The one plain line for AMD (HIP) and Intel Arc (SYCL) when the v3 file would not fit the card but the v2 one does AND the route stays on strata-q4-lite (a saved config that is not moved: the q4-lite fit
    numbers).  None otherwise (an NVIDIA card, a fitting v3, or a tier whose update goes to the main route, which every AMD and Intel tier does since 0.2.34: there v3 runs faster, not slower)."""
    be = str(backend or "").lower()
    if build not in BUILDS or be not in ("hip", "sycl") or build not in qwen4_fit.BUILD_BYTES_V2:
        return None
    if uses_main_converter(build, be, vram_gib=vram_gib, ctx=ctx, model_bytes=qwen4_fit.BUILD_BYTES[build], pictures=pictures):
        return None                                           # the v3 file runs on the main route there: faster, not slower
    new_fits = qwen4_fit.fits_card(build, vram_gib, ctx)
    old_fits = qwen4_fit.fits_card(build, vram_gib, ctx, model_bytes=qwen4_fit.BUILD_BYTES_V2[build])
    return TIER_AMD_SLOWER_NOTE if (new_fits is False and old_fits is True) else None


TIER_AMD_SLOWER_NOTE = "v3 may run slower on this PC."


def sha256_of(name: str) -> str | None:
    got = FILES.get(name)
    return got[1] if got else None


def total_bytes(names) -> int:
    return sum(FILES[n][0] for n in names)


def model_key(build: str = DEFAULT_BUILD) -> str:
    """"Compact" -> the lower-case model id in a config's model_name: qwen4-35b-a3b-compact."""
    if build not in ALL_BUILDS and build not in GGUF_QUANTS:
        raise KeyError(build)
    return TAG + build.lower()


def build_of_model_name(model_name: str | None) -> str | None:
    """"qwen4-35b-a3b-ultra" -> "Ultra", None for any other model (the bare family id names the default build)."""
    low = str(model_name or "").lower()
    if low == FAMILY:
        return DEFAULT_BUILD
    for b in (*ALL_BUILDS, *(g for g in GGUF_QUANTS if g not in ALL_BUILDS)):
        if low == TAG + b.lower():
            return b
    return None


def build_of_converted_file(path) -> str | None:
    """"Compact.gguf" / "Balanced.gguf" / "Ultra.gguf" (from main_paths / metal_paths) -> build name, else None."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    for b in BUILDS:
        if name == b + ".gguf":
            return b
    return None


def saved_route_env(cfg, args=None) -> dict | None:
    """The route a SAVED run config is on, as the `env` argument of the route functions (uses_standalone_host, vision_ready, mtp_ready, loop_ready, ...; the process environment plus a marker, because those
    functions read their other switches from the same dict): the environment with STRATA_QWEN4_ON_MAIN=1 (a marker only: no code reads the retired switch) for a config converted for the main `strata`
    (--pack + <Tier>.gguf), the environment with SAVED_Q4LITE_ENV for a .strata tier saved on `strata-q4-lite` (its exe is the standalone program, no --pack), None for everything else (a config of another build,
    an unknown exe).  THE ROUTE RULE (main_route_default) CHOOSES A ROUTE FOR A FRESH INSTALL OR AN UPDATE; IT IS NEVER APPLIED TO A START THAT ALREADY HAS ITS ROUTE: a saved q4-lite config is a q4-lite start
    until the one-time move (qwen4_move) rewrites it; no switch changes that any more (STRATA_QWEN4_ON_MAIN is retired, 0.2.34)."""
    if not isinstance(cfg, dict):
        return None
    if is_main_converted_config(cfg, args):
        return {**os.environ, QWEN4_ON_MAIN_ENV: "1"}
    arg_list = [str(a) for a in (args if args is not None else (cfg.get("args") or []))]
    be = str(cfg.get("backend") or "cuda").strip().lower()
    if be in MAIN_BACKENDS and "--pack" not in arg_list and build_of_config(cfg, arg_list) in BUILDS and program_of(cfg.get("exe")) == STRATA_PROGRAM:
        return {**os.environ, SAVED_Q4LITE_ENV: "1"}          # the one thing that keeps a tier on q4-lite (no package holds it): the move rewrites the config
    return None


def is_main_converted_config(cfg, args=None) -> bool:
    """True when `cfg` is a saved run config for a `.strata` tier converted for the main `strata` engine on CUDA / HIP / SYCL
    (exe is `strata`, args contain `--pack` and `--native <Tier>.gguf` with main-route markers `--kv-grow` or `/main/` path)."""
    if not isinstance(cfg, dict):
        return False
    be = str(cfg.get("backend") or "cuda").strip().lower()
    if be not in MAIN_BACKENDS:
        return False
    if program_of(cfg.get("exe")) != GGUF_PROGRAM:
        return False
    arg_list = [str(a) for a in (args if args is not None else (cfg.get("args") or []))]
    if "--pack" not in arg_list:
        return False
    m = model_arg(arg_list)
    if not m or not str(m).lower().endswith(".gguf"):
        return False
    m_norm = str(m).replace("\\", "/").lower()
    if "--kv-grow" not in arg_list and f"/{MAIN_SUBDIR}/" not in m_norm:
        return False
    build = build_of_model_name(cfg.get("model_name")) or build_of_converted_file(m)
    return build in BUILDS


def build_of_config(cfg, args=None) -> str | None:
    """The build a run config is for: its model_name when that names one, else the model file its arguments name (a .strata build, a converted tier GGUF, or a quant's GGUF shard or trunk view), else None.  A config copied to a
    new model_name ("qwen4-35b-a3b-ultra-loop", a profile of the bench) still runs the same file, so every decision that depends on the build (Loop, the draft layer, pictures) reads it from here (#8403)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    named = build_of_model_name(cfg.get("model_name"))
    if named:
        return named
    path = model_arg(args if args is not None else cfg.get("args"))
    named = build_of_file(path) or build_of_converted_file(path) or build_of_gguf_file(path)
    if named:
        return named
    if str(path or "").lower().endswith(".gguf"):             # a GGUF of the person's own (an imported or custom-label build): the engine of the GGUF builds, as the app host reads it (qwen4.mjs qwen4BuildOfConfig)
        return GGUF_BUILD
    return None


def build_of_custom_strata(cfg: dict) -> str | None:
    """#9322: the known native tier recorded by the importer for a renamed Qwen4 .strata file."""
    if cfg.get("custom") is not True or cfg.get("base_family") != FAMILY:
        return None
    if not str(model_arg(cfg.get("args")) or "").lower().endswith(".strata"):
        return None
    base = cfg.get("base_model")
    return base if base in BUILDS else None


def build_of_file(path) -> str | None:
    """"Qwen4-35B-A3B-Balanced.strata" -> "Balanced", None for anything else."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    for b, f in MODEL_FILES.items():
        if name == f:
            return b
    return None


def is_qwen4_model_path(path) -> bool:
    """True when a path names a Qwen4-35B-A3B file of the family (a build, the sidecar, the Vision shard, a PLE table or the Loop file)."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.startswith((FILE_PREFIX.lower(), "swift-" + FILE_PREFIX.lower())) and name.endswith((".strata", ".gguf", ".safetensors"))          # UkisAI publishes its files as Swift-Qwen4-35B-A3B-GSQ-RCO-*


def engine_args(model: str | os.PathLike, *, ple: str | os.PathLike | None = None, mtp: str | os.PathLike | None = None, vision: str | os.PathLike | None = None,
                loop: str | os.PathLike | None = None, ctx: int | None = None, device: int | None = None, kv: str | None = None, backend: str | None = None) -> list[str]:
    """The engine's arguments for a .strata build (Compact / Balanced / Ultra): `--model P --ple-gguf P --max-ctx N` (+ `--device N`), CORE-API.md section 0.  An optional flag the engine does not take
    yet is NOT written (it would exit 2): `loop`, `vision` and `mtp` count only when STRATA_BUILD_FLAG_READY says so.  The MTP sidecar is NOT put here by the launcher: like Ling's, it is kept in the
    run config's `qwen4_mtp` and turned into the engine's flags at the start (mtp_engine_args), so Auto / On / Off can decide."""
    f = STRATA_BUILD_FLAGS
    ready = STRATA_BUILD_FLAG_READY
    out = [f["model"], str(model)]
    if ple:
        out += [f["ple"], str(ple)]
    if ctx:
        out += [f["ctx"], str(qwen4_fit.clamp_context(None, ctx))]        # a .strata build takes up to qwen4_fit.MAX_CONTEXT_STRATA: the largest it takes goes to the engine
    if device is not None:
        out += [f["device"], str(int(device))]
    out += strata_kv_args(kv, build_of_file(model), backend)            # `--kv int8` (the engine's own default is fp16): only once the host takes the flag (KV_READY), else nothing
    if loop and ready["loop"]:
        out += loop_engine_args(loop, build_of_file(model), backend)
    if vision and strata_vision_ready():
        out += [f["vision"], str(vision)]
    if mtp and ready["mtp"]:
        out += [f["mtp"], str(mtp), *STRATA_SPEC_ARGS]
    return out


_WIN_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_relative_strata_ref(raw: str) -> bool:
    return bool(raw) and not os.path.isabs(raw) and not raw.startswith(("/", "\\")) and not _WIN_DRIVE.match(raw)


def resolve_mtp_strata_file(rt_dir: Path, raw: str) -> Path | None:
    """Resolve a `strata_file` value from `<rt>/experts.txt` (relative to `rt_dir` since #13252, or absolute). Returns the path if the file exists."""
    val = str(raw or "").strip()
    if not val:
        return None
    cand = (Path(rt_dir) / Path(val.replace("\\", "/"))) if _is_relative_strata_ref(val) else Path(val)
    try:
        return cand if cand.is_file() else None
    except OSError:
        return None


def repair_mtp_experts_path(mtp) -> bool:
    """Self-heal an existing `<rt>/experts.txt` whose `strata_file` holds an unreachable foreign/moved absolute path (e.g. Windows/WSL bind mount, #13252)
    by locating the `.strata` file in `rt` or its ancestor model folders and rewriting `strata_file` relative to `rt`. Returns True when updated."""
    p = Path(str(mtp))
    exp = p / "experts.txt"
    if not exp.is_file() or exp.is_symlink():
        return False
    try:
        raw_text = exp.read_text(encoding="utf-8")
    except OSError:
        return False
    lines = raw_text.splitlines()
    idx, ref = None, None
    for i, line in enumerate(lines):
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0] == "strata_file":
            idx, ref = i, parts[1].strip()
            break
    if idx is None or not ref or resolve_mtp_strata_file(p, ref) is not None:
        return False
    name = re.split(r"[/\\]", ref)[-1].strip()
    if not name or not name.lower().endswith(".strata"):
        return False
    found = None
    for ancestor in (p, *list(p.parents)[:4]):
        cand = ancestor / name
        try:
            if cand.is_file():
                found = cand
                break
        except OSError:
            continue
    if found is None:
        return False
    try:
        new_ref = os.path.relpath(str(found.resolve()), str(p.resolve())).replace("\\", "/")
    except ValueError:
        new_ref = str(found.resolve())
    lines[idx] = f"strata_file {new_ref}"
    new_text = "\n".join(lines) + "\n"
    try:
        from strata_control import atomic
        atomic.write_text(exp, new_text)
        return True
    except OSError:
        return False


def mtp_files_missing(mtp, *, gguf: bool = False, metal: bool = False, main: bool = False) -> str | None:
    """The file of the draft layer the run config names that is NOT on the disk (its name), None when the layer is whole.  setup marks a step done once and the start used to trust the config:
    a deleted or moved derived file ended the start with "cannot open ...".  The GGUF builds: the runtime folder holds dense.bin (qwen4_gguf_mtp_rt); a Mac tier: the folder (`rt`) AND
    the converted GGUF beside it (METAL_MTP_GGUF); a main-engine `.strata` tier: `<rt>/{dense.bin, dense.txt, experts.txt}` plus the `strata_file` referenced inside `experts.txt`;
    a .strata tier on the standalone host: the sidecar file itself."""
    p = Path(str(mtp))
    if metal:
        if not p.is_dir():
            return p.name
        if not (p.parent / METAL_MTP_GGUF).is_file():
            return METAL_MTP_GGUF
        try:                                                # the GGUF reads the MTP experts from the .strata it was made from: that file must still be there (a UD build records it)
            src = p.parent / METAL_MTP_SOURCE_FILE
            if src.is_file() and not Path(src.read_text(encoding="utf-8").strip()).is_file():
                return METAL_MTP_SOURCE_FILE
        except OSError:
            return METAL_MTP_SOURCE_FILE
        return None
    if main:
        for req in ("dense.bin", "dense.txt", "experts.txt"):
            if not (p / req).is_file():
                return str(Path(p.name) / req)
        try:
            for line in (p / "experts.txt").read_text(encoding="utf-8").splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) == 2 and parts[0] == "strata_file":
                    ref = parts[1].strip()
                    if resolve_mtp_strata_file(p, ref) is None:
                        return re.split(r"[/\\]", ref)[-1] or ref
        except OSError:
            return str(Path(p.name) / "experts.txt")
        return None
    if gguf:
        return None if (p / "dense.bin").is_file() else str(Path(p.name) / "dense.bin")
    return None if p.is_file() else p.name


def required_files_missing(args) -> list[str]:
    """The prepared files a start's own arguments name that are not on the disk: the trunk view (--native, --native-dense-gguf), the PLE shard (--ple-gguf), the pack folder (--pack), the expert profile
    (--expert-profile) and a .strata build's model (--model).  A relative value is not judged (nothing to check it against).  The model cannot start without them: the start says which one."""
    flags = {"--native": "file", "--native-dense-gguf": "file", "--ple-gguf": "file", "--expert-profile": "file", "--model": "file", "--pack": "dir"}
    out, seen = [], set()
    words = [str(a) for a in args or []]
    for i, a in enumerate(words[:-1]):
        kind = flags.get(a)
        value = words[i + 1]
        if kind is None or value.startswith("--") or not os.path.isabs(value) or value in seen:
            continue
        seen.add(value)
        ok = Path(value).is_dir() if kind == "dir" else Path(value).is_file()
        if not ok:
            out.append(value)
    return out


METAL_MTP_SOURCE_FILE = "mtp-source.txt"                  # beside the converted draft layer: the path of the MTP.strata it was made from (the GGUF reads its experts from there, so that file must stay)


#: Intel Arc (sycl), a GGUF build with the draft layer: the draft layer's projections as 4-bit copies and one norm per hyper-connection stream (GATE-INTEL, 2026-12-08, Arc Pro B70 Windows, 4K prompt, 64 greedy
#: tokens, parity 64/64 in every arm, the release-pinned mtp-rt / in-file blk40): UD-Q4_K_XL plain 160.8 tok/s, the Control's MTP argv before 97.0, with `--mtp-q4 proj` 160.3, with both 167.1; GSQ-RCO-IQ3_S plain 160.2,
#: before 110.6, with proj 179.1, with both 184.6 (1.15x).  Only sycl: the argv of CUDA, HIP and Metal is unchanged.  drafting.MTP_ONLY_FLAGS strips both with the drafter.  The .strata tiers do not get them yet.
SYCL_GGUF_MTP_ARGS = ("--mtp-q4", "proj", "--mtp-hnorm", "stream")


def main_spec_deep_backend(backend, components=None, archs=None, *, exe=None) -> str | None:
    """The backend name for mtp_engine_args(main_deep=...) when the main route's MTP depth follows the context (MAIN_SPEC_DEEP and an engine that declares strata_spec_long_ctx), else None.
    hip: "hip-wmma" (--spec 4) when every HIP card the engine runs on (``archs``: serve.qwen4_kind.engine_card_archs, the card of the start; else the ones this PC shows) is a
    gfx11 / gfx12 part, else "hip" (--spec 3).  Integrated chips (engine_component.HIP_IGPU_ARCHS) are left out while a card with memory of its own is there, as the
    Windows probe and the Automatic card choice do: a Linux AM5 PC lists its gfx1036 iGPU in the KFD topology beside the RX 7900.  An arch that cannot be read: "hip"."""
    be = str(backend or "cuda").strip().lower()
    if be not in MAIN_SPEC_DEEP:
        return None
    if be == "hip":
        found = _hip_archs_detected(archs)
        try:
            from strata_control.engine_component import HIP_IGPU_ARCHS as igpu
        except Exception:                                # noqa: BLE001 - no list: every card counts, as before
            igpu = ()
        found = [a for a in found if a not in igpu] or found
        return "hip-wmma" if found and all(HIP_WMMA_ARCH.match(a) for a in found) else "hip"
    if MAIN_SPEC_DEEP[be][1] is None:              # no context cutoff: plain --spec K, which every main engine takes
        return be
    decl = (engine_declares_for(ENGINE_CAPABILITY_FLAGS["spec_long_ctx"], components, be, exe=exe)
            if exe is not None else engine_declares_for(ENGINE_CAPABILITY_FLAGS["spec_long_ctx"], components, be))
    return be if decl else None


def mtp_engine_args(mtp: str | os.PathLike | None, mode: str | None = "auto", gguf: bool = False, spec_k=None, metal: bool = False, mac_gguf: bool = False, sycl: bool = False, main: bool = False, main_deep: str | None = None, min_p=None, mtp_q4=None) -> list[str]:
    """The sidecar's flags for a start: nothing for off or no file; `--mtp FILE` for auto and on (the engine's own rule decides in auto, as for the other speculative sidecars).  PROVISIONAL (see ENGINE_FILE_FLAGS).
    On a Mac (`metal`, a .strata tier): `--mtp <rt>` only, the depth stays the `--spec 2` already in the arguments (Q4-METAL's measurements).
    On the main `strata` engine (`main`, a `.strata` tier on CUDA/HIP/SYCL): `--mtp <rt> --spec <K>` (default K=2); with `main_deep` (a backend of MAIN_SPEC_DEEP whose engine
    declares strata_spec_long_ctx) and no K of its own: `--mtp <rt> --spec 3 --spec-long-ctx N`; hip (no cutoff): `--mtp <rt> --spec 4` on gfx11 / gfx12, `--spec 3` elsewhere.
    On the GGUF build `mtp_q4` (head | proj | all, the config's qwen4_mtp_q4) adds the drafter's Q4_0 copies; SYCL keeps its measured pair instead."""
    if not mtp or str(mode or "auto").lower() == "off":
        return []
    if mac_gguf:                                           # a UD build on a Mac (Q4-METAL2, M5 Max): `--mtp <rt> --spec 3`, no --spec-min-p
        return [ENGINE_FILE_FLAGS["mtp"], str(mtp), "--spec", str(int(spec_k) if spec_k else GGUF_SPEC_DEFAULT_K)]
    if metal:
        return [ENGINE_FILE_FLAGS["mtp"], str(mtp)]
    if main:
        deep = MAIN_SPEC_DEEP.get(str(main_deep or "").lower()) if not spec_k else None
        if deep:
            if deep[1] is None:                            # hip: the deeper window at every context
                return [ENGINE_FILE_FLAGS["mtp"], str(mtp), "--spec", deep[0]]
            return [ENGINE_FILE_FLAGS["mtp"], str(mtp), "--spec", deep[0], "--spec-long-ctx", deep[1]]
        return [ENGINE_FILE_FLAGS["mtp"], str(mtp), "--spec", str(int(spec_k) if spec_k else 2)]
    if not gguf:                                           # a .strata build: the engine's own spelling, only when it takes it (STRATA_BUILD_FLAG_READY["mtp"])
        spec = ["--spec", str(int(spec_k))] if spec_k else list(STRATA_SPEC_ARGS)
        return [STRATA_BUILD_FLAGS["mtp"], str(mtp), *spec] if STRATA_BUILD_FLAG_READY["mtp"] else []
    out = [ENGINE_FILE_FLAGS["mtp"], str(mtp)] + gguf_spec_args(spec_k, min_p)
    if sycl:
        out += list(SYCL_GGUF_MTP_ARGS)
    elif mtp_q4 in ("proj", "head", "all"):
        out += ["--mtp-q4", mtp_q4]
    return out


# ---- download sources (the shipped list is the private Hugging Face repo until `released` is true) ----

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "qwen4-sources.json"
SOURCE_ENV = "STRATA_QWEN4_SOURCE"
SHOW_ENV = "STRATA_QWEN4_SHOW"
HF_REPO = "strata-engine/Qwen4-35B-A3B-Strata"


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None, rehost=None) -> list[dict]:
    """The download sources in the order they are tried: the config's "qwen4_source", the environment's STRATA_QWEN4_SOURCE (a base URL), then the shipped list, which counts only when
    `released` is true.  Each is {"kind": "http", "base": url, "files": {name: [urls]}?}.  A file nobody lists falls back to base + "/" + name.  Never raises on a bad file.
    `rehost` (setup.qwen4_sources passes it): a function applied to every URL of the shipped list, so its downloads follow the host the person chose (#8039); a source set by hand is used as written."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("qwen4_source"))
    if env.get(SOURCE_ENV):
        out += _normalise(env[SOURCE_ENV])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:        # THE release switch: the shipped sources count only when this one word is true
            out += [_rehosted(src, rehost) for src in _normalise(data.get("sources"))] if rehost else _normalise(data.get("sources"))
    except (OSError, ValueError):
        pass
    return out


def _rehosted(src: dict, rehost) -> dict:
    files = {k: ([rehost(u) for u in v] if isinstance(v, list) else rehost(v)) for k, v in (src.get("files") or {}).items()}
    return {**src, "base": rehost(src["base"]) if src.get("base") else src.get("base", ""), "files": files}


def released(shipped: Path | None = None) -> bool:
    """Is Qwen4-35B-A3B released: the one switch in data/qwen4-sources.json (`"released": true`).  Released: the model is in every model list and its shipped sources are used.  Not released:
    it is listed only when a source is configured by hand, its files are on the disk, or STRATA_QWEN4_SHOW=1 (the tests and the owner)."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def shown(env: dict | None = None) -> bool:
    """STRATA_QWEN4_SHOW=1: list the family without a source or a file."""
    return (os.environ if env is None else env).get(SHOW_ENV) == "1"


def _normalise(item) -> list[dict]:
    if isinstance(item, str):
        return [{"kind": "http", "base": item.rstrip("/"), "files": {}}] if item.startswith(("http://", "https://")) else []
    if isinstance(item, dict):
        base = str(item.get("base") or "").rstrip("/")
        files = item.get("files") if isinstance(item.get("files"), dict) else {}
        if base.startswith(("http://", "https://")) or files:
            out = {"kind": "http", "base": base, "files": files}
            site = str(item.get("site") or "").strip().lower()
            if site:                                       # which host this is (strata_control/qwen4_hosts.py orders the tagged ones by the Download source setting)
                out["site"] = site
            return [out]
        return []
    if isinstance(item, list):
        return [x for sub in item for x in _normalise(sub)]
    return []


def urls_for(name: str, source: dict, subdir: str = "") -> list[str]:
    """The URL of one file at one source (one entry: the biggest file, 28 GB, is below Hugging Face's per-file limit, so nothing is split).  `subdir`: the folder of the repo the file is in
    (the tokenizer files are in tokenizer/); a source's own listing of the file wins."""
    listed = (source.get("files") or {}).get(name)
    if listed:
        return [listed] if isinstance(listed, str) else list(listed)
    base = source.get("base") or ""
    if not base:
        return []
    return [f"{base}/{subdir.strip('/') + '/' if subdir else ''}{REMOTE_NAMES.get(name, name)}"]


def offered(folder: str | os.PathLike | None = None, env: dict | None = None, cfg: dict | None = None) -> bool:
    """Is the family in the menus: released, a source set by hand, STRATA_QWEN4_SHOW=1, or at least one model file already in `folder`."""
    if released() or sources(env, cfg) or shown(env):
        return True
    return bool(folder is not None and (any(n in local_files(folder) for n in MODEL_FILES.values()) or local_gguf_files(folder)))


def find_file(name: str, model: str | os.PathLike | None, extra_dirs=(), *, aliases: tuple[str, ...] = ()) -> Path | None:
    """Find a file beside the model or in extra_dirs. Try the managed name first and check its pinned size."""
    dirs = ([Path(model).parent] if model else []) + [Path(d) for d in extra_dirs]
    pin = size_of(name)
    for filename in (name, *aliases):
        for d in dirs:
            p = d / filename
            try:
                if p.is_file() and (pin is None or size_matches(name, p.stat().st_size)):
                    return p
            except OSError:
                continue
    return None


def find_mtp(model: str | os.PathLike | None, extra_dirs=()) -> Path | None:
    return find_file(MTP_FILE, model, extra_dirs, aliases=(REMOTE_NAMES[MTP_FILE],))


def find_vision(model: str | os.PathLike | None, extra_dirs=()) -> Path | None:
    return find_file(VISION_FILE, model, extra_dirs)


def local_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The family's files that are already in `folder` (by name; a size that is not the pinned one is left out): the family is offered for these even with no source."""
    found: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in FILES.items():
        p = base / name
        try:
            if p.is_file() and size_matches(name, p.stat().st_size):        # v3 or the earlier v2 file
                found[name] = p
        except OSError:
            continue
    return found


def local_gguf_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The family's GGUF shard 1 files that are already in `folder` at any pinned size (current or earlier Unsloth revision)."""
    found: dict[str, Path] = {}
    base = Path(folder)
    for build in GGUF_QUANTS:
        pins = gguf_shard1_pins(build)
        if not pins:
            continue
        raw_name = pins[0][0]
        sizes = {int(pin[1]) for pin in pins if pin[1] is not None}
        name = raw_name.rsplit("/", 1)[-1]
        if not name or not sizes:
            continue
        p = base / name
        try:
            if p.is_file() and p.stat().st_size in sizes:
                found[name] = p
        except OSError:
            continue
    return found


# ---- the RAM the system keeps (owner rule, 0.2.26): 2 GiB for "Full performance", 20 % of the physical RAM for "Leave room for my work", the person's own RAM-reserve setting over both ----
#: The engines' flag for it, by SOURCE of the build.  strata-q4-lite (the .strata builds on CUDA and HIP): `--ram-reserve-mib N` (ELASTIC, branch f-0226-q4-ramfirst-q4: the pinned-RAM budget for experts is the
#: physical RAM minus this; `--ram-budget-mib` would override the budget directly and the app never passes it).  The qwen4exp `strata` (the UD GGUF builds and the Mac .strata tier on Metal) has NO reserve
#: flag today (None here: filled when INT accepts one for that engine), so nothing is passed there; the person's own reserve (Settings) still reaches it as the host's STRATA_RAM_KEEP_GIB, as before.
RAM_RESERVE_FLAG = {"strata": "--ram-reserve-mib", "gguf": None}
RAM_RESERVE_SYSTEM_MIB = 2048                      # "Full performance": the system keeps 2 GiB
RAM_RESERVE_WORK_FRACTION = 0.20                   # "Leave room for my work": 20 % of the physical RAM
#: The VIDEO memory "Leave room for my work" keeps free on a display GPU: scaled by card size
#: (A8: engine WDDM floor 640 / 960 / 1280 MiB + 256 MiB = 896 / 1216 / 1536 MiB on 8 / 12 / 16 GB cards,
#: 1024 MiB above 16 GB, 1024 MiB floor on Windows Radeon (#11304/#8221), 0 on headless / UMA / Metal, #10666 / #10791).
#: Passed via the main `strata` engine's `--vram-reserve-mib`.
#: VRAM_RESERVE_WORK_MIB stays 1536 (the 16 GB / unknown-card ceiling); server/qwen4.mjs QWEN4_VRAM_RESERVE_WORK_MIB mirrors it.
VRAM_RESERVE_WORK_MIB = 1536
VRAM_RESERVE_WORK_LARGE_MIB = 1024
VRAM_RESERVE_WORK_OVERHEAD_MIB = 256
VRAM_RESERVE_WORK_WIN_HIP_MIN_MIB = 1024
RAM_RESERVE_PROFILES = ("work", "performance")
RAM_RESERVE_DEFAULT_PROFILE = "work"               # the app's own default of the Computer use choice


def qwen4_vram_reserve_work_mib(vram_gib=None, *, backend=None, windows: bool | None = None) -> int:
    """A8: display-card VRAM reserve (MiB) scaled by card size instead of flat 1,536 MiB.

    Uses the engine's WDDM floor (640 / 960 / 1280 MiB for <=8 / <=12 / <=16 GB) + 256 MiB
    (896 / 1216 / 1536 MiB), 1024 MiB above 16 GB, and keeps a 1024 MiB floor on Windows Radeon
    until #11304/#8221 are proven clean. Unknown/missing VRAM keeps VRAM_RESERVE_WORK_MIB (1536).
    """
    be = str(backend or "").strip().lower()
    if be == "metal":
        return 0
    try:
        gib = float(vram_gib) if vram_gib is not None else 0.0
    except (TypeError, ValueError):
        gib = 0.0
    if gib <= 0.0:
        return VRAM_RESERVE_WORK_MIB
    if gib > 16.0:
        return VRAM_RESERVE_WORK_LARGE_MIB
    floor = wddm_reserve_floor_mib(gib) or 640
    mib = int(floor) + VRAM_RESERVE_WORK_OVERHEAD_MIB
    is_win = (os.name == "nt") if windows is None else bool(windows)
    if be == "hip" and is_win:
        mib = max(mib, VRAM_RESERVE_WORK_WIN_HIP_MIN_MIB)
    return mib
#: Does the engine take the flag yet?  False until INT merges ELASTIC's commit: while False NOTHING is added to any engine argv (the engines end an unknown flag with exit 2).
STRATA_BUILD_FLAG_READY["ram_reserve"] = False
VISION_RESERVE_FLAG = "--vision-reserve-mib"           # 0.1.75 and newer (ENGINE_FEATURE_MIN["vision"]): VRAM kept free of experts for the picture reader (-1 auto: its weights + one picture; 0 nothing, the reader goes to the card at the first picture if it fits, else the CPU encoder)
#: the small text of the two Computer use buttons for a Qwen4 model (every other family keeps its own words)
RAM_RESERVE_WORK_HINT = "Keeps 20% of memory free for other programs."
RAM_RESERVE_PERFORMANCE_HINT = "Keeps 2 GB of memory free for the system."


def qwen4_ram_reserve_mib(profile=None, ram_gib=None, user_gib=None) -> int:
    """The RAM, in MiB, the system keeps while a Qwen4 model runs: the person's own reserve (`user_gib`, GiB, Settings) when they set one; else 2048 for the "performance" profile ("Full performance");
    else 20 % of the physical RAM (`ram_gib`, GiB) for "work" ("Leave room for my work", also what an unknown or missing profile means).  0 when the RAM is not known and the 20 % cannot be made."""
    try:
        if user_gib is not None and float(user_gib) > 0:
            return int(round(float(user_gib) * 1024))
    except (TypeError, ValueError):
        pass
    if str(profile or "").lower() == "performance":
        return RAM_RESERVE_SYSTEM_MIB
    try:
        ram = float(ram_gib or 0.0)
    except (TypeError, ValueError):
        ram = 0.0
    return int(round(ram * 1024 * RAM_RESERVE_WORK_FRACTION)) if ram > 0 else 0


def ram_reserve_flag_ready() -> bool:
    return bool(STRATA_BUILD_FLAG_READY.get("ram_reserve", False)) or engine_has("ram_reserve")


def ram_reserve_args(build=None, backend=None, mib=None, env: dict | None = None) -> list[str]:
    """`["--ram-reserve-mib", "N"]` for a start of strata-q4-lite when its engine takes the flag and N is known; [] for the qwen4exp `strata` (the UD GGUF builds, a Mac tier: no flag there), and before the
    flag is ready."""
    if not ram_reserve_flag_ready() or not mib or int(mib) <= 0:
        return []
    flag = RAM_RESERVE_FLAG.get("strata") if uses_standalone_host(build, backend, env=env) and str(backend or "").lower() != "sycl" else RAM_RESERVE_FLAG.get("gguf")
    return [flag, str(int(mib))] if flag else []


def ram_reserve_hint(profile) -> str:
    """The words under a Computer use button for a Qwen4 model."""
    return RAM_RESERVE_PERFORMANCE_HINT if str(profile or "").lower() == "performance" else RAM_RESERVE_WORK_HINT


def is_gsq_build(build) -> bool:
    """Is this build one of the GSQ-RCO files (ISTA's, or UkisAI's Swift build on the same allocation)?

    **One predicate, because the name prefix is not one prefix.** Every GSQ-RCO row carries `repo`, `mtp_in_file`
    and `mtp_patch`-or-not, and the code that asks *"is this a GSQ-RCO file?"* asked it by the `GSQ-RCO-` string in
    three places; the Swift rows are named `Swift-GSQ-RCO-` and would have been read as Unsloth quants. The
    membership is in `GSQ_BUILDS`, so ask that.
    """
    return build in GSQ_BUILDS
