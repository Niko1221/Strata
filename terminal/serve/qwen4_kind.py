"""Qwen Qwen4-35B-A3B in serve: the shape engine `strata-q4-lite` is a compile of the Strata engine program, so its start, its protocol and its chat template go the Flash-Next way
(server.py's own path).  What is the family's own, and lives here:

* the sidecar keys of the run config become engine flags at the start, NOT kept in "args" (Control reads `--mtp <folder>` as Flash-Next's draft layer, and the Loop file is optional):
  `qwen4_mtp` (+ `qwen4_mtp_mode` auto | on) and `qwen4_loop` (the Loop file's path, present only when Loop is on) -> qwen4_family.engine_args / mtp_engine_args;
* pictures: `--vision FILE` stays in the arguments only when the engine says it reads them (`--info FILE --kv`: images=1); an engine that does not starts without, with one log line;
* the thinking effort (off | low | high | xhigh, the run config's `effort`, `strata launch --effort`) becomes the config's `reasoning_effort` for requests that name none.  A request's
  own level wins; what each level is in the template's words is qwen4_family.EFFORT_TEMPLATE_VALUE (Q4-INTAKE's answer).

The engine's flags are PROVISIONAL until Q4-CORE's CORE-API.md: they are read from qwen4_family.ENGINE_FILE_FLAGS, one table.  Nothing here changes a config of any other model.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ARCH = "qwen4exp_q4_lite"
REFERENCE = "component:strata-q4-lite"
#: run config keys this module turns into flags: removed from the config the generic start sees
CONFIG_KEYS = ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_loop")
SPLIT_MARK = "_qwen4_split"           # set on the copy the generic path gets, so it is not unpacked twice
_PROBES: dict = {}

NO_IMAGES_NOTE = ("Qwen4-35B-A3B: this engine does not read images yet (no images=1 in its --info --kv line), so it starts without the picture reader; "
                  "update Strata to get pictures")
MISSING_MTP_NOTE = "the draft layer is not complete on this computer (a file is missing), so the model runs without drafting; turn Drafting to MTP to make it again"
MAC_NO_DRAFT_NOTE = "Drafting is not available for this build on a Mac yet; the model runs without it."
MISSING_MMPROJ_NOTE = "the picture reader's file is missing, so the model runs without picture reading; turn Read pictures on to download it again"
MISSING_REQUIRED_NOTE = "a prepared file ({}) is missing: the model cannot start until it is prepared again (Load the model from the Models page, or run `strata install --model <build>`)"
STALE_MAX_CTX_FLAG = "--max-ctx"                            # strata-q4-lite's spelling of the context; the main `strata` takes `--max-context`
STALE_VRAM_RESERVE_FLAG = "--vram-reserve"                  # strata-q4-lite's spelling; the main `strata` takes `--vram-reserve-mib` only
STALE_VRAM_RESERVE_NOTE = ("--vram-reserve (the earlier engine's video-memory reserve) is left out: this engine does not take it. "
                           "To keep video memory free for other programs, set vram-reserve-mib (strata launch --set vram-reserve-mib=2048).")
LOOP_OFF_NOTE = ("Loop (2 steps) is off for this run config: its model is none of the Qwen4-35B-A3B builds (its model_name and its model file name no build), so the Loop flags are left out. "
                 "Keep the model_name as qwen4-35b-a3b-<build>, or the model file name setup made")
NO_MTP_NOTE = "Qwen4-35B-A3B: this engine does not take the MTP sidecar (mtp=0 in its --info --kv line), so it starts without it"


def is_qwen4(cfg) -> bool:
    """The run config is Qwen4-35B-A3B's: its arch, or its engine reference."""
    if not isinstance(cfg, dict):
        return False
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    ref = cfg.get("exe")                                  # "component:strata-q4-lite" (the GGUF build) or "component:strata-q4-lite/strata-q4-lite" (a .strata build)
    return cfg.get("arch") == ARCH or ref == REFERENCE or (isinstance(ref, str) and ref.startswith(REFERENCE + "/")) or exe.startswith("strata-q4-lite")


def parse_info(text: str) -> dict:
    """The key=value facts of an engine's `--info FILE --kv` line; {} when there is none."""
    for line in str(text or "").splitlines():
        if line.startswith("arch="):
            return dict(p.split("=", 1) for p in line.split() if "=" in p)
    return {}


def _resolve_exe_path(exe: str | None, cfg: dict | None = None) -> str | None:
    cand = exe or (cfg or {}).get("exe")
    if not cand:
        return None
    text = str(cand)
    try:
        from strata_control import engine_component as ec
        if ec.is_reference(text):
            # #8834: this called ec.resolve_reference, which does not exist; the AttributeError was swallowed below, so every
            # "component:..." engine came back None and `--features` (pictures, DFlash2) was never asked. expand() is what the server's own
            # start uses (serve/server_parts/http_api.py _component_exe); full=False: only the engine's file is needed here, the start verifies every hash.
            resolved = ec.expand(text, cfg, full=False)
            return str(resolved) if resolved and Path(resolved).is_file() else None
    except Exception:                                       # noqa: BLE001
        pass
    return text if Path(text).is_file() else None



def _model_of(args: list) -> str | None:
    from strata_control import qwen4_family
    return qwen4_family.model_arg(args)                  # --model (a .strata build) or --native (the GGUF build's trunk view)


def probe(exe: str | None, args: list, cfg: dict | None = None, timeout: float = 30.0) -> dict | None:
    """What the engine says it can do: `exe --info <model file> --kv` (reads the file's header, no card, no load).  None when it cannot be asked: an older program, a failure.  Asked once
    per program file and model."""
    import subprocess
    model = _model_of(args)
    if not exe or not model or not Path(str(exe)).is_file():
        return None
    try:
        st = Path(str(exe)).stat()
        key = (str(exe), st.st_mtime_ns, st.st_size, str(model))
    except OSError:
        return None
    if key in _PROBES:
        return _PROBES[key]
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))
    dirs = [d for d in ((cfg or {}).get("lib_dirs") or []) if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--info", str(model), "--kv"], capture_output=True, text=True, errors="replace", timeout=timeout, env=env, cwd=str(Path(str(exe)).parent))
        info = parse_info(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        info = None
    _PROBES[key] = info or None
    return _PROBES[key]


def _without(args: list, flags: tuple) -> list:
    out, i = [], 0
    while i < len(args):
        if args[i] in flags:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def bare_vision(args: list) -> list:
    """`--vision` as the program `strata` takes it: a switch.  A value after it (a picture file path an older Load wrote) is dropped; the next flag is kept."""
    out, i = [], 0
    while i < len(args):
        out.append(args[i])
        if args[i] == "--vision" and i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
            i += 1
        i += 1
    return out


def draft_layer_off(cfg: dict) -> bool:
    """The run config says the draft layer is off: the app's own switch (`"mtp": false`, strata_control/draft_layer.py) or the sidecar's mode word `off` (unless `"drafting": "dflash2"` explicitly chose DFlash2 over MTP)."""
    from strata_control import draft_layer, qwen4_family
    if draft_layer.is_off(cfg):
        return True
    if str((cfg or {}).get("drafting") or "").strip().lower() == "dflash2":
        return False
    return str((cfg or {}).get(qwen4_family.MTP_MODE_KEY) or "").lower() == "off"


def mmproj_gone(cfg: dict) -> bool:
    """The run config's picture file (the "vision" section's mmproj) is named but not on the disk."""
    section = (cfg or {}).get("vision")
    return isinstance(section, dict) and bool(section.get("mmproj")) and not Path(str(section["mmproj"])).is_file()


def has_vision_block(cfg: dict) -> bool:
    """The run config has a usable reader: a "vision" section that names the reader program and the picture file (mmproj)."""
    section = (cfg or {}).get("vision")
    return isinstance(section, dict) and bool(section.get("exe")) and bool(section.get("mmproj"))


def split_config(cfg: dict) -> dict:
    """The config the generic (Flash-Next) engine_args sees: without this module's keys, marked so it is not unpacked again."""
    inner = {k: v for k, v in cfg.items() if k not in CONFIG_KEYS}
    inner[SPLIT_MARK] = True
    return inner


def engine_card_archs(cfg: dict, *, kfd: dict | None = None, vram_mib: dict | None = None, environ: dict | None = None, platform: str | None = None) -> list[str] | None:
    """AMD, Linux: the architecture of each card this start's engine runs on, for the main route's MTP depth (qwen4_family.main_spec_deep_backend).  The card is the one
    the start itself uses (serve.server.child_env): the config's cards ("gpu" / "hip_ordinal": server.hip_visible), else the person's own HIP_VISIBLE_DEVICES, else the
    card an Automatic start runs on (server_parts.engines.pick_hip_devices: integrated chips are skipped while a card with memory of its own is there); the args' --device N
    then picks among them.  The KFD topology numbers the cards as HIP does (server.hip_gpu_archs).  None (the depth rule's own probe) on Windows / macOS and when the
    topology cannot be read.  kfd ({ordinal: "gfx1100"}), vram_mib ({ordinal: MiB}), environ, platform: tests."""
    if not (platform or sys.platform).startswith("linux"):
        return None
    try:
        from serve import server
        from serve.server_parts import engines
        ar = kfd if kfd is not None else server.hip_gpu_archs()
        if not ar:
            return None
        env = os.environ if environ is None else environ
        cards = list(server.hip_visible(cfg))
        if not cards:
            mine = [x.strip() for x in str(env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES") or "").split(",") if x.strip()]
            if mine and all(x.isdigit() for x in mine):
                cards = [int(x) for x in mine]
        if not cards:
            order = sorted(ar)
            mib = vram_mib if vram_mib is not None else (server.gpu_vram_mib(order, hip=True) or {})
            devices = [{"index": i, "name": "", "arch": ar[i], "vram_gb": mib.get(i, 0) / 1024.0, "integrated": ar[i] in engines.HIP_IGPU_ARCHS, "cannot_run": None}
                       for i in order]
            visible, _problem = engines.pick_hip_devices(devices)
            cards = list(visible) if visible else order
        args = [str(a) for a in (cfg.get("args") or [])]
        if "--device" in args[:-1]:
            k = args[args.index("--device") + 1]
            if k.isdigit() and int(k) < len(cards):
                cards = [cards[int(k)]]
        elif len(cards) > 1 and not server.gpu_list(cfg):
            cards = cards[:1]                                        # one card, no split named: the engine runs on its device 0
        out = [ar[i] for i in cards if i in ar]
        return out or None
    except Exception:                                               # noqa: BLE001 - cannot say: the depth rule's own probe
        return None


def _sycl_card_mib(cfg: dict) -> float | None:
    """MiB of video memory of the Intel Arc card a start runs on (serve.server.drafting_vram_mib: None for several cards, a shared-memory iGPU or a card that cannot be read)."""
    try:
        from serve import server
        return server.drafting_vram_mib(cfg, "sycl", [])
    except Exception:                                      # noqa: BLE001
        return None


def sycl_drafter_cfg(cfg: dict, announce: bool = True, exe: str | None = None) -> dict:
    """Intel Arc only (Control 0.1.78): the config with the draft layer OFF where no drafter may start (everything else is `cfg` itself).
    * a drafter the person NAMED (Drafting MTP or DFlash2, or the sidecar mode On) for a Qwen4 build that does not fit the card with that drafter: plain + lookup and one plain note (GATE-INTEL B2: the verify with a
      drafter is not lossless where the build spills out of video memory; qwen4_fit.sycl_drafter_unfit); a card whose video memory is not known keeps what it did before;
    * Auto (nothing named): drafting.qwen4_auto_plain, the Intel rule of qwen4_fit.mtp_auto_off_build (GSQ-RCO builds and Compact / Balanced that fit the card get the draft layer; every other build starts plain);
    * DFlash2 named for a .strata tier whose engine program (`exe`) has no DFlash2-alone flags (the SYCL strata-q4-lite takes no `--draft-fallback` / `--mtp-draft-vocab`: "unknown option", exit 2): the start is what Auto
      starts for that build (drafting.sycl_tier_df2_unflagged, QWEN4_SYCL_TIER_DF2)."""
    if str(cfg.get("backend") or "").lower() != "sycl" or not is_qwen4(cfg) or draft_layer_off(cfg):
        return cfg
    from strata_control import drafting, qwen4_family, qwen4_fit
    name = cfg.get("model_name")
    build = qwen4_family.build_of_model_name(name) or qwen4_family.build_of_file(qwen4_family.model_arg(cfg.get("args")))
    if build is None:
        return cfg
    named = str(cfg.get("drafting") or "").strip().lower()
    mode = str(cfg.get(qwen4_family.MTP_MODE_KEY) or "auto").strip().lower()
    vram = _sycl_card_mib(cfg)
    note = ""
    if named in ("mtp", "dflash2") or mode == "on":
        drafter = "dflash2" if named == "dflash2" else "mtp"
        if vram and qwen4_fit.sycl_drafter_unfit(build, vram / 1024.0, drafter):
            note = drafting.QWEN4_SYCL_NOFIT
    elif drafting.qwen4_auto_plain("sycl", name or qwen4_family.model_key(build), vram):
        # U1: Auto on Battlemage keeps DFlash2 active (even under spill) when already applied or available on disk.
        args_list = [str(a) for a in (cfg.get("args") or ())]
        df2_in_args = any(args_list[i] == "--draft" and i + 1 < len(args_list) and args_list[i + 1] == "dflash2" for i in range(len(args_list)))
        if df2_in_args:
            return cfg
        exe_path = _resolve_exe_path(exe, cfg)
        data = drafting.data_dir_of(args_list) or drafting.default_data_dir()
        if drafting.qwen4_sycl_auto_dflash2("sycl", [], engine=exe_path) and data is not None and drafting.qwen4_pack_ready(data, exe_path):
            return cfg
        return {**cfg, "mtp": False, "drafting": "off", qwen4_family.MTP_MODE_KEY: "off"}      # Auto means plain here: no note (it is what Auto means), as drafting.intel_plain
    if not note and named == "dflash2" and is_strata_build(cfg) and drafting.sycl_tier_df2_unflagged("sycl", _resolve_exe_path(exe, cfg), True):
        if drafting.qwen4_auto_plain("sycl", name or qwen4_family.model_key(build), vram):
            note = drafting.QWEN4_SYCL_TIER_DF2_PLAIN                               # Auto starts this build plain
        else:
            note = drafting.QWEN4_SYCL_TIER_DF2_MTP                                 # Auto starts it with the draft layer: the config is Auto's, no DFlash2 flag is written
            if announce:
                drafting.remember_note(note)
                print(f"[strata] {drafting.line('mtp', note)}", flush=True)
            return {**cfg, "drafting": "auto"}
    if not note:
        return cfg
    if announce and is_strata_build(cfg):                  # (a GGUF build: the generic start's drafting.apply says it, once; a .strata tier does not go through it)
        drafting.remember_note(note)
        print(f"[strata] {drafting.line('off', note)}", flush=True)
    return {**cfg, "mtp": False, "drafting": "off", qwen4_family.MTP_MODE_KEY: "off"}


def _card_mib(cfg: dict) -> float | None:
    """MiB of video memory of the ONE card a start runs on, read as `strata drafting plan` reads it (drafting.card_vram_mib): None for several cards, a shared-memory chip or a card that cannot be read."""
    try:
        from strata_control import drafting
        backend, archs = drafting.hardware_for(cfg.get("backend"))
        return drafting.card_vram_mib(cfg, backend, archs)
    except Exception:                                      # noqa: BLE001
        return None


def mtp_auto_asked(cfg: dict) -> bool:
    """The run config leaves the draft layer to Auto: a sidecar key, and neither Off (`"mtp": false`, the mode word off) nor a drafter by name (`"mtp": true`, the mode word on, Drafting MTP or DFlash2).
    `"drafting": "off"` is NOT Off here: setup writes it into every Qwen4 config and the app writes it when DFlash2 is left (app/host/server/qwen4.mjs qwen4MtpChoice reads it as Auto); the MTP is the mode word's."""
    from strata_control import qwen4_family
    if not cfg.get(qwen4_family.MTP_CONFIG_KEY) or draft_layer_off(cfg) or cfg.get("mtp") is True:
        return False
    if str(cfg.get(qwen4_family.MTP_MODE_KEY) or "auto").strip().lower() != "auto":
        return False
    return str(cfg.get("drafting") or "").strip().lower() not in ("mtp", "dflash2")


def auto_plain_cfg(cfg: dict, announce: bool = True) -> dict:
    """NVIDIA and AMD (Control 0.1.82): Drafting Auto at the start is what `strata drafting plan --mode auto` says (drafting.qwen4_auto_plain, qwen4_fit.mtp_auto_off_build): a .strata tier whose experts do not
    all fit the card starts plain with the plan's line (QWEN4_PLAIN on CUDA, QWEN4_PLAIN_HIP on AMD).  Before, only setup applied the rule (it leaves the sidecar key out), so a run config written by an
    older setup (0.2.31 and before, the AMD spill rule is 0.2.32's) or for another card kept `--mtp` at every start.  A card whose memory cannot be read keeps what it had.  Everything else: cfg itself."""
    be = str(cfg.get("backend") or "cuda").strip().lower()
    if be not in ("cuda", "hip") or not is_qwen4(cfg) or not mtp_auto_asked(cfg):
        return cfg
    from strata_control import drafting, qwen4_family
    name = cfg.get("model_name")
    build = qwen4_family.build_of_model_name(name) or qwen4_family.build_of_file(qwen4_family.model_arg(cfg.get("args")))
    if build is None:
        return cfg
    key = qwen4_family.model_key(build)
    vram = _card_mib(cfg)
    if not drafting.qwen4_auto_plain(be, key, vram):
        return cfg
    note = drafting.qwen4_plain_note(be, key, vram)
    if announce:
        drafting.remember_note(note)
        print(f"[strata] {drafting.line('off', note)}", flush=True)
    return {**cfg, "mtp": False, "drafting": "off", qwen4_family.MTP_MODE_KEY: "off"}


def amd_main_cpu_reader(cfg: dict, announce: bool = False) -> dict:
    """AMD (hip), #10504: a saved Qwen4 `.strata` tier on the main `strata` route whose "vision" section explicitly names `strata-vision-hip` with "gpu": true
    keeps GPU vision (e.g. >= 24 GB / UMA cards like R9700 & Strix Halo, or explicit `--vision gpu`).  Only a legacy config that asks for "gpu": true on the
    CPU-only `strata-vision` binary (which has no GPU tower on AMD and would fail at start) is downgraded cleanly to "gpu": false."""
    if not isinstance(cfg, dict) or not is_qwen4(cfg):
        return cfg
    from strata_control import qwen4_family
    vis = cfg.get("vision")
    be = str(cfg.get("backend") or "cuda").strip().lower()
    if be != "hip" or not isinstance(vis, dict) or vis.get("gpu") is not True:
        return cfg
    if not qwen4_family.is_main_converted_config(cfg, list(cfg.get("args") or [])):
        return cfg
    exe_str = str(vis.get("exe") or "")
    exe_stem = Path(exe_str).stem.lower() if exe_str else ""
    if exe_stem.endswith("strata-vision-hip"):
        return cfg
    new = {k: v for k, v in vis.items() if k not in ("gpu", "cpu_exe", "elastic")}
    new["exe"] = qwen4_family.cpu_reader_of(vis.get("exe"))
    new["gpu"] = False
    if announce:
        print("[strata] Qwen4-35B-A3B: legacy CPU strata-vision reader switched from gpu=true to CPU (use strata-vision-hip for GPU vision on AMD)", flush=True)
    return {**cfg, "vision": new}


def _route(env: dict | None) -> dict:
    """The `env=` keyword for the route functions of qwen4_family, only when a saved config has its own route to say (qwen4_family.saved_route_env): nothing otherwise, so a caller or a test that replaces a
    function by a plain one still works."""
    return {"env": env} if env else {}


def extra_args(cfg: dict, base_args: list, exe: str | None = None, *, announce: bool = True) -> list:
    """The flags to add to the generic start's arguments, and the arguments `base_args` without a picture reader the engine cannot use: returns the full list.  The sidecar (Auto and On
    pass it; Off or no key: nothing) and the Loop file (only when its key is there) go in as qwen4_family says; pictures stay only on an engine that reads them."""
    from strata_control import qwen4_family
    cfg = sycl_drafter_cfg(cfg, announce, exe)                                   # Intel Arc: no drafter where the rules of qwen4_fit say plain (every other backend: cfg itself)
    cfg = auto_plain_cfg(cfg, announce)                                           # NVIDIA / AMD: Drafting Auto is the plan's rule at every start (a tier that spills: plain)
    args = list(base_args)
    had_batch_mtp = "--batch-mtp" in [str(a) for a in (cfg.get("args") or [])] or "--batch-mtp" in [str(a) for a in (cfg.get("user_args") or [])]
    info = probe(exe, args, cfg) if exe and ("--vision" in args or cfg.get(qwen4_family.MTP_CONFIG_KEY)) else None
    build = qwen4_family.build_of_config(cfg, args)                         # (#8403: the file the start names says the build when the config's model_name is a name of the person's)
    be = str(cfg.get("backend") or "cuda").lower()
    metal = qwen4_family.uses_metal_converter(build, be)                   # a .strata tier on a Mac: the converted GGUF on `strata` (--mtp <rt> with the --spec 2 already in the arguments)
    # a config that is not converted is on the route its setup chose (the route rule judges a fresh install; it is never applied to a saved start): the one-time move rewrites a q4-lite config, no switch does (0.2.34)
    renv = qwen4_family.saved_route_env(cfg, args)                         # the route this saved config is ON (never the fresh-install rule: a q4-lite config not moved yet still reads pictures with `--vision <file>`)
    main_conv = qwen4_family.is_main_converted_config(cfg, args)
    if main_conv and "--kv-grow" not in qwen4_family.main_run_args(be):
        args = _without(args, ("--kv-grow",))                           # AMD-ONE item 6: a config written before 0.2.33 still names --kv-grow on the hip main route (HIP_MAIN_NO_KV_GROW)
    elif main_conv and be == "hip" and "--kv-grow" not in args:
        # R9700-DEC: a hip main config 0.2.33 wrote without --kv-grow, started where the hip route keeps it (qwen4_family.hip_main_kv_grow): the flag comes back
        i = args.index("--prefill") if "--prefill" in args else len(args)
        args = args[:i] + ["--kv-grow"] + args[i:]
    elif not main_conv and qwen4_family.is_gguf_build(build) and "--kv-grow" not in args and qwen4_family.gguf_kv_grow(be):
        # R9700-DEC: a GGUF config written before the GGUF builds grew their K/V (qwen4_family.gguf_kv_grow): the K/V grows on the card instead of streaming to RAM
        # Never strip --kv-resident when multi-slot (--batch / parallel >= 2) or explicit --kv-resident 0 is requested!
        is_multi_slot = ("--batch" in args) or (int(cfg.get("parallel") or 1) >= 2)
        explicit_off = _explicit_kv_resident_off(cfg, args)
        kr_explicit = isinstance(cfg.get("kv_resident"), int) and not isinstance(cfg.get("kv_resident"), bool) and cfg["kv_resident"] >= 0
        if not is_multi_slot and not explicit_off and not kr_explicit:
            args = qwen4_family._with_kv_grow(_without(args, ("--kv-resident",)))
    on_strata = main_conv or not qwen4_family.uses_standalone_host(build or qwen4_family.build_of_file(qwen4_family.model_arg(args)), be, **_route(renv))        # the program `strata` (the GGUF builds, Mac tiers, and CUDA/HIP/SYCL main-route tiers): `--vision` is a bare switch there and the reader is the config's "vision" section
    if on_strata and "--vision" in args:
        args = bare_vision(args)                                          # an older Load wrote `--vision <Vision.strata>` (issue 7905): the engine would stop at "unknown argument"
    if on_strata and STALE_VRAM_RESERVE_FLAG in args:
        # strata-q4-lite's `--vram-reserve MB` (the app's "Leave room for my work" sent it from 0.2.28; the one-time move carries it as a hand-set option): the main `strata` takes only
        # `--vram-reserve-mib` and would end the start with "unknown argument".  Leave room frees no VRAM (owner rule, 2026-12-17), so it is left out, said once.
        args = _without(args, (STALE_VRAM_RESERVE_FLAG,))
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {STALE_VRAM_RESERVE_NOTE}", flush=True)
    if on_strata and STALE_MAX_CTX_FLAG in args:
        # strata-q4-lite's `--max-ctx N` (a hand-written config, a custom build's old preview): the main `strata` takes `--max-context N` and ends the start with "unknown argument" (QA0234 GHV-N-9766)
        if "--max-context" in args:
            args = _without(args, (STALE_MAX_CTX_FLAG,))
        else:
            args = [("--max-context" if a == STALE_MAX_CTX_FLAG else a) for a in args]
    if on_strata and has_vision_block(cfg) and mmproj_gone(cfg):        # the picture file is gone (deleted, moved): the model starts without the picture reader
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {MISSING_MMPROJ_NOTE}", flush=True)
        args = _without(args, ("--vision", "--vision-device", "--vision-max-pixels"))
        cfg = {**cfg, "vision": None}
    block = on_strata and has_vision_block(cfg)                           # a valid reader (exe + mmproj) keeps the switch whatever the quant is called (Q8_0, a custom name); the engine's own answer below still decides
    if "--vision" in args and ((not (main_conv or qwen4_family.vision_ready(qwen4_family.build_of_model_name(cfg.get("model_name")), be, **_route(renv))) and not block) or (info is not None and info.get("images") != "1")):          # a .strata build: the engine takes no --vision yet (it would exit 2); an engine that cannot be asked (the Metal `strata` has no --info: probe gives None) keeps it
        args = _without(args, ("--vision", "--vision-device", "--vision-max-pixels"))
        if announce:
            print(f"[strata] {NO_IMAGES_NOTE}", flush=True)
    if announce:
        for path in qwen4_family.required_files_missing(args):          # what the model cannot start without: said plainly (the engine would only say "cannot open")
            print(f"[strata] Qwen4-35B-A3B: {MISSING_REQUIRED_NOTE.format(Path(path).name)}", flush=True)
    mtp = cfg.get(qwen4_family.MTP_CONFIG_KEY)
    df2_active = any(args[i] == "--draft" and i + 1 < len(args) and args[i + 1] == "dflash2" for i in range(len(args)))
    if not mtp and main_conv and not draft_layer_off(cfg) and not df2_active and "--pack" in args[:-1]:
        # #10362: recover existing main/<tier>/mtp/rt runtime on disk if an upgraded/Docker config omitted qwen4_mtp
        cand = Path(str(args[args.index("--pack") + 1])).parent / "mtp" / "rt"
        if cand.is_dir() and (qwen4_family.mtp_files_missing(cand, main=True) is None or (qwen4_family.repair_mtp_experts_path(cand) and qwen4_family.mtp_files_missing(cand, main=True) is None)):
            mtp = str(cand)
    if draft_layer_off(cfg):                                            # the draft layer is OFF (the app's switch "mtp": false, or the mode word): authoritative over a sidecar key or flags an earlier On left behind
        mtp = None
        if df2_active:
            from strata_control import drafting
            args = _without(drafting.strip_draft_flags(args), ("--mtp", "--spec", "--spec-long-ctx", "--spec-min-p", "--batch-mtp")) + qwen4_family.GGUF_PLAIN_SPEC
            df2_active = False
        elif any(f in args for f in ("--mtp", "--spec-min-p", "--batch-mtp")):
            args = _without(args, ("--mtp", "--spec", "--spec-long-ctx", "--spec-min-p", "--batch-mtp")) + qwen4_family.GGUF_PLAIN_SPEC
    if df2_active:
        mtp = None
    if mtp and str(cfg.get(qwen4_family.MTP_MODE_KEY) or "auto").lower() != "off":
        gone = qwen4_family.mtp_files_missing(mtp, gguf=qwen4_family.is_gguf_build(build), metal=metal or be == "metal", main=main_conv)       # the Metal engine reads mtp-q2_0.gguf beside the runtime folder; main-route tiers read <rt>/{dense.bin,dense.txt,experts.txt} + strata_file
        if gone and main_conv and qwen4_family.repair_mtp_experts_path(mtp):
            gone = qwen4_family.mtp_files_missing(mtp, gguf=qwen4_family.is_gguf_build(build), metal=metal or be == "metal", main=main_conv)
        if gone:                                                        # a derived file setup marked done is not there any more (deleted, cleaned, moved): the optional layer is left out, the model starts
            if announce:
                msg = MAC_NO_DRAFT_NOTE if be == "metal" else MISSING_MTP_NOTE
                print(f"[strata] Qwen4-35B-A3B: {msg}", flush=True)
                from strata_control import drafting
                drafting.remember_note(msg)
            mtp = None
            if any(f in args for f in ("--mtp", "--spec-min-p", "--batch-mtp")):
                args = _without(args, ("--mtp", "--spec", "--spec-long-ctx", "--spec-min-p", "--batch-mtp")) + qwen4_family.GGUF_PLAIN_SPEC
    if mtp and not main_conv and not qwen4_family.mtp_ready(build, be, **_route(renv)):                    # a .strata build on the standalone host: the engine takes no --mtp yet (it would exit 2): the key is ignored
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {qwen4_family.STRATA_COMING_NOTE}", flush=True)
        mtp = None
    loop_file = cfg.get(qwen4_family.LOOP_CONFIG_KEY)
    main_env_override = {qwen4_family.QWEN4_ON_MAIN_ENV: "1"} if main_conv else renv
    if qwen4_family.loop_drops_mtp(build, be, loop_file and Path(str(loop_file)).is_file() and loop_file, env=main_env_override):       # the GGUF build's / main-route Loop is on: no --mtp
        had = "--mtp" in args or bool(mtp) or df2_active
        if df2_active:
            from strata_control import drafting
            args = drafting.strip_draft_flags(args)
            df2_active = False
            if announce:
                drafting.remember_note(drafting.NOT_HERE)
        args = _without(args, ("--mtp", "--spec", "--spec-long-ctx", "--spec-min-p")) + qwen4_family.GGUF_PLAIN_SPEC
        mtp = None
        if had and announce:
            print(f"[strata] Qwen4-35B-A3B: {qwen4_family.LOOP_MTP_NOTE}", flush=True)
    if mtp and str(cfg.get(qwen4_family.MTP_MODE_KEY) or "auto").lower() != "off":
        if info is not None and str(info.get("mtp", "1")) == "0":
            if announce:
                print(f"[strata] {NO_MTP_NOTE}", flush=True)
        else:
            gguf = qwen4_family.is_gguf_build(build)
            if (gguf or main_conv or "--spec" in args) and not metal:   # the plain start has --spec 2 (a native pack needs >= 2); with the drafter replace it cleanly without duplicating --spec (Mac .strata keeps its --spec 2)
                args = _without(args, ("--spec", "--spec-long-ctx", "--spec-min-p"))
            spec_k = cfg.get(qwen4_family.MTP_SPEC_CONFIG_KEY)                      # the K the launcher / setup chose for this card (default 3 for GGUF, 2 for main-route tiers)
            if main_conv and spec_k == 2:
                spec_k = None                                                       # setup writes 2 into every main-route config (the old default): the main route's own depth rule decides (MAIN_SPEC_DEEP)
            min_p = cfg.get(qwen4_family.MTP_MIN_P_CONFIG_KEY)                      # the config's --spec-min-p (gguf_spec_args falls back to 0.5 unless it is a number in [0, 1])
            # #7970: calibrated --spec-min-p sits between config key and user_args (order: user > calibrated > config key > 0.5)
            cal_settings = (cfg.get("calibrated") or {}).get("settings") if isinstance(cfg.get("calibrated"), dict) else None
            cal_min_p_raw = None
            if isinstance(cal_settings, dict):
                cal_min_p_raw = cal_settings.get("--spec-min-p")
            elif isinstance(cal_settings, (list, tuple)):
                for ci, tok in enumerate(cal_settings):
                    if str(tok) == "--spec-min-p" and ci + 1 < len(cal_settings):
                        cal_min_p_raw = cal_settings[ci + 1]
            if cal_min_p_raw is not None:
                try:
                    parsed_cal = float(cal_min_p_raw)
                except (TypeError, ValueError):
                    parsed_cal = None
                if parsed_cal is not None and 0.0 <= parsed_cal <= 1.0:
                    min_p = parsed_cal
            mtp_q4 = cfg.get(qwen4_family.MTP_Q4_CONFIG_KEY)                        # the config's --mtp-q4 word (head | proj | all), if any
            own_hnorm: list[str] = []
            from strata_control import user_args
            captured_groups = user_args.groups(user_args.capture(cfg))
            # #8238 / #7970: preserve explicit user --spec (on both GGUF and main-route .strata tiers, including typed --spec 2),
            # --spec-min-p, --mtp-q4, and --mtp-hnorm instead of overwriting with defaults.
            for group in captured_groups:
                if group[0] == "--spec" and len(group) == 2 and group[1].isdecimal():
                    spec_k = int(group[1])
                elif group[0] == "--spec-min-p" and len(group) == 2:
                    try:
                        parsed_min_p = float(group[1])
                    except ValueError:
                        parsed_min_p = None
                    if parsed_min_p is not None and 0.0 <= parsed_min_p <= 1.0:
                        min_p = parsed_min_p
                elif group[0] == "--mtp-q4" and len(group) == 2 and group[1] in ("head", "proj", "all"):
                    mtp_q4 = group[1]
                elif group[0] == "--mtp-hnorm":
                    own_hnorm = list(group)
            resolved_exe = _resolve_exe_path(exe, cfg) if main_conv else None
            main_deep = (qwen4_family.main_spec_deep_backend(be, archs=engine_card_archs(cfg) if be == "hip" else None, exe=resolved_exe)
                         if resolved_exe else qwen4_family.main_spec_deep_backend(be, archs=engine_card_archs(cfg) if be == "hip" else None)) if main_conv else None
            args += qwen4_family.mtp_engine_args(mtp, cfg.get(qwen4_family.MTP_MODE_KEY) or "auto", gguf=gguf, spec_k=spec_k if isinstance(spec_k, int) and not isinstance(spec_k, bool) else None, metal=metal,
                                                 mac_gguf=bool(gguf) and be == "metal", sycl=bool(gguf) and be == "sycl", main=main_conv,
                                                 min_p=min_p if isinstance(min_p, (int, float)) and not isinstance(min_p, bool) else None, mtp_q4=mtp_q4 if isinstance(mtp_q4, str) else None,
                                                 main_deep=main_deep)
            if own_hnorm and "--mtp-hnorm" not in args:
                args += own_hnorm
            # Generic drafting can be off while the Qwen4 GGUF sidecar is on (#8700).
            if gguf and "--batch-mtp" not in args:
                if "--batch-mtp" in user_args.capture(cfg):
                    args.append("--batch-mtp")
            for flag in ("--mtp-q4", "--mtp-hnorm"):                                    # a person's own value of either (user_args, an earlier config) stays: no second copy of the Intel pair
                if args.count(flag) > 1:
                    i = len(args) - 1 - args[::-1].index(flag)
                    del args[i:i + 2]
            # #10931 / #8752: preserve user's own --mtp-draft-vocab (taken out with MTP flags by "drafting": "off"); wins over config subset name and default below (Metal has no such option).
            if be != "metal" and "--mtp-draft-vocab" not in args:
                own_vocab = [g for g in captured_groups if g[0] == "--mtp-draft-vocab" and len(g) == 2]
                if own_vocab:
                    args += own_vocab[-1]
            if "--mtp-draft-vocab" not in args:
                from strata_control import drafting                                 # the drafter's token subset, named by the config (qwen4_draft_vocab) or resolved as a DFlash2 start resolves it
                choice = cfg.get(qwen4_family.MTP_DRAFT_VOCAB_CONFIG_KEY)          # the config's subset name (en | latin | cjk | ...), if any
                vocab = drafting.shipped_vocab(choice) if isinstance(choice, str) and choice in drafting.VOCAB_FILES else None
                if vocab is not None and vocab.is_file():                           # the shipped subset the config names
                    args += ["--mtp-draft-vocab", str(vocab)]
                elif str(cfg.get("backend") or "cuda").lower() != "metal":
                    # D1 / F7 (L6): give every non-Mac Qwen4 draft layer (Unsloth, GSQ-RCO, and .strata) the
                    # locale-appropriate short vocab list via auto_vocab; disable shortlist where no list fits.
                    saved_choice = cfg.get("draft_vocab")
                    if saved_choice or not drafting.locale_unsupported_script():
                        base_vocab = drafting.vocab_path(args)
                        if base_vocab is not None:
                            vocab, _vocab_note = drafting.auto_vocab(
                                cfg, args, base_vocab, drafting.FORM_FILE,
                                data_dir=drafting.data_dir_of(args),
                            )
                            if vocab is not None:
                                args += ["--mtp-draft-vocab", str(vocab)]
            from serve import kqp_default
            if had_batch_mtp and "--batch-mtp" not in args and kqp_default.batch_mtp_keep(cfg, args):   # 0.2.34 X4: parallel 2 or more with STRATA_KQP_PARALLEL (the person's, any place they set it); a single chat never goes through the batch code (serve/kqp_default.py)
                args.append("--batch-mtp")
    loop = cfg.get(qwen4_family.LOOP_CONFIG_KEY)
    backend = cfg.get("backend") or "cuda"
    if not qwen4_family.loop_ready(build, backend, env=main_env_override):                      # Loop is coming for this build on this backend: an old config's key and flags are ignored
        if loop or any(f in args for f in qwen4_family.ALL_LOOP_FLAGS):
            args = _without(args, qwen4_family.ALL_LOOP_FLAGS)
            if announce:
                print(f"[strata] Qwen4-35B-A3B: {qwen4_family.loop_coming_note(build, backend)}", flush=True)
        loop = None
    if not loop:                                                        # Loop is OFF (the key is the one switch: absent = off): no Loop flag of either spelling reaches the engine, whoever wrote it (args, user_args, an earlier On)
        args = _without(args, qwen4_family.ALL_LOOP_FLAGS)
    args = _without(args, (qwen4_family.ENGINE_LOOP_DIRECT_FLAG,))       # no engine takes --loop-direct-t1 (an older setup wrote it into the arguments): it is the server's own option (loop_direct_default)
    if loop and Path(str(loop)).is_file():                               # (setup also writes the flags into the arguments: then they are there already, once; a flag the person wrote is kept)
        add = qwen4_family.loop_engine_args(loop, build, be, env=main_env_override)
        pairs, i = [], 0
        while i < len(add):                                              # [flag, value] pairs
            pairs.append(add[i:i + 2])
            i += len(pairs[-1])
        for pair in pairs:
            if pair[0] not in args:
                args += pair
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {qwen4_family.LOOP_WORDS}", flush=True)
    from serve import kqp_default
    args = _with_a2_prefill_default(cfg, args, exe=exe, announce=announce)
    from strata_control import user_args as _ua
    mine = _ua.capture(cfg)
    args = drop_multi_chat_kv_resident(cfg, args, mine=mine)
    kr_cfg = cfg.get("kv_resident")
    if "--kv-resident" not in mine and isinstance(kr_cfg, int) and not isinstance(kr_cfg, bool) and kr_cfg >= 0:
        args = _without(args, ("--kv-resident",)) + ["--kv-resident", str(kr_cfg)]
    args = args + kqp_default.lookup_args(cfg, args, announce=announce)       # a single chat on a wide-window (W>8) CUDA package gets the 8-row build's --lookup-max-t 12 (serve/kqp_default.py)
    return with_windows_vram_rule(cfg, args, announce=announce)


def _resolve_engine_version(cfg: dict, exe: str | None = None) -> str:
    """F8: resolve the actual engine version from explicit cfg, BUILD.json/COMPONENT.json beside `exe`, or installed component."""
    ver = str((cfg or {}).get("engine_version") or "").strip()
    if ver:
        return ver
    if exe:
        try:
            p = Path(str(exe))
            for meta_name in ("BUILD.json", "COMPONENT.json"):
                mp = p.parent / meta_name
                if mp.is_file():
                    v = str(json.loads(mp.read_text(encoding="utf-8")).get("version") or "").strip()
                    if v:
                        return v
        except Exception:  # noqa: BLE001
            pass
    try:
        from strata_control import qwen4_family
        v = qwen4_family.installed_engine_version()
        if v:
            return str(v).strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _with_a2_prefill_default(cfg: dict, args: list, *, exe: str | None = None, engine_version: str | None = None, vram_gib: float | None = None,
                             platform: str | None = None, archs: list[str] | tuple[str, ...] | None = None,
                             announce: bool = True) -> list:
    """A2/F8 (L9): stop forcing --prefill 4096 on Qwen4 GGUF single-chat launches where engine >= 0.1.94 picks a better chunk.

    * NVIDIA >= 12 GB, DGX Spark (unified CUDA), Radeon Linux, Strix Halo -> ``auto``
    * RX 6000 / RX 7000 Windows -> ``7168``
    * < 12 GB, Arc, Mac, .strata tiers, multi-chat (`--batch`/`--parallel` > 1), older engines (< 0.1.94), or user-typed ``--prefill`` -> unchanged.
    """
    if not is_qwen4(cfg) or is_strata_build(cfg):
        return args
    # #12447: hand-maintained configs without `args_written` cannot be distinguished from explicit user choices;
    # leave their `--prefill 4096` untouched instead of silently rewriting it to `auto`.
    if "args_written" not in cfg or not isinstance(cfg.get("args_written"), list):
        return args
    from strata_control import user_args
    if "--prefill" in user_args.capture(cfg):
        return args
    if "--prefill" not in args:
        return args
    idx = args.index("--prefill")
    if idx + 1 >= len(args) or str(args[idx + 1]) != "4096":
        return args
    # F8: server passes --batch (not only --parallel); check --batch, --parallel, and cfg["parallel"].
    asked_par = _requested_parallel([str(a) for a in args], cfg)
    if asked_par and asked_par > 1:
        return args
    ver = str(engine_version or "").strip() or _resolve_engine_version(cfg, exe=exe)
    if ver:
        parts = []
        for tok in ver.lstrip("v").split(".")[:3]:
            if tok.isdigit():
                parts.append(int(tok))
        if len(parts) >= 3 and tuple(parts[:3]) < (0, 1, 94):
            return args
    be = str(cfg.get("backend") or "cuda").strip().lower()
    plat = (platform or sys.platform).lower()
    is_win = plat.startswith("win")
    is_linux = plat.startswith("linux")
    if archs is None and be == "hip":
        try:
            detected = engine_card_archs(cfg, platform=plat)
            if not detected:
                from strata_control import engine_component
                detected = engine_component.hip_archs_present()
            archs = detected or ()
        except Exception:  # noqa: BLE001
            archs = ()
    a_set = {str(a).strip().lower() for a in (archs or ()) if str(a).strip()}
    if be in ("sycl", "metal"):
        return args
    new_val = None
    if be == "cuda":
        gib = vram_gib if vram_gib is not None else windows_card_gib(cfg)
        if gib is not None and gib >= 11.5:
            new_val = "auto"
        elif gib is None and vram_gib is None:
            # F8: DGX Spark (GB10 unified CUDA) reports no discrete VRAM size via nvidia-smi; enable auto prefill.
            try:
                from strata_control import qwen4_family
                gpus = (cfg or {}).get("gpu")
                dev = gpus[0] if isinstance(gpus, list) and gpus else (gpus if isinstance(gpus, int) and not isinstance(gpus, bool) else None)
                if qwen4_family.card_is_unified(dev):
                    new_val = "auto"
            except Exception:  # noqa: BLE001
                pass
    elif be == "hip":
        if is_linux or any(a.startswith("gfx115") for a in a_set):
            new_val = "auto"
        elif is_win and any(a.startswith(("gfx103", "gfx110")) for a in a_set):
            new_val = "7168"
    if new_val is None:
        return args
    out = list(args)
    out[idx + 1] = new_val
    if announce:
        print(f"[strata] Qwen4-35B-A3B: using --prefill {new_val} (A2 default; set --prefill 4096 to keep the old chunk)", flush=True)
    return out


# ---- a Windows PC and the GGUF build: video memory and RAM the system keeps (#8413) ----
RESERVE_RAISED_NOTE = ("Windows: {mib} MiB of video memory are kept free for the display and your programs (setup wrote 512, below the point where the display driver pages GPU memory to RAM); "
                       "`--vram-reserve-mib N` in this model's options sets a number")
RAM_KEPT_NOTE = "The engine keeps {gib} GiB of RAM free for the system and your programs (STRATA_RAM_KEEP_GIB in this model's environment changes it, 0 turns it off)"


def _is_gguf_program(cfg: dict | None) -> bool:
    """The start runs the GGUF build's engine program `strata` on an NVIDIA or AMD card (not a .strata tier on strata-q4-lite, not a Mac)."""
    if not is_qwen4(cfg) or is_strata_build(cfg):
        return False
    return str((cfg or {}).get("backend") or "cuda").lower() in ("cuda", "hip")


def windows_discrete_card(cfg: dict | None) -> bool:
    """A Windows PC whose card for this start is a discrete one (own video memory): AMD from the display adapters (an integrated Radeon is a shared pool, left out), NVIDIA unless nvidia-smi names a
    shared-memory chip.  False when it cannot be read: nothing is changed then."""
    backend = str((cfg or {}).get("backend") or "cuda").lower()
    try:
        from strata_control import engine_component
        if backend == "hip":
            archs = [str(a).lower() for a in engine_component.hip_archs_present()]
            return bool(archs) and not any(a in engine_component.HIP_IGPU_ARCHS for a in archs)
        from strata_control import qwen4_family
        gpus = (cfg or {}).get("gpu")
        device = gpus[0] if isinstance(gpus, list) and gpus else None
        return bool(engine_component._smi_query("name")) and not qwen4_family.card_is_unified(device)
    except Exception:                                      # noqa: BLE001 - a card that cannot be read changes nothing
        return False


def _linux_hip_discrete_cards(cfg: dict) -> bool:
    """Use the launch's HIP ordinals when the KFD topology maps them unambiguously."""
    from serve import server
    from serve.server_parts.engines import gpu_all_off, gpu_list, visible_device_order
    from strata_control.engine_component import HIP_IGPU_ARCHS

    archs = server.hip_gpu_archs()
    if not archs or gpu_all_off(cfg):
        return False
    overrides = {str(key): str(value) for key, value in (cfg.get("env") or {}).items()}
    mask = "HIP_VISIBLE_DEVICES"
    try:
        if mask in overrides:
            selected = visible_device_order(overrides, "hip")
        else:
            cards = gpu_list(cfg)
            # With several cards, stage ordering cannot change which devices take part.
            selected = cards if len(cards) > 1 else server.hip_visible(cfg)
            if not selected:
                selected = visible_device_order(os.environ, "hip") if mask in os.environ else list(archs)
    except (TypeError, ValueError):
        return False
    if not selected or any(index not in archs for index in selected):
        return False
    # A lower-level visibility mask can renumber the HIP ordinals. Keep the whole-topology check then.
    if any(overrides.get(key, os.environ.get(key)) for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")):
        return all(arch not in HIP_IGPU_ARCHS for arch in archs.values())
    return all(archs[index] not in HIP_IGPU_ARCHS for index in selected)


def _is_windows() -> bool:
    return os.name == "nt"


def _guard_off(cfg: dict) -> bool:
    from strata_control import qwen4_family
    return os.environ.get(qwen4_family.NO_MEMORY_GUARD_ENV) == "1" or (cfg or {}).get("memory_guard") is False


def _asked_for(cfg: dict) -> bool:
    """The person asked for the RAM rules on Linux: `"memory_guard": true` in the run config or STRATA_QWEN4_MEMORY_GUARD=1."""
    return (cfg or {}).get("memory_guard") is True or os.environ.get("STRATA_QWEN4_MEMORY_GUARD") == "1"


def memory_guard_on(cfg: dict | None, *, windows: bool | None = None, discrete: bool | None = None) -> bool:
    """Does this start get the memory rules (the RAM to keep and the conversation cache's floor; the video-memory rule is Windows's own, with_windows_vram_rule): the GGUF build's engine, a
    discrete card, and the person has not turned them off (`"memory_guard": false` in the run config or STRATA_NO_QWEN4_MEMORY_GUARD=1).  On by default on Windows.  On Linux only when asked for
    (`"memory_guard": true` or STRATA_QWEN4_MEMORY_GUARD=1): the two Linux freezes reported (#8271: 2x RX 6800, 64 GB, 36 GB in use; #7302: a kernel bug of locked memory under swap) are not RAM
    running out, the engine's own Linux headroom (4 GiB, cgroup limits, MemAvailable) stays, and a default of 5 to 8 GiB would cost a headless server's expert copy."""
    if not isinstance(cfg, dict) or _guard_off(cfg) or not _is_gguf_program(cfg):
        return False
    win = _is_windows() if windows is None else windows
    if not win and not _asked_for(cfg):
        return False
    if discrete is not None:
        return bool(discrete)
    if not win and sys.platform.startswith("linux") and str(cfg.get("backend") or "cuda").lower() == "hip":
        return _linux_hip_discrete_cards(cfg)
    return windows_discrete_card(cfg)


def windows_card_gib(cfg: dict | None) -> float | None:
    """The video memory (GiB) of the discrete card this Windows start uses: NVIDIA from nvidia-smi, AMD from the display adapters' memory size; None when it cannot be read."""
    backend = str((cfg or {}).get("backend") or "cuda").lower()
    gpus = (cfg or {}).get("gpu")
    device = gpus[0] if isinstance(gpus, list) and gpus else (gpus if isinstance(gpus, int) and not isinstance(gpus, bool) else None)
    try:
        from strata_control import engine_component, qwen4_family
        if backend == "hip":
            adapters = engine_component.windows_display_adapters()
            amd_cards = engine_component.windows_amd_cards(adapters)
            devices = {c.get("device") for c in amd_cards}
            sizes = [float(a.get("vram_gb") or 0.0) for a in adapters if a.get("device") in devices]
            if len(amd_cards) > 1:
                try:
                    from serve.telemetry import windows_amd_cards as hip_ordered_amd_cards
                    exe = (cfg or {}).get("exe")
                    ordered = hip_ordered_amd_cards(exe=exe if isinstance(exe, str) and not engine_component.is_reference(exe) else None)
                    idx = device if device is not None else 0
                    if 0 <= idx < len(ordered) and ordered[idx].get("vram_bytes"):
                        return float(ordered[idx]["vram_bytes"]) / (1 << 30)
                except Exception:  # noqa: BLE001 - fall back to max(sizes)
                    pass
            return max(sizes) if sizes and max(sizes) > 0 else None
        return qwen4_family.card_vram_gib(device)
    except Exception:                                      # noqa: BLE001 - a card that cannot be read changes nothing
        return None


def with_windows_vram_rule(cfg: dict, args: list, *, windows: bool | None = None, discrete: bool | None = None, vram_gib: float | None = None, announce: bool = True) -> list:
    """The `--vram-reserve-mib 512` the setup wrote, raised on a Windows PC with a discrete card to the engine's own Windows floor for the card (qwen4_family.wddm_reserve_floor_mib: 1280 MiB on 16 GB):
    below it the display driver pages GPU memory to RAM, and a number on the command line switches the engine's own rule off.  A number the person set (user_args), any other number and a card of an unknown
    size stay as they are."""
    if not (_is_windows() if windows is None else windows) or not memory_guard_on(cfg, windows=windows, discrete=discrete):      # (the video-memory rule is WDDM's: never on Linux, even when the RAM rules are asked for there)
        return args
    from strata_control import qwen4_family, user_args
    if vram_gib is None:
        vram_gib = windows_card_gib(cfg)
    out, mib = qwen4_family.raised_default_vram_reserve(args, vram_gib, user_args.capture(cfg))
    if mib is None:
        return args
    if announce:
        print(f"[strata] Qwen4-35B-A3B: {RESERVE_RAISED_NOTE.format(mib=mib)}", flush=True)
    return out


LINUX_TIGHT_RAM_MAX_GIB = 18.0   # F27 (#12172): 16 GB RAM Linux hosts (often with no swap) get OOM-killed if an 11+ GiB anonymous expert arena is allocated.
LINUX_TIGHT_RAM_KEEP_GIB = 4


def ram_keep_for(cfg: dict, args: list, *, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None) -> int:
    """The GiB of RAM this start asks the engine to keep free: the person's own STRATA_RAM_KEEP_GIB (the run config's env, then the environment: a number above 0, or 0 for none), else the Windows rule
    (qwen4_family.ram_keep_gib of the PC's RAM), or LINUX_TIGHT_RAM_KEEP_GIB on tight-RAM (<= 18 GiB) Linux discrete GGUF hosts (#12172, F27); 0 when the person sized the RAM by hand (a RAM mode in the arguments),
    or when the RAM cannot be read."""
    from strata_control import qwen4_family
    if any(f in [str(a) for a in args or []] for f in qwen4_family.RAM_OWN_FLAGS):
        return 0
    guard = memory_guard_on(cfg, windows=windows, discrete=discrete)
    win = _is_windows() if windows is None else windows
    tight_linux = False
    if not guard:
        if win or not isinstance(cfg, dict) or _guard_off(cfg) or not _is_gguf_program(cfg):
            return 0
        if discrete is False:
            return 0
        if ram_gib is None:
            try:
                from strata_control import conversation_cache_size
                ram_gib = conversation_cache_size.host_ram_mib()[0] / 1024.0
            except Exception:  # noqa: BLE001
                return 0
        if not ram_gib or float(ram_gib) <= 0.0 or float(ram_gib) > LINUX_TIGHT_RAM_MAX_GIB:
            return 0
        if discrete is None:
            if sys.platform.startswith("linux") and str(cfg.get("backend") or "cuda").lower() == "hip":
                if not _linux_hip_discrete_cards(cfg):
                    return 0
            elif not windows_discrete_card(cfg):
                return 0
        tight_linux = True
    own = (cfg.get("env") or {}).get(qwen4_family.RAM_KEEP_ENV, os.environ.get(qwen4_family.RAM_KEEP_ENV))
    if own is not None and str(own).strip() != "":
        try:
            return max(0, int(float(own)))
        except ValueError:
            return 0
    if tight_linux:
        return LINUX_TIGHT_RAM_KEEP_GIB
    if ram_gib is None:
        from strata_control import conversation_cache_size
        ram_gib = conversation_cache_size.host_ram_mib()[0] / 1024.0
    return qwen4_family.ram_keep_gib(ram_gib)


RESIDENT_HEADROOM_ENV = "STRATA_RESIDENT_HEADROOM_GIB"
PREFILL_CPU_SHARE_ENV = "STRATA_PREFILL_CPU_SHARE"
LINUX_PREFILL_CPU_SHARE_FLOOR_GIB = 1.5
LINUX_PREFILL_CPU_SHARE_ENGINE_MARGIN_GIB = 3.5


def with_ram_keep_env(cfg: dict, args: list, env: dict, *, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None, announce: bool = True) -> dict:
    """`env` with STRATA_RAM_KEEP_GIB for a Windows start of the GGUF build that has none (the engine loads its pinned expert arena only if that much RAM stays free after it, else it keeps the hottest
    experts in RAM and reads the rest from the drive: slower, never a failed start).  A value already in `env` (the person's, or the app's) is left as it is.
    A9 (#8820): when setting 7 GiB on a 32 GB Windows PC for a K/Unsloth GGUF build, also pass STRATA_RESIDENT_HEADROOM_GIB=6 so the fallback RAM copy keeps ~2 GiB more experts out of SSD."""
    from strata_control import qwen4_family
    win = _is_windows() if windows is None else windows
    keep = ram_keep_for(cfg, args, ram_gib=ram_gib, windows=windows, discrete=discrete)
    if qwen4_family.RAM_KEEP_ENV not in env and keep > 0:
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {RAM_KEPT_NOTE.format(gib=keep)}", flush=True)
        env[qwen4_family.RAM_KEEP_ENV] = str(keep)
    if win and keep == 7 and _is_gguf_program(cfg) and RESIDENT_HEADROOM_ENV not in env:
        env[RESIDENT_HEADROOM_ENV] = "6"
    return env


def with_linux_prefill_cpu_share_env(cfg: dict, args: list, env: dict, *, avail_ram_gib: float | None = None, linux: bool | None = None, announce: bool = False) -> dict:
    """A9 (#8393): Linux prefill CPU-share floor lowered from the engine's 3.3 GiB margin to 1.5 GiB.

    When a Linux Qwen4 GGUF start has between 1.5 GiB and 3.5 GiB of available RAM and neither the user nor
    config set STRATA_PREFILL_CPU_SHARE, pass STRATA_PREFILL_CPU_SHARE=auto so short follow-up prompts
    continue to benefit from CPU expert assistance instead of stalling on PCIe.
    """
    is_lin = sys.platform.startswith("linux") if linux is None else bool(linux)
    if not is_lin or not _is_gguf_program(cfg) or PREFILL_CPU_SHARE_ENV in env:
        return env
    if any(str(a) == "--prefill-cpu-share" for a in (args or ())):
        return env
    if avail_ram_gib is None:
        try:
            from strata_control import conversation_cache_size
            avail_ram_gib = conversation_cache_size.host_ram_mib()[1] / 1024.0
        except Exception:  # noqa: BLE001
            return env
    try:
        avail = float(avail_ram_gib)
    except (TypeError, ValueError):
        return env
    if LINUX_PREFILL_CPU_SHARE_FLOOR_GIB <= avail < LINUX_PREFILL_CPU_SHARE_ENGINE_MARGIN_GIB:
        env[PREFILL_CPU_SHARE_ENV] = "auto"
        if announce:
            print(f"[strata] Qwen4-35B-A3B: Linux RAM headroom {avail:.1f} GiB >= {LINUX_PREFILL_CPU_SHARE_FLOOR_GIB:g} GiB floor; keeping prefill CPU share on ({PREFILL_CPU_SHARE_ENV}=auto)", flush=True)
    return env



def with_exact_default_env(cfg: dict, env: dict, *, archs=None, announce: bool = True) -> dict:
    """env with the EXACT switches of the card for Qwen4 builds (both `.strata` and GGUF, HIP, engine >= 0.1.76; X5):
    - Strix Halo (`gfx1151`): `STRATA_HALO_Q4=1` + `STRATA_HALO_Q4_EXACT=1`
    - RX 7900 XTX (`gfx1100`, GGUF): `STRATA_XTX_Q4=1`
    - RX 7900 XT (`gfx1100`, non-GRE) & GGUF RDNA2 (`gfx1030`/`gfx1031`, RX 6700-6950 XT): `STRATA_RDNA23=1` + `STRATA_RDNA23_EXACT=1`
    Called after the config's own env entries went into env: any name already present in env (from the person's shell or
    the config, `=0` included) leaves the pair alone."""
    if not is_qwen4(cfg):
        return env
    from strata_control import qwen4_family
    add = qwen4_family.exact_default_env(cfg.get("backend"), env=env, archs=archs, is_gguf=not is_strata_build(cfg))
    if add:
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {EXACT_DEFAULT_NOTE.format(names=' '.join(sorted(add)))}", flush=True)
        env.update(add)
    return env


RTX30_EXACT_NOTE = "this RTX 30 card ({name}, {gb:.0f} GB) runs the engine's bit-exact kernels by default (STRATA_RTX30_Q4_EXACT=1); set STRATA_RTX30_Q4_EXACT=0 in the config's env (or the environment) to turn it off"


def with_rtx30_exact_env(cfg: dict, args: list, env: dict, *, cards=None, components=None, announce: bool = True) -> dict:
    """env for a Qwen4 start on one discrete RTX 30 card (compute capability 8.6) with 20 GiB or more: STRATA_RTX30_Q4_EXACT=1 (qwen4_family.rtx30_exact_default_env), the engine's bit-exact kernels; never the fast switch
    STRATA_RTX30_Q4 or PF_EXP.  Called after the config's own env went into env: STRATA_RTX30_Q4 or STRATA_RTX30_Q4_EXACT there (the shell or the config, =0 too) is the person's and leaves it alone.
    Only the main `strata` engine reads it (every NVIDIA tier since 0.2.32): nothing for a .strata tier still on strata-q4-lite, another backend, another card, several cards, or an engine older than 0.1.83."""
    from strata_control import qwen4_family
    if not is_qwen4(cfg) or str(cfg.get("backend") or "cuda").lower() != "cuda" or (is_strata_build(cfg) and not qwen4_family.is_main_converted_config(cfg, args)):
        return env
    add = qwen4_family.rtx30_exact_default_env(cfg, env=env, components=components, cards=cards)
    if add:
        if announce:
            card = qwen4_family.rtx30_exact_card(cfg, cards=cards) or {}
            print(f"[strata] Qwen4-35B-A3B: {RTX30_EXACT_NOTE.format(name=card.get('name') or 'sm_86', gb=float(card.get('mib') or 0) / 1024.0)}", flush=True)
        env.update(add)
    return env


KQP_METAL_NOTE = "this Mac runs the engine's joint multi-slot prefill and wide batch window by default (STRATA_KQP_METAL=1; the same answers, many chats at once faster); set STRATA_KQP_METAL=0 in the config's env (or the environment) to turn it off"


def with_kqp_metal_env(cfg: dict, args: list, env: dict, *, components=None, platform_name: str | None = None, announce: bool = True) -> dict:
    """env for a Qwen4 start on a Mac (Metal): STRATA_KQP_METAL=1 (qwen4_family.kqp_metal_default_env) when the installed engine has it AND was built with a wide window (BUILD.json verify_max_t >= 64).
    Called after the config's own env went into env: the name there (the shell or the config, 0 too) is the person's and is left alone.  Nothing for another backend or platform, or an older / narrow engine."""
    from strata_control import qwen4_family
    add = qwen4_family.kqp_metal_default_env(cfg, env=env, components=components, platform_name=platform_name)
    if add:
        if announce:
            print(f"[strata] Qwen4-35B-A3B: {KQP_METAL_NOTE}", flush=True)
        env.update(add)
    return env


NV_FAST_NOTE = "{switch}=1 on this {name} ({arch}) for the {build} build: measured faster with the same quality (set {switch}=0 in the config's env or the environment to turn it off)"


def with_nv_fast_env(cfg: dict, args: list, env: dict, *, cards=None, components=None, announce: bool = True) -> dict:
    """env for a Qwen4 start whose build and one NVIDIA card match a row of qwen4_family.NV_FAST_DEFAULTS (a speed switch measured faster with the golden inside the noise on that build and card,
    owner 2026-12-17): that switch =1.  Called after the config's own env went into env: any #8211 switch there (qwen4_family.NV_FAST_NAMES, from the person's shell or the config, =0 too) leaves it alone.
    Only the main `strata` engine reads them: nothing for a .strata tier still on strata-q4-lite, another backend, another card or build, several cards, or an engine older than 0.1.84."""
    from strata_control import qwen4_family
    if not is_qwen4(cfg) or str(cfg.get("backend") or "cuda").lower() != "cuda" or (is_strata_build(cfg) and not qwen4_family.is_main_converted_config(cfg, args)):
        return env
    add = qwen4_family.nv_fast_default_env(cfg, args, env=env, components=components, cards=cards)
    if add:
        if announce:
            card = qwen4_family.nv_fast_card(cfg, cards=cards) or {}
            build = qwen4_family.build_of_config(cfg, args) or "?"
            for switch in sorted(add):
                print(f"[strata] Qwen4-35B-A3B: {NV_FAST_NOTE.format(switch=switch, name=card.get('name') or 'NVIDIA card', arch=card.get('arch') or '?', build=build)}", flush=True)
        env.update(add)
    return env


SLOT_KV_ENV = "STRATA_SLOT_KV_ELASTIC"
SLOT_KV_ENV_NAMES = (SLOT_KV_ENV, "STRATA_SHARED_KV_POOL")


def _explicit_kv_resident_off(cfg: dict, args: list) -> bool:
    """True when the config or args explicitly disabled KV streaming via kv_resident=0 / --kv-resident 0."""
    kr = cfg.get("kv_resident") if isinstance(cfg, dict) else None
    if isinstance(kr, int) and not isinstance(kr, bool) and kr == 0:
        return True
    toks = [str(a) for a in (args or ())]
    for i in range(len(toks) - 1):
        if toks[i] == "--kv-resident" and toks[i + 1].strip() == "0":
            return True
    return False


def with_batch_slot_env(cfg: dict, args: list, env: dict, *, announce: bool = True, vram_gib: float | None = None) -> dict:
    """env for a main-route Qwen4 start with several requests at once:
    - converted `.strata` tier on NVIDIA: STRATA_SLOT_KV_ELASTIC=1 (slots grow K/V on demand).
    - S4-serve: >= 2 chats on >= 24 GB VRAM (any Qwen4 build): STRATA_KV_AUTO_RESIDENT=0 so the shared K/V pool stays on GPU.
    - Explicit `--kv-resident 0` / `kv_resident: 0`: STRATA_KV_AUTO_RESIDENT=0 so auto KV-spill never overrides it."""
    from strata_control import qwen4_family
    if not is_qwen4(cfg):
        return env
    if _explicit_kv_resident_off(cfg, args) and "STRATA_KV_AUTO_RESIDENT" not in env:
        env["STRATA_KV_AUTO_RESIDENT"] = "0"
    asked = _requested_parallel([str(a) for a in args], cfg)
    if asked and asked >= 2:
        if vram_gib is None:
            vram_gib = windows_card_gib(cfg)
        if vram_gib is not None and float(vram_gib) >= 24.0 and "STRATA_KV_AUTO_RESIDENT" not in env:
            env["STRATA_KV_AUTO_RESIDENT"] = "0"
    if str(cfg.get("backend") or "cuda").lower() != "cuda" or not qwen4_family.is_main_converted_config(cfg, args):
        return env
    if not asked or asked < 2 or any(name in env for name in SLOT_KV_ENV_NAMES):
        return env
    env[SLOT_KV_ENV] = "1"
    if announce:
        print(f"[strata] Qwen4-35B-A3B: {asked} requests at once: each request slot keeps K/V only for the cells its chat uses ({SLOT_KV_ENV}=1; =0 in the config's env turns it off)", flush=True)
    return env


def drop_multi_chat_kv_resident(cfg: dict, args: list, *, vram_gib: float | None = None, mine=None) -> list:
    """S4-serve: drop `--kv-resident N` on >= 2 chats and >= 24 GB per-card VRAM unless explicitly set by the user in user_args.
    #12406: never drop `--kv-resident` on multi-GPU setups with smaller individual cards (e.g. 2x16 GB)."""
    if not is_qwen4(cfg):
        return args
    out = [str(a) for a in (args or ())]
    asked = _requested_parallel(out, cfg)
    if not asked or asked < 2 or "--kv-resident" not in out:
        return out
    if _explicit_kv_resident_off(cfg, out):
        return out
    if mine and "--kv-resident" in [str(a) for a in mine]:
        return out
    if vram_gib is None:
        if not _is_single_gpu_cfg(cfg, out):
            return out
        vram_gib = windows_card_gib(cfg)
    if vram_gib is None or float(vram_gib) < 24.0:
        return out
    res: list[str] = []
    i = 0
    while i < len(out):
        if out[i] == "--kv-resident":
            i += 2 if i + 1 < len(out) and not out[i + 1].startswith("--") else 1
            continue
        res.append(out[i])
        i += 1
    return res


DENSE_ARENA_ENV = "STRATA_NATIVE_DENSE_ARENA"


def _is_single_gpu_cfg(cfg: dict, args: list) -> bool:
    if any(str(a) in ("--layer-split", "--peer-device") for a in (args or ())):
        return False
    if (cfg or {}).get("layer_split"):
        return False
    for key in ("gpu", "gpus"):
        v = (cfg or {}).get(key)
        if isinstance(v, (list, tuple)) and len(v) > 1:
            return False
    roles = (cfg or {}).get("gpu_roles")
    if isinstance(roles, dict) and sum(1 for r in roles.values() if str(r).strip().lower() != "off") > 1:
        return False
    return True


def with_dense_arena_env(cfg: dict, args: list, env: dict) -> dict:
    """env for a main-route Qwen4 start on NVIDIA (converted `.strata` tier OR single-GPU GGUF build, A8 part 1):
    STRATA_NATIVE_DENSE_ARENA=1 packs dense projections into one VRAM slab instead of one 2 MiB-aligned allocation
    each (+~405-590 expert slots on 8-16 GB cards).  A name of the person's (the shell or the config, =0 too) is kept.
    Nothing for strata-q4-lite, multi-GPU splits, a Mac or another backend."""
    from strata_control import qwen4_family
    if not is_qwen4(cfg) or str(cfg.get("backend") or "cuda").lower() != "cuda":
        return env
    is_main_tier = qwen4_family.is_main_converted_config(cfg, args)
    is_single_gguf = _is_gguf_program(cfg) and _is_single_gpu_cfg(cfg, args)
    if not (is_main_tier or is_single_gguf):
        return env
    if DENSE_ARENA_ENV not in env:
        env[DENSE_ARENA_ENV] = "1"
    return env


EXACT_DEFAULT_NOTE ="this card runs the engine's EXACT form by default ({names}); set STRATA_HALO_Q4=0 or STRATA_RDNA23=0 in the config's env (or the environment) to turn it off"


def ram_floor_args(cfg: dict, args: list, *, takes_flag=None, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None) -> list:
    """`--conversation-cache-min-free-mib N` for parked conversations so they never eat into system RAM without
    disabling parking on 32-64 GB Windows PCs (#8357/#8393/#8879):
    - Windows (with memory guard on): 4096 MiB on >= 48 GB RAM (>= 46.0 GiB reported), 1024 MiB on 32 GB RAM (< 46.0 GiB),
      leaving `STRATA_RAM_KEEP_GIB` (expert-copy floor) untouched.
    - Linux opt-in `memory_guard=True`: keeps the `ram_keep_for` GiB floor (> 2560 MiB).
    Only passed when the start sets none, no `RAM_OWN_FLAGS` are set, and `takes_flag(flag)` does not say no."""
    from strata_control import qwen4_family
    flag = qwen4_family.RAM_KEEP_FLOOR_FLAG
    if flag in [str(a) for a in args or []]:
        return args
    if not memory_guard_on(cfg, windows=windows, discrete=discrete):
        return args
    if any(f in [str(a) for a in args or []] for f in qwen4_family.RAM_OWN_FLAGS):
        return args
    win = _is_windows() if windows is None else bool(windows)
    if win:
        if ram_gib is None:
            from strata_control import conversation_cache_size
            ram_gib = conversation_cache_size.host_ram_mib()[0] / 1024.0
        if not ram_gib or float(ram_gib) <= 0:
            return args
        if takes_flag is not None and takes_flag(flag) is False:
            return args
        floor_mib = 4096 if float(ram_gib) >= 46.0 else 1024
        return [*args, flag, str(floor_mib)]
    keep = ram_keep_for(cfg, args, ram_gib=ram_gib, windows=windows, discrete=discrete)
    if keep <= 0 or keep * 1024 <= 2560:
        return args
    if takes_flag is not None and takes_flag(flag) is False:
        return args
    return [*args, flag, str(keep * 1024)]


def conversation_spill_args(cfg: dict, args: list, *, takes_flag=None) -> list:
    """L4/E1: enable SSD conversation spill (`--conversation-spill-dir`) for Qwen4 `.strata` tiers (whose `--pack`
    sits under `<folder>/main/<tier>/pack` rather than `<data>/packs/<tag>`, so generate.cpp cannot auto-derive
    `<data>/conversation-spill`) AND `--conversation-spill-persist` so Qwen4 chats survive restarts cleanly.
    Strictly gated on `takes_flag(...) is True` so engines without these flags (Metal, SYCL, older builds) never see them."""
    if not is_qwen4(cfg):
        return args
    out = [str(a) for a in (args or ())]
    if "--conversation-spill-mib" in out:
        try:
            idx = out.index("--conversation-spill-mib")
            if idx + 1 < len(out) and int(out[idx + 1]) <= 0:
                return out
        except (ValueError, IndexError):
            pass
    if takes_flag is None:
        return out
    if "--conversation-spill-dir" not in out and "--pack" in out:
        p_idx = out.index("--pack")
        if p_idx + 1 < len(out):
            pack_p = Path(out[p_idx + 1])
            # Only needed when --pack is not under <data>/packs/<tag> (e.g. Qwen4 .strata tiers under main/<tier>/pack)
            if pack_p.parent.name.lower() != "packs" and takes_flag("--conversation-spill-dir") is True:
                spill_root = None
                for anc in pack_p.parents:
                    if anc.name.lower() == "models" and anc.parent != anc:
                        spill_root = anc.parent / "conversation-spill"
                        break
                if spill_root is None:
                    spill_root = pack_p.parent / "conversation-spill"
                out = [*out, "--conversation-spill-dir", str(spill_root)]
    # #12619: --conversation-spill-persist stays opt-in (matching docs/DETAILS.md "Default off") so idle sessions
    # do not trigger unsolicited 14-21 GB NVMe writes every 20s unless the user explicitly enabled persistence.
    if (
        "--conversation-spill-persist" not in out
        and (cfg or {}).get("conversation_spill_persist") is True
        and takes_flag("--conversation-spill-persist") is True
    ):
        out = [*out, "--conversation-spill-persist"]
    return out


# ---- Windows Radeon RX 9000 (gfx1200 / gfx1201): the first verify window must not be launched from the thread that serves its doorbells (#7915, #7967) ----
VERIFY_ASYNC_ENV = "STRATA_VERIFY_ASYNC_LAUNCH"
GFX12_DEFAULTS_ENV = "STRATA_GFX12_DEFAULTS"
GFX12_ARCHS = ("gfx1200", "gfx1201")
VERIFY_ASYNC_NOTE = ("Windows Radeon RX 9000: the first verify window is launched from a helper thread (STRATA_VERIFY_ASYNC_LAUNCH=1), which stops the start that hung after "
                     "\"captured the 1-token window\"; STRATA_VERIFY_ASYNC_LAUNCH=0 in this model's environment turns it off")


def _windows_gfx12(cfg: dict | None) -> bool:
    """A Windows start on a Radeon RX 9000 (gfx1200 / gfx1201), from the display adapters; False when the card cannot be read."""
    try:
        from strata_control import engine_component
        archs = [str(a).lower() for a in engine_component.hip_archs_present()]
        return bool(archs) and all(a in GFX12_ARCHS for a in archs)
    except Exception:                                      # noqa: BLE001 - a card that cannot be read changes nothing
        return False


def with_verify_async_env(cfg: dict | None, env: dict, *, windows: bool | None = None, gfx12: bool | None = None, announce: bool = True) -> dict:
    """`env` with STRATA_VERIFY_ASYNC_LAUNCH=1 for a Qwen4 start of the HIP engine on a Windows Radeon RX 9000, when nothing names it (the person's own value, 0 included, and the run config's env stay).
    Without it the first verify window's graph is launched from the main thread, which is also the one that must serve the graph's CPU doorbells: on these cards about half the starts hung there
    (#7967: 5 of 10 cold starts hung, 10 of 10 started with the switch; --batch 2 to 4 deadlocked every time, then 6 of 6 ran; 40 to 50 restarts without a hang), and Windows then reset the driver (#7915).
    The engine already sets this for gfx11 and gfx1151 (engine/src/core/arch_defaults.cpp) and, with PR #8008, for Windows gfx12; this passes the same value to an engine that does not yet.  Its two off
    switches are honoured here too: STRATA_VERIFY_ASYNC_LAUNCH=0 (any value of that name stays) and STRATA_GFX12_DEFAULTS=0, in the person's environment or the run config's env."""
    if not is_qwen4(cfg) or VERIFY_ASYNC_ENV in env or str((cfg or {}).get("backend") or "").lower() != "hip":
        return env
    if str(env.get(GFX12_DEFAULTS_ENV, "")).strip() == "0":          # the engine's own off switch for its gfx12 defaults (PR #8008): the person turned them off, so none is passed
        return env
    if not (_is_windows() if windows is None else windows) or not (_windows_gfx12(cfg) if gfx12 is None else gfx12):
        return env
    env[VERIFY_ASYNC_ENV] = "1"
    if announce:
        print(f"[strata] Qwen4-35B-A3B: {VERIFY_ASYNC_NOTE}", flush=True)
    return env


#: 0.2.34 X3 (R9700-DEC): a Loop (2 steps) start on Windows AMD runs rocBLAS without its hipBLASLt backend.  The Loop adapter's FP32 GEMMs (hipblasSgemm,
#: engine/src/kernels/cuda/loop_adapter.cu) reach rocBLAS's hipBLASLt route, whose solution lookup faults in the Windows package's libtensilelite-host.dll
#: (0xC0000005 at the first prompt of 1,314 tokens or more; R9700, engine 0.1.84 rx9070, Compact).  With ROCBLAS_USE_HIPBLASLT=0 the same start answered prompts of
#: 1.3K to 22.7K tokens; its prompt reads at about a third of the speed without Loop (a faster path, the adapter's own kernels on HIP, is an engine item).  Only Loop-on
#: starts get it; a value of the person's (the environment or the run config's env, 1 included) wins.
LOOP_HIPBLASLT_ENV = "ROCBLAS_USE_HIPBLASLT"
LOOP_HIPBLASLT_NOTE = ("Loop (2 steps) on an AMD card under Windows runs the GPU math library without hipBLASLt (ROCBLAS_USE_HIPBLASLT=0), because long prompts "
                       "stopped the engine otherwise; with Loop on, prompts are read more slowly")


def loop_on_in_start(cfg: dict | None, args: list) -> bool:
    """Does this Qwen4 start run Loop (2 steps)?  As extra_args decides it: the config's Loop key (the one switch: without it no Loop flag reaches the engine, whoever wrote
    it) with Loop ready for its build and card."""
    from strata_control import qwen4_family
    if not (cfg or {}).get(qwen4_family.LOOP_CONFIG_KEY):
        return False
    build = qwen4_family.build_of_config(cfg, list(args or []))
    return bool(build) and qwen4_family.loop_ready(build, (cfg or {}).get("backend") or "cuda")


def with_loop_hipblaslt_env(cfg: dict | None, args: list, env: dict, *, windows: bool | None = None, announce: bool = True) -> dict:
    """`env` with ROCBLAS_USE_HIPBLASLT=0 for a Loop-on Qwen4 start of the HIP engine on Windows (every AMD arch) when nothing names it; any other start: env as it is."""
    if not is_qwen4(cfg) or LOOP_HIPBLASLT_ENV in env or str((cfg or {}).get("backend") or "").lower() != "hip":
        return env
    if not (_is_windows() if windows is None else windows) or not loop_on_in_start(cfg, args):
        return env
    env[LOOP_HIPBLASLT_ENV] = "0"
    if announce:
        print(f"[strata] Qwen4-35B-A3B: {LOOP_HIPBLASLT_NOTE}", flush=True)
    return env


def _is_windows() -> bool:
    return os.name == "nt"



def is_strata_build(cfg: dict | None) -> bool:
    """The run config is a Qwen4 .strata build (Compact / Balanced / Ultra) that runs on strata-q4-lite: its model name or model file names one of the three builds.
    False when the config is converted for the main `strata` engine (e.g. `STRATA_QWEN4_ON_MAIN=1` or `--pack` + `<Tier>.gguf` on `strata`)."""
    if not is_qwen4(cfg):
        return False
    from strata_control import qwen4_family
    if qwen4_family.is_main_converted_config(cfg):
        return False
    build = qwen4_family.build_of_model_name(cfg.get("model_name")) or qwen4_family.build_of_file(qwen4_family.model_arg(cfg.get("args")))
    if build not in qwen4_family.BUILDS:
        return False
    par = _requested_parallel([str(a) for a in (cfg.get("args") or [])], cfg) or 1
    return qwen4_family.uses_standalone_host(build, cfg.get("backend"), parallel=par, **_route(qwen4_family.saved_route_env(cfg)))


#: 0.2.34 (owner 2026-12-16): no engine package holds strata-q4-lite any more, so a saved run config that still names it (written before the move to the main engine, and not moved by `strata update` or a
#: Load since) is MOVED here, once, before the start (route_move_cmd.run_move: the same move as update / Load / `strata models move-to-main`; made from the files on the disk, nothing downloaded), and the start reads
#: the rewritten config.  A move that cannot happen ends the start with its one plain line: a start never runs strata-q4-lite.
MOVE_FAILED_LINE = "Qwen4-35B-A3B could not start: its run config still names strata-q4-lite, which this Strata no longer has, and the one-time move to the main engine did not work. {note}"


def needs_move_before_start(cfg) -> bool:
    """Is this a saved Qwen4 .strata run config that still names strata-q4-lite (qwen4_family.saved_route_env marks it)?"""
    from strata_control import qwen4_family
    return isinstance(cfg, dict) and is_qwen4(cfg) and qwen4_family.saved_q4lite(qwen4_family.saved_route_env(cfg))


def move_before_start(cfg_path, cfg: dict, *, run_move=None, read=None, say=None) -> dict:
    """The run config a start uses: `cfg` as it is, or, for a config that still names strata-q4-lite (needs_move_before_start), the config the one-time move to the main engine wrote (read again from
    `cfg_path` with `read(path) -> dict`).  Raises SystemExit with one plain line when the move did not happen (never a start on strata-q4-lite).  `run_move(path, on_event) -> dict` and `say` are for tests."""
    if not needs_move_before_start(cfg):
        return cfg
    from strata_control import qwen4_family, qwen4_move
    tell = say or (lambda text: print(text, flush=True))
    if not cfg_path:
        raise SystemExit("[strata] " + MOVE_FAILED_LINE.format(note="Run it from its run config file (strata models move-to-main), then start it again."))
    if run_move is None:
        from strata_cli import route_move_cmd
        run_move = route_move_cmd.run_move
    build = qwen4_family.build_of_config(cfg) or "Compact"
    tell(f"[strata] Qwen4-35B-A3B: {qwen4_move.preparing_line(build)}")

    def on_event(ev: dict) -> None:
        text = ev.get("text")
        if text:
            tell(f"[strata]   {text}")
    got = run_move(Path(cfg_path), on_event) or {}
    if not got.get("moved"):
        raise SystemExit("[strata] " + MOVE_FAILED_LINE.format(note=str(got.get("note") or "Nothing was changed.")).strip())
    new = (read or (lambda p: json.loads(Path(p).read_text(encoding="utf-8-sig"))))(cfg_path)
    if needs_move_before_start(new):
        raise SystemExit("[strata] " + MOVE_FAILED_LINE.format(note="The run config was not rewritten."))
    tell("[strata] Qwen4-35B-A3B: moved to the main engine; starting it.")
    return new


def _requested_parallel(out: list, cfg: dict):
    """The number of requests asked for: an explicit --parallel / --batch / --slots of the arguments (a person's own), else the config's "parallel" key (the Terminal's --parallel, the app's Concurrent requests)."""
    from strata_control import qwen4_family
    for k in qwen4_family.PARALLEL_FLAGS:
        if k in out and out.index(k) + 1 < len(out):
            try:
                return int(out[out.index(k) + 1])
            except ValueError:
                return None
    n = cfg.get("parallel")
    return n if isinstance(n, int) and not isinstance(n, bool) else None



def loop_direct_default(cfg: dict | None) -> bool:
    """Does a Qwen4 start (a .strata build, the GGUF build) run requests with thinking off on the stock single pass?  Yes while its Loop is on (a Loop ready for the build and card, and the file in the config): the Loop file bypasses
    the loop when Effort is Off, so the server sends loop_passes=1 for those requests (serve/server.py loop_direct_t1; no engine takes --loop-direct-t1 itself)."""
    from strata_control import qwen4_family
    if not isinstance(cfg, dict) or not is_qwen4(cfg):
        return False
    loop = cfg.get(qwen4_family.LOOP_CONFIG_KEY)
    main_env = qwen4_family.saved_route_env(cfg)
    return bool(loop) and qwen4_family.loop_ready(qwen4_family.build_of_config(cfg), cfg.get("backend"), env=main_env)



def _config_level(cfg: dict) -> str | None:
    """The level the config's `effort` and `thinking` keys say, as one of qwen4_family.EFFORTS: `effort`, else `thinking` (on = high, off).  The one exception is the person's own `thinking` off (or false)
    beside an `effort` that is not off: it wins (a leftover `effort: "high"` must not keep a model that was switched off thinking).  It counts as the person's own only when it is not the switch setup
    wrote (`ui_thinking_written`, qwen4_family.effort_keys): a `thinking: "off"` that setup wrote with `effort: "off"` and that an app saving `effort` alone (0.2.28) left behind is only the level's shadow,
    and the effort chosen after it wins; so does a config with no `ui_thinking_written` (an install older than this rule: the pair cannot be told from the person's edit, and `effort` was always read first).
    None when neither key is set."""
    from strata_control import qwen4_family
    effort = qwen4_family.effort_of(cfg.get(qwen4_family.EFFORT_CONFIG_KEY))
    switch = qwen4_family.effort_of(cfg.get("thinking"))
    if switch == "off" and effort not in (None, "off") and _thinking_is_the_persons(cfg):
        return "off"
    return effort or switch


def _thinking_is_the_persons(cfg: dict) -> bool:
    """`thinking` off differs from the switch setup / `strata launch` wrote (ui_thinking_written was on), so someone changed it since."""
    from strata_control import qwen4_family
    written = qwen4_family.effort_of(cfg.get(qwen4_family.THINKING_WRITTEN_KEY))
    return written is not None and written != "off"


def effort_source(cfg: dict) -> str | None:
    """Where the thinking level of requests that name none comes from, in words for the start line (None when nothing in the config sets it)."""
    from strata_control import qwen4_family
    if cfg.get("reasoning_effort") not in (None, ""):
        return "reasoning_effort in the config"
    effort_raw, thinking_raw = cfg.get(qwen4_family.EFFORT_CONFIG_KEY), cfg.get("thinking")
    effort, switch = qwen4_family.effort_of(effort_raw), qwen4_family.effort_of(thinking_raw)
    if switch == "off" and effort not in (None, "off") and _thinking_is_the_persons(cfg):
        return f'thinking {json.dumps(thinking_raw)} in the config, which wins over effort {json.dumps(effort_raw)}'
    if effort:
        return f'effort {json.dumps(effort_raw)} in the config'
    return f'thinking {json.dumps(thinking_raw)} in the config' if switch else None


def effort_default(cfg: dict) -> str | None:
    """The thinking level of requests that name none, as the config's `reasoning_effort` words: the config's own `reasoning_effort` when it has one (it wins), else the config's level (`_config_level`: `thinking`
    off wins, else the `effort` key, else `thinking` on = high) through qwen4_family.EFFORT_TEMPLATE_VALUE (None there = the level word itself; off is "none").  None when nothing is set."""
    from strata_control import qwen4_family
    if cfg.get("reasoning_effort") not in (None, ""):
        return None
    level = _config_level(cfg)
    if level is None:
        return None
    if level == "off":
        return "none"                                          # the config's reasoning_effort words (http_api.clean_shared_defaults) say none; qwen4_dialect.EFFORT turns it into enable_thinking=False
    mapped = qwen4_family.EFFORT_TEMPLATE_VALUE.get(level)
    return str(mapped) if mapped else level
