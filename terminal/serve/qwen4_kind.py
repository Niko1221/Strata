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


NO_IMAGES_REPLY = ("this Qwen4-35B-A3B engine does not read images; send the text of the picture, or update Strata (an engine that reads images says images=1 at its start)")
_FEATURES: dict = {}


def parse_features(text: str) -> dict:
    """The `key=value` words of the engine's `--features` line (`features vision=1 mtp=1 ...`); {} when there is none."""
    for line in str(text or "").splitlines():
        if line.startswith("features "):
            return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)
    return {}


def features(exe: str | None, cfg: dict | None = None, timeout: float = 15.0) -> dict | None:
    """What the standalone engine says it can do: `exe --features` (no model, no card).  None when it cannot be asked: an engine older than the question exits 2 (unknown option) and a failure
    of any kind is the same answer, so the caller starts without the feature and never refuses a load.  Asked once per program file."""
    import subprocess
    if not exe or not Path(str(exe)).is_file():
        return None
    try:
        st = Path(str(exe)).stat()
        key = (str(exe), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if key in _FEATURES:
        return _FEATURES[key]
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))
    dirs = [d for d in ((cfg or {}).get("lib_dirs") or []) if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--features"], capture_output=True, text=True, errors="replace", timeout=timeout, env=env, cwd=str(Path(str(exe)).parent))
        found = parse_features(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        found = None
    _FEATURES[key] = found or None
    return _FEATURES[key]


def engine_reads_pictures(exe: str | None, cfg: dict | None = None) -> bool:
    """The standalone engine says it reads pictures (`--features`: vision=1).  An older engine (no such flag) and an engine that cannot be asked: False."""
    return str((features(_resolve_exe_path(exe, cfg), cfg) or {}).get("vision")) == "1"       # #8834: a "component:..." engine (or none given: the config's) is resolved to its file first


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


def engine_reads_dflash2(exe: str | None, cfg: dict | None = None) -> bool | None:
    """Does the standalone `strata-q4-lite` binary report `dflash2=1` in `--features`?
    Returns True when reported, False when an existing binary lacks `dflash2=1` (or rejects `--features`),
    and None when no binary file is present on disk to probe."""
    resolved = _resolve_exe_path(exe, cfg)
    if not resolved:
        return None
    feats = features(resolved, cfg)
    return bool(feats and str(feats.get("dflash2")) == "1")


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
    """The run config says the draft layer is off: the app's own switch (`"mtp": false`, strata_control/draft_layer.py) or the sidecar's mode word `off`."""
    from strata_control import draft_layer, qwen4_family
    return draft_layer.is_off(cfg) or str((cfg or {}).get(qwen4_family.MTP_MODE_KEY) or "").lower() == "off"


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
    info = probe(exe, args, cfg) if exe and ("--vision" in args or cfg.get(qwen4_family.MTP_CONFIG_KEY)) else None
    build = qwen4_family.build_of_config(cfg, args)                         # (#8403: the file the start names says the build when the config's model_name is a name of the person's)
    be = str(cfg.get("backend") or "cuda").lower()
    metal = qwen4_family.uses_metal_converter(build, be)                   # a .strata tier on a Mac: the converted GGUF on `strata` (--mtp <rt> with the --spec 2 already in the arguments)
    # a config that is not converted is on the route its setup chose (the default rule judges a fresh install against the card; it is never applied to a saved start): only the switch STRATA_QWEN4_ON_MAIN=1 says main here
    renv = qwen4_family.saved_route_env(cfg, args)                         # the route this saved config is ON (never the fresh-install default rule: a q4-lite config on a card where that rule says main still reads pictures with `--vision <file>`)
    main_conv = qwen4_family.is_main_converted_config(cfg, args) or (qwen4_family.qwen4_on_main_forced() is True and qwen4_family.uses_main_converter(build, be))
    if main_conv and "--kv-grow" not in qwen4_family.main_run_args(be):
        args = _without(args, ("--kv-grow",))                           # AMD-ONE item 6: a config written before 0.2.33 still names --kv-grow on the hip main route (HIP_MAIN_NO_KV_GROW)
    on_strata = main_conv or not qwen4_family.uses_standalone_host(build or qwen4_family.build_of_file(qwen4_family.model_arg(args)), be, **_route(renv))        # the program `strata` (the GGUF builds, Mac tiers, and CUDA/HIP/SYCL main-route tiers): `--vision` is a bare switch there and the reader is the config's "vision" section
    if on_strata and "--vision" in args:
        args = bare_vision(args)                                          # an older Load wrote `--vision <Vision.strata>` (issue 7905): the engine would stop at "unknown argument"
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
        if gone:                                                        # a derived file setup marked done is not there any more (deleted, cleaned, moved): the optional layer is left out, the model starts
            if announce:
                print(f"[strata] Qwen4-35B-A3B: {MAC_NO_DRAFT_NOTE if be == 'metal' else MISSING_MTP_NOTE}", flush=True)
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
            if gguf or main_conv:                                       # the plain start has --spec 2 (a native pack needs >= 2); with the drafter replace it cleanly without duplicating --spec
                args = _without(args, ("--spec", "--spec-long-ctx", "--spec-min-p"))
            spec_k = cfg.get(qwen4_family.MTP_SPEC_CONFIG_KEY)                      # the K the launcher / setup chose for this card (default 3 for GGUF, 2 for main-route tiers)
            if main_conv and spec_k == 2:
                spec_k = None                                                       # setup writes 2 into every main-route config (the old default): the main route's own depth rule decides (MAIN_SPEC_DEEP)
            args += qwen4_family.mtp_engine_args(mtp, cfg.get(qwen4_family.MTP_MODE_KEY) or "auto", gguf=gguf, spec_k=spec_k if isinstance(spec_k, int) and not isinstance(spec_k, bool) else None, metal=metal,
                                                 mac_gguf=bool(gguf) and be == "metal", sycl=bool(gguf) and be == "sycl", main=main_conv,
                                                 main_deep=qwen4_family.main_spec_deep_backend(be, archs=engine_card_archs(cfg) if be == "hip" else None) if main_conv else None)
            for flag in ("--mtp-q4", "--mtp-hnorm"):                                    # a person's own value of either (user_args, an earlier config) stays: no second copy of the Intel pair
                if args.count(flag) > 1:
                    i = len(args) - 1 - args[::-1].index(flag)
                    del args[i:i + 2]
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
    return with_windows_vram_rule(cfg, args, announce=announce)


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
    if not (_is_windows() if windows is None else windows) and not _asked_for(cfg):
        return False
    return windows_discrete_card(cfg) if discrete is None else bool(discrete)


def windows_card_gib(cfg: dict | None) -> float | None:
    """The video memory (GiB) of the discrete card this Windows start uses: NVIDIA from nvidia-smi, AMD from the display adapters' memory size; None when it cannot be read."""
    backend = str((cfg or {}).get("backend") or "cuda").lower()
    try:
        from strata_control import engine_component, qwen4_family
        if backend == "hip":
            adapters = engine_component.windows_display_adapters()
            devices = {c.get("device") for c in engine_component.windows_amd_cards(adapters)}
            sizes = [float(a.get("vram_gb") or 0.0) for a in adapters if a.get("device") in devices]
            return max(sizes) if sizes and max(sizes) > 0 else None
        gpus = (cfg or {}).get("gpu")
        device = gpus[0] if isinstance(gpus, list) and gpus else (gpus if isinstance(gpus, int) and not isinstance(gpus, bool) else None)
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


def ram_keep_for(cfg: dict, args: list, *, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None) -> int:
    """The GiB of RAM this start asks the engine to keep free: the person's own STRATA_RAM_KEEP_GIB (the run config's env, then the environment: a number above 0, or 0 for none), else the Windows rule
    (qwen4_family.ram_keep_gib of the PC's RAM); 0 when the person sized the RAM by hand (a RAM mode in the arguments), off the Windows GGUF start, or when the RAM cannot be read."""
    if not memory_guard_on(cfg, windows=windows, discrete=discrete):
        return 0
    from strata_control import qwen4_family
    if any(f in [str(a) for a in args or []] for f in qwen4_family.RAM_OWN_FLAGS):
        return 0
    own = (cfg.get("env") or {}).get(qwen4_family.RAM_KEEP_ENV, os.environ.get(qwen4_family.RAM_KEEP_ENV))
    if own is not None and str(own).strip() != "":
        try:
            return max(0, int(float(own)))
        except ValueError:
            return 0
    if ram_gib is None:
        from strata_control import conversation_cache_size
        ram_gib = conversation_cache_size.host_ram_mib()[0] / 1024.0
    return qwen4_family.ram_keep_gib(ram_gib)


def with_ram_keep_env(cfg: dict, args: list, env: dict, *, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None, announce: bool = True) -> dict:
    """`env` with STRATA_RAM_KEEP_GIB for a Windows start of the GGUF build that has none (the engine loads its pinned expert arena only if that much RAM stays free after it, else it keeps the hottest
    experts in RAM and reads the rest from the drive: slower, never a failed start).  A value already in `env` (the person's, or the app's) is left as it is."""
    from strata_control import qwen4_family
    if qwen4_family.RAM_KEEP_ENV in env:
        return env
    keep = ram_keep_for(cfg, args, ram_gib=ram_gib, windows=windows, discrete=discrete)
    if keep <= 0:
        return env
    if announce:
        print(f"[strata] Qwen4-35B-A3B: {RAM_KEPT_NOTE.format(gib=keep)}", flush=True)
    env[qwen4_family.RAM_KEEP_ENV] = str(keep)
    return env


def with_exact_default_env(cfg: dict, env: dict, *, archs=None, announce: bool = True) -> dict:
    """env with the EXACT switches of the card for a .strata build (Compact / Balanced / Ultra on strata-q4-lite, HIP, engine >= 0.1.76): STRATA_HALO_Q4=1 + STRATA_HALO_Q4_EXACT=1 on a matched Strix Halo,
    STRATA_RDNA23=1 + STRATA_RDNA23_EXACT=1 on a gfx1100 (qwen4_family.exact_default_env).  Called after the config's own env entries went into env: a name of either pair in env, from the person's shell or the
    config (STRATA_HALO_Q4=0 included), leaves the pair alone.  Nothing for the GGUF build, another backend or another card."""
    if not is_strata_build(cfg):
        return env
    from strata_control import qwen4_family
    add = qwen4_family.exact_default_env(cfg.get("backend"), env=env, archs=archs)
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


SLOT_KV_ENV = "STRATA_SLOT_KV_ELASTIC"
SLOT_KV_ENV_NAMES = (SLOT_KV_ENV, "STRATA_SHARED_KV_POOL")


def with_batch_slot_env(cfg: dict, args: list, env: dict, *, announce: bool = True) -> dict:
    """env for a main-route Qwen4 start (a `.strata` tier converted for the main `strata` engine, NVIDIA) with several requests at once: STRATA_SLOT_KV_ELASTIC=1, so each batch slot maps K/V only for the cells its
    chat reaches (the engine otherwise reserves the whole --max-context for every slot: 1.55 GiB a slot at 128K, which at 3 or 4 slots takes the experts' room on a 24 GB card and decode falls 4x; ONE-ENG/PAR 2026-12-14,
    docs/QWEN4_35B.md).  Called with the config's own env already in `env`: a name of the engine's slot-K/V switches there (from the person's shell or the config, =0 too) leaves it alone.  Nothing for one request,
    for strata-q4-lite (its slots grow on demand already), the GGUF build, a Mac or another backend."""
    from strata_control import qwen4_family
    if not is_qwen4(cfg) or str(cfg.get("backend") or "cuda").lower() != "cuda" or not qwen4_family.is_main_converted_config(cfg, args):
        return env
    asked = _requested_parallel([str(a) for a in args], cfg)
    if not asked or asked < 2 or any(name in env for name in SLOT_KV_ENV_NAMES):
        return env
    env[SLOT_KV_ENV] = "1"
    if announce:
        print(f"[strata] Qwen4-35B-A3B: {asked} requests at once: each request slot keeps K/V only for the cells its chat uses ({SLOT_KV_ENV}=1; =0 in the config's env turns it off)", flush=True)
    return env


DENSE_ARENA_ENV = "STRATA_NATIVE_DENSE_ARENA"


def with_dense_arena_env(cfg: dict, args: list, env: dict) -> dict:
    """env for a main-route Qwen4 start on NVIDIA: STRATA_NATIVE_DENSE_ARENA=1, so the converted dense projections sit in one VRAM slab instead of one
    allocation each (492 matrices; the driver's 2 MiB granule cost 574 MiB on the 12 GB RTX 3060: 1771 MiB of weights took 2364).  The slab gives the expert
    cache that room: 5763 -> 6274 slots (6.67 -> 7.23 GiB) on v3 Compact, decode even (67.9 / 71.1 / 69.3 vs 65.8 / 72.4 / 68.5 tok/s at d0 / 4K / 16K),
    the same weights byte for byte (ONE-ENG 2026-12-14).  A name of the person's (the shell or the config, =0 too) is kept.  Nothing for strata-q4-lite,
    the GGUF build, a Mac or another backend."""
    from strata_control import qwen4_family
    if not is_qwen4(cfg) or str(cfg.get("backend") or "cuda").lower() != "cuda" or not qwen4_family.is_main_converted_config(cfg, args):
        return env
    if DENSE_ARENA_ENV not in env:
        env[DENSE_ARENA_ENV] = "1"
    return env


EXACT_DEFAULT_NOTE ="this card runs the engine's EXACT form by default ({names}); set STRATA_HALO_Q4=0 or STRATA_RDNA23=0 in the config's env (or the environment) to turn it off"


def ram_floor_args(cfg: dict, args: list, *, takes_flag=None, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None) -> list:
    """`--conversation-cache-min-free-mib N` (N = the RAM kept free, in MiB) for the same start, so the parked conversations never eat into the RAM the system keeps: the engine's own floor is 2560 MiB.
    Only when the start sets none, and `takes_flag(flag)` (the engine program has the option) does not say no."""
    from strata_control import qwen4_family
    flag = qwen4_family.RAM_KEEP_FLOOR_FLAG
    if flag in [str(a) for a in args or []]:
        return args
    keep = ram_keep_for(cfg, args, ram_gib=ram_gib, windows=windows, discrete=discrete)
    if keep <= 0 or keep * 1024 <= 2560:
        return args
    if takes_flag is not None and takes_flag(flag) is False:
        return args
    return [*args, flag, str(keep * 1024)]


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


def _is_windows() -> bool:
    return os.name == "nt"


def is_strata_q4_exe(exe) -> bool:
    """The program is the standalone `strata-q4-lite` (the .strata builds' engine), not the Strata engine program that runs the GGUF build."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower().startswith("strata-q4-lite")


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
    if _unconverted_tier(cfg):              # the config still starts strata-q4-lite on the .strata file: STRATA_QWEN4_ON_MAIN=1 in the environment does not
        return True                         # change the program it names, and the main engine's flags would end that start with exit 2 (it has not been converted)
    par = _requested_parallel([str(a) for a in (cfg.get("args") or [])], cfg) or 1
    return qwen4_family.uses_standalone_host(build, cfg.get("backend"), parallel=par, **_route(qwen4_family.saved_route_env(cfg)))


def _unconverted_tier(cfg: dict) -> bool:
    """The run config's model file is the `.strata` tier itself: a start that was never converted for the main `strata` engine (a converted one names
    `<Tier>.gguf` with `--pack`, qwen4_family.is_main_converted_config), so its program is strata-q4-lite whatever the exe reference spells."""
    from strata_control import qwen4_family
    if qwen4_family.is_main_converted_config(cfg):
        return False
    model = str(qwen4_family.model_arg([str(a) for a in (cfg.get("args") or [])]) or "")
    return model.lower().endswith(".strata")


#: strata-q4-lite runs on exactly one card (engine/src/q4lite/q4_main.cpp: --gpu / --device is one number).  Said once at a start that selects more.
ONE_CARD_NOTE = ("Qwen4-35B-A3B {build}: its engine (strata-q4-lite) runs on one graphics card, so {n} cards are selected but only one is used{why}. "
                 "The main strata engine can spread this model over every card (a layer split): {how}")
ONE_CARD_HOW_OFF = "STRATA_QWEN4_ON_MAIN is set to off here, so it stays on one card."


def selected_cards(cfg: dict | None) -> list[int]:
    """The cards the run config selects (Main last, Off cards left out: serve.server_parts.engines.gpu_list); [] when it cannot be read."""
    try:
        from serve.server_parts import engines
        return list(engines.gpu_list(cfg or {}))
    except Exception:                                       # noqa: BLE001 - a config whose cards cannot be read selects none
        return []


def _on_main_refused(cfg: dict, env: dict | None) -> bool:
    """STRATA_QWEN4_ON_MAIN set to 0 / false / off / no, in the run config's env or the environment: the person keeps strata-q4-lite."""
    from strata_control import qwen4_family
    for src in ((cfg.get("env") or {}), (os.environ if env is None else env)):
        raw = src.get(qwen4_family.QWEN4_ON_MAIN_ENV)
        if raw is not None and str(raw).strip() != "":
            return str(raw).strip().lower() in ("0", "false", "off", "no")
    return False


def two_card_route(cfg: dict | None, env: dict | None = None) -> tuple[str, str] | None:
    """What a start of a `.strata` tier on strata-q4-lite does with two or more selected cards:
    None (not such a start, or one card), ("convert", "") when it can move to the main `strata` engine and its layer split,
    or ("one-card", why) when it stays on one card (why: "" or a short reason for the note)."""
    if not isinstance(cfg, dict) or not is_qwen4(cfg):
        return None
    from strata_control import qwen4_family
    if qwen4_family.is_main_converted_config(cfg) or not _unconverted_tier(cfg) or qwen4_family.build_of_config(cfg) not in qwen4_family.BUILDS:
        return None
    if len(selected_cards(cfg)) < 2:
        return None
    if str(cfg.get("backend") or "cuda").strip().lower() not in qwen4_family.MAIN_BACKENDS:
        return ("one-card", " (the main engine does not run this build on this backend)")
    if _on_main_refused(cfg, env):
        return ("one-card", "off")
    par = _requested_parallel([str(a) for a in (cfg.get("args") or [])], cfg) or 1
    if par > 1:
        return ("one-card", f" (the main engine takes this model with one request at a time, and {par} are set)")
    return ("convert", "")


def one_card_note(cfg: dict, why: str = "") -> str:
    """The line for a `.strata` start that keeps one card of several."""
    from strata_control import qwen4_family
    build = qwen4_family.build_of_config(cfg) or "build"
    if why == "off":
        how = ONE_CARD_HOW_OFF
    elif why:
        how = "when that changes, the next `strata launch` prepares it by itself."
    else:
        how = "start it with `strata launch`, which prepares that by itself when two or more cards are selected."
    return ONE_CARD_NOTE.format(build=build, n=len(selected_cards(cfg)), why="" if why == "off" else why, how=how)


def strata_engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a `strata-q4-lite --serve` start: the config's (setup wrote --model, --ple-gguf, --max-ctx), the options the person set by hand over them, `--pool-workers` dropped, only the flags the engine
    takes (qwen4_family.STRATA_SERVE_FLAGS), and the ones it accepts and ignores left out.  Any other flag would end the start with exit 2, so it is dropped with one line, never passed."""
    from strata_control import qwen4_family, user_args
    cfg = sycl_drafter_cfg(cfg, announce, exe)                                   # Intel Arc: no drafter where the rules of qwen4_fit say plain (every other backend: cfg itself)
    cfg = auto_plain_cfg(cfg, announce)                                           # NVIDIA / AMD: Drafting Auto is the plan's rule at every start (a tier that spills: plain)
    args = [str(a) for a in cfg.get("args") or []]
    mine = user_args.capture(cfg)
    if mine:
        args = [str(a) for a in user_args.merge(args, mine)]
    if announce:
        for path in qwen4_family.required_files_missing(args):          # what the model cannot start without: said plainly (the engine would only say "cannot open")
            print(f"[strata] Qwen4-35B-A3B: {MISSING_REQUIRED_NOTE.format(Path(path).name)}", flush=True)
    out, dropped, i = [], [], 0
    build = qwen4_family.build_of_model_name(cfg.get("model_name")) or qwen4_family.build_of_file(qwen4_family.model_arg(args)) or qwen4_family.DEFAULT_BUILD
    renv = qwen4_family.saved_route_env(cfg, args)                         # this start's own route (strata-q4-lite), never the default rule of a fresh install
    wants_pictures = "--vision" in args
    pictures_ok = bool(wants_pictures and qwen4_family.vision_ready(build, cfg.get("backend"), **_route(renv)) and engine_reads_pictures(exe, cfg))
    if wants_pictures and not pictures_ok and announce:
        print(f"[strata] {NO_IMAGES_NOTE}", flush=True)                 # the model loads and answers text: one line, never a refused start
    df2_cap = engine_reads_dflash2(exe, cfg) if str(cfg.get("backend") or "cuda").lower() in ("cuda", "sycl") else False
    known = {k: v for k, v in qwen4_family.STRATA_SERVE_FLAGS.items()
             if k not in qwen4_family.STRATA_SERVE_GATED
             or (k in qwen4_family.PARALLEL_FLAGS and qwen4_family.parallel_offered(build, cfg.get("backend"), **_route(renv)))
             or (k == "--ram-reserve-mib" and qwen4_family.ram_reserve_flag_ready())
             or (k == qwen4_family.VISION_RESERVE_FLAG and pictures_ok and str(cfg.get("backend") or "cuda").lower() == "cuda" and qwen4_family.engine_has("vision"))      # the person's own value; CUDA only (a Mac never gets it)
             or (k == qwen4_family.STRATA_KV_FLAG and qwen4_family.strata_kv_flag_ready() and qwen4_family.kv_flag_wanted(cfg.get("backend")))      # --kv only when the host takes it and this is not a Mac (Metal ignores it)
             or (k in qwen4_family.STRATA_VISION_FLAGS and pictures_ok)
             or (k in qwen4_family.STRATA_DFLASH2_FLAGS and df2_cap is True)}      # --vision FILE only when the table says so AND the engine says vision=1 to `--features` (an older engine exits 2: no pictures, never a failed start)
    if str(cfg.get("backend") or "").lower() == "sycl":                  # Intel Arc: the .strata port takes none of the flags it lacks (qwen4_family.INTEL_TIER_WITHHELD_FLAGS)
        known = {k: v for k, v in known.items() if k not in qwen4_family.INTEL_TIER_WITHHELD_FLAGS}
    while i < len(args):
        a = args[i]
        if a in known:
            out.append(a)
            if known[a] and i + 1 < len(args):
                value = args[i + 1]
                if a == qwen4_family.STRATA_KV_FLAG and not qwen4_family.kv_ready(build, value):       # a K/V word the host does not take yet: the build's default, said once
                    default = qwen4_family.kv_default(build)
                    if announce:
                        print(f"[strata] Qwen4-35B-A3B: --kv {value} is not a K/V format of this engine yet, so {default} is used", flush=True)
                    value = default
                out.append(value)
                i += 1
        elif a.startswith("--"):
            if a not in qwen4_family.STRATA_SERVE_IGNORED and not (a == qwen4_family.STRATA_KV_FLAG and not qwen4_family.kv_flag_wanted(cfg.get("backend"))):      # (a stale --kv on a Mac goes quietly)
                dropped.append(a)
            if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                i += 1
        else:
            out.append(a)                                       # a stray value stays where it was
        i += 1
    if dropped and announce:
        print(f"[strata] Qwen4-35B-A3B: the engine does not take {', '.join(sorted(set(dropped)))}, so they are left out of its start", flush=True)
    route = two_card_route(cfg) if announce else None
    if route is not None:                                               # several cards selected, one used: never silent (#8565)
        print(f"[strata] {one_card_note(cfg, route[1])}", flush=True)
    build = qwen4_family.build_of_config(cfg, out)                      # #8403: a config copied to another model_name runs the same file, so the file says the build
    if not qwen4_family.loop_ready(build, cfg.get("backend"), **_route(renv)):
        if announce and (cfg.get(qwen4_family.LOOP_CONFIG_KEY) or any(f in out for f in qwen4_family.ALL_LOOP_FLAGS)):        # never silent: the person asked for Loop and does not get it
            print(f"[strata] Qwen4-35B-A3B: {LOOP_OFF_NOTE if build is None else qwen4_family.loop_coming_note(build, cfg.get('backend'))}", flush=True)
        out = _without(out, qwen4_family.ALL_LOOP_FLAGS)                # Loop is "coming" for this build and card: the flags never reach the engine
    else:
        loop = cfg.get(qwen4_family.LOOP_CONFIG_KEY)                    # Loop ready here: the config's key (setup, `strata launch --loop on`) becomes the engine's two flags, once
        if loop and Path(str(loop)).is_file() and qwen4_family.ENGINE_FILE_FLAGS["loop"] not in out:
            out = _without(out, qwen4_family.ALL_LOOP_FLAGS) + qwen4_family.loop_engine_args(loop, build, cfg.get("backend"), **_route(renv))
            if announce:
                print(f"[strata] Qwen4-35B-A3B: {qwen4_family.LOOP_WORDS}", flush=True)
    loop_file = cfg.get(qwen4_family.LOOP_CONFIG_KEY)
    loop_on = qwen4_family.loop_drops_mtp(build, cfg.get("backend"), loop_file and Path(str(loop_file)).is_file() and loop_file)
    want_df2 = str(cfg.get("drafting") or "").strip().lower() == "dflash2" and not draft_layer_off(cfg)
    df2_on = False
    if want_df2:
        from strata_control import drafting
        out = _without(out, ("--mtp",))
        if loop_on:
            out = _without(out, (*qwen4_family.STRATA_DFLASH2_FLAGS, "--spec", "--spec-long-ctx"))
            if announce:
                drafting.remember_note(drafting.NOT_HERE)
                print(f"[strata] Qwen4-35B-A3B: {qwen4_family.LOOP_MTP_NOTE}", flush=True)
        elif df2_cap is False:
            out = _without(out, qwen4_family.STRATA_DFLASH2_FLAGS)
            have_mtp = bool(cfg.get(qwen4_family.MTP_CONFIG_KEY) and Path(str(cfg.get(qwen4_family.MTP_CONFIG_KEY))).is_file())
            be_low = str(cfg.get("backend") or "cuda").lower()
            why = drafting.NOT_THIS_CARD if be_low not in ("cuda", "sycl") else drafting.NOT_SERVED
            if announce:
                drafting.remember_note(why)
                print(f"[strata] {drafting.line('mtp' if have_mtp else 'off', why)}", flush=True)
        else:
            backend, archs = drafting.hardware_for(cfg.get("backend"))
            dev_arg = out[out.index("--device") + 1] if "--device" in out[:-1] else None
            vram_gib = qwen4_family.card_vram_gib(dev_arg) if backend == "cuda" else None
            vram_mib = vram_gib * 1024.0 if vram_gib else None
            explicit_par = _requested_parallel(out, cfg)
            resolved_exe = _resolve_exe_path(exe, cfg)
            shaped = {**cfg, "args": out, **({"user_args": mine} if mine else {})}
            decision = drafting.apply(
                shaped,
                data_dir=drafting.data_dir_of(out) or drafting.default_data_dir(),
                backend=backend,
                archs=archs,
                vram_mib=vram_mib,
                slots=explicit_par if isinstance(explicit_par, int) and explicit_par > 1 else 0,
                engine=resolved_exe,
            )
            out = shaped["args"]
            df2_on = decision.drafter == "dflash2"
            if announce:
                drafting.remember_note(decision.note)
                if decision.note:
                    print(f"[strata] {drafting.line(decision.drafter, decision.note)}", flush=True)
                elif decision.flags:
                    conf_s = out[out.index("--draft-conf") + 1] if "--draft-conf" in out[:-1] else "-"
                    print(f"[strata] drafting: DFlash2 alone ({' '.join(decision.flags[:2])}, --draft-conf {conf_s})", flush=True)
                if decision.vocab:
                    print(f"[strata] drafting: {decision.vocab}", flush=True)
    if df2_on:
        pass
    elif loop_on and ("--mtp" in out or cfg.get(qwen4_family.MTP_CONFIG_KEY)):      # Loop on: the standalone host turns the draft layer off itself, so the start does not send both
        out = _without(out, ("--mtp", "--spec", "--spec-long-ctx"))
        if announce and not want_df2:
            print(f"[strata] Qwen4-35B-A3B: {qwen4_family.LOOP_MTP_NOTE}", flush=True)
    elif not qwen4_family.mtp_ready(build or qwen4_family.DEFAULT_BUILD, cfg.get("backend"), **_route(renv)):
        out = _without(out, ("--mtp", "--spec", "--spec-long-ctx"))                        # an engine that does not take the draft layer: the flags never reach it (exit 2)
    elif not loop_on:
        mtp = cfg.get(qwen4_family.MTP_CONFIG_KEY)                      # setup / the launcher keep the sidecar in the config key (not in "args": Control would read --mtp <folder> as Flash-Next's draft layer)
        if mtp and "--mtp" not in out and str(cfg.get(qwen4_family.MTP_MODE_KEY) or "auto").lower() != "off":
            if Path(str(mtp)).is_file():                                # the engine takes `--mtp <MTP.strata> --spec 2`; no --embed-host workaround (Q4-CORE #56)
                out += qwen4_family.mtp_engine_args(mtp, cfg.get(qwen4_family.MTP_MODE_KEY) or "auto")
            elif announce:
                print(f"[strata] Qwen4-35B-A3B: the draft layer file {mtp} is not there, so the model starts without it", flush=True)
    if draft_layer_off(cfg):                                            # the draft layer is OFF: authoritative over the sidecar key and any --mtp / --spec an earlier On left in the arguments
        out = _without(out, ("--mtp", "--spec", "--spec-long-ctx", "--spec-min-p", "--batch-mtp", *qwen4_family.STRATA_DFLASH2_FLAGS))
    if not cfg.get(qwen4_family.LOOP_CONFIG_KEY):                       # Loop is OFF (no key): no Loop flag of either spelling reaches the engine
        out = _without(out, qwen4_family.ALL_LOOP_FLAGS)
    if qwen4_family.VRAM_RESERVE_FLAG not in out:                       # a Windows display card (WDDM): 1536 MB kept free, not the engine's 640 (the display driver pages otherwise); a value of the person's stays
        device = out[out.index("--device") + 1] if "--device" in out[:-1] else None
        out += qwen4_family.vram_reserve_args(cfg.get("backend"), device)
    return _with_parallel(_with_vision_reserve(_with_windows_ram_reserve(out, cfg, build, announce=announce), cfg, build, announce=announce), cfg, build, announce=announce)


def _with_windows_ram_reserve(out: list, cfg: dict, build=None, *, ram_gib: float | None = None, windows: bool | None = None, discrete: bool | None = None, announce: bool = True) -> list:
    """#8413, the .strata builds: `--ram-reserve-mib N` (the app's "Leave room for my work" rule, a fifth of the RAM) on a Windows PC with a discrete card, for an engine that takes the flag (0.1.75 and newer;
    its own default is 2 GiB, so the pinned expert RAM may fill all of a 31 GB PC but 2 GiB).  A reserve or RAM budget of the person's stays; nothing on Linux, a Mac, a shared pool."""
    from strata_control import qwen4_family
    if not isinstance(cfg, dict) or _guard_off(cfg) or not is_strata_build(cfg) or str(cfg.get("backend") or "cuda").lower() not in ("cuda", "hip"):
        return out
    if "--ram-reserve-mib" in out or "--ram-budget-mib" in out or not qwen4_family.ram_reserve_flag_ready():
        return out
    if not (_is_windows() if windows is None else windows) or not (windows_discrete_card(cfg) if discrete is None else discrete):
        return out
    if ram_gib is None:
        from strata_control import conversation_cache_size
        ram_gib = conversation_cache_size.host_ram_mib()[0] / 1024.0
    flags = qwen4_family.ram_reserve_args(build, cfg.get("backend"), qwen4_family.qwen4_ram_reserve_mib("work", ram_gib), **_route(qwen4_family.saved_route_env(cfg)))
    if not flags:
        return out
    if announce:
        print(f"[strata] Qwen4-35B-A3B: Windows: {int(flags[1]) // 1024} GiB of RAM are kept free for the system and your programs (`--ram-reserve-mib N` in this model's options sets a number)", flush=True)
    return [*out, *flags]


def _with_vision_reserve(out: list, cfg: dict, build, *, announce: bool = True) -> list:
    """`--vision-reserve-mib 0` where qwen4_fit.VISION_RESERVE_ZERO_BUILDS says so: pictures are in the start (`--vision`), the engine takes the flag (ENGINE_FEATURE_MIN["vision"]), the card is a discrete NVIDIA one
    (not GB10 and the like) that holds less than the build with the picture reader.  Nothing else changes; the person's own `--vision-reserve-mib` and `--vision-device cpu` stay as they are.  Not on a Mac or AMD."""
    from strata_control import qwen4_family, qwen4_fit
    backend = str(cfg.get("backend") or "cuda").lower()
    if backend != "cuda" or "--vision" not in out or qwen4_family.VISION_RESERVE_FLAG in out or not qwen4_family.engine_has("vision"):
        return out
    if "--vision-device" in out[:-1] and out[out.index("--vision-device") + 1] == "cpu":
        return out
    device = out[out.index("--device") + 1] if "--device" in out[:-1] else None
    if qwen4_family.card_is_unified(device):
        return out
    try:
        ctx = int(out[out.index("--max-ctx") + 1]) if "--max-ctx" in out[:-1] else None
    except (TypeError, ValueError):
        ctx = None
    kv = out[out.index("--kv") + 1] if "--kv" in out[:-1] else None
    vram = qwen4_family.card_vram_gib(device)
    if qwen4_fit.vision_reserve_zero_why(build, vram, backend, ctx, kv or "fp16", "--mtp" in out) is None:
        return out
    if announce:
        print("[strata] Qwen4-35B-A3B: this card cannot hold the model and the picture reader together, so nothing is kept free for the reader (--vision-reserve-mib 0): it goes to the card at the first picture if it fits, else the CPU reads it", flush=True)
    return out + [qwen4_family.VISION_RESERVE_FLAG, "0"]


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


def _with_parallel(out: list, cfg: dict, build, *, announce: bool = True) -> list[str]:
    """`--parallel N` once, where the engine takes it: not before Q4-CORE's batching is ready (the flags go, quietly), and never with the Loop on (one request at a time: said once)."""
    from strata_control import qwen4_family
    asked = _requested_parallel(out, cfg)
    out = _without(out, qwen4_family.PARALLEL_FLAGS)
    if not qwen4_family.parallel_offered(build, cfg.get("backend"), **_route(qwen4_family.saved_route_env(cfg))):
        return out
    loop_on = qwen4_family.ENGINE_FILE_FLAGS["loop"] in out
    if loop_on:
        if announce and (asked or 0) > 1:
            print(f"[strata] Qwen4-35B-A3B: {qwen4_family.LOOP_ONE_REQUEST_NOTE}", flush=True)
        return out
    device = out[out.index("--device") + 1] if "--device" in out[:-1] else None
    ctx = out[out.index("--max-ctx") + 1] if "--max-ctx" in out[:-1] else None
    try:
        ctx = int(ctx)
    except (TypeError, ValueError):
        ctx = None
    vram = qwen4_family.card_vram_gib(device) if cfg.get("backend") in (None, "cuda") else None
    df2_active = any(out[i] == "--draft" and i + 1 < len(out) and out[i + 1] == "dflash2" for i in range(len(out)))
    if asked is None:                                                    # nobody chose: the measured rule for this card and context (1 on a card it cannot read, and on AMD: not measured)
        if df2_active:
            asked = 1
        else:
            asked = qwen4_family.parallel_for(build, vram, ctx, False, backend=cfg.get("backend"))
            if announce and asked > 1:
                print(f"[strata] Qwen4-35B-A3B: {asked} requests at once (what this card holds at {int(ctx or qwen4_family.qwen4_fit.DEFAULT_CONTEXT) // 1024}K context; Concurrent requests changes it)", flush=True)
    elif announce:
        note = qwen4_family.parallel_note(build, asked, vram, ctx)
        if note:
            print(f"[strata] Qwen4-35B-A3B: {note}", flush=True)
    return out + qwen4_family.parallel_args(asked, build, cfg.get("backend"))


def loop_direct_default(cfg: dict | None) -> bool:
    """Does a Qwen4 start (a .strata build, the GGUF build) run requests with thinking off on the stock single pass?  Yes while its Loop is on (a Loop ready for the build and card, and the file in the config): the Loop file bypasses
    the loop when Effort is Off, so the server sends loop_passes=1 for those requests (serve/server.py loop_direct_t1; no engine takes --loop-direct-t1 itself)."""
    from strata_control import qwen4_family
    if not isinstance(cfg, dict) or not is_qwen4(cfg):
        return False
    loop = cfg.get(qwen4_family.LOOP_CONFIG_KEY)
    main_env = qwen4_family.saved_route_env(cfg)
    return bool(loop) and qwen4_family.loop_ready(qwen4_family.build_of_config(cfg), cfg.get("backend"), env=main_env)


REFUSED = {"logprobs": "logprobs: not supported by the Qwen4-35B-A3B engine yet", "logit_bias": "logit_bias: not supported by the Qwen4-35B-A3B engine yet"}


def refuse(engine, req: dict) -> None:
    """A request for something the strata-q4-lite engine cannot do is a 400 with the reason, never a silent difference in the answer (min_p and the penalties are fine: it takes them)."""
    if getattr(engine, "q4s_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if isinstance(req, dict) and req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def engine_serves(cfg: dict, exe: str | None = None) -> bool:
    """THE readiness probe of the engine's server mode (`--serve`).  The GGUF build runs on the qwen4exp engine, which serves: True.  A .strata build runs on the standalone strata-q4-lite engine, which
    has no `--serve` yet: False, unless the table says it has (qwen4_family.STRATA_BUILD_FLAG_READY["serve"]) or the engine's own `--info` line says `serve=1`.  Never raises."""
    from strata_control import qwen4_family
    build = qwen4_family.build_of_model_name((cfg or {}).get("model_name"))
    if build is None:                                       # an unknown model (a custom file): the generic start decides
        return True
    if qwen4_family.is_gguf_build(build) or qwen4_family.is_main_converted_config(cfg) or not qwen4_family.uses_standalone_host(build, (cfg or {}).get("backend"), **_route(qwen4_family.saved_route_env(cfg))):         # the GGUF build, Mac tiers, and CUDA/HIP/SYCL main-route tiers run on `strata`, which serves
        return True
    if qwen4_family.strata_serve_ready():
        return True
    try:
        info = probe(exe, list((cfg or {}).get("args") or []), cfg)
    except Exception:                                       # noqa: BLE001
        info = None
    return str((info or {}).get("serve") or "") == "1"


def serve_blocked(cfg: dict, exe: str | None = None) -> str | None:
    """The one plain sentence when this config cannot be started yet (a .strata build while the engine has no server mode), else None."""
    from strata_control import qwen4_family
    return None if engine_serves(cfg, exe) else qwen4_family.STRATA_SERVE_NOTE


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
