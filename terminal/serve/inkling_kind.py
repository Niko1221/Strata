"""The Inkling-2-Mini engine as serve sees it: its own shape engine program (`strata-inkling`, component `strata-inkling`),
with native DSpark speculative drafting, on-demand in-process Vision, `--gpus 2` dual-GPU EP, and `1..64` continuous-batching parallelism (`--parallel`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ARCH = "inkling2_loop"
EXE_PREFIX = "strata-inkling"
REFERENCE = "component:strata-inkling"
END_TEXTS = ("<|content_model_end_sampling|>", "<|endoftext|>")
IMAGE_PAD_TOKEN = "<|unused_200054|>"
REFUSED = {
    "logprobs": "logprobs: not supported by the Inkling-2-Mini engine",
    "logit_bias": "logit_bias: not supported by the Inkling-2-Mini engine",
}


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_inkling(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_inkling_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


NO_DRAFTER_NOTE = "Inkling-2-Mini: this engine has no drafter it can use here, so it starts without one"
NO_SIDECAR_NOTE = ("Inkling-2-Mini: no dflash2.safetensors beside the model, so it starts without a drafter (DFlash 2 is the one drafter; "
                   "Strata's setup and update download the file beside a model they installed)")
NO_IMAGES_NOTE = "Inkling-2-Mini: this engine does not read images yet, so it starts without the image reader"
NO_IMAGES_REPLY = "this Inkling-2-Mini engine does not read images yet; update Strata or attach the Vision shard"
_PROBES: dict = {}


def wants_drafter(cfg: dict) -> bool:
    from strata_control import inkling_family
    raw = cfg.get("drafting")
    if raw is False:
        return False
    choice = str(raw if raw not in (None, "") else inkling_family.default_drafting(cfg.get("backend"))).strip().lower()
    if choice == "auto":
        # measured at the first start of this placement (strata_control/inkling_probe.py); no valid probe yet = off, and needs_drafting_probe() says so
        from strata_control import inkling_probe
        return inkling_probe.decision_of(cfg) == "on"
    return choice not in ("off", "none", "false", "0")


def model_of(cfg_or_args) -> str | None:
    """The `--native` model path of a run config (or of an args list)."""
    args = [str(a) for a in ((cfg_or_args.get("args") if isinstance(cfg_or_args, dict) else cfg_or_args) or ())]
    return next((args[i + 1] for i, a in enumerate(args) if a in ("--native", "--model") and i + 1 < len(args)), None)


def needs_drafting_probe(cfg: dict) -> bool:
    """True when this run config wants the measured drafting choice ("drafting": "auto", or nothing chosen) and
    has no probe valid for its current placement: the launcher should run strata_control.inkling_probe.probe_run_config before the real start.
    Without the DFlash 2 file beside the model there is no drafter to measure: no probe, and the start is `--draft off`."""
    from strata_control import inkling_family, inkling_probe
    raw = cfg.get("drafting")
    choice = str(raw if raw not in (None, "") else inkling_family.default_drafting(cfg.get("backend"))).strip().lower()
    return (raw is not False and choice == "auto"
            and inkling_family.dflash2_sidecar(model_of(cfg)) is not None
            and inkling_probe.is_stale(cfg))


_NOTE = {"text": ""}   # the probe's sentence for the next engine start's /metrics (drafting_note), set by engine_args


def parse_info(text: str) -> dict:
    for line in str(text or "").splitlines():
        if line.startswith("arch="):
            return dict(p.split("=", 1) for p in line.split() if "=" in p)
    return {}


def probe(exe: str | None, args: list, cfg: dict | None = None, timeout: float = 120.0) -> dict | None:
    import subprocess
    model = next((args[i + 1] for i, a in enumerate(args) if a in ("--native", "--model") and i + 1 < len(args)), None)
    if not exe or not model or not Path(str(exe)).is_file():
        return None
    vision = next((args[i + 1] for i, a in enumerate(args) if a == "--vision" and i + 1 < len(args)), None)
    dspark = next((args[i + 1] for i, a in enumerate(args) if a == "--dspark" and i + 1 < len(args)), None)
    try:
        st = Path(str(exe)).stat()
        key = (str(exe), st.st_mtime_ns, st.st_size, str(model), str(vision or ""), str(dspark or ""))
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
    cmd = [str(exe), "--info", str(model)]
    if vision:
        cmd += ["--vision", str(vision)]
    if dspark:
        cmd += ["--dspark", str(dspark)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=timeout, env=env, cwd=str(Path(str(exe)).parent))
        info = parse_info(done.stdout) if done.returncode == 0 else None
    except subprocess.TimeoutExpired:
        print(f"[strata] Inkling-2-Mini: capability probe timed out after {int(timeout)}s; continuing with configured options", flush=True)
        info = None
    except (OSError, subprocess.SubprocessError):
        info = None
    # A slow or transiently unavailable model file is not evidence that the engine
    # lacks vision or drafting support. Keep successful capability probes only.
    if info:
        _PROBES[key] = info
        return info
    return None


def drafter_args(cfg: dict, info: dict | None = None) -> list[str]:
    """Drafting is DFlash 2 and nothing else (0.2.23): on only when dflash2.safetensors is beside the model (or STRATA_INK_DFLASH2 names it); without it, `--draft off`."""
    from strata_control import inkling_family
    if not wants_drafter(cfg) or inkling_family.dflash2_sidecar(model_of(cfg)) is None:
        return ["--draft", "off"]
    out = ["--draft", inkling_family.DEFAULT_DRAFTER]
    # an engine that lists spec_opts=1 takes the window shape: one linear chain (the block drafter) unless the run config says otherwise
    if (info or {}).get("spec_opts") == "1":
        beam = cfg.get("draft_beam", inkling_family.DRAFT_BEAM)
        if isinstance(beam, int) and not isinstance(beam, bool) and 1 <= beam <= 8:
            out += ["--draft-beam", str(beam)]
        if cfg.get("draft_adapt", inkling_family.DRAFT_ADAPT) is True:
            out += ["--draft-adapt"]
    return out


def veto_line(log_text: str | None) -> str:
    """The engine's own line when it leaves DFlash 2 out to keep the model on the card ("[ink-hip] DFlash 2 not loaded: it would move part of the model off the card (...):
    decode and prompt reading get slower than the drafter's gain. `--draft on` loads it anyway."), without its bracketed prefix; "" when the start log has none.  The last one wins."""
    found = ""
    for line in str(log_text or "").splitlines():
        at = line.find("DFlash 2 not loaded")
        if at >= 0:
            found = line[at:].strip()
    return found


def drafting_info(args: list, info: dict | None = None, log_text: str | None = None) -> dict[str, str]:
    """Metrics/status view of Inkling-2-Mini's drafter (`drafting`: `"dflash2"` | `"off"`). DFlash 2 is the one drafter; the engine's own INFO line still says `dspark` for "a drafter runs".
    `log_text`: what this engine start wrote to its log; the engine's own "DFlash 2 not loaded: ..." line (its residency rule, with the way to force it) becomes the note."""
    items = [str(a) for a in (args or ())]
    mode = None
    for i in range(len(items) - 1):
        if items[i] == "--draft":
            mode = items[i + 1].strip().lower()
    text, _NOTE["text"] = _NOTE["text"], ""
    if mode == "off":
        return {"drafting": "off", "drafting_note": text}
    left_out = veto_line(log_text)
    # #6741: the engine says what it started with (INFO ... drafting=dspark|off). It leaves DSpark off when the CUDA layers are split across
    # cards (and when it has no drafter or no room for it); the status used to repeat what was asked for and say "dspark" over an engine
    # that ran without it. An older engine that does not say falls back to the asked mode, as before.
    said = str((info or {}).get("drafting") or "").strip().lower()
    if said in ("dspark", "dflash2"):                                    # the engine says a drafter runs (its INFO line still spells that "dspark")
        return {"drafting": "dflash2", "drafting_note": text}
    if said == "off":
        asked = mode in ("dspark", "dflash2", "on") or (info or {}).get("drafter") in ("dspark", "dflash2")
        if left_out:                                                     # the engine said why itself (and how to force it): that sentence, as it wrote it
            return {"drafting": "off", "drafting_note": left_out}
        return {"drafting": "off", "drafting_note": _drafting_off_note(items, info) if asked else text}
    if mode in ("dspark", "dflash2", "on") or (info or {}).get("drafter") in ("dspark", "dflash2"):
        return {"drafting": "dflash2", "drafting_note": text}
    return {"drafting": "off", "drafting_note": left_out or text}


DRAFTING_SPLIT_NOTE = ("Drafting is off: the drafter does not run yet when the model's layers are split across several cards (CUDA). "
                       "On one card, with the rest of the experts in RAM, it does (--gpu N).")
DRAFTING_NO_DRAFTER_NOTE = "Drafting is off: no DFlash 2 drafter (dflash2.safetensors) was found next to the model."
DRAFTING_LEFT_OFF_NOTE = "Drafting is off: the engine started without the DFlash 2 drafter (see its log for why, often too little free graphics memory)."


def _drafting_off_note(items: list[str], info: dict | None) -> str:
    """Plain words for 'the drafter was asked for and the engine left it off' (#6741)."""
    if (info or {}).get("drafter") == "none":
        return DRAFTING_NO_DRAFTER_NOTE
    if "--layer-split" in items or str((info or {}).get("backend") or "").endswith("-ls"):
        return DRAFTING_SPLIT_NOTE
    return DRAFTING_LEFT_OFF_NOTE


def _local_gpu_ordinals(n_gpus: int, max_g: int) -> str:
    """Map Helper..Main visibility order (`CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`/`ZE_AFFINITY_MASK`)
    to Main-first local ordinals for `strata-inkling --gpus` (`gpu_ids[0]` is primary/Main)."""
    use = min(max_g, n_gpus)
    main = n_gpus - 1
    helpers = list(range(n_gpus - use, main))
    return ",".join(str(i) for i in [main, *helpers])


def _strip_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def fit_dspark(args: list, info: dict | None, announce: bool = True) -> tuple[list, dict | None]:
    """The drafter file this engine can read. An engine that does not list dspark_f32_widen=1 in its --info line cannot use the original
    mtp.safetensors (it drafts nothing the target accepts): the Unsloth Q8_0 file beside it is passed instead, and with none the run starts without a
    drafter. The file stays on disk, and a newer engine (the GUI engine picker) takes it again at the next start."""
    from strata_control import inkling_family
    if not info or "--dspark" not in args:
        return args, info
    i = args.index("--dspark")
    if i + 1 >= len(args):
        return args, info
    path = Path(str(args[i + 1]))
    if path.name.lower() != inkling_family.MTP_FILE or inkling_family.engine_reads_mtp(info):
        return args, info
    out = list(args)
    alt = path.with_name(inkling_family.DSPARK_GGUF_FILE)
    if alt.is_file():
        out[i + 1] = str(alt)
        if announce:
            print(f"[strata] this engine cannot read {inkling_family.MTP_FILE}; the drafter {alt.name} is used", flush=True)
        return out, info
    del out[i:i + 2]
    if announce:
        print(f"[strata] this engine cannot read {inkling_family.MTP_FILE} and there is no {alt.name} beside it: starting without the drafter", flush=True)
    return out, {**info, "drafter": "none"}


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Build start args for `strata-inkling`, preserving `--parallel 1..64`, `--max-context`, `--vision`,
    Main-first `--gpus` + `--layer-split`, and `--draft dflash2|off`."""
    from strata_control import inkling_family, user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    # #6497: honor a configured CPU thread limit (`--pool-workers N`) on Inkling by translating it to `--threads N`.
    if "--pool-workers" in args:
        pw_val = None
        out_args: list[str] = []
        i = 0
        while i < len(args):
            if args[i] == "--pool-workers":
                if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                    pw_val = str(args[i + 1])
                    i += 2
                else:
                    i += 1
            else:
                out_args.append(args[i])
                i += 1
        args = out_args
        if pw_val and pw_val.isdigit() and int(pw_val) > 0 and "--threads" not in args:
            args += ["--threads", pw_val]
    # Propagate top-level cfg["parallel"] (1..64) into `--parallel <N>` when not explicitly in args
    par = cfg.get("parallel")
    if isinstance(par, int) and 1 <= par <= inkling_family.MAX_PARALLEL and "--parallel" not in args:
        if par > 1:
            args += ["--parallel", str(par)]
    # Propagate 2..4 GPU selection (`cfg["gpu"]` or `gpu_roles`) into Main-first `--gpus` and `--layer-split` (#6592, #6631).
    # child_env() exposes GPUs in Helper..Main order, so local ordinal N-1 is Main and 0..N-2 are Helpers;
    # strata-inkling puts gpu_ids[0] as primary GPU, so pass Main first (`1,0`, `2,0,1`, `3,0,1,2`).
    from serve.server_parts.engines import gpu_list, layer_split_value
    n_gpus = len(gpu_list(cfg))
    is_cuda = cfg.get("backend") not in ("hip", "sycl", "metal", "cpu")
    mine_flags = {str(a) for a in (mine or ()) if str(a).startswith("--")}
    if n_gpus >= 2:
        max_g = 4 if is_cuda else 2
        local_spec = _local_gpu_ordinals(n_gpus, max_g)
        if "--gpus" not in args:
            args += ["--gpus", local_spec]
        elif "--gpus" not in mine_flags:
            at = args.index("--gpus")
            if at + 1 < len(args) and "," not in str(args[at + 1]):
                args[at + 1] = local_spec
        split = layer_split_value(cfg)
        # setup writes `--layer-split auto` into "args": a "layer_split" set later wins over it, the person's own flag stays
        if split != "auto" and "--layer-split" not in mine_flags and [b for a, b in zip(args, args[1:]) if a == "--layer-split"][-1:] == ["auto"]:
            args = _strip_flag(args, "--layer-split")
        if "--layer-split" not in args and "--ep-split" not in args:
            if split != "auto":
                # #6809: "layer_split" is the first layer of each later GPU, the engine wants the number of layers of every GPU (anything else = auto, without a word)
                layers = int((probe(exe, args, cfg) or {}).get("layers") or 0)
                starts = [0, *map(int, split.split(",")), layers]
                counts = [b - a for a, b in zip(starts, starts[1:])]
                if is_cuda and n_gpus <= max_g and counts[-1] > 0:
                    split = ",".join(map(str, counts))
                else:
                    if announce and not exe and is_cuda and n_gpus <= max_g:      # `strata serve --plan`: no engine to ask
                        print(f'[strata] "layer_split": {split} is turned into layers per card when the server starts (the engine gives the layer count then); here it is "auto"', flush=True)
                    elif announce:
                        print(f'[strata] "layer_split": {split} is not used: only the CUDA engine splits the layers, over 2 to 4 cards, and every number must be '
                              f"below the model's layer count ({layers or 'not known: the engine did not say'})", flush=True)
                    split = "auto"
            if is_cuda:
                args += ["--layer-split", split]
        # Drop single-GPU expert caps when running multi-GPU unless the user explicitly pinned them in user_args.
        if "--vram-experts-gb" not in mine_flags:
            args = _strip_flag(args, "--vram-experts-gb")
        if "--ram-experts-gb" not in mine_flags:
            args = _strip_flag(args, "--ram-experts-gb")
    # strata-inkling reads --ram-experts-gb 0 as "no RAM tier, GPU + SSD only", and treats --ssd-experts as "no RAM tier at all"
    # on both CUDA and HIP (#8852, #12692). Repair setup-written configs that combined --ram-experts-gb > 0 with --ssd-experts
    # (which forced all non-VRAM experts to stream from SSD even with plenty of RAM), drop setup-written --ram-experts-gb 0.00
    # without --ssd-experts, and on single-GPU NVIDIA .strata 1-slot non-SSD plans omit setup-written expert limits so the engine
    # fills VRAM itself and keeps the RTX 50 compact fast path (#6998, #6877, #10868, INK-02). Explicit user_args always win.
    def _flag_num(items: list[str], flag: str) -> float | None:
        if flag not in items:
            return None
        idx = items.index(flag)
        if idx + 1 >= len(items):
            return None
        try:
            return float(items[idx + 1])
        except ValueError:
            return None

    ram_cap = _flag_num(args, "--ram-experts-gb")
    if "--ssd-experts" in args and "--ssd-experts" not in mine_flags and ram_cap is not None and ram_cap > 0.05 and "--ram-experts-gb" not in mine_flags:
        args = _strip_flag(args, "--ssd-experts")
    if ram_cap is not None and ram_cap <= 0.0 and "--ram-experts-gb" not in mine_flags and "--ssd-experts" not in args:
        args = _strip_flag(args, "--ram-experts-gb")
        ram_cap = None
    eff_par = par if isinstance(par, int) and par >= 1 else 1
    if "--parallel" in args:
        p_num = _flag_num(args, "--parallel")
        if p_num is not None and p_num >= 1:
            eff_par = int(p_num)
    model_path = str(model_of(args) or "").lower()
    is_strata_pack = model_path.endswith(".strata")
    pure_ssd = "--ssd-experts" in args and (ram_cap is None or ram_cap <= 0.05)
    if is_cuda and n_gpus < 2 and is_strata_pack and eff_par <= 1 and not pure_ssd:
        if "--vram-experts-gb" not in mine_flags:
            args = _strip_flag(args, "--vram-experts-gb")
        if "--ram-experts-gb" not in mine_flags:
            args = _strip_flag(args, "--ram-experts-gb")
        if "--ssd-experts" not in mine_flags:
            args = _strip_flag(args, "--ssd-experts")
    wants_images = "--vision" in args
    want_draft = wants_drafter(cfg)
    need_draft = "--draft" not in args and want_draft
    info = probe(exe, args, cfg) if (exe and (wants_images or need_draft)) else None
    args, info = fit_dspark(args, info, announce)
    if "--draft" not in args and not want_draft:
        args += ["--draft", "off"]
    elif need_draft:
        add = drafter_args(cfg, info)
        args += add
        if add[:2] == ["--draft", "off"] and announce:
            print(f"[strata] {NO_SIDECAR_NOTE}", flush=True)
            _NOTE["text"] = NO_SIDECAR_NOTE
    if announce and isinstance(cfg.get("drafting_probe"), dict):          # why drafting is on or off here, for /metrics and `strata launch --status`
        from strata_control import inkling_family, inkling_probe
        text = inkling_probe.note(cfg)
        _NOTE["text"] = text
    if wants_images and info is not None and info.get("images") != "1":
        at = args.index("--vision")
        del args[at:at + 2]
        if announce:
            print(f"[strata] {NO_IMAGES_NOTE}", flush=True)
    args = fit_vision_reader(args, cfg, info, announce, exe=exe)
    args = slot_cache_args(args, cfg, exe, announce)
    args = conversation_cache_args(args, cfg, exe, announce)
    # #11095 / #11110: shape engines do not accept --prompt-cache-spread.
    args = [a for a in args if a != "--prompt-cache-spread"]
    return args


def conversation_cache_dir(args: list, environ=None) -> Path | None:
    """The folder of the conversation cache for the model in `args` (--native): <Strata state folder>/conversations/<model file name>.  One folder per model, because the engine
    removes the files of another model, engine build or K/V layout it finds in its folder (two packs would delete each other's conversations in a shared one)."""
    try:
        native = args[args.index("--native") + 1]
    except (ValueError, IndexError):
        return None
    name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in Path(str(native)).name)[:120].strip("._") or "model"
    from strata_control import paths
    return paths.state_base(environ) / "conversations" / name


def conversation_cache_args(args: list, cfg: dict, exe: str | None, announce: bool = True, environ=None) -> list:
    """0.2.25 item 1: `--conversation-cache-dir <state>/conversations/<model> --conversation-cache-gb N` for an Inkling engine that has the options, and only then.  On by default
    (inkling_family.CONVERSATION_CACHE_DEFAULT_ON, cap CONVERSATION_CACHE_GB); the run config's "conversation_cache_gb" changes the cap, 0 turns it off.  An option already in the
    arguments (the person's own) wins; an engine without the options (an older one refuses an option it does not know) is left alone."""
    from strata_control import inkling_family
    if "--conversation-cache-dir" in args or "--conversation-cache-gb" in args:
        return args
    if cfg.get("backend") in ("hip", "sycl", "metal", "cpu"):          # only the CUDA engine exports a conversation so far (the others print "cannot" and write nothing)
        return args
    gb = cfg.get("conversation_cache_gb")
    if gb is None:
        if not inkling_family.CONVERSATION_CACHE_DEFAULT_ON:
            return args
        gb = inkling_family.CONVERSATION_CACHE_GB
    if isinstance(gb, bool) or not isinstance(gb, (int, float)) or gb <= 0:
        return args
    try:
        with open(str(exe), "rb") as f:
            known = b"--conversation-cache-dir" in f.read()
    except (OSError, TypeError):
        known = False
    if not known:
        return args
    d = conversation_cache_dir(args, environ)
    if d is None:
        return args
    try:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        return args
    if announce:
        print(f"[strata] conversation cache on disk: up to {gb:g} GB in {d} (a chat continues after a restart; \"conversation_cache_gb\": 0 turns it off)", flush=True)
    return args + ["--conversation-cache-dir", str(d), "--conversation-cache-gb", f"{gb:g}"]


def slot_cache_args(args: list, cfg: dict, exe: str | None, announce: bool = True) -> list:
    """#7620: the run config's "slot_cache_mib" (host RAM for conversations the engine parks instead of overwriting, MiB; 0 / absent = off, the default) as
    `--slot-cache-mib N`, only for an engine that has the option (an older one refuses an option it does not know): the flag's name is looked for in the
    program, as effort_end_args does for --tail-role-token.  An option already in the arguments (the person's own) wins."""
    mib = cfg.get("slot_cache_mib")
    if isinstance(mib, bool) or not isinstance(mib, int) or mib <= 0 or "--slot-cache-mib" in args:
        return args
    try:
        with open(str(exe), "rb") as f:
            known = b"--slot-cache-mib" in f.read()
    except (OSError, TypeError):
        known = False
    if not known:
        if announce:
            print('[strata] "slot_cache_mib" is set, but this engine has no --slot-cache-mib: conversations are not parked (update Strata)', flush=True)
        return args
    if announce:
        print(f"[strata] slot cache: up to {mib} MiB of RAM keep a conversation the engine would overwrite (a title, a summary, a helper), and put it back", flush=True)
    return args + ["--slot-cache-mib", str(mib)]


def detected_reader(cfg: dict) -> tuple[str | None, float]:
    """(the picture reader this machine's rule gives (strata_control/vision_reader.py inkling_reader) for a run config that has none, the card's memory in GiB):
    from the backend and the card's total memory (NVML, the amdgpu files).  (None, 0.0) where it cannot be told: several cards, no reading, the CPU engine;
    the engine's own rule decides."""
    from strata_control import vision_reader as VR
    backend = cfg.get("backend")
    if backend == "metal":
        return VR.inkling_reader(None, None, mac=True), 0.0
    if backend == "sycl":
        return VR.inkling_reader(None, None, "intel"), 0.0
    if backend == "cpu":
        return None, 0.0
    try:
        from serve.server_parts.engines import gpu_list
        from serve.telemetry import gpu_reader
        cards = gpu_list(cfg)
        if len(cards) >= 2:
            return None, 0.0
        g = gpu_reader(cards[0] if cards else 0, amd=backend == "hip")
        total = g.read().get("mem_total") if g.ok() else None
    except Exception:                                   # noqa: BLE001 - a card that cannot be read leaves the decision to the engine
        return None, 0.0
    if not isinstance(total, (int, float)) or isinstance(total, bool) or total <= 0:
        return None, 0.0
    gib = float(total) / 2**30
    return VR.inkling_reader(None, gib), gib


def fit_vision_reader(args: list, cfg: dict, info: dict | None, announce: bool = True, *, exe: str | None = None) -> list:
    """`--vision-reader` for the engine that knows it (`--info` says vision_reader=1, or the engine binary carries `--vision-reader`),
    dropped for one that does not (an older engine refuses an option it does not know).
    A run config with `--vision` and no reader flag (written before the rule, or by the app's Pictures step) gets the reader this machine's rule gives, when the
    card can be read, so the server (picture size cap and silence allowance) and the engine agree; the person's own flag, in args or user_args, always stays."""
    from strata_control import vision_reader as VR
    if "--vision" not in args:
        return VR.set_reader_arg(args, None)
    knows = (info or {}).get("vision_reader") == "1"
    if not knows and exe:
        try:
            with open(str(exe), "rb") as f:
                knows = b"--vision-reader" in f.read()
        except (OSError, TypeError):
            knows = False
    have = VR.reader_arg(args)
    if have is not None and not knows:
        if announce:
            print("[strata] Inkling-2-Mini: this engine does not take --vision-reader (its pictures are read as before); update Strata for the new rule", flush=True)
        return VR.set_reader_arg(args, None)
    if have is None and knows:
        mode, gib = detected_reader(cfg)
        if mode:
            if announce:
                for _warn, text in VR.inkling_lines(None, mode, gib, "intel" if cfg.get("backend") == "sycl" else "", mac=cfg.get("backend") == "metal",
                                                    backend=str(cfg.get("backend") or "cuda")):
                    print(f"[strata] {text}", flush=True)
            return VR.set_reader_arg(args, mode)
    return args                                          # "auto" (or no flag and no reading): the engine's own rule decides


def encode_path(path) -> str:
    return str(path).replace("%", "%25").replace(" ", "%20")


def decode_path(text: str) -> str:
    return str(text).replace("%20", " ").replace("%25", "%")


# ---- #7043: the picture reader on the CPU --------------------------------------------------------------------------------------------
# (Since the owner's decision of 2026-11-26 the reader follows the Qwen rule on every backend, CUDA included: the CPU reader under 24 GB, the card's from 24 GB; picture_reader()
# below reads which one the engine chose.  The text that follows describes the CPU reader.)
# strata-inkling reads a picture with its GPU encoder where it has one (HIP, SYCL, Metal) and otherwise, CUDA included, with the CPU one, which has
# no size limit below 4096 x 4096 pixels: a 4535 x 3004 photo is 27,900 patches with full attention in 23 layers on one CPU thread of control, no
# progress line and no cancel, minutes in which the engine answers nothing (and the 300 s watchdog ends it).  The engine has no option for the size,
# so serve scales a picture down before it writes the file the engine reads: where the reader is the CPU (backend cuda or cpu), to at most
# DEFAULT_MAX_PIXELS, 0.8 MP: where the measured CPU reader takes about a minute (a 1024 x 768 picture is not touched, a 1920 x 1080 screenshot is scaled to about 1190 x 670).  `inkling_image_max_mp` in the run config (or STRATA_INKLING_IMAGE_MAX_MP) sets
# another size in megapixels, 0 turns the cap off; a value above 0 applies on every backend.
DEFAULT_MAX_PIXELS = 800_000          # 0.8 MP for CPU and integrated-GPU readers (#7043, #7563)
DEFAULT_GPU_MAX_PIXELS = 1_500_000    # 1.5 MP for discrete GPU readers (#7548: 6.9 MP scan took 42s on RTX 3090 vs 0.7s at 1.45 MP)
GPU_PICTURE_BACKENDS = ("hip", "sycl", "metal")     # the old rule, kept for a config and an engine that say nothing about the reader (see picture_reader)
_IGPU_ARCHS = ("gfx1103", "gfx1150")


def integrated_picture_reader(cfg: dict | None, info: dict | None = None) -> bool:
    """True when the GPU reader runs on an integrated chip (e.g. Radeon 780M / 880M / 890M) where large photos take minutes (#7563)."""
    c = cfg or {}
    if c.get("integrated") or c.get("igpu"):
        return True
    cards = c.get("gpu_cards")
    if isinstance(cards, dict):
        for card in cards.values():
            if isinstance(card, dict) and (card.get("integrated") or card.get("igpu")):
                return True
            if isinstance(card, str) and any(tag in card.lower() for tag in ("780m", "880m", "890m")):
                return True
    arch = str((info or {}).get("arch_gpu") or c.get("gpu_arch") or "").strip().lower()
    if any(a in arch for a in _IGPU_ARCHS):
        return True
    return False


def picture_reader(cfg: dict | None, info: dict | None = None) -> str | None:
    """The reader that really reads this engine's pictures, "gpu" or "cpu"; None when nothing says (then the old backend rule applies, cpu_picture_reader).
    Since the Qwen rule covers Inkling (owner 2026-11-26) the reader is no longer a fact of the backend: the engine's own INFO line says what it chose
    (`vision_reader=gpu|cpu|off`, the engine that started), else the run config's `--vision-reader gpu|cpu` (Control wrote it for the card; "auto" says nothing)."""
    said = str((info or {}).get("vision_reader") or "").strip().lower()
    if said in ("gpu", "cpu"):
        return said
    from strata_control import vision_reader as VR
    asked = VR.reader_arg((cfg or {}).get("args"))
    return asked if asked in ("gpu", "cpu") else None


def cpu_picture_reader(cfg: dict | None, info: dict | None = None) -> bool:
    """True where the engine reads pictures on the CPU: the reader it chose (picture_reader), else the old rule (CUDA and cpu: the CPU; HIP, SYCL, Metal: the card)."""
    rd = picture_reader(cfg, info)
    if rd is not None:
        return rd == "cpu"
    return (cfg or {}).get("backend") not in GPU_PICTURE_BACKENDS


def image_cap_pixels(cfg: dict | None, environ=None, info: dict | None = None) -> int:
    """The most pixels a picture may have when it is handed to the engine: 0 = no cap.  ValueError for a setting that is not a number >= 0.
    Defaults (#7043, #7548, #7563): 0.8 MP on the CPU reader or integrated chips, 1.5 MP on discrete GPUs; `inkling_image_max_mp: 0` turns it off."""
    environ = os.environ if environ is None else environ
    cfg = cfg or {}
    raw = cfg.get("inkling_image_max_mp")
    if raw is None or raw == "":
        raw = (environ.get("STRATA_INKLING_IMAGE_MAX_MP") or "").strip() or None
    if raw is None:
        if cpu_picture_reader(cfg, info) or integrated_picture_reader(cfg, info):
            return DEFAULT_MAX_PIXELS
        return DEFAULT_GPU_MAX_PIXELS
    try:
        mp = float(raw)
        if isinstance(raw, bool) or mp != mp or mp < 0 or mp > 1e6:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f'"inkling_image_max_mp" must be a number of megapixels, 0 for no cap, not {raw!r}') from None
    return int(mp * 1_000_000)


def cap_picture(data: bytes, max_pixels: int, *, cpu: bool | None = None):
    """(the picture, or a smaller one with the same proportions when it has more than `max_pixels` pixels; a note saying so or None).
    Needs Pillow (the server already uses it for other formats); without it, or for a picture it cannot read, the picture is passed on as it is."""
    if not max_pixels or max_pixels < 1:
        return data, None
    try:
        import io
        from PIL import Image, ImageOps
    except ImportError:
        return data, None
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h <= max_pixels:
                return data, None
            jpeg = data[:3] == b"\xff\xd8\xff"
            im.load()
            im = ImageOps.exif_transpose(im)
            scale = (max_pixels / float(w * h)) ** 0.5
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            while nw * nh > max_pixels and nw > 1:               # (a sliver: one pixel high is the least it can be)
                nw = max(1, max_pixels // nh)
            small = im.resize((nw, nh), Image.LANCZOS)
            out = io.BytesIO()
            if jpeg:
                small.convert("RGB").save(out, format="JPEG", quality=95)
            else:
                small.save(out, format="PNG")
    except Exception:  # noqa: BLE001 - a picture Pillow cannot read goes on as it is: the engine says what it thinks of it
        return data, None
    why = "its picture reader runs on the CPU; " if cpu is True else ""
    note = (f"picture {w}x{h} ({w * h / 1e6:.1f} MP) scaled to {nw}x{nh} ({nw * nh / 1e6:.1f} MP) before the engine reads it "
            f"({why}inkling_image_max_mp in the run config sets the size, 0 turns this off)")
    return out.getvalue(), note


# What the CPU reader costs: one picture, prompt to first token, nothing else using the CPU, owner PC (6 cores / 12 threads, Inkling SQ-10 + Vision, engine 0.1.67; measured
# 11-24, rel02212/RESULTS-02212.md section 6): (megapixels, seconds).  Between two points the time is read on a log-log line, beyond the last one it grows as the square
# (the measured exponent from 2 to 3 MP is 2.1).  A request with pictures on that path gets an allowance of ALLOW_MARGIN times the sum of its pictures' times, plus
# ALLOW_BASE_S, at least the server's own engine_silence_s (the person's value stays when it is larger) and at most ALLOW_MAX_S, so a big picture is slow and answered,
# never ended by the silence watchdog.  DEFAULT_MAX_PIXELS (0.8 MP) is where the table says about a minute.
READ_CURVE = ((0.04, 3.1), (0.25, 14.9), (0.499, 32.0), (0.749, 55.0), (0.999, 74.0), (1.499, 159.8), (2.066, 333.9), (2.996, 743.2))
ALLOW_MARGIN = 3.0
ALLOW_BASE_S = 60.0
ALLOW_MAX_S = 3 * 3600.0


def picture_pixels(data: bytes) -> int:
    """The pixels of a picture (0 when Pillow cannot say)."""
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return int(im.size[0]) * int(im.size[1])
    except Exception:  # noqa: BLE001
        return 0


def picture_read_seconds(pixels: int) -> float:
    """The measured time of the CPU reader for one picture of this many pixels (READ_CURVE)."""
    import math
    mp = max(pixels, 0) / 1e6
    pts = READ_CURVE
    if mp <= 0:
        return 0.0
    if mp <= pts[0][0]:
        return pts[0][1] * mp / pts[0][0]
    for (x0, t0), (x1, t1) in zip(pts, pts[1:]):
        if mp <= x1:
            k = math.log(t1 / t0) / math.log(x1 / x0)
            return t0 * (mp / x0) ** k
    x, t = pts[-1]
    return t * (mp / x) ** 2.1


def picture_allowance_s(pixel_counts, cap: int = 0) -> float:
    """How long the engine may stay silent while it reads these pictures (the sizes the engine will get).  A picture whose size could not be read
    counts as the cap in pixels, or 4096 x 4096 (the engine's own limit) when there is no cap."""
    total = 0.0
    for px in pixel_counts:
        total += picture_read_seconds(px if px > 0 else (cap or 4096 * 4096))
    return min(ALLOW_MAX_S, ALLOW_MARGIN * total + ALLOW_BASE_S) if total > 0 else 0.0


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """Write normalized request images under unique per-request names (`strata-inkling-images`)."""
    import hashlib
    import secrets
    import tempfile
    base = Path(folder) if folder else Path(tempfile.gettempdir()) / "strata-inkling-images"
    base.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    out: list[str] = []
    try:
        for idx, src in enumerate(sources):
            if cancel is not None and cancel.is_set():
                raise ValueError("the request was cancelled")
            data = normalize(src if isinstance(src, bytes) else load(src))
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if data[:3] == b"\xff\xd8\xff" else ".bmp" if data[:2] == b"BM" else ".gif" if data[:3] == b"GIF" else ".img"
            p = base / f"{hashlib.sha256(data).hexdigest()[:24]}-{nonce}-{idx}{ext}"
            p.write_bytes(data)
            out.append(str(p))
    except Exception:
        for p in out:
            Path(p).unlink(missing_ok=True)
        raise
    return out


def refuse(engine, req: dict) -> None:
    from serve.server_parts.core import top_logprobs
    if getattr(engine, "inkling_engine", False) is True and top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])


def literal_tags(tokenizer) -> list[str]:
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


def end_ids(tokenizer) -> set[int]:
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--native", "--model"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None
