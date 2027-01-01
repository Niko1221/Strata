"""NemoChonk server settings and line protocol.

Official .strata and GSQ-RCO packs run on ncx (engine/src/nemochonk/ncx/ncx_serve.inc).
The server handles Tekken tokenization, chat templates, and tool syntax. It selects
the protocol from the engine's INFO and READY lines. A single request uses GEN.
On one CUDA GPU, --parallel 2 through 4 advertises batch_slots and holdb. Text
uses BGEN with one admission at a time. Each active slot emits BT through BDONE.
An image uses GEN after the text slots drain. Drafting is off in this mode.

The older community GGUF engine and its test double use the following protocol.
    start    strata-nemochonk --serve --model PATH [--ctx N] [--chunk N] [--promote N] [--elastic 0|1] [--kv-init N] [--kv bf16|q8_0|q4_0] [--lookup N] [--cpu-threads N] [--gpus N] [--gpu-ids CSV]
             [--peer-device ID] [--peer-direct 0|1] [--vram-experts-gb F] [--vram-reserve-gb F] [--expert-profile P] [--overlap 0|1] [--mtp 0|1] [--mtp-dir PATH | --mtp-gguf PATH] [--mtp-depth K]
             [--mtp-adaptive 0|1] [--mtp-sample 0|1] [--mmproj PATH] [--cuda-graph 0|1]       (serve puts `--serve` first; --model is a safetensors folder or a GGUF file today)
    stdout   INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=N blocks=N vocab=N chunk=N vram_experts=A/B mtp=0|1
             READY <max_ctx> stop
             per request:  [RESUME n]  PP <done> <total> <ms> <tok/s>  (T <id>)...  DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <mtp_accepted> <mtp_drafted> <reused>      ERR <code or text>
             finish = stop | length | stopped (a STOP; the other engines say cancel: serve reads both)
    stdin    GEN <max_new> [temperature=T | temp=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [prefill=1] <id>,<id>,...      STOP      QUIT | EXIT
             Defaults of the engine: greedy (temperature 0), top_p 1.0, min_p 0.005, top_k 0, seed 42.  An unknown key=value is IGNORED (no error): `image=<path>` does nothing here yet.
             Serve applies the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005) to a request that names none.
             Predicted outputs (nc/fastmtp, ncx_serve.inc): the GEN key `predict=<id,id,...>` (the client's `prediction` as ids; GREEDY requests only, a sampled request decodes plain) and, in DONE,
             two more fields after the expert hits and lookups: `... <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>` (the engine has no INFO flag for it: an engine that does not
             know the key ignores it, and prints a shorter DONE, so nothing is reported).
    ids      <s> 1, </s> 2 (the stop id), [INST] 3, [/INST] 4, [AVAILABLE_TOOLS] 5/6, [TOOL_RESULTS] 7/8, [TOOL_CALLS] 9, [SYSTEM_PROMPT] 17/18, [ARGS] 32, [THINK] 34, [/THINK] 35, [MODEL_SETTINGS] 36/37
             (the model's own tekken.json; the engine's nc_tekken.hpp has the same).

Where it differs from Ling's engine protocol (the gaps, for the engine lane): no `--info FILE --kv` facts line (`--info --model DIR` prints a human summary), so serve cannot ask the program what it
takes: the INFO line is all it knows; no `images=` / `vision=` in INFO and no `image=<path>` GEN key (the PR reads pictures only on its HTTP route, `--mmproj` + a `data:` URL), so serve answers a
picture request with a 400; no `tier=` / `kv=` / per-tier expert counts in INFO (only `vram_experts=A/B`); no STAT line; no expert hit/lookup counts in DONE (8 fields, not 11); finish `stopped`;
`--serve` and `--port` are separate modes (the line protocol on stdin/stdout, or the HTTP server).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from strata_control import nemochonk_family

ARCH = "nemochonk"
EXE_PREFIX = "strata-nemochonk"
REFERENCE = "component:strata-nemochonk"
#: the id that ends a reply: </s> 2
END_TEXTS = ("</s>",)
#: the model ids a client may ask for (the run config's model_name is the build's: nemochonk-ultra / nemochonk-compact / nemochonk-gsq-2.75 / 3.0 / 3.25; the long spellings are the model card's)
MODEL_IDS = (
    "nemochonk", "nemochonk-ultra", "nemochonk-compact",
    "nemochonk-chips-ultra", "nemochonk-chips-compact",
    "nemochonk-gsq-rco-iq3_s", "nemochonk-gsq-rco-iq3_xxs", "nemochonk-gsq-rco-iq2_s", "nemochonk-gsq-rco-iq2_xs", "nemochonk-gsq-rco-iq2_xxs",
    "nemochonk-gsq-2.75", "nemochonk-gsq-3.0", "nemochonk-gsq-3.25",
    "nemochonk-nano-95b-a7b", "nemochonk-nano-95b-a7b-ultra", "nemochonk-nano-95b-a7b-compact",
    "nemochonk-nano-95b-a7b-chips-ultra", "nemochonk-nano-95b-a7b-chips-compact",
    "nemochonk-nano-95b-a7b-gsq-rco-iq3_s", "nemochonk-nano-95b-a7b-gsq-rco-iq3_xxs", "nemochonk-nano-95b-a7b-gsq-rco-iq2_s", "nemochonk-nano-95b-a7b-gsq-rco-iq2_xs", "nemochonk-nano-95b-a7b-gsq-rco-iq2_xxs",
    "nemochonk-nano-95b-a7b-gsq-rco-2.75", "nemochonk-nano-95b-a7b-gsq-rco-3.0", "nemochonk-nano-95b-a7b-gsq-rco-3.25",
    "nemochonk-nano-95b-a7b-preview",
)
#: what the engine refuses to do for a request, with the reason a client reads (400 before anything is sent).  min_p is NOT here: the card's own sampling uses it.
REFUSED = {"logprobs": "logprobs: not supported by the NemoChonk-Nano-95B-A7B engine",
           "logit_bias": "logit_bias: not supported by the NemoChonk-Nano-95B-A7B engine",
           "repetition_penalty": "repetition_penalty: not supported by the NemoChonk-Nano-95B-A7B engine (the model card: never use one, it crushes the structural tokens)",
           "frequency_penalty": "frequency_penalty: not supported by the NemoChonk-Nano-95B-A7B engine",
           "presence_penalty": "presence_penalty: not supported by the NemoChonk-Nano-95B-A7B engine"}
#: the START wait: the expert store fills (the card's hot experts, the pinned RAM) before READY, and a 47 GiB pack is read from the disk.  Serve's READY deadline moves with every sign of life
#: (the engine's log, bytes read); this is the window (seconds) used when the config says none ("engine_ready_s").
READY_WINDOW_S = 1800.0
STAT_KEYS = ("prefetch_hit", "h2d_mb_per_tok", "ssd_mb_per_tok", "decode_tps", "prefill_tps", "spec_accept", "tok_per_verify", "spec_k", "expert_hit_rate")
NO_IMAGES_REPLY = ("this NemoChonk-Nano-95B-A7B engine does not read pictures over its serve line protocol yet; send the text of the picture, or update Strata "
                   "(an engine that reads images says images=1 at its start)")


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemochonk(cfg: dict | None) -> bool:
    """A run config for the NemoChonk engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or is_nemochonk_exe(exe)


def is_nemochonk_exe(exe) -> bool:
    name = _base(exe)
    return name.startswith(EXE_PREFIX) or name in ("ncx", "ncx.exe")


def is_nemochonk_model_path(path) -> bool:
    """True when a model path names a NemoChonk model: one of our `.strata` packs (a build, not the DMTP5 / Vision shards), a NemoChonk GGUF (not an `mtp-` or `mmproj-` companion), or a folder
    with `nemochonk` in its name."""
    name = _base(path)
    if "nemochonk" not in name or name.startswith(("mtp-", "mmproj-")):
        return False
    from strata_control import nemochonk_family as fam
    return not fam.is_companion_path(name)


def default_effort(cfg: dict | None) -> str:
    """The reasoning level of requests that name none, in the words of the template: the config's `reasoning_effort` (low / high / max / none), else the family's high."""
    from strata_control import nemochonk_family as fam
    word = (cfg or {}).get("reasoning_effort")
    level = fam.reasoning_level(word if word not in (None, "") else fam.DEFAULT_REASONING)
    return level or "none"


def config_effort(cfg: dict | None) -> str | None:
    """`Service.config_effort`: None (the generic path reads the config's own `reasoning_effort`) when the config names one, else the family's default."""
    if isinstance(cfg, dict) and cfg.get("reasoning_effort") not in (None, ""):
        return None
    return default_effort(cfg)


#: Predicted outputs (OpenAI `prediction`, Mistral's too).  The request carries the text the client expects the reply to (most of) contain: a file with a small edit, a JSON with one field changed.
#: Serve tokenises it with the model's tokenizer (plain text: a control token's spelling in it stays text) and sends it as the GEN key `predict=<id,id,...>` when the request is greedy (no
#: temperature key: the engine's speculative decoding is greedy only).  The engine uses it as a draft source verified in one window, the output is what plain decoding gives, and DONE ends with
#: `<pred_drafted> <pred_accepted>`: serve reports usage.completion_tokens_details.accepted_prediction_tokens = pred_accepted and rejected_prediction_tokens = pred_drafted - pred_accepted.
#: An engine that does not take the key ignores it (unknown GEN keys are ignored) and prints no such fields: nothing is reported then, never an invented number.
MAX_DRAFT = 16384


def prediction_text(req) -> str | None:
    """The text of a request's `prediction` (`{"type": "content", "content": "text" | [{"type": "text", "text": "..."}]}`), None when there is none; a ValueError (a 400) when it is malformed."""
    p = req.get("prediction") if isinstance(req, dict) else None
    if p is None:
        return None
    if not isinstance(p, dict) or p.get("type") != "content":
        raise ValueError('prediction: must be {"type": "content", "content": "..."}')
    c = p.get("content")
    if isinstance(c, list):
        if not all(isinstance(x, dict) and x.get("type") in (None, "text") and isinstance(x.get("text"), str) for x in c):
            raise ValueError("prediction: content parts must be text parts")
        c = "".join(x["text"] for x in c)
    if not isinstance(c, str):
        raise ValueError("prediction: content must be a string or a list of text parts")
    return c or None


def predict_ids(tokenizer, req) -> list[int] | None:
    """The prediction as token ids for the GEN key `predict=` (plain text: a control token's spelling in it stays text), None when there is none or it is too long for one key."""
    text = prediction_text(req)
    if not text:
        return None
    ids = tokenizer.encode(text, parse_special=False)
    return ids if 0 < len(ids) <= MAX_DRAFT else None


def encode_path(path) -> str:
    """A file path as a GEN `image=` value (it ends at the next space: a space is %20, a percent sign %25).  The engine ignores the key today (see the module's note)."""
    return str(path).replace("%", "%25").replace(" ", "%20")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order (serve/hy4_kind.write_images, with a folder of its own); used once the engine takes `image=` keys."""
    import tempfile
    from serve import hy4_kind
    return hy4_kind.write_images(sources, load, normalize, cancel, folder or Path(tempfile.gettempdir()) / "strata-nemochonk-images")


def _drop(args: list[str], flag: str) -> list[str]:
    """`args` without `flag` and its value."""
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def _vision_device_cfg(cfg: dict) -> str:
    """The configured picture encoder device ("cpu" | "gpu" | ""), reading `nemochonk_vision_device` or the user override key `vision_device`."""
    return str(cfg.get("nemochonk_vision_device") or cfg.get("vision_device") or "").strip().lower()


def _is_ncx_model(model: str) -> bool:
    """True when `model` runs on the unified `ncx` pack runtime (`.strata` packs or GSQ-RCO `.gguf` builds); False for legacy community GGUF / safetensors."""
    return model.lower().endswith(".strata") or nemochonk_family.is_gsqrco_path(model)


def _pack_keys(args: list[str], cfg: dict, mine: list[str]) -> list[str]:
    """For our `.strata` packs and GSQ-RCO `.gguf` builds (the unified ncx engine) the run config's keys are the truth about the drafter and the picture reader, not the flags written beside them: the app's drafting switch
    and its picture-device choice edit the KEYS (`nemochonk_dmtp5` = the DMTP5 shard's path, `nemochonk_vision` = the Vision shard's path, `nemochonk_vision_device` / `vision_device` = cpu | gpu) and a key that is
    gone means off.  So `--dmtp5 FILE` and `--vision FILE [--vision-mode cpu|gpu]` are made from the keys at every start; one the person wrote by hand (user_args) stays as it is.  A legacy community GGUF
    (the PR engine) is untouched.  `nemochonk_tier` is not a flag: ncx plans the tiers by itself (nemochonk_fit.PACK_ENGINE_FLAGS), the key is the plan's word for the app and the status."""
    model = next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--model"), "")
    if not _is_ncx_model(model):
        return args
    drafter = cfg.get("nemochonk_dmtp5")
    is_metal = str(cfg.get("backend") or "").lower() == "metal"
    if is_metal:                                                  # the Mac engine: `--spec-pack FILE` for DMTP-5 and `--vision FILE [--vision-mode cpu|gpu]` for Pixtral vision (#11505, #12287, #12663)
        if "--spec-pack" not in mine and "--dmtp5" not in mine:
            args = _drop(_drop(args, "--dmtp5"), "--spec-pack")
            if isinstance(drafter, str) and drafter:
                args = [*args, "--spec-pack", drafter]
    else:
        if "--dmtp5" not in mine:
            args = _drop(args, "--dmtp5")
            if isinstance(drafter, str) and drafter:
                args = [*args, "--dmtp5", drafter]
    shard = cfg.get("nemochonk_vision")
    if "--vision" not in mine:
        args = _drop(args, "--vision")
        if isinstance(shard, str) and shard:
            if is_metal and "--no-vision" not in mine:
                args = [a for a in args if a != "--no-vision"]
            args = [*args, "--vision", shard]
    elif is_metal and "--no-vision" not in mine:
        args = [a for a in args if a != "--no-vision"]
    if "--vision-mode" not in mine:
        args = _drop(args, "--vision-mode")
        active_vision = _flag_value(args, "--vision")
        if active_vision and not active_vision.startswith("--") and "--no-vision" not in args:
            device = _vision_device_cfg(cfg)
            if device in ("cpu", "gpu"):
                args = [*args, "--vision-mode", device]
    if "--kv-resident" not in mine and cfg.get("kv_resident") is not None:
        args = _drop(args, "--kv-resident")
        try:
            kr = int(cfg["kv_resident"])
            if kr >= 0:
                args = [*args, "--kv-resident", str(kr)]
        except (TypeError, ValueError):
            pass
    if "--kv-grow" not in mine and "--no-kv-grow" not in mine and cfg.get("kv_grow") is not None:
        args = [a for a in args if a not in ("--kv-grow", "--no-kv-grow")]
        if cfg.get("kv_grow") is True:
            args = [*args, "--kv-grow"]
        elif cfg.get("kv_grow") is False:
            args = [*args, "--no-kv-grow"]
    return args


def _ram_now() -> tuple[float, float]:
    """(total, available) GiB of this PC's RAM at this moment (a container's limit inside one); (0, 0) when it cannot be read."""
    try:
        from strata_control import split_engine
        total, avail = split_engine.ram_gib()
        return float(total or 0.0), float(avail or 0.0)
    except Exception:  # noqa: BLE001 - an unreadable figure leaves the engine's own sizing
        return 0.0, 0.0


def _hip_names_for(cfg: dict, exe: str | None = None) -> list[str] | None:
    """On Windows with more than one AMD card, return card names in HIP runtime order so ADL2 / VRAM lookup matches
    HIP device indices (e.g. R9700 as device 0 beside RX 9070 XT). Single-GPU PCs return None immediately (no-op)."""
    if os.name != "nt" or str(cfg.get("backend") or "").lower() not in ("hip", "rocm"):
        return None
    try:
        from serve.telemetry import windows_amd_cards
        cards = windows_amd_cards(exe=exe)
        return [c["name"] for c in cards] if len(cards) > 1 else None
    except Exception:  # noqa: BLE001
        return None


def _card_gib(index: int, amd: bool = False, *, hip_names: list[str] | None = None) -> float | None:
    """The video memory (GiB) of card `index` (NVML; the amdgpu files / the driver's ADL2 for an AMD card), None when it cannot be read."""
    try:
        from serve.telemetry import gpu_reader, monitor_reader
        for make in ((gpu_reader, monitor_reader) if amd else (gpu_reader,)):
            g = make(index, amd=amd, hip_names=hip_names) if (make is monitor_reader and hip_names is not None) else make(index, amd=amd)
            total = g.read().get("mem_total") if g.ok() else None
            if total:
                return float(total) / (1 << 30)
        return None
    except Exception:  # noqa: BLE001
        return None


AMD_APU_ARCHS = ("gfx1150", "gfx1151")      # Phoenix / Hawk Point-class APUs and Strix Halo: no video memory of their own, the engine's pool lives in system RAM


def _amd_apu(cfg: dict) -> bool:
    """True on a HIP PC whose AMD GPU is an APU (gfx1150 / gfx1151, or a run config that says unified memory): the engine's pool and the system share one memory, so a video-memory cap
    (`--vram-gib`) means nothing there and crashed the gfx1151 pool path in rc0235 (ncx_main.cu:1335): the person's "GPU memory for other apps" is kept free of RAM instead (`--ram-gib`)."""
    if str(cfg.get("backend") or "").lower() not in ("hip", "rocm"):
        return False
    if cfg.get("unified_gb") or cfg.get("uma") or cfg.get("unified"):
        return True
    text = " ".join(str(cfg.get(k) or "") for k in ("gfx", "gpu_arch", "arch_name", "gpu_name"))
    if any(a in text.lower() for a in AMD_APU_ARCHS) or "strix halo" in text.lower():
        return True
    try:
        from strata_control import qwen4_family
        found = qwen4_family._hip_archs_detected(None)
    except Exception:  # noqa: BLE001
        return False
    return bool(found) and all(a in AMD_APU_ARCHS for a in found)


def _flag_value(args: list[str], flag: str) -> str | None:
    return next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == flag), None)


def _plain_vision_hold(cfg: dict, args: list[str], model: str, amd: bool = False, *, hip_names: list[str] | None = None) -> float:
    """Dynamic elastic Vision (v0.2.47) uses 0.00 GiB idle VRAM by borrowing expert-tail VRAM on demand and restoring
    immediately; no permanent static Vision VRAM holdback is subtracted from --vram-gib."""
    if nemochonk_family.DRAFT_HOLD_VISION_GIB <= 0.0:
        return 0.0
    try:
        from strata_control import nemochonk_fit
        gib = _card_gib(_gpu_indices(cfg)[0], amd, hip_names=hip_names) if hip_names is not None else _card_gib(_gpu_indices(cfg)[0], amd)
        if not gib:
            return 0.0
        total, avail = _ram_now()
        ctx = int(_flag_value(args, "--ctx") or nemochonk_family.DEFAULT_CONTEXT)
        build = nemochonk_family.build_of_file(model) or nemochonk_family.DEFAULT_BUILD
        p = nemochonk_fit.plan(build, [gib], total or 64.0, ctx=ctx, vision=True, vision_device_choice="gpu", dmtp5="off", ram_available_gib=avail or None,
                               backend=str(cfg.get("backend") or "cuda").lower())
        return float(p.get("vram_hold_gib") or 0.0)
    except Exception:  # noqa: BLE001 - a figure that cannot be worked out: the engine's own budget, as before
        return 0.0


_GENERIC_GPU_NAME_RE = re.compile(r"^(?:amd|nvidia|intel)\s+gpu(?:\s+\d+)?$", re.IGNORECASE)


def _card_identifiable(card: dict | None) -> bool:
    """True when `card` carries enough identity (compute_cap / gfx / arch, or a non-placeholder product name)
    for `draft_arch()` to make a reliable negative decision; False lets the engine itself decide (#10538, #10613)."""
    if not isinstance(card, dict):
        return False
    for key in ("compute_cap", "cc", "arch", "gfx", "gpu_arch"):
        if str(card.get(key) or "").strip():
            return True
    name = str(card.get("name") or "").strip()
    return bool(name) and not _GENERIC_GPU_NAME_RE.fullmatch(name)


def _lead_card(cfg: dict, amd: bool = False) -> dict | None:
    """The lead card of this start as {vendor, name, ...} (strata_control.tune_machine.gpus: nvidia-smi with compute_cap,
    or KFD/amdgpu sysfs on Linux), for its engine class (nemochonk_family.draft_arch); None when it cannot be reliably
    identified (e.g., Windows AMD, no driver tool, or unreadable generic name): then the run config's drafting key is kept."""
    try:
        from strata_control import tune_machine
        want = _gpu_indices(cfg)[0]
        for g in tune_machine.gpus():
            if int(g.get("index", -1)) == want and str(g.get("vendor") or "") == ("amd" if amd else "nvidia") and g.get("name"):
                card: dict = {"vendor": g.get("vendor"), "name": g.get("name")}
                for k in ("compute_cap", "cc", "arch", "gfx", "gpu_arch", "sm_count"):
                    if g.get(k) not in (None, ""):
                        card[k] = g[k]
                if g.get("vram_total_mib"):
                    try:
                        card["vram_gb"] = float(g["vram_total_mib"]) / 1024.0
                    except (TypeError, ValueError):
                        pass
                if amd and not card.get("gfx") and not card.get("arch"):
                    try:
                        from serve import server as _srv
                        archs = _srv.hip_gpu_archs() or {}
                        if want in archs and archs[want]:
                            card["gfx"] = archs[want]
                            card["arch"] = archs[want]
                    except Exception:  # noqa: BLE001
                        pass
                return card if _card_identifiable(card) else None
    except Exception:  # noqa: BLE001 - not knowing the card keeps the key's word
        return None
    return None


def _gpu_indices(cfg: dict) -> list[int]:
    """GPU indices in NemoChonk launch order (NC-04 #10475/#8339: Main GPU FIRST when gpu_roles names one)."""
    raw = cfg.get("gpu")
    raw = raw if isinstance(raw, (list, tuple)) else ([raw] if raw is not None else [0])
    out = []
    for v in raw:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            pass
    out = out or [0]
    if len(out) >= 2:
        roles = cfg.get("gpu_roles")
        if isinstance(roles, dict):
            mains = [g for g in out if str(roles.get(str(g)) or "").strip().lower() == "main"]
            if len(mains) == 1:
                return [mains[0]] + [g for g in out if g != mains[0]]
    return out


def _linux_ttm_gib() -> float | None:
    """NC-01 (#10807, #10528): read Linux AMDGPU TTM pages_limit (/sys/module/ttm/parameters/pages_limit) in GiB."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        raw = Path("/sys/module/ttm/parameters/pages_limit").read_text(encoding="utf-8").strip()
        pages = int(raw)
        return (pages * 4096.0) / float(1 << 30) if pages > 0 else None
    except (OSError, ValueError):
        return None


def _is_headless(cfg: dict, environ=None) -> bool:
    """NC-02 (#11611): True when headless is explicitly configured on the run config."""
    return cfg.get("headless") is True


def _has_linux_display(cfg: dict, environ=None) -> bool:
    """NC-02 (#11611): True on a non-headless Linux desktop session (DISPLAY or WAYLAND_DISPLAY active)."""
    if cfg.get("headless") is True:
        return False
    if cfg.get("headless") is False:
        return True
    env = os.environ if environ is None else environ
    return sys.platform.startswith("linux") and bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def person_vram_reserve_mib(cfg: dict, mine: list[str]) -> float | None:
    """The "GPU memory for other apps" the person typed (MiB), None when they typed none: `--vram-reserve-mib N` among their own options, else the run config's `vram_reserve_mib` unless it is the
    number the app itself wrote (`ui_reserve_applied`).  The Computer use choice adds none (nemochonk_family.VRAM_RESERVE_WORK_MIB = 0)."""
    val = next((str(mine[i + 1]) for i, a in enumerate(mine[:-1]) if a == "--vram-reserve-mib"), None)
    if val is None:
        key = cfg.get("vram_reserve_mib")
        applied = cfg.get("ui_reserve_applied")
        if key is not None and str(key) != "" and (applied is None or str(key) != str(applied)):
            val = str(key)
    try:
        n = float(val) if val is not None else 0.0
    except ValueError:
        return None
    return n if n > 0 else None


def person_ram_reserve_gib(cfg: dict, environ=None) -> float | None:
    """The person's own RAM reserve (STRATA_RAM_KEEP_GIB in the run config's env, then the environment), None when they set none."""
    own = (cfg.get("env") or {}).get(nemochonk_family.RAM_KEEP_ENV, (environ if environ is not None else os.environ).get(nemochonk_family.RAM_KEEP_ENV))
    try:
        n = float(own) if own is not None and str(own).strip() != "" else 0.0
    except ValueError:
        return None
    return n if n > 0 else None


def memory_args(args: list[str], cfg: dict, mine: list[str], *, environ=None, exe: str | None = None) -> list[str]:
    """The memory flags of a start of one of our packs, the Computer use rule exactly as Qwen4 has it (nemochonk_family.RAM_RESERVE_*):
    * `--ram-gib X`: the experts the card cannot hold are pinned in the RAM that is free NOW less the profile's reserve ("performance", the default: 2 GiB; "work": a fifth of the RAM, 5 to 8 GiB; the
      person's own STRATA_RAM_KEEP_GIB wins over both), at most the experts' size.  Made at every start from the live figure; ncx's own default (the free RAM less 20 GiB) is the conservative rule.
    * `--vram-gib N` (and `--vram-gib1` for the second card): only when the person typed "GPU memory for other apps": the card less that number.  Neither profile holds video memory back.
    A `--ram-gib` / `--vram-gib` the person wrote by hand stays as it is; the launcher's own is replaced.  A community GGUF (the PR engine) and the Mac engine are untouched here: the PR engine's
    `--vram-reserve-gb` is the person's number in GiB, nothing else."""
    model = next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--model"), "")
    reserve_mib = person_vram_reserve_mib(cfg, mine)
    if not _is_ncx_model(model):
        if str(cfg.get("backend") or "").lower() != "metal" and reserve_mib and "--vram-reserve-gb" not in args:
            return [*args, ENGINE_FLAGS_GGUF_RESERVE, f"{reserve_mib / 1024.0:g}"]
        return args
    if str(cfg.get("backend") or "").lower() == "metal":
        return args
    profile = nemochonk_family.resource_profile(cfg.get(nemochonk_family.RESOURCE_PROFILE_KEY))
    for flag in ("--ram-gib", "--vram-gib", "--vram-gib1"):
        if flag not in mine:
            args = _drop(args, flag)
    apu = bool(reserve_mib) and _amd_apu(cfg)                     # an AMD APU (Strix Halo, gfx1150 / gfx1151): the card IS the RAM: the person's number is kept free of RAM, no --vram-gib cap
    if "--ram-gib" not in args:
        total, avail = _ram_now()
        if total > 0:
            build = nemochonk_family.build_of_file(model) or nemochonk_family.DEFAULT_BUILD
            from strata_control import nemochonk_fit
            vision_ram = float(cfg.get("nemochonk_vision_ram_gib") or 0.0) if _vision_device_cfg(cfg) == "cpu" else 0.0
            embd_ram = nemochonk_fit.embd_ram_gib(build)
            need_gib = nemochonk_fit.experts_gib(build)
            if "--peer-pool" in args:                            # the peer card holds a resident expert shard, so only the residual experts need pinned RAM
                try:
                    # each card keeps ~6 GiB for trunk/KV/state/scratch (nemochonk_fit.fixed_gib), the rest of its VRAM holds experts
                    held = sum(max(0.0, v - 6.0) for idx in _gpu_indices(cfg)[:2] if (v := _card_gib(idx, str(cfg.get("backend") or "").lower() in ("hip", "rocm"))) is not None)
                    if held > 0:
                        need_gib = max(0.0, need_gib - held)
                except Exception:                                # noqa: BLE001 - card sizes unreadable: pin for the full expert pack, as before
                    pass
            gib = nemochonk_family.pinned_ram_gib(need_gib, total, avail, profile=profile, user_reserve_gib=person_ram_reserve_gib(cfg, environ),
                                                  extra_gib=vision_ram + embd_ram + (reserve_mib / 1024.0 if apu else 0.0))
            if str(cfg.get("backend") or "").lower() in ("hip", "rocm"):
                ttm_gib = _linux_ttm_gib()
                if ttm_gib is not None and ttm_gib > 0:
                    gib = round(min(gib, max(0.0, ttm_gib - 2.0)), 2)
            budget = float(cfg.get("nemochonk_ram_budget_gib") or 0.0)
            if budget > 0:
                gib = min(gib, budget)
            args = [*args, "--ram-gib", f"{gib:g}"]
    amd = str(cfg.get("backend") or "").lower() in ("hip", "rocm")          # an AMD card is read through the amdgpu files / ADL2, NVML has nothing for it
    hip_names = _hip_names_for(cfg, exe) if amd else None
    drafting = "--dmtp5" in args and not _amd_apu(cfg) and not cfg.get("unified")
    if drafting and "--dmtp5" not in mine and str(cfg.get("backend") or "").lower() != "sycl":
        card = _lead_card(cfg, amd)
        if _card_identifiable(card) and nemochonk_family.draft_arch(card, cfg.get("backend") or "cuda") is None:
            args = _drop(args, "--dmtp5")             # a card whose engine does not draft with DMTP-5 (a 0.2.35 opt-in on a 3090 OOMed): the shard is not loaded, the start says so
            drafting = False
            print(f"[strata] {nemochonk_family.DRAFT_NOT_ON_THIS_CARD_WORDS}", flush=True)
    vision_gpu = "--vision" in args and _flag_value(args, "--vision-mode") != "cpu" and (_vision_device_cfg(cfg) or "gpu") != "cpu"
    # Batched ncx never allocates speculative history after READY.
    single = (_flag_value(args, "--parallel") or _flag_value(args, "--batch") or "1") == "1"
    hold = 0.0
    if drafting:
        hold = nemochonk_family.drafting_hold_gib(vision_gpu)
    elif single and vision_gpu and not _amd_apu(cfg) and not cfg.get("unified"):
        hold = _plain_vision_hold(cfg, args, model, amd, hip_names=hip_names) if hip_names is not None else _plain_vision_hold(cfg, args, model, amd)
    headless = _is_headless(cfg, environ)
    display_floor = (profile == "performance" and not headless and _has_linux_display(cfg, environ) and reserve_mib is None and not apu and not _amd_apu(cfg) and not cfg.get("unified"))
    work_vram = profile == "work" and not headless and reserve_mib is None and not apu and not _amd_apu(cfg) and not cfg.get("unified")
    if (reserve_mib or work_vram or display_floor or hold) and "--vram-gib" not in args and not apu and str(cfg.get("backend") or "").lower() != "sycl":
        cards = _gpu_indices(cfg)
        lead_gib = _card_gib(cards[0], amd, hip_names=hip_names) if hip_names is not None else _card_gib(cards[0], amd)
        eff_reserve = reserve_mib if reserve_mib is not None else (
            nemochonk_family.vram_reserve_mib(profile, lead_gib, headless=headless, display_floor=display_floor)
            if (work_vram or display_floor) and lead_gib else None
        )
        lead = nemochonk_family.vram_cap_gib(lead_gib, eff_reserve, hold)
        if lead:
            # #10660: --vram-gib already reflects the VRAM reserve; strip --vram-reserve-mib so ncx does not subtract it twice.
            args = _drop(args, "--vram-reserve-mib")
            args = [*args, "--vram-gib", f"{lead:g}"]
            if len(cards) > 1 and "--vram-gib1" not in args:
                sec_gib = _card_gib(cards[1], amd, hip_names=hip_names) if hip_names is not None else _card_gib(cards[1], amd)
                sec_reserve = reserve_mib if reserve_mib is not None else (
                    nemochonk_family.vram_reserve_mib(profile, sec_gib, headless=headless, display_floor=display_floor)
                    if (work_vram or display_floor) and sec_gib else None
                )
                second = nemochonk_family.vram_cap_gib(sec_gib, sec_reserve)
                if second:
                    args = [*args, "--vram-gib1", f"{second:g}"]
    if (single and "--kv-resident" not in args and "--kv-grow" not in args
            and cfg.get("kv_resident") != 0 and not _amd_apu(cfg) and not cfg.get("unified")):
        try:
            ctx_val = int(_flag_value(args, "--ctx") or nemochonk_family.DEFAULT_CONTEXT)
        except ValueError:
            ctx_val = nemochonk_family.DEFAULT_CONTEXT
        if ctx_val >= 131072:
            cards = _gpu_indices(cfg)
            lead_gib = _card_gib(cards[0], amd, hip_names=hip_names) if hip_names is not None else _card_gib(cards[0], amd)
            if lead_gib:
                from strata_control import nemochonk_fit
                auto_kr = nemochonk_fit.auto_kv_resident_cells(lead_gib, ctx_val, unified=False,
                                                               kv_grow=True if "--kv-grow" in args else None,
                                                               backend=str(cfg.get("backend") or "cuda").lower(),
                                                               kv=_flag_value(args, "--kv"))
                if auto_kr is not None and auto_kr > 0:
                    args = [*args, "--kv-resident", str(auto_kr)]
    return args


ENGINE_FLAGS_GGUF_RESERVE = "--vram-reserve-gb"
PARALLEL_MAX = 8


def _cuda_auto_peer_pool(cfg: dict, cards: list[int]) -> bool:
    """L16B / #12887: on CUDA with >= 2 discrete GPUs and >= 36 GiB combined VRAM on a non-`vram` tier,
    enable `--peer-pool` automatically even on migrated run-configs that do not yet carry `peer_pool: True`."""
    if cfg.get("peer_pool") is False:
        return False
    if cfg.get("peer_pool") is True:
        return True
    if str(cfg.get("nemochonk_tier") or "").strip().lower() == "vram":
        return False
    try:
        vrams = [v for idx in cards[:2] if (v := _card_gib(idx, False)) is not None]
    except Exception:  # noqa: BLE001
        return False
    return len(vrams) >= 2 and sum(vrams) >= 36.0


def _peer_pool_args(args: list[str], cfg: dict, overrides: list[str] | tuple[str, ...] = (), *, slots: int = 1) -> list[str]:
    """Multi-GPU NemoChonk ncx peer flag reconciliation (#12841, #12880, #12887):
    - Device number is ALWAYS a logical visible ordinal (serve sets CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES
      from ordered_gpus with Main first), so 1 is the peer card regardless of physical nvidia-smi indices.
    - On 1 GPU: drop stale non-override --peer-device / --peer-pool left from an earlier multi-GPU config.
    - On 2+ discrete CUDA/HIP GPUs (single-slot): normalize any stale non-override physical --peer-device N -> 1,
      or emit --peer-device 1 when absent and neither --peer-auto, --layer-split, nor --tp 2/auto is active.
    - On 2+ CUDA GPUs with >= 36 GiB combined VRAM (non-`vram` tier, or explicit peer_pool=True) and on HIP:
      also emit --peer-pool so migrated configs never leave GPU1 empty."""
    model = next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--model"), "")
    if not _is_ncx_model(model):
        return args
    backend_l = str(cfg.get("backend") or "cuda").lower()
    if backend_l == "metal" or cfg.get("unified") or _amd_apu(cfg):
        return args
    override_flags = {str(a) for a in overrides if str(a).startswith("--")}
    cards = _gpu_indices(cfg)
    if len(cards) < 2:
        out = list(args)
        if "--peer-device" not in override_flags and "--peer-device" in out:
            out = _drop(out, "--peer-device")
        if "--peer-pool" not in override_flags and "--peer-pool" in out:
            out = [a for a in out if a != "--peer-pool"]
        return out
    tp_val = (_flag_value(args, "--tp") or "").strip().lower()
    out = list(args)
    if "--peer-device" in out:
        if "--peer-device" not in override_flags:
            pi = out.index("--peer-device") + 1
            if pi < len(out) and not out[pi].startswith("--") and out[pi] != "1":
                out[pi] = "1"
        if (slots == 1 and "--peer-pool" not in out and "--layer-split" not in out
                and tp_val not in ("2", "auto", "on")
                and (backend_l in ("hip", "rocm") or (backend_l == "cuda" and _cuda_auto_peer_pool(cfg, cards)))):
            out.append("--peer-pool")
        return out
    if (slots > 1 or "--peer-auto" in out or "--peer-pool" in out or "--layer-split" in out
            or tp_val in ("2", "auto", "on")):
        return out
    if backend_l in ("hip", "rocm") or (backend_l == "cuda" and _cuda_auto_peer_pool(cfg, cards)):
        return [*out, "--peer-device", "1", "--peer-pool"]
    if backend_l == "cuda":
        return [*out, "--peer-device", "1"]
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Merge saved engine arguments with explicit overrides and the slot count.
    The caller adds --serve. Resolve the drafter before computing memory reserves."""
    from strata_control import user_args
    args = [str(a) for a in cfg["args"] if str(a) != "--serve"]
    mine = user_args.capture(cfg)
    if mine:
        args = [str(a) for a in user_args.merge(args, mine) if str(a) != "--serve"]
    # The saved card numbers are physical indices. ncx sees only those cards through
    # CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES, so a two-card peer is ordinal 1.
    # Reconcile a saved peer argument after the person changes the card selection.
    selected = cfg.get("gpu")
    ncx_peer = ("--peer-device" in args and _is_ncx_model(_flag_value(args, "--model") or "")
                and str(cfg.get("backend") or "cuda").lower() in ("cuda", "hip", "rocm"))
    if ncx_peer and isinstance(selected, (list, tuple)) and len(selected) == 2:
        pi = args.index("--peer-device")
        if pi + 1 < len(args) and not args[pi + 1].startswith("--"):
            args[pi + 1] = "1"
    elif ncx_peer and (isinstance(selected, int) or isinstance(selected, (list, tuple)) and len(selected) <= 1):
        args = _drop(args, "--peer-device")
        args = [a for a in args if a != "--peer-pool"]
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
        if pw_val and pw_val.isdigit() and int(pw_val) > 0 and "--cpu-threads" not in args:
            args += ["--cpu-threads", pw_val]
    overrides = [str(a) for a in mine]
    args = _pack_keys(args, cfg, overrides)
    sycl = str(cfg.get("backend") or "").lower() == "sycl"
    if sycl:
        # ncsy uses tagged GEN requests, with its own limit and flag precedence.
        slots = cfg.get("parallel")
        if type(slots) is int and slots > 1 and "--parallel" not in args:
            args.extend(["--parallel", str(min(slots, PARALLEL_MAX))])
    else:
        # --batch and --parallel are aliases. A saved engine flag can outlive
        # a change in the app, but an explicit user override wins over both.
        def slot_flag(argv):
            for group in reversed(user_args.groups(argv)):
                if group[0] in ("--parallel", "--batch"):
                    return group[1] if len(group) == 2 else ""
            return None

        explicit = slot_flag(overrides)
        slots = cfg.get("parallel")
        if explicit is None and slots is None:
            explicit = slot_flag(args)
        if explicit is not None:
            try:
                slots = int(explicit)
            except ValueError:
                slots = 0
        if slots is None:
            slots = 1
        if type(slots) is not int or slots not in nemochonk_family.PARALLEL_CHOICES:
            raise ValueError(f"NemoChonk --parallel must be between 1 and {nemochonk_family.PARALLEL_MAX}")
        args = _drop(_drop(args, "--parallel"), "--batch")
        if slots > 1:
            multi = any(g[0] in ("--peer-device", "--peer-auto", "--peer-pool")
                        or (g[0] == "--gpus" and g[1:] != ["1"])
                        or (g[0] == "--gpu-ids" and (len(g) != 2 or not g[1].isdigit()))
                        for g in user_args.groups(args))
            if (str(cfg.get("backend") or "cuda").lower() != "cuda" or not _is_ncx_model(_flag_value(args, "--model") or "")
                    or multi or len(_gpu_indices(cfg)) != 1 or cfg.get("gpu") == []
                    or cfg.get("unified") or cfg.get("unified_gb") or cfg.get("uma")):
                raise ValueError("NemoChonk --parallel needs an ncx pack on one NVIDIA GPU")
            if "--no-kv-grow" in args or int(_flag_value(args, "--kv-resident") or 0) > 0:
                raise ValueError("NemoChonk --parallel requires growing GPU KV. Remove --no-kv-grow and --kv-resident or use one request.")
            args.extend(["--parallel", str(slots)])
            # Reserve memory for the active contexts only. Leave the saved drafter choice intact.
            args = _drop(_drop(args, "--dmtp5"), "--spec")
            if announce:
                print(f"[strata] NemoChonk runs up to {slots} text requests together. "
                      "Drafting is off. Conversation parking is off by default.", flush=True)
        args = _peer_pool_args(args, cfg, overrides, slots=slots)
    out = memory_args(args, cfg, overrides, exe=exe)
    # #11095 / #11110: shape engines do not accept --prompt-cache-spread.
    out = [a for a in out if a != "--prompt-cache-spread"]
    if announce and (sycl or slots == 1):
        note = drafting_default_note(cfg, out, exe=exe)
        if note:
            print(f"[strata] {note}", flush=True)
    return out


def drafting_default_note(cfg: dict, args: list[str], *, exe: str | None = None) -> str:
    """One line for a start (the app's Load, a plain `serve`) of a pack installed by 0.2.35, before drafting was a default (0.2.35.1, nemochonk_family.default_dmtp5): the card would draft but
    no DMTP5 shard is named, so it starts plain and says so.  "" when it drafts, was turned off (the app's mtp false), on a Mac, a community GGUF, or when the card cannot be read."""
    try:
        backend = str(cfg.get("backend") or "cuda").lower()
        if backend == "metal" or cfg.get("mtp") is False or cfg.get(nemochonk_family.DMTP5_CONFIG_KEY) or "--dmtp5" in args:
            return ""
        model = next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--model"), "")
        if not _is_ncx_model(model):
            return ""
        unified = _amd_apu(cfg) or bool(cfg.get("unified") or cfg.get("unified_gb") or cfg.get("uma"))
        amd = backend in ("hip", "rocm")
        hip_names = _hip_names_for(cfg, exe) if (amd and not unified) else None
        card = None if unified else _lead_card(cfg, amd=amd)
        vram = None if unified else (_card_gib(_gpu_indices(cfg)[0], amd, hip_names=hip_names) if hip_names is not None else _card_gib(_gpu_indices(cfg)[0], amd))
        return nemochonk_family.DRAFT_NOT_DOWNLOADED_WORDS if nemochonk_family.default_dmtp5(backend, card, unified, vram_gib=vram) else ""
    except Exception:  # noqa: BLE001 - a line, never a reason not to start
        return ""


def ready_window(cfg: dict | None) -> float | None:
    """The READY window of a start when the config names none ("engine_ready_s" wins): 1800 s."""
    return None if isinstance(cfg, dict) and cfg.get("engine_ready_s") is not None else READY_WINDOW_S


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def parse_stat(line: str) -> dict:
    """`STAT k=v ...` -> {k: float} for the keys it knows (the engine prints no STAT line today; a later one may)."""
    out: dict = {}
    for tok in str(line).split()[1:]:
        key, eq, value = tok.partition("=")
        if eq and key in STAT_KEYS:
            try:
                out[key] = float(value)
            except ValueError:
                pass
    return out


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer.  min_p is supported."""
    if getattr(engine, "nemochonk_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if not isinstance(req, dict):
        return
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])
    v = req.get("repetition_penalty")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 1.0:
        raise ValueError(REFUSED["repetition_penalty"])
    for key in ("frequency_penalty", "presence_penalty"):
        v = req.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 0.0:
            raise ValueError(REFUSED[key])


def literal_tags(tokenizer) -> list[str]:
    """The texts of this family's tagged tokens that are not special: none (every tag is a control token; the placeholders are plain text)."""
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


def _experts(info: dict) -> tuple[int | None, int | None]:
    """`vram_experts=A/B` of the INFO line -> (A, B)."""
    got = str(info.get("vram_experts") or "")
    a, _, b = got.partition("/")
    try:
        return int(a), int(b)
    except ValueError:
        return None, None


def stats_view(info: dict | None, last: dict | None, stat: dict | None, totals: dict | None = None, args=None) -> dict:
    """The facts for `/metrics` and `/v1/status`: what the engine said at its start (INFO) and what its last request measured (DONE).  Empty-safe."""
    info, last, stat, totals = info or {}, last or {}, stat or {}, totals or {}
    in_vram, total = _experts(info)
    offered, accepted = totals.get("drafts_offered") or 0, totals.get("drafts_accepted") or 0
    hits, lookups = last.get("hits"), last.get("lookups")
    return {
        "gpus": info.get("gpus"),
        "experts": {"vram": in_vram, "total": total, "vram_share": round(in_vram / total, 3) if in_vram is not None and total else None},
        "drafting": {"on": str(info.get("mtp")) == "1", "acceptance": stat.get("spec_accept"), "tokens_per_verify": stat.get("tok_per_verify"),
                     "drafts_accepted_total": accepted, "drafts_offered_total": offered, "acceptance_total": round(accepted / offered, 3) if offered else None},
        "images": None if info.get("images") is None else str(info.get("images")) == "1",
        "last_request": {
            "expert_hits": hits, "expert_lookups": lookups,
            "expert_hit_rate": stat.get("expert_hit_rate") if stat.get("expert_hit_rate") is not None else (round(hits / lookups, 3) if lookups else None),
            "decode_tok_s": stat.get("decode_tps"), "prefill_tok_s": stat.get("prefill_tps"),
            "spec_accept": stat.get("spec_accept"), "tokens_per_verify": stat.get("tok_per_verify"),
        },
    }
