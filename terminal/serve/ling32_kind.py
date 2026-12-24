"""The Ling-3.2-Air engine as serve sees it: another engine program (`strata-ling32`) behind the same `--serve` line protocol, with its own short list of arguments.

The program takes token ids and gives token ids (the chat template, the tokenizer, the thinking switch and the tool-call spelling are all on this side, serve/ling32_dialect.py),
and takes none of the Flash-Next flags serve adds to a Qwen start (the drafter's flags, the card-fit rules, `--vram-reserve-mib`, `--resident-budget-gib`, `--batch`, the expert
profile, the saved tuning): it refuses a flag it does not know.  So for this engine `engine_args` returns the config's own arguments (the launcher wrote the fast path, the tier,
the budgets and the opt-in switches into them) and every step that would rewrite them is skipped by one test, `is_ling32(cfg)`: a config of any other engine takes exactly the path
it took before.

The protocol is Hy4's (engine/src/hy4flash/run/hy4_serve.hip.h) plus what a tiered engine adds:
    INFO engine=strata-ling32-serve-0 arch=ling32 backend=cuda model=F layers=42 vocab=157184 chunk=N session_reuse=1 tier=A|B|C vram_ranks=N ram_ranks=N ssd_ranks=N dyn_slots=N
         lookahead_k=N prefetch=0|1 turbo_ssd=0|1 spec=off|mtp images=0
    READY <max_ctx> stop
    per request:  [RESUME n]  PP <done> <total> <ms> <tok/s>  T <id> ...  STAT prefetch_hit=<0..1> h2d_mb_per_tok=<x> ssd_mb_per_tok=<x> decode_tps=<x> prefill_tps=<x> [spec_accept=<x> tok_per_verify=<x>]
                  DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> <drafts_accepted> <drafts_offered> <reused> <hits> <lookups>
    GEN keys the engine takes: temperature top_p top_k seed (and `thinking=`, ignored); anything else is `ERR unsupported key X`.

Pictures (L32-VISION, the Hy4 form): the engine started with `--vision <Ling-3.2-Air-Vision.strata>` says `images=1 vision=cpu|gpu` in its INFO line (`--info FILE --kv`: images=1).  A
request with pictures writes each one to a file (serve/ling32_kind.write_images: normalised, upright, one unique name per request, deleted after the request) and sends one
`image=<path>` key per picture in prompt order (spaces as %20, % as %25) with ONE <|image_pad|> in the ids per picture, exactly as the template renders it
(`<|vision_start|><|image_pad|><|vision_end|>`); the engine reads the file, resizes it, encodes it, expands the pad to its embeddings and adds the newline the model's processor puts after
<|vision_end|>.  It answers `IMG <i> <n_embeddings>` per picture before the first PP, or `ERR image: ...`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ARCH = "ling32"
EXE_PREFIX = "strata-ling32"
REFERENCE = "component:strata-ling32"
#: the ids that end a reply: <|role_end|> 156895 (config eos_token_id) and <|endoftext|> 156892 (pad)
END_TEXTS = ("<|role_end|>", "<|endoftext|>")
#: what the engine refuses to do for a request, with the reason a client reads (400 before anything is sent)
REFUSED = {"logprobs": "logprobs: not supported by the Ling-3.2-Air engine",
           "logit_bias": "logit_bias: not supported by the Ling-3.2-Air engine",
           "min_p": "min_p: not supported by the Ling-3.2-Air engine (it samples with temperature, top_p, top_k and seed)",
           "repetition_penalty": "repetition_penalty: not supported by the Ling-3.2-Air engine",
           "frequency_penalty": "frequency_penalty: not supported by the Ling-3.2-Air engine",
           "presence_penalty": "presence_penalty: not supported by the Ling-3.2-Air engine"}
#: the START wait for a tiered load: the store fills (the card's hot experts, the pinned RAM) before READY.  A Mode A load is 1-2 minutes, B and C fill a store first.  Serve's READY
#: deadline moves with every sign of life (the engine's log, bytes read), these are the windows (seconds) used when the config says none ("engine_ready_s").
READY_WINDOW_S = 1800.0
#: the keys of the STAT line, as the numbers they are
STAT_KEYS = ("prefetch_hit", "h2d_mb_per_tok", "ssd_mb_per_tok", "decode_tps", "prefill_tps", "spec_accept", "tok_per_verify", "spec_k")
INFO_INT_KEYS = ("vram_ranks", "ram_ranks", "ssd_ranks", "dyn_slots", "lookahead_k", "layers", "vocab", "chunk")
_PROBES: dict = {}


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_ling32(cfg: dict | None) -> bool:
    """A run config for the Ling-3.2-Air engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_ling32_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_ling32_model_path(path) -> bool:
    """True when a model path names a Ling-3.2-Air `.strata` file (even if the run config's arch/exe was miswritten)."""
    name = _base(path)
    return name.startswith("ling-3.2-air") and name.endswith(".strata")


def thinking_default(cfg: dict | None) -> str:
    """"on" or "off": what a request that names no thinking level gets.  The launcher's `--thinking on|off` writes cfg["thinking"]; off is the family's default (P1: the
    template itself turns thinking ON when the variable is missing, so serve always passes it)."""
    from strata_control import ling32_family
    word = str((cfg or {}).get("thinking") or ling32_family.DEFAULT_THINKING).strip().lower()
    return "on" if word in ("on", "true", "1", "yes", "high") else "off"


def config_effort(cfg: dict | None) -> str | None:
    """The thinking level of requests that name none, in serve's words (`Service.config_effort`): the config's own `reasoning_effort` when it has one, else the family's
    default from `thinking`: "none" (off) or "high" (on)."""
    if isinstance(cfg, dict) and cfg.get("reasoning_effort") is not None:
        return None                              # the generic path reads it
    return "high" if thinking_default(cfg) == "on" else "none"


def parse_info(text: str) -> dict:
    """The key=value facts of `strata-ling32 --info FILE --kv`'s line (arch=ling32 layers=42 vocab=157184 drafter=none images=0 tiers=A,B,C); {} when there is none."""
    for line in str(text or "").splitlines():
        if line.startswith("arch="):
            return dict(p.split("=", 1) for p in line.split() if "=" in p)
    return {}


def probe(exe: str | None, args: list, cfg: dict | None = None, timeout: float = 30.0) -> dict | None:
    """What the engine program says it can do: `exe --info <model file> --kv` (no graphics card, no model load: it reads Section 0).  None when it cannot be asked (not a file, an
    older program with no --kv, a failure): the caller then assumes the plain engine.  Asked once per program file and model."""
    import subprocess
    model = next((args[i + 1] for i, a in enumerate(args) if a in ("--model", "--native") and i + 1 < len(args)), None)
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
    from strata_control.engine_component import family_args
    env = quiet_crash_env(dict(os.environ))
    dirs = [d for d in ((cfg or {}).get("lib_dirs") or []) if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), *family_args(exe, "ling32"), "--info", str(model), "--kv"], capture_output=True, text=True, errors="replace", timeout=timeout, env=env, cwd=str(Path(str(exe)).parent))
        info = parse_info(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        info = None
    _PROBES[key] = info or None
    return _PROBES[key]


NO_MTP_NOTE = "Ling-3.2-Air: this engine does not take the MTP sidecar (no `mtp` in its --info --kv line), so it starts without it"
NO_MTP_FILE_NOTE = "Ling-3.2-Air: the MTP sidecar {path} is not there, so it starts without it"
NO_IMAGES_NOTE = "Ling-3.2-Air: this engine does not read pictures yet, so it starts without the Vision shard"
NO_IMAGES_REPLY = ("this Ling-3.2-Air engine does not read images yet; send the text of the picture, or update Strata (an engine that reads images says images=1 at its start)")


def encode_path(path) -> str:
    """A file path as the protocol's `image=` value: it ends at the next space, so a space is %20 and a percent sign %25 (the engine decodes the same two)."""
    return str(path).replace("%", "%25").replace(" ", "%20")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order, for the engine to read (the form of Hy4's: serve/hy4_kind.write_images, with a folder of its own)."""
    import tempfile
    from serve import hy4_kind
    return hy4_kind.write_images(sources, load, normalize, cancel, folder or Path(tempfile.gettempdir()) / "strata-ling32-images")


def _vision_args(args: list, exe, cfg, announce: bool) -> list:
    """`--vision FILE` (and `--vision-device`) stay in the arguments only when the engine says it reads pictures (`--info FILE --kv`: images=1): an engine that cannot starts
    without them, with one log line, never a failed start."""
    if "--vision" not in args:
        return args
    info = probe(exe, args, cfg) if exe else None
    if (info or {}).get("images") == "1":
        from strata_control import ling32_family
        backend = (cfg or {}).get("backend") or ("metal" if sys.platform == "darwin" else "")
        return ling32_family.with_pixel_cap(args, backend, engine_vision=(info or {}).get("vision"))            # a CPU-encoder backend downscales a big picture to about 1 MP (its cost grows with the patches squared)
    out, i = [], 0
    while i < len(args):
        if args[i] in ("--vision", "--vision-device", "--vision-max-pixels"):
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    if announce:
        print(f"[strata] {NO_IMAGES_NOTE}", flush=True)
    return out


def has_mtp(info: dict | None) -> bool:
    """Does the engine say it takes the MTP sidecar: `mtp=1` in its `--info FILE --kv` line."""
    return str((info or {}).get("mtp")) == "1"


def has_mtp_auto(info: dict | None) -> bool:
    """Does the engine decide about the sidecar itself: `mtp_auto=1` in its `--info FILE --kv` line (`--mtp-auto FILE`)."""
    return str((info or {}).get("mtp_auto")) == "1"


NO_MTP_AUTO_NOTE = ("Ling-3.2-Air: this engine cannot decide about the MTP sidecar by itself (no `mtp_auto` in its --info --kv line) and the plan is not tier A, where it surely pays, so it starts "
                    "without it; `--mtp on` forces it")


def _mtp_args(args: list, exe, cfg, announce: bool) -> list:
    """The run config's `ling32_mtp` (the sidecar's path, written by setup / the launcher's `--mtp on`) becomes `--mtp FILE --spec mtp --spec-adaptive` (and `--spec-block K` when the config
    names a ceiling): only when the file is there and the engine says it takes it; a `--spec` the person wrote by hand is theirs and stays (no second one).  The flags are not kept in the
    config's arguments: Control reads `--mtp <folder>` as Flash-Next's draft layer."""
    path = (cfg or {}).get("ling32_mtp")
    if not path or "--mtp" in args or "--mtp-auto" in args:
        return args
    mode = str((cfg or {}).get("ling32_mtp_mode") or "auto").lower()          # "on" forces the sidecar (--mtp FILE); "auto" (also when the key is absent) lets the engine decide (--mtp-auto FILE)
    mode = mode if mode in ("auto", "on") else "auto"
    if not Path(str(path)).is_file():
        if announce:
            print("[strata] " + NO_MTP_FILE_NOTE.format(path=path), flush=True)
        return args
    if "--spec" in args:
        return args
    from strata_control import ling32_family
    backend = str((cfg or {}).get("backend") or "cuda").lower()
    if backend not in ling32_family.MTP_ENGINE_FLAGS:
        backend = "cuda"
    info = probe(exe, args, cfg) if exe else None            # every backend answers `--info FILE --kv` with mtp=1 (the Metal program since f9fbc1d186)
    if not has_mtp(info):
        if announce:
            print(f"[strata] {NO_MTP_NOTE}", flush=True)
        return args
    flag = "--mtp"
    if mode == "auto":
        if has_mtp_auto(info):
            flag = "--mtp-auto"                                  # the engine decides after its memory plan (and measures the link in tier B)
        else:                                                    # an engine that cannot decide by itself: the sidecar only where it surely pays (tier A, one memory pool: a Mac), else none
            legacy = "ling32_mtp_mode" not in (cfg or {})        # a config written before the auto word: the sidecar was forced then, and an engine that cannot decide keeps doing that
            sure = legacy or str((cfg or {}).get("ling32_plan_tier") or "") == "A" or backend == "metal"
            if not sure:
                if announce:
                    print(f"[strata] {NO_MTP_AUTO_NOTE}", flush=True)
                return args
    out = [*args, flag, str(path), *ling32_family.MTP_ENGINE_FLAGS[backend]]
    block = (cfg or {}).get("ling32_spec_block")
    if isinstance(block, int) and not isinstance(block, bool) and 1 <= block <= 8:
        out += ["--spec-block", str(block)]
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a Ling-3.2-Air start: the config's (the launcher wrote --model, --ctx, --chunk, the fast path, --tier, the budgets, --turbo-ssd, --cpu-coexec, --map-experts),
    the options the person set by hand over them, `--pool-workers N` as `--threads N`, and nothing else.  Speculative decoding is never added here."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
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
    args = _vision_args(args, exe, cfg, announce)
    args = _mtp_args(args, exe, cfg, announce)
    # #11095 / #11110: shape engines do not accept --prompt-cache-spread.
    return [a for a in args if a != "--prompt-cache-spread"]


def ready_window(cfg: dict | None) -> float | None:
    """The READY window of a start when the config names none ("engine_ready_s" wins): 1800 s, because a tiered start fills its store before READY."""
    return None if isinstance(cfg, dict) and cfg.get("engine_ready_s") is not None else READY_WINDOW_S


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def parse_stat(line: str) -> dict:
    """`STAT prefetch_hit=0.31 h2d_mb_per_tok=212 ...` -> {"prefetch_hit": 0.31, ...} (floats; a key it does not know or a value that is not a number is left out)."""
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
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "ling32_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if not isinstance(req, dict):
        return
    v = req.get("min_p")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0.0:
        raise ValueError(REFUSED["min_p"])
    v = req.get("repetition_penalty")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 1.0:
        raise ValueError(REFUSED["repetition_penalty"])
    for key in ("frequency_penalty", "presence_penalty"):
        v = req.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 0.0:
            raise ValueError(REFUSED[key])


def literal_tags(tokenizer) -> list[str]:
    """The texts of Ling's tagged tokens that are not special (`<think>`, `</think>`, `<tool_call>`, `<arg_key>`, ...): written inside a message they stay text."""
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


def _mtp_line(spec, h2d, asked) -> str | None:
    """`mtp.line` of the status: None when no sidecar was asked for (nothing to say); else strata_control/ling32_fit.mtp_status_line."""
    if asked is None:
        return None
    from strata_control import ling32_fit
    return ling32_fit.mtp_status_line(spec, h2d, asked)


def mtp_mode_of(args) -> str | None:
    """How the sidecar was asked for in an engine's arguments: "auto" (`--mtp-auto FILE`), "on" (`--mtp FILE`, forced) or None (no sidecar asked for)."""
    args = [str(a) for a in (args or [])]
    return "auto" if "--mtp-auto" in args else "on" if "--mtp" in args else None


def stats_view(info: dict | None, last: dict | None, stat: dict | None, totals: dict | None = None, args=None) -> dict:
    """The tier facts for `/metrics` and `/v1/status`: what the engine said at its start (INFO) and what its last request measured (DONE, STAT).  Empty-safe.  `args`: the engine's arguments
    (they say whether the sidecar was asked for by `--mtp-auto` or forced by `--mtp`: `mtp.line` is the plain status line, built from `spec=` and the measured `h2d_gbps=` only)."""
    info, last, stat, totals = info or {}, last or {}, stat or {}, totals or {}
    try:
        h2d = float(info.get("h2d_gbps")) if info.get("h2d_gbps") is not None else None
    except (TypeError, ValueError):
        h2d = None
    asked = mtp_mode_of(args)
    offered, accepted = totals.get("drafts_offered") or 0, totals.get("drafts_accepted") or 0
    hits, lookups = last.get("hits"), last.get("lookups")
    return {
        "tier": info.get("tier"),
        "experts": {"vram_ranks": info.get("vram_ranks"), "ram_ranks": info.get("ram_ranks"), "ssd_ranks": info.get("ssd_ranks"), "dyn_slots": info.get("dyn_slots")},
        "lookahead_k": info.get("lookahead_k"),
        "prefetch": None if info.get("prefetch") is None else bool(int(info.get("prefetch"))),
        "turbo_ssd": None if info.get("turbo_ssd") is None else bool(int(info.get("turbo_ssd"))),
        "spec": info.get("spec"),
        "h2d_gbps": h2d,
        "mtp": {"on": str(info.get("spec")) == "mtp", "acceptance": stat.get("spec_accept"), "tokens_per_verify": stat.get("tok_per_verify"), "k": stat.get("spec_k"),
                "drafts_accepted_total": accepted, "drafts_offered_total": offered, "acceptance_total": round(accepted / offered, 3) if offered else None,
                "mode": asked, "line": _mtp_line(info.get("spec"), h2d, asked)},
        "images": None if info.get("images") is None else str(info.get("images")) == "1",
        "vision": info.get("vision"),
        "last_request": {
            "lookahead_hit_rate": stat.get("prefetch_hit"),
            "expert_hits": hits, "expert_lookups": lookups,
            "expert_hit_rate": round(hits / lookups, 3) if lookups else None,
            "h2d_mb_per_tok": stat.get("h2d_mb_per_tok"), "ssd_mb_per_tok": stat.get("ssd_mb_per_tok"),
            "decode_tok_s": stat.get("decode_tps"), "prefill_tok_s": stat.get("prefill_tps"),
            "spec_accept": stat.get("spec_accept"), "tokens_per_verify": stat.get("tok_per_verify"),
        },
    }
