"""The NemoChonk-Nano-95B-A7B engine as serve sees it: another engine program (`strata-nemochonk`) behind the same `--serve` line protocol, with its own short list of arguments.

THIS MODULE'S DOCSTRING AND tools/nemochonk_mock_engine.py ARE THE CONTRACT the real engine implements (lane nc-cuda and the other backends).  Today the engine of the integration pack has an
HTTP server only (`strata-nemochonk serve --port N`, its own tokenizer and chat code in C++).  Strata's serve talks to every engine over the line protocol below instead: the PYTHON side owns text <->
ids (tools/nemochonk_tokenizer.py: the Tekken v15 split, the pack's own chat template, reasoning effort, tool-call spelling: serve/nemochonk_dialect.py), the program takes token ids and gives token ids.
Why: one tokenizer for the Terminal, the app and the API routes (OpenAI chat, Anthropic messages, Responses), the same prompt-reuse rules, the same cancel / stats path as every other family.

  start:    strata-nemochonk --serve --model FILE.strata [--dmtp5 FILE] [--vision FILE] [--tokenizer tekken.json] [--max-context N] [--kv fp8|k8v4|bf16] [--tier auto|vram|hybrid|nvme]
            [--tier-pool on|off|auto|N] [--kv-host SIZE|auto] [--kv-pool on|full|N] [--max-running N] [--ep 1|2|4] [--prefix-cache-mib N] [--sam-draft on|off] [--script-filter off|auto|strict]
            [--thinking-max-codeblocks N] [--vram-elastic] [--peer-ampere] [--expert-profile-save FILE] [--threads N]
            `--serve` means THIS protocol on stdin / stdout.  The HTTP server stays a different word (`serve`, with `--port`), because the launcher always puts `--serve` first.
  facts:    strata-nemochonk --info FILE.strata --kv      one line, no GPU, no model load (reads Section 0):
            arch=nemochonk layers=72 vocab=262144 drafter=dmtp5|none images=0|1 [vision=gpu|cpu] tiers=vram,hybrid,nvme [dmtp5=1] [ep=1,2,4]
  stdout:   INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda|hip|metal|sycl model=F layers=72 vocab=262144 chunk=N session_reuse=1 tier=vram|hybrid|nvme kv=fp8
                 experts_vram=N experts_ram=N experts_ssd=N dyn_slots=N lookahead_k=N prefetch=0|1 spec=dmtp5|off images=0|1 [vision=gpu|cpu]       (key=value facts; any may be absent)
            READY <max_ctx> stop                                               (after the load; `stop` = the engine honours a STOP line mid-request)
            per request:  [IMG <i> <n_embeddings>]  [RESUME n]  PP <done> <total> <ms> <tok/s>  (T <id>)...  [STAT k=v ...]  DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
                          <drafts_accepted> <drafts_offered> <reused> <expert_hits> <expert_lookups>       finish = stop | length | cancel | nonfinite;   ERR <text> on a refused request.
            STAT keys: prefetch_hit h2d_mb_per_tok ssd_mb_per_tok decode_tps prefill_tps spec_accept tok_per_verify spec_k expert_hit_rate
  stdin:    GEN <max_new> [temperature=T] [top_p=P] [top_k=K] [min_p=M] [seed=S] [image=<path>]... <id>,<id>,...,<id>      (every key optional; an unknown key is `ERR unsupported key X`)
            STOP        cancel the request now (finish=cancel);   QUIT   end the program.
            Absent temperature = greedy.  Serve applies the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005) to a request that names none, and never sends a repetition / frequency /
            presence penalty (refused with a 400 here).  The prompt ids come from the pack's chat template: <s> and every control token are in them already; serve never adds a BOS.
  pictures: one [IMG] id (10) per picture in the ids and one `image=<path>` key per picture in prompt order (spaces %20, % as %25); the engine reads the file, resizes it (Pixtral, patch 14, merge 2),
            encodes it, expands the [IMG] to its patch embeddings (+ [IMG_BREAK] 12 per row, [IMG_END] 13) and answers `IMG <i> <n>` per picture before the first PP; `ERR image: ...` on a failure.
            Pictures need `--vision FILE` and `images=1` in the INFO line; an engine without them starts without the option (one log line) and a picture request is a 400.
  ids:      <s> 1, </s> 2 (the stop id), [INST] 3, [/INST] 4, [AVAILABLE_TOOLS] 5/6, [TOOL_RESULTS] 7/8, [TOOL_CALLS] 9, [IMG] 10, [SYSTEM_PROMPT] 17/18, [ARGS] 32, [THINK] 34, [/THINK] 35,
            [MODEL_SETTINGS] 36/37 (the model's own tekken.json; NOT the integration pack's table).  The engine's guards (script guard, thinking guard, DMTP-5 drafts) resolve them by NAME.
  one request at a time (no `--batch` window yet); a request that continues the previous one re-reads only its new tokens (`RESUME n` = the reused prefix).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ARCH = "nemochonk"
EXE_PREFIX = "strata-nemochonk"
REFERENCE = "component:strata-nemochonk"
#: the id that ends a reply: </s> 2
END_TEXTS = ("</s>",)
#: the model ids a client may ask for (the run config's model_name is the build's: nemochonk-nano-95B-a7b-ultra / -compact)
MODEL_IDS = ("nemochonk-nano-95b-a7b", "nemochonk-nano-95b-a7b-ultra", "nemochonk-nano-95b-a7b-compact", "nemochonk", "nemochonk-nano-95b-a7b-preview")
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
_PROBES: dict = {}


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
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_nemochonk_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_nemochonk_model_path(path) -> bool:
    """True when a model path names a NemoChonk-Nano-95B-A7B `.strata` pack (a build; the companion shards are not models)."""
    from strata_control import nemochonk_family as fam
    return fam.is_nemochonk_model_path(path) and not fam.is_companion_path(path)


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


def parse_info(text: str) -> dict:
    """The key=value facts of `strata-nemochonk --info FILE --kv`'s line (arch=nemochonk layers=72 vocab=262144 drafter=dmtp5 images=1 tiers=vram,hybrid,nvme); {} when there is none."""
    for line in str(text or "").splitlines():
        if line.startswith("arch="):
            return dict(p.split("=", 1) for p in line.split() if "=" in p)
    return {}


def probe(exe: str | None, args: list, cfg: dict | None = None, timeout: float = 30.0) -> dict | None:
    """What the engine program says it can do: `exe --info <model file> --kv` (no graphics card, no model load: it reads Section 0).  None when it cannot be asked (not a file, an older program
    with no --kv, a failure): the caller then assumes the plain engine.  Asked once per program file and model."""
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


NO_DMTP5_NOTE = "NemoChonk-Nano-95B-A7B: this engine does not take the DMTP5 drafter (no `dmtp5=1` in its --info --kv line), so it starts without it"
NO_DMTP5_FILE_NOTE = "NemoChonk-Nano-95B-A7B: the DMTP5 drafter {path} is not there, so it starts without it"
NO_IMAGES_NOTE = "NemoChonk-Nano-95B-A7B: this engine does not read pictures yet, so it starts without the Vision shard"
NO_IMAGES_REPLY = ("this NemoChonk-Nano-95B-A7B engine does not read images yet; send the text of the picture, or update Strata (an engine that reads images says images=1 at its start)")


def encode_path(path) -> str:
    """A file path as the protocol's `image=` value: it ends at the next space, so a space is %20 and a percent sign %25 (the engine decodes the same two)."""
    return str(path).replace("%", "%25").replace(" ", "%20")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order, for the engine to read (the form of Hy4's: serve/hy4_kind.write_images, with a folder of its own)."""
    import tempfile
    from serve import hy4_kind
    return hy4_kind.write_images(sources, load, normalize, cancel, folder or Path(tempfile.gettempdir()) / "strata-nemochonk-images")


def _vision_args(args: list, exe, cfg, announce: bool) -> list:
    """`--vision FILE` stays in the arguments only when the engine says it reads pictures (`--info FILE --kv`: images=1): an engine that cannot starts without it, with one log line, never a
    failed start."""
    if "--vision" not in args:
        return args
    info = probe(exe, args, cfg) if exe else None
    if (info or {}).get("images") == "1":
        return args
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


def has_dmtp5(info: dict | None) -> bool:
    """Does the engine say it takes the DMTP5 drafter: `dmtp5=1` in its `--info FILE --kv` line."""
    return str((info or {}).get("dmtp5")) == "1"


def _dmtp5_args(args: list, exe, cfg, announce: bool) -> list:
    """The run config's `nemochonk_dmtp5` (the drafter's path, written by setup / the launcher) becomes `--dmtp5 FILE`: only when the file is there and the engine says it takes it; a `--dmtp5` the
    person wrote by hand is theirs and stays (no second one).  A legacy engine with no `--info --kv` answer is given the flag as the config says (the plain engine of the pack takes it)."""
    path = (cfg or {}).get("nemochonk_dmtp5")
    if not path or "--dmtp5" in args:
        return args
    if not Path(str(path)).is_file():
        if announce:
            print("[strata] " + NO_DMTP5_FILE_NOTE.format(path=path), flush=True)
        return args
    info = probe(exe, args, cfg) if exe else None
    if info is not None and not has_dmtp5(info):
        if announce:
            print(f"[strata] {NO_DMTP5_NOTE}", flush=True)
        return args
    return [*args, "--dmtp5", str(path)]


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a NemoChonk start: the config's (the launcher wrote --model, --max-context, --kv, --tier, --max-running, --kv-host, --ep ...), the options the person set by hand over
    them, `--pool-workers N` as `--threads N`, the DMTP5 drafter and the Vision shard when the engine takes them, and nothing else.  `--serve` is put first by the caller."""
    from strata_control import user_args
    args = [str(a) for a in cfg["args"] if str(a) != "--serve"]
    mine = user_args.capture(cfg)
    if mine:
        args = [str(a) for a in user_args.merge(args, mine) if str(a) != "--serve"]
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
    return _dmtp5_args(args, exe, cfg, announce)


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


def stats_view(info: dict | None, last: dict | None, stat: dict | None, totals: dict | None = None, args=None) -> dict:
    """The memory-tier facts for `/metrics` and `/v1/status`: what the engine said at its start (INFO) and what its last request measured (DONE, STAT).  Empty-safe."""
    info, last, stat, totals = info or {}, last or {}, stat or {}, totals or {}
    offered, accepted = totals.get("drafts_offered") or 0, totals.get("drafts_accepted") or 0
    hits, lookups = last.get("hits"), last.get("lookups")
    return {
        "tier": info.get("tier"),
        "kv": info.get("kv"),
        "experts": {"vram": info.get("experts_vram"), "ram": info.get("experts_ram"), "ssd": info.get("experts_ssd"), "dyn_slots": info.get("dyn_slots")},
        "lookahead_k": info.get("lookahead_k"),
        "spec": info.get("spec"),
        "drafting": {"on": str(info.get("spec")) == "dmtp5", "acceptance": stat.get("spec_accept"), "tokens_per_verify": stat.get("tok_per_verify"), "k": stat.get("spec_k"),
                     "drafts_accepted_total": accepted, "drafts_offered_total": offered, "acceptance_total": round(accepted / offered, 3) if offered else None},
        "images": None if info.get("images") is None else str(info.get("images")) == "1",
        "vision": info.get("vision"),
        "last_request": {
            "lookahead_hit_rate": stat.get("prefetch_hit"),
            "expert_hits": hits, "expert_lookups": lookups,
            "expert_hit_rate": stat.get("expert_hit_rate") if stat.get("expert_hit_rate") is not None else (round(hits / lookups, 3) if lookups else None),
            "h2d_mb_per_tok": stat.get("h2d_mb_per_tok"), "ssd_mb_per_tok": stat.get("ssd_mb_per_tok"),
            "decode_tok_s": stat.get("decode_tps"), "prefill_tok_s": stat.get("prefill_tps"),
            "spec_accept": stat.get("spec_accept"), "tokens_per_verify": stat.get("tok_per_verify"),
        },
    }
