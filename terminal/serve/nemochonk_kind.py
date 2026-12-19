"""The NemoChonk engine as serve sees it: the one Strata engine program (`strata` / `strata.exe`) behind the `--serve` line protocol.

NemoChonk-Nano-95B-A7B (GGUF architecture `nemochonk`) is the hybrid Mamba/GDN + full-attention stack with hyper-connections,
a sparse-attention indexer and a latent MoE of engine/include/strata/nemochonk/forward.hpp.  The runner takes token ids and
gives token ids (the chat template, the tokenizer, the effort words and the tool-call spelling are all on this side:
serve/nemochonk_dialect.py), and takes none of the Flash-Next flags serve adds to a Qwen start (the drafter's flags, the
card-fit rules, `--vram-reserve-mib`, `--resident-budget-gib`, `--batch`, the expert profile, the saved tuning): it refuses a
flag it does not know.  So for this engine `engine_args` returns the config's own arguments and every step that would
rewrite them is skipped by one test, `is_nemochonk(cfg)`: a config of any other engine takes exactly the path it took before.

The family is the model's architecture, not the program: NemoChonk is dispatched inside the one Strata engine now, so a plain
`strata.exe` says nothing on its own (`is_nemochonk_exe` needs the arch).  A dedicated `strata-nemochonk` build from before the
merge is still recognised by its name.

The protocol (engine/src/nemochonk/nemochonk_main.cpp):
    READY <max_ctx> stop
    per request:  PP <done> <total> <ms> <tok/s>  T <id> ...  DONE <made> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel> ...
There is no INFO line and no STAT line yet.  GEN keys the engine takes: temperature top_p top_k min_p penalty_last_n
penalty_repeat penalty_freq penalty_present seed; any other key is ignored.
"""
from __future__ import annotations

ARCH = "nemochonk"
#: the one engine program that runs the family (NemoChonk is dispatched inside it)
EXE_PREFIX = "strata"
#: a dedicated build from before the one-engine merge (its configs still start)
LEGACY_EXE_PREFIX = "strata-nemochonk"
#: the old dedicated component's reference (no NemoChonk component is distributed)
REFERENCE = "component:strata-nemochonk"
#: what the engine refuses to do for a request, with the reason a client reads (400 before anything is sent)
REFUSED = {"logprobs": "logprobs: not supported by the NemoChonk engine",
           "logit_bias": "logit_bias: not supported by the NemoChonk engine"}


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemochonk(cfg: dict | None) -> bool:
    """A run config for the NemoChonk engine: its arch, or an old dedicated program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(LEGACY_EXE_PREFIX)


def is_nemochonk_exe(exe, arch=None) -> bool:
    """The NemoChonk engine program: the one Strata engine for a nemochonk model (`arch`), or an old dedicated build.
    The program name alone never says NemoChonk: strata.exe runs every family."""
    base = _base(exe)
    if str(arch or "").strip().lower() == ARCH:
        return base in ("strata", "strata.exe") or base.startswith(LEGACY_EXE_PREFIX)
    return base.startswith(LEGACY_EXE_PREFIX)


def model_path(cfg: dict):
    """The model file the config's arguments name (`--model`), or None."""
    from pathlib import Path
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a NemoChonk start: the config's own (`--model`, `--ctx`, ...), the options the person set by hand
    over them, and nothing else.  The runner has no drafter, no batch slots, no card placement and no tuning knobs."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    return args


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "nemochonk_engine", False) is not True or not isinstance(req, dict):
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])
