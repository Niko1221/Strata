"""Muse Glimmer 30B as serve sees it: another engine program (`strata-muse`) behind the same `--serve` line protocol, with its own short list of arguments.

The program takes token ids and gives token ids (the chat template, the tokenizer and the thinking switch are on this side), and takes none of the Flash-Next flags serve adds to a
Qwen start (the drafter's flags, the card-fit rules, `--vram-reserve-mib`, `--resident-budget-gib`, `--batch`, the expert profile, the saved tuning).  An unknown flag is skipped
with one line on the engine's stderr in serve mode, never a failed start; `engine_args` still returns only the config's own arguments (the pack's `--max-context`, `--kv`,
`--tier-hot`, `--chunk`) plus the options the person set by hand, and every step that would rewrite them is skipped by one test, `is_muse(cfg)`.

The protocol is the Qwen one:
    READY <ctx> stop
    per request:  PP <done> <total> <ms> <tok/s>   T <id> ...   DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> 0 0 0
    GEN keys the engine takes: temperature top_p top_k min_p penalty_repeat/repeat_penalty penalty_freq/frequency_penalty penalty_present/presence_penalty penalty_last_n
    ignore_eos cache_prompt seed; anything else is ignored.

The sliding-window KV ring keeps 39 of the 52 layers at their window (2048), and `--tier-hot N` streams the FFNs of the layers past N from pinned host memory (docs/MUSE_GLIMMER.md).
"""
from __future__ import annotations

from pathlib import Path

ARCH = "muse-glimmer"
EXE_PREFIX = "strata-muse"
EXE_PREFIXES = ("strata-muse", "strata-glimmer")
REFERENCE = "component:strata-muse"
#: the ids that end a reply: <|eot|> 200008 (the pack's tokenizer.ggml.eot_token_id) and <|end_of_text|> 200001 (eos; the engine stops on it itself)
END_TEXTS = ("<|eot|>", "<|end_of_text|>")
#: what the engine refuses to do for a request, with the reason a client reads (400 before anything is sent)
REFUSED = {"logprobs": "logprobs: not supported by the Muse Glimmer engine",
           "logit_bias": "logit_bias: not supported by the Muse Glimmer engine"}


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def _named(base: str) -> bool:
    """`strata-muse` or `strata-glimmer`, not the reference checker (`strata-muse-ref`)."""
    return any(base.startswith(p) for p in EXE_PREFIXES) and not base.endswith("-ref")


def is_muse(cfg: dict | None) -> bool:
    """A run config for the Muse Glimmer engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _named(_base(exe))


def is_muse_exe(exe) -> bool:
    return _named(_base(exe))


def uses_muse_reader(exe) -> bool:
    """Only strata-muse consumes projected SVE1 rows via GENI. strata-glimmer has its own image protocol."""
    base = _base(exe)
    return exe == REFERENCE or (base.startswith(EXE_PREFIX) and not base.removesuffix(".exe").endswith("-ref"))


def is_muse_model_path(path) -> bool:
    """True when a model path names a Muse Glimmer GGUF (even if the run config's arch/exe was miswritten)."""
    name = _base(path)
    return name.startswith("muse") and name.endswith(".gguf")


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a Muse Glimmer start: the config's and the options the person set by hand over them, and nothing else."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    return args


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "muse_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])


def literal_tags(tokenizer) -> list[str]:
    """The texts of Muse's tagged tokens that are not special: written inside a message they stay text."""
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


NO_IMAGES_REPLY = "this Muse Glimmer server was started without --mmproj, so it cannot read images"


def encode_path(path: str) -> str:
    return str(path)


def write_images(sources, load, normalize, cancel=None) -> list[str]:
    import os
    import tempfile
    out: list[str] = []
    for src in sources:
        if cancel is not None and cancel.is_set():
            break
        raw = load(src)
        data = normalize(raw) if normalize is not None else raw
        fd, path = tempfile.mkstemp(prefix="strata_muse_img_", suffix=".png")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        out.append(path)
    return out
