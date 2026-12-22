"""Strata Pure-Native Universal GGUF Runner (`strata-universal`) as `serve` sees it.

Runs ANY standard Transformer, MoE, QSA, Mamba-2, or Hybrid GGUF model via Strata's own
`--serve` line protocol (`READY <ctx> stop`, `GEN`, `PP`, `T`, `DONE`, `STOP`, `QUIT`)
without passing Qwen-specific Flash-Next flags.
"""
from __future__ import annotations

from pathlib import Path

ARCH = "universal"
EXE_PREFIX = "strata-universal"
REFERENCE = "component:strata-universal"
REFUSED = {
    "logprobs": "logprobs: not supported by the universal native GGUF runner",
    "logit_bias": "logit_bias: not supported by the universal native GGUF runner",
}


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_universal_exe(exe) -> bool:
    stem = _base(exe).removesuffix(".exe")
    return stem == EXE_PREFIX or stem.startswith(EXE_PREFIX + "-")


def is_universal(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH or cfg.get("family") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or is_universal_exe(exe)


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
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
    if getattr(engine, "universal_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids: set[int] = set()
    for attr in ("eos_token_id", "eot_token_id"):
        v = getattr(tokenizer, attr, None)
        if isinstance(v, int) and v >= 0:
            ids.add(v)
    for text in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "</s>"):
        try:
            got = tokenizer.encode(text, parse_special=True)
            if len(got) == 1:
                ids.add(int(got[0]))
        except Exception:
            pass
    return ids
