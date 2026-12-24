"""GLM-5.4 (`glm-loop`, the AtomicChat GSQ-RCO GGUF builds) as `serve` sees it.

The dedicated `strata-glm54` launcher delegates to the native reference implementation of
glm-loop: absorbed MLA, the DSA lightning indexer, the two-cycle loop region with gates,
sigmoid-MoE with a shared expert, driven through Strata's `--serve` line protocol
(`READY <ctx> stop`, `GEN`, `PP`, `T`, `DONE`, `STOP`, `QUIT`). This module exists so the
family has its own name, end-token set and argument surface.

Explicit sidecar flags are forwarded. Pack inspection alone does not enable drafting.
"""
from __future__ import annotations

import math
from pathlib import Path

ARCH = "glm-loop"
FAMILY = "glm54"
EXE_PREFIX = "strata-glm54"
REFERENCE = "component:strata-engine"
HF_REPO = "AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF"

REFUSED = {
    "logprobs": "logprobs: not supported by the glm54 native runner",
    "logit_bias": "logit_bias: not supported by the glm54 native runner",
}


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_glm54_exe(exe) -> bool:
    stem = _base(exe).removesuffix(".exe")
    return stem == EXE_PREFIX or stem.startswith(EXE_PREFIX + "-")


def is_glm54(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    exe = cfg.get("exe")
    return (cfg.get("family") == FAMILY or cfg.get("arch") == ARCH
            or exe == "component:strata-glm54" or is_glm54_exe(exe))


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    from strata_control import user_args
    args = user_args.merge(cfg.get("args") or [], user_args.capture(cfg))
    # StrataEngine supplies the protocol switch before the model arguments.
    return [arg for arg in args if arg != "--serve"]


def sampling_keys(sampling: dict, stop_ids=()) -> str:
    """The glm-loop GEN parser uses temp=, including explicit greedy decoding."""
    keys = []
    for name in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "seed"):
        value = sampling.get(name)
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid GLM sampling value: {name}")
        if name in ("top_k", "seed") and type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        keys.append(f" {'temp' if name == 'temperature' else name}={value}")
    if stop_ids:
        keys.append(" stop=" + ",".join(str(int(t)) for t in sorted(stop_ids)))
    return "".join(keys)


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def ngram_table(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    if "--ngram-table" in args and args.index("--ngram-table") + 1 < len(args):
        return Path(args[args.index("--ngram-table") + 1])
    return None


def draft_pack(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--draft-model",):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def refuse(engine, req: dict) -> None:
    if getattr(engine, "glm54_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids: set[int] = set()
    for attr in ("eos_token_id", "eot_token_id", "eom_token_id"):
        v = getattr(tokenizer, attr, None)
        if isinstance(v, int) and v >= 0:
            ids.add(v)
    for text in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|end|>", "<|endoftext|>",
                 "<|observation|>", "<|user|>", "<|assistant|>"):
        try:
            got = tokenizer.encode(text, parse_special=True)
            if len(got) == 1:
                ids.add(int(got[0]))
        except Exception:
            pass
    return ids
