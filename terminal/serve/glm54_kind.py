"""GLM-5.4 (`glm-loop`, the AtomicChat GSQ-RCO GGUF builds) as `serve` sees it.

The engine is the universal native runner (`strata-universal`, the oracle implementation of
glm-loop: absorbed MLA, the DSA lightning indexer, the two-cycle loop region with gates,
sigmoid-MoE with a shared expert) driven through Strata's `--serve` line protocol
(`READY <ctx> stop`, `GEN`, `PP`, `T`, `DONE`, `STOP`, `QUIT`). This module exists so the
family has its own name, end-token set and argument surface; the universal runner stays
universal (any GGUF), the GLM-5.4 launcher points it at the glm-loop GGUFs.

DFlash2 drafting: `--drafting dflash2 --draft-model <pack>` with the pack built by
tools/dflash2_pack_glm54.py (Inferact/GLM-5.4-DFlash2). The n-gram (PLE/Engram) sidecar:
`--ngram-table FILE`, auto-detected when a sibling `*engram*.gguf` exists.
"""
from __future__ import annotations

from pathlib import Path

ARCH = "glm-loop"
FAMILY = "glm54"
EXE_PREFIX = "strata-universal"
REFERENCE = "component:strata-universal"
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
    if cfg.get("family") == FAMILY:
        return True
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    model = next((str(args[i + 1]) for i, tok in enumerate(args)
                  if tok in ("--model", "--native") and i + 1 < len(args)), "")
    if "glm" in model.lower() and model.lower().endswith(".gguf"):
        return True
    return False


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
    if getattr(engine, "universal_engine", False) is not True:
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
    for text in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|end|>", "``",
                 "<|observation|>", "<|user|>", "<|assistant|>"):
        try:
            got = tokenizer.encode(text, parse_special=True)
            if len(got) == 1:
                ids.add(int(got[0]))
        except Exception:
            pass
    return ids
