"""The Mistral 5 NemoChonk engine as serve sees it (`strata-nemochonk --serve`)."""

from __future__ import annotations

ARCH = "nemochonk"
EXE_PREFIX = "strata-nemochonk"
REFERENCE = "component:strata-nemochonk"
END_TEXTS = ("</s>",)
READY_WINDOW_S = 600.0

REFUSED = {
    "logprobs": "logprobs: not supported by strata-nemochonk",
    "logit_bias": "logit_bias: not supported by strata-nemochonk",
    "repetition_penalty": "repetition_penalty: not supported by strata-nemochonk",
    "frequency_penalty": "frequency_penalty: not supported by strata-nemochonk",
    "presence_penalty": "presence_penalty: not supported by strata-nemochonk",
}


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemochonk(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_nemochonk_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_nemochonk_model_path(path) -> bool:
    name = _base(path)
    return "nemochonk" in name


def engine_args(cfg: dict | None) -> list[str]:
    args = [str(a) for a in ((cfg or {}).get("args") or [])]
    if "--serve" not in args:
        args.append("--serve")
    return args
