"""DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) engine kind adapter for `terminal/serve/`.

Supports direct GGUF loading (`--model`), automatic 3-format Engram resolution (`--engram`: IQ4_NL GGUF default ->
Q8_0 GGUF -> official 1214 MXFP8 safetensors model-00047/00048), DSpark-3 MoE drafter (`--dspark-gguf` / `--dspark`),
and Vision (`--mmproj` + `--vision-mode cpu|gpu`, CPU default on < 22 GB discrete cards, GPU on >= 24 GB / UMA),
and `--parallel N` (1..8 conversations at once: READY ... multi=N, GEN rid=<id>).
"""
from __future__ import annotations

import re
from pathlib import Path

from strata_control import dsv41_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-dsv41"
REFERENCE = f"component:{fam.COMPONENT}"
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (
    "deepseek41",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1214",
    *(f"deepseek-v4.1-flash-{b.lower()}" for b in fam.BUILDS),
    *(f"deepseek-v4.1-flash-1214-{b.lower()}" for b in fam.BUILDS),
)
READY_WINDOW_S = 1800.0
REFUSED = {
    "logprobs": "logprobs: not supported by the DeepSeek-V4.1-Flash-1214 engine",
    "logit_bias": "logit_bias: not supported by the DeepSeek-V4.1-Flash-1214 engine",
}
NO_IMAGES_REPLY = "this DeepSeek-V4.1-Flash-1214 server was started without --mmproj, so it cannot read images"

_DSV41_MODEL_RE = re.compile(r"(?:deepseek[-_]?v4[._]?1[-_]?flash.*)\.gguf$", re.I)


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_dsv41(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    arch = str(cfg.get("arch") or "").strip().lower()
    if arch in ("deepseek41", "deepseek4", "deepseek-v4.1-flash"):
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_dsv41_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_dsv41_model_path(path) -> bool:
    name = _base(path)
    if fam.is_companion_path(name):
        return False
    if _DSV41_MODEL_RE.fullmatch(name):
        return True
    if name in fam.SHORT_GSQ_FILENAMES:
        parent = Path(str(path or "")).parent.name.lower()
        return any(tok in parent for tok in ("deepseek", "dsv41", "ds4"))
    return False


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--pack"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def _strip_flag_pair(args: list[str], *flags: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in flags:
            i += 2 if (i + 1 < len(args) and not str(args[i + 1]).startswith("--")) else 1
            continue
        out.append(args[i])
        i += 1
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Build the clean CLI argument list for `strata-dsv41` from a run config + user overrides."""
    from strata_control import user_args

    # A bare --vision (a single-token group, no following value) swallows the next token in
    # strata-dsv41 (--vision on|off). It reaches here via Advanced extra --vision on, which
    # as_argv_changes turns into a valueless True and which then persists in user_args. Drop bare
    # --vision groups from BOTH sides before merging: a bare group in user_args would otherwise
    # replace an explicit --vision on|off pair in args, and the pair would be lost with it.
    # Vision is wired below from --mmproj/--vision-mode.
    def _no_bare_vision(seq):
        return user_args.flat([g for g in user_args.groups(seq) if not (len(g) == 1 and g[0] == "--vision")])

    args = _no_bare_vision([str(x) for x in (cfg.get("args") or [])])
    mine = _no_bare_vision(user_args.capture(cfg))
    if mine:
        args = user_args.merge(args, mine)

    mpath = model_path(cfg)

    # Auto-wire --engram if config specifies dsv41_engram or a local Engram sidecar sits beside --model
    if "--engram" not in args:
        eg = cfg.get(fam.ENGRAM_CONFIG_KEY)
        if not eg and mpath is not None:
            found, _fmt = fam.engram_sidecar(mpath)
            eg = str(found) if found else None
        if eg:
            args += ["--engram", str(eg)]

    # DSpark-3 MoE drafter: honor explicit off, else wire dsv41_dspark / auto-discovered dspark.gguf
    if cfg.get("mtp") is False or cfg.get("drafting") == "off":
        args = _strip_flag_pair(args, "--dspark-gguf", "--dspark")
        args += ["--dspark", "off"]
    elif "--dspark-gguf" not in args and "--dspark" not in args:
        ds = cfg.get(fam.DSPARK_CONFIG_KEY)
        if not ds and mpath is not None:
            found_ds = fam.dspark_sidecar(mpath)
            ds = str(found_ds) if found_ds else None
        if ds:
            args += ["--dspark-gguf", str(ds)]

    # --parallel <n>: several requests at once (READY ... multi=<n>): the engine takes 1..8 conversations
    par = cfg.get("parallel")
    if isinstance(par, int) and not isinstance(par, bool) and par > 1 and "--parallel" not in args:
        args += ["--parallel", str(min(par, fam.PARALLEL_MAX))]
    # Vision: honor explicit off, else wire --mmproj + --vision-mode cpu|gpu
    if cfg.get("ui_vision_enabled") is False:
        args = _strip_flag_pair(args, "--mmproj", "--vision-mode", "--vision")
        args = [a for a in args if a not in ("--vision-resident", "--vision-lazy")]
        args += ["--vision", "off"]
    else:
        mm = cfg.get(fam.VISION_CONFIG_KEY)
        if mm and "--mmproj" not in args:
            args += ["--mmproj", str(mm)]
        elif "--mmproj" not in args and mpath is not None:
            found_mm = fam.mmproj_sidecar(mpath)
            if found_mm:
                args += ["--mmproj", str(found_mm)]
        vdev = cfg.get(fam.VISION_DEVICE_KEY)
        if vdev in ("cpu", "gpu") and "--mmproj" in args and "--vision-mode" not in args:
            args += ["--vision-mode", vdev]

    # #11095 / #11110: strata-dsv41 rejects --prompt-cache-spread as an unknown option; strip it from saved configs too.
    args = [a for a in args if a != "--prompt-cache-spread"]

    return args


def refuse(engine, req: dict) -> None:
    if getattr(engine, "dsv41_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def literal_tags(tokenizer) -> list[str]:
    """The texts of DeepSeek-V4.1's type-4 (user-defined) special tokens (`｜DSML｜`, `<dsml:`, `</dsml:`,
    and on HF tokenizer.json loads `<｜User｜>`, `<｜Assistant｜>`, etc.): written inside a message they stay
    plain text instead of injecting special token IDs."""
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


def end_ids(tokenizer) -> set[int]:
    ids = {fam.EOS_ID}
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def default_effort(cfg: dict | None) -> str:
    word = (cfg or {}).get("reasoning_effort")
    return fam.reasoning_level(word)
