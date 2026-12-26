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

    args = [str(x) for x in (cfg.get("args") or [])]
    mine = user_args.capture(cfg)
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
            if vdev == "gpu" and "--vision-resident" not in args:
                args += ["--vision-resident"]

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


USER_TURN_TEXT = "<｜User｜>"
ASSISTANT_TURN_TEXT = "<｜Assistant｜>"
RESTORE_REQ_KEYS = ("strata_dsv41_shared", "strata_dsv41_marks", "strata_dsv41_tail")

# Minimum prefix length ds4_main.cpp keeps in its shared-prefix cache (STRATA_DS4_PREFIX_MIN default: 1024).
_RESTORE_MIN_POS = 1024
# Keep marks=/tail= within 512 tokens of prompt end so folding them into a single chunk run preserves upper-half
# prompt skipping even on large-VRAM GPUs with chunk > 4096.
_RESTORE_TAIL_WINDOW = 512
_RESTORE_END_MARGIN = 16
_RESTORE_MARK_GAP = 256
_RESTORE_MARK_MAX = 3
_RESTORE_TAIL_MIN_LEN = 2048


def boundary_token_ids(tokenizer) -> tuple[int | None, int | None]:
    """Resolve `<｜User｜>` and `<｜Assistant｜>` single-token IDs, or None when unavailable."""
    out: list[int | None] = []
    for text in (USER_TURN_TEXT, ASSISTANT_TURN_TEXT):
        try:
            got = tokenizer.encode(text, parse_special=True)
        except Exception:  # noqa: BLE001
            got = ()
        out.append(int(got[0]) if len(got) == 1 else None)
    return out[0], out[1]


def restore_hints(
    ids: list[int] | tuple[int, ...],
    boundary_ids: tuple[int | None, int | None],
    *,
    pin_pos: int | None = None,
) -> dict[str, int | list[int]]:
    """Compute `strata-dsv41` GEN restore-point hints (`shared=`, `marks=`, `tail=`) for a text-only prompt.

    - `shared`: first `<｜User｜>` token position in `[1024, len(ids) - 2)`, skipped when `pin_pos` (from explicit
      `strata_prefix`) already pins the shared prefix.
    - `marks`: up to 3 `<｜User｜>`/`<｜Assistant｜>` boundaries in `[max(1024, len(ids) - 512), len(ids) - 16)`
      spaced >= 256 tokens apart (selected newest-first, returned ascending), excluding `shared` and `pin_pos`.
    - `tail`: fallback `len(ids) - 512` when `marks` is empty and `len(ids) >= 2048`, excluding `shared`/`pin_pos`.
    """
    n = len(ids)
    if n < _RESTORE_MIN_POS + 2:
        return {}
    user_id, asst_id = boundary_ids
    hints: dict[str, int | list[int]] = {}
    pin = pin_pos if isinstance(pin_pos, int) and not isinstance(pin_pos, bool) and pin_pos > 0 else None
    excluded: set[int] = {pin} if pin is not None else set()

    if pin is None and user_id is not None:
        # ds4_marks::mark_plan requires pos < total - 1; stopping at n - 2 also leaves room for a turn boundary plus
        # the trailing reply header. Scanning from 0 ensures a short system prompt cannot mislabel Turn 2 as shared.
        try:
            pos = ids.index(user_id, 0, n - 2)
        except ValueError:
            pos = -1
        if pos >= _RESTORE_MIN_POS:
            hints["strata_dsv41_shared"] = pos
            excluded.add(pos)

    mark_ids = tuple(t for t in (user_id, asst_id) if t is not None)
    marks: list[int] = []
    lo = max(_RESTORE_MIN_POS, n - _RESTORE_TAIL_WINDOW)
    hi = n - _RESTORE_END_MARGIN
    if mark_ids and hi > lo:
        last_kept: int | None = None
        for i in range(hi - 1, lo - 1, -1):
            if ids[i] in mark_ids and i not in excluded and (last_kept is None or last_kept - i >= _RESTORE_MARK_GAP):
                marks.append(i)
                last_kept = i
                if len(marks) >= _RESTORE_MARK_MAX:
                    break
        if marks:
            marks.reverse()
            hints["strata_dsv41_marks"] = marks

    if not marks and n >= _RESTORE_TAIL_MIN_LEN:
        tail = n - _RESTORE_TAIL_WINDOW
        if _RESTORE_MIN_POS <= tail < hi and tail not in excluded:
            hints["strata_dsv41_tail"] = tail

    return hints
