"""The Mistral 5 NemoChonk engine as serve sees it (`strata-nemochonk --serve`)."""

from __future__ import annotations

from pathlib import Path

ARCH = "nemochonk"
EXE_PREFIX = "strata-nemochonk"
REFERENCE = "component:strata-nemochonk"
END_TEXTS = ("</s>",)
READY_WINDOW_S = 600.0
NO_IMAGES_REPLY = "this NemoChonk server was started without a vision projector (--mmproj), so it cannot read images"
_LITERAL_MARKERS = (
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[THINK]",
    "[/THINK]",
)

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


def engine_args(cfg: dict | None, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Arguments for `strata-nemochonk` without `--serve` (`server.py` prepends `--serve` on spawn)."""
    from strata_control import user_args

    cfg = cfg or {}
    args = [str(a) for a in (cfg.get("args") or []) if str(a) != "--serve"]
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
        if pw_val and pw_val.isdigit() and int(pw_val) > 0 and "--cpu-threads" not in args:
            args += ["--cpu-threads", pw_val]
    return image_cache_dir_args(args, announce=announce)


def image_cache_dir_args(args: list[str], *, announce: bool = True, environ=None) -> list[str]:
    """The image disk cache's folder, `<Strata state folder>/images/<projector file name>`, for a start that asks for
    the cache (`--image-cache-disk-mib N`, N > 0) without naming a folder.  One folder per projector: the engine
    removes entries of another projector it finds there.  Without --image-cache-disk-mib nothing changes (off)."""
    if "--image-cache-dir" in args or "--image-cache-disk-mib" not in args or "--mmproj" not in args:
        return args
    try:
        if int(args[args.index("--image-cache-disk-mib") + 1]) <= 0:
            return args
        mmproj = args[args.index("--mmproj") + 1]
    except (ValueError, IndexError):
        return args
    name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in Path(str(mmproj)).name)[:120].strip("._") or "mmproj"
    from strata_control import paths
    d = paths.state_base(environ) / "images" / name
    if announce:
        print(f"[strata] image disk cache: {d}", flush=True)
    return [*args, "--image-cache-dir", str(d)]


def ready_window(cfg: dict | None) -> float | None:
    return None if isinstance(cfg, dict) and cfg.get("engine_ready_s") is not None else READY_WINDOW_S


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def refuse(engine, req: dict) -> None:
    """Refuse request options `strata-nemochonk` does not support (HTTP 400 before send)."""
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


def encode_path(path) -> str:
    """A file path as the protocol's `image=` value: spaces as %20 and percent signs as %25."""
    from serve import hy4_kind

    return hy4_kind.encode_path(path)


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """Normalize and write request images to temporary files in prompt order for `strata-nemochonk --serve`."""
    import tempfile
    from serve import hy4_kind

    return hy4_kind.write_images(
        sources,
        load,
        normalize,
        cancel,
        folder or Path(tempfile.gettempdir()) / "strata-nemochonk-images",
    )


def literal_tags(tokenizer) -> list[str]:
    """Tekken v15 special markers that must stay literal text when written inside user/tool messages."""
    tags: list[str] = list(_LITERAL_MARKERS)
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    seen = set(tags)
    for i, ty in enumerate(types):
        if ty == 4 and i < len(toks) and toks[i] not in seen:
            seen.add(toks[i])
            tags.append(toks[i])
    return tags


def end_ids(tokenizer) -> set[int]:
    ids: set[int] = set()
    for text in END_TEXTS:
        try:
            got = tokenizer.encode(text, parse_special=True)
        except Exception:  # noqa: BLE001
            continue
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids
