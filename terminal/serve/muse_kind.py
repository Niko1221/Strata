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

import io
import re
import struct
from pathlib import Path

ARCH = "muse-glimmer"
EXE_PREFIX = "strata-muse"
EXE_PREFIXES = ("strata-muse", "strata-glimmer")
REFERENCE = "component:strata-muse"
UNIFIED_REFERENCE = "component:strata-engine"
_LEGACY_REFERENCES = frozenset({REFERENCE, "component:strata-glimmer",
                                "component:strata-engine/strata-muse", "component:strata-engine/strata-glimmer"})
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
    stem = base.removesuffix(".exe")
    return any(stem.startswith(p) for p in EXE_PREFIXES) and not stem.endswith("-ref")


_TWO_VALUE_FLAGS = frozenset({
    "--export-tokenizer",
    "--control-vector-layer-range",
    "--loop-cd-think-ids",
})

# Kept aligned with engine/src/program/generate.cpp:strata_cli_value_arity().
_ONE_VALUE_FLAGS = frozenset({
    "--adapt-async", "--adapt-decay", "--adapt-every", "--adapt-min-gain", "--adapt-swaps",
    "--aux-cpus", "--batch", "--batch-groups", "--capacity", "--chunk",
    "--control-vector", "--control-vector-scaled",
    "--conversation-cache-mib", "--conversation-cache-min-free-mib", "--conversation-cache-min-tokens",
    "--conversation-cache-park-gain", "--conversation-cache-rewind-keep", "--conversation-cache-slots",
    "--conversation-cache-swap-block-mib", "--conversation-spill-dir", "--conversation-spill-idle-s",
    "--conversation-spill-mib", "--cpu-experts", "--cvec-dir", "--cvec-mode",
    "--draft", "--draft-cap", "--draft-conf", "--draft-costs", "--draft-costs-key",
    "--draft-fallback", "--draft-model", "--draft-mtp-min-p", "--draft-mtp-spec",
    "--draft-rule", "--draft-tap", "--draft-tokens",
    "--dump-final-r", "--dump-halves", "--dump-layers", "--dump-logits", "--dump-mixed",
    "--dump-residual", "--dump-routing", "--elastic", "--embd-gguf", "--eos-ids",
    "--expert-cache", "--expert-cache-device1", "--expert-cache-device2", "--expert-cache-device3",
    "--expert-cache-remote-placement", "--expert-profile", "--expert-profile-save",
    "--expert-profile-save-every", "--expert-support", "--gpu", "--gpus", "--host-core", "--ids",
    "--image-cache-dir", "--image-cache-disk-days", "--image-cache-disk-mib", "--image-cache-mib",
    "--kv", "--kv-init", "--kv-resident", "--layer-split", "--logits-stride",
    "--lookup-chain", "--lookup-chain-min", "--lookup-max-t", "--lookup-sizes",
    "--loop-adapter", "--loop-cd-omega", "--loop-coda", "--loop-passes", "--loop-pullback",
    "--max-context", "--max-new", "--max-tokens", "--memory-limit-mib", "--mmproj", "--mmproj-ram",
    "--dflash", "--ctx", "--image", "--ids-file", "--n",
    "--model", "--mtp", "--mtp-draft-vocab", "--mtp-hnorm", "--mtp-max-t", "--mtp-q4", "--mtp-window",
    "--native", "--native-dense-gguf", "--native-head-gguf", "--pack",
    "--pcie-frac", "--pcie-mode", "--peer-adapt-swaps", "--peer-device", "--peer-prefill-rows",
    "--peer-reserve-mib", "--peer-slots", "--pipeline-windows",
    "--ple-delay-us", "--ple-gguf", "--ple-inflight", "--ple-io", "--ple-row-cache",
    "--pool-affinity", "--pool-cores", "--pool-tasks", "--pool-workers",
    "--prefill", "--prefill-pipe", "--prefill-until", "--prefill-yield-tokens", "--prompt",
    "--prompt-cache", "--prompt-cache-every", "--prompt-cache-root", "--ram-keep-gib",
    "--rope-freq-base", "--rope-freq-scale", "--rope-scale", "--rope-scaling",
    "--seed", "--session-min-free-mib", "--shared-expert-arena", "--short-read", "--slots",
    "--spec", "--spec-corrupt", "--spec-follow", "--spec-long-ctx", "--spec-min-p", "--spec-oracle",
    "--split-device", "--split-layer", "--suffix-draft", "--tail-role-token",
    "--temp", "--temperature", "--tier-hot", "--tier-slots", "--tokens", "--tokens-file",
    "--top-k", "--top-p", "--turn-token",
    "--vram-reserve-later-mib", "--vram-reserve-mib", "--vram-segment-mib", "--window-hashes",
    "--yarn-attn-factor", "--yarn-beta-fast", "--yarn-beta-slow", "--yarn-ext-factor", "--yarn-orig-ctx",
})


def _has_flag(args, flag: str) -> bool:
    """True when `flag` appears as a standalone flag in `args`, matching generate.cpp:strata_cli_value_arity()."""
    if not isinstance(args, (list, tuple)):
        return False
    skip = 0
    for tok in args:
        if skip > 0:
            skip -= 1
            continue
        s = str(tok)
        if s == "--":
            break
        if s == flag:
            return True
        if s in _TWO_VALUE_FLAGS:
            skip = 2
        elif s in _ONE_VALUE_FLAGS:
            skip = 1
    return False


def is_muse(cfg: dict | None) -> bool:
    """A run config for the Muse Glimmer engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in (ARCH, "muse_glimmer"):
        return True
    exe = str(cfg.get("exe") or "")
    return exe in _LEGACY_REFERENCES or _named(_base(exe)) or (_unified(exe) and _has_flag(cfg.get("args"), "--glimmer"))


def is_muse_exe(exe) -> bool:
    return _named(_base(exe))


def uses_muse_reader(exe) -> bool:
    """Only strata-muse consumes projected SVE1 rows via GENI. strata-glimmer has its own image protocol."""
    base = _base(exe)
    return exe == REFERENCE or (base.startswith(EXE_PREFIX) and not base.removesuffix(".exe").endswith("-ref"))


def _unified(exe) -> bool:
    stem = _base(exe).removeprefix("component:").removesuffix(".exe")
    return stem == "strata" or stem.startswith("strata-engine")


def uses_muse_reader_cfg(exe, args=()) -> bool:
    """The image protocol the unified `strata` will dispatch to, not just the executable's name."""
    if uses_muse_reader(exe):
        return True
    return _unified(exe)


def unified_placeholder(exe) -> bool:
    """Only empty and known old component references are migrated, never filesystem paths."""
    return not exe or exe in _LEGACY_REFERENCES


_MUSE_MODEL_RE = re.compile(r"muse[-_]glimmer(?:[-_.].*)?\.gguf$")


def is_muse_model_path(path) -> bool:
    """True when a model path names a Muse Glimmer GGUF (even if the run config's arch/exe was miswritten)."""
    name = _base(path)
    return bool(_MUSE_MODEL_RE.fullmatch(name))


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a Muse Glimmer start: the config's and the options the person set by hand over them, and nothing else."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    if cfg.get("ui_vision_enabled") is False:
        from serve.server_parts.http_api import strip_vision_flags
        args = strip_vision_flags(args)
    return args


def model_path(cfg: dict) -> Path | None:
    """Extract the model path with last-wins semantics across --model/--native (and = forms), matching generate.cpp."""
    args = (cfg or {}).get("args")
    if not isinstance(args, (list, tuple)):
        return None
    found: str | None = None
    i = 0
    n = len(args)
    while i < n:
        s = str(args[i])
        if s == "--":
            break
        if s in ("--model", "--native"):
            if i + 1 < n:
                found = str(args[i + 1])
                i += 2
                continue
            break
        if s.startswith("--model=") and len(s) > 8:
            found = s[8:]
            i += 1
            continue
        if s.startswith("--native=") and len(s) > 9:
            found = s[9:]
            i += 1
            continue
        if s in _TWO_VALUE_FLAGS:
            i += 3
        elif s in _ONE_VALUE_FLAGS:
            i += 2
        else:
            i += 1
    return Path(found) if found else None


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "muse_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


NO_IMAGES_REPLY = "this Muse Glimmer server was started without --mmproj, so it cannot read images"

_NATIVE_FORMATS = ("PNG", "JPEG", "BMP", "WEBP")
DEFAULT_IMAGE_SIZE = 896
DEFAULT_PATCH_SIZE = 14
DEFAULT_MERGE_SIZE = 2


_MAX_IMAGE_SIDE = 8192
_MAX_IMAGE_PIXELS = 16_000_000


def _header_dims(data: bytes) -> tuple[int, int] | None:
    """Parse (width, height) from PNG, JPEG, or BMP headers without Pillow."""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", data, 16)
        return (w, h) if w > 0 and h > 0 else None
    if len(data) >= 26 and data[:2] == b"BM":
        w, h = struct.unpack_from("<ii", data, 18)
        return (abs(w), abs(h)) if w != 0 and h != 0 else None
    if data[:3] == b"\xff\xd8\xff":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack_from(">HH", data, i + 5)
                return (w, h) if w > 0 and h > 0 else None
            if i + 4 > len(data):
                break
            seg_len = struct.unpack_from(">H", data, i + 2)[0]
            if seg_len < 2:
                break
            i += 2 + seg_len
    return None


def _has_complete_png_iend(raw: bytes) -> bool:
    """True when `raw` is a complete PNG whose chunk stream terminates with an intact 0-byte IEND chunk."""
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos = 8
    n = len(raw)
    while pos + 12 <= n:
        length = struct.unpack_from(">I", raw, pos)[0]
        ctype = raw[pos + 4:pos + 8]
        end = pos + 12 + length
        if end > n:
            return False
        if ctype == b"IEND":
            return length == 0
        pos = end
    return False


def _is_animated_png(raw: bytes) -> bool:
    """True when a PNG contains an APNG acTL chunk before IDAT."""
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos = 8
    n = len(raw)
    while pos + 12 <= n:
        length = struct.unpack_from(">I", raw, pos)[0]
        ctype = raw[pos + 4:pos + 8]
        end = pos + 12 + length
        if end > n:
            return False
        if ctype == b"acTL":
            return True
        if ctype in (b"IDAT", b"IEND"):
            return False
        pos = end
    return False


def _bmp_compression(raw: bytes) -> int | None:
    """Return BMP biCompression field (0=BI_RGB) when present, else None."""
    if len(raw) < 34 or raw[:2] != b"BM":
        return None
    dib_size = struct.unpack_from("<I", raw, 14)[0]
    if dib_size < 40:
        return 0
    return struct.unpack_from("<I", raw, 30)[0]


def _bmp_bpp(raw: bytes) -> int | None:
    if len(raw) < 30 or raw[:2] != b"BM":
        return None
    dib_size = struct.unpack_from("<I", raw, 14)[0]
    if dib_size < 40:
        return None
    return struct.unpack_from("<H", raw, 28)[0]


def _check_dims_limit(dims: tuple[int, int] | None) -> None:
    if dims is None:
        raise ValueError("could not determine image dimensions")
    w, h = dims
    if w <= 0 or h <= 0 or max(w, h) > _MAX_IMAGE_SIDE or w * h > _MAX_IMAGE_PIXELS:
        raise ValueError("image exceeds Muse Glimmer limits (8192 px per side, 16 MP)")


def normalize_image(data: bytes) -> bytes:
    """Validate and decode an image for Glimmer's native stbi_load decoder (PNG/JPEG/BMP only, no GIF/animated)."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("empty or invalid image")
    raw = bytes(data)
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        raise ValueError("Muse Glimmer does not support GIF images")
    try:
        from PIL import Image, ImageOps
    except ImportError:
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            if not _has_complete_png_iend(raw):
                raise ValueError("truncated PNG image")
            if _is_animated_png(raw):
                raise ValueError("Muse Glimmer requires a still image")
            _check_dims_limit(_header_dims(raw))
            return raw
        if raw[:3] == b"\xff\xd8\xff":
            if not raw.rstrip().endswith(b"\xff\xd9"):
                raise ValueError("truncated JPEG image")
            _check_dims_limit(_header_dims(raw))
            return raw
        if raw[:2] == b"BM" and len(raw) >= 54:
            declared = struct.unpack_from("<I", raw, 2)[0]
            if declared > len(raw):
                raise ValueError("truncated BMP image")
            if _bmp_compression(raw) != 0:
                raise ValueError("compressed BMP requires pillow for conversion to PNG")
            _check_dims_limit(_header_dims(raw))
            return raw
        raise ValueError("unsupported image format for Muse Glimmer (install pillow for conversion)") from None
    try:
        with Image.open(io.BytesIO(raw), formats=_NATIVE_FORMATS) as im:
            if getattr(im, "is_animated", False):
                raise ValueError("Muse Glimmer requires a still image")
            _check_dims_limit(im.size)
            fmt = (im.format or "").upper()
            if fmt == "PNG" and not _has_complete_png_iend(raw):
                raise ValueError("truncated PNG image")
            im.load()
            exif_rot = fmt == "JPEG" and im.getexif().get(0x0112, 1) not in (None, 0, 1)
            bmp_unsupported = fmt == "BMP" and (
                _bmp_compression(raw) != 0 or _bmp_bpp(raw) not in (24, 32)
            )
            if fmt in ("PNG", "JPEG", "BMP") and not exif_rot and not bmp_unsupported:
                return raw
            out_im = ImageOps.exif_transpose(im)
            if out_im.mode in ("RGBA", "LA", "P") and "transparency" in out_im.info or out_im.mode in ("RGBA", "LA"):
                rgba = out_im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                out_im = bg
            elif out_im.mode != "RGB":
                out_im = out_im.convert("RGB")
            buf = io.BytesIO()
            out_im.save(buf, format="PNG")
            return buf.getvalue()
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"the image could not be read ({e})") from None


def _image_dims(path: str | Path) -> tuple[int, int] | None:
    """Best-effort (width, height) of an image file for Glimmer projected row budgeting."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        pass
    try:
        return _header_dims(Path(path).read_bytes())
    except OSError:
        return None


def projected_rows(width: int | None, height: int | None, *,
                   image_size: int = DEFAULT_IMAGE_SIZE,
                   patch_size: int = DEFAULT_PATCH_SIZE,
                   merge_size: int = DEFAULT_MERGE_SIZE) -> int:
    """Projected embedding rows emitted by GlimmerVision::encode_image_file()."""
    align = max(1, patch_size * merge_size)
    if width is None or height is None or width <= 0 or height <= 0:
        side = (image_size // align) * align if image_size >= align else align
    else:
        req = max(width, height)
        rounded = ((req + align - 1) // align) * align
        side = max(align * 8, min(image_size, rounded))
    grid = side // max(1, patch_size)
    nx = grid // max(1, merge_size)
    return nx * nx


def extra_prompt_tokens(paths: list[str], *, patch_count: int, info: dict | None = None) -> int:
    """Extra context positions added by glimmer_main.cpp when replacing <|patch|> with boundary + image rows."""
    if not paths:
        return 0
    meta = info or {}
    img_sz = int(meta.get("vision_image_size") or DEFAULT_IMAGE_SIZE)
    patch_sz = int(meta.get("vision_patch_size") or DEFAULT_PATCH_SIZE)
    merge_sz = int(meta.get("vision_merge_size") or DEFAULT_MERGE_SIZE)
    if patch_count > 0:
        used = paths[:patch_count]
        total = 0
        for p in used:
            dims = _image_dims(p)
            w, h = dims if dims is not None else (None, None)
            total += projected_rows(w, h, image_size=img_sz, patch_size=patch_sz, merge_size=merge_sz) + 1
        return total
    dims = _image_dims(paths[0])
    w, h = dims if dims is not None else (None, None)
    return projected_rows(w, h, image_size=img_sz, patch_size=patch_sz, merge_size=merge_sz) + 2


def encode_path(path: str) -> str:
    return str(path)


def write_images(sources, load, normalize, cancel=None) -> list[str]:
    import os
    import tempfile
    out: list[str] = []

    def _cleanup() -> None:
        for p in out:
            try:
                os.unlink(p)
            except OSError:
                pass
        out.clear()

    try:
        for src in sources:
            if cancel is not None and cancel.is_set():
                _cleanup()
                return []
            raw = load(src)
            data = normalize(raw) if normalize is not None else raw
            if cancel is not None and cancel.is_set():
                _cleanup()
                return []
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
        if cancel is not None and cancel.is_set():
            _cleanup()
            return []
        return out
    except BaseException:
        _cleanup()
        raise
