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
import math
import re
import struct
from pathlib import Path

ARCH = "muse-glimmer"
EXE_PREFIX = "strata-muse"
EXE_PREFIXES = ("strata-muse", "strata-glimmer")
REFERENCE = "component:strata-muse"
REFERENCES = ("component:strata-muse", "component:strata-glimmer")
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


def is_muse(cfg: dict | None) -> bool:
    """A run config for the Muse Glimmer engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe in REFERENCES or _named(_base(exe))


def is_muse_exe(exe) -> bool:
    return _named(_base(exe))


def uses_muse_reader(exe) -> bool:
    """Only strata-muse consumes projected SVE1 rows via GENI. strata-glimmer has its own image protocol."""
    base = _base(exe)
    return exe == REFERENCE or (base.startswith(EXE_PREFIX) and not base.removesuffix(".exe").endswith("-ref"))


_MUSE_MODEL_RE = re.compile(r"muse[-_]glimmer(?:[-_.].*)?\.gguf$")


def is_muse_model_path(path) -> bool:
    """True when a model path names a Muse Glimmer GGUF (even if the run config's arch/exe was miswritten)."""
    name = _base(path)
    return bool(_MUSE_MODEL_RE.fullmatch(name))


def default_effort(cfg: dict | None) -> str:
    """Default Muse-Glimmer reasoning effort for requests that omit one (`low` 8 / `medium` 32 / `high` 256 / `xhigh` 512 / `none`).
    Defaults to `xhigh` (strength 512) matching the official model card (`glimmer_family.DEFAULT_REASONING`)."""
    from serve import muse_dialect
    raw = None
    if isinstance(cfg, dict):
        raw = cfg.get("reasoning_effort")
        if raw is None or raw == "":
            raw = cfg.get("effort")
    if raw is None or raw == "":
        return "xhigh"
    key = str(raw).strip().lower()
    if key in muse_dialect.EFFORT:
        return muse_dialect.EFFORT[key] or "none"
    return "xhigh"


def slot_cache_args(args: list[str], cfg: dict, exe: str | None, *, announce: bool = True) -> list[str]:
    """Forward run config `slot_cache_mib` (host RAM conversation KV cache, MiB; 0/absent = off) as
    `--slot-cache-mib N` when the engine binary supports the flag (matching `inkling_kind.slot_cache_args`)."""
    mib = cfg.get("slot_cache_mib")
    if isinstance(mib, bool) or not isinstance(mib, int) or mib <= 0 or "--slot-cache-mib" in args:
        return args
    try:
        with open(str(exe), "rb") as f:
            known = b"--slot-cache-mib" in f.read()
    except (OSError, TypeError):
        known = False
    if not known:
        if announce:
            print('[strata] "slot_cache_mib" is set, but this Muse Glimmer engine has no --slot-cache-mib: conversations are not parked (update Strata)', flush=True)
        return args
    if announce:
        print(f"[strata] slot cache: up to {mib} MiB of RAM keep parked Muse Glimmer conversations across slot evictions", flush=True)
    return args + ["--slot-cache-mib", str(mib)]


def _drop_flag(args: list[str], flag: str) -> list[str]:
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def _binary_supports(exe: str | None, needle: bytes) -> bool:
    if not exe:
        return False
    try:
        with open(str(exe), "rb") as f:
            return needle in f.read()
    except (OSError, TypeError):
        return False


def person_vram_reserve_mib(cfg: dict, mine: list[str]) -> int | None:
    """#12760: Explicit VRAM reserve (MiB) chosen by the user (0 included), or None when unset."""
    val = next((str(mine[i + 1]) for i, a in enumerate(mine[:-1]) if a == "--vram-reserve-mib"), None)
    if val is None:
        key = cfg.get("vram_reserve_mib")
        applied = cfg.get("ui_reserve_applied")
        if key is not None and str(key) != "" and (applied is None or str(key) != str(applied)):
            val = str(key)
    if val is None:
        return None
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def vram_reserve_args(args: list[str], cfg: dict, mine: list[str], exe: str | None, *,
                      announce: bool = True, environ=None, vram_gib: float | None = None) -> list[str]:
    """#12760: Forward profile-driven or user-requested VRAM reserve (`--vram-reserve-mib`) to strata-glimmer
    when the engine binary supports the flag (safe no-op on older binaries without the flag)."""
    import os
    import sys
    from strata_control import glimmer_family

    backend = str(cfg.get("backend") or "cuda").lower()
    if backend == "metal" or cfg.get("unified"):
        return args
    user_mib = person_vram_reserve_mib(cfg, mine)
    profile = glimmer_family.resource_profile(cfg.get(glimmer_family.RESOURCE_PROFILE_KEY))
    env = os.environ if environ is None else environ
    headless = bool(cfg.get("headless"))
    display_floor = (profile == "performance" and not headless and user_mib is None
                     and sys.platform.startswith("linux") and bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")))
    want_mib = glimmer_family.vram_reserve_mib(
        profile, vram_gib, user_mib, headless=headless, unified=bool(cfg.get("unified")), display_floor=display_floor
    )
    has_flag = "--vram-reserve-mib" in args
    if want_mib <= 0 and not has_flag:
        return args
    if not _binary_supports(exe, b"--vram-reserve-mib"):
        if has_flag and "--vram-reserve-mib" not in mine:
            args = _drop_flag(args, "--vram-reserve-mib")
        if announce and (user_mib or profile == "work"):
            print('[strata] VRAM reserve requested, but this Muse Glimmer engine has no --vram-reserve-mib (update Strata)', flush=True)
        return args
    if has_flag and "--vram-reserve-mib" in mine:
        return args
    args = _drop_flag(args, "--vram-reserve-mib")
    if want_mib > 0:
        if announce:
            print(f"[strata] VRAM reserve: keeping {want_mib} MiB free for other apps (--vram-reserve-mib)", flush=True)
        return args + ["--vram-reserve-mib", str(want_mib)]
    return args

def conversation_spill_args(args: list[str], cfg: dict, exe: str | None, *, announce: bool = True) -> list[str]:
    """Forward run config `conversation_spill_persist` (bool; True = save the solo KV cache to disk on
    shutdown and adopt it at start) and `conversation_spill_dir` (root folder) as
    `--conversation-spill-persist` / `--conversation-spill-dir DIR` when the engine binary supports
    the flags (HIP only; matching `slot_cache_args`' binary byte check).  The dir alone does
    nothing: persist must be True, as in the main engine's docs."""
    if cfg.get("conversation_spill_persist") is not True:
        return args
    try:
        with open(str(exe), "rb") as f:
            body = f.read()
    except (OSError, TypeError):
        body = b""
    if b"--conversation-spill-persist" not in body:
        if announce:
            print('[strata] "conversation_spill_persist" is set, but this Muse Glimmer engine has no --conversation-spill-persist: the KV cache is not saved on shutdown (update Strata)', flush=True)
        return args
    out = args
    if "--conversation-spill-persist" not in out:
        out = out + ["--conversation-spill-persist"]
    d = cfg.get("conversation_spill_dir")
    if isinstance(d, str) and d and "--conversation-spill-dir" not in out and b"--conversation-spill-dir" in body:
        out = out + ["--conversation-spill-dir", d]
    elif isinstance(d, str) and d and "--conversation-spill-dir" not in out and b"--conversation-spill-dir" not in body:
        if announce:
            print('[strata] "conversation_spill_dir" is set, but this Muse Glimmer engine has no --conversation-spill-dir: the default spill folder is used', flush=True)
    if announce:
        print("[strata] conversation spill: the solo KV cache is saved to disk on shutdown and adopted at the next start", flush=True)
    return out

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
    # #10827: strip --prompt-cache-spread from saved configs (strata-glimmer rejects it as an unknown flag in --serve mode).
    args = [a for a in args if a != "--prompt-cache-spread"]
    args = slot_cache_args(args, cfg, exe, announce=announce)
    args = vram_reserve_args(args, cfg, mine, exe, announce=announce)
    args = conversation_spill_args(args, cfg, exe, announce=announce)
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
    if top_logprobs(req) is not None and str((getattr(engine, "info", None) or {}).get("logprobs")) != "1":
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


def cpu_image_max_side(cfg: dict) -> int:
    """Only an explicit CPU reader on the native Glimmer image path uses this limit."""
    limit = cfg.get("glimmer_image_max_side", 0)
    if type(limit) is not int or not 0 <= limit <= _MAX_IMAGE_SIDE:
        raise ValueError(f"glimmer_image_max_side must be an integer from 0 to {_MAX_IMAGE_SIDE}")
    if not limit or uses_muse_reader(cfg.get("exe")) or not cfg.get("args"):
        return 0
    args = engine_args(cfg)
    modes = [value for flag, value in zip(args, args[1:]) if flag == "--vision-mode"]
    return limit if "--mmproj" in args and modes and modes[-1].lower() == "cpu" else 0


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


def _check_dims_limit(dims: tuple[int, int] | None, *, without_pillow_limit: int = 0) -> None:
    if dims is None:
        raise ValueError("could not determine image dimensions")
    w, h = dims
    if w <= 0 or h <= 0 or max(w, h) > _MAX_IMAGE_SIDE or w * h > _MAX_IMAGE_PIXELS:
        raise ValueError("image exceeds Muse Glimmer limits (8192 px per side, 16 MP)")
    if without_pillow_limit and max(w, h) > without_pillow_limit:
        raise ValueError("install Pillow to resize images above glimmer_image_max_side")


def normalize_image(data: bytes, *, max_side: int = 0) -> bytes:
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
            _check_dims_limit(_header_dims(raw), without_pillow_limit=max_side)
            return raw
        if raw[:3] == b"\xff\xd8\xff":
            if not raw.rstrip().endswith(b"\xff\xd9"):
                raise ValueError("truncated JPEG image")
            _check_dims_limit(_header_dims(raw), without_pillow_limit=max_side)
            return raw
        if raw[:2] == b"BM" and len(raw) >= 54:
            declared = struct.unpack_from("<I", raw, 2)[0]
            if declared > len(raw):
                raise ValueError("truncated BMP image")
            if _bmp_compression(raw) != 0:
                raise ValueError("compressed BMP requires pillow for conversion to PNG")
            _check_dims_limit(_header_dims(raw), without_pillow_limit=max_side)
            return raw
        raise ValueError("unsupported image format for Muse Glimmer (install pillow for conversion)") from None
    try:
        with Image.open(io.BytesIO(raw), formats=_NATIVE_FORMATS) as im:
            fmt = (im.format or "").upper()
            # #11880: Phone JPEGs with embedded depth/gain-map frames (MPO) set is_animated=True; use primary frame 0.
            if fmt != "MPO" and getattr(im, "is_animated", False):
                raise ValueError("Muse Glimmer requires a still image")
            _check_dims_limit(im.size)
            if fmt == "PNG" and not _has_complete_png_iend(raw):
                raise ValueError("truncated PNG image")
            im.load()
            exif_rot = fmt in ("JPEG", "MPO") and im.getexif().get(0x0112, 1) not in (None, 0, 1)
            bmp_unsupported = fmt == "BMP" and (
                _bmp_compression(raw) != 0 or _bmp_bpp(raw) not in (24, 32)
            )
            resize = max_side and max(im.size) > max_side
            if not resize and fmt in ("PNG", "JPEG", "BMP") and not exif_rot and not bmp_unsupported:
                return raw
            out_im = ImageOps.exif_transpose(im)
            if out_im.mode in ("RGBA", "LA", "P") and "transparency" in out_im.info or out_im.mode in ("RGBA", "LA"):
                rgba = out_im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                out_im = bg
            elif out_im.mode != "RGB":
                out_im = out_im.convert("RGB")
            if resize:
                out_im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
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
    """Projected embedding rows emitted by GlimmerVision::encode_image_file() (#12542).

    Matches the engine's aspect-ratio-preserving grid selection (4 surrounding
    `(floor, ceil)` aligned grid corners bounded by `(image_size // align)^2`,
    choosing minimal relative aspect-ratio error and tie-breaking by larger
    token count), instead of assuming a square `max(w, h)^2` grid.
    """
    align = max(1, patch_size * merge_size)
    max_side = (image_size // align) * align if image_size >= align else align
    max_tokens = (max_side // align) ** 2
    if width is None or height is None or width <= 0 or height <= 0:
        return max_tokens
    min_side = min(max_side, align * 8)
    min_pixels = min_side * min_side
    max_pixels = max_side * max_side
    pixels = float(width) * float(height)
    scale = 1.0
    if pixels > max_pixels:
        scale = math.sqrt(max_pixels / pixels)
    elif pixels < min_pixels:
        scale = math.sqrt(min_pixels / pixels)
    tw = (width * scale) / align
    th = (height * scale) / align
    ar_in = float(width) / float(height)
    best = None
    for nx in {max(1, math.floor(tw)), max(1, math.ceil(tw))}:
        for ny in {max(1, math.floor(th)), max(1, math.ceil(th))}:
            if nx * ny > max_tokens:
                continue
            ar_err = abs((nx / ny) - ar_in) / ar_in
            key = (ar_err, -nx * ny)
            if best is None or key < best[0]:
                best = (key, nx * ny)
    return best[1] if best is not None else max_tokens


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
    return str(path).replace("%", "%25").replace(" ", "%20")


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
