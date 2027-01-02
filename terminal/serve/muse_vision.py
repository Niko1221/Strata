"""Muse 1.5 still images. Validate before the generic URL and tool-image paths."""
import base64
import io
import struct

MAX_IMAGES = 4
MAX_BYTES = 8 * 1024 * 1024
PATCH, START, END = 200092, 200080, 200081


def inline(source):
    if not isinstance(source, str) or len(source) > 32 + 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("Muse needs an inline image of at most 8 MiB")
    header, _, body = source.partition(",")
    if header.lower() not in ("data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"):
        raise ValueError("Muse accepts only inline base64 PNG, JPEG or WebP")
    try:
        data = base64.b64decode(body, validate=True)
    except ValueError:
        raise ValueError("invalid base64 image") from None
    if not data or len(data) > MAX_BYTES:
        raise ValueError("empty or oversized Muse image")
    return data


def validate(sources):
    if len(sources) > MAX_IMAGES:
        raise ValueError("Muse accepts up to four images per request")
    for src in sources:
        inline(src)


def prepare_tool_images(messages, other_sources):
    """Reserve space for user pictures. Never fetch a URL or open a tool path."""
    validate(other_sources)
    remaining = MAX_IMAGES - len(other_sources)
    for message in messages:
        content = message.get("content")
        if message.get("role") != "tool" or not isinstance(content, list):
            continue
        for index, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "image":
                continue
            try:
                if not remaining:
                    raise ValueError("Muse accepts up to four images per request")
                inline(part.get("source"))
            except ValueError as error:
                content[index] = {"type": "text", "text": f"[image omitted: {error}]"}
            else:
                remaining -= 1


def rgb(data, *, force=False):
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as im:
            fmt = (im.format or "").upper()
            # #11880: MPO phone JPEGs embed a second gain-map/depth frame (is_animated=True); read primary frame 0.
            if max(im.size) > 8192 or im.width * im.height > 16_000_000 or (fmt != "MPO" and getattr(im, "is_animated", False)):
                raise ValueError("Muse needs a still image up to 16 MP and 8192 pixels per side")
            pixels = ImageOps.exif_transpose(im).convert("RGB")
            return struct.pack("<II", *pixels.size) + pixels.tobytes()
    except (Image.DecompressionBombError, OSError, SyntaxError, OverflowError, struct.error):
        raise ValueError("invalid or oversized Muse image") from None


def markers(ids, count):
    # Only template markers are special. Literal tags in content were escaped
    # before tokenization. Avoid double-wrapping <|image_start|> / <|image_end|>.
    img_tok = 200090
    if sum(1 for tok in ids if tok in (PATCH, img_tok)) != count:
        raise ValueError("the Muse prompt and its images do not match")
    out = []
    n = len(ids)
    for i, token in enumerate(ids):
        if token in (PATCH, img_tok):
            if not out or out[-1] != START:
                out.append(START)
            out.append(PATCH)
            if i + 1 >= n or ids[i + 1] != END:
                out.append(END)
        else:
            out.append(token)
    return out
