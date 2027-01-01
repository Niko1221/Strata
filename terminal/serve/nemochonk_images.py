"""NemoChonk pictures on the ncx engine: the prompt holds one [IMG] per merged-grid cell, laid out the way mistral_common lays them out.

The pack's template writes ONE `[IMG]` (id 10) per picture.  The ncx engine (engine/src/nemochonk/ncx/ncx_serve.inc, the `image=<path>` GEN keys) encodes each picture to a merged grid
gh x gw and refuses the request unless the prompt holds exactly sum(gh*gw) id-10 placeholders, in picture order (`ERR image_token_count 1 placeholders vs N image tokens`: every picture
request failed on 0.2.35).  So serve writes each picture's tokens itself, as mistral_common does and as the engine's own ncx_vision_image_tokens() does: gh rows of gw x [IMG] each
followed by [IMG_BREAK] (12), the very last [IMG_BREAK] being [IMG_END] (13); gh*(gw+1) tokens.  The engine replaces only the [IMG] embeddings; the other two keep their own.

The grid is the engine's size rule (ncx_vision_img.cpp, ncx_load_image_rgb with no target size): the longer side is brought down to at most 1540 px (both sides divided by the same
ratio, rounded half away from zero like std::round), then each side is rounded UP to a multiple of 28 (patch 14 x spatial merge 2): gh = H/28, gw = W/28.  64 px -> 3 x 3, 448 px ->
16 x 16.  The sizes are read from the very file the engine reads (the PNG / JPEG / BMP / GIF header that stb_image reads; Pillow for anything else), so the counts always agree.

The community engine (nc_main.cpp, INFO engine=strata-nemochonk-serve-0) expands one [IMG] per picture by itself: its prompt is left as it is (expands_in_serve).
"""
from __future__ import annotations

import struct

IMG_ID, IMG_BREAK_ID, IMG_END_ID = 10, 12, 13
CELL = 28                      # patch 14 x spatial merge 2: one merged token per 28 x 28 px
MAX_SIDE = 1540                # ncx_load_image_rgb's max_side (mistral_common's max_image_size)
MAX_PIXELS = 64 * 1000 * 1000  # the engine refuses a file above 64 MP before decoding it


def expands_in_serve(info) -> bool:
    """True for ncx (CUDA/HIP), ncsy (Intel SYCL), and Metal (Apple Silicon) pack engines: they want every grid cell's [IMG] in the prompt.
    False for legacy CUDA community engine (`engine=strata-nemochonk-serve-0` with non-metal backend)."""
    d = info or {}
    return str(d.get("engine") or "").startswith(("ncx", "ncsy")) or str(d.get("backend") or "").lower() == "metal"


def image_size(data: bytes) -> tuple[int, int]:
    """(width, height) of a picture file's bytes, as stb_image reads them: PNG IHDR, the JPEG frame header, the BMP info header (a negative height is a top-down file), the GIF
    logical screen.  Anything else through Pillow.  A ValueError when the size cannot be read."""
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
            w, h = struct.unpack(">II", data[16:24])
            return int(w), int(h)
        if data[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", data[6:10])
            return int(w), int(h)
        if data[:2] == b"BM":
            hsz = struct.unpack("<I", data[14:18])[0]
            if hsz == 12:
                w, h = struct.unpack("<HH", data[18:22])
            else:
                w, h = struct.unpack("<ii", data[18:26])
            return abs(int(w)), abs(int(h))
        if data[:3] == b"\xff\xd8\xff":
            return _jpeg_size(data)
    except struct.error:
        raise ValueError("the picture's header is cut short") from None
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception as e:  # noqa: BLE001 - any failure is a picture that cannot be read
        raise ValueError(f"the picture's size could not be read ({e})") from None


def _jpeg_size(data: bytes) -> tuple[int, int]:
    """The size in a JPEG's first frame header (SOF0..SOF15 but DHT / JPG / DAC)."""
    i, n = 2, len(data)
    while i < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        m = data[i]
        i += 1
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            continue
        if m == 0xD9:
            break
        seg = struct.unpack(">H", data[i:i + 2])[0]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[i + 3:i + 7])
            return int(w), int(h)
        i += seg
    raise ValueError("the JPEG has no frame header")


def _round(x: float) -> int:
    """std::round for x >= 0: half away from zero (Python's round() rounds half to even)."""
    r = int(x // 1)
    return r + 1 if x - r >= 0.5 else r


def _cells(side: int) -> int:
    """`((int)side - 1) / 28 * 28 + 28` of the engine, in cells (C's division truncates toward zero: a 0 px side is one cell)."""
    return (side - 1) // CELL + 1 if side >= 1 else 1


def cap_side(data: bytes, side: int) -> bytes:
    """The picture with its longer side shrunk to `side` pixels (the run config's nemochonk_image_max_side), a JPEG as JPEG
    and anything else as PNG.  Unchanged when it already fits, when `side` is 0 or less, without Pillow, and when Pillow cannot read it."""
    if side <= 0 or max(image_size(data)) <= side:
        return data
    try:
        import io
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            small = ImageOps.exif_transpose(im)
            w, h = small.size
            scale = side / max(w, h)   # from the side itself: a scale taken from an area can leave a narrow picture over the cap
            small = small.resize((min(side, max(1, round(w * scale))), min(side, max(1, round(h * scale)))), Image.LANCZOS)
            out = io.BytesIO()
            if data[:3] == b"\xff\xd8\xff":
                small.convert("RGB").save(out, format="JPEG", quality=95)
            else:
                small.save(out, format="PNG")
            return out.getvalue()
    except Exception:  # noqa: BLE001 - the engine says what it thinks of a picture Pillow cannot read
        return data


def grid(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """(gh, gw): the merged grid ncx encodes a width x height picture to (ncx_load_image_rgb, then NcxVision::encode: grid = size / 28)."""
    ww, hh = float(width), float(height)
    ratio = max(hh / max_side, ww / max_side)
    if ratio > 1.0:
        ww = float(_round(ww / ratio))
        hh = float(_round(hh / ratio))
    return _cells(int(hh)), _cells(int(ww))


def tokens(gh: int, gw: int) -> list[int]:
    """One picture's prompt tokens (ncx_vision_image_tokens): gh rows of gw x [IMG] + [IMG_BREAK], the last [IMG_BREAK] being [IMG_END]."""
    out: list[int] = []
    for r in range(gh):
        out += [IMG_ID] * gw
        out.append(IMG_END_ID if r + 1 == gh else IMG_BREAK_ID)
    return out


def file_grid(path) -> tuple[int, int]:
    """grid() of a picture file serve wrote for the engine.  A ValueError for a file the engine would refuse (unreadable size, over 64 MP)."""
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    try:
        w, h = image_size(head)
    except ValueError:
        with open(path, "rb") as f:          # a JPEG with a long EXIF / ICC block before its frame header
            w, h = image_size(f.read())
    if w <= 0 or h <= 0:
        raise ValueError("the picture has no pixels")
    if w * h > MAX_PIXELS:
        raise ValueError(f"the picture is {w} x {h} px ({w * h / 1e6:.0f} MP); NemoChonk reads pictures of at most {MAX_PIXELS // 1000000} MP: send a smaller one")
    return grid(w, h)


def expand(ids: list[int], files: list) -> list[int]:
    """The prompt with each picture's single [IMG] (the template's, in picture order) replaced by its whole grid (tokens()).  A ValueError when the prompt's [IMG] count is not the
    picture count (a control token's text typed in a message is plain text, so every id 10 is the template's; a picture the template does not write, as in a tool message, is a 400)."""
    grids = [file_grid(p) for p in files]
    if sum(1 for t in ids if t == IMG_ID) != len(grids):
        raise ValueError(f"the prompt and its pictures do not match ({sum(1 for t in ids if t == IMG_ID)} [IMG] for {len(grids)} pictures)")
    out: list[int] = []
    k = 0
    for t in ids:
        if t == IMG_ID:
            out += tokens(*grids[k])
            k += 1
        else:
            out.append(t)
    return out
