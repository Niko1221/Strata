"""Prepare MiniCPM-o 5.5 patch rows, speech features and canvas positions.

The companion SYCL engine runs both encoders. No Python model or tensor
framework is required. MCO1 is a local, little-endian request interchange.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import BinaryIO
import struct
import wave

import numpy as np

from gguf_reader import GGUFFile

PATCH, MERGE, RESOLUTION = 14, 4, 448
SAMPLE_RATE, HOP = 16000, 160
IMAGE, SLICE, SOUND = 1, 2, 3
START_END = {IMAGE: (248078, 248079), SLICE: (248088, 248089), SOUND: (248070, 248071)}
UNK = 248077


@dataclass
class Block:
    kind: int
    height: int
    width: int
    values: np.ndarray
    start: int = 0

    @property
    def tokens(self) -> int:
        if self.kind == SOUND:
            return ((self.height + 1) // 2) // 5
        return (self.height // MERGE) * (self.width // MERGE)

    def placeholder(self) -> str:
        tag = {IMAGE: "image", SLICE: "slice"}.get(self.kind)
        left, right = (f"<{tag}>", f"</{tag}>") if tag else ("<|audio_start|>", "<|audio_end|>")
        return left + "<unk>" * self.tokens + right


def patch_shape(width: int, height: int) -> tuple[int, int]:
    """A thumbnail or crop at roughly 448 squared pixels, aligned to both 2x2 reductions."""
    ratio = width / height
    h = int(RESOLUTION / math.sqrt(ratio))
    if not h:
        raise ValueError("Image aspect ratio is too extreme for one tile")
    quantum = PATCH * MERGE
    w, h = (quantum * max(1, round(v / quantum)) for v in (int(h * ratio), h))
    if w * h > 2048 * PATCH * PATCH:
        raise ValueError("Image aspect ratio is too extreme for one tile")
    return w, h


def grid(width: int, height: int, limit: int) -> tuple[int, int]:
    if not 1 <= limit <= 9:
        raise ValueError("Expected 1 to 9 slices")
    n = min(limit, math.ceil(width * height / (RESOLUTION * RESOLUTION)))
    if n <= 1:
        return 0, 0
    cells = ((c, size // c) for size in range(max(n - 1, 2), min(limit, n + 1) + 1)
             for c in range(1, size + 1) if size % c == 0)
    # Use the same order of the two logarithms as OpenBMB's image
    # processor. On a square their rounding breaks a 2x3 / 3x2 tie.
    ratio = math.log(width / height)
    return min(cells, key=lambda pair: abs(ratio - math.log(pair[0] / pair[1])))


def image_blocks(path: Path | BinaryIO, limit: int) -> tuple[list[Block], int]:
    from PIL import Image

    def prepare(image: Image.Image, kind: int) -> Block:
        w, h = image.width // PATCH, image.height // PATCH
        pixels = np.asarray(image, dtype=np.float32) / 255
        pixels = (pixels - 0.5) * 2
        patches = pixels.reshape(h, PATCH, w, PATCH, 3).transpose(0, 2, 4, 1, 3)
        return Block(kind, h, w, patches.reshape(h * w, -1))

    try:
        raw = Image.open(path, formats=("JPEG", "PNG", "WEBP", "BMP"))
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions exceed the decoder limit") from exc
    with raw:
        if raw.width * raw.height > 32 * 1024 * 1024:
            raise ValueError("MiniCPM-o expects images up to 32 megapixels")
        im = raw.convert("RGB")
    cols, rows = grid(*im.size, limit)
    blocks = [prepare(im.resize(patch_shape(*im.size), Image.Resampling.BICUBIC), IMAGE)]
    if cols:
        w, h = patch_shape(max(1, round(im.width / cols)), max(1, round(im.height / rows)))
        full = im.resize((cols * w, rows * h), Image.Resampling.BICUBIC)
        for y in range(rows):
            for x in range(cols):
                tile = full.crop((x * w, y * h, x * w + w, y * h + h))
                blocks.append(prepare(tile, SLICE))
    return blocks, cols


def read_pcm(path: Path | BinaryIO) -> np.ndarray:
    try:
        source = wave.open(str(path) if isinstance(path, Path) else path, "rb")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Expected a readable integer PCM WAV") from exc
    with source as src:
        rate, frames = src.getframerate(), src.getnframes()
        channels, width = src.getnchannels(), src.getsampwidth()
        if not 1 <= channels <= 8 or not 8000 <= rate <= 192000 or not 0 < frames <= 30 * rate:
            raise ValueError("Expected a PCM WAV of up to 30 s, 8..192 kHz, 1..8 channels")
        data = src.readframes(frames)
        if len(data) != frames * channels * width:
            raise ValueError("Truncated WAV data")
    if width == 1:
        x = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 128 - 1
    elif width == 3:
        raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        packed = (raw[:, 0] << 8) | (raw[:, 1] << 16) | (raw[:, 2] << 24)
        x = packed.astype(np.float32) / 2147483648.0
    elif width in (2, 4):
        x = np.frombuffer(data, dtype=f"<i{width}").astype(np.float32) / float(1 << (width * 8 - 1))
    else:
        raise ValueError("Expected an integer PCM WAV")
    x = x.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise ValueError("Use 16 kHz audio or install SciPy for resampling") from exc
        div = math.gcd(rate, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // div, rate // div)
    return x


def _mel_power(power: np.ndarray, filters: np.ndarray) -> np.ndarray:
    # A full clip can start a large BLAS thread team for a small, narrow
    # projection. Each frame is independent. Keep a short tail with the
    # last panel so the library does not switch to a tiny matrix kernel.
    tile = 64
    end = (len(power) - tile // 2) // tile * tile
    if end <= 0:
        return power @ filters.T
    out = np.empty((len(power), len(filters)), dtype=power.dtype)
    frames = power[:end].reshape(-1, tile, power.shape[1])
    np.matmul(frames, filters.T, out=out[:end].reshape(-1, tile, len(filters)))
    np.matmul(power[end:], filters.T, out=out[end:])
    return out


def speech(x: np.ndarray, filters: np.ndarray) -> Block:
    """Whisper log-mel features. Pad before the centered STFT, then keep only the real frames."""
    frames = (len(x) + HOP - 1) // HOP
    if frames < 9 or frames > 3000:
        raise ValueError("Audio needs at least 9 mel frames and may not exceed 30 seconds")
    # Include the trailing zero frame in the dynamic range calculation for
    # short clips. The remaining zero-only frames cannot change the maximum.
    padded = np.pad(x, (0, min(30 * SAMPLE_RATE, (frames + 3) * HOP) - len(x)))
    window = np.hanning(401)[:-1].astype(np.float32)
    segments = np.lib.stride_tricks.sliding_window_view(np.pad(padded, (200, 200), mode="reflect"), 400)
    spectrum = np.fft.rfft(segments[::HOP][:-1] * window)
    power = np.square(np.abs(spectrum)).astype(np.float32)
    log = np.log10(np.maximum(_mel_power(power, filters), 1.e-10))
    features = (np.maximum(log, log.max() - 8) + 4) / 4
    return Block(SOUND, frames, 80, features[:frames])


def mel_filters(model: Path) -> np.ndarray:
    meta = GGUFFile(model).metadata
    if (meta.get("general.architecture"), meta.get("n_mel"), meta.get("n_fft")) != ("whisper", 80, 201):
        raise ValueError("Expected the OpenBMB MiniCPM-o 5.5 audio encoder")
    return np.asarray(meta["filters"], dtype=np.float32).reshape(80, 201)


def image_text(index: int, blocks: list[Block], cols: int) -> str:
    prefix = f"<image_id>{index}</image_id>" + blocks[0].placeholder()
    if not cols:
        return prefix
    lines = ["".join(p.placeholder() for p in blocks[i:i + cols]) for i in range(1, len(blocks), cols)]
    return prefix + "\n".join(lines)


def locate(ids: list[int], blocks: list[Block]) -> None:
    cursor = 0
    for part in blocks:
        first, last = START_END[part.kind]
        try:
            part.start = ids.index(first, cursor) + 1
        except ValueError as exc:
            raise ValueError("Missing media placeholder after tokenization") from exc
        end = part.start + part.tokens
        if ids[part.start:end] != [UNK] * part.tokens or end >= len(ids) or ids[end] != last:
            raise ValueError("Tokenized media span does not match the encoder inputs")
        cursor = end + 1


def positions(ids: list[int], pictures: list[tuple[list[Block], int]]) -> np.ndarray:
    """A picture's overview and crops share a coordinate system. Audio and text are linear."""
    result = np.zeros((len(ids) + 1, 3), dtype="<i4")
    cursor = base = 0
    for blocks, cols in pictures:
        thumb = blocks[0]
        start, stop = thumb.start - 1, blocks[-1].start + blocks[-1].tokens + 1
        result[cursor:start] = np.arange(base, base + start - cursor)[:, None]
        base += start - cursor
        hh, ww = thumb.height // MERGE, thumb.width // MERGE
        h, w = hh, ww
        if cols:
            sh = blocks[1].height // MERGE
            sw = blocks[1].width // MERGE
            h, w = (len(blocks) - 1) // cols * sh, cols * sw
        result[start:stop] = base
        result[start, 1:] = max(0, base - 1)
        result[thumb.start + thumb.tokens, 1:] = (base + h, base + w)
        yy = np.linspace(0, h - 1, hh).round().astype(np.int32)
        xx = np.linspace(0, w - 1, ww).round().astype(np.int32)
        result[thumb.start:thumb.start + thumb.tokens, 1:] += np.stack(
            np.meshgrid(yy, xx, indexing="ij"), axis=-1).reshape(-1, 2)
        for index, block in enumerate(blocks[1:]):
            y = base + index // cols * sh
            x = base + index % cols * sw
            end = block.start + block.tokens
            result[block.start - 1, 1:] = (y, x)
            result[block.start:end, 1:] = np.stack(
                np.meshgrid(np.arange(y, y + sh), np.arange(x, x + sw), indexing="ij"), axis=-1).reshape(-1, 2)
            result[end, 1:] = (y + sh - 1, x + sw - 1)
            if (index + 1) % cols == 0 and index + 2 < len(blocks):
                result[end + 1:blocks[index + 2].start - 1, 1:] = (y + sh - 1, base + w)
        cursor = stop
        base += max(h, w) + 1
    result[cursor:] = np.arange(base, base + len(result) - cursor)[:, None]
    return result


def save(path: Path, ids: list[int], pictures: list[tuple[list[Block], int]], sounds: list[Block],
         order: list[Block] | None = None) -> None:
    blocks = order if order is not None else [b for pic, _ in pictures for b in pic] + sounds
    if not 1 <= len(blocks) <= 40:
        raise ValueError("One request can carry 1 to 40 encoded tiles and clips in total")
    locate(ids, blocks)
    pos = positions(ids, pictures)
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"MCO1", len(ids), len(blocks)))
        out.write(pos.tobytes())
        for b in blocks:
            out.write(struct.pack("<IIII", b.kind, b.start, b.height, b.width))
            out.write(b.values.astype("<f4", copy=False).tobytes())


@dataclass
class ChatMedia:
    placeholders: dict[str, str]
    pictures: list[tuple[list[Block], int]]
    sounds: list[Block]
    order: list[Block]

    def expand(self, prompt: str) -> str:
        # Expand only markers created by this request, after the frontend has
        # escaped literal control tokens in user text and before tokenization.
        pieces = []
        for marker, control in self.placeholders.items():
            before, tag, prompt = prompt.partition(marker)
            if not tag or marker in prompt:
                raise ValueError("The chat template did not preserve the media order")
            pieces.extend((before, control))
        return "".join(pieces) + prompt

    def write(self, ids: list[int]) -> Path:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mco", delete=False) as stream:
            path = Path(stream.name)
        try:
            save(path, ids, self.pictures, self.sounds, self.order)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path


def prepare_chat(request: dict, arguments: list[str]):
    """Resolve inline OpenAI parts before Strata's text-only normalization.

    Model paths come exclusively from the launch configuration. Clients
    supply data URLs and base64 WAV bytes, never file names or URLs to fetch.
    """
    import base64
    import io
    import uuid

    placeholders = {}

    def marker(control):
        key = f"\u2060minicpmo-{uuid.uuid4().hex}\u2060"
        placeholders[key] = control
        return key

    def file_of(encoded):
        if not isinstance(encoded, str) or not encoded or len(encoded) > 32 * 1024 * 1024:
            raise ValueError("Expected up to 32 MiB of base64 data per attachment")
        try:
            return io.BytesIO(base64.b64decode(encoded, validate=True))
        except ValueError as exc:
            raise ValueError("Invalid base64 media") from exc

    messages = request.get("messages")
    if not isinstance(messages, list):
        return request, None
    text_messages = list(messages)
    pictures, sounds, order = [], [], []
    filters = None
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        content = message["content"]
        if not any(isinstance(p, dict) and p.get("type") in ("input_audio", "image_url", "input_image") for p in content):
            continue
        if message.get("role") != "user":
            raise ValueError("MiniCPM-o expects media in user messages")
        items = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("Expected a text, image_url or input_audio part")
            kind = part.get("type")
            if kind in ("text", "input_text") and isinstance(part.get("text"), str):
                items.append(part["text"])
                continue
            if len(order) >= 40:
                raise ValueError("Too many media parts")
            try:
                if kind in ("image_url", "input_image"):
                    if "--vision" not in arguments:
                        raise ValueError("Start the MiniCPM-o server with a vision model")
                    url = part.get("image_url")
                    if isinstance(url, dict):
                        url = url.get("url")
                    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
                        raise ValueError("MiniCPM-o expects image_url as a base64 image data URL")
                    blocks, cols = image_blocks(file_of(url.split(";base64,", 1)[1]), 9)
                    items.append(marker(image_text(len(pictures), blocks, cols)))
                    pictures.append((blocks, cols))
                    order.extend(blocks)
                elif kind == "input_audio":
                    info = part.get("input_audio")
                    if "--audio" not in arguments:
                        raise ValueError("Start the MiniCPM-o server with an audio model")
                    if not isinstance(info, dict) or info.get("format") != "wav":
                        raise ValueError("MiniCPM-o input_audio needs a PCM WAV")
                    if filters is None:
                        filters = mel_filters(Path(arguments[arguments.index("--audio") + 1]))
                    block = speech(read_pcm(file_of(info.get("data"))), filters)
                    sounds.append(block)
                    items.append(marker(block.placeholder()))
                    order.append(block)
                else:
                    raise ValueError("Expected a text, image_url or input_audio part")
            except (OSError, EOFError, wave.Error) as exc:
                raise ValueError("Unreadable MiniCPM-o media input") from exc
        text_messages[i] = {**message, "content": "\n".join(items)}
    if not order:
        return request, None
    if request.get("strata_prefix") or request.get("strata_mcp"):
        raise ValueError("MiniCPM-o media requests cannot use prefix pinning or MCP")
    if len(order) > 40:
        raise ValueError("Too many MiniCPM-o tiles and clips")
    return {**request, "messages": text_messages}, ChatMedia(placeholders, pictures, sounds, order)
