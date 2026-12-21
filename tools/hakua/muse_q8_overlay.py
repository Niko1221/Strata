"""Copy selected Q8_0 expert stacks to a Muse overlay without changing the 30B GGUF.

Place next to muse_moe4_split.py, or put its tools/hakua directory on PYTHONPATH.
The pinned conversion receipt identifies the full model. This operation reads its
header and requested tensors, without computing a new full-model digest.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys

from muse_moe4_split import CHUNK, _Stream, _encode_string, _new_outputs, _pending, stream
from dense_to_moe_gguf import ggml_nbytes
import muse_q8_experts as q8
from muse_weight_io import MuseBusyError, model_io


SOURCE_SHA256 = "6d8dd38f476e2647cb8b5cb354e76758747fdefd227cdbf57ae13095835b0d1c"
SOURCE_BYTES = 29_618_511_808
LAYERS, EMBEDDING, WIDTH = 52, 6656, 4992
PREFIX = "strata.muse.overlay."


def parse_layers(text):
    if not isinstance(text, str) or not re.fullmatch(r"\d{1,2}(,\d{1,2})*", text, re.ASCII):
        raise ValueError("expected comma-separated layer numbers, e.g. 0,2,3")
    numbers = sorted(map(int, text.split(",")))
    if numbers[-1] >= LAYERS or len(numbers) != len(set(numbers)):
        raise ValueError(f"expected distinct layers in 0..{LAYERS-1}")
    return numbers


def identity(path):
    """Get the Win32 volume serial, file index and last-write FILETIME."""
    stat = path.stat()
    # CPython 3.12 exposes the extended NTFS serial in st_dev.
    if not 0 < stat.st_ino < 1 << 64 or stat.st_mtime_ns % 100:
        raise ValueError("expected an NTFS file index and 100 ns timestamps")
    file_id = f"{stat.st_dev & 0xffffffff:08x}-{stat.st_ino:016x}"
    return file_id, stat.st_mtime_ns // 100 + 116444736000000000, stat.st_size


def _layout(stack, source, reader, layers, rate):
    receipt = _Stream(stack, source.with_suffix(".receipt.json"), rate)
    expected = q8.details(SOURCE_SHA256, SOURCE_BYTES)
    if not 0 < receipt.size <= CHUNK or json.loads(receipt.read(receipt.size)) != expected:
        raise ValueError("expected the pinned Q8_0 MoE-4 conversion receipt")
    dense = _Stream(stack, source.with_suffix(".dense-header"), rate)
    if dense.size != q8.HEADER_SIZE:
        raise ValueError("unexpected dense header length")
    # Rebuild the exact MoE header from the independently pinned dense header.
    header, tensors, total = q8.plan(dense.read(dense.size))
    if total != SOURCE_BYTES or reader.size != total or reader.read(len(header)) != header:
        raise ValueError("Q8_0 GGUF differs from the conversion plan")
    wanted = {}
    for n in layers:
        for role in ("gate", "up", "down"):
            dims = (WIDTH, EMBEDDING) if role == "down" else (EMBEDDING, WIDTH)
            wanted[f"blk.{n}.ffn_{role}_exps.weight"] = (8, (*dims, 4))
    chosen = [t for t in tensors if t.name in wanted]
    if (len(chosen) != len(wanted)
            or {t.name: (t.type_id, tuple(t.dims)) for t in chosen} != wanted):
        raise ValueError("missing, repeated or incompatible Q8_0 expert stacks")
    return len(header), sorted(chosen, key=lambda t: t.offset)


def _header(tensors, layers, file_id, mtime):
    def text(key, value):
        return _encode_string(key) + struct.pack("<I", 8) + _encode_string(value)

    def integer(key, value, *, u32=False):
        return _encode_string(key) + (struct.pack("<II", 4, value) if u32 else struct.pack("<IQ", 10, value))

    records = [
        text("general.architecture", "muse-glimmer"),
        integer("general.alignment", 32, u32=True),
        integer(PREFIX + "version", 1, u32=True),
        text(PREFIX + "source_sha256", SOURCE_SHA256),
        integer(PREFIX + "source_bytes", SOURCE_BYTES),
        text(PREFIX + "layers", ",".join(map(str, layers))),
        text(PREFIX + "source_file_id", file_id),
        integer(PREFIX + "source_mtime", mtime),
        integer(PREFIX + "overlay_bytes", 0),
    ]
    result = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(records)))
    result.extend(b"".join(records))
    size_field = len(result) - 8
    payload = 0
    for t in tensors:
        result.extend(_encode_string(t.name))
        result.extend(struct.pack("<I3QIQ", 3, *t.dims, t.type_id, payload))
        count = ggml_nbytes(t.type_id, t.dims)
        if count % 32 or t.offset % 32:
            raise ValueError("misaligned expert stack")
        payload += count
    result.extend(bytes(-len(result) % 32))
    total = len(result) + payload
    struct.pack_into("<Q", result, size_field, total)
    return result, total


def _advance(reader, offset):
    """Skip whole unselected MiB ranges on the existing direct_blocks handle."""
    if not reader.pos <= offset <= reader.size:
        raise ValueError("overlapping or out-of-bounds expert stacks")
    aligned = offset // CHUNK * CHUNK
    if aligned > reader.file.pos:
        reader.file.skip_to(aligned)
        reader.rest = b""
        reader.pos = aligned
    count = offset - reader.pos
    if count > 2 * CHUNK or len(reader.read(count)) != count:
        raise EOFError("truncated source before selected experts")


def _copy(reader, start, tensors, out):
    hashes = bytearray()
    for t in tensors:
        _advance(reader, start + t.offset)
        digest = hashlib.sha256()
        for data in stream(reader, ggml_nbytes(t.type_id, t.dims)):
            digest.update(data)
            out.write(data)
        hashes.extend(digest.hexdigest().encode("ascii"))
        print("copied", t.name, out.pos, file=sys.stderr, flush=True)
    return hashes


def _check(overlay, sidecar, header, total, tensors, *, expected=None, reader=None, start=0):
    if overlay.size != total or overlay.read(len(header)) != header:
        raise ValueError("incorrect overlay length, source identity or directory")
    if sidecar.size != len(tensors) * 64:
        raise ValueError("incorrect tensor digest count")
    hashes = sidecar.read(sidecar.size)
    if len(hashes) != sidecar.size or (expected is not None and hashes != expected):
        raise ValueError("tensor digest sidecar readback mismatch")
    for i, t in enumerate(tensors):
        if reader is not None:
            _advance(reader, start + t.offset)
        digest = hashlib.sha256()
        for data in stream(overlay, ggml_nbytes(t.type_id, t.dims)):
            if reader is not None and reader.read(len(data)) != data:
                raise ValueError(f"source bytes differ for {t.name}")
            digest.update(data)
        if digest.hexdigest().encode("ascii") != hashes[64*i:64*(i+1)]:
            raise ValueError(f"incorrect digest for {t.name}")
        print("verified", t.name, overlay.pos, file=sys.stderr, flush=True)
    if overlay.read(1) or sidecar.read(1):
        raise ValueError("unexpected trailing data")


@model_io()
def split(source, output, layers, *, mib_per_s=64, verify=False, dry_run=False,
          source_file_id=None, source_mtime=None, reserve=4 << 30):
    """Use --verify to compare every selected byte directly to the source."""
    if os.name != "nt":
        raise OSError("the Muse overlay requires Windows exclusive unbuffered file handles")
    if type(mib_per_s) is not int or not 1 <= mib_per_s <= 512 or (verify and dry_run):
        raise ValueError("invalid mode or rate, expected 1..512 MiB/s")
    layers = parse_layers(layers)
    source, output = Path(source), Path(output)
    if any(p.suffix.lower() != ".gguf" for p in (source, output)):
        raise ValueError("source and output must be .gguf paths")
    sidecar = output.with_suffix(output.suffix + ".sha256")
    with ExitStack() as stack:
        before = identity(source)
        file_id, mtime, size = before
        if (size != SOURCE_BYTES or (source_file_id is not None and source_file_id != file_id)
                or (source_mtime is not None and source_mtime != mtime)):
            raise ValueError("unexpected Q8_0 source size, file ID or modification time")
        reader = _Stream(stack, source, mib_per_s)
        if identity(source) != before:
            raise ValueError("source identity changed when opening")
        start, tensors = _layout(stack, source, reader, layers, mib_per_s)
        header, total = _header(tensors, layers, file_id, mtime)
        result = dict(source_file_id=file_id, source_mtime=mtime, source_bytes=size,
                      source_sha256=SOURCE_SHA256, source_rehashed=False, layers=layers,
                      tensors=len(tensors), overlay=str(output), overlay_bytes=total,
                      sha256_bytes=64 * len(tensors), mode="plan" if dry_run else "verify" if verify else "split")
        if dry_run:
            return result
        if verify:
            out, info = [_Stream(stack, p, mib_per_s) for p in (output, sidecar)]
            _check(out, info, header, total, tensors, reader=reader, start=start)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            _new_outputs([output, sidecar], total + result["sha256_bytes"], reserve)
            out, info = [_Stream(stack, _pending(p), mib_per_s, create=True, reserve=reserve)
                         for p in (output, sidecar)]
            out.write(header)
            hashes = _copy(reader, start, tensors, out)
            out.finish()
            info.write(hashes)
            info.finish()
            _check(out, info, header, total, tensors, expected=hashes)
        if identity(source) != before:
            raise ValueError("source identity changed during overlay operation")
        if not verify:
            # A visible GGUF always has its fully read-back digest sidecar.
            info.rename_to(sidecar)
            out.rename_to(output)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", required=True, help="zero-based layer numbers, e.g. 0,2,3")
    parser.add_argument("--source-file-id", help="require the file ID returned by --dry-run")
    parser.add_argument("--source-mtime", type=int, help="require the FILETIME returned by --dry-run")
    parser.add_argument("--mib-per-s", type=int, default=64)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate the source header and calculate sizes")
    mode.add_argument("--verify", action="store_true", help="check the saved pair against selected source bytes")
    args = parser.parse_args(argv)
    try:
        result = split(**vars(args))
    except MuseBusyError as exc:
        print(str(exc), file=sys.stderr)
        return 75
    except (ValueError, OSError, EOFError, MemoryError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
