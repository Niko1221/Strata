"""Export an offline BF16 table in the row format consumed by ple::Table.

The optional sample mode tests both native passes without requiring a full GGUF.
No service, registry, model directory or CUDA device is touched.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import ple_codec as codec
import ple_sample as sample


def fingerprint(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def verify(directory, count, book, checks):
    """Check framing and compare selected rows with an independent Python codec."""
    payload = directory / "rows.bin"
    offsets = directory / "offsets.bin"
    size = payload.stat().st_size
    if offsets.stat().st_size != (count + 1) * 8 or not count * 152 <= size <= count * 256:
        raise ValueError("invalid table dimensions")
    with offsets.open("rb") as index, payload.open("rb") as data:
        index.seek(count * 8)
        if struct.unpack("<Q", index.read(8))[0] != size:
            raise ValueError("invalid payload end")
        index.seek(0)
        if index.read(8) != bytes(8):
            raise ValueError("invalid first offset")
        for row, expected in checks:
            index.seek(row * 8)
            start, stop = struct.unpack("<QQ", index.read(16))
            if not 152 <= stop - start <= 256 or stop > size:
                raise ValueError(f"invalid offsets at row {row}")
            data.seek(start)
            encoded = data.read(stop - start)
            if encoded != codec.encode_row(expected, book) or codec.decode_row(encoded, book) != expected:
                raise ValueError(f"row {row} differs from reference")
    return size


def build(exe, source, output, *, samples=False):
    source = source.resolve(strict=True)
    exe = exe.resolve(strict=True)
    stamp = fingerprint(source)
    reference = sample.read_rows(samples=source) if samples else sample.read_rows(gguf=source)
    count, offset = (len(reference), 0) if samples else (sample.TOTAL_ROWS, sample.HEADER)
    output.mkdir(parents=True, exist_ok=False)
    hist = output / "histogram.u64"
    widths = output / "lengths.u8"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        input_file = source
        if samples:
            input_file = Path(tmp) / "sample-rows.bin"
            input_file.write_bytes(b"".join(reference))
        common = [input_file, str(offset), str(count)]
        subprocess.run([exe, "hist", *common, hist], check=True)
        counts = list(struct.unpack("<256Q", hist.read_bytes()))
        if sum(counts) != count * 128 or (samples and counts != sample.histogram(reference)):
            raise ValueError("native histogram mismatch")
        lengths = codec.lengths(counts)
        book = codec.codes(lengths)
        widths.write_bytes(bytes(lengths))
        lut = codec.lut_bytes(book)
        (output / "lut.u16").write_bytes(lut)
        if fingerprint(source) != stamp:
            raise ValueError("input changed before packing")
        subprocess.run([exe, "pack", *common, widths, output / "rows.bin", output / "offsets.bin"], check=True)
    if fingerprint(source) != stamp:
        raise ValueError("input changed during packing")
    ids = range(count) if samples else (
        part["first"] + i for part in sample.manifest()["intervals"] for i in range(sample.ROWS)
    )
    size = verify(output, count, book, zip(ids, reference, strict=True))
    elements = count * 128
    result = {
        "format": "ple-bf16-le-v1",
        "mode": "concatenated samples" if samples else "pinned GGUF layout",
        "source_revision": sample.REVISION,
        "rows": count,
        "reference_checked_rows": len(reference),
        "used_exponents": sum(bool(c) for c in counts),
        "entropy_bits": -sum(c / elements * math.log2(c / elements) for c in counts if c),
        "mean_code_bits": sum(c * n for c, n in zip(counts, lengths)) / elements,
        "payload_bytes": size,
        "runtime_bytes": size + 8 * (count + 1) + len(lut),
        "files": {},
    }
    for name in ("rows.bin", "offsets.bin", "lut.u16", "lengths.u8", "histogram.u64"):
        with (output / name).open("rb") as f:
            result["files"][name] = hashlib.file_digest(f, "sha256").hexdigest()
    # Only a completed export has this manifest. Leave failed runs for diagnosis.
    pending = output / "manifest.partial"
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.rename(output / "manifest.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path, help="compiled ple_pack executable")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gguf", type=Path, help="local BF16 n-gram GGUF with pinned header and samples")
    group.add_argument("--samples", type=Path, help="local directory with the pinned header and 12 sample ranges")
    args = parser.parse_args()
    print(json.dumps(build(args.exe, args.samples or args.gguf, args.out, samples=args.samples is not None), indent=2))
