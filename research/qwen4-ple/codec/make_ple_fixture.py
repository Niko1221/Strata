"""Generate a bounded, deterministic little-endian test vector for ple_cuda_test."""

import argparse
import hashlib
from pathlib import Path
from random import Random
import struct

from ple_codec import codes, lengths, lut_bytes, encode_row, decode_row


def build():
    rng = Random(0x504C45)
    hist = [0] * 256
    symbols = [0, 1, *range(100, 140), 254, 255]
    for i, s in enumerate(symbols):
        hist[s] = 1 << (i % 19)
    hist[127] = 1 << 50
    widths = lengths(hist)
    book = codes(widths)
    if book[127] != (0, 1) or max(widths) != 11:
        raise AssertionError("fixture needs one-bit and eleven-bit codes")
    dense = [s for s in symbols if widths[s] <= 6]
    rows, status, expected = [], [], []

    def good(words):
        row = struct.pack("<128H", *words)
        encoded = encode_row(row, book)
        if decode_row(encoded, book) != row:
            raise AssertionError("CPU roundtrip failed")
        rows.append(encoded)
        expected.append(row)
        status.append(0)

    def bad(encoded, error):
        try:
            decode_row(encoded, book)
        except ValueError:
            pass
        else:
            raise AssertionError("corrupt row survived CPU decoding")
        rows.append(encoded)
        expected.append(bytes(256))
        status.append(error)

    def words(exps):
        return [(s << 7) | (rng.getrandbits(16) & 0x807F) for s in exps]

    good(words([127] * 128))
    for i in range(39):
        exps = [dense[rng.getrandbits(16) % len(dense)] for _ in range(128)]
        for j in range(i % 19 + 1):
            exps[(13 * j + i) % 128] = symbols[(i + j) % len(symbols)]
        good(words(exps))
    good([0, 0x8000, 1, 0x807F, 0x7F80, 0xFF80, 0x7F81, 0xFFC1] * 4 + [0x3F80] * 96)
    good(words([93] + [127] * 127))  # absent exponent
    good(words([widths.index(11)] * 128))  # valid codes, packed row too long
    if any(len(x) >= 256 for x in rows[:-2]) or any(len(x) != 256 for x in rows[-2:]):
        raise AssertionError("unexpected escape")

    zeros = rows[0]
    bad(zeros[:-1], 4)
    bad(bytes(257), 4)
    bad(zeros[:128] + struct.pack("<4H", 31, 33, 32, 32) + zeros[136:], 8)
    bad(zeros + b"\0", 8)
    padded = next(x for x in rows[:-2] if sum(struct.unpack_from("<4H", x, 128)) % 8)
    bad(padded[:-1] + bytes([padded[-1] | 1]), 16)
    # Right-to-left stream 1 ends at absolute bit 32. Make its last one-bit
    # code start with 1, so the decoder would have to read past the group.
    bad(zeros[:140] + b"\x80" + zeros[141:], 32)
    bad(zeros[:128] + struct.pack("<4H", 33, 32, 32, 32) + bytes(17), 64)

    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    n, count = len(rows), 37
    a = [0, 41, 42, 40, 3, 3, *range(n - 7, n), n, 0xFFFFFFFF]
    a += [rng.getrandbits(16) % 41 for _ in range(count - len(a))]
    b = [1, 0, 0, 41, n, 0xFFFFFFFF, *reversed(range(n - 7, n))]
    b += [rng.getrandbits(16) % 41 for _ in range(count - len(b))]
    meta = bytes(widths) + lut_bytes(book) + struct.pack(f"<{n + 1}Q", *offsets) + struct.pack(f"<{n}I", *status) + b"".join(expected) + struct.pack(f"<{count * 2}I", *a, *b)
    start = (24 + len(meta) + 4095) & ~4095
    header = struct.pack("<8s4I", b"PLETST1\0", n, count, offsets[-1], start)
    body = (header + meta).ljust(start, b"\0") + b"".join(rows)
    return body + bytes(-len(body) % 4096)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=Path("ple-mini.bin"))
    p.add_argument("--check", action="store_true", help="compare existing file, write nothing")
    args = p.parse_args()
    data = build()
    if args.check:
        if args.file.stat().st_size != len(data) or args.file.read_bytes() != data:
            raise SystemExit("fixture does not match CPU reference")
    else:
        args.file.write_bytes(data)
    print(f"{len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}")
