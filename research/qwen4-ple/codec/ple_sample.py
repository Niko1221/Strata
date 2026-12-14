"""Check a fixed BF16 PLE sample on CPU and optionally build local CUDA fixtures.

The inputs must match the pinned header and 12 ranges. With --samples, supply
header.gguf.part and rows-<first>.bin files. Only --fetch uses the network.
The JSON goes to stdout. CUDA fixtures include reference weights, so keep
those files local. This script does not run CUDA.
"""

import argparse
from hashlib import sha256
from itertools import accumulate
import json
import math
from pathlib import Path
import struct
from urllib.request import Request, urlopen

import ple_codec as codec


MODEL = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REVISION = "5ad37d0645bfce69cab202c1077fad1243e25bed"
FILENAME = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
TOTAL_ROWS, ROWS, HEADER = 160_003_584, 1024, 192
STRIDE = codec.ROW.size
TOTAL_BYTES = HEADER + TOTAL_ROWS * STRIDE
HEADER_HASH = "5a81afe35790442d5771a4440430edc8614cb3885cbf61c2213fb65753139759"
# Immutable sample manifest. Each block is centred in one twelfth of the table.
HASHES = (
    "9458608125a53049bef9f2ed022eacc061fd92723c4acd93b991c728b3102f25",
    "9022817863971b47f223c7dd4a1fb309c4e0d654eee019525ded61677f24f07f",
    "d3516f582e9bb1cafde74967bd7c55a09759d424435184e38cb10f46e7500179",
    "fe1ad1d4b2c1cae8ac55e22ec1111ecec50b461df09dd3c770c8823188fbf3d0",
    "ffdeca773309bb4a080371a5d9e5a7ed73e9714d91a08ffa19901aacfb2764b1",
    "44d78e9b03f78cb57ad5b102f19dbec65433fdfb6c5642b7ce2d57e970cd3edb",
    "9e9f1a232305002c39cf6594a4c5b64914b4d4c7586ddeaedc4951050bcac0ab",
    "2308470ad5ab72c55709c069066c9d09201e62ed753aeb4d069af6f997e2cc8f",
    "eb2f05e988c68f913ccffad294b3e75b3f0c7744e07b5a2e58755a0390fa9732",
    "ac5e4a6437284003c7bc0f926d9cd392635bbf5fc25d9e7db32ce7b9f67ceb6e",
    "07a00acc9434d91df7b4edba291749f535aed0031064ea7d9677c40293e8d185",
    "e8a01f01721819bad697ff74a735e260ca8db28e1f0ee96558d94f45e3928450",
)


def manifest():
    intervals = []
    for i, digest in enumerate(HASHES):
        first = TOTAL_ROWS * (2 * i + 1) // (2 * len(HASHES)) - ROWS // 2
        intervals.append(dict(first=first, rows=ROWS, name=f"rows-{first}.bin", sha256=digest))
    return dict(model=MODEL, revision=REVISION, path=FILENAME, bytes=TOTAL_BYTES, header_sha256=HEADER_HASH, intervals=intervals)


def fetch_range(offset, size):
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{FILENAME}"
    span = f"{offset}-{offset + size - 1}"
    request = Request(f"{url}?download=true&sample={offset}", headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{TOTAL_BYTES}" or response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("expected an exact, unencoded HTTP range")
        return response.read(size + 1)


def read_rows(*, gguf=None, samples=None, fetch=False):
    if sum((gguf is not None, samples is not None, fetch)) != 1:
        raise ValueError("select exactly one input")
    if gguf is not None and gguf.stat().st_size != TOTAL_BYTES:
        raise ValueError("wrong size for the pinned BF16 GGUF")

    def get(name, offset, size, digest):
        if fetch:
            data = fetch_range(offset, size)
        elif samples is not None:
            with (samples / name).open("rb") as f:
                data = f.read(size + 1)
        else:
            with gguf.open("rb", buffering=0) as f:
                f.seek(offset)
                data = f.read(size)
        if len(data) != size or sha256(data).hexdigest() != digest:
            raise ValueError(f"bad length or SHA-256 for {name}")
        return data

    # The pinned digest fixes the full directory, including the data offset.
    header = get("header.gguf.part", 0, HEADER, HEADER_HASH)
    name = b"per_layer_token_embd.weight"
    dims = struct.unpack_from("<IQQIQ", header, header.index(name) + len(name))
    if struct.unpack_from("<4sIQ", header) != (b"GGUF", 3, 1) or dims != (2, 128, TOTAL_ROWS, 30, 0):
        raise ValueError("expected a single BF16 PLE tensor")
    rows = []
    for part in manifest()["intervals"]:
        b = get(part["name"], HEADER + STRIDE * part["first"], ROWS * STRIDE, part["sha256"])
        rows.extend(b[i : i + STRIDE] for i in range(0, len(b), STRIDE))
    return rows


def histogram(rows):
    counts = [0] * 256
    for row in rows:
        for word in codec.ROW.unpack(row):
            counts[(word >> 7) & 255] += 1
    return counts


def measure(train, test):
    """Count natural raw fallbacks and require byte equality, including NaNs."""
    widths = codec.lengths(histogram(train))
    book = codec.codes(widths)
    h = histogram(test)
    packed = []
    unseen = 0
    for i, row in enumerate(test):
        data = codec.encode_row(row, book)
        if codec.decode_row(data, book) != row:
            raise ValueError(f"round trip failed at test row {i}")
        if len(data) == STRIDE:
            unseen += any(not widths[(word >> 7) & 255] for word in codec.ROW.unpack(row))
        packed.append(data)

    n, count = len(test), sum(h)
    raw = sum(len(b) == STRIDE for b in packed)
    size, lut = sum(map(len, packed)), len(codec.lut_bytes(book))
    bits = sum(a * b for a, b in zip(h, widths))
    # One logical table. The landmark layout is an estimate, not serialized.
    summary = dict(
        rows=n,
        elements=count,
        used=sum(bool(v) for v in h),
        hist=h,
        top=sorted(enumerate(h), key=lambda x: -x[1])[:7],
        entropy=-sum((v / count) * math.log2(v / count) for v in h if v),
        maxlen=max(widths),
        mean_bits=None if unseen else bits / count,
        raw=raw,
        raw_unseen_exponent=unseen,
        raw_no_saving=raw - unseen,
        exact=True,
        original=STRIDE * n,
        packed_rows=size,
        mean_row=size / n,
        payload_fraction_of_raw=size / (STRIDE * n),
        lut_bytes=lut,
        offset_bytes=8 * (n + 1),
        packed_with_offsets=size + 8 * (n + 1) + lut,
        projected_with_landmarks=size + n + 8 * math.ceil(n / 256) + lut,
    )
    return summary, widths, packed


def fixture(rows, packed, widths):
    """PLETST1 has uint64 offsets. Force only the fixture's last row to raw."""
    n, count = len(rows), 64
    if n != ROWS or len(packed) != n or len(packed[0]) == STRIDE:
        raise ValueError("unexpected fixture shape or first raw row")
    wire = packed[:-1] + [rows[-1]]
    offsets = list(accumulate(map(len, wire), initial=0))
    ids = [*range(count), *range(n - 1, n - count - 1, -1)]
    meta = bytes(widths) + codec.lut_bytes(codec.codes(widths)) + struct.pack(f"<{n + 1}Q", *offsets) + bytes(4 * n) + b"".join(rows) + struct.pack(f"<{count * 2}I", *ids)
    start = (24 + len(meta) + 4095) & ~4095
    header = struct.pack("<8s4I", b"PLETST1\0", n, count, offsets[-1], start)
    blob = (header + meta).ljust(start, b"\0") + b"".join(wire)
    return blob + bytes(-len(blob) % 4096)


def fixtures(directory, rows, packed, widths, *, check=False):
    if not check:
        directory.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(len(HASHES)):
        part = slice(i * ROWS, (i + 1) * ROWS)
        data = fixture(rows[part], packed[part], widths)
        path = directory / f"f{i:02d}.bin"
        if check or path.exists():
            if path.stat().st_size != len(data) or path.read_bytes() != data:
                raise ValueError(f"fixture mismatch for {path.name}")
        else:
            with path.open("xb") as f:
                f.write(data)
        records.append(dict(name=path.name, sha256=sha256(data).hexdigest(), bytes=len(data), payload_bytes=struct.unpack_from("<I", data, 16)[0], offset_bytes=(ROWS + 1) * 8, last_row_forced_raw=True))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", type=Path, help="the pinned BF16 n-gram GGUF")
    src.add_argument("--samples", type=Path, help="directory of previously sampled ranges")
    src.add_argument("--fetch", action="store_true", help="read pinned public ranges into memory")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--fixtures", type=Path, help="write 12 local PLETST1 files")
    dest.add_argument("--check-fixtures", type=Path, help="compare existing fixtures without writing")
    args = parser.parse_args()
    rows = read_rows(gguf=args.gguf, samples=args.samples, fetch=args.fetch)
    full, widths, packed = measure(rows, rows)
    held, _, _ = measure(rows[::2], rows[1::2])
    report = dict(manifest=manifest(), in_sample=full, held_out=held, held_out_split="train even sample indices, test odd sample indices")
    if args.fixtures or args.check_fixtures:
        report["fixtures"] = fixtures(args.fixtures or args.check_fixtures, rows, packed, widths, check=args.check_fixtures is not None)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
