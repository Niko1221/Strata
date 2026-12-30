#!/usr/bin/env python3
"""logits_dump.py FILE [--rows] - read a STRATA_LOGITS_DUMP file record by record (#6030).

The engine (src/core/verify.cpp, sycl/src/core/verify.cpp) writes one record per verify window:
    int32 magic 0x53474F4C ("LOGS"), int32 T, int32 n_vocab, int32 record, int64 position   (24 bytes)
    then T * n_vocab float32 logits, row 0 = the window's first position.
Reading the file as one flat float32 array takes each header for logits: the magic alone reads as 856028872704.0,
the value #6030 reported as the largest "logit" at index 0.  This reader checks every header and prints, per row:
the position, the top-5 (id, logit), the number of non-finite and non-zero values, and the largest |logit|.

    python3 tools/logits_dump.py dump.bin            # one line per record (its first row)
    python3 tools/logits_dump.py dump.bin --rows     # every row of every record
    python3 tools/logits_dump.py one.bin --compare repeat.bin

Compare matching verify windows from the same inputs and settings. The dump lacks request IDs
and emitted tokens. It cannot identify batch lanes or establish token parity. The report separates
FP32 bits from steps between representable finite values (+0 and -0 are zero steps apart).
A mismatch is a measurement. Invalid or unaligned data is an error."""
import argparse
import array
import itertools
import json
import math
import struct
import sys

MAGIC = 0x53474F4C
HEADER = struct.Struct("<iiiiq")


def records(path):
    """Yields (record, T, n_vocab, position, rows): rows is a list of T array('f') of n_vocab logits each."""
    with open(path, "rb") as f:
        at = 0
        while True:
            head = f.read(HEADER.size)
            if not head:
                return
            if len(head) < HEADER.size:
                raise ValueError(f"{path}: a truncated record header at byte {at}")
            magic, t, n_vocab, rec, pos = HEADER.unpack(head)
            if magic != MAGIC:
                raise ValueError(f"{path}: byte {at} holds {magic:#010x}, not the record magic {MAGIC:#010x} (\"LOGS\"): "
                                 "not a STRATA_LOGITS_DUMP file, or a record was cut")
            if t <= 0 or n_vocab <= 0 or t > 4096 or n_vocab > (1 << 24):
                raise ValueError(f"{path}: record {rec} at byte {at}: implausible T={t} n_vocab={n_vocab}")
            rows = []
            for _ in range(t):
                a = array.array("f")
                try:
                    a.fromfile(f, n_vocab)
                except EOFError:
                    raise ValueError(f"{path}: record {rec} at byte {at}: its logits are cut short") from None
                if sys.byteorder != "little":
                    a.byteswap()
                rows.append(a)
            at += HEADER.size + 4 * t * n_vocab
            yield rec, t, n_vocab, pos, rows


def row_stats(row):
    finite = [(v, i) for i, v in enumerate(row) if math.isfinite(v)]
    top = sorted(finite, reverse=True)[:5]
    return {"nonfinite": len(row) - len(finite), "nonzero": sum(1 for v in row if v != 0.0),
            "max_abs": max((abs(v) for v, _ in finite), default=float("nan")), "top5": [(i, round(v, 4)) for v, i in top]}


def _rank(bits):
    # Fold the two signs onto the same origin and reverse the negative half.
    return 0x80000000 - bits if bits & 0x80000000 else bits


def compare(left, right):
    """Compare the stored FP32 representations without converting through Python floats."""
    if struct.calcsize("@I") != 4 or array.array("f").itemsize != 4:
        raise ValueError("comparison requires 32-bit native float and unsigned int")
    rows = values = changed = largest = 0
    first = None
    for index, (a, b) in enumerate(itertools.zip_longest(records(left), records(right))):
        if a is None or b is None or a[:4] != b[:4] or a[0] != index:
            raise ValueError(f"unaligned record {index}")
        for k, (x, y) in enumerate(zip(a[4], b[4])):
            rows += 1
            values += len(x)
            for token, (u, v) in enumerate(zip(memoryview(x).cast("B").cast("I"),
                                               memoryview(y).cast("B").cast("I"))):
                if (u & 0x7fffffff) >= 0x7f800000 or (v & 0x7fffffff) >= 0x7f800000:
                    raise ValueError(f"non-finite logit at record {index}, row {k}, token {token}")
                if u != v:
                    if first is None:
                        first = {"record": index, "row": k, "position": a[3] + k, "token": token}
                    largest = max(largest, abs(_rank(u) - _rank(v)))
                    changed += 1
    if not rows:
        raise ValueError("no logit rows")
    return {"rows": rows, "values": values, "bit_exact": changed == 0, "bit_mismatched_values": changed,
            "max_ulp": largest, "first_difference": first}


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rows", action="store_true")
    mode.add_argument("--compare", metavar="FILE")
    args = parser.parse_args(argv)
    if args.compare is not None:
        try:
            print(json.dumps(compare(args.path, args.compare)))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0
    every = args.rows
    n = 0
    for rec, t, n_vocab, pos, rows in records(args.path):
        for k, row in enumerate(rows if every else rows[:1]):
            s = row_stats(row)
            print(f"record {rec} T={t} n_vocab={n_vocab} position {pos + k}: top5 {s['top5']} max|x| {s['max_abs']:.4g} "
                  f"non-zero {s['nonzero']}/{n_vocab} non-finite {s['nonfinite']}")
        n += 1
    print(f"{n} record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
