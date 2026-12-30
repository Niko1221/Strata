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
    python3 tools/logits_dump.py dump.bin --position 206
    python3 tools/logits_dump.py dump.bin --position 206 --output row.f32
Positions are absolute verifier positions. Raw export writes one little-endian float32 row without a header
and requires exactly one match. If windows overlap at that position, inspect their record numbers first.
Standard library only."""
import argparse
import array
import math
import struct
import sys

MAGIC = 0x53474F4C
HEADER = struct.Struct("<iiiiq")


def records(path, *, position=None):
    """Yield (record, T, n_vocab, start, rows), optionally only for windows covering position."""
    with open(path, "rb") as f:
        file_size = None
        if position is not None and f.seekable():
            file_size = f.seek(0, 2)
            f.seek(0)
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
            record_end = at + HEADER.size + 4 * t * n_vocab
            matches = position is None or pos <= position < pos + t
            if not matches and file_size is not None:
                if record_end > file_size:
                    raise ValueError(f"{path}: record {rec} at byte {at}: its logits are cut short")
                f.seek(record_end)
                at = record_end
                continue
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
            at = record_end
            if matches:
                yield rec, t, n_vocab, pos, rows


def row_stats(row):
    finite = [(v, i) for i, v in enumerate(row) if math.isfinite(v)]
    top = sorted(finite, reverse=True)[:5]
    return {"nonfinite": len(row) - len(finite), "nonzero": sum(1 for v in row if v != 0.0),
            "max_abs": max((abs(v) for v, _ in finite), default=float("nan")), "top5": [(i, round(v, 4)) for v, i in top]}


def main(argv):
    parser = argparse.ArgumentParser(description="Inspect the rows in a STRATA_LOGITS_DUMP file.")
    parser.add_argument("file", help="binary verifier dump")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--rows", action="store_true", help="print every row of every record")
    selection.add_argument("--position", type=int, help="print rows at this absolute verifier position")
    parser.add_argument("--output", help="write one matching float32 row to a new file (requires --position)")
    args = parser.parse_args(argv)
    if args.output is not None and args.position is None:
        parser.error("--output requires --position")

    n = 0
    selected_row = None
    for rec, t, n_vocab, pos, rows in records(args.file, position=args.position):
        if args.position is None:
            shown = enumerate(rows if args.rows else rows[:1])
        else:
            offset = args.position - pos
            selected_row = rows[offset]
            shown = [(offset, selected_row)]
        for k, row in shown:
            s = row_stats(row)
            print(f"record {rec} T={t} n_vocab={n_vocab} position {pos + k}: top5 {s['top5']} max|x| {s['max_abs']:.4g} "
                  f"non-zero {s['nonzero']}/{n_vocab} non-finite {s['nonfinite']}")
        n += 1
    if args.position is not None and n == 0:
        parser.error(f"no rows found at position {args.position}")
    if args.output is not None:
        if n != 1:
            parser.error(f"position {args.position} has {n} matches; --output requires one row")
        if sys.byteorder != "little":
            selected_row.byteswap()
        try:
            with open(args.output, "xb") as f:
                selected_row.tofile(f)
        except OSError as err:
            parser.error(f"cannot write {args.output}: {err.strerror}")
    print(f"{n} record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
