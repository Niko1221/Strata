"""Offline comparison of two Strata binary32 logit dumps."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct

MAX_VOCAB = 1 << 20
MAX_TOKENS = 1 << 20
MAX_VALUES = 1 << 24
MAX_ID_BYTES = 16 << 20


def _size(stream):
    st = os.fstat(stream.fileno())
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("a regular file is required")
    return st.st_size


def _ids(path, vocab):
    with path.open("rb") as stream:
        size = _size(stream)
        if size > MAX_ID_BYTES:
            raise ValueError("ID file too large")
        text = stream.read(size + 1)
        if len(text) != size:
            raise ValueError("ID file changed during read")
        text = text.strip()
    encoded = bytearray()
    end = 0
    for match in re.finditer(rb"[0-9]+", text):
        gap = text[end:match.start()]
        if (not end and gap) or (end and not (gap.isspace() or gap.strip() == b",")):
            raise ValueError("invalid token separator")
        if match.end() - match.start() > 10 or len(encoded) >= MAX_TOKENS * 4:
            raise ValueError("ID sequence outside audit limits")
        token = int(match.group())
        if token >= vocab:
            raise ValueError("input token outside the vocabulary")
        encoded.extend(struct.pack("<I", token))
        end = match.end()
    if not encoded or end != len(text):
        raise ValueError("expected decimal token IDs separated by commas or whitespace")
    return encoded


def _units(word):
    # Binary32 subnormals have unit 2^-149. Restore the implicit bit for normals.
    exponent = (word >> 23) & 255
    if exponent == 255:
        raise ValueError("non-finite logit")
    magnitude = word & 0x7fffff
    if exponent:
        magnitude = (0x800000 | magnitude) << (exponent - 1)
    return -magnitude if word >> 31 else magnitude


def _row(ref, app):
    top = [None, None]
    second = [None, None]
    winner = [None, None]
    error = 0
    for token, ((a,), (b,)) in enumerate(zip(struct.iter_unpack("<I", ref),
                                              struct.iter_unpack("<I", app), strict=True)):
        pair = _units(a), _units(b)
        error = max(error, abs(pair[0] - pair[1]))
        for j, value in enumerate(pair):
            if top[j] is None or value > top[j]:
                second[j], top[j], winner[j] = top[j], value, token
            elif second[j] is None or value > second[j]:
                second[j] = value
    gaps = [top[i] - second[i] for i in range(2)]
    strict = gaps[1] > 2 * error
    if 0 in gaps:
        status = "tie"
    elif winner[0] != winner[1]:
        status = "different"
    elif strict:
        status = "strict_gap"
    else:
        status = "observed_only"
    if strict and status != "strict_gap":
        raise ArithmeticError("inconsistent strict-gap comparison")
    # Render rounded values only after all comparisons have used exact integers.
    out = {"result": status, "linf_units": str(error), "approx_gap_gt_twice_linf": strict,
           "linf_display": format(error / (1 << 149), ".9g")}
    for j, name in enumerate(("reference", "approximate")):
        out[name] = {"winner": winner[j] if gaps[j] else None, "margin_units": str(gaps[j]),
                     "margin_display": format(gaps[j] / (1 << 149), ".9g")}
    return out


def compare(reference, approximate, reference_ids, approximate_ids, vocab, mode="first"):
    if mode not in ("first", "dump") or not 2 <= vocab <= MAX_VOCAB:
        raise ValueError("invalid format or vocabulary size")
    ids = _ids(reference_ids, vocab)
    if ids != _ids(approximate_ids, vocab):
        raise ValueError("input token IDs differ")
    rows = 1 if mode == "first" else len(ids) // 4
    if vocab * rows > MAX_VALUES:
        raise ValueError("logit matrix outside audit limits")
    width = 4 * vocab
    header = b"" if mode == "first" else struct.pack("<ii", vocab, rows)
    counts = dict.fromkeys(("observed_only", "different", "tie", "strict_gap"), 0)
    digests = [hashlib.sha256(header), hashlib.sha256(header)]
    with reference.open("rb") as ref, approximate.open("rb") as app:
        if os.path.sameopenfile(ref.fileno(), app.fileno()):
            raise ValueError("supply two separate logit files")
        for stream in (ref, app):
            if _size(stream) != len(header) + width * rows or stream.read(len(header)) != header:
                raise ValueError("logit size or header disagrees with format, vocabulary or ID count")
        for _ in range(rows):
            pair = ref.read(width), app.read(width)
            for digest, data in zip(digests, pair):
                if len(data) != width:
                    raise ValueError("truncated logit row")
                digest.update(data)
            last = _row(*pair)
            counts[last["result"]] += 1
        if ref.read(1) or app.read(1):
            raise ValueError("unexpected trailing data")
    return {
        "scope": "retrospective_only", "format": mode, "unit": "2^-149",
        "vocab": vocab, "input_tokens": len(ids) // 4, "rows": rows,
        "input_ids_sha256": hashlib.sha256(ids).hexdigest(),
        "reference_sha256": digests[0].hexdigest(),
        "approximate_sha256": digests[1].hexdigest(),
        "counts": counts, "last": last,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("approximate", type=Path)
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--reference-ids", type=Path, required=True)
    parser.add_argument("--approximate-ids", type=Path, required=True)
    parser.add_argument("--format", dest="mode", choices=("first", "dump"), default="first",
                        help="first = raw first-window row, dump = stride-one --dump-logits")
    try:
        print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
