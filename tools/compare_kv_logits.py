"""Compare two STRLOGIT v1 captures. First check that both engine processes exited
successfully. Keep each binary paired with its own complete stderr log.

Supply one JSON object per request in order, e.g. {"prompt":[1,2],"targets":[3]}.
Use an empty targets list for each intentionally unforced probe.
"""
import argparse
import json
import math
import os
import struct


HEADER = struct.Struct("<8sIIQ")
ROW = struct.Struct("<QQII")


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate fixture key")
    return fields


def expected(fixture, vocab):
    if not 0 < vocab <= 0xFFFFFFFF:
        raise ValueError("invalid vocabulary size")
    index, rows = [], []
    with open(fixture, encoding="utf-8") as source:
        for i, line in enumerate(source):
            request = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(request, dict) or set(request) != {"prompt", "targets"}:
                raise ValueError(f"expected prompt and targets at request {i}")
            prompt, targets = request["prompt"], request["targets"]
            for ids in (prompt, targets):
                if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < vocab for t in ids):
                    raise ValueError(f"invalid token list at request {i}")
            if not prompt:
                raise ValueError(f"empty prompt at request {i}")
            # Match generate.cpp's token-wise hash, including its seed.
            key = 1469598103934665603
            for token in prompt:
                key = ((key ^ token) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            index.append((f"STRLOGIT request={i} prompt={key:016x} input={len(prompt)} "
                          f"first_row={len(rows)} rows={len(targets)} forced={len(targets)}").encode())
            rows.extend(enumerate(targets, len(prompt) - 1))
    if not rows:
        raise ValueError("fixture has no forced rows")
    return index, rows


def check_capture(binary, log, index, count, vocab):
    with open(log, "rb") as stderr:
        entries = (line.rstrip(b"\r\n") for line in stderr if b"STRLOGIT" in line)
        for i, entry in enumerate(index):
            if next(entries, None) != entry:
                raise ValueError(f"{log}: missing or mismatched request {i}")
        if next(entries, None) is not None:
            raise ValueError(f"{log}: extra request")
    size = HEADER.size + count * (ROW.size + 4 * vocab)
    if (binary.read(HEADER.size) != HEADER.pack(b"STRLOGIT", 1, vocab, count)
            or os.fstat(binary.fileno()).st_size != size):
        raise ValueError(f"{binary.name}: invalid header or file size")


def read_row(binary, vocab, position, target):
    if binary.read(ROW.size) != ROW.pack(0, position, target, 0):
        raise ValueError(f"{binary.name}: incorrect row at position {position}")
    logits = struct.unpack(f"<{vocab}f", binary.read(4 * vocab))
    if not all(map(math.isfinite, logits)):
        raise ValueError(f"{binary.name}: nonfinite logits at position {position}")
    maximum = max(logits)
    shifted = [x - maximum for x in logits]
    log_z = math.log(math.fsum(map(math.exp, shifted)))
    return [x - log_z for x in shifted], logits.index(maximum)


def compare(fixture, ref_bin, ref_log, test_bin, test_log, vocab):
    index, rows = expected(fixture, vocab)
    count = len(rows)
    kl, ref_nll, test_nll = [], [], []
    matches = 0
    with open(ref_bin, "rb") as ref, open(test_bin, "rb") as test:
        check_capture(ref, ref_log, index, count, vocab)
        check_capture(test, test_log, index, count, vocab)
        for position, target in rows:
            p, a = read_row(ref, vocab, position, target)
            q, b = read_row(test, vocab, position, target)
            divergence = math.fsum(math.exp(x) * (x - y) for x, y in zip(p, q))
            if divergence < -1e-13 or not math.isfinite(divergence):
                raise ValueError(f"invalid KL at position {position}")
            kl.append(max(0.0, divergence))
            ref_nll.append(-p[target])
            test_nll.append(-q[target])
            matches += a == b
    return dict(requests=len(index), rows=count, vocab=vocab, mean_kl=math.fsum(kl) / count,
                max_kl=max(kl), ref_ppl=math.exp(math.fsum(ref_nll) / count),
                test_ppl=math.exp(math.fsum(test_nll) / count), top1_percent=100 * matches / count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=int, required=True)
    for arg in ("fixture", "ref_bin", "ref_log", "test_bin", "test_log"):
        parser.add_argument(arg)
    try:
        print(json.dumps(compare(**vars(parser.parse_args())), allow_nan=False))
    except (OSError, ValueError, OverflowError, struct.error) as error:
        parser.error(str(error))
