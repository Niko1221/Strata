#!/usr/bin/env python3
"""logits_dump.py FILE [--rows] - read and compare STRATA_LOGITS_DUMP (LOGS) and STRATA_BGEN_LOGITS (LGB1) files (#6030).

Supported binary formats (auto-detected from the 4-byte little-endian magic):
  1. LOGS (STRATA_LOGITS_DUMP, solo Verifier::run):
     int32 magic 0x53474F4C ("LOGS"), int32 T, int32 n_vocab, int32 record, int64 position   (24 bytes)
     followed by T * n_vocab little-endian float32 logits.
  2. LGB1 (STRATA_BGEN_LOGITS, batched generate.cpp):
     int32 magic 0x3142474C ("LGB1"), int32 slot, int32 ordinal, int32 position, int32 token, int32 n_vocab (24 bytes)
     followed by n_vocab little-endian float32 logits.

Examples:
    python3 tools/logits_dump.py dump.bin                      # inspect LOGS or LGB1
    python3 tools/logits_dump.py dump.bin --rows               # every row of every LOGS record
    python3 tools/logits_dump.py ref.lgb1 --compare cand.lgb1  # C1 bitwise check (exit 0=pass, 1=drift, 2=invalid)
    python3 tools/logits_dump.py ref.bin --compare cand.bin --contract ulp --max-ulp 0

Numerical contracts separated explicitly:
  - C1 bitwise: exact IEEE-754 FP32 bits (+0.0 != -0.0; any NaN/Inf is an error).
  - C2 ulp: folded IEEE-754 rank distance (+0.0 and -0.0 are 0 ULP apart; signed_zero_mismatches still reported).
  - C3 absrel: max |cand - ref| and max |cand - ref| / max(|ref|, rel_floor).
  - C4 greedy: lowest-token-ID argmax agreement (never implies logit equality; full logit drift always reported).

Exit codes for --compare:
  0 = requested contract passed
  1 = requested contract violated (JSON report printed to stdout)
  2 = invalid, malformed, unaligned, or non-finite input (including NaN/Inf)
"""
import argparse
import array
import itertools
import json
import math
import struct
import sys

try:
    import numpy as _np
except ImportError:
    _np = None

MAGIC = 0x53474F4C
HEADER = struct.Struct("<iiiiq")

LGB1_MAGIC = 0x3142474C
LGB1_HEADER = struct.Struct("<iiiiii")

MAX_T = 4096
MAX_VOCAB = 1 << 24


def detect_format(path):
    """Return 'LOGS' or 'LGB1' by inspecting the 4-byte little-endian magic."""
    with open(path, "rb") as f:
        head = f.read(4)
    if not head:
        raise ValueError(f"{path}: no logit rows")
    if len(head) < 4:
        raise ValueError(f"{path}: truncated header at byte 0")
    magic = struct.unpack("<i", head)[0]
    if magic == MAGIC:
        return "LOGS"
    if magic == LGB1_MAGIC:
        return "LGB1"
    raise ValueError(
        f"{path}: byte 0 holds {magic:#010x}, expected {MAGIC:#010x} (\"LOGS\") or {LGB1_MAGIC:#010x} (\"LGB1\")"
    )


def records(path):
    """Yield (record, T, n_vocab, position, rows) for a LOGS file."""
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
                raise ValueError(
                    f"{path}: byte {at} holds {magic:#010x}, not the record magic {MAGIC:#010x} (\"LOGS\"): "
                    "not a STRATA_LOGITS_DUMP file, or a record was cut"
                )
            if t <= 0 or n_vocab <= 0 or rec < 0 or pos < 0 or t > MAX_T or n_vocab > MAX_VOCAB:
                raise ValueError(f"{path}: record {rec} at byte {at}: implausible header T={t} n_vocab={n_vocab} pos={pos}")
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


def lgb1_records(path):
    """Yield (slot, ordinal, position, token, n_vocab, row) for an LGB1 file."""
    with open(path, "rb") as f:
        at = 0
        while True:
            head = f.read(LGB1_HEADER.size)
            if not head:
                return
            if len(head) < LGB1_HEADER.size:
                raise ValueError(f"{path}: truncated LGB1 header at byte {at}")
            magic, slot, ordinal, pos, token, n_vocab = LGB1_HEADER.unpack(head)
            if magic != LGB1_MAGIC:
                raise ValueError(
                    f"{path}: byte {at} holds {magic:#010x}, not LGB1 magic {LGB1_MAGIC:#010x}"
                )
            if slot < 0 or ordinal < 0 or pos < 0 or n_vocab <= 0 or n_vocab > MAX_VOCAB or token < 0 or token >= n_vocab:
                raise ValueError(
                    f"{path}: invalid LGB1 header at byte {at}: "
                    f"slot={slot} ordinal={ordinal} position={pos} token={token} n_vocab={n_vocab}"
                )
            a = array.array("f")
            try:
                a.fromfile(f, n_vocab)
            except EOFError:
                raise ValueError(f"{path}: LGB1 slot {slot} ordinal {ordinal} at byte {at}: logits cut short") from None
            if sys.byteorder != "little":
                a.byteswap()
            at += LGB1_HEADER.size + 4 * n_vocab
            yield slot, ordinal, pos, token, n_vocab, a


def row_stats(row):
    finite = [(v, i) for i, v in enumerate(row) if math.isfinite(v)]
    top = sorted(finite, key=lambda pair: (pair[0], -pair[1]), reverse=True)[:5]
    return {
        "nonfinite": len(row) - len(finite),
        "nonzero": sum(1 for v in row if v != 0.0),
        "max_abs": max((abs(v) for v, _ in finite), default=float("nan")),
        "top5": [(i, round(v, 4)) for v, i in top],
    }


def _rank(bits):
    # Fold the two signs onto the same origin and reverse the negative half.
    return 0x80000000 - bits if bits & 0x80000000 else bits


def _compare_row_py(x, y, rel_floor, err_ctx):
    """Exact pure-Python FP32 row comparator enforcing C1/C2/C3/C4 and rejecting any non-finite value."""
    ux = memoryview(x).cast("B").cast("I")
    uy = memoryview(y).cast("B").cast("I")
    n = len(x)
    changed = 0
    signed_zero = 0
    max_ulp = 0
    max_abs = 0.0
    max_rel = 0.0
    first_tok = None

    ref_best_idx = 0
    ref_best_val = -math.inf
    ref_second_val = -math.inf
    cand_best_idx = 0
    cand_best_val = -math.inf

    for token in range(n):
        u = ux[token]
        v = uy[token]
        if (u & 0x7fffffff) >= 0x7f800000 or (v & 0x7fffffff) >= 0x7f800000:
            raise ValueError(f"non-finite logit at {err_ctx}, token {token}")
        xf = x[token]
        yf = y[token]
        # Deterministic lowest-token-ID tie-break: strictly greater only.
        if xf > ref_best_val:
            ref_second_val = ref_best_val
            ref_best_val = xf
            ref_best_idx = token
        elif xf > ref_second_val:
            ref_second_val = xf
        if yf > cand_best_val:
            cand_best_val = yf
            cand_best_idx = token

        if u != v:
            changed += 1
            if first_tok is None:
                first_tok = token
            if (u & 0x7fffffff) == 0 and (v & 0x7fffffff) == 0:
                signed_zero += 1
            else:
                ulp = abs(_rank(u) - _rank(v))
                if ulp > max_ulp:
                    max_ulp = ulp
                ae = abs(yf - xf)
                if ae > max_abs:
                    max_abs = ae
                denom = abs(xf)
                if denom < rel_floor:
                    denom = rel_floor
                re = ae / denom
                if re > max_rel:
                    max_rel = re

    ref_margin = (ref_best_val - ref_second_val) if n >= 2 else None
    return (changed, signed_zero, max_ulp, max_abs, max_rel, first_tok, ref_best_idx, cand_best_idx, ref_margin)


def _compare_row_np(x, y, rel_floor, err_ctx):
    """Vectorized NumPy FP32 row comparator matching _compare_row_py bit-for-bit."""
    u = _np.frombuffer(x, dtype=_np.uint32)
    v = _np.frombuffer(y, dtype=_np.uint32)
    nonfin = ((u & _np.uint32(0x7fffffff)) >= _np.uint32(0x7f800000)) | (
        (v & _np.uint32(0x7fffffff)) >= _np.uint32(0x7f800000)
    )
    if _np.any(nonfin):
        bad = int(_np.flatnonzero(nonfin)[0])
        raise ValueError(f"non-finite logit at {err_ctx}, token {bad}")

    xf = _np.frombuffer(x, dtype=_np.float32)
    yf = _np.frombuffer(y, dtype=_np.float32)
    n = int(xf.size)
    ref_best_idx = int(_np.argmax(xf))
    cand_best_idx = int(_np.argmax(yf))
    if n >= 2:
        top2 = _np.partition(xf, n - 2)[n - 2 :]
        ref_margin = float(float(top2[1]) - float(top2[0]))
    else:
        ref_margin = None

    diff_mask = u != v
    changed = int(_np.count_nonzero(diff_mask))
    if changed == 0:
        return (0, 0, 0, 0.0, 0.0, None, ref_best_idx, cand_best_idx, ref_margin)

    diff_idx = _np.flatnonzero(diff_mask)
    first_tok = int(diff_idx[0])
    ud = u[diff_idx]
    vd = v[diff_idx]
    sz_mask = ((ud & _np.uint32(0x7fffffff)) == 0) & ((vd & _np.uint32(0x7fffffff)) == 0)
    signed_zero = int(_np.count_nonzero(sz_mask))
    if signed_zero == changed:
        return (changed, signed_zero, 0, 0.0, 0.0, first_tok, ref_best_idx, cand_best_idx, ref_margin)

    ru = _np.where((ud & _np.uint32(0x80000000)) != 0, _np.int64(0x80000000) - ud.astype(_np.int64), ud.astype(_np.int64))
    rv = _np.where((vd & _np.uint32(0x80000000)) != 0, _np.int64(0x80000000) - vd.astype(_np.int64), vd.astype(_np.int64))
    max_ulp = int(_np.max(_np.abs(ru - rv)))
    xd = xf[diff_idx].astype(_np.float64)
    yd = yf[diff_idx].astype(_np.float64)
    ae = _np.abs(yd - xd)
    max_abs = float(_np.max(ae))
    max_rel = float(_np.max(ae / _np.maximum(_np.abs(xd), rel_floor)))
    return (changed, signed_zero, max_ulp, max_abs, max_rel, first_tok, ref_best_idx, cand_best_idx, ref_margin)


def _compare_row(x, y, rel_floor, err_ctx):
    if _np is not None:
        return _compare_row_np(x, y, rel_floor, err_ctx)
    return _compare_row_py(x, y, rel_floor, err_ctx)


def _load_lgb1_map(path, slot_filter=None):
    table = {}
    for slot, ordinal, pos, token, n_vocab, row in lgb1_records(path):
        if slot_filter is not None and slot != slot_filter:
            continue
        key = (slot, ordinal)
        if key in table:
            raise ValueError(f"{path}: duplicate LGB1 key slot={slot} ordinal={ordinal}")
        table[key] = (pos, token, n_vocab, row)
    return table


def compare(left, right, *, rel_floor=1e-6, slot=None):
    """Compare stored FP32 logits (LOGS or LGB1) across C1/C2/C3/C4 without weakening contracts."""
    if struct.calcsize("@I") != 4 or array.array("f").itemsize != 4:
        raise ValueError("comparison requires 32-bit native float and unsigned int")
    if not math.isfinite(rel_floor) or rel_floor <= 0.0:
        raise ValueError(f"invalid rel_floor={rel_floor}: must be finite and > 0")

    fmt_left = detect_format(left)
    fmt_right = detect_format(right)
    if fmt_left != fmt_right:
        raise ValueError(f"format mismatch: {left} is {fmt_left}, {right} is {fmt_right}")

    rows = values = changed = signed_zero = largest_ulp = argmax_mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
    first = None
    first_argmax = None

    if fmt_left == "LOGS":
        if slot is not None:
            raise ValueError("--slot is only valid for LGB1 files")
        for index, (a, b) in enumerate(itertools.zip_longest(records(left), records(right))):
            if a is None or b is None or a[:4] != b[:4] or a[0] != index:
                raise ValueError(f"unaligned record {index}")
            for k, (x, y) in enumerate(zip(a[4], b[4])):
                rows += 1
                values += len(x)
                c, sz, ulp, ae, re, ftok, ref_am, cand_am, ref_margin = _compare_row(
                    x, y, rel_floor, f"record {index}, row {k}"
                )
                changed += c
                signed_zero += sz
                if ulp > largest_ulp:
                    largest_ulp = ulp
                if ae > max_abs:
                    max_abs = ae
                if re > max_rel:
                    max_rel = re
                if ftok is not None and first is None:
                    first = {"record": index, "row": k, "position": a[3] + k, "token": ftok}
                if ref_am != cand_am:
                    argmax_mismatches += 1
                    if first_argmax is None:
                        first_argmax = {
                            "record": index,
                            "row": k,
                            "position": a[3] + k,
                            "ref_argmax": ref_am,
                            "cand_argmax": cand_am,
                            "ref_top1_margin": ref_margin,
                            "row_max_abs": ae,
                            "row_max_ulp": ulp,
                        }
        if not rows:
            raise ValueError("no logit rows")
        return {
            "format": "LOGS",
            "rows": rows,
            "values": values,
            "bit_exact": changed == 0,
            "bit_mismatched_values": changed,
            "signed_zero_mismatches": signed_zero,
            "ulp_mismatched_values": changed - signed_zero,
            "max_ulp": largest_ulp,
            "max_abs": max_abs,
            "max_rel": max_rel,
            "rel_floor": rel_floor,
            "argmax_mismatches": argmax_mismatches,
            "first_difference": first,
            "first_argmax_difference": first_argmax,
        }

    # LGB1: align across arbitrary batch schedules by canonical (ordinal, slot) key.
    left_map = _load_lgb1_map(left, slot_filter=slot)
    right_map = _load_lgb1_map(right, slot_filter=slot)
    if left_map.keys() != right_map.keys():
        only_l = sorted(left_map.keys() - right_map.keys())[:3]
        only_r = sorted(right_map.keys() - left_map.keys())[:3]
        raise ValueError(f"unaligned LGB1 keys: left_only={only_l} right_only={only_r}")
    if not left_map:
        raise ValueError("no logit rows")

    emitted_mismatches = 0
    first_emitted = None
    header_argmax_mismatches = 0
    first_header_argmax = None
    for s_id, ordinal in sorted(left_map.keys(), key=lambda item: (item[1], item[0])):
        l_pos, l_tok, l_vocab, x = left_map[(s_id, ordinal)]
        r_pos, r_tok, r_vocab, y = right_map[(s_id, ordinal)]
        if l_pos != r_pos or l_vocab != r_vocab:
            raise ValueError(
                f"unaligned LGB1 metadata at slot={s_id} ordinal={ordinal}: "
                f"left=(pos={l_pos}, vocab={l_vocab}) right=(pos={r_pos}, vocab={r_vocab})"
            )
        rows += 1
        values += l_vocab
        c, sz, ulp, ae, re, ftok, ref_am, cand_am, ref_margin = _compare_row(
            x, y, rel_floor, f"slot {s_id}, ordinal {ordinal}"
        )
        changed += c
        signed_zero += sz
        if ulp > largest_ulp:
            largest_ulp = ulp
        if ae > max_abs:
            max_abs = ae
        if re > max_rel:
            max_rel = re
        if ftok is not None and first is None:
            first = {"slot": s_id, "ordinal": ordinal, "position": l_pos, "token": ftok}
        if ref_am != cand_am:
            argmax_mismatches += 1
            if first_argmax is None:
                first_argmax = {
                    "slot": s_id,
                    "ordinal": ordinal,
                    "position": l_pos,
                    "ref_argmax": ref_am,
                    "cand_argmax": cand_am,
                    "ref_emitted": l_tok,
                    "cand_emitted": r_tok,
                    "ref_top1_margin": ref_margin,
                    "row_max_abs": ae,
                    "row_max_ulp": ulp,
                }
        if l_tok != r_tok:
            emitted_mismatches += 1
            if first_emitted is None:
                first_emitted = {
                    "slot": s_id,
                    "ordinal": ordinal,
                    "position": l_pos,
                    "ref_emitted": l_tok,
                    "cand_emitted": r_tok,
                }
        if l_tok != ref_am or r_tok != cand_am:
            header_argmax_mismatches += 1
            if first_header_argmax is None:
                first_header_argmax = {
                    "slot": s_id,
                    "ordinal": ordinal,
                    "position": l_pos,
                    "ref_argmax": ref_am,
                    "ref_emitted": l_tok,
                    "cand_argmax": cand_am,
                    "cand_emitted": r_tok,
                }

    return {
        "format": "LGB1",
        "rows": rows,
        "values": values,
        "bit_exact": changed == 0,
        "bit_mismatched_values": changed,
        "signed_zero_mismatches": signed_zero,
        "ulp_mismatched_values": changed - signed_zero,
        "max_ulp": largest_ulp,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rel_floor": rel_floor,
        "argmax_mismatches": argmax_mismatches,
        "emitted_token_mismatches": emitted_mismatches,
        "header_argmax_mismatches": header_argmax_mismatches,
        "first_difference": first,
        "first_argmax_difference": first_argmax,
        "first_emitted_difference": first_emitted,
        "first_header_argmax_mismatch": first_header_argmax,
    }


def evaluate_contract(report, *, contract="bitwise", max_ulp=0, max_abs=0.0, max_rel=0.0):
    """Evaluate a formal numerical contract without masking measured drift fields."""
    if contract == "bitwise":
        if max_ulp != 0 or max_abs != 0.0 or max_rel != 0.0:
            raise ValueError("bitwise contract forbids nonzero --max-ulp/--max-abs/--max-rel bounds")
        return {"mode": "bitwise", "passed": bool(report["bit_exact"])}
    if contract == "ulp":
        if max_ulp < 0:
            raise ValueError(f"invalid --max-ulp={max_ulp}")
        return {"mode": "ulp", "max_ulp": int(max_ulp), "passed": report["max_ulp"] <= max_ulp}
    if contract == "absrel":
        if not (math.isfinite(max_abs) and max_abs >= 0.0 and math.isfinite(max_rel) and max_rel >= 0.0):
            raise ValueError(f"invalid absrel bounds: max_abs={max_abs} max_rel={max_rel}")
        passed = report["max_abs"] <= max_abs and report["max_rel"] <= max_rel
        return {"mode": "absrel", "max_abs": float(max_abs), "max_rel": float(max_rel), "passed": passed}
    if contract == "greedy":
        passed = report["argmax_mismatches"] == 0
        if report.get("format") == "LGB1":
            passed = passed and report["emitted_token_mismatches"] == 0 and report["header_argmax_mismatches"] == 0
        return {"mode": "greedy", "passed": passed}
    raise ValueError(f"unknown contract: {contract}")


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rows", action="store_true")
    mode.add_argument("--compare", metavar="FILE")
    parser.add_argument("--slot", type=int, default=None, help="restrict LGB1 inspection/comparison to one slot ID")
    parser.add_argument(
        "--contract",
        choices=("bitwise", "ulp", "absrel", "greedy"),
        default="bitwise",
        help="numerical contract enforced by --compare (default: bitwise; exit 1 on violation)",
    )
    parser.add_argument("--max-ulp", type=int, default=0, help="ULP threshold for --contract ulp")
    parser.add_argument("--max-abs", type=float, default=0.0, help="absolute error threshold for --contract absrel")
    parser.add_argument("--max-rel", type=float, default=0.0, help="relative error threshold for --contract absrel")
    parser.add_argument("--rel-floor", type=float, default=1e-6, help="denominator floor for relative error (default: 1e-6)")
    args = parser.parse_args(argv)
    if args.compare is not None:
        try:
            report = compare(args.path, args.compare, rel_floor=args.rel_floor, slot=args.slot)
            verdict = evaluate_contract(
                report,
                contract=args.contract,
                max_ulp=args.max_ulp,
                max_abs=args.max_abs,
                max_rel=args.max_rel,
            )
            report["contract"] = verdict
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(report))
        return 0 if verdict["passed"] else 1

    try:
        fmt = detect_format(args.path)
        n = 0
        if fmt == "LOGS":
            if args.slot is not None:
                raise ValueError("--slot is only valid for LGB1 files")
            every = args.rows
            for rec, t, n_vocab, pos, rows in records(args.path):
                for k, row in enumerate(rows if every else rows[:1]):
                    s = row_stats(row)
                    print(
                        f"record {rec} T={t} n_vocab={n_vocab} position {pos + k}: top5 {s['top5']} "
                        f"max|x| {s['max_abs']:.4g} non-zero {s['nonzero']}/{n_vocab} non-finite {s['nonfinite']}"
                    )
                n += 1
        else:
            for slot_id, ordinal, pos, token, n_vocab, row in lgb1_records(args.path):
                if args.slot is not None and slot_id != args.slot:
                    continue
                s = row_stats(row)
                print(
                    f"slot {slot_id} ordinal {ordinal} position {pos} token {token} n_vocab={n_vocab}: "
                    f"top5 {s['top5']} max|x| {s['max_abs']:.4g} non-zero {s['nonzero']}/{n_vocab} non-finite {s['nonfinite']}"
                )
                n += 1
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{n} record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
