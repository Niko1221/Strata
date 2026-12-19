#!/usr/bin/env python3
"""Recompute medians from the attached JSON and compare with README claims.

Run: python3 verify.py   (from this folder)
Exit status 0 when all figures match.
"""
import json, glob, os, statistics as st

EXPECTED = {
    # (arm, label, metric): median
    ("df32_base", "prefill-1", "prefill_tps"): 384.8,
    ("df32_base", "prefill-2", "prefill_tps"): 383.4,
    ("df32_on",   "prefill-1", "prefill_tps"): 487.7,
    ("df32_on",   "prefill-2", "prefill_tps"): 486.4,
    ("df32_base", "decode-1",  "decode_tps"): 37.29,
    ("df32_on",   "decode-1",  "decode_tps"): 38.74,
    ("scan3_base", "decode-1", "decode_tps"): 38.68,
    ("scan3_base", "decode-2", "decode_tps"): 38.19,
    ("scan3_sm60", "decode-1", "decode_tps"): 41.12,
    ("scan3_sm60", "decode-2", "decode_tps"): 39.85,
    ("scan3_base", "prefill-1", "prefill_tps"): 479.8,
    ("scan3_sm60", "prefill-1", "prefill_tps"): 485.9,
}

ARMS = {
    "df32_base":  ("df32", "base"),
    "df32_on":    ("df32", "df32"),
    "scan3_base": ("scan3", "base"),
    "scan3_sm60": ("scan3", "sm60"),
}

def collect(arm):
    folder, prefix = ARMS[arm]
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, f"bench_{prefix}_r*.json"))):
        rows.extend(json.load(open(f, encoding="utf-8")))
    return rows

def median(rows, label, metric):
    vals = [r[metric] for r in rows if r["label"] == label]
    if not vals:
        raise ValueError(f"no rows for {label}/{metric}")
    return st.median(vals)

def main():
    ok = True
    for (arm, label, metric), expected in EXPECTED.items():
        rows = collect(arm)
        got = median(rows, label, metric)
        # tolerate rounding to the README's precision (1 or 2 decimals)
        tol = 0.051 if expected == round(expected, 1) else 0.006
        match = abs(got - expected) <= tol
        print(f"{'OK  ' if match else 'FAIL'} {arm:11s} {label:10s} {metric:12s} "
              f"median={got:8.2f}  README={expected:8.2f}")
        ok &= match
    print("\nAll figures match." if ok else "\nMISMATCH — fix README or the attached data.")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
