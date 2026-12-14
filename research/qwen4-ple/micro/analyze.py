"""Validate the two micro.cpp CSVs and print the fixed eight-test family as JSON."""

import csv
import hashlib
import io
import json
import math
import statistics
import sys
from fractions import Fraction
from pathlib import Path

GPUS = {"5060ti": "NVIDIA GeForce RTX 5060 Ti", "3080": "NVIDIA GeForce RTX 3080"}
WIDTHS = (1, 3, 8, 16)
PAIRS, REPEATS, WARMUP = 30, 512, 256
HEADER = (
    "gpu,name,pci,driver,runtime,width,fp_bytes,iq_bytes,bitwise,input_seed,"
    "order_seed,warmup,repeats,pair,order,A_ms,B_ms"
).split(",")
MASK = (1 << 64) - 1
ALPHA = Fraction(1, 20)


def assignments(seed):
    """Replay the SplitMix64 high bits without using a platform-specific RNG."""
    for _ in range(PAIRS):
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield "BA" if (z ^ (z >> 31)) >> 63 else "AB"


def sign_p(positive, negative):
    n = positive + negative
    tail = sum(math.comb(n, k) for k in range(min(positive, negative) + 1))
    return min(Fraction(1), Fraction(2 * tail, 1 << n))


def holm(values):
    if len(values) != 8:
        raise ValueError("Holm requires the full eight-cell family")
    result = [None] * len(values)
    running = Fraction(0)
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        running = max(running, (len(values) - rank) * values[i])
        result[i] = min(Fraction(1), running)
    return result


def summarize(gpu, width, rows):
    a, b = zip(*rows)
    delta = sorted(x - y for x, y in rows)
    pos, neg = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
    stats = {
        "gpu": gpu,
        "width": width,
        "pairs": len(rows),
        "A_median_us": float(statistics.median(a)),
        "B_median_us": float(statistics.median(b)),
        "paired_median_A_minus_B_us": float(statistics.median(delta)),
        "descriptive_ordinal_interval_us": [float(delta[9]), float(delta[20])],
        "positive": pos,
        "negative": neg,
        "ties": len(rows) - pos - neg,
    }
    return stats, sign_p(pos, neg)


def read_device(path, gpu):
    data = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("ascii"), newline=""), strict=True)
    if reader.fieldnames != HEADER:
        raise ValueError(f"{path} has an unexpected CSV header")
    csv_rows = list(reader)
    if len(csv_rows) != PAIRS * len(WIDTHS):
        raise ValueError(f"{path} requires exactly 120 pairs")
    first = csv_rows[0]
    card = {k: first[k] for k in ("pci", "driver", "runtime")}
    if not card["pci"] or any(int(card[k]) <= 0 for k in ("driver", "runtime")):
        raise ValueError(f"{path} has incomplete device metadata")
    fixed = dict(card, gpu=gpu, name=GPUS[gpu], bitwise="1", input_seed="20261214",
                 warmup=str(WARMUP), repeats=str(REPEATS))
    cells = []
    it = iter(csv_rows)
    for width in WIDTHS:
        seed = 202612140000 + width + (100 if gpu == "3080" else 0)
        orders = list(assignments(seed))
        times = []
        for pair, order in enumerate(orders, 1):
            row = next(it)
            expected = dict(fixed, width=str(width), order_seed=str(seed), pair=str(pair),
                            order=order, fp_bytes=str(8192 * width), iq_bytes=str(1152 * width))
            if None in row or None in row.values() or any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"{path} invalid metadata/order for width {width}, pair {pair}")
            a, b = (Fraction(row[key]) * 1000 / REPEATS for key in ("A_ms", "B_ms"))
            if min(a, b) <= 0 or not math.isfinite(float(max(a, b))):
                raise ValueError(f"{path} invalid time for width {width}, pair {pair}")
            times.append((a, b))
        stats, p = summarize(gpu, width, times)
        stats.update(AB=orders.count("AB"), BA=orders.count("BA"), order_seed=seed)
        cells.append((stats, p))
    card.update(gpu=gpu, name=GPUS[gpu], csv=str(path), sha256=hashlib.sha256(data).hexdigest())
    return card, cells


def analyze(csv_5060ti, csv_3080):
    cards, cells = [], []
    for path, gpu in ((csv_5060ti, "5060ti"), (csv_3080, "3080")):
        card, results = read_device(path, gpu)
        cards.append(card)
        cells.extend(results)
    if cards[0]["pci"].lower() == cards[1]["pci"].lower():
        raise ValueError("both CSVs refer to one PCI device")
    adjusted = holm([p for _, p in cells])
    for (stats, p), adj in zip(cells, adjusted):
        stats.update(p_exact=float(p), p_holm=float(adj), reject_holm_005=adj <= ALPHA)
    return {
        "scope": "CUDA graph replay only, synthetic mapped PLE transfer including B dequantization",
        "contrast": "A = FP32, B = IQ4_NL, positive A - B favors B, microseconds per replay",
        "test": "two-sided paired sign-count randomization, conditional on ties, Holm family of 8",
        "assumptions": "sharp null, independent fair AB/BA order, no carryover or interference",
        "interval": "descriptive paired order statistics 10 and 21 of 30, no simultaneous coverage",
        "nominal_iid_continuous_coverage": float(1 - sign_p(9, 21)),
        "replays_per_arm": REPEATS,
        "cards": cards,
        "results": [stats for stats, _ in cells],
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -B analyze.py 5060ti.csv 3080.csv")
    try:
        print(json.dumps(analyze(*sys.argv[1:]), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error, ArithmeticError, TypeError) as e:
        sys.exit(f"analysis failed: {e}")
