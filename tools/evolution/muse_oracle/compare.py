"""Compare the per-position embedding, block outputs and vocabulary logits."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def compare(folder, layers, hidden, vocab, tokens, tolerance):
    if (
        min(layers, hidden, vocab, tokens) <= 0
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid dimensions or tolerance")
    residual_size = (layers + 1) * hidden
    width = residual_size + vocab

    def trace(name):
        path = folder / (name + ".bin")
        if path.stat().st_size != 4 * width * tokens:
            raise ValueError(f"wrong trace size: {path}")
        x = np.memmap(path, dtype="<f4", mode="r", shape=(tokens, width))
        states = x[:, :residual_size].reshape(tokens, layers + 1, hidden)
        logits = x[:, residual_size:]
        if (
            not np.isfinite(x).all()
            or not states.any(axis=2).all()
            or not logits.any(axis=1).all()
        ):
            raise ValueError(f"nonfinite or empty rows in {path}")
        return states, logits

    traces = {name: trace(name) for name in ("ref", "dense", "moe")}
    result = {}
    for a, b in [("ref", "dense"), ("ref", "moe"), ("dense", "moe")]:
        left, lp = traces[a]
        right, rp = traces[b]
        delta = np.abs(left - right).max(axis=-1)
        bad = np.argwhere(delta > tolerance)
        key = a + "-" + b
        max_logit = float(np.abs(lp - rp).max())
        picks = int(np.sum(lp.argmax(axis=1) == rp.argmax(axis=1)))
        result[key] = dict(
            max_residual=float(delta.max()),
            max_logit=max_logit,
            top1_equal=picks,
            tokens=tokens,
            first_mismatch=(
                None
                if not len(bad)
                else dict(token=int(bad[0, 0]), layer=int(bad[0, 1]) - 1)
            ),
            passed=not len(bad) and max_logit <= tolerance and picks == tokens,
        )
        np.savetxt(
            folder / (key + ".csv"),
            delta,
            delimiter=",",
            comments="",
            header="embedding," + ",".join(f"layer{i}" for i in range(layers)),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for name in ("layers", "hidden", "vocab", "tokens"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    result = compare(**vars(args))
    text = json.dumps(result, allow_nan=False, indent=2)
    print(text)
    (args.folder / "comparison.json").write_text(text, encoding="utf8")
    raise SystemExit(0 if all(row["passed"] for row in result.values()) else 1)
