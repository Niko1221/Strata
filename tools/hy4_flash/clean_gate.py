#!/usr/bin/env python3
"""End-to-end gate for the clean Hy4-Flash GGUF engine: Strata's logits against llama.cpp's logit dumps.

llama.cpp is never linked, loaded or built here. It is run once, as a separate program, to write one dump per case
(tools/hy4_flash/parity_reference.cpp does that: `<case>.f32`, a little-endian float32 matrix [rows, 120832]). This script

  clean_gate.py run     --strata BIN --model GGUF --pack DIR --out DIR [--cases tsv] [--only a,b] [--extra "ARGS"]
                        runs the engine once per case with --dump-logits (its production profile: no STRATA_* variable is
                        set here, whatever the caller exports stays) and leaves <case>.f32 in --out;
  clean_gate.py compare --ref DIR --got DIR [--cases tsv] [--noise DIR]
                        compares two directories of dumps.

Per case: top-1 agreement, mean KL(ref || got) over positions, max |delta logit|, the first position where the greedy
choice differs. A case is "greedy-identical" when top-1 agrees at every one of its positions.
Gate (the coordinator's, 2026-11-30): top-1 agreement >= 99.8 % over all positions, mean KL < 5e-4, and
greedy-identical on >= 90 % of the cases. `--noise DIR` takes a second reference dump (llama.cpp's other backend, or a
second run) and prints the same numbers for ref-vs-noise, which is the floor the clean engine is judged against.
Exit 0 when the gate passes, 1 when it fails, 2 on a usage or file error.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

VOCAB = int(os.environ.get("CLEAN_GATE_VOCAB", "120832"))   # the env var is for the self-test only
HERE = Path(__file__).resolve().parent


def load_cases(path):
    with open(path, newline="") as f:
        cases = list(csv.DictReader(f, delimiter="\t"))
    for c in cases:
        if len(c["token_ids"].split(",")) != int(c["prefix"]) + int(c["rows"]):
            sys.exit("bad token count in case %s" % c["case"])
    return cases


def read_dump(path, rows):
    import numpy as np
    want = rows * VOCAB * 4
    if not Path(path).is_file():
        raise FileNotFoundError(str(path))
    got = Path(path).stat().st_size
    if got != want:
        raise ValueError("%s: %d bytes, expected %d" % (path, got, want))
    return np.memmap(path, dtype="<f4", mode="r", shape=(rows, VOCAB))


def metrics(ref, got, n):
    """(top-1 hits, summed KL(ref||got), max |delta|, first differing position or -1)."""
    import numpy as np
    hits, kl, max_abs, first = 0, 0.0, 0.0, -1
    for i in range(0, n, 8):
        a = np.asarray(ref[i:i + 8], dtype=np.float64)
        b = np.asarray(got[i:i + 8], dtype=np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("non-finite logits")
        ea, eb = a.argmax(1), b.argmax(1)
        same = ea == eb
        hits += int(same.sum())
        if first < 0 and not same.all():
            first = i + int(np.argmin(same))
        max_abs = max(max_abs, float(np.max(np.abs(a - b))))
        a = a - a.max(1, keepdims=True)
        b = b - b.max(1, keepdims=True)
        a -= np.log(np.exp(a).sum(1, keepdims=True))   # log-softmax
        b -= np.log(np.exp(b).sum(1, keepdims=True))
        kl += float((np.exp(a) * (a - b)).sum())
    return hits, kl, max_abs, first


def compare(ref_dir, got_dir, cases, label):
    tot_hits = tot_rows = ident = 0
    tot_kl = 0.0
    worst = 0.0
    print("%s" % label)
    print("%-26s %9s %11s %12s %9s" % ("case", "top-1", "mean KL", "max|delta|", "1st diff"))
    for c in cases:
        n = int(c["rows"])
        ref = read_dump(Path(ref_dir) / (c["case"] + ".f32"), n)
        got = read_dump(Path(got_dir) / (c["case"] + ".f32"), n)
        hits, kl, mx, first = metrics(ref, got, n)
        tot_hits += hits
        tot_rows += n
        tot_kl += kl
        worst = max(worst, mx)
        ident += hits == n
        print("%-26s %9s %11.3g %12.3g %9s" % (c["case"], "%d/%d" % (hits, n), kl / n, mx, first if first >= 0 else "-"))
    top1 = tot_hits / tot_rows
    mkl = tot_kl / tot_rows
    print("total: top-1 %d/%d = %.4f %%, mean KL %.4g, max|delta| %.3g, greedy-identical %d/%d cases"
          % (tot_hits, tot_rows, 100 * top1, mkl, worst, ident, len(cases)))
    return top1, mkl, ident / len(cases)


def cmd_compare(a):
    cases = load_cases(a.cases)
    try:
        top1, mkl, idf = compare(a.ref, a.got, cases, "engine vs reference")
        if a.noise:
            compare(a.ref, a.noise, cases, "second reference dump vs reference (the noise floor)")
    except (OSError, ValueError) as e:
        print("error: %s" % e)
        return 2
    ok = top1 >= 0.998 and mkl < 5e-4 and idf >= 0.90
    print("GATE (top-1 >= 99.8 %%, mean KL < 5e-4, greedy-identical >= 90 %% of cases): %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_run(a):
    cases = load_cases(a.cases)
    only = set(a.only.split(",")) if a.only else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        name, n = c["case"], int(c["rows"])
        if only and name not in only:
            continue
        ids = out / (name + ".ids")
        ids.write_text(c["token_ids"])
        dump = out / (name + ".f32")
        dump.unlink(missing_ok=True)
        cmd = [a.strata, "--native", a.model, "--pack", a.pack, "--tokens-file", str(ids),
               "--prefix-tokens", c["prefix"], "--dump-logits", str(dump)] + (a.extra.split() if a.extra else [])
        log = out / (name + ".log")
        with open(log, "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=lf).returncode
        if rc or not dump.is_file() or dump.stat().st_size != n * VOCAB * 4:
            print("%s: failed (exit %d), see %s" % (name, rc, log))
            return 2
        print("%s: wrote %s" % (name, dump))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--strata", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--pack", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cases", default=str(HERE / "parity_cases.tsv"))
    r.add_argument("--only", default="")
    r.add_argument("--extra", default="")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--got", required=True)
    c.add_argument("--noise", default="")
    c.add_argument("--cases", default=str(HERE / "parity_cases.tsv"))
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
