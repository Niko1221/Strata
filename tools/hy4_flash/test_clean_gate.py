#!/usr/bin/env python3
"""Self-test of clean_gate.py on synthetic dumps (small vocabulary), against a float64 KL computed directly."""
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
V = 50
os.environ["CLEAN_GATE_VOCAB"] = str(V)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    cases = tmp / "cases.tsv"
    cases.write_text("case\tprefix\trows\ttoken_ids\nc1\t2\t4\t1,2,3,4,5,6\nc2\t2\t3\t1,2,3,4,5\n")
    rng = np.random.default_rng(7)
    ref, same, bad = tmp / "ref", tmp / "same", tmp / "bad"
    for d in (ref, same, bad):
        d.mkdir()
    for name, n in (("c1", 4), ("c2", 3)):
        a = rng.normal(0, 3, (n, V)).astype("<f4")
        a.tofile(ref / (name + ".f32"))
        a.tofile(same / (name + ".f32"))
        b = a.copy()
        b[1] = rng.normal(0, 3, V)          # a different row: breaks top-1 and adds KL
        b.astype("<f4").tofile(bad / (name + ".f32"))

    def run(got):
        return subprocess.run([sys.executable, str(here / "clean_gate.py"), "compare", "--ref", str(ref), "--got", str(got),
                               "--cases", str(cases)], capture_output=True, text=True)

    r = run(same)
    assert r.returncode == 0 and "PASS" in r.stdout, r.stdout + r.stderr
    r = run(bad)
    assert r.returncode == 1 and "FAIL" in r.stdout, r.stdout + r.stderr

    # the KL of the bad run, recomputed here in float64 from the files
    tot = 0.0
    for name, n in (("c1", 4), ("c2", 3)):
        a = np.fromfile(ref / (name + ".f32"), "<f4").reshape(n, V).astype(np.float64)
        b = np.fromfile(bad / (name + ".f32"), "<f4").reshape(n, V).astype(np.float64)
        pa = np.exp(a - a.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
        pb = np.exp(b - b.max(1, keepdims=True)); pb /= pb.sum(1, keepdims=True)
        tot += float((pa * (np.log(pa) - np.log(pb))).sum())
    want = tot / 7
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("total:")][0]
    got = float(line.split("mean KL")[1].split(",")[0])
    assert math.isclose(got, want, rel_tol=1e-3), (got, want)
    print("clean_gate self-test ok (mean KL %.4g vs %.4g)" % (got, want))
