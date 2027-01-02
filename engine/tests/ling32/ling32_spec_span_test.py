#!/usr/bin/env python3
"""ling32_spec_span_test.py - speculative (MTP) decoding next to a tier store: the prompt runs layer-major (spans), the drafter's cache rows follow each span.

    python ling32_spec_span_test.py STRATA_LING32_EXE WIDE_FIXTURE WIDE_MTP_FIXTURE WORKDIR

spec_start used to prefill through the per-chunk forward() loop whenever a drafter was loaded (a 16K prompt on an RTX 5090: 11.4 s instead of 5 s); with a tier store it now runs forward_span over the prompt and the MTP
layer's rows come from the span's final residual rows.  The wide fixture runs a 300-token prompt with --chunk 64 (one span of 300 > the chunk, which is the user's default path), greedy, 24 generated tokens:

  plain tier B                      the reference ids
  spec  tier B (spans)              must give the same ids, and fewer forwards than the chunk loop
  spec  tier B, SPEC_SPAN=0         the chunk loop: the same ids
  spec  tier C (card + RAM + SSD)   spans through the ring: the same ids
  spec  tier A (all resident)       no provider, the plain chunk loop: the same ids

Greedy speculative decoding is exact, so every leg must equal the plain run.  Exit code 0 = pass.
"""
import json
import os
import random
import re
import subprocess
import sys


def run(exe, wide, jobs, out, extra, env_extra=None):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env.pop("STRATA_L32_SPEC_SPAN", None)
    if env_extra:
        env.update(env_extra)
    cmd = [exe, "--model", wide, "--genjobs", jobs, "--out", out, "--ctx", "400", "--no-selfcheck", "--chunk", "64", "--stop", "999999"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    txt = p.stdout + p.stderr
    gj = os.path.join(out, "p300.gen.json")
    if p.returncode != 0 or not os.path.exists(gj):
        return None, None, " | ".join(txt.strip().splitlines()[-3:]) + " (exit %d)" % p.returncode
    ids = json.load(open(gj)).get("gen_ids")
    m = re.search(r"tier store: (\d+) forwards", txt)
    return ids, int(m.group(1)) if m else None, ""


def main():
    exe, wide, mtp, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    rnd = random.Random(20261203)
    ids = [rnd.randrange(1, 500) for _ in range(300)]
    jobs = os.path.join(work, "jobs.jsonl")
    with open(jobs, "w") as f:
        f.write('{"id":"p300","prompt_ids":[' + ",".join(map(str, ids)) + '],"gen":24}\n')
    tier_b = ["--tier", "hybrid", "--vram-budget-gib", "0.2", "--ram-budget-gib", "4"]
    tier_c = ["--tier", "nvme", "--vram-budget-gib", "0.001", "--ram-budget-gib", "0.001"]
    spec = ["--mtp", mtp, "--spec", "mtp", "--spec-adaptive"]
    legs = [
        ("plain, tier B", tier_b, None),
        ("spec, tier B (spans)", spec + tier_b, None),
        ("spec, tier B, SPEC_SPAN=0", spec + tier_b, {"STRATA_L32_SPEC_SPAN": "0"}),
        ("spec, tier C (spans)", spec + tier_c, None),
        ("spec, tier A", spec, None),
    ]
    ref = None
    fwd = {}
    for i, (name, extra, env) in enumerate(legs):
        got, nf, err = run(exe, wide, jobs, os.path.join(work, "leg%d" % i), extra, env)
        if got is None:
            print("FAIL: %s: %s" % (name, err))
            return 1
        fwd[name] = nf
        print("%-28s %d ids, first %s, forwards %s" % (name, len(got), got[:6], nf))
        if ref is None:
            ref = got
        elif got != ref:
            k = next((j for j, (a, b) in enumerate(zip(ref, got)) if a != b), min(len(ref), len(got)))
            print("FAIL: %s differs from the plain run at id %d" % (name, k))
            return 1
    a, b = fwd["spec, tier B (spans)"], fwd["spec, tier B, SPEC_SPAN=0"]
    if a is not None and b is not None and not a < b:
        print("FAIL: the span path was not taken (forwards with spans %d, chunk loop %d)" % (a, b))
        return 1
    print("PASS: the same greedy ids with the MTP drafter in tier A, B (spans and chunk loop) and C; the span path took fewer forwards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
