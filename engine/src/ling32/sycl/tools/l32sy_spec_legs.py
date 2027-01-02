#!/usr/bin/env python3
"""Every leg of ling32_spec_span_test.py without stopping at the first difference (SYCL bring-up).
    python l32sy_spec_legs.py EXE WIDE MTP WORKDIR"""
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
        return None, None, " | ".join(txt.strip().splitlines()[-4:]) + " (exit %d)" % p.returncode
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
        ("plain, tier A", [], None),
        ("plain, tier B", tier_b, None),
        ("plain, tier C", tier_c, None),
        ("spec, tier A", spec, None),
        ("spec, tier B (spans)", spec + tier_b, None),
        ("spec, tier B, SPEC_SPAN=0", spec + tier_b, {"STRATA_L32_SPEC_SPAN": "0"}),
        ("spec, tier C (spans)", spec + tier_c, None),
    ]
    ref = None
    for i, (name, extra, env) in enumerate(legs):
        got, nf, err = run(exe, wide, jobs, os.path.join(work, "leg%d" % i), extra, env)
        if got is None:
            print("%-28s FAIL: %s" % (name, err))
            continue
        if ref is None:
            ref = got
        print("%-28s %s forwards %s first %s" % (name, "SAME" if got == ref else "DIFF", nf, got[:8]))


main()
