#!/usr/bin/env python3
"""ling32_mtp_auto_test.py - --mtp-auto: the MTP sidecar is loaded only where it pays (the wiring of the engine, on the wide fixture).

    python ling32_mtp_auto_test.py STRATA_LING32_EXE WIDE_FIXTURE WIDE_MTP_FIXTURE WORKDIR

The rule (mtp_auto_pays in ling32_tier_planner.hpp, table-tested in ling32_tier_planner_test) decides from the memory tier and the measured host-to-device link; STRATA_L32_H2D_GBPS replaces the measurement here.
Legs (greedy, 24 generated tokens, 300-token prompt):

  tier B, link 24.4 GB/s, small pool (3090 / 4090) --mtp-auto: 'not loaded', no speculative decoding, the plan is made again without the sidecar
  tier B, link 24.4 GB/s, big pool (R9700)         --mtp-auto: 'loaded', speculative decoding on
  tier B, link 12 GB/s, big pool                   --mtp-auto: 'not loaded' (below the 16 GB/s floor)
  tier B, link 46 GB/s (PCIe 5.0 x16)              --mtp-auto: 'loaded' with the pool cut off, 'not loaded' with a small pool
  (the pool cut is moved by STRATA_L32_MTP_AUTO_MIN_CARD: the fixture's pool is tiny in bytes but holds many fixture experts)
  tier B, link 24.4 GB/s                         --mtp FILE (forced): the sidecar is loaded and speculation runs
  tier A (all resident)                          --mtp-auto: 'loaded'

Every leg must give the ids of the plain run (greedy speculation is exact).  Exit code 0 = pass.
"""
import json
import os
import random
import subprocess
import sys


def run(exe, wide, jobs, out, extra, link=None, min_card=None):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env.pop("STRATA_L32_H2D_GBPS", None)
    env.pop("STRATA_L32_MTP_AUTO_MIN_CARD", None)
    if link is not None:
        env["STRATA_L32_H2D_GBPS"] = str(link)
    if min_card is not None:
        env["STRATA_L32_MTP_AUTO_MIN_CARD"] = str(min_card)
    cmd = [exe, "--model", wide, "--genjobs", jobs, "--out", out, "--ctx", "400", "--no-selfcheck", "--chunk", "64", "--stop", "999999"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    txt = p.stdout + p.stderr
    gj = os.path.join(out, "p300.gen.json")
    if p.returncode != 0 or not os.path.exists(gj):
        return None, txt, "exit %d: %s" % (p.returncode, " | ".join(txt.strip().splitlines()[-3:]))
    return json.load(open(gj)).get("gen_ids"), txt, ""


def main():
    exe, wide, mtp, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    rnd = random.Random(20261203)
    ids = [rnd.randrange(1, 500) for _ in range(300)]
    jobs = os.path.join(work, "jobs.jsonl")
    with open(jobs, "w") as f:
        f.write('{"id":"p300","prompt_ids":[' + ",".join(map(str, ids)) + '],"gen":24}\n')
    tier_b = ["--tier", "hybrid", "--vram-budget-gib", "3", "--ram-budget-gib", "4"]
    spec = ["--spec", "mtp", "--spec-adaptive"]
    legs = [
        # name, extra args, link, expected 'MTP sidecar (--mtp-auto): ' text, whether speculation runs
        ("plain tier B", tier_b, None, None, False),
        ("auto, tier B, link 24.4, small pool", tier_b + ["--mtp-auto", mtp] + spec, 24.4, "not loaded", False, 1000000),   # RTX 3090 / 4090: about 4000 slots
        ("auto, tier B, link 24.4, big pool", tier_b + ["--mtp-auto", mtp] + spec, 24.4, "loaded", True, 0),   # AMD R9700: 5958 slots at 24-26 GB/s, MTP wins (the fixture's pool counts as big)
        ("auto, tier B, link 12, big pool", tier_b + ["--mtp-auto", mtp] + spec, 12.0, "not loaded", False, 0),   # PCIe 3.0 x16: below the 16 GB/s floor
        ("auto, tier B, link 46, pool cut off", tier_b + ["--mtp-auto", mtp] + spec, 46.0, "loaded", True, 0),
        ("auto, tier B, link 46, small pool", tier_b + ["--mtp-auto", mtp] + spec, 46.0, "not loaded", False, 1000000),   # the fixture's pool is tiny in bytes but holds many fixture experts: the cut is moved above them
        ("forced, tier B, link 24.4", tier_b + ["--mtp", mtp] + spec, 24.4, None, True),
        ("auto, tier A", ["--mtp-auto", mtp] + spec, None, "loaded", True),
    ]
    ref = None
    for i, leg in enumerate(legs):
        name, extra, link, want, spec_on = leg[:5]
        got, txt, err = run(exe, wide, jobs, os.path.join(work, "leg%d" % i), extra, link, leg[5] if len(leg) > 5 else None)
        if got is None:
            print("FAIL: %s: %s" % (name, err))
            return 1
        decided = [l for l in txt.splitlines() if l.startswith("MTP sidecar (--mtp-auto): ")]
        spec_line = any(l.startswith("speculative decoding: MTP") for l in txt.splitlines())
        print("%-28s %d ids, first %s, %s, speculation %s" % (name, len(got), got[:5], decided[0][26:60] if decided else "(no decision line)", "on" if spec_line else "off"))
        if want is not None:
            if not decided:
                print("FAIL: %s: no 'MTP sidecar (--mtp-auto):' line" % name)
                return 1
            tag = decided[0][len("MTP sidecar (--mtp-auto): "):]
            if not tag.startswith(want) or (want == "loaded" and tag.startswith("not loaded")):
                print("FAIL: %s: expected '%s', got '%s'" % (name, want, tag[:60]))
                return 1
        elif decided:
            print("FAIL: %s: a decision line without --mtp-auto" % name)
            return 1
        if spec_line != spec_on:
            print("FAIL: %s: speculation %s, expected %s" % (name, "on" if spec_line else "off", "on" if spec_on else "off"))
            return 1
        if ref is None:
            ref = got
        elif got != ref:
            print("FAIL: %s differs from the plain run" % name)
            return 1
    print("PASS: --mtp-auto loads the sidecar in tier A and over a fast link, drops it (and the speculation) over a slow link, --mtp forces it; greedy ids are the same in every leg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
