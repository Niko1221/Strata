#!/usr/bin/env python3
"""ling32_mtp_tier_test.py - the MTP sidecar next to every memory tier (regression test of the tier store's table).

    python ling32_mtp_tier_test.py STRATA_LING32_EXE WIDE_FIXTURE WIDE_MTP_FIXTURE WORKDIR

The sidecar's experts are appended to the tier store's expert table with their offsets shifted to sit right behind the model's warm prefix, so the offset ranges of the sidecar's slabs and of the
model's slabs on the SSD overlap.  Every "is this slab in the RAM tier" test once used one range for both: a model slab on the SSD (tier C) with an offset in the sidecar's range was taken for a
RAM-resident one ("slab N differs from the file after the fill (RAM)", or wrong expert data at run time).

The test runs the wide fixture on a 300-token prompt (batches of >= 128 tokens take the grouped expert kernels) in tier A (all resident), B (card + RAM) and C (card + RAM + SSD), with the sidecar loaded and
without it, and compares the teacher-forced dump (<id>.tf.bin: the top-K ids, logits and logsumexp of every prompt position) byte for byte: all runs must be identical.  Exit code 0 = pass.
"""
import hashlib
import os
import random
import subprocess
import sys


def main():
    exe, wide, mtp, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    rnd = random.Random(20261202)
    ids = [rnd.randrange(1, 500) for _ in range(300)]
    jobs = os.path.join(work, "jobs.jsonl")
    with open(jobs, "w") as f:
        f.write('{"id":"p300","prompt_ids":[' + ",".join(map(str, ids)) + '],"cont_ids":[10],"gen":2,"tf":0}\n')
    tier_b = ["--tier", "hybrid", "--vram-budget-gib", "0.2", "--ram-budget-gib", "4"]
    tier_c = ["--tier", "nvme", "--vram-budget-gib", "0.001", "--ram-budget-gib", "0.001"]
    runs = [
        ("no sidecar, tier A", []),
        ("no sidecar, tier C", tier_c),
        ("sidecar, tier A", ["--mtp", mtp]),
        ("sidecar, tier B", ["--mtp", mtp] + tier_b),
        ("sidecar, tier C", ["--mtp", mtp] + tier_c),
    ]
    digests = []
    for i, (name, extra) in enumerate(runs):
        out = os.path.join(work, "run%d" % i)
        os.makedirs(out, exist_ok=True)
        cmd = [exe, "--model", wide, "--jobs", jobs, "--out", out, "--ctx", "400", "--no-selfcheck"] + extra
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        dump = os.path.join(out, "p300.tf.bin")
        if p.returncode != 0 or not os.path.exists(dump):
            tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
            print("FAIL: %s: exit %d: %s" % (name, p.returncode, " | ".join(tail)))
            return 1
        h = hashlib.sha256(open(dump, "rb").read()).hexdigest()[:16]
        digests.append(h)
        print("%-20s dump %s" % (name, h))
    if len(set(digests)) != 1:
        print("FAIL: the dumps differ between the memory tiers / with and without the sidecar")
        return 1
    print("PASS: the same dump in tier A, B and C, with and without the MTP sidecar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
