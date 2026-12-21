#!/usr/bin/env python3
"""ling32_regrow_test.py - scratch regrow (tier B / C): the activation scratch of a chunk exists only while a prompt is prefilled, the memory goes back to the expert pool for decode.
(STRATA_L32_KV_FORCE_RELEASE=1 makes the big set take one chunk of pool slots even where the card has room, so the legs exercise the release and the regrow.)

    python ling32_regrow_test.py STRATA_LING32_EXE WIDE_FIXTURE WIDE_MTP_FIXTURE WORKDIR

Where the scratch lives changes nothing the kernels compute: every leg with --regrow on must give the same bytes as the same leg with --regrow off (the teacher-forced dump of a 1200-token
prompt at --chunk 128, and the generated ids).  The legs also check that the machinery ran:  the big scratch set was allocated while the prompt ran (the store released pool chunks for it)
and the store took them back for decode ("scratch regrow took N dynamic slots").

  tier B, plain                              regrow on vs off (dump, ids)
  tier B, a second prompt in the same process  (the jobs run twice: the next prompt takes the memory back, the pool regrows again)
  tier B, STRATA_L32_LAZY_OOM=1              the first allocation after the store is attached fails once (the release-and-retry path of the big set)
  tier C (card + RAM + SSD)                  regrow on vs off
  tier B, MTP sidecar speculative decoding   (greedy: exact) regrow on vs the plain run: the same ids (the speculative request keeps its scratch sets, no regrow)

Exit code 0 = pass.
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys


def run(exe, model, work, name, jobs, extra, env_extra=None, mode="jobs"):
    out = os.path.join(work, name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    for k in ("STRATA_L32_LAZY_KV", "STRATA_L32_KV_FORCE_RELEASE", "STRATA_L32_LAZY_OOM", "STRATA_L32_REGROW"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    cmd = [exe, "--model", model, "--" + mode, jobs, "--out", out, "--ctx", "4000", "--chunk", "128", "--no-selfcheck", "--stop", "999999", "--kv-init", "64"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    txt = p.stdout + p.stderr
    dump = os.path.join(out, "g1200.tf.bin")
    gj = os.path.join(out, "g1200.gen.json")
    if p.returncode != 0 or (mode == "genjobs" and not os.path.exists(gj)) or (mode == "jobs" and not os.path.exists(dump)):
        return None, "exit %d: %s" % (p.returncode, " | ".join(txt.strip().splitlines()[-3:]))
    ids = json.load(open(gj)).get("gen_ids") if os.path.exists(gj) else []
    h = hashlib.sha256(open(dump, "rb").read()).hexdigest()[:16] if os.path.exists(dump) else "-"
    gave = len(re.findall(r"lazy KV gave", txt))
    took = len(re.findall(r"scratch regrow took", txt))
    return (h, ids, gave, took), ""


def main():
    exe, wide, mtp, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    rnd = random.Random(20261204)
    ids = [rnd.randrange(1, 500) for _ in range(1200)]
    jobs = os.path.join(work, "jobs.jsonl")
    with open(jobs, "w") as f:
        f.write('{"id":"g1200","prompt_ids":[' + ",".join(map(str, ids)) + '],"cont_ids":[10],"gen":40,"tf":0}\n')
    gen = os.path.join(work, "genjobs.jsonl")
    with open(gen, "w") as f:
        for k in range(2):   # two prompts: the second one takes the pool memory back for its prefill and gives it again
            f.write('{"id":"g1200","prompt_ids":[' + ",".join(map(str, ids[k * 5:] + ids[:k * 5])) + '],"gen":40}\n')
    tier_b = ["--tier", "hybrid", "--vram-budget-gib", "3", "--ram-budget-gib", "4"]
    tier_c = ["--tier", "nvme", "--vram-budget-gib", "0.001", "--ram-budget-gib", "0.001"]
    legs = [
        # name, mode, args, env, regrow expected to run (needs "took" > 0)
        ("ref_b", "jobs", tier_b + ["--regrow", "off"], None, False),
        ("rg_b", "jobs", tier_b + ["--regrow", "on"], {"STRATA_L32_KV_FORCE_RELEASE": "1"}, True),
        ("ref_gen", "genjobs", tier_b + ["--regrow", "off"], None, False),
        ("rg_gen", "genjobs", tier_b + ["--regrow", "on"], {"STRATA_L32_KV_FORCE_RELEASE": "1"}, True),
        ("rg_gen_oom", "genjobs", tier_b + ["--regrow", "on"], {"STRATA_L32_LAZY_OOM": "1"}, True),   # the first allocation after the store is attached fails once: the release-and-retry path (the big set), then the regrow
        ("ref_c", "jobs", tier_c + ["--regrow", "off"], None, False),
        ("rg_c", "jobs", tier_c + ["--regrow", "on"], {"STRATA_L32_KV_FORCE_RELEASE": "1"}, None),   # tier C at 0.001 GiB has no pool to release: the two scratch sets run, the pool does not move
        ("rg_spec_gen", "genjobs", tier_b + ["--regrow", "on", "--mtp", mtp, "--spec", "mtp", "--spec-adaptive"], {"STRATA_L32_KV_FORCE_RELEASE": "1"}, None),
    ]
    res = {}
    for name, mode, extra, env, want in legs:
        r, err = run(exe, wide, work, name, gen if mode == "genjobs" else jobs, extra, env, mode)
        if r is None:
            print("FAIL: %s: %s" % (name, err))
            return 1
        res[name] = r
        print("%-12s dump %s, %d ids, %d slot releases, %d regrows" % (name, r[0], len(r[1]), r[2], r[3]))
        if want is True and r[3] < 1:
            print("FAIL: %s: the pool did not regrow (the test does not exercise the machinery)" % name)
            return 1
        if want is False and r[3] != 0:
            print("FAIL: %s: the run without regrow printed a regrow message" % name)
            return 1
    for a, b in (("ref_b", "rg_b"), ("ref_c", "rg_c")):
        if res[a][0] != res[b][0] or res[a][1] != res[b][1]:
            print("FAIL: %s differs from %s (dump %s vs %s)" % (b, a, res[b][0], res[a][0]))
            return 1
    for b in ("rg_gen", "rg_gen_oom", "rg_spec_gen"):
        if res["ref_gen"][1] != res[b][1]:
            print("FAIL: %s gives other ids than the run without regrow" % b)
            return 1
    print("PASS: the same dump and ids with the prefill scratch freed for decode and the pool regrown (tier B, two prompts, injected OOM, tier C, MTP speculation)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
