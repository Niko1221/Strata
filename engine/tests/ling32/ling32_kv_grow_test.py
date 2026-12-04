#!/usr/bin/env python3
"""ling32_kv_grow_test.py - the lazy latent KV cache (tier B / C): growth with the conversation gives the same answers as reserving everything up front.

    python ling32_kv_grow_test.py STRATA_LING32_EXE WIDE_FIXTURE WIDE_MTP_FIXTURE WORKDIR

In tier B / C the engine reserves the latent cache for a first number of rows only (the planner counts only those, the card keeps more pool slots), doubles it when the position gets close, and the tier store
gives dynamic slots back when the card has no room (chunks of 64).  The values do not change, only where they live, so every run must produce the same bytes as a run with the whole context reserved up front.

The wide fixture runs a 1200-token prompt (--chunk 128) and 40 generated tokens with --ctx 4000 and --kv-init 64: the cache grows at the first chunk and again inside the prompt (position + chunk + 512 past
1024 rows) and the teacher-forced dump (<id>.tf.bin: top-K ids, logits, logsumexp of every prompt position) and the generated ids are compared byte for byte with --kv-init 0:

  tier B, lazy                       vs tier B, up front
  tier B, lazy, STRATA_L32_KV_FORCE_RELEASE=1 (a chunk of pool slots freed at every growth step)
  tier C (card + RAM + SSD), lazy    vs tier C, up front
  tier B, lazy, MTP sidecar speculative decoding (greedy)  vs  plain tier B up front (greedy speculation is exact)

Exit code 0 = pass.
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys


def run(exe, wide, work, name, jobs, extra, env_extra=None, mode="jobs"):
    out = os.path.join(work, name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    for k in ("STRATA_L32_LAZY_KV", "STRATA_L32_KV_FORCE_RELEASE", "STRATA_L32_LAZY_OOM"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    cmd = [exe, "--model", wide, "--" + mode, jobs, "--out", out, "--ctx", "4000", "--chunk", "128", "--no-selfcheck", "--stop", "999999"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    txt = p.stdout + p.stderr
    dump = os.path.join(out, "g1200.tf.bin")
    gj = os.path.join(out, "g1200.gen.json")
    if p.returncode != 0 or (mode == "genjobs" and not os.path.exists(gj)) or (mode == "jobs" and not os.path.exists(dump)):
        return None, "exit %d: %s" % (p.returncode, " | ".join(txt.strip().splitlines()[-3:]))
    ids = json.load(open(gj)).get("gen_ids") if os.path.exists(gj) else []
    h = hashlib.sha256(open(dump, "rb").read()).hexdigest()[:16] if os.path.exists(dump) else "-"
    grew = len(re.findall(r"latent KV cache: (\d+) of", txt))
    gave = len(re.findall(r"lazy KV gave", txt))
    return (h, ids, grew, gave), ""


def main():
    exe, wide, mtp, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    rnd = random.Random(20261203)
    ids = [rnd.randrange(1, 500) for _ in range(1200)]
    jobs = os.path.join(work, "jobs.jsonl")
    with open(jobs, "w") as f:
        f.write('{"id":"g1200","prompt_ids":[' + ",".join(map(str, ids)) + '],"cont_ids":[10],"gen":40,"tf":0}\n')
    gen = os.path.join(work, "genjobs.jsonl")
    with open(gen, "w") as f:
        f.write('{"id":"g1200","prompt_ids":[' + ",".join(map(str, ids)) + '],"gen":40}\n')
    tier_b = ["--tier", "hybrid", "--vram-budget-gib", "3", "--ram-budget-gib", "4"]
    tier_c = ["--tier", "nvme", "--vram-budget-gib", "0.001", "--ram-budget-gib", "0.001"]
    legs = [
        ("ref_b", "jobs", tier_b + ["--kv-init", "0"], None, False),
        ("lazy_b", "jobs", tier_b + ["--kv-init", "64"], None, True),
        ("lazy_b_rel", "jobs", tier_b + ["--kv-init", "64"], {"STRATA_L32_KV_FORCE_RELEASE": "1"}, True),
        ("ref_c", "jobs", tier_c + ["--kv-init", "0"], None, False),
        ("lazy_c", "jobs", tier_c + ["--kv-init", "64"], None, True),
        ("ref_spec_gen", "genjobs", tier_b + ["--kv-init", "0"], None, False),
        ("lazy_gen_oom", "genjobs", tier_b + ["--kv-init", "64"], {"STRATA_L32_LAZY_OOM": "1"}, True),   # the first allocation after the store is attached (the prompt span's buffers: genjobs prefill runs layer-major) fails once: release pool slots and retry
        ("lazy_spec_gen", "genjobs", tier_b + ["--kv-init", "64", "--mtp", mtp, "--spec", "mtp", "--spec-adaptive"], {"STRATA_L32_KV_FORCE_RELEASE": "1"}, True),
    ]
    res = {}
    for name, mode, extra, env, lazy in legs:
        r, err = run(exe, wide, work, name, gen if mode == "genjobs" else jobs, extra, env, mode)
        if r is None:
            print("FAIL: %s: %s" % (name, err))
            return 1
        res[name] = r
        print("%-14s dump %s, %d ids, %d growth messages, %d slot releases" % (name, r[0], len(r[1]), r[2], r[3]))
        if lazy and r[2] < (1 if name.endswith("_oom") else 2):   # the layer-major prefill of the genjobs leg grows once for the whole span
            print("FAIL: %s: the cache did not grow twice (%d messages): the test does not exercise growth" % (name, r[2]))
            return 1
        if not lazy and r[2] != 0:
            print("FAIL: %s: the up-front run printed a growth message" % name)
            return 1
    if res["lazy_gen_oom"][3] < 1:
        print("FAIL: the injected allocation failure did not release pool slots (retry path not taken)")
        return 1
    if res["lazy_b_rel"][3] < 1 or res["lazy_spec_gen"][3] < 1:
        print("FAIL: the forced release did not give any pool slots back")
        return 1
    for a, b in (("ref_b", "lazy_b"), ("ref_b", "lazy_b_rel"), ("ref_c", "lazy_c")):
        if res[a][0] != res[b][0] or res[a][1] != res[b][1]:
            print("FAIL: %s differs from %s (dump %s vs %s)" % (b, a, res[b][0], res[a][0]))
            return 1
    if res["ref_spec_gen"][1] != res["lazy_gen_oom"][1]:
        print("FAIL: the run with the injected allocation failure gives other ids than the up-front run")
        return 1
    if res["ref_spec_gen"][1] != res["lazy_spec_gen"][1]:
        print("FAIL: lazy + speculative ids differ from the up-front plain ids")
        return 1
    print("PASS: the same dump and ids with the latent cache grown lazily (tier B, tier B with slots given back, tier C, MTP speculation)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
