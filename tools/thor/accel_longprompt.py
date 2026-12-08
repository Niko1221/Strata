#!/usr/bin/env python3
"""Stage C of the Thor acceleration campaign: does the speedup hold on real long inputs?

Same arms as the smoke campaign (tools/thor/accel_campaign.py), but launched at a big
context with one slot and measured with tools/thor/long_prompt_sweep.py.

Usage: python3 tools/thor/accel_longprompt.py [--arms q4_spec0,q4_mtp2,...] [--ctx 262144]
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accel_campaign as ac  # noqa: E402

REPO = ac.REPO
OUT = os.path.join(REPO, "docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel")
LONGDIR = os.path.join(OUT, "longprompt")

PLAN = {
    # what is worth the wall clock on one Thor: does the drafter still pay at 128K-248K?
    "q4_spec0": (262144, "4096,32768,131072,248000"),
    "q4_mtp2": (262144, "4096,32768,131072,248000"),
    "q4_mtp4": (262144, "4096,32768,131072,248000"),
    "hy4_off": (262144, "4096,32768,131072,248000"),
    "hy4_dfly2": (262144, "4096,32768,131072,248000"),
    "iq_mtp4": (131072, "4096,32768,110000"),
    "iq_df2": (131072, "4096,32768,110000"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(PLAN))
    args = ap.parse_args()
    os.makedirs(LONGDIR, exist_ok=True)
    os.makedirs(os.path.join(LONGDIR, "arms"), exist_ok=True)
    log_dir = os.path.join(OUT, "logs")
    by_id = {a["id"]: a for a in ac.arms()}
    man_path = os.path.join(LONGDIR, "manifest.json")
    results = []
    done = {r["arm_id"] for r in results}
    ac.stop_all()

    for aid in [x for x in args.arms.split(",") if x.strip()]:
        if aid in done:
            print(f"skip {aid} (already measured)", flush=True)
            continue
        arm = dict(by_id[aid])
        ctx, lengths = PLAN[aid]
        arm["pairs"] = ac.ctx(arm["pairs"], ctx)
        print(f"=== C:{aid} ({arm['model']} | {arm['spec']}) ctx={ctx} {time.strftime('%H:%M:%S')}", flush=True)
        holder = []
        rec = ac.run_arm(arm, os.path.join(OUT, "longprompt"),
                         ["--suite", "serving-smoke", "--concurrency", "1", "--request-timeout", "300"],
                         ["--parallel", "1"], log_dir, stop=False, proc_out=holder)
        if rec.get("status") != "ok":
            ac.stop_all()
            results.append(rec)
            json.dump(results, open(man_path, "w"), indent=1)
            continue
        out_json = os.path.join(LONGDIR, f"{aid}.json")
        extra = ["--reasoning-effort", "no_think"] if aid.startswith("hy4") else []
        cmd = [ac.PY, os.path.join(REPO, "tools/thor/long_prompt_sweep.py"),
               "--url", f"http://127.0.0.1:{ac.PORT}", "--out", out_json,
               "--lengths", lengths, "--repeats", "1", "--timeout", "1500"] + extra
        r = subprocess.run(cmd, cwd=REPO, env=ac.ENV, capture_output=True, text=True, timeout=20000)
        rec["sweep_rc"] = r.returncode
        rec["sweep_tail"] = (r.stdout or r.stderr or "").strip().splitlines()[-8:]
        rec["status"] = "ok" if r.returncode == 0 else "sweep_failed"
        for p in holder:
            p.kill()
        ac.stop_all()
        results.append(rec)
        json.dump(results, open(man_path, "w"), indent=1)
        print(f"    -> {rec['status']}", flush=True)
    print("=== STAGE C DONE ===", flush=True)


if __name__ == "__main__":
    main()
