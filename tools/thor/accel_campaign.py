#!/usr/bin/env python3
"""Thor acceleration campaign: measure every speculative-decoding / drafter and
sm_110 perf switch that the released 0.1.75.2 engines accept, one server at a time.

Every arm starts its own engine through serve.server with an explicit config (so the
engine args are exactly the ones being measured), runs one suite against it, then shuts
it down. Results land in docs/bench-results/<out>/arms/<arm>/ plus a manifest.json.

Stages:
  A  serving-smoke  (context 32k, 4 slots)         - fast decode/prefill signal per arm
  B  standard-v1    (context 32k, 4 slots)         - protocol-comparable numbers
  C  long-prompt    (context per model, 1 slot)    - does the speedup hold at 128K-248K?
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

REPO = "/home/sedanrobot2/strata-thor-work"
PY = "/home/sedanrobot2/Strata/.venv/bin/python"
LAUNCH_DIR = os.path.expanduser("~/.local/state/strata/launch")
MODELS = os.path.expanduser("~/.local/share/strata/Strata-data/models")
PACKS = os.path.expanduser("~/.local/share/strata/Strata-data/packs")
DF2_PACK = os.path.expanduser("~/.local/share/strata/Strata-data/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack")
MTP_Q4 = os.path.join(MODELS, "qwen4-35b-a3b/Qwen4-35B-A3B-MTP.strata")
MTP_RT = os.path.expanduser("~/.local/share/strata/Strata-data/mtp/rt")
PORT = 8097
# standard-v1 (3 repeats per cell, ~18-22 min an arm) is only run for the arms whose
# numbers should be comparable with the upstream Spark table; the rest get serving-smoke.
STD_ARMS = ("q4_mtp2", "q4_mtp4", "q4_spec0", "iq_off", "iq_mtp4", "iq_df2",
            "ink_off", "ink_df2", "q36_off", "q36_mtp2")
ENV = dict(os.environ, STRATA_COMPONENTS_DIR=os.path.expanduser("~/rel-comp"))


def load_base(name):
    with open(os.path.join(LAUNCH_DIR, name)) as fh:
        return json.load(fh)


def arg_pairs(args):
    """Split an engine argv into (flag, value) pairs, then back to a flat list."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a.startswith("--") and i + 1 < len(args) and not args[i + 1].startswith("--"):
            out.append((a, args[i + 1]))
            i += 2
        else:
            out.append((a, None))
            i += 1
    return out


def flat(pairs):
    out = []
    for k, v in pairs:
        out.append(k)
        if v is not None:
            out.append(v)
    return out


def drop(pairs, names):
    return [(k, v) for (k, v) in pairs if k not in names]


def setv(pairs, name, value):
    pairs = [(k, str(value)) if k == name else (k, v) for (k, v) in pairs]
    if not any(k == name for (k, _) in pairs):
        pairs.append((name, str(value)))
    return pairs


def ctx(pairs, n):
    for name in ("--max-ctx", "--max-context"):
        if any(k == name for (k, _) in pairs):
            return [(name, str(n)) if k == name else (k, v) for (k, v) in pairs]
    return pairs + [("--max-context", str(n))]


# ---------------------------------------------------------------- arm table
def arms():
    a = []

    # ---- Qwen4-35B-A3B Compact (strata-q4-lite). The MTP sidecar is injected by serve
    # from the config keys qwen4_mtp / qwen4_mtp_mode, so the off arm must remove them. ----
    q4 = arg_pairs(load_base("compact-32k.json")["args"])
    q4 = ctx(drop(q4, {"--mtp", "--spec"}), 32768)
    q4_off = dict(id="q4_off", model="qwen4-35B-A3B-Compact", base="compact-32k.json",
                  pairs=q4, spec="no drafter", cfg_del=("qwen4_mtp", "qwen4_mtp_mode"))
    q4_mtp2 = dict(id="q4_mtp2", model="qwen4-35B-A3B-Compact", base="compact-32k.json",
                   pairs=q4, spec="MTP sidecar, --spec 2 (the shipped default)")
    q4_mtp4 = dict(id="q4_mtp4", model="qwen4-35B-A3B-Compact", base="compact-32k.json",
                   pairs=setv(q4, "--spec", 4), spec="MTP sidecar, --spec 4")
    q4_perf0 = dict(id="q4_mtp2_perf0", model="qwen4-35B-A3B-Compact", base="compact-32k.json",
                    pairs=q4, env={"STRATA_SM110_PERF": "0"},
                    spec="MTP sidecar, --spec 2 + sm_110 speed switches OFF")
    a += [q4_off, q4_mtp2, q4_mtp4, q4_perf0,
          dict(id="q4_spec0", model="qwen4-35B-A3B-Compact", base="compact-32k.json",
               pairs=setv(q4, "--spec", 0), cfg_del=("qwen4_mtp", "qwen4_mtp_mode"),
               spec="--spec 0: the sidecar still loads, nothing is speculated")]

    # ---- Qwen3.8-Flash-Next IQ3_S (base strata engine). serve injects the drafter from
    # the config key "drafting": off | mtp | dflash2 (the tuned pack, --spec 6, conf 0.35). ----
    iq = arg_pairs(load_base("iq3_s-32k.json")["args"])
    iq = ctx(drop(iq, {"--spec", "--spec-min-p", "--mtp", "--draft", "--draft-model",
                       "--draft-fallback", "--draft-conf", "--suffix-draft"}), 32768)
    a += [
        dict(id="iq_rel", model="qwen3.8-flash-next-iq3_s", base="iq3_s-32k.json",
             pairs=ctx(drop(iq, {"--expert-profile", "--pack"}), 32768),
             cfg_set={"drafting": "mtp"}, cfg_del=("drafting_probe",),
             spec="PROBE: the 0.1.75.2 release engine, no --pack and no --expert-profile"),
        dict(id="iq_off", model="qwen3.8-flash-next-iq3_s", base="iq3_s-32k.json",
             pairs=setv(iq, "--spec", 2),
             cfg_set={"drafting": "off"}, cfg_del=("drafting_probe",), default_components=True,
             spec="no draft layer (a native IQ pack still requires --spec >= 2; 0.1.61 engine: "
                  "the 0.1.75.2 engine refuses this pack's native_experts.txt)"),
        dict(id="iq_mtp4", model="qwen3.8-flash-next-iq3_s", base="iq3_s-32k.json", pairs=iq,
             cfg_set={"drafting": "mtp"}, cfg_del=("drafting_probe",), default_components=True,
             spec="MTP draft layer, --spec 4 (the shipped default; engine 0.1.61)"),
        dict(id="iq_df2", model="qwen3.8-flash-next-iq3_s", base="iq3_s-32k.json", pairs=iq,
             cfg_set={"drafting": "dflash2"}, cfg_del=("drafting_probe",), default_components=True,
             spec="DFlash2 drafter, tuned pack (serve picks --spec 6 --draft-conf 0.35; engine 0.1.61)"),
        dict(id="iq_mtp4_perf0", model="qwen3.8-flash-next-iq3_s", base="iq3_s-32k.json", pairs=iq,
             cfg_set={"drafting": "mtp"}, cfg_del=("drafting_probe",), default_components=True,
             env={"STRATA_SM110_PERF": "0"}, spec="MTP --spec 4 + sm_110 speed switches OFF (engine 0.1.61)"),
        dict(id="iq_df2_suf", model="qwen3.8-flash-next-iq3_s", base="iq3_s-32k.json",
             pairs=setv(iq, "--suffix-draft", 64), cfg_set={"drafting": "dflash2"},
             cfg_del=("drafting_probe",), default_components=True,
             spec="DFlash2 + prompt-lookup suffix drafting (--suffix-draft 64; engine 0.1.61)"),
    ]

    # ---- Qwen3.6-35B-A3B UD-Q4_K_XL (q36 route, --mtp N in the args themselves) ----
    q36 = arg_pairs(load_base("ud-q4_k_xl-32k.json")["args"])
    q36 = ctx(drop(q36, {"--mtp"}), 32768)
    a += [
        dict(id="q36_off", model="qwen3.6-35B-A3B-UD-Q4_K_XL", base="ud-q4_k_xl-32k.json",
             pairs=q36, spec="no drafter"),
        dict(id="q36_mtp2", model="qwen3.6-35B-A3B-UD-Q4_K_XL", base="ud-q4_k_xl-32k.json",
             pairs=setv(q36, "--mtp", 2), spec="--mtp 2 (the shipped default)"),
        dict(id="q36_mtp2_perf0", model="qwen3.6-35B-A3B-UD-Q4_K_XL", base="ud-q4_k_xl-32k.json",
             pairs=setv(q36, "--mtp", 2), env={"STRATA_SM110_PERF": "0"},
             spec="--mtp 2 + sm_110 speed switches OFF"),
    ]

    # ---- Inkling-2-Mini SQ-20 (its own DFlash 2 drafter, injected from config "drafting") ----
    ink = arg_pairs(load_base("sq-20-32k.json")["args"])
    ink = ctx(drop(ink, {"--draft", "--draft-beam", "--draft-adapt"}), 32768)
    a += [
        dict(id="ink_off", model="inkling-2-mini-sq-20", base="sq-20-32k.json", pairs=ink,
             cfg_set={"drafting": "off"}, cfg_del=("drafting_probe",), spec="no drafter"),
        dict(id="ink_df2", model="inkling-2-mini-sq-20", base="sq-20-32k.json", pairs=ink,
             cfg_set={"drafting": "dflash2"}, cfg_del=("drafting_probe",),
             spec="DFlash 2 drafter (the shipped auto choice)"),
        dict(id="ink_df2_perf0", model="inkling-2-mini-sq-20", base="sq-20-32k.json", pairs=ink,
             cfg_set={"drafting": "dflash2"}, cfg_del=("drafting_probe",),
             env={"STRATA_SM110_PERF": "0"}, spec="DFlash 2 + sm_110 speed switches OFF"),
    ]

    # ---- Hy4-Flash SQ-64 (native dfly2 drafter, an engine arg) ----
    hy = arg_pairs(json.load(open(os.path.join(REPO, "hy4-cfg-hy4-sq64-256k-final.json")))["args"])
    hy = ctx(drop(hy, {"--draft", "--draft-tokens"}), 32768)
    a += [
        dict(id="hy4_off", model="hy4-flash-sq-64", raw=True, base="hy4-cfg-hy4-sq64-256k-final.json",
             pairs=hy, spec="no drafter", no_std=True),
        dict(id="hy4_dfly2", model="hy4-flash-sq-64", raw=True, base="hy4-cfg-hy4-sq64-256k-final.json",
             no_std=True, pairs=setv(hy, "--draft", "dfly2"), spec="dfly2 drafter (the shipped default)"),
    ]
    return a


# ---------------------------------------------------------------- runner
def health(timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(5)
    return None


def free_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1048576, 1)
    return None


def stop_all():
    subprocess.run(["pkill", "-f", "serve.server"], capture_output=True)
    subprocess.run(["pkill", "-f", "strata-hy4 --native"], capture_output=True)
    subprocess.run(["pkill", "-f", "strata-q4-lite --serve"], capture_output=True)
    subprocess.run(["pkill", "-f", "strata-inkling --serve"], capture_output=True)
    subprocess.run(["pkill", "-f", "strata-q36 --serve"], capture_output=True)
    subprocess.run(["pkill", "-f", "/strata --serve"], capture_output=True)
    time.sleep(10)


def run_arm(arm, out_root, suite, extra, log_dir, stop=True, bench=True, proc_out=None, leaf=None):
    arm_dir = os.path.join(out_root, "arms", leaf or arm["id"])
    cfg_path = os.path.join(log_dir, f"cfg-{leaf or arm['id']}.json")
    eng_log = os.path.join(log_dir, f"{leaf or arm['id']}.engine.log")

    base = load_base(arm["base"]) if not arm.get("raw") else json.load(open(os.path.join(REPO, arm["base"])))
    cfg = dict(base)
    exe = cfg.get("exe") or ""
    if exe and not exe.startswith("component:") and not os.path.isabs(exe):
        cfg["exe"] = os.path.join(REPO, exe)
    cfg["args"] = flat(arm["pairs"])
    cfg["args_written"] = cfg["args"]
    cfg["log"] = eng_log
    cfg["port"] = PORT
    cfg["cwd"] = os.path.join(REPO, "terminal")
    for k in arm.get("cfg_del") or ():
        cfg.pop(k, None)
    for k, v in (arm.get("cfg_set") or {}).items():
        cfg[k] = v
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh, indent=1)

    env = dict(os.environ) if arm.get("default_components") else dict(ENV)
    env.update(arm.get("env") or {})
    rec = dict(arm_id=arm["id"], model=arm["model"], spec=arm["spec"],
               engine_args=cfg["args"], env_extra=arm.get("env") or {},
               drafting=cfg.get("drafting"), qwen4_mtp_mode=cfg.get("qwen4_mtp_mode"),
               free_gib_before=free_gib(), suite=suite)
    proc = subprocess.Popen([PY, "-m", "serve.server", "--engine", "strata",
                             "--config", cfg_path, "--host", "127.0.0.1", "--port", str(PORT)] + extra,
                            cwd=os.path.join(REPO, "terminal"), env=env,
                            stdout=open(os.path.join(log_dir, f"{arm['id']}.serve.log"), "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    up = health(1200)
    rec["healthy_after_s"] = up
    if up is None:
        rec["status"] = "engine_did_not_start"
        tail = open(eng_log, errors="replace").read()[-800:] if os.path.exists(eng_log) else ""
        rec["engine_tail"] = tail
        proc.kill()
        stop_all()
        return rec
    if bench:
        cmd = [PY, "terminal/strata.py", "bench", "run", "--url", f"http://127.0.0.1:{PORT}", "--out", arm_dir] + suite
        r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=7200)
        rec["bench_rc"] = r.returncode
        rec["bench_tail"] = (r.stdout or r.stderr or "").strip().splitlines()[-6:]
        rec["status"] = "ok" if r.returncode == 0 else "bench_failed"
    else:
        rec["status"] = "ok"
    if stop:
        proc.kill()
        stop_all()
    elif proc_out is not None:
        proc_out.append(proc)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "docs/bench-results/2026-12-08-community-jetson-thor-sm110-accel"))
    ap.add_argument("--stages", default="A")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_dir = os.path.join(args.out, "logs")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out, "arms"), exist_ok=True)
    man_path = os.path.join(args.out, "manifest.json")
    results = json.load(open(man_path)) if os.path.exists(man_path) else []

    by_id = {a["id"]: a for a in arms()}
    wanted = [x for x in args.only.split(",") if x.strip()] or list(by_id)
    stop_all()
    for stage in args.stages:
        if stage == "A":
            suite, extra = ["--suite", "serving-smoke", "--concurrency", "4", "--request-timeout", "300"], ["--parallel", "4"]
        else:
            # a hand-written config has no model-file identity the bench can hash, so the run
            # is declared as a custom track instead of pretending to be a full standard result
            suite, extra = (["--suite", "standard-v1", "--track", "custom",
                             "--track-notes", "Thor sm_110 acceleration A/B, launched straight from a run config",
                             "--skip-model-hash"], ["--parallel", "4"])
        for aid in wanted:
            arm = by_id[aid]
            if stage == "B" and arm.get("no_std"):
                print(f"    skip B:{aid} (this engine refuses the standard-v1 sampling profile)", flush=True)
                continue
            if stage == "B" and aid not in STD_ARMS:
                print(f"    skip B:{aid} (serving-smoke only for this arm)", flush=True)
                continue
            tag = f"{stage}:{aid}"
            if any(r.get("tag") == tag for r in results):
                continue
            print(f"=== {tag} ({arm['model']} | {arm['spec']}) {time.strftime('%H:%M:%S')}", flush=True)
            try:
                rec = run_arm(arm, args.out, suite, extra, log_dir,
                              leaf=(aid + ("-std" if stage == "B" else "")))
            except Exception as exc:
                rec = dict(arm_id=aid, tag=tag, status="driver_error", error=str(exc))
                stop_all()
            rec["tag"] = tag
            rec["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            results.append(rec)
            with open(man_path, "w") as fh:
                json.dump(results, fh, indent=1)
            print(f"    -> {rec.get('status')} free={free_gib()} GiB", flush=True)
    print("=== ACCEL CAMPAIGN STAGES DONE ===", flush=True)


if __name__ == "__main__":
    main()
