"""Run the Q4 Lite native verifier pilot on idle hardware with local inputs.

    py -3.12 -B run.py --exe ENGINE --pack PACK --native TRUNK --ple-gguf IQ4_NL --expert-profile PROFILE --out NEW_DIR

Use --layer-split 25 for two cards and choose an unused output directory.
Each process runs six trials per case. Medians use trials 1 through 5.
Base disables suffix, compact transfer, precapture and adaptation. Plain
enables compact transfer and precapture. Fixed also enables suffix matching.
Adaptive adds verify width adaptation.
Only summary.json is retained. "valid" checks ID stability, agreement with
the current base when present and the requested instrumentation. Historical
copy agreement, graph counts and speed are reported separately.
This harness never contacts an application or API.
For CPU-only protocol tests, run py -3.12 -B -m unittest discover -v here.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time


# Three synthetic prompts with chat-template tokens. The historical copy
# reference is also published in ../evidence/pilot.json.
QUERIES = {
    "prose": (
        "248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,96143"
        ",158439,15303,185246,108200,19054,156196,97055,27279,96728,148368,97007,225983,28452"
        ",5205,106806,15303,186963,18602,96963,232786,28452,96044,149657,5205,241256,247359"
        ",15685,125303,96356,191200,96672,101225,19054,172808,1710,248046,198,248045,74455"
        ",198,248068,248069"
    ),
    "math": (
        "248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,181094"
        ",96822,172103,96500,96089,52122,95986,56657,152622,152222,99363,195739,172405,151629"
        ",5205,96053,172103,99363,27279,98696,155439,99222,28452,96500,137858,109265,15303"
        ",138065,95911,52122,161736,97546,48061,5205,168655,55407,95986,98952,96763,15303"
        ",99363,15303,246844,99363,28452,248003,68798,1710,123424,188135,104992,15303,98096"
        ",95856,28452,115669,160026,19054,125303,96356,15303,247359,15685,247206,172808,1710"
        ",248046,198,248045,74455,198,248068,248069"
    ),
    "copy": (
        "248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,11762"
        ",660,2943,4965,3559,6681,13,2233,16308,466,1970,66814,13,198,51076,15560,78229,83985"
        ",28113,44525,54399,88326,326,658,17762,10678,2075,66965,443,4897,29564,1322,13674,13"
        ",198,51076,15560,78229,83985,28113,44525,54399,88326,326,658,17762,10678,2075,66965"
        ",443,4897,29564,1322,13674,13,198,51076,15560,78229,83985,28113,44525,54399,88326"
        ",326,658,17762,10678,2075,66965,443,4897,29564,1322,13674,13,198,51076,15560,78229"
        ",83985,28113,44525,54399,88326,326,658,17762,10678,2075,66965,443,4897,29564,1322"
        ",13674,13,248046,198,248045,74455,198,248068,248069"
    ),
}
COPY_REFERENCE = [
    51076, 15560, 78229, 83985, 28113, 44525, 54399, 88326, 326, 658, 17762, 10678, 2075, 66965,
    443, 4897, 29564, 1322, 13674, 13, 198, 51076, 15560, 78229, 83985, 28113, 44525, 54399,
    88326, 326, 658, 17762, 10678, 2075, 66965, 443, 4897, 29564, 1322, 13674, 13, 198, 51076,
    15560, 78229, 83985, 28113, 44525, 54399, 88326, 326, 658, 17762, 10678, 2075, 66965, 443,
    4897, 29564, 1322, 13674, 13, 198, 51076,
]
METRICS = ("wall_ms", "ttft_ms", "pp_ms", "decode_ms", "tps", "accepted", "offered", "hits", "lookups")


def cache_slots(value):
    if value == "auto":
        return value
    if not value.isdecimal() or int(value) > 2_147_483_647:
        raise argparse.ArgumentTypeError("expected auto or a nonnegative slot count")
    return int(value)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("exe", "pack", "native", "ple-gguf", "expert-profile", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--layer-split", type=int, choices=[25])
    p.add_argument("--gpu", help="one CUDA ordinal, or two comma-separated ordinals for a split")
    p.add_argument("--min-match", type=int, choices=(3, 8, 16), default=3,
                   help="minimum suffix match for fixed and adaptive (default 3)")
    p.add_argument("--cache-slots", type=cache_slots, default="auto", metavar="N",
                   help="expert cache slots for all arms (default auto)")
    p.add_argument("--arm", choices=("base", "plain", "fixed", "adaptive", "both", "all"), default="both",
                   help="both runs base and adaptive. all runs base, plain, fixed and adaptive")
    a = p.parse_args(argv)
    a.gpu = a.gpu or ("0,1" if a.layer_split else "0")
    devices = a.gpu.split(",")
    if (len(devices) != (2 if a.layer_split else 1) or len(set(devices)) != len(devices)
            or not all(re.fullmatch(r"0|[1-9][0-9]*", d) for d in devices)):
        p.error("supply one ordinal per card in stage order")
    return a


def settings(a, arm):
    return dict(cache_slots=a.cache_slots, layer_split=a.layer_split, min_match=a.min_match,
                suffix_draft=a.min_match if arm in ("fixed", "adaptive") else 0,
                compact=arm != "base", precapture=arm != "base", adaptive=arm == "adaptive")


def launch(a, arm):
    cfg = settings(a, arm)
    cmd = [str(a.exe.resolve()), "--serve", "--pack", str(a.pack.resolve()), "--native", str(a.native.resolve()),
           "--ple-gguf", str(a.ple_gguf.resolve()), "--expert-profile", str(a.expert_profile.resolve()),
           "--pipeline-windows", "0", "--lookup-max-t", "0", "--gpu", a.gpu, "--expert-cache", str(cfg["cache_slots"]),
           "--prefill", "256", "--mmap-experts", "--kv", "int8", "--max-context", "131072",
           "--kv-resident", "20480", "--ple-io", "mmap", "--resident-budget-gib", "5.5",
           "--ram-keep-gib", "7", "--vram-reserve-mib", "2048", "--suffix-draft", str(cfg["suffix_draft"]),
           "--spec", "2", "--deterministic", "--adapt-every", "0", "--adapt-swaps", "0"]
    if a.layer_split:
        cmd.extend(["--layer-split", "25", "--trim-stage-weights"])
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "NUMBER_OF_PROCESSORS",
               "PROCESSOR_ARCHITECTURE", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PATH"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.gpu,
               STRATA_ARENA_RAM_WAIT_S="0", STRATA_HC_Q8="1", STRATA_HP_LIGHTCONE="1", STRATA_HP_RESIDUAL="1",
               STRATA_KV_STAGE_OWN="1", STRATA_PHOTON_KV="1", STRATA_PHOTON_ROUTER_EPS="0",
               STRATA_PIN_RESERVE_MIB="1280", STRATA_PREFILL_CPU_SHARE="0", STRATA_QWEN4_FILE_MBPS="87",
               STRATA_QWEN4_HOST_MBPS="3300", STRATA_RAM_SQUEEZE="off", STRATA_VRAM_FREE="device",
               STRATA_STARTUP_UNBUFFERED="0", STRATA_Q4_VERIFY_PLE_COMPACT=str(int(cfg["compact"])),
               STRATA_Q4_PRECAPTURE=str(int(cfg["precapture"])), STRATA_SPEC_ADAPT=str(int(cfg["adaptive"])))
    return cmd, env


def frame(writer, reader, ids):
    start = time.perf_counter()
    writer.write("GEN 64 ckpt=0 " + ids + "\n")
    writer.flush()
    out = []
    while True:
        f = reader.readline(65537).split()
        if not f or f[0] not in ("T", "RESUME", "REUSED", "PP", "DONE"):
            raise RuntimeError("invalid GEN response")
        if f[0] == "T":
            if len(f) != 2 or not f[1].isdecimal() or len(out) >= 64:
                raise RuntimeError("invalid token record")
            if not out:
                first = time.perf_counter()
            out.append(int(f[1]))
        elif f[0] in ("RESUME", "REUSED") and f[1:] != ["0"]:
            raise RuntimeError("unexpected prefix reuse")
        elif f[0] == "DONE":
            break
    elapsed = time.perf_counter() - start
    if (len(f) < 16 or len(out) != 64 or f[1:3] != ["64", str(ids.count(",") + 1)]
            or f[5] != "length" or f[8] != "0"):
        raise RuntimeError("unexpected DONE fields")
    pp, dec = map(float, f[3:5])
    accepted, offered, hits, lookups = (int(f[i]) for i in (6, 7, 9, 10))
    if not math.isfinite(pp + dec) or min(pp, dec) <= 0 or not 0 <= accepted <= offered:
        raise RuntimeError("invalid timing or acceptance")
    return dict(ids=out, wall_ms=round(elapsed * 1000, 3), ttft_ms=round((first - start) * 1000, 3),
                pp_ms=pp, decode_ms=dec, tps=64000 / dec, accepted=accepted, offered=offered, hits=hits, lookups=lookups)


def collect(cmd, env, work, timeout=1200):
    rows = []
    diag = dict(linear=None, max_T=[], decode_instantiations=[], fallback=[], adaptive_requests=0, compact=False, split25=False,
                profile_filled=[None] * (2 if "--layer-split" in cmd else 1))

    def diagnostics(stream):
        for line in iter(lambda: stream.readline(65537), ""):
            m = re.search(r"Q4 precapture decode_instantiations=(\d+) fallback=([01])", line)
            if m:
                diag["decode_instantiations"].append(int(m[1]))
                diag["fallback"].append(int(m[2]))
            if widths := re.search(r"STRATA_Q4_PRECAPTURE=1 linear=([0-9]+(?:,[0-9]+)*)(?=\s|$)", line):
                diag["linear"] = [int(t) for t in widths[1].split(",")]
            if "strata spec adapt: active " in line:
                diag["adaptive_requests"] += 1
                cap = re.search(r"\bmax_T=([0-9]+)(?=\s|$)", line)
                diag["max_T"].append(int(cap[1]) if cap else None)
            diag["compact"] |= "mapped IQ4_NL, 1152 bytes/token" in line
            diag["split25"] |= "layer split: CUDA1 runs layers 25-39" in line
            if first := re.search(r"pre-filled (\d+) of \d+ slots from the profile", line):
                diag["profile_filled"][0] = int(first[1])
            if len(diag["profile_filled"]) == 2:
                if second := re.search(r"layer split: CUDA1 runs layers 25-39, .*?, (\d+) of its \d+ profiled pairs", line):
                    diag["profile_filled"][1] = int(second[1])

    tmp = str(work.resolve())
    env = dict(env, TEMP=tmp, TMP=tmp, CUDA_CACHE_PATH=tmp)
    with subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as child:
        drain = threading.Thread(target=diagnostics, args=(child.stderr,), daemon=True)
        timer = threading.Timer(timeout, child.kill)
        drain.start()
        timer.start()
        try:
            while True:
                line = child.stdout.readline(65537)
                if not line or line.startswith("ERR"):
                    raise RuntimeError("engine did not reach READY")
                if line.startswith("READY "):
                    break
            for trial in range(6):
                for case in reversed(QUERIES) if trial % 2 else QUERIES:
                    row = frame(child.stdin, child.stdout, QUERIES[case])
                    rows.append(dict(case=case, trial=trial, **row))
            child.stdin.write("QUIT\n")
            child.stdin.flush()
            if child.wait(timeout=35):
                raise RuntimeError("engine exited unsuccessfully")
        finally:
            timer.cancel()
            if child.poll() is None:
                child.kill()
                child.wait()
            drain.join()
    return rows, diag


def summarize(rows, baseline):
    result = {}
    for case in QUERIES:
        group = [r for r in rows if r["case"] == case]
        stats = {key: statistics.median(r[key] for r in group[1:]) for key in METRICS}
        ids = group[0]["ids"]
        stats["output_hash"] = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
        stats["stable"] = all(r["ids"] == ids for r in group)
        if baseline:
            before = [r["ids"] for r in baseline if r["case"] == case]
            stats["matches_base"] = [r["ids"] for r in group] == before
        if case == "copy":
            stats["matches_old"] = all(r["ids"] == COPY_REFERENCE for r in group)
        result[case] = stats
    return result


def main(argv):
    a = parse(argv)
    if not a.pack.is_dir() or not all(f.is_file() for f in (a.exe, a.native, a.ple_gguf, a.expert_profile)):
        raise RuntimeError("check the input files and pack directory")
    arms = {"both": ("base", "adaptive"), "all": ("base", "plain", "fixed", "adaptive")}.get(a.arm, (a.arm,))
    a.out.mkdir(mode=0o700, exist_ok=False)
    report = {}
    baseline = None
    valid = True
    for arm in arms:
        print("Running", arm, flush=True)
        with tempfile.TemporaryDirectory(dir=a.out) as tmp:
            rows, diag = collect(*launch(a, arm), Path(tmp))
        metrics = summarize(rows, baseline)
        counts = diag["decode_instantiations"]
        diag["zero_decode_graphs"] = not any(counts) if len(counts) == len(rows) else None
        if arm == "base":
            baseline = rows
        for case, stats in metrics.items():
            valid &= stats["stable"] and stats.get("matches_base", True)
            print(arm, case, round(stats["tps"], 2), "tokens/s", "stable", stats["stable"],
                  "matches_base", stats.get("matches_base", "n/a"))
        if arm != "base":
            valid &= diag["compact"] and len(diag["decode_instantiations"]) == len(rows)
        valid &= diag["adaptive_requests"] == (len(rows) if arm == "adaptive" else 0)
        valid &= diag["split25"] == bool(a.layer_split)
        report[arm] = dict(settings=settings(a, arm), metrics=metrics, diagnostics=diag,
                           passes=[{k: v for k, v in r.items() if k != "ids"} for r in rows])
    with (a.out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(dict(valid=valid, arms=report), f, indent=2, allow_nan=False)
    return 0 if valid else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        sys.exit(str(e) if isinstance(e, RuntimeError) else "Run failed. Check inputs, a fresh output directory and engine compatibility.")
