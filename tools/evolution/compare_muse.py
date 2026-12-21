"""Compare two local Muse GGUFs sequentially on one CUDA pair, excluding load and warmup."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time


def parse_protocol(text, count):
    tokens, rows = [], []
    if not text.startswith("READY "):
        raise ValueError("missing READY")
    for line in text.splitlines():
        if line.startswith("ERR"):
            raise ValueError(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            fields = line.split()
            if fields[1:3] != ["8", "2"] or fields[5:6] != ["length"] or len(tokens) != 8:
                raise ValueError("partial generation")
            pp, tg = map(float, fields[3:5])
            if not (0 < pp < float("inf") and 0 < tg < float("inf")):
                raise ValueError("invalid engine timings")
            rows.append(dict(tokens=tokens, pp_ms=pp, tg_ms=tg, tps=7000/tg))
            tokens = []
    if len(rows) != count + 1 or tokens:
        raise ValueError("incorrect run count")
    warmup = rows.pop(0)
    return dict(warmup=warmup, runs=rows, median_tps=median(r["tps"] for r in rows),
                median_pp_ms=median(r["pp_ms"] for r in rows),
                repeatable=all(r["tokens"] == rows[0]["tokens"] for r in rows))


def measure(args, model, name):
    cmd = [str(args.engine.resolve(strict=True)), "--model", str(model.resolve(strict=True)),
           "--gpus", args.gpus, "--serve", "--ctx", "128", "--reserve-mib", "1536",
           "--ram-budget-mib", "12288"]
    if args.qsa_index:
        cmd.extend(["--qsa-index", args.qsa_index])
    start = time.monotonic()
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=1800,
                          input="GEN 8 temperature=0 15,198\n" * (args.runs + 1))
    wall = time.monotonic() - start
    (args.out / (name + ".protocol")).write_text(proc.stdout, encoding="utf-8")
    (args.out / (name + ".log")).write_text(proc.stderr, encoding="utf-8")
    proc.check_returncode()
    if "layers [0," not in proc.stderr or "), CUDA " not in proc.stderr:
        raise RuntimeError("missing two-device placement evidence")
    result = parse_protocol(proc.stdout, args.runs)
    result.update(cmd=cmd, wall_s=wall)
    (args.out / (name + ".json")).write_text(json.dumps(result, indent=2))
    return result


def compare(dense, moe):
    a, b = (m["runs"][0]["tokens"] for m in (dense, moe))
    return dict(dense_tps=dense["median_tps"], moe4_tps=moe["median_tps"],
                moe4_delta_percent=100*(moe["median_tps"]/dense["median_tps"]-1),
                matching_positions=sum(x == y for x, y in zip(a, b)),
                first_difference=next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("engine", "dense", "moe4", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--qsa-index", default=os.getenv("STRATA_MUSE_QSA_INDEX"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    report = compare(measure(args, args.dense, "dense"), measure(args, args.moe4, "moe4"))
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
