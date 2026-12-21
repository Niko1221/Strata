"""Cross-check Muse generation on two cards against independent llama.cpp CPU traces.

Use only synthetic models from fixture.py. Each oracle trace contains the
6-token seed and 80 greedy continuations produced by llama_trace --continue.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muse_compare import execute
from muse_kl import compare
from muse_weight_io import _mutex

SEED = (3, 1, 4, 2, 6, 5)
STEPS = 80


def read_trace(path, layers, n):
    trace = np.fromfile(path, dtype="<f4").reshape(len(SEED) + STEPS, layers + 2, n)
    if not np.isfinite(trace).all():
        raise ValueError("nonfinite oracle")
    logits = trace[:, -1]
    seq = SEED + tuple(map(int, logits[len(SEED)-1:-1].argmax(-1)))
    return trace[:, 1:-1], logits, seq


def run(args):
    name = args.fixture.name
    n, layers = {"f32": (32, 52), "q4": (256, 8)}[name]
    models = {k: (args.fixture / (k + ".gguf")).resolve(strict=True) for k in ("dense", "moe")}
    if max(p.stat().st_size for p in models.values()) > 40 << 20:
        raise ValueError("fixture size out of range")
    oracle, logits, seq = read_trace(args.oracle, layers, n)
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    flags = ["--qsa-index", "off", "--gpus", args.gpus]
    env = dict(STRATA_MUSE_DENSE=str(models["dense"]), STRATA_MUSE_MOE4=str(models["moe"]),
               STRATA_MUSE_VRAM_ONLY="0", STRATA_MUSE_LOOKUP="0", STRATA_MUSE_PREFILL_ROWS="8")
    result = {"seed": SEED, "layers": layers, "width": n, "gpus": args.gpus,
              "oracle_sha256": hashlib.sha256(args.oracle.read_bytes()).hexdigest(),
              "oracle_next": seq[len(SEED):], "models": {}}
    logits.tofile(out / "oracle.f32")
    continuation = [(SEED, STEPS)]
    # Repeating an observed prefix ensures a proposal even for random fixture weights.
    control = [((15, 4, 12) * 10, 24), ((5, 7, 1, 2) * 6, 16), (SEED, STEPS)]
    for arm, path in models.items():
        report = result["models"][arm] = {}
        base = out / arm
        with patch.dict(os.environ, env):
            folder = None
            if args.trace:
                folder = out / (arm + "-states")
                folder.mkdir()
            forced = out / (arm + "-forced.f32")
            trace_env = os.environ.copy()
            if folder is not None:
                trace_env["STRATA_MUSE_GLIMMER_DUMP"] = str(folder)
            cmd = [str(args.engine.resolve(strict=True)), "--model", str(path), *flags,
                   "--tokens", ",".join(map(str, seq)), "--n", "0",
                   "--trace-logits", "--dump-logits", str(forced)]
            with (out / (arm + "-forced.log")).open("wb") as log:
                subprocess.run(cmd, env=trace_env, check=True, timeout=120, stdout=log,
                               stderr=subprocess.STDOUT)
            if folder is not None:
                diffs = []
                for t in range(len(seq)):
                    vals = np.stack([np.fromfile(folder/f"step{t}_layer{i}.f32", dtype="<f4")
                                     for i in range(layers)])
                    if vals.shape != (layers, n) or not np.isfinite(vals).all():
                        raise ValueError("incomplete residual")
                    diffs.append(np.max(abs(vals - oracle[t]), axis=-1))
                diffs = np.stack(diffs)
                report["max_abs_by_layer"] = diffs.max(axis=0).tolist()
                np.savetxt(out / (arm + "-layers.csv"), diffs, delimiter=",")
            rows = execute(args.engine, path, flags, continuation + control, base, n, dump=True, ctx=128)
            scores = np.fromfile(base.with_suffix(".f32"), dtype="<f4").reshape(len(rows), n)
            report["full_vocab"] = compare(out / "oracle.f32", out / (arm + "-forced.f32"), n)
            got = rows[0]["tokens"]
            report["first_greedy_difference"] = next((i for i, (x, y) in enumerate(
                zip(got, seq[len(SEED):])) if x != y), None)
            report["generated"] = len(got)
            print(arm, "logits", report["full_vocab"], "first disagreement",
                  report["first_greedy_difference"], flush=True)
            for mode in args.modes:
                dest = out / (arm + "-" + mode)
                opt = ["--julietta-draft", str(args.nn.resolve(strict=True))] if mode == "nn" else []
                with patch.dict(os.environ, {"STRATA_MUSE_LOOKUP": "1" if mode == "lookup" else "0"}):
                    check = execute(args.engine, path, flags + opt, continuation + control, dest, n, dump=True, ctx=128)
                ids_match = [x["tokens"] for x in check] == [x["tokens"] for x in rows]
                scores_match = np.array_equal(scores.ravel().view("<u4"),
                                              np.fromfile(dest.with_suffix(".f32"), "<u4"))
                log = dest.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                batches = sum(int(v) for v in re.findall(r"Muse history verification: (\d+) batches", log))
                report[mode] = dict(same_ids=ids_match, same_scores=scores_match, batches=batches)
                print(arm, mode, report[mode], flush=True)
                if not ids_match or not scores_match:
                    raise RuntimeError("drafting changed the target")
        (out / "progress.json").write_text(json.dumps(result, indent=2))
    result["dense_vs_moe"] = compare(out / "dense-forced.f32", out / "moe-forced.f32", n)
    result["prompt_parity"] = compare(out / "dense.f32", out / "moe.f32", n)
    result["active_modes"] = all(result["models"][arm][mode]["batches"] > 0
                                 for arm in models for mode in args.modes)
    result["oracle_tolerance"] = all(r["full_vocab"]["max_abs"] <= 1.e-4
                                    and r["full_vocab"]["top1_equal"] == len(seq)
                                    and max(r.get("max_abs_by_layer", [0.])) <= 1.e-4
                                    for r in result["models"].values())
    result["greedy_equal"] = all(r["generated"] == STEPS and r["first_greedy_difference"] is None
                                 for r in result["models"].values())
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Dense vs MoE", result["dense_vs_moe"])
    return (result["active_modes"] and result["greedy_equal"] and result["oracle_tolerance"]
            and result["dense_vs_moe"]["passed"] and result["prompt_parity"]["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("engine", "fixture", "oracle", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--modes", nargs="+", choices=["lookup", "nn"], default=[])
    p.add_argument("--nn", type=Path, help="Julietta .mgd proposal file, required in nn mode")
    args = p.parse_args()
    if "nn" in args.modes and not args.nn:
        p.error("--modes nn requires --nn FILE")
    if os.name != "nt":
        p.error("the CPU trace reader currently uses the Windows DLLs")
    with _mutex(r"Global\Strata.Muse.Launch.v1"):
        raise SystemExit(0 if run(args) else 1)
