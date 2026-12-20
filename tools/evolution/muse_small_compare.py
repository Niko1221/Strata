"""Bitwise check and time the four-layer byte-vocabulary Muse fixture on CUDA.

Generate it with muse_compact_fixture.py --host-fixture --layers 4.
This diagnostic deliberately refuses production-sized model files.
"""
import argparse
import json
import os
import re
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from muse_compare import execute


def cases():
    prompt = (3, 1, 4, 2, 6, 5) * 16 + (9,)
    return ([(prompt, 16)] * 10 +
            [(tuple((37 * i + 9) % 256 for i in range(n)), 3)
             for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 16, 17, 18, 31, 32, 33, 34, 64, 65, 66)])


def check_fixture(root):
    for name, expected in (("dense", 35184576), ("moe", 36086272)):
        path = root / (name + ".gguf")
        if not path.is_file() or path.stat().st_size != expected:
            raise ValueError(f"{path} must be the four-layer byte-tokenizer fixture ({expected} bytes)")


def run(args):
    check_fixture(args.fixture)
    args.output.mkdir(parents=True, exist_ok=False)
    requests = cases()
    results = {}
    for devices in args.gpus:
        pair = "," in devices
        flags = ["--gpus" if pair else "--device", devices, "--qsa-index", "off"]
        reference = None
        stats = {}
        plan = [("dense", 1, 0, 1), ("moe", 8, 1, 1), ("dense", 8, 0, 1),
                ("moe", 8, 0, 1), ("dense", 8, 1, 1), ("moe", 1, 0, 1)]
        if pair and os.name == "nt" and not args.skip_pageable:
            plan += [("moe", 8, 1, 0), ("dense", 8, 1, 0)]
        plan = [(*row, 0) for row in plan]
        if args.graphs:
            plan.extend((kind, 8, mma, 1, 1) for kind in ("moe", "dense") for mma in (0, 1))
        for repeat in range(args.rounds):
            for kind, width, mma, ring, graph in (plan if repeat % 2 == 0 else reversed(plan)):
                model = args.fixture / (kind + ".gguf")
                name = f"{kind}-batch{width}-imma{mma}-relay{ring}-graph{graph}"
                stem = f"{devices.replace(':', '_').replace('.', '_')}-{repeat}-{name}"
                base = args.output / stem
                env = dict(STRATA_MUSE_PREFILL_BATCH=str(width), STRATA_MUSE_IMMA=str(mma),
                           STRATA_PSEUDO_P2P=str(ring), STRATA_PSEUDO_SI="1",
                           STRATA_HAKUA_EVOLVE="1", STRATA_MUSE_VRAM_ONLY="0", STRATA_MUSE_GRAPH=str(graph))
                with patch.dict(os.environ, env):
                    rows = execute(args.engine, model, flags, requests, base, 256, dump=True, ctx=128)
                log = base.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                if ("prefill batch 8" in log) != (width == 8) or ("IMMA 16x8x16" in log) != bool(mma):
                    raise RuntimeError(f"{stem}: requested kernel not observed")
                if pair and os.name == "nt":
                    if "Pseudo-SI" not in log or any(s not in log for s in ("CUDA ", " PCI ")):
                        raise RuntimeError(f"{stem}: split placement was not observed")
                    if ("Pseudo-P2P" in log or "CUDA P2P" in log) != bool(ring):
                        raise RuntimeError(f"{stem}: requested transfer path not observed")
                replays = [int(n) for n in re.findall(r"Muse graph recordings=\d+ replays=(\d+)", log)]
                if (graph and (len(replays) != (2 if pair else 1) or min(replays) <= 0)) or (not graph and replays):
                    raise RuntimeError(f"{stem}: unexpected graph replay counts {replays}")
                ids = [row["tokens"] for row in rows]
                logits = base.with_suffix(".f32").read_bytes()
                values = np.frombuffer(logits, dtype="<f4")
                if not np.isfinite(values).all() or len(np.unique(values.reshape(-1, 256), axis=0)) < 2:
                    raise RuntimeError(f"{stem}: invalid scores")
                if reference is None:
                    reference = ids, logits
                if ids != reference[0] or logits != reference[1]:
                    diff = np.abs(values - np.frombuffer(reference[1], dtype="<f4"))
                    raise RuntimeError(f"{stem}: token/score mismatch, max abs {diff.max()}")
                timed = rows[1:10]
                if any(len(r["tokens"]) != 16 or min(r["pp_ms"], r["tg_ms"]) <= 0 for r in timed):
                    raise ValueError("invalid measurement")
                pp = median(97000 / r["pp_ms"] for r in timed)
                tg = median(15000 / r["tg_ms"] for r in timed)
                stats.setdefault(name, []).append({"pp": pp, "tg": tg, "run": stem})
                print(stem, round(pp, 1), round(tg, 1), "bitwise PASS", flush=True)
        results[devices] = {name: dict(prefill=median(r["pp"] for r in arr),
                                       decode=median(r["tg"] for r in arr), runs=arr)
                            for name, arr in stats.items()}
        (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("PASS", len(requests), "requests per configuration, same-device-order reference")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("fixture", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--gpus", nargs="+", default=["0,1", "1,0"])
    ap.add_argument("--rounds", type=int, choices=range(1, 9), default=2)
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--skip-pageable", action="store_true")
    run(ap.parse_args())
