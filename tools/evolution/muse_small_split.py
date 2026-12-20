"""Compare two-card planning on the small four-layer Muse fixture only."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
from unittest.mock import patch

import numpy as np

from muse_compare import execute
from muse_small_compare import cases, check_fixture


def measure(args):
    check_fixture(args.fixture)
    args.output.mkdir(parents=True, exist_ok=False)
    data = {}
    runs = cases()
    reference = None
    for devices in args.gpus:
        flags = ["--gpus", devices, "--qsa-index", "off"]
        measurements = {}
        variants = [("dense", 0, 1), ("moe", 1, 1), ("moe", 0, 1), ("dense", 1, 1)]
        if args.compare_kv:
            variants.extend((kind, 0, 0) for kind in ("moe", "dense"))
        for rep in range(args.rounds):
            for kind, bandwidth, hint in (variants if rep % 2 == 0 else reversed(variants)):
                name = f"{kind}-roof{bandwidth}-hint{hint}"
                stem = f"{devices.replace(':', '_').replace('.', '_')}-{rep}-{name}"
                base = args.output / stem
                env = dict(STRATA_MUSE_PREFILL_BATCH="8", STRATA_MUSE_IMMA="1",
                           STRATA_PSEUDO_P2P="1", STRATA_PSEUDO_SI="1", STRATA_HAKUA_EVOLVE="1",
                           STRATA_MUSE_VRAM_ONLY="0", STRATA_MUSE_GRAPH="1",
                           STRATA_MUSE_ROOFLINE=str(bandwidth), STRATA_MUSE_KV_HINT=str(hint))
                with patch.dict(os.environ, env):
                    rows = execute(args.engine, args.fixture / (kind + ".gguf"), flags, runs, base,
                                   256, dump=True, ctx=128)
                log = base.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                cut = re.search(r"Pseudo-SI usable MiB .* cut (\d+)/4", log)
                applied = re.search(r"Pseudo-SI bandwidth .* resident (\d+)", log)
                if (not cut or bool(applied) != bool(bandwidth) or
                        (bandwidth and applied.group(1) != cut.group(1)) or
                        "prefill batch 8" not in log or "IMMA 16x8x16" not in log or
                        ("Pseudo-P2P" not in log and "CUDA P2P" not in log)):
                    raise RuntimeError(f"wrong route: {stem}")
                replay = re.findall(r"Muse graph recordings=(\d+) replays=(\d+)", log)
                if args.compare_kv and log.count("Muse prompt KV reserved 128 positions") != 2*hint:
                    raise RuntimeError(f"unexpected initial KV growth: {stem}")
                if len(replay) != 2 or min(int(r[1]) for r in replay) <= 0:
                    raise RuntimeError(f"missing graph replay: {stem}")
                scores = base.with_suffix(".f32").read_bytes()
                values = np.frombuffer(scores, dtype="<f4")
                if (values.size != len(runs)*256 or not np.isfinite(values).all() or
                        len(np.unique(values.reshape(-1, 256), axis=0)) < 2):
                    raise RuntimeError(f"invalid logits: {stem}")
                state = [row["tokens"] for row in rows], scores
                if reference is None:
                    reference = state
                if state != reference:
                    err = np.abs(values - np.frombuffer(reference[1], dtype="<f4"))
                    raise RuntimeError(f"token/score mismatch: {stem}, max abs {err.max()}")
                if any(len(row["tokens"]) != 16 or min(row["pp_ms"], row["tg_ms"]) <= 0 for row in rows[:10]):
                    raise RuntimeError(f"invalid timing: {stem}")
                sample = dict(run=stem, cut=int(cut.group(1)), graph=replay, first_ms=rows[0]["pp_ms"],
                              pp=median(97000 / row["pp_ms"] for row in rows[1:10]),
                              tg=median(15000 / row["tg_ms"] for row in rows[1:10]))
                measurements.setdefault(name, []).append(sample)
                print(stem, "cut", sample["cut"], round(sample["pp"]), round(sample["tg"]), "PASS", flush=True)
        data[devices] = {k: dict(prefill=median(v["pp"] for v in arr),
                                 decode=median(v["tg"] for v in arr),
                                 first_ms=median(v["first_ms"] for v in arr), runs=arr)
                         for k, arr in measurements.items()}
        (args.output / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", nargs="+", default=["0,1", "1,0"])
    parser.add_argument("--rounds", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--compare-kv", action="store_true", help="also test incremental KV growth")
    measure(parser.parse_args())
