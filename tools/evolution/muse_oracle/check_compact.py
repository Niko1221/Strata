"""Two-card parity matrix for the 4-layer compact Q4_K regression pair.

This test uses a small synthetic pair with 256 tokens and real 78-block
4-way expert layout. No weights are bundled. Each process exits before
the next starts. Throughput on the fixture is not a 30B benchmark.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muse_compare import execute
from muse_kl import compare
from muse_weight_io import _mutex

LENGTHS = (1, 2, 8, 9, 10, 16, 17, 24, 31, 32, 33, 64, 65, 127, 128, 129, 160, 257)
VOCAB = 256


def requests():
    rng = np.random.default_rng(3150)
    # Keep the CTAs' input vectors distinct across tile boundaries.
    case = [(tuple(int(v) for v in rng.integers(0, VOCAB, size=n)), 3) for n in LENGTHS]
    case += [((1, 3, 5, 7)*32, 64), ((34, 65, 91)*17, 48),
             ((4, 5)*14, 14), ((1, 2, 3), 1), ((1,)*51, 32)]
    return case


def check(args):
    models = {name: (args.fixture / f"{name}.gguf").resolve(strict=True) for name in ("dense", "moe")}
    if any(not (32 << 20) < p.stat().st_size < (40 << 20) for p in models.values()):
        raise ValueError("requires the 4-layer compact test pair")
    if models['dense'].samefile(models['moe']):
        raise ValueError("distinct models required")
    if args.proposal.stat().st_size != 134284:
        raise ValueError("expected a Julietta proposal file")
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    cases = requests()
    flags = ["--gpus", args.gpus, "--qsa-index", "off"]
    base = out / "baseline.f32"
    env = dict(STRATA_MUSE_DENSE=str(models["dense"]), STRATA_MUSE_MOE4=str(models["moe"]),
               STRATA_MUSE_VRAM_ONLY="0", STRATA_HAKUA_EVOLVE="1",
               STRATA_PSEUDO_P2P="1", STRATA_PSEUDO_SI="1", STRATA_MUSE_Q4_ACTIVATION_FP32="0")
    result = {"gpus": args.gpus, "input_lengths": [len(v[0]) for v in cases],
              "proposal_sha256": hashlib.sha256(args.proposal.read_bytes()).hexdigest(), "cases": []}
    # Any inherited debug override must not silently turn the claimed paths off.
    for key in tuple(os.environ):
        if key.startswith("STRATA_MUSE_") and key not in env:
            os.environ.pop(key)
    matrices = [("dense", 1, 0, 0, "off"), ("moe", 8, 1, 1, "off")]
    for width in args.widths:
        matrices += [(name, width, 1, 1, "off") for name in models]
    largest = max(args.widths)
    matrices += [("moe", largest, 0, 0, "off"), ("moe", largest, 1, 0, "off"),
                 ("moe", largest, 1, 1, "lookup"), ("dense", 8, 1, 1, "nn"),
                 ("moe", largest, 1, 1, "nn")]
    ok = True
    for name, width, tc, graph, mode in dict.fromkeys(matrices):
        key = f"{name}-p{width}-tc{tc}-g{graph}-{mode}"
        target = out / key
        env.update(STRATA_MUSE_PREFILL_ROWS=str(width), STRATA_MUSE_IMMA=str(tc),
                   STRATA_MUSE_GRAPH=str(graph), STRATA_MUSE_LOOKUP=str(int(mode=="lookup")))
        extra = ["--julietta-draft", str(args.proposal)] if mode == "nn" else []
        with patch.dict(os.environ, env):
            rows = execute(args.engine, models[name], flags + extra, cases, target, VOCAB, True, 512)
        log = target.with_suffix(".log").read_text(encoding="utf8", errors="replace")
        ids = [r["tokens"] for r in rows]
        data = target.with_suffix(".f32")
        if not base.exists():
            base.write_bytes(data.read_bytes())
            ref_ids = ids
        k = compare(base, data, VOCAB)
        batches = sum(map(int, re.findall(r"Muse history verification: (\d+) batches", log)))
        attempted = sum(map(int, re.findall(r"Muse Julietta draft: (\d+) attempts", log)))
        pp = list(map(int, re.findall(r"Muse prefill batch (\d+),", log)))
        compact = sum(map(int, re.findall(r"paired gate/up for (\d+) layers", log)))
        hw = list(dict.fromkeys(re.findall(r"CUDA (\d+) PCI ", log)))
        enabled = (len(hw) == 2 and (width == 1 and not pp or pp == [width]*2)
                   and bool("IMMA 16x8x16" in log) == bool(tc)
                   and (mode != "nn" or attempted > 0)
                   and (mode == "off" or batches > 0)
                   and (name == "dense" or compact == 4))
        item = dict(key=key, devices=hw, admitted=pp, paired=compact, attempts=attempted,
                    verified_blocks=batches, ids_equal=ids==ref_ids, kl=k, activated=enabled)
        item["passed"] = bool(enabled and item["ids_equal"] and k["passed"])
        ok &= item["passed"]
        result["cases"].append(item)
        (out/"partial.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print(key, "paths", enabled, "blocks", batches, "same IDs", item["ids_equal"],
              "exact", k["exact_rows"], "/", k["rows"], flush=True)
    result["passed"] = ok
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "fixture", "proposal", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--widths", type=int, nargs="+", default=[8,16,32,64,128],
                        choices=[8,16,32,64,128])
    args = parser.parse_args()
    with _mutex(r"Global\Strata.Muse.Launch.v1") if os.name == "nt" else nullcontext():
        raise SystemExit(0 if check(args) else 1)
