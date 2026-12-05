"""The argv a Qwen4 .strata start gets, for a grid of builds / backends / contexts: `python qwen4_argv_probe.py <tree root>` prints it as JSON.

Run against rel-02261e (619a0d3d9d, the 0.2.27 Control) it made tests/data/qwen4/released_argv_0227.json; test_qwen4_engine_gate pins the 0.2.28 Control against that file
with the released engines installed (or none).  The probe only calls pure argument builders (no download, no start).  Besides the user-arg sets it covers the DEFAULT start (no --parallel,
no "parallel" key: where 0.2.28's rule N0 would add `--parallel N`) on cards of 12 / 16 / 24 / 48 GB (the card's memory is patched in only where the tree has the reader)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BUILDS = ("Compact", "Balanced", "Ultra")
BACKENDS = ("cuda", "hip")
CONTEXTS = (8192, 131072, 524288, 1048576)
USER_ARGS = (
    [],
    ["--parallel", "8"],
    ["--batch", "4", "--ram-reserve-mib", "4096"],
    ["--slots", "2", "--vram-reserve", "2048"],
)
CARDS_GB = (12, 16, 24, 48)


def probe(root) -> dict:
    sys.path.insert(0, str(Path(root) / "terminal"))
    from strata_control import qwen4_family as q4
    from serve import qwen4_kind
    out = {}
    real_reader = getattr(q4, "card_vram_gib", None)
    real_wddm = q4.vram_reserve_args
    q4.vram_reserve_args = lambda backend=None, device=None, **kw: []          # the Windows display-card reserve depends on the machine: the same on every platform here
    try:
        for build in BUILDS:
            for backend in BACKENDS:
                for ctx in CONTEXTS:
                    setup = q4.engine_args(f"/models/Qwen4-{build}.strata", ple="/models/ple.gguf", ctx=ctx, device=0, backend=backend)
                    for i, mine in enumerate(USER_ARGS):
                        cfg = {"model_name": f"Qwen4-35B-A3B {build}", "backend": backend, "parallel": 8 if i == 0 else None, "args": list(setup) + list(mine)}
                        out[f"{build}|{backend}|{ctx}|{i}"] = {"setup": setup, "serve": qwen4_kind.strata_engine_args(cfg, announce=False)}
                    for gb in CARDS_GB:
                        if real_reader is not None:
                            q4.card_vram_gib = lambda device=None, *, models=None, _gb=gb: float(_gb)
                        cfg = {"model_name": f"Qwen4-35B-A3B {build}", "backend": backend, "args": list(setup)}
                        out[f"{build}|{backend}|{ctx}|default|{gb}gb"] = {"serve": qwen4_kind.strata_engine_args(cfg, announce=False)}
    finally:
        q4.vram_reserve_args = real_wddm
        if real_reader is not None:
            q4.card_vram_gib = real_reader
    return out


if __name__ == "__main__":
    print(json.dumps(probe(sys.argv[1]), indent=1, sort_keys=True))
