#!/usr/bin/env python3
"""
Plan 3 Y1 — Standalone offline router forecast scorer for Hy4.1-Flash.

Scores forecasting strategies against router dumps produced by:
  - HY4_FLASH_ROUTING_DUMP=<path>          (lines: `step block e0 .. e15`)
  - HY4_FLASH_ROUTING_TOP32=<path>         (lines: `step block e0:s0 .. e31:s31`)
  - HY4_FLASH_EARLY_ROUTING_DUMP=<path>    (lines: `step src_block next_block p0 .. p15`)

Evaluates:
  1. Early-next-layer router hit rate (how many of block L+1's actual top-16 experts
     were predicted right after block L's attention half!).
  2. Previous-token persistence hit rate (same block, step t-1 -> step t).
  3. Y2 fractional-decay dual-timescale heat oracle (slow half-life 100, fast half-life 3,
     with optional near-miss top-17..32 rank bonus) vs legacy integer right-shift heat.
  4. Top-32 margin & overlap statistics across layers.

Zero external dependencies (Python 3 stdlib only). Cleanroom.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def load_routing_dump(path: Path) -> Tuple[Dict[Tuple[int, int], List[int]], Dict[Tuple[int, int], List[Tuple[int, float]]]]:
    """Parse either top-16 (`step blk e0 .. e15`) or top-32 (`step blk e0:s0 .. e31:s31`)."""
    top16: Dict[Tuple[int, int], List[int]] = {}
    top32: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) < 4 or parts[0].startswith("#"):
                continue
            step = int(parts[0])
            blk = int(parts[1])
            entries: List[Tuple[int, float]] = []
            for tok in parts[2:]:
                if ":" in tok:
                    eid_s, sc_s = tok.split(":", 1)
                    eid = int(eid_s)
                    sc = float(sc_s)
                else:
                    eid = int(tok)
                    sc = 0.0
                if eid >= 0:
                    entries.append((eid, sc))
            if entries:
                top16[(step, blk)] = [e for e, _ in entries[:16]]
                top32[(step, blk)] = entries[:32]
    return top16, top32


def load_early_dump(path: Path) -> Dict[Tuple[int, int], List[int]]:
    """Parse early next-layer router predictions (`step src_blk next_blk p0 .. p15`)."""
    preds: Dict[Tuple[int, int], List[int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) < 5 or parts[0].startswith("#"):
                continue
            step = int(parts[0])
            next_blk = int(parts[2])
            ids = [int(x) for x in parts[3:] if int(x) >= 0]
            if ids:
                preds[(step, next_blk)] = ids[:16]
    return preds


def simulate_y2_cache(
    top32: Dict[Tuple[int, int], List[Tuple[int, float]]],
    slots_per_layer: int,
    drafting: bool = False,
    use_near_miss: bool = True,
    legacy_shift: bool = False,
) -> Dict[str, float]:
    """Simulate per-layer cache hit rate with Y2 float decay vs legacy integer right-shift."""
    by_step_blk = sorted(top32.keys())
    if not by_step_blk:
        return {"hits": 0, "total": 0, "hit_rate": 0.0}

    # State per block
    resident: Dict[int, set] = defaultdict(set)
    slow: Dict[Tuple[int, int], float] = defaultdict(float)
    fast: Dict[Tuple[int, int], float] = defaultdict(float)
    last_tok: Dict[Tuple[int, int], int] = defaultdict(int)
    ep_s: Dict[Tuple[int, int], int] = defaultdict(int)
    ep_f: Dict[Tuple[int, int], int] = defaultdict(int)

    fw = 3.0 if drafting else 6.0
    hits = 0
    total = 0

    def score_of(blk: int, eid: int, step: int) -> float:
        key = (blk, eid)
        if legacy_shift:
            es = step // 100
            ef = step // 3
            ds = es - ep_s[key]
            df = ef - ep_f[key]
            s_val = int(slow[key]) >> ds if ds < 16 else 0
            f_val = int(fast[key]) >> df if df < 16 else 0
            slow[key] = float(s_val)
            fast[key] = float(f_val)
            ep_s[key] = es
            ep_f[key] = ef
            return float(s_val + 6 * f_val)
        dt = step - last_tok[key]
        if dt > 0:
            slow[key] *= math.pow(2.0, -dt / 100.0)
            fast[key] *= math.pow(2.0, -dt / 3.0)
            last_tok[key] = step
        return slow[key] + fw * fast[key]

    for step, blk in by_step_blk:
        entries = top32[(step, blk)]
        actual = [e for e, _ in entries[:16]]
        near = [e for e, _ in entries[16:32]]
        res = resident[blk]

        for e in actual:
            total += 1
            if e in res:
                hits += 1

        # Update heat
        for e in actual:
            _ = score_of(blk, e, step)
            slow[(blk, e)] += 1.0
            fast[(blk, e)] += 1.0
        if use_near_miss and not legacy_shift:
            for e in near:
                _ = score_of(blk, e, step)
                slow[(blk, e)] += 0.25
                fast[(blk, e)] += 0.125

        # Admit misses if hotter than coldest resident
        for e in actual:
            if e in res:
                continue
            if len(res) < slots_per_layer:
                res.add(e)
            elif slots_per_layer > 0:
                victim = min(res, key=lambda x: score_of(blk, x, step))
                if score_of(blk, e, step) > score_of(blk, victim, step):
                    res.remove(victim)
                    res.add(e)

    return {"hits": hits, "total": total, "hit_rate": (hits / total) if total else 0.0}


def score_forecast(
    top16: Dict[Tuple[int, int], List[int]],
    top32: Dict[Tuple[int, int], List[Tuple[int, float]]],
    early: Dict[Tuple[int, int], List[int]],
    slots_per_layer: int,
    drafting: bool,
) -> Dict[str, object]:
    # 1. Early next-layer router accuracy
    early_hits = 0
    early_total = 0
    early_by_layer: Dict[int, List[float]] = defaultdict(list)
    for (step, blk), pred in early.items():
        actual = top16.get((step, blk))
        if not actual:
            continue
        aset = set(actual)
        matched = sum(1 for p in pred if p in aset)
        early_hits += matched
        early_total += len(actual)
        early_by_layer[blk].append(matched / max(1, len(actual)))

    # 2. Previous-token persistence (step-1 -> step)
    prev_hits = 0
    prev_total = 0
    for (step, blk), actual in top16.items():
        prev = top16.get((step - 1, blk))
        if not prev:
            continue
        aset = set(actual)
        prev_hits += sum(1 for p in prev if p in aset)
        prev_total += len(actual)

    # 3. Near-miss (rank 17..32 at step-1 entering top-16 at step)
    nearmiss_hits = 0
    nearmiss_total = 0
    for (step, blk), actual in top16.items():
        prev32 = top32.get((step - 1, blk))
        if not prev32 or len(prev32) <= 16:
            continue
        nm = {e for e, _ in prev32[16:32]}
        aset = set(actual)
        nearmiss_hits += len(nm & aset)
        nearmiss_total += len(actual)

    # 4. Y2 fractional float decay (+ near-miss) vs legacy integer shift cache hit rate
    y2_full = simulate_y2_cache(top32, slots_per_layer, drafting=drafting, use_near_miss=True, legacy_shift=False)
    y2_no_nm = simulate_y2_cache(top32, slots_per_layer, drafting=drafting, use_near_miss=False, legacy_shift=False)
    legacy = simulate_y2_cache(top32, slots_per_layer, drafting=drafting, use_near_miss=False, legacy_shift=True)

    return {
        "samples": len(top16),
        "early_router": {
            "matched": early_hits,
            "total": early_total,
            "recall_at_16": (early_hits / early_total) if early_total else 0.0,
            "layers_evaluated": len(early_by_layer),
        },
        "prev_token_persistence": {
            "matched": prev_hits,
            "total": prev_total,
            "recall_at_16": (prev_hits / prev_total) if prev_total else 0.0,
        },
        "near_miss_17_32_next_step_entry": {
            "matched": nearmiss_hits,
            "total": nearmiss_total,
            "rate": (nearmiss_hits / nearmiss_total) if nearmiss_total else 0.0,
        },
        "cache_sim": {
            "slots_per_layer": slots_per_layer,
            "drafting": drafting,
            "y2_float_nearmiss": y2_full,
            "y2_float_only": y2_no_nm,
            "legacy_int_shift": legacy,
            "y2_gain_pp": 100.0 * (y2_full["hit_rate"] - legacy["hit_rate"]),
        },
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hy4.1-Flash Plan 3 Y1 offline router forecast scorer")
    ap.add_argument("--routing", required=True, type=Path, help="Router dump file (top-16 or top-32)")
    ap.add_argument("--early", type=Path, default=None, help="Optional early next-layer router dump file")
    ap.add_argument("--slots-per-layer", type=int, default=64, help="Simulated VRAM slots per MoE layer")
    ap.add_argument("--drafting", action="store_true", help="Evaluate Y2 with drafting fast_weight=3 (default 6)")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path")
    args = ap.parse_args(argv)

    top16, top32 = load_routing_dump(args.routing)
    early = load_early_dump(args.early) if args.early and args.early.exists() else {}
    res = score_forecast(top16, top32, early, args.slots_per_layer, args.drafting)

    text = json.dumps(res, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
