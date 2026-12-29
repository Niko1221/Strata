#!/usr/bin/env python3
"""
Plan 3 V5 — Automated Quality-Gate Runner for Hy4.1-Flash quantized models.

Evaluates a candidate quant against a reference (BF16/Q8_0) across all four Plan 3 V5 gates:
  1. Per-domain & 99th-percentile KL divergence on raw FP32 logit dumps (`.f32`, vocab rows)
     + Top-1 agreement rate.
  2. Tool-call pass rate (JSONL records with `{"id": ..., "pass": bool}` — candidate must lose
     <= 2 of 40 tool calls vs reference).
  3. 4K-token output repetition / endless-loop check (JSONL/text outputs — candidate must add
     0 new endless loops vs reference).
  4. Math exact-answer accuracy check (JSONL records with `{"id": ..., "correct": bool}`).

Classifies the candidate into Plan 3 V4/V5 tiers:
  - Normal      : mean KL <= 0.05, p99 KL <= 0.25, tool drop <= 2, new loops == 0, math drop <= 2%
  - LessMemory  : mean KL <= 0.12, p99 KL <= 0.50, tool drop <= 2, new loops == 0, math drop <= 4%
  - WithWarning : mean KL <= 0.25, p99 KL <= 1.00, tool drop <= 4, new loops == 0, math drop <= 8%
  - REJECT      : fails above thresholds (or any NaN/Inf logits).

Zero external dependencies (Python 3 stdlib only). Cleanroom.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def read_f32_rows(path: Path, vocab: int) -> List[array.array]:
    raw = path.read_bytes()
    vals = array.array("f")
    vals.frombytes(raw)
    if sys.byteorder != "little":
        vals.byteswap()
    if len(vals) % vocab != 0:
        raise ValueError(f"{path}: {len(vals)} floats is not divisible by vocab={vocab}")
    n_rows = len(vals) // vocab
    return [vals[i * vocab : (i + 1) * vocab] for i in range(n_rows)]


def kl_and_top1(ref_row: array.array, cand_row: array.array) -> Tuple[float, bool, bool]:
    """Compute exact KL(P_ref || P_cand) and top-1 match in FP64. Returns (kl, top1_eq, finite_ok)."""
    n = len(ref_row)
    r_max = -math.inf
    c_max = -math.inf
    r_arg = 0
    c_arg = 0
    for i in range(n):
        rv = float(ref_row[i])
        cv = float(cand_row[i])
        if not (math.isfinite(rv) and math.isfinite(cv)):
            return (math.inf, False, False)
        if rv > r_max:
            r_max = rv
            r_arg = i
        if cv > c_max:
            c_max = cv
            c_arg = i
    r_sum = 0.0
    c_sum = 0.0
    for i in range(n):
        r_sum += math.exp(float(ref_row[i]) - r_max)
        c_sum += math.exp(float(cand_row[i]) - c_max)
    log_r_sum = math.log(r_sum) + r_max
    log_c_sum = math.log(c_sum) + c_max
    kl = 0.0
    for i in range(n):
        log_p = float(ref_row[i]) - log_r_sum
        p = math.exp(log_p)
        if p > 0.0:
            log_q = float(cand_row[i]) - log_c_sum
            kl += p * (log_p - log_q)
    return (max(0.0, kl), r_arg == c_arg, True)


def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(pct / 100.0 * len(s)) - 1)))
    return s[idx]


def has_endless_loop(text: str, min_period: int = 12, max_period: int = 200, min_repeats: int = 8) -> bool:
    """Detect degenerate tail repetition loops in generated outputs (e.g. 4K token generations)."""
    s = text.strip()
    if len(s) < min_period * min_repeats:
        return False
    tail = s[-max_period * min_repeats :]
    n = len(tail)
    for period in range(min_period, min(max_period, n // min_repeats) + 1):
        unit = tail[n - period :]
        if not unit.strip():
            continue
        reps = 1
        pos = n - 2 * period
        while pos >= 0 and tail[pos : pos + period] == unit:
            reps += 1
            pos -= period
        if reps >= min_repeats:
            return True
    return False


def load_jsonl(path: Path) -> List[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_quality_gate(
    ref_logits: Optional[Path],
    cand_logits: Optional[Path],
    vocab: int,
    domains_file: Optional[Path],
    tool_ref: Optional[Path],
    tool_cand: Optional[Path],
    math_ref: Optional[Path],
    math_cand: Optional[Path],
    outputs_ref: Optional[Path],
    outputs_cand: Optional[Path],
) -> Dict[str, object]:
    report: Dict[str, object] = {}
    any_nonfinite = False
    mean_kl = 0.0
    p99_kl = 0.0
    top1_pct = 100.0
    per_domain: Dict[str, Dict[str, float]] = {}

    if ref_logits and cand_logits:
        r_rows = read_f32_rows(ref_logits, vocab)
        c_rows = read_f32_rows(cand_logits, vocab)
        if len(r_rows) != len(c_rows):
            raise ValueError(f"row count mismatch: ref={len(r_rows)} vs cand={len(c_rows)}")
        domain_labels = ["all"] * len(r_rows)
        if domains_file and domains_file.exists():
            lines = [ln.strip() for ln in domains_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for i in range(min(len(lines), len(domain_labels))):
                domain_labels[i] = lines[i]

        all_kls: List[float] = []
        all_t1 = 0
        dom_kls: Dict[str, List[float]] = defaultdict(list)
        dom_t1: Dict[str, int] = defaultdict(int)
        for idx, (rr, cr) in enumerate(zip(r_rows, c_rows)):
            kl, eq, fin = kl_and_top1(rr, cr)
            if not fin:
                any_nonfinite = True
            all_kls.append(kl)
            if eq:
                all_t1 += 1
            dom = domain_labels[idx]
            dom_kls[dom].append(kl)
            if eq:
                dom_t1[dom] += 1

        mean_kl = sum(all_kls) / max(1, len(all_kls))
        p99_kl = percentile(all_kls, 99.0)
        top1_pct = 100.0 * all_t1 / max(1, len(all_kls))
        for dom, vals in sorted(dom_kls.items()):
            per_domain[dom] = {
                "n": len(vals),
                "mean_kl": sum(vals) / len(vals),
                "p99_kl": percentile(vals, 99.0),
                "top1_pct": 100.0 * dom_t1[dom] / len(vals),
            }
        report["logits"] = {
            "rows": len(all_kls),
            "nonfinite": any_nonfinite,
            "mean_kl": mean_kl,
            "p99_kl": p99_kl,
            "top1_pct": top1_pct,
            "per_domain": per_domain,
        }

    tool_drop = 0
    if tool_ref and tool_cand:
        tr = {x["id"]: bool(x["pass"]) for x in load_jsonl(tool_ref)}
        tc = {x["id"]: bool(x["pass"]) for x in load_jsonl(tool_cand)}
        ref_pass = sum(1 for v in tr.values() if v)
        cand_pass = sum(1 for k in tr if tc.get(k, False))
        tool_drop = max(0, ref_pass - cand_pass)
        report["tool_calls"] = {
            "total": len(tr),
            "ref_pass": ref_pass,
            "cand_pass": cand_pass,
            "drop": tool_drop,
            "gate_ok": tool_drop <= 2,
        }

    math_drop_pp = 0.0
    if math_ref and math_cand:
        mr = {x["id"]: bool(x["correct"]) for x in load_jsonl(math_ref)}
        mc = {x["id"]: bool(x["correct"]) for x in load_jsonl(math_cand)}
        r_acc = 100.0 * sum(1 for v in mr.values() if v) / max(1, len(mr))
        c_acc = 100.0 * sum(1 for k in mr if mc.get(k, False)) / max(1, len(mr))
        math_drop_pp = max(0.0, r_acc - c_acc)
        report["math"] = {
            "total": len(mr),
            "ref_pct": r_acc,
            "cand_pct": c_acc,
            "drop_pp": math_drop_pp,
        }

    new_loops = 0
    if outputs_cand:
        ref_loops: Dict[str, bool] = {}
        if outputs_ref and outputs_ref.exists():
            for x in load_jsonl(outputs_ref):
                ref_loops[str(x["id"])] = has_endless_loop(str(x.get("text", "")))
        cand_items = load_jsonl(outputs_cand)
        cand_loop_ids = []
        for x in cand_items:
            oid = str(x["id"])
            looped = has_endless_loop(str(x.get("text", "")))
            if looped:
                cand_loop_ids.append(oid)
                if not ref_loops.get(oid, False):
                    new_loops += 1
        report["repetition"] = {
            "evaluated": len(cand_items),
            "cand_loops": len(cand_loop_ids),
            "new_loops": new_loops,
            "gate_ok": new_loops == 0,
        }

    # Tier classification (Plan 3 V4/V5)
    if any_nonfinite or new_loops > 0 or mean_kl > 0.25 or p99_kl > 1.00 or tool_drop > 4 or math_drop_pp > 8.0:
        tier = "REJECT"
    elif mean_kl <= 0.05 and p99_kl <= 0.25 and tool_drop <= 2 and math_drop_pp <= 2.0:
        tier = "Normal"
    elif mean_kl <= 0.12 and p99_kl <= 0.50 and tool_drop <= 2 and math_drop_pp <= 4.0:
        tier = "LessMemory"
    else:
        tier = "WithWarning"

    report["tier"] = tier
    report["pass"] = tier != "REJECT"
    return report


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hy4.1-Flash Plan 3 V5 automated quality-gate runner")
    ap.add_argument("--ref-logits", type=Path, default=None, help="Reference FP32 logits file (.f32)")
    ap.add_argument("--cand-logits", type=Path, default=None, help="Candidate FP32 logits file (.f32)")
    ap.add_argument("--vocab", type=int, default=120832, help="Vocab size (default 120832 for Hy4.1-Flash)")
    ap.add_argument("--domains", type=Path, default=None, help="Optional per-row domain label file")
    ap.add_argument("--tool-ref", type=Path, default=None, help="Reference tool-call JSONL")
    ap.add_argument("--tool-cand", type=Path, default=None, help="Candidate tool-call JSONL")
    ap.add_argument("--math-ref", type=Path, default=None, help="Reference math JSONL")
    ap.add_argument("--math-cand", type=Path, default=None, help="Candidate math JSONL")
    ap.add_argument("--outputs-ref", type=Path, default=None, help="Reference 4K outputs JSONL")
    ap.add_argument("--outputs-cand", type=Path, default=None, help="Candidate 4K outputs JSONL")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path")
    args = ap.parse_args(argv)

    rep = run_quality_gate(
        args.ref_logits,
        args.cand_logits,
        args.vocab,
        args.domains,
        args.tool_ref,
        args.tool_cand,
        args.math_ref,
        args.math_cand,
        args.outputs_ref,
        args.outputs_cand,
    )
    txt = json.dumps(rep, indent=2)
    print(txt)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
