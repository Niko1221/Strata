#!/usr/bin/env python3
"""
check_shapes.py — compares the operation tables of the four model headers with config/strata_shapes.json.

  tools\\lab_py.cmd tasks\\21_strata_dropin_parity_pack\\check_shapes.py [folder]      default: pack\\; exit code 1 if something differs

sync_headers.py runs it after every publish and check.

Why: the tests take N, K and the formats from the headers themselves. A wrong number in a table therefore passes every product test: the matrix is then simply
tested at the wrong shape. So this compares the tables with the list that they were written from.

Compared for every operation: name, N, K, number of experts, top-k, groups, and the list of formats, in both directions. `extra` formats of an operation (tuned
shapes that the model does not list) must not be in the model's own list. Also compared: hidden size, eps of the norms, router (experts, top-k, kind),
attention heads, key heads, window, heads of the indexer, and the reverse, that no operation of the header is missing in its AllOps list.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
SHAPES = (HERE / "strata_shapes.json") if (HERE / "strata_shapes.json").is_file() else (HERE.parents[1] / "config" / "strata_shapes.json")
HEADERS = {"hy41_flash": "hy41_sm120.cuh", "nemochonk_95b": "nemochonk_sm120.cuh", "qwen4_35b_a3b": "qwen4_sm120.cuh", "deepseek_v41_flash": "dsv41_sm120.cuh"}
ROUTERS = {"sigmoid_bias_norm": "kSigmoidBiasNorm", "sigmoid_bias": "kSigmoidBias", "sqrt_softplus_bias": "kSqrtSoftplusBias"}


def formats(text: str) -> List[str]:
    return sorted(re.findall(r"WeightFormat::(\w+)", text))


def operations(text: str) -> Dict[str, dict]:
    ops = {}
    for m in re.finditer(r"inline constexpr Op (\w+)\s*(?:=\s*(routed|dense_op)\(|\{)\"(\w+)\",([^;]*);", text):
        variable, kind, name, rest = m.groups()
        numbers = [int(x) for x in re.findall(r"(?<![\w.])\d+(?!\w)", rest.split("formats(")[0])]
        lists = re.findall(r"formats\(([^()]*)\)", rest)
        n, k = numbers[:2]
        experts, top_k, groups = (numbers[2], numbers[3], 0) if kind == "routed" else (0, 0, 0) if kind == "dense_op" else (numbers[2], numbers[3], numbers[4])
        ops[variable] = {"op": name, "n": n, "k": k, "experts": experts, "topk": top_k, "groups": groups, "quants": formats(lists[0]) if lists else [], "extra": formats(lists[1]) if len(lists) > 1 else []}
    return ops


def compare(model: str, want: dict, text: str) -> List[str]:
    """What the header of one model says differently from the list."""
    faults = []

    def same(what: str, got, expected) -> None:
        if got != expected:
            faults.append(f"{model}: {what}: header {got}, list {expected}")

    def number(pattern: str) -> List[str]:
        m = re.search(pattern, text)
        return list(m.groups()) if m else []

    ops = operations(text)
    listed = {s["op"]: s for s in want["gemm_shapes"]}
    same("operations", sorted(o["op"] for o in ops.values()), sorted(listed))
    every = re.search(r"using AllOps = OpList<([^>]*)>", text)
    same("AllOps", sorted(re.findall(r"ops::(\w+)", every.group(1))) if every else [], sorted(ops))
    for variable, o in ops.items():
        same(f"name of {variable}", o["op"], variable)
        s = listed.get(o["op"])
        if s is None:
            continue
        for key in ("n", "k", "experts", "topk", "groups"):
            same(f"{variable}.{key}", o[key], s.get(key, 0))
        same(f"{variable}.quants", o["quants"], sorted(s["quants"]))
        same(f"{variable}: extra formats that are in the list already", sorted(set(o["extra"]) & set(s["quants"])), [])

    a, at = want["architecture"], want["attention"]
    same("kHidden", number(r"\bkHidden = (\d+)"), [str(a["hidden_size"])])
    same("kNormEps", [float(x) for x in number(r"\bkNormEps = ([\d.e-]+)f")], [float(a["rms_norm_eps"])])
    if a.get("router_gating"):
        same("router", number(r"make_router\(glue::RouterKind::(\w+), (\d+), (\d+),"), [ROUTERS[a["router_gating"]], str(a["n_routed_experts"]), str(a["num_experts_per_tok"])])
    if "sparse_num_heads" in at:
        same("attention heads and window", number(r"kSparseHeads = (\d+), kSwaHeads = (\d+), kSwaWindow = (\d+)"), [str(at["sparse_num_heads"]), str(at["swa_num_heads"]), str(at["sliding_window"])])
    elif "num_heads" in at:
        same("attention heads", number(r"\bkHeads = (\d+)"), [str(at["num_heads"])])
    else:
        g = at.get("dsa_mqa") or at["qsa_full"]
        same("attention heads", number(r"\bkHeads = (\d+), kKvHeads = (\d+)"), [str(g["num_heads"]), str(g["num_kv_heads"])])
    i = want["indexer"]
    same("indexer heads", number(r"run_indexer<F, (\d+), M>"), [str(i.get("index_n_heads") or i.get("dsa_n_heads") or i.get("ix_heads"))])
    return faults


def self_test(models: Dict[str, dict], texts: Dict[str, str]) -> List[str]:
    """Every planted error has to be found."""
    plants = [("qwen4_35b_a3b", '"hc_down", 256, 8192', '"hc_down", 8192, 256'), ("hy41_flash", '"moe_routed_down", 1536, 1536, 512, 16', '"moe_routed_down", 1536, 1536, 512, 10'),
              ("nemochonk_95b", '"gdp_o", 3072, 1536, formats(WeightFormat::Q4_K, ', '"gdp_o", 3072, 1536, formats('), ("deepseek_v41_flash", '"attn_wo_a_grouped", 1024, 4096, 0, 0, 8', '"attn_wo_a_grouped", 1024, 4096, 0, 0, 4'),
              ("deepseek_v41_flash", "ops::attn_wkv, ", ""), ("hy41_flash", "kNormEps = 1e-5f", "kNormEps = 1e-6f"), ("nemochonk_95b", "RouterKind::kSigmoidBias,", "RouterKind::kSigmoidBiasNorm,"),
              ("qwen4_35b_a3b", "kKvHeads = 2", "kKvHeads = 1"), ("hy41_flash", "run_indexer<F, 16, M>", "run_indexer<F, 32, M>")]
    faults = []
    for model, old, new in plants:
        if texts[model].count(old) != 1:
            faults.append(f"self-test: cannot plant an error at {old!r} in {HEADERS[model]}")
        elif not compare(model, models[model], texts[model].replace(old, new)):
            faults.append(f"self-test: {old!r} -> {new!r} went unnoticed")
    return faults


def run(folder: Path) -> int:
    models = json.loads(SHAPES.read_text(encoding="utf-8"))["models"]
    texts = {m: (folder / h).read_text(encoding="utf-8") for m, h in HEADERS.items()}
    faults = [f"list: models {sorted(models)}, expected {sorted(HEADERS)}"] if set(models) != set(HEADERS) else []
    for model, text in texts.items():
        faults += compare(model, models[model], text)
    if not faults:
        faults = self_test(models, texts)
    for f in faults:
        print(f"DIFFERS  {f}")
    count = sum(len(operations(t)) for t in texts.values())
    print(f"shapes: {count} operations of {len(texts)} models against {SHAPES.name}, {len(faults)} differences")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "pack"))
