#!/usr/bin/env python3
"""Pre-flight check for a Qwen4-35B-A3B GGUF against the shape this engine builds (qwen4_35b_a3b).

Reads only the GGUF header (mmap, no payload), so it runs on a 20-30 GB file in a second and can be pointed at the
model shard and the separate engram shard before anything is downloaded twice or the engine is started.

    python tools/gguf_qwen4_preflight.py UD-IQ4_XS/*-00001-of-00002.gguf
    python tools/gguf_qwen4_preflight.py MODEL.gguf --engram engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

Exit codes: 0 all checks pass, 1 a geometry mismatch, 2 a missing/unknown tensor, 3 unreadable file, 4 self-test.
"""
from __future__ import annotations

import argparse
import json
import mmap
import struct
import sys
import tempfile
from pathlib import Path

# ---- GGUF v3 reader -----------------------------------------------------------------------------------------
# Types are the format's, not the tensor types: 0..12 as in gguf-py's GGUFValueType.
(F_U8, F_I8, F_U16, F_I16, F_U32, F_I32, F_F32, F_BOOL, F_STR, F_ARR, F_U64, F_I64, F_F64) = range(13)
_FMT = {F_U8: "<B", F_I8: "<b", F_U16: "<H", F_I16: "<h", F_U32: "<I", F_I32: "<i",
        F_F32: "<f", F_BOOL: "<B", F_U64: "<Q", F_I64: "<q", F_F64: "<d"}
_SIZE = {F_U8: 1, F_I8: 1, F_U16: 2, F_I16: 2, F_U32: 4, F_I32: 4, F_F32: 4, F_BOOL: 1, F_U64: 8, F_I64: 8, F_F64: 8}

# Payload tensor types, only for their names in the report.
_TENSOR_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
                 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
                 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
                 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}

_ARR_SAMPLE = 512      # arrays longer than this keep their count only (tokenizer tables are ~250k strings)


class _R:
    def __init__(self, buf):
        self.b = buf
        self.p = 0

    def take(self, n):
        if self.p + n > len(self.b):
            raise ValueError("truncated GGUF header")
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        n = self.u64()
        if n > 1 << 20:
            raise ValueError("implausible string length")
        return self.take(n).decode("utf-8", "replace")

    def value(self, typ):
        if typ == F_STR:
            return self.string()
        if typ == F_ARR:
            etyp = self.u32()
            count = self.u64()
            if count > _ARR_SAMPLE:
                if etyp == F_STR:
                    for _ in range(count):
                        self.take(self.u64())
                elif etyp in _SIZE:
                    self.take(_SIZE[etyp] * count)
                else:
                    raise ValueError(f"unsupported array element type {etyp}")
                return {"count": count}
            return [self.value(etyp) for _ in range(count)]
        if typ in _FMT:
            return struct.unpack(_FMT[typ], self.take(_SIZE[typ]))[0]
        raise ValueError(f"unknown metadata type {typ}")


def read_gguf(path: Path) -> tuple[dict, list[dict]]:
    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            r = _R(mm)
            if r.take(4) != b"GGUF":
                raise ValueError("not a GGUF file")
            version = r.u32()
            if version != 3:
                raise ValueError(f"GGUF version {version}; this reader knows 3")
            n_tensors, n_kv = r.u64(), r.u64()
            meta = {}
            for _ in range(n_kv):
                k = r.string()
                meta[k] = r.value(r.u32())
            tensors = []
            for _ in range(n_tensors):
                name = r.string()
                n_dims = r.u32()
                dims = [r.u64() for _ in range(n_dims)]
                ttype = r.u32()
                offset = r.u64()
                tensors.append({"name": name, "shape": dims, "type": _TENSOR_TYPES.get(ttype, str(ttype)),
                                "offset": offset})
            return meta, tensors


# ---- what Qwen4-35B-A3B says, and what the qwen4_35b_a3b build expects --------------------------------------
# (qwen4exp.<key>; the trunk is block_count - nextn_predict_layers)
EXPECTED = {
    "block_count": 41,
    "nextn_predict_layers": 1,
    "embedding_length": 2048,
    "attention.head_count": 16,
    "attention.head_count_kv": 2,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "expert_count": 256,
    "expert_used_count": 8,
    "expert_feed_forward_length": 512,
    "expert_shared_feed_forward_length": 512,
    "ssm.conv_kernel": 4,
    "ssm.state_size": 128,
    "ssm.group_count": 16,
    "ssm.time_step_rank": 32,
    "ssm.inner_size": 4096,
    "full_attention_interval": 4,
    "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048,
    "hyper_connection.count": 4,
    "hyper_connection.low_rank": 256,
}

# A trunk layer's tensors that may arrive merged (llama.cpp's create_merged) or split.  The merged name changed
# once in the converter (`ssm_beta_alpha_cat` -> `ssm_beta_alpha`), so each pair accepts either spelling.
SPLIT_OR_MERGED = [
    (["attn_qkv.weight", "attn_gate.weight"], ["attn_qkv_gate.weight"]),
    (["ssm_beta.weight", "ssm_alpha.weight"], ["ssm_beta_alpha.weight", "ssm_beta_alpha_cat.weight"]),
    (["hc_attn_down.weight", "hc_attn_inject.weight"], ["hc_attn_down_inject.weight"]),
    (["hc_ffn_down.weight", "hc_ffn_inject.weight"], ["hc_ffn_down_inject.weight"]),
]


def trunk_of(meta: dict) -> int:
    return int(meta.get("qwen4exp.block_count", 0)) - int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0)


def check(model: Path, engram: Path | None) -> tuple[int, list[str], dict]:
    out: list[str] = []
    data: dict = {"model": str(model), "engram": str(engram) if engram else None, "problems": []}

    def bad(msg: str):
        out.append("  FAIL " + msg)
        data["problems"].append(msg)

    try:
        meta, tensors = read_gguf(model)
    except Exception as e:  # noqa: BLE001 - the point is to report any unreadable file
        return 3, [f"  FAIL {model}: {e}"], data

    arch = meta.get("general.architecture")
    out.append(f"architecture      {arch}")
    if arch != "qwen4exp":
        bad(f"general.architecture is {arch!r}, this build reads 'qwen4exp'")
    data["architecture"] = arch
    data["tensor_count"] = len(tensors)

    # ---- geometry: exactly the fields the compiled header pins
    geom = {}
    for key, want in EXPECTED.items():
        got = meta.get("qwen4exp." + key)
        geom[key] = got
        mark = "ok " if got == want else "BAD"
        detail = "" if got == want else f"  (this build: {want})"
        out.append(f"  {mark} {key:<38} {got}{detail}")
        if got != want:
            bad(f"qwen4exp.{key} = {got}, expected {want}")
    data["geometry"] = geom

    trunk = trunk_of(meta)
    out.append(f"  trunk layers: {trunk}  (+ {meta.get('qwen4exp.nextn_predict_layers', 0)} MTP)")
    data["trunk"] = trunk

    # ---- the layer split the interval claims, as the converter's compress_ratios array spells it
    ratios = meta.get("qwen4exp.attention.compress_ratios")
    if isinstance(ratios, dict):
        bad("attention.compress_ratios is longer than the sample cap")
    elif isinstance(ratios, list):
        interval = int(meta.get("qwen4exp.full_attention_interval", 4))
        exp = [0 if i % interval != interval - 1 else 4 for i in range(trunk)]
        exp += [4] * max(0, trunk and len(ratios) - trunk)
        if ratios[:trunk] != exp[:trunk]:
            bad("attention.compress_ratios does not match full_attention_interval on the trunk")
        elif len(ratios) != trunk + int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0):
            bad(f"attention.compress_ratios has {len(ratios)} entries; block_count has "
                f"{trunk + int(meta.get('qwen4exp.nextn_predict_layers', 0) or 0)}")
        else:
            out.append("  ok  attention.compress_ratios matches the 3:1 pattern, MTP block included")

    # ---- tensors, layer by layer
    names = {t["name"] for t in tensors}
    by_name = {t["name"]: t for t in tensors}
    data["naming"] = {}

    def need(name: str, where: str) -> bool:
        if name in names:
            return True
        bad(f"{where}: missing {name}")
        return False

    # the naming variant is decided once, from layer 0
    merged_any = False
    for split_names, merged_names in SPLIT_OR_MERGED:
        present_split = all(f"blk.0.{n}" in names for n in split_names)
        present_merged = next((m for m in merged_names if f"blk.0.{m}" in names), None)
        data["naming"][merged_names[0]] = ("merged" if present_merged and not present_split else
                                           "split" if present_split else "missing")
        merged_any |= present_merged is not None
        if not present_split and present_merged is None:
            bad(f"blk.0: neither {split_names} nor {merged_names}")

    common = ["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
              "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_exps.weight",
              "ffn_up_exps.weight", "ffn_down_exps.weight", "hc_attn_norm.weight",
              "hc_ffn_norm.weight", "hc_attn_up.weight", "hc_ffn_up.weight"]
    for name in common:
        need(f"blk.0.{name}", "blk.0")

    # the indexer must be on the full-attention layers only (3, 7, ... 39)
    qsa = [l for l in range(trunk) if l % 4 == 3]
    gdn = [l for l in range(trunk) if l % 4 != 3]
    for l in qsa[:1] + qsa[-1:]:
        for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                  "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight",
                  "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"]:
            need(f"blk.{l}.{n}", f"blk.{l}")
    for l in gdn[:1] + gdn[-1:]:
        for n in ["ssm_conv1d.weight", "ssm_out.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight"]:
            need(f"blk.{l}.{n}", f"blk.{l}")
        merged_beta = any(f"blk.{l}.{m}" in names
                          for m in ("ssm_beta_alpha.weight", "ssm_beta_alpha_cat.weight"))
        if not merged_beta:
            for n in ["ssm_beta.weight", "ssm_alpha.weight"]:
                need(f"blk.{l}.{n}", f"blk.{l}")

    # the PLE block: layer 1 (config ple_layer_ids [2], 1-based)
    for n in ["ple_key.weight", "ple_value.weight", "ple_conv1d.weight", "ple_norm_key.weight",
              "ple_norm_query.weight", "ple_norm_conv.weight"]:
        need(f"blk.1.{n}", "blk.1 (PLE)")
    ple_here = any(n.startswith("blk.1.ple_embedding.ngram_embedding")
                   or n == "per_layer_token_embd.weight" for n in names)
    out.append(f"  {'ok ' if ple_here else '..'} engram table in this file: {ple_here}")

    # the MTP head (blk.40), the hyper-connection variant
    for n in ["nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
              "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight"]:
        need(f"blk.{trunk}.{n}", f"blk.{trunk} (MTP)")

    # globals
    for n in ["token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight",
              "output_hc_up.weight"]:
        need(n, "global")

    # ---- shapes of the ones a wrong converter silently gets wrong
    want_shape = {
        "blk.0.ffn_gate_exps.weight": [2048, 512, 256],
        "blk.0.ffn_down_exps.weight": [512, 2048, 256],
        "blk.0.ffn_gate_inp.weight": [2048, 256],
        "blk.0.hc_attn_down.weight": [8192, 256],
        "blk.0.hc_attn_up.weight": [256, 8192],
        "blk.0.hc_attn_inject.weight": [8192, 4],
        "per_layer_token_embd.weight": [2048, None],   # rows vary by table; ne0 is the row width
        "output.weight": [2048, 248320],
    }
    for name, want in want_shape.items():
        t = by_name.get(name)
        if t is None:
            continue
        got = t["shape"]
        if len(got) != len(want) or any(w is not None and g != w for g, w in zip(got, want)):
            bad(f"{name} shape {got}, expected {want}")
        else:
            out.append(f"  ok  {name} {got} {t['type']}")

    # ---- the engram shard, if one is given
    if engram is not None:
        try:
            emeta, etensors = read_gguf(engram)
        except Exception as e:  # noqa: BLE001
            return 3, out + [f"  FAIL {engram}: {e}"], data
        enames = {t["name"] for t in etensors}
        earch = emeta.get("general.architecture")
        has = "per_layer_token_embd.weight" in enames
        out.append(f"engram            {len(etensors)} tensors, architecture {earch!r}, "
                   f"per_layer_token_embd {'present' if has else 'MISSING'}")
        data["engram_tensors"] = len(etensors)
        if not has:
            bad("the engram shard has no per_layer_token_embd.weight")
        t = next((t for t in etensors if t["name"] == "per_layer_token_embd.weight"), None)
        if t:
            out.append(f"  ok  per_layer_token_embd.weight {t['shape']} {t['type']}")
            data["engram_shape"] = t["shape"]

    data["merged_tensors"] = merged_any
    return (1 if data["problems"] else 0), out, data


# ---- self-test: build a minimal GGUF in memory and read it back ----------------------------------------------
def _kv_str(k: str, v: str) -> bytes:
    kb = k.encode()
    vb = v.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", F_STR) + struct.pack("<Q", len(vb)) + vb


def _kv_u32(k: str, v: int) -> bytes:
    kb = k.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", F_U32) + struct.pack("<I", v)


def _kv_arr_u32(k: str, v: list[int]) -> bytes:
    kb = k.encode()
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", F_ARR) + struct.pack("<I", F_U32) +
            struct.pack("<Q", len(v)) + b"".join(struct.pack("<I", x) for x in v))


def selftest() -> int:
    kv = (_kv_str("general.architecture", "qwen4exp") + _kv_u32("qwen4exp.block_count", 41) +
          _kv_u32("qwen4exp.nextn_predict_layers", 1) +
          _kv_arr_u32("qwen4exp.attention.compress_ratios", [0, 0, 0, 4] * 10 + [4]))
    tensors = [("blk.0.attn_qkv.weight", [2048, 8192], 12)]
    body = b""
    for name, shape, ttype in tensors:
        nb = name.encode()
        body += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        body += b"".join(struct.pack("<Q", d) for d in shape)
        body += struct.pack("<I", ttype) + struct.pack("<Q", 0)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 4) + kv
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.gguf"
        p.write_bytes(head + body)
        meta, ts = read_gguf(p)
        assert meta["general.architecture"] == "qwen4exp", meta
        assert meta["qwen4exp.block_count"] == 41
        assert meta["qwen4exp.nextn_predict_layers"] == 1
        assert len(meta["qwen4exp.attention.compress_ratios"]) == 41
        assert meta["qwen4exp.attention.compress_ratios"][-1] == 4
        assert trunk_of(meta) == 40
        assert ts[0]["name"] == "blk.0.attn_qkv.weight" and ts[0]["shape"] == [2048, 8192]
        assert ts[0]["type"] == "Q4_K"
    print("selftest ok: header, arrays, trunk arithmetic, tensor directory")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", type=Path)
    ap.add_argument("--engram", type=Path, default=None,
                    help="the separate engram shard (Unsloth's *-00002-of-00002.gguf, or engram/*.gguf_file)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.model is None:
        ap.error("a GGUF file is required (or --selftest)")
    if not a.model.is_file():
        print(f"no such file: {a.model}", file=sys.stderr)
        return 3
    code, lines, data = check(a.model, a.engram)
    if a.json:
        json.dump(data, sys.stdout, indent=2)
        print()
    else:
        print(f"Qwen4-35B-A3B pre-flight: {a.model}")
        print("\n".join(lines))
        print("RESULT:", "PASS" if code == 0 else "FAIL")
    return code


if __name__ == "__main__":
    sys.exit(main())
