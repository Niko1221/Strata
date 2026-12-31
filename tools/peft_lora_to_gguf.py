#!/usr/bin/env python3
"""Convert a PEFT LoRA adapter (adapter_model.safetensors + adapter_config.json) for Qwen4-35B-A3B into the
llama.cpp LoRA GGUF that `strata --lora` loads.

Handled targets (the ones the q4_lite engine adapts):
  self_attn.q_proj / k_proj / v_proj / o_proj   -> blk.<l>.attn_q / attn_k / attn_v / attn_output.weight
  linear_attn.in_proj_qkv / in_proj_z / out_proj -> blk.<l>.attn_qkv / attn_gate / ssm_out.weight
  mlp.shared_expert.gate_proj / up_proj / down_proj -> blk.<l>.ffn_gate_shexp / ffn_up_shexp / ffn_down_shexp.weight
  lm_head                                       -> output.weight

The GDN value heads are stored tiled in the GGUF (llama.cpp _reorder_v_heads): GGUF slot t = r*HK + k holds Hugging
Face head k*R + r.  The rows of in_proj_qkv's V block and of in_proj_z, and the input columns of out_proj, are
permuted the same way (q18 geometry: HK 16, HV 32, head width 128).

The full-attention (QSA) projections keep Hugging Face's row and column order in the GGUF (the converter does
not permute them), so A and B are copied as they are.  Any other target (the linear-attention projections, the
MoE experts, the embeddings, modules_to_save) is refused: running part of an adapter gives neither model.

Usage: peft_lora_to_gguf.py ADAPTER_DIR OUT.gguf
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine" / "third_party" / "strata-gguf-py"))
import gguf  # noqa: E402

_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": None}
_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.([qkvo])_proj\.lora_([AB])(?:\.weight)?$")
_KEY_GDN = re.compile(r"(?:^|\.)layers\.(\d+)\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.lora_([AB])(?:\.weight)?$")
_KEY_SH = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj\.lora_([AB])(?:\.weight)?$")
_GDN_GGUF = {"in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate", "out_proj": "ssm_out"}
HK, HV, DV = 16, 32, 128   # q4_lite GDN: key heads, value heads, value head width
_HEAD = re.compile(r"(?:^|\.)lm_head\.lora_([AB])(?:\.weight)?$")
_GGUF_PROJ = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output"}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt, shape, (lo, hi) = info["dtype"], info["shape"], info["data_offsets"]
        if dt not in _DTYPES:
            raise SystemExit(f"{name}: dtype {dt} (F32, F16 or BF16 only)")
        buf = raw[base + lo:base + hi]
        if dt == "BF16":
            a = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            a = np.frombuffer(buf, dtype=_DTYPES[dt]).astype(np.float32)
        out[name] = a.reshape(shape)
    return out


def vhead_tile(m: np.ndarray, by_rows: bool, row0: int = 0) -> np.ndarray:
    """Move value-head blocks (DV rows, or DV columns) from Hugging Face order to the GGUF tiled order."""
    R = HV // HK
    out = m.copy()
    for v in range(HV):
        t = (v % R) * HK + v // R
        if by_rows:
            out[row0 + t * DV:row0 + (t + 1) * DV] = m[row0 + v * DV:row0 + (v + 1) * DV]
        else:
            out[:, t * DV:(t + 1) * DV] = m[:, v * DV:(v + 1) * DV]
    return out


def convert(adapter_dir: Path, out_path: Path) -> None:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type", "LORA") != "LORA":
        raise SystemExit(f"peft_type {cfg.get('peft_type')}: only LORA")
    if cfg.get("modules_to_save"):
        raise SystemExit(f"modules_to_save {cfg['modules_to_save']}: full-weight modules are not a LoRA")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit("rank_pattern / alpha_pattern: per-module ranks are not supported")
    if cfg.get("use_dora"):
        raise SystemExit("use_dora: DoRA is not a plain LoRA")
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    # the engine scales B by alpha / rank; rsLoRA's alpha / sqrt(rank) is the same with alpha * sqrt(rank)
    alpha_eff = alpha * math.sqrt(r) if cfg.get("use_rslora") else alpha

    tensors = read_safetensors(adapter_dir / "adapter_model.safetensors")
    pairs: dict[str, dict[str, np.ndarray]] = {}
    for name, t in tensors.items():
        if m := _KEY.search(name):
            layer, proj, ab = m.groups()
            base = f"blk.{int(layer)}.{_GGUF_PROJ[proj]}.weight"
        elif m := _KEY_GDN.search(name):
            layer, proj, ab = m.groups()
            base = f"blk.{int(layer)}.{_GDN_GGUF[proj]}.weight"
            if proj == "in_proj_qkv" and ab == "B":
                if t.shape[0] != 2 * HK * DV + HV * DV:
                    raise SystemExit(f"{name}: {t.shape[0]} rows, expected {2 * HK * DV + HV * DV}")
                t = vhead_tile(t, True, 2 * HK * DV)
            elif proj == "in_proj_z" and ab == "B":
                t = vhead_tile(t, True)
            elif proj == "out_proj" and ab == "A":
                t = vhead_tile(t, False)
        elif m := _KEY_SH.search(name):
            layer, proj, ab = m.groups()
            base = f"blk.{int(layer)}.ffn_{proj}_shexp.weight"
        elif m := _HEAD.search(name):
            ab, base = m.group(1), "output.weight"
        else:
            raise SystemExit(f"{name}: not a target the engine adapts (self_attn q/k/v/o_proj, linear_attn qkv/z/out, shared_expert, lm_head)")
        if t.ndim != 2:
            raise SystemExit(f"{name}: shape {t.shape}, expected 2-D")
        pairs.setdefault(base, {})[ab] = t
    if not pairs:
        raise SystemExit("no LoRA tensors found")

    w = gguf.GGUFWriter(str(out_path), arch="qwen4exp")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", alpha_eff)
    for base in sorted(pairs, key=lambda b: (b != "output.weight", b)):
        p = pairs[base]
        if set(p) != {"A", "B"}:
            raise SystemExit(f"{base}: lacks lora_A or lora_B")
        a, b = p["A"], p["B"]   # PEFT: A [r, in], B [out, r] (row-major) == GGUF ne [in, r] / [r, out]
        if a.shape[0] != b.shape[1]:
            raise SystemExit(f"{base}: A {a.shape} and B {b.shape} disagree on the rank")
        w.add_tensor(base + ".lora_a", np.ascontiguousarray(a, dtype=np.float32))
        w.add_tensor(base + ".lora_b", np.ascontiguousarray(b, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{out_path}: {len(pairs)} projections, rank {r}, alpha {alpha_eff:g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
