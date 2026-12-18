"""Convert Hugging Face PEFT LoRA adapters (including MoE routed-expert LoRAs) to GGUF v3 LoRA.

Pure-Python (stdlib only, no torch or llama.cpp checkout required):
  - Reads `adapter_config.json` and `adapter_model.safetensors`.
  - Maps dense attention/MLP LoRAs (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`)
    and MoE routed-expert LoRAs (`mlp.experts.{e}.{gate,up,down}_proj` -> stacked 3D GGUF
    `blk.{l}.ffn_{gate,up,down}_exps.weight.lora_{a,b}`) into canonical GGUF v3 LoRA tensors.
  - Readable directly by Strata's 3-tier `strata-custom-moe` engine, `gguf_preflight.inspect_moe_lora`,
    and `llama-server --lora`.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any

GGUF_ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

_DENSE_MAP = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
}

_EXPERT_PROJ_MAP = {
    "gate_proj": "ffn_gate_exps.weight",
    "up_proj": "ffn_up_exps.weight",
    "down_proj": "ffn_down_exps.weight",
    "w1": "ffn_gate_exps.weight",
    "w3": "ffn_up_exps.weight",
    "w2": "ffn_down_exps.weight",
}

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.default)?\.weight\Z")
_EXPERT_RE = re.compile(r"(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(\w+)\Z")


def read_safetensors(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    """Minimal pure-Python safetensors reader returning `{name: (dtype, shape, raw_bytes)}`."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        out: dict[str, tuple[str, list[int], bytes]] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            f.seek(data_start + lo)
            out[name] = (str(meta["dtype"]), [int(d) for d in meta["shape"]], f.read(hi - lo))
        return out


def _to_f32_bytes(dtype: str, raw: bytes) -> bytes:
    d = dtype.upper()
    if d == "F32":
        return raw
    if d == "F16":
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return struct.pack(f"<{n}f", *vals)
    if d == "BF16":
        n = len(raw) // 2
        u16s = struct.unpack(f"<{n}H", raw)
        u32s = [u << 16 for u in u16s]
        return struct.pack(f"<{n}I", *u32s)
    raise ValueError(f"Unsupported safetensors dtype for LoRA conversion: {dtype}")


def _gguf_str(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _infer_arch(base_model: str | None) -> str:
    low = str(base_model or "").lower()
    if "qwen3" in low and ("moe" in low or "a3b" in low or "a22b" in low):
        return "qwen3moe"
    if "qwen2" in low and "moe" in low:
        return "qwen2moe"
    if "qwen" in low:
        return "qwen2"
    if "mixtral" in low:
        return "mixtral"
    if "deepseek" in low:
        return "deepseek2"
    if "gemma" in low:
        return "gemma2"
    return "llama"


def convert_peft_to_gguf(peft_dir: Path, out_path: Path, *, arch: str | None = None) -> dict[str, Any]:
    """Convert a PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`) to GGUF v3."""
    peft_dir = Path(peft_dir)
    cfg_file = peft_dir / "adapter_config.json"
    st_file = peft_dir / "adapter_model.safetensors"
    if not cfg_file.is_file() or not st_file.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {peft_dir}")

    acfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    alpha = float(acfg.get("lora_alpha") or acfg.get("r") or 16.0)
    arch_name = arch or _infer_arch(acfg.get("base_model_name_or_path"))
    raw_tensors = read_safetensors(st_file)

    # Collect dense LoRA tensors and group MoE routed-expert tensors by (layer, gguf_base, side)
    out_tensors: list[tuple[str, list[int], bytes]] = []
    expert_groups: dict[tuple[int, str, str], dict[int, tuple[list[int], bytes]]] = {}

    for name, (dtype, shape, raw) in sorted(raw_tensors.items()):
        m = _LAYER_RE.search(name)
        if not m or len(shape) != 2:
            continue
        layer = int(m.group(1))
        sub = m.group(2)
        side = m.group(3).lower()  # 'a' or 'b'
        f32_data = _to_f32_bytes(dtype, raw)
        # PyTorch stores [rows, cols]; GGUF ne[0]=cols, ne[1]=rows
        gguf_dims = [shape[1], shape[0]]

        if sub in _DENSE_MAP:
            gname = f"blk.{layer}.{_DENSE_MAP[sub]}.lora_{side}"
            out_tensors.append((gname, gguf_dims, f32_data))
            continue

        em = _EXPERT_RE.fullmatch(sub)
        if em and em.group(2) in _EXPERT_PROJ_MAP:
            exp_id = int(em.group(1))
            base_proj = _EXPERT_PROJ_MAP[em.group(2)]
            expert_groups.setdefault((layer, base_proj, side), {})[exp_id] = (gguf_dims, f32_data)

    # Stack per-expert LoRA slices into contiguous 3D GGUF tensors [ne0, ne1, n_experts]
    for (layer, base_proj, side), slices in sorted(expert_groups.items()):
        n_exp = max(slices.keys()) + 1
        sample_dims, sample_bytes = next(iter(slices.values()))
        zero_slice = b"\x00" * len(sample_bytes)
        stacked = bytearray()
        for e in range(n_exp):
            stacked += slices[e][1] if e in slices else zero_slice
        gname = f"blk.{layer}.{base_proj}.lora_{side}"
        out_tensors.append((gname, [sample_dims[0], sample_dims[1], n_exp], bytes(stacked)))

    if not out_tensors:
        raise ValueError(f"No recognized LoRA tensors found in {st_file}")

    meta: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, arch_name),
        ("general.type", 8, "adapter"),
        ("adapter.type", 8, "lora"),
        ("adapter.lora.alpha", 6, alpha),
        ("general.alignment", 4, GGUF_ALIGNMENT),
    ]

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(out_tensors), len(meta))
    for k, vtype, val in meta:
        buf += _gguf_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == 8:
            buf += _gguf_str(str(val))
        elif vtype == 4:
            buf += struct.pack("<I", int(val))
        elif vtype == 6:
            buf += struct.pack("<f", float(val))

    offset = 0
    for name, dims, payload in out_tensors:
        buf += _gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", GGML_TYPE_F32, offset)
        offset = ((offset + len(payload)) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT * GGUF_ALIGNMENT

    pad = ((len(buf) + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT * GGUF_ALIGNMENT) - len(buf)
    buf += b"\x00" * pad

    for _name, _dims, payload in out_tensors:
        buf += payload
        rem = len(payload) % GGUF_ALIGNMENT
        if rem:
            buf += b"\x00" * (GGUF_ALIGNMENT - rem)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return {
        "out_path": str(out_path),
        "architecture": arch_name,
        "alpha": alpha,
        "tensor_count": len(out_tensors),
        "expert_groups": len(expert_groups),
        "bytes": len(buf),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Hugging Face PEFT LoRA (dense or MoE) to GGUF v3 LoRA")
    ap.add_argument("--src", required=True, help="PEFT adapter directory containing adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", required=True, help="Destination .gguf LoRA file")
    ap.add_argument("--arch", default=None, help="Optional GGUF architecture override (e.g. qwen3moe, llama, mixtral)")
    ns = ap.parse_args(argv)
    res = convert_peft_to_gguf(Path(ns.src), Path(ns.out), arch=ns.arch)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
