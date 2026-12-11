#!/usr/bin/env python3
"""Read-only preflight for the published OMP-v3 MTP GGUF against Strata's packer contract.

Uses GGUF metadata and tensor names only; it does not dequantize tensor payloads or write files.
"""
from pathlib import Path
import sys
import gguf

DEFAULT = Path.home() / "omp-v3-binary-audit/artifacts/mtp/Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
if not path.is_file():
    raise SystemExit(f"GGUF not found: {path}")

reader = gguf.GGUFReader(str(path), "r")
meta = {name: field.contents() for name, field in reader.fields.items() if not name.startswith("GGUF.")}
tensors = {tensor.name: tuple(int(x) for x in tensor.shape) for tensor in reader.tensors}
prefix = "qwen4exp."
def scalar(key):
    value = meta.get(prefix + key)
    if hasattr(value, "item"):
        value = value.item()
    return value

arch = meta.get("general.architecture")
block_count = scalar("block_count")
n_mtp = scalar("nextn_predict_layers")
print(f"file={path}")
print(f"architecture={arch}")
print(f"block_count={block_count}")
print(f"nextn_predict_layers={n_mtp}")
for key in (
    "embedding_length", "expert_feed_forward_length", "expert_shared_feed_forward_length",
    "expert_count", "expert_used_count", "hyper_connection.count",
    "hyper_connection.low_rank", "attention.head_count", "attention.head_count_kv",
    "attention.key_length", "attention.layer_norm_rms_epsilon",
):
    print(f"{key}={scalar(key)}")

if arch != "qwen4exp":
    raise SystemExit("FAIL: general.architecture must be qwen4exp")
if not isinstance(block_count, (int, float)) or not isinstance(n_mtp, (int, float)) or n_mtp < 1:
    raise SystemExit("FAIL: invalid MTP block metadata")
trunk = int(block_count) - int(n_mtp)
block_prefix = f"blk.{trunk}."
print(f"derived_trunk_layer={trunk}")

required = [
    "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.eh_proj.weight",
    "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_q_norm.weight", "attn_k_norm.weight", "hc_ffn_norm.weight",
    "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
    "ffn_down_shexp.weight", "nextn.hc_head_norm.weight",
    "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
]
missing = [block_prefix + name for name in required if block_prefix + name not in tensors]
print(f"tensor_count={len(tensors)}")
print(f"trunk_block_tensor_count={sum(name.startswith(block_prefix) for name in tensors)}")
print(f"indexer_tensors={[name for name in tensors if name.startswith(block_prefix + 'indexer.') ]}")
if missing:
    print("missing_required_tensors:")
    for name in missing:
        print(f"  {name}")
    raise SystemExit("FAIL: GGUF is missing tensors required by Strata's packer")
if trunk != 40:
    raise SystemExit(f"FAIL: expected MTP block at blk.40, derived trunk is {trunk}")
print("PASS: metadata and required tensor-name preflight")
print("NOTE: this is structural only; it does not run the packer or validate numeric parity/runtime behavior")