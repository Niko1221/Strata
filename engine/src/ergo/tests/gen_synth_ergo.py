#!/usr/bin/env python3
"""Write a synthetic Amazon-FMR/Ergo checkpoint with the full 1.1T layer geometry and random weights.

The tensors have the real names, dtypes and shapes, so strata-ergo does the same disk reads, uploads and
kernel work per token as with the real checkpoint. The values are random, so the output text means nothing
and the router picks experts almost uniformly (the worst case for the expert caches).

--experts sets the number of routed experts per layer. 256 is the real model (about 626 GB on disk);
32 gives about 118 GiB and keeps the per-token work the same (still top-8 per layer).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

POOL_BYTES = 256 * 1024 * 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--layers-per-shard", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    H, V, HD, NH, NKV = 8192, 262144, 128, 64, 8
    Q, KV = NH * HD, NKV * HD
    QKV = Q + 2 * KV
    E, K = args.experts, 8
    I_d, I_m, SH = 32768, 4096, 8192
    L = args.layers

    cfg = {
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "model_flavor": "synthetic-random",
        "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
        "hidden_size": H, "num_hidden_layers": L, "num_dense_blocks": 1,
        "first_dense_intermediate_size": I_d, "moe_intermediate_size": I_m, "intermediate_size": I_m,
        "shared_intermediate_size": SH, "num_experts": E, "num_experts_per_tok": K,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "local_attention_window": 512, "global_attention_every_n_layers": 4,
        "max_position_embeddings": 1048576, "vocab_size": V,
        "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
        "moe_routed_scaling_factor": math.sqrt(8.0), "moe_expert_output_rms_norm": True,
        "moe_routing_method": "sigmoid_topk", "tie_word_embeddings": False, "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "mxfp4"},
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Random pools, tiled into the tensors at moving offsets.
    n16 = POOL_BYTES // 2
    f = (rng.standard_normal(n16, dtype=np.float32) * 0.02).view(np.uint32)
    pool_bf16 = ((f + np.uint32(0x7FFF) + ((f >> 16) & 1)) >> 16).astype(np.uint16).tobytes()
    pool_f32 = (rng.standard_normal(POOL_BYTES // 4, dtype=np.float32) * 0.05).tobytes()
    pool_one = (1.0 + rng.standard_normal(POOL_BYTES // 16, dtype=np.float32) * 0.05).astype(np.float32).tobytes()
    pool_u8 = rng.integers(0, 256, POOL_BYTES, dtype=np.uint8).tobytes()
    pool_sc = rng.integers(117, 122, POOL_BYTES // 16, dtype=np.uint8).tobytes()
    pools = {"bf16": pool_bf16, "f32": pool_f32, "one": pool_one, "u8": pool_u8, "sc": pool_sc}
    dtype_of = {"bf16": "BF16", "f32": "F32", "one": "F32", "u8": "U8", "sc": "U8"}
    esize = {"bf16": 2, "f32": 4, "one": 4, "u8": 1, "sc": 1}

    def layer_tensors(il: int):
        p = f"layers.{il}."
        t = [
            (p + "attention_norm.weight", "one", (H,)),
            (p + "attention.wqkv.weight", "bf16", (QKV, H)),
            (p + "attention.q_norm.weight", "one", (HD,)),
            (p + "attention.k_norm.weight", "one", (HD,)),
            (p + "attention.wo.weight", "bf16", (H, Q)),
            (p + "post_attention_norm.weight", "one", (H,)),
            (p + "post_attention_residual.scale", "f32", (H,)),
            (p + "ffn_norm.weight", "one", (H,)),
            (p + "post_ffn_norm.weight", "one", (H,)),
            (p + "post_ffn_residual.scale", "f32", (H,)),
        ]
        if il < 1:
            t += [(p + "feed_forward.up.weight", "bf16", (I_d, H)),
                  (p + "feed_forward.down.weight", "bf16", (H, I_d))]
        else:
            t += [
                (p + "feed_forward.gate_kernel", "bf16", (H, E)),
                (p + "feed_forward.router_bias", "f32", (E,)),
                (p + "feed_forward.shared_up_proj", "bf16", (H, SH)),
                (p + "feed_forward.shared_down_proj", "bf16", (SH, H)),
                (p + "feed_forward.shared_expert_output_norm.scale", "one", (H,)),
                (p + "feed_forward.expert_output_norm.scale", "one", (E, H)),
                (p + "feed_forward.up_proj", "u8", (E, I_m, H // 2)),
                (p + "feed_forward.up_proj_scale", "sc", (E, I_m, H // 32)),
                (p + "feed_forward.down_proj", "u8", (E, H, I_m // 2)),
                (p + "feed_forward.down_proj_scale", "sc", (E, H, I_m // 32)),
            ]
        return t

    shards = []
    n_shards = 1 + math.ceil(L / args.layers_per_shard)
    shards.append([("tok_embeddings.weight", "f32", (V, H)), ("norm.weight", "one", (H,)),
                   ("output.weight", "bf16", (V, H))])
    for s in range(n_shards - 1):
        ts = []
        for il in range(s * args.layers_per_shard, min(L, (s + 1) * args.layers_per_shard)):
            ts += layer_tensors(il)
        shards.append(ts)

    weight_map = {}
    total = 0
    t0 = time.time()
    cursor = 0
    for si, ts in enumerate(shards):
        name = f"model-{si + 1:05d}-of-{n_shards:05d}.safetensors"
        header, off = {}, 0
        for tname, kind, shape in ts:
            nbytes = int(np.prod(shape)) * esize[kind]
            header[tname] = {"dtype": dtype_of[kind], "shape": list(shape), "data_offsets": [off, off + nbytes]}
            off += nbytes
            weight_map[tname] = name
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - (8 + len(hb)) % 8) % 8)
        with open(out / name, "wb", buffering=0) as fh:
            fh.write(struct.pack("<Q", len(hb)))
            fh.write(hb)
            for tname, kind, shape in ts:
                pool = memoryview(pools[kind])
                es = esize[kind]
                left = int(np.prod(shape)) * es
                while left > 0:
                    start = (cursor * 4099 * 16) % (len(pool) // 2)
                    start -= start % 16
                    n = min(left, len(pool) - start)
                    fh.write(pool[start:start + n])
                    left -= n
                    cursor += 1
        total += off
        print(f"{name}: {off / 2**30:.1f} GiB  (total {total / 2**30:.1f} GiB, {time.time() - t0:.0f} s)", flush=True)

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}), encoding="utf-8")
    print(f"done: {total / 2**30:.1f} GiB in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
