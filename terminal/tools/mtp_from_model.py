#!/usr/bin/env python3
"""Build a Strata MTP runtime from the in-file MTP block of a Qwen4 GGUF.

`tools/mtp_rt.py` expects a runtime written from a `mtp_pack.py` GGUF, whose source is `mtp_fetch.py`'s HF
directory.  Qwen4's head is not in those repositories - it is `blk.40` inside the model file - so this maps the
GGUF tensors straight to the runtime names `mtp.cpp` looks up and writes the same four files.

    python mtp_from_model.py <model shard 1> <out dir>
"""
from __future__ import annotations

import mmap
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_reader as G  # noqa: E402
import iq_pack as P  # noqa: E402
import mtp_pack as MP  # noqa: E402

NE, H, FF = 256, 2048, 512
MTP_LAYER = 40


def bf16(f32: np.ndarray) -> bytes:
    u = f32.astype(np.float32).view(np.uint32)
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")   # round to nearest even
    return rounded.tobytes()


def main() -> int:
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    g = G.GGUFFile(src)
    with open(src, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        tens = {t.name: t for t in g.tensors}

        def load(name: str) -> np.ndarray:
            t = tens["blk.%d.%s" % (MTP_LAYER, name)]
            n = t.expected_bytes()
            raw = np.frombuffer(mm[g.data_start + t.offset: g.data_start + t.offset + n], dtype=np.uint8)
            v = P.dequantize(raw, t.type_name).astype(np.float32)
            return v.reshape([int(x) for x in reversed(t.shape)])   # [out rows][in cols], ne0 contiguous

        dense, lines, off = [], [], 0
        with open(os.path.join(out, "dense.bin"), "wb") as fo:
            def put(name: str, arr: np.ndarray, kind: str):
                nonlocal off
                if kind == "q8_0":
                    raw, rows, cols = MP.q8_0(np.ascontiguousarray(arr)), arr.shape[0], arr.shape[1]
                elif kind == "bf16":
                    if arr.ndim == 1:
                        raw, rows, cols = bf16(arr), 1, arr.size
                    else:
                        raw, rows, cols = bf16(arr), arr.shape[0], arr.shape[1]
                else:                       # f32, a 1-D norm
                    raw, rows, cols = arr.astype("<f4").tobytes(), 1, arr.size
                pad = (-off) % 256
                fo.write(b"\0" * pad)
                off += pad
                fo.write(raw)
                lines.append("%s %s %d %d %d %d" % (name, kind, rows, cols, off, len(raw)))
                off += len(raw)

            eh = load("nextn.eh_proj.weight")            # [2048 rows, 4096]: [fc_embedding | fc_hidden] on the input axis
            put("fc_embedding.weight", eh[:, :H], "q8_0")
            put("fc_hidden.weight", eh[:, H:], "q8_0")
            put("pre_fc_norm_embedding.weight", load("nextn.enorm.weight"), "f32")
            put("pre_fc_norm_hidden.weight", load("nextn.hnorm.weight"), "f32")
            put("hyper_connection_mixer.hc_norm.weight", load("nextn.hc_head_norm.weight"), "f32")
            put("hyper_connection_mixer.input_mix_weight_down.weight", load("nextn.hc_head_down.weight"), "bf16")
            put("hyper_connection_mixer.input_mix_weight_up.weight", load("nextn.hc_head_up.weight"), "bf16")

            put("self_attn.q_proj.weight", load("attn_q.weight"), "q8_0")
            put("self_attn.k_proj.weight", load("attn_k.weight"), "q8_0")
            put("self_attn.v_proj.weight", load("attn_v.weight"), "q8_0")
            put("self_attn.o_proj.weight", load("attn_output.weight"), "q8_0")
            put("self_attn.q_norm.weight", load("attn_q_norm.weight"), "f32")
            put("self_attn.k_norm.weight", load("attn_k_norm.weight"), "f32")

            put("mlp.gate.weight", load("ffn_gate_inp.weight"), "bf16")
            put("mlp.shared_expert_gate.weight", load("ffn_gate_inp_shexp.weight"), "bf16")
            put("mlp.shared_expert.gate_proj.weight", load("ffn_gate_shexp.weight"), "q8_0")
            put("mlp.shared_expert.up_proj.weight", load("ffn_up_shexp.weight"), "q8_0")
            put("mlp.shared_expert.down_proj.weight", load("ffn_down_shexp.weight"), "q8_0")

            for pre, src_pre in (("attn", "attn"), ("mlp", "ffn")):
                put("%s_hyper_connection.hc_norm.weight" % pre,
                    load("hc_%s_norm.weight" % src_pre), "f32")
                put("%s_hyper_connection.input_mix_weight_up.weight" % pre,
                    load("hc_%s_up.weight" % src_pre), "bf16")
                d = load("hc_%s_down_inject.weight" % src_pre)      # [260 rows, 8192]: [down | inject] on the row axis
                put("%s_hyper_connection.input_mix_weight_down.weight" % pre, d[:256], "bf16")
                put("%s_hyper_connection.block_inject_weight.weight" % pre, d[256:], "bf16")

        # ---- the 256 routed experts, native Q2_0 (same layout and quantizer as tools/mtp_pack.py)
        gu = load("ffn_gate_exps.weight")     # [NE, FF, H]
        up = load("ffn_up_exps.weight")
        dn = load("ffn_down_exps.weight")     # [NE, H, FF]
        blob = 2 * FF * (H // 64 * 18) + H * (FF // 64 * 18)
        with open(os.path.join(out, "experts.bin"), "wb") as f:
            for e in range(NE):
                f.write(MP.q2_0(np.ascontiguousarray(gu[e])))
                f.write(MP.q2_0(np.ascontiguousarray(up[e])))
                f.write(MP.q2_0(np.ascontiguousarray(dn[e])))
        with open(os.path.join(out, "experts.txt"), "w") as f:
            f.write("format native\ngu_type 42\nd_type 42\nn_expert %d\nn_embd %d\nn_ff %d\nblob_bytes %d\n"
                    % (NE, H, FF, blob))

    with open(os.path.join(out, "dense.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("mtp runtime: %d dense tensors, %.1f MiB dense, %.1f MiB experts -> %s"
          % (len(lines), off / 2**20, NE * blob / 2**20, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())



