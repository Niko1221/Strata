import struct as st
import numpy as np
from pathlib import Path


def enc(s):
    b = s.encode()
    return st.pack("<Q", len(b)) + b


import argparse

arg = argparse.ArgumentParser(
    description="Make matching synthetic Dense and mechanical MoE-4 GGUF files"
)
arg.add_argument("folder", type=Path)
arg.add_argument("--q4", action="store_true")
args = arg.parse_args()
args.folder.mkdir(parents=True, exist_ok=False)
n = 256 if args.q4 else 32
L = 8 if args.q4 else 52
rng = np.random.default_rng(53)
weights = {}


def add(key, *shape):
    x = rng.standard_normal(shape).astype("<f4") * 0.08
    if len(shape) == 1:
        x += 1
    if "post_" in key:
        x *= 0.14
    weights[key + ".weight"] = x


add("token_embd", n, n)
add("output", n, n)
add("output_norm", n)
for i in range(L):
    p = f"blk.{i}."
    for a in ("attn_q", "attn_output", "attn_gate"):
        add(p + a, n, n)
    for a in ("attn_v", "attn_k"):
        add(p + a, n // 2, n)
    for a in ("attn_q_norm", "attn_k_norm"):
        add(p + a, n // 2)
    for a in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
        add(p + a, n)
    for a in ("ffn_gate", "ffn_up"):
        add(p + a, 4 * n, n)
    add(p + "ffn_down", n, 4 * n)


# A Q4_K superblock has eight subblocks. All their scales and minima use
# code 1 so representable data can be generated without rounding an input.
def q4(x, factor):
    codes = (
        (x / (factor * np.float32(np.float16(0.005))) + 7.5)
        .round()
        .clip(0, 15)
        .astype(np.uint8)
    )
    codes = codes.reshape(-1, 4, 2, 32)
    packed = (codes[:, :, 0, :] | (codes[:, :, 1, :] << 4)).reshape(-1, 128)
    blocks = np.empty((len(packed), 144), dtype=np.uint8)
    blocks[:, :4] = np.frombuffer(
        st.pack("<ee", factor * 0.005, factor * 0.0375), np.uint8
    )
    blocks[:, 4:12] = 1
    blocks[:, 12:16] = 17
    blocks[:, 16:] = packed
    return blocks


if args.q4:
    import gguf

    for k, x in weights.items():
        if ".ffn_" in k and x.ndim == 2:
            weights[k] = gguf.dequantize(
                q4(x, 1), gguf.GGMLQuantizationType.Q4_K
            ).reshape(x.shape)
for variant in (["reference", "dense", "moe"] if args.q4 else ["dense", "moe"]):
    moe = variant == "moe"
    m = []

    def kv(k, t, x):
        m.append(enc(k) + st.pack("<I", t) + x)

    kv("general.architecture", 8, enc("muse-glimmer"))
    kv("tokenizer.ggml.model", 8, enc("none"))
    kv(
        "tokenizer.ggml.tokens",
        9,
        st.pack("<IQ", 8, n) + b"".join(enc("t" + str(i)) for i in range(n)),
    )
    p = "muse-glimmer."
    for k, v in {
        "vocab_size": n,
        "context_length": 256,
        "block_count": L,
        "embedding_length": n,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": n // 2,
        "attention.value_length": n // 2,
        "attention.sliding_window": 4,
        **(
            {"expert_count": 4, "expert_used_count": 4, "expert_feed_forward_length": n}
            if moe
            else {"feed_forward_length": 4 * n}
        ),
    }.items():
        kv(p + k, 4, st.pack("<I", v))
    for k, v in {
        "attention.layer_norm_rms_epsilon": 1.0e-5,
        "rope.freq_base": 500000.0,
        "final_logit_softcapping": 20.0,
        "logit_scale": 0.19611613,
    }.items():
        kv(p + k, 6, st.pack("<f", v))
    kv(
        p + "attention.sliding_window_pattern",
        9,
        st.pack("<IQ", 7, L) + bytes(i % 4 != 3 for i in range(L)),
    )
    tensors = dict(weights)
    if moe:
        for i in range(L):
            p = f"blk.{i}.ffn_"
            for k in ["gate", "up", "down"]:
                w = tensors.pop(p + k + ".weight")
                tensors[p + k + "_exps.weight"] = np.stack(
                    np.split(w * 4 if k == "down" else w, 4, axis=int(k == "down"))
                )
            tensors[p + "gate_inp.weight"] = np.full((4, n), 0.25, dtype="<f4")
    header = st.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(m)) + b"".join(m)
    raw = bytearray()
    for k, x in tensors.items():
        quant = (
            args.q4
            and variant != "reference"
            and ".ffn_" in k
            and x.ndim >= 2
            and "gate_inp" not in k
        )
        header += enc(k) + st.pack(
            "<I" + "Q" * x.ndim + "IQ",
            x.ndim,
            *reversed(x.shape),
            12 if quant else 0,
            len(raw),
        )
        raw += (q4(x, 4 if moe and "down" in k else 1) if quant else x).tobytes()
    (args.folder / (variant + ".gguf")).write_bytes(
        header + bytes(-len(header) % 32) + raw
    )
