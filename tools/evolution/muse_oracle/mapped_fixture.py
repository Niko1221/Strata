"""Write one small synthetic Muse MoE-4 GGUF. No input files or CUDA are used."""
import argparse
import math
from pathlib import Path
import random
import struct


def string(value):
    payload = value.encode("utf-8")
    return struct.pack("<Q", len(payload)) + payload


def build(output, large=False):
    n, layers, vocab = 256, 8, 36864 if large else 8192
    meta, desc = [], []
    rng = random.Random(0x12086)
    body = bytearray()

    def key(name, tag, raw):
        meta.append(string(name) + struct.pack("<I", tag) + raw)

    key("general.architecture", 8, string("muse-glimmer"))
    key("tokenizer.ggml.model", 8, string("none"))
    key("tokenizer.ggml.tokens", 9,
        struct.pack("<IQ", 8, vocab) + b"".join(string(f"x{t}") for t in range(vocab)))
    prefix = "muse-glimmer."
    for name, value in {
        "vocab_size": vocab, "context_length": 256, "block_count": layers,
        "embedding_length": n, "attention.head_count": 2, "attention.head_count_kv": 1,
        "attention.key_length": 128, "attention.value_length": 128, "attention.sliding_window": 4,
        "expert_count": 4, "expert_used_count": 4, "expert_feed_forward_length": n,
    }.items():
        key(prefix + name, 4, struct.pack("<I", value))
    for name, value in {
        "attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 500000.0,
        "final_logit_softcapping": 20.0, "logit_scale": 0.19611613,
    }.items():
        key(prefix + name, 6, struct.pack("<f", value))
    key(prefix + "attention.sliding_window_pattern", 9,
        struct.pack("<IQ", 7, layers) + bytes(i % 4 != 3 for i in range(layers)))

    def put(name, shape, scalar=None):
        # Dimensions are stored in GGUF order. All quantized rows here are
        # one or more 256-value superblocks, including the FIRST tensor.
        count = math.prod(shape)
        body.extend(bytes(-len(body) % 32))
        tag = 12 if scalar is None else 0
        desc.append(string(name + ".weight") +
                    struct.pack("<I" + "Q" * len(shape) + "IQ", len(shape), *shape, tag, len(body)))
        if scalar is not None:
            body.extend(struct.pack("<f", scalar) * count)
            return
        if shape[0] % 256:
            raise ValueError("unaligned fixture")
        # Eight scales/minima of 1, finite half coefficients, random nibbles.
        block = struct.pack("<ee", 0.005, 0.0375) + bytes([1] * 8 + [17] * 4)
        for _ in range(count // 256):
            body.extend(block)
            body.extend(rng.randbytes(128))

    put("token_embd", (n, vocab))
    put("output", (n, vocab))
    put("output_norm", (n,), 1.)
    for layer in range(layers):
        base = f"blk.{layer}."
        for proj in ("q", "gate", "output", "k", "v"):
            put(base + "attn_" + proj, (n, 128 if proj in ("k", "v") else n))
        for slot in ("attn_q_norm", "attn_k_norm"):
            put(base + slot, (128,), 1.)
        for slot in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            put(base + slot, (n,), 0.125 if slot.startswith("post_") else 1.)
        put(base + "ffn_gate_inp", (n, 4), 0.25)
        for proj in ("gate", "up", "down"):
            put(base + "ffn_" + proj + "_exps", (n, n, 4))

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(desc), len(meta)) + b"".join(meta + desc)
    with output.open("xb") as f:
        f.write(header)
        f.write(bytes(-len(header) % 32))
        f.write(body)
    print("fixture", output, "vocab", vocab, "Q4_K table bytes", vocab * 144,
          "matrix bytes", len(body), "without embedding", len(body) - vocab * 144)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new .gguf path")
    parser.add_argument("--cross-chunk", action="store_true", help="use a table larger than 4 MiB")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".gguf":
        parser.error("expected a new .gguf path")
    build(args.output, args.cross_chunk)
