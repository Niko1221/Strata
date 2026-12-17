#!/usr/bin/env python3
"""Pack an Nvidia SoloSpec checkpoint (issue #9903) into the engine's SSPK runtime file.

    python tools/solospec_pack.py --head head.safetensors --embedding model-embed.safetensors \
        [--adapter adapter_model.safetensors] [--config litetree-config.json] out.ss.pk

Inputs (the one-pass pair from huggingface.co/nvidia/..., see serving/sglang_qwen38_onepass/launch.py in
NVlabs/SoloSpec):
  --head        the checkpoint's head.safetensors (the LiteTree scorer; rank-256 one-pass head)
  --embedding   a safetensors file holding the base model's input embedding as "token_embd.weight" (or
                "model.embed_tokens.weight" / "embedding.weight"), [vocab, hidden], bf16 or f32 - the tables the
                scorer reads are pre-projected from it at pack time (the reference's _project_vocab), so the
                engine gathers rows instead of running a GEMM per round
  --adapter     optional: adapter_model.safetensors (the LoRA drafter).  Copied into the pack as
                lora.<layer>.<q|k|v|o>.A / .B sidecars for the canvas port; nothing reads them yet.
  --config      optional: the checkpoint's head_config.json / litetree config; its numbers are checked against
                the tensors and written into the pack's cfg lines.

Format (little endian), the DF2P container with a new magic: "SSPK", u32 version (1), u32 index_len, a text index
(padded with spaces so the data starts on a 4096 multiple), then the tensors, each 256-byte aligned at its offset.
Index lines: "cfg <key> <value>", "t <name> <dtype> <rows> <cols> <offset> <bytes>", "end".  dtypes: "f32" (small
head tensors and the unary table), "q8_0" (ggml Q8_0 blocks, 34 bytes per 32 values, the [vocab, rank] tables and
the wide matrices).  The engine reads this with strata::spec::SspkPack (src/spec/solospec.cpp).

The projection mirrors serving/sglang_qwen38_onepass/head.py exactly, including the bf16 round-trips of rms_bf16:
  e       = round_bf16(E[token])                       (E: [vocab, hidden])
  child   = e @ Wv.T                                   (Wv: [rank, hidden])
  parent  = layer_norm(e @ Wu.T, ln_u.weight, ln_u.bias, eps 1e-5)
  unary   = sum(e * w_tok, axis=-1)                    (w_tok: [1, hidden])
"""
import argparse
import json
import struct
import sys

import numpy as np


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors package), as in tools/dflash2_pack.py."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,))

    def get_float32(self, name):
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s" % (name, dtype))

    def names(self):
        return list(self.header.keys())


def round_bf16(x):
    """torch's float -> bfloat16 cast (round to nearest even), kept in f32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = u + (0x7FFF + lsb)
    return ((u >> 16) << 16).view(np.float32)


def quant_q8_0(w):
    """ggml's quantize_row_q8_0: d = amax / 127 (fp16), q = round(x / d), 34 bytes per 32 values."""
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    n = w.size
    blocks = (n + 31) // 32
    out = np.zeros(blocks * 34, dtype=np.uint8)
    for b in range(blocks):
        row = w[b * 32:(b + 1) * 32]
        d = np.abs(row).max() / 127.0 if row.size and np.abs(row).max() > 0 else 1.0
        d = np.float16(d)
        q = np.clip(np.rint(row.astype(np.float32) / (np.float32(d) if d != 0 else 1.0)), -128, 127).astype(np.int8)
        out[b * 34:b * 34 + 2] = np.frombuffer(d.tobytes(), dtype=np.uint8)
        out[b * 34 + 2:b * 34 + 34] = np.frombuffer(q.tobytes(), dtype=np.uint8) if row.size == 32 else np.zeros(32, dtype=np.uint8)[:32]
        if row.size != 32:
            out[b * 34 + 2:b * 34 + 2 + row.size] = np.frombuffer(q.tobytes(), dtype=np.uint8)
    return out


def layer_norm(x, gain, bias, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gain + bias


EMBED_NAMES = ("token_embd.weight", "model.embed_tokens.weight", "embedding.weight")


def find_embedding(st):
    for name in EMBED_NAMES:
        if name in st.header:
            return name
    raise ValueError("no input embedding in %s (looked for %s)" % (st.path, ", ".join(EMBED_NAMES)))


HEAD_MAP = {
    # the checkpoint's name -> (pack name, dtype, quantize)
    "T": ("T", "f32", False),
    "log_a": ("log_a", "f32", False),
    "bn": ("bn", "f32", False),
    "eq": ("eq", "f32", False),
    "g": ("g", "f32", False),
    "gh": ("gh", "f32", False),
    "M.weight": ("M", "f32", False),
    "Wh.weight": ("Wh", "q8_0", True),
    "Wm.weight": ("Wm", "q8_0", True),
    "w_tok.weight": ("w_tok", "f32", False),
    "cross.weight": ("cross", "f32", False),
    "ln_h.weight": ("ln_h", "f32", False),
    "ln_h.bias": ("ln_h_b", "f32", False),
    "mlp1.weight": ("mlp1_w", "q8_0", True),
    "mlp1.bias": ("mlp1_b", "f32", False),
    "mlp2.weight": ("mlp2_w", "q8_0", True),
    "mlp2.bias": ("mlp2_b", "f32", False),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, help="the checkpoint's head.safetensors")
    ap.add_argument("--embedding", required=True, help="a safetensors file with the base model's input embedding")
    ap.add_argument("--adapter", help="optional adapter_model.safetensors (copied as LoRA sidecars)")
    ap.add_argument("--config", help="optional head_config.json / litetree config.json (checked, then copied)")
    ap.add_argument("--f32-tables", action="store_true", help="keep the projected vocabulary tables in f32 (about 4x bigger)")
    ap.add_argument("out", help="the SSPK file to write (the engine takes it with --draft-model)")
    args = ap.parse_args()

    head = SafeTensors(args.head)
    emb_st = SafeTensors(args.embedding)
    emb = emb_st.get_float32(find_embedding(emb_st))
    vocab, hidden = emb.shape
    print("embedding: [%d, %d]" % (vocab, hidden))

    e = round_bf16(emb)
    print("projecting the vocabulary tables (child / parent / unary)...")
    wv = head.get_float32("Wv.weight")
    rank = wv.shape[0]
    if wv.shape[1] != hidden:
        raise ValueError("Wv is [%d, %d], the embedding is [%d, %d]" % (wv.shape[0], wv.shape[1], vocab, hidden))
    child = e @ wv.T
    wu = head.get_float32("Wu.weight")
    parent = layer_norm(e @ wu.T, head.get_float32("ln_u.weight").reshape(-1),
                        head.get_float32("ln_u.bias").reshape(-1))
    w_tok = head.get_float32("w_tok.weight").reshape(1, -1)
    unary = (e * w_tok).sum(-1)
    del e
    print("tables: child [%d, %d], parent [%d, %d], unary [%d]" % (child.shape[0], child.shape[1],
                                                                   parent.shape[0], parent.shape[1], unary.shape[0]))

    depth = head.get_float32("log_a").size
    k = int(head.get_float32("T").size // (depth * 21)) if "T" in head.header else 0
    cfg = {
        "hidden": hidden, "depth": int(depth), "k": k, "rank": int(rank),
        "hid": int(head.get_float32("mlp1.bias").size),
        "mh": int(head.get_float32("Wm.weight").shape[0]),
        "vocab": int(vocab), "gate_depth": 16,
        "none_floor": "1e-7", "rms_eps": "1e-6", "ln_eps": "1e-5",
    }
    if args.config:
        with open(args.config, "rb") as fh:
            given = json.loads(fh.read())
        for key in ("hidden", "depth", "K", "k", "rank", "hid", "m_h", "mh"):
            if key in given and isinstance(given[key], int):
                cfg[{"K": "k", "m_h": "mh"}.get(key, key)] = given[key]
        if "mask_token" in given:
            cfg["mask_token"] = int(given["mask_token"])
    if "mask_token" not in cfg:
        raise ValueError("the pack needs mask_token (the family's mask id, e.g. 248063 on Qwen3.8): pass it in --config")

    index = []
    blobs = []

    def add(name, dtype, shape, data):
        raw = quant_q8_0(data) if dtype == "q8_0" else np.ascontiguousarray(data, dtype=np.float32).tobytes()
        off = (sum(len(b) for b in blobs) + 255) // 256 * 256
        blobs.append(b"\x00" * (off - sum(len(b) for b in blobs)))
        blobs.append(raw)
        index.append("t %s %s %d %d %d %d" % (name, dtype, shape[0], shape[1], off, len(raw)))

    for src_name, (dst_name, dtype, quant) in HEAD_MAP.items():
        if src_name not in head.header:
            raise ValueError("the head is missing %s" % src_name)
        t = head.get_float32(src_name)
        shape = (t.size // t.shape[-1], t.shape[-1]) if t.ndim > 1 else (t.size, 1)
        if quant and not args.f32_tables:
            add(dst_name, "q8_0", shape, t.reshape(shape))
        else:
            add(dst_name, "f32", shape, t.reshape(shape))
    add("ss_child", "q8_0" if not args.f32_tables else "f32", child.shape, child)
    add("ss_parent", "q8_0" if not args.f32_tables else "f32", parent.shape, parent)
    add("ss_unary", "f32", (vocab, 1), unary.reshape(vocab, 1))

    if args.adapter:
        adapter = SafeTensors(args.adapter)
        n_lora = 0
        for name in sorted(adapter.names()):
            if ".lora_A.weight" not in name:
                continue
            base = name[: -len(".lora_A.weight")]
            proj = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o"}.get(base.split(".")[-1])
            if proj is None:
                continue
            layer = base.split("layers.")[-1].split(".")[0]
            b_name = base + ".lora_B.weight"
            if b_name not in adapter.header:
                continue
            a_t = adapter.get_float32(name)
            b_t = adapter.get_float32(b_name)
            add("lora.%s.%s.A" % (layer, proj), "f32", a_t.shape, a_t)
            add("lora.%s.%s.B" % (layer, proj), "f32", b_t.shape, b_t)
            n_lora += 1
        if n_lora:
            cfg["lora_rank"] = int(adapter.get_float32(sorted(adapter.names())[0] if False else
                                                       [n for n in adapter.names() if ".lora_A.weight" in n][0]).shape[0])
            cfg["lora_alpha"] = 256   # the released pairs ship alpha 256 (adapter_config.json's lora_alpha)
            print("lora sidecars: %d projections" % n_lora)

    for key, value in cfg.items():
        index.append("cfg %s %s" % (key, value))
    index.append("end")
    idx = ("\n".join(index) + "\n").encode("utf-8")
    idx_len = (len(idx) + 4095) // 4096 * 4096
    idx = idx + b" " * (idx_len - len(idx))

    with open(args.out, "wb") as fh:
        fh.write(b"SSPK")
        fh.write(struct.pack("<I", 1))
        fh.write(struct.pack("<I", idx_len))
        fh.write(idx)
        for b in blobs:
            fh.write(b)
    print("wrote %s (%.1f MiB, %d tensors)" % (args.out, (len(idx) + sum(len(b) for b in blobs)) / 1048576.0, len(index) - 1))


if __name__ == "__main__":
    main()
