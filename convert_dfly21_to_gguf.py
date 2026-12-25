import argparse
import json
import struct
from pathlib import Path
import numpy as np

TENSOR_TYPE_F32 = 0
TENSOR_TYPE_Q8_0 = 8
GGUF_T_UINT32 = 4
GGUF_T_FLOAT32 = 6
GGUF_T_BOOL = 7
GGUF_T_STRING = 8
GGUF_T_ARRAY = 9


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(k: str, v: int) -> bytes:
    return pack_str(k) + struct.pack("<II", GGUF_T_UINT32, v)


def kv_f32(k: str, v: float) -> bytes:
    return pack_str(k) + struct.pack("<If", GGUF_T_FLOAT32, v)


def kv_bool(k: str, v: bool) -> bytes:
    return pack_str(k) + struct.pack("<IB", GGUF_T_BOOL, 1 if v else 0)


def kv_str(k: str, v: str) -> bytes:
    return pack_str(k) + struct.pack("<I", GGUF_T_STRING) + pack_str(v)


def kv_u32_arr(k: str, vals: list[int]) -> bytes:
    return (
        pack_str(k)
        + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_UINT32, len(vals))
        + struct.pack(f"<{len(vals)}I", *vals)
    )


def kv_str_arr(k: str, vals: list[str]) -> bytes:
    return (
        pack_str(k)
        + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_STRING, len(vals))
        + b"".join(pack_str(v) for v in vals)
    )


def read_gguf_tokenizer_and_rope(path: Path):
    def rd_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_or_read(f, t, want):
        if t in (0, 1, 7):  # u8, i8, bool
            raw = f.read(1)
            return struct.unpack("<B", raw)[0] if want else None
        if t in (2, 3):  # u16, i16
            raw = f.read(2)
            return struct.unpack("<H", raw)[0] if want else None
        if t in (4, 5):  # u32, i32
            raw = f.read(4)
            return struct.unpack("<I", raw)[0] if want else None
        if t == 6:  # f32
            raw = f.read(4)
            return struct.unpack("<f", raw)[0] if want else None
        if t in (10, 11):  # u64, i64
            raw = f.read(8)
            return struct.unpack("<Q", raw)[0] if want else None
        if t == 12:  # f64
            raw = f.read(8)
            return struct.unpack("<d", raw)[0] if want else None
        if t == 8:  # string
            return rd_str(f) if want else f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        if t == 9:  # array
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in (0, 1, 7) and not want:
                f.seek(cnt, 1); return None
            if et in (2, 3) and not want:
                f.seek(cnt * 2, 1); return None
            if et in (4, 5, 6) and not want:
                f.seek(cnt * 4, 1); return None
            if et in (10, 11, 12) and not want:
                f.seek(cnt * 8, 1); return None
            return [skip_or_read(f, et, want) for _ in range(cnt)] if want else [skip_or_read(f, et, False) for _ in range(cnt)]
        raise ValueError(f"Unsupported GGUF metadata type {t}")

    out = {}
    want_keys = {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.mask_token_id",
        "hy_v4_flash.rope.freq_base",
        "hy_v4_flash.rope.freq_base_swa",
        "hy_v4_flash.attention.layer_norm_rms_epsilon",
        "hy_v4_flash.attention.indexer.top_k",
        "hy_v4_flash.context_length",
    }
    with path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k = rd_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            v = skip_or_read(f, t, k in want_keys)
            if k in want_keys:
                out[k] = v
    return out


def bf16_to_f32(raw_bytes: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quantize_q8_0(x: np.ndarray) -> bytes:
    x = np.ascontiguousarray(x, dtype=np.float32)
    assert x.size % 32 == 0, f"Size {x.size} not divisible by 32"
    xb = x.reshape(-1, 32)
    amax = np.max(np.abs(xb), axis=1, keepdims=True)
    d = amax / 127.0
    inv = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(xb * inv), -127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16)
    out = np.empty((xb.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def main():
    ap = argparse.ArgumentParser(description="Convert Hy4.1-flash DFly2.1 safetensors shard to GGUF v3 (Q8_0).")
    ap.add_argument("--safetensors", type=Path, required=True, help="Path to DFly2.1 model-*.safetensors")
    ap.add_argument("--target-gguf", type=Path, required=True, help="Path to target Hy4.1-flash shard 00001 GGUF")
    ap.add_argument("--output", type=Path, required=True, help="Output path for dfly21-q8_0.gguf")
    ap.add_argument("--mask-id", type=int, default=120009, help="dfly_mask_token_id (default: 120009)")
    args = ap.parse_args()

    meta = read_gguf_tokenizer_and_rope(args.target_gguf)
    tokens = meta["tokenizer.ggml.tokens"]
    mask_id = args.mask_id
    rope_base = float(meta.get("hy_v4_flash.rope.freq_base", 1000000.0))
    eps = float(meta.get("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-6))
    top_k = int(meta.get("hy_v4_flash.attention.indexer.top_k", 2048))
    ctx_len = int(meta.get("hy_v4_flash.context_length", 1048576))
    print(f"Loaded target meta: vocab={len(tokens)} mask_id={mask_id} rope_base={rope_base} eps={eps} top_k={top_k}")

    with args.safetensors.open("rb") as sf:
        hdr_len = struct.unpack("<Q", sf.read(8))[0]
        hdr = json.loads(sf.read(hdr_len))
        data_base = 8 + hdr_len

        def load_t(name: str) -> np.ndarray:
            info = hdr[name]
            assert info["dtype"] == "BF16", f"{name} dtype={info['dtype']}"
            off0, off1 = info["data_offsets"]
            sf.seek(data_base + off0)
            return bf16_to_f32(sf.read(off1 - off0), info["shape"])

        tensors = []  # (name, gguf_shape, ggml_type, payload_bytes)

        def add_f32(name: str, arr: np.ndarray, gguf_shape: list[int] | None = None):
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            sh = gguf_shape if gguf_shape is not None else list(reversed(arr.shape))
            tensors.append((name, sh, TENSOR_TYPE_F32, arr.tobytes()))

        def add_q8(name: str, arr: np.ndarray, gguf_shape: list[int] | None = None):
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            sh = gguf_shape if gguf_shape is not None else list(reversed(arr.shape))
            tensors.append((name, sh, TENSOR_TYPE_Q8_0, quantize_q8_0(arr)))

        for i in range(5):
            p = f"model.dfly_layers.{i}."
            b = f"blk.{i}."
            add_f32(b + "attn_norm.weight", load_t(p + "input_layernorm.weight"))
            add_q8(b + "attn_q_a.weight", load_t(p + "self_attn.q_a_proj.weight"))
            add_f32(b + "attn_q_a_norm.weight", load_t(p + "self_attn.q_a_layernorm.weight"))
            add_q8(b + "attn_q_b.weight", load_t(p + "self_attn.q_b_proj.weight"))
            add_q8(b + "attn_kv_a_mqa.weight", load_t(p + "self_attn.kv_a_proj_with_mqa.weight"))
            add_f32(b + "attn_kv_a_norm.weight", load_t(p + "self_attn.kv_a_layernorm.weight"))

            # Split kv_b_proj [14336, 512] -> [32, 192+256, 512]
            kv_b = load_t(p + "self_attn.kv_b_proj.weight").reshape(32, 192 + 256, 512)
            k_b = np.transpose(kv_b[:, :192, :], (0, 2, 1))  # row-major [32, 512, 192] -> GGUF [192, 512, 32]
            v_b = kv_b[:, 192:, :]                           # row-major [32, 256, 512] -> GGUF [512, 256, 32]
            add_q8(b + "attn_k_b.weight", k_b, [192, 512, 32])
            add_q8(b + "attn_v_b.weight", v_b, [512, 256, 32])

            add_f32(b + "attn_sinks.weight", load_t(p + "self_attn.learnable_sink_param"))
            add_q8(b + "attn_gate.weight", load_t(p + "self_attn.linear_gate.weight"))
            add_q8(b + "attn_output.weight", load_t(p + "self_attn.o_proj.weight"))
            add_f32(b + "post_attention_norm.weight", load_t(p + "self_attn.post_proj_norm.weight"))
            add_f32(b + "ffn_norm.weight", load_t(p + "post_attention_layernorm.weight"))
            add_q8(b + "ffn_gate.weight", load_t(p + "mlp.gate_proj.weight"))
            add_q8(b + "ffn_up.weight", load_t(p + "mlp.up_proj.weight"))
            add_q8(b + "ffn_down.weight", load_t(p + "mlp.down_proj.weight"))
            print(f"Converted layer {i}")

        # Globals (DFly2.1 schema v2)
        g = "model.dfly_layers."
        add_f32("output_norm.weight", load_t(g + "final_norm.weight"))
        add_f32("dfly_fusion_enorm.weight", load_t(g + "mtp_fusion.enorm.weight"))
        add_f32("dfly_fusion_hnorm.weight", load_t(g + "mtp_fusion.hnorm.weight"))
        add_q8("dfly_fusion_eh.weight", load_t(g + "mtp_fusion.eh_proj.weight"))
        add_f32("dfly_fusion_gate.weight", load_t(g + "mtp_fusion.gate"))
        add_f32("dfly_fusion_gate1.weight", load_t(g + "mtp_fusion.gate1"))
        add_f32("dfly_fusion_gate2.weight", load_t(g + "mtp_fusion.gate2"))

        add_f32("dfly_correction_hnorm.weight", load_t(g + "logit_correction.hidden_norm.weight"))
        add_f32("dfly_correction_enorm.weight", load_t(g + "logit_correction.embed_norm.weight"))
        add_q8("dfly_correction_gate.weight", load_t(g + "logit_correction.gate_proj.weight"))
        add_q8("dfly_correction_up.weight", load_t(g + "logit_correction.up_proj.weight"))
        add_q8("dfly_correction_down.weight", load_t(g + "logit_correction.down_proj.weight"))
        add_q8("dfly_correction_out.weight", load_t(g + "logit_correction.out_proj.weight"))
        add_f32("dfly_correction_slot_scale.weight", load_t(g + "logit_correction.slot_scale"))

        add_f32("dfly_confidence.weight", load_t(g + "confidence_head.proj.weight").reshape(3200), [3200])
        add_f32("dfly_confidence.bias", load_t(g + "confidence_head.proj.bias").reshape(1), [1])

    A = "hy_v4_next_dfly."
    kvs = [
        kv_str("general.architecture", "hy_v4_next_dfly"),
        kv_u32(A + "schema_version", 2),
        kv_u32(A + "block_size", 8),
        kv_bool(A + "attention.causal", True),
        kv_u32(A + "block_count", 5),
        kv_u32(A + "context_length", ctx_len),
        kv_u32(A + "embedding_length", 3072),
        kv_u32(A + "feed_forward_length", 9216),
        kv_u32(A + "attention.head_count", 32),
        kv_u32(A + "attention.head_count_kv", 1),
        kv_u32(A + "attention.q_lora_rank", 1024),
        kv_u32(A + "attention.kv_lora_rank", 512),
        kv_u32(A + "attention.key_length", 576),
        kv_u32(A + "attention.value_length", 512),
        kv_u32(A + "attention.key_length_mla", 256),
        kv_u32(A + "attention.value_length_mla", 256),
        kv_u32(A + "rope.dimension_count", 64),
        kv_f32(A + "rope.freq_base", rope_base),
        kv_f32(A + "attention.layer_norm_rms_epsilon", eps),
        kv_u32_arr(A + "target_kv_layers", [25, 29, 33, 37, 41]),
        kv_u32_arr(A + "target_index_layers", [25, 29, 33, 37, 41]),
        kv_u32(A + "target_index_top_k", top_k),
        kv_u32(A + "hidden_correction_length", 3072),
        kv_bool(A + "has_confidence_head", True),
        kv_str(A + "mtp_fusion", "fuse012"),
        kv_str(A + "rope_layout", "norm_adjacent"),
        kv_bool(A + "attn_post_proj_norm", True),
        kv_bool(A + "sample_from_anchor", True),
        kv_bool(A + "confidence_head_with_lc", True),
        kv_bool(A + "enable_logit_correction", True),
        kv_u32(A + "logit_correction_rank", 128),
        kv_u32(A + "logit_correction_intermediate_size", 3072),
        kv_u32(A + "logit_correction_num_slots", 7),
        kv_bool(A + "enable_hidden_correction", False),
        kv_bool(A + "use_mtp_fuse012", True),
        kv_u32("tokenizer.ggml.mask_token_id", mask_id),
        kv_str_arr("tokenizer.ggml.tokens", tokens),
    ]

    align = 32
    offset = 0
    infos = []
    for name, sh, ttype, payload in tensors:
        pad = (align - (offset % align)) % align
        offset += pad
        infos.append((name, sh, ttype, offset, pad, payload))
        offset += len(payload)

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(infos), len(kvs)))
        for b in kvs:
            out.write(b)
        for name, sh, ttype, off, _, _ in infos:
            out.write(pack_str(name))
            out.write(struct.pack("<I", len(sh)))
            for d in sh:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", ttype, off))
        cur = out.tell()
        out.write(b"\x00" * ((align - (cur % align)) % align))
        for _, _, _, _, pad, payload in infos:
            if pad:
                out.write(b"\x00" * pad)
            out.write(payload)

    print(f"Wrote {len(infos)} tensors to {out_path} ({out_path.stat().st_size / (1024**2):.1f} MiB)")


if __name__ == "__main__":
    main()
