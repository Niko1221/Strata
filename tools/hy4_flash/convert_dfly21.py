#!/usr/bin/env python3
"""Cleanroom converter: tencent/Hy4.1-flash DFly2.1 safetensors -> GGUF v3 (Q8_0 & optional BF16).

Reads the single 1.704 GB DFly2.1 shard (`model-00132-of-00132.safetensors`) plus `config.json`
and optional `tokenizer.json`, splits each layer's MLA `kv_b_proj` into `(attn_k_b, attn_v_b)`,
quantizes 2D/3D weight matrices to GGUF Q8_0 (or preserves BF16 with `--dtype bf16`), keeps all
norms/biases/sinks/gates/scales/confidence head in F32, writes a verified GGUF v3 file, and
validates every tensor's shape, byte offset, and Q8_0 reconstruction fidelity.

Schema v2 (`general.architecture = "hy_v4_next_dfly"`, `hy_v4_next_dfly.schema_version = 2`):
  - dfly_version = "2.1", block_size = 8 (kMaxK = 7)
  - mtp_fusion = "fuse012" (eh_proj, enorm, hnorm, gate, gate1, gate2)
  - rank-128 logit_correction (7 slots: hidden_norm, embed_norm, gate_proj, up_proj,
    down_proj [3072,128], out_proj [128,120832], slot_scale [7])
  - confidence_head_with_lc = True (weight [3200], bias [1])
  - mask_token_id = 120009
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from gguf_reader import GGUFFile  # noqa: E402

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF metadata value type IDs
META_U32 = 4
META_I32 = 5
META_F32 = 6
META_BOOL = 7
META_STRING = 8
META_ARRAY = 9

# GGUF tensor storage type IDs
TYPE_F32 = 0
TYPE_Q8_0 = 8
TYPE_BF16 = 30

# GGUF general.file_type values
FTYPE_Q8_0 = 7
FTYPE_BF16 = 32


class CleanGGUFWriter:
    """Minimal, self-contained GGUF v3 writer with 32-byte payload alignment."""

    def __init__(self, alignment: int = GGUF_ALIGNMENT) -> None:
        self.alignment = alignment
        self.kv: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_u32(self, key: str, val: int) -> None:
        self.kv.append((key, META_U32, int(val)))

    def add_i32(self, key: str, val: int) -> None:
        self.kv.append((key, META_I32, int(val)))

    def add_f32(self, key: str, val: float) -> None:
        self.kv.append((key, META_F32, float(val)))

    def add_bool(self, key: str, val: bool) -> None:
        self.kv.append((key, META_BOOL, bool(val)))

    def add_str(self, key: str, val: str) -> None:
        self.kv.append((key, META_STRING, str(val)))

    def add_array(self, key: str, elem_type: int, vals: list[Any]) -> None:
        self.kv.append((key, META_ARRAY, (elem_type, vals)))

    def add_tensor(self, name: str, gguf_shape: list[int], type_id: int, raw: bytes) -> None:
        self.tensors.append((name, [int(d) for d in gguf_shape], int(type_id), raw))

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_scalar(self, vtype: int, val: Any) -> bytes:
        if vtype == META_U32:
            return struct.pack("<I", val)
        if vtype == META_I32:
            return struct.pack("<i", val)
        if vtype == META_F32:
            return struct.pack("<f", val)
        if vtype == META_BOOL:
            return struct.pack("<?", bool(val))
        if vtype == META_STRING:
            return self._pack_str(val)
        raise ValueError(f"unsupported scalar metadata type {vtype}")

    def _pack_kv(self) -> bytes:
        parts: list[bytes] = []
        for key, vtype, val in self.kv:
            parts.append(self._pack_str(key))
            parts.append(struct.pack("<I", vtype))
            if vtype == META_ARRAY:
                elem_type, vals = val
                parts.append(struct.pack("<IQ", elem_type, len(vals)))
                if elem_type == META_STRING:
                    parts.extend(self._pack_str(v) for v in vals)
                elif elem_type == META_U32:
                    parts.append(struct.pack(f"<{len(vals)}I", *vals))
                elif elem_type == META_I32:
                    parts.append(struct.pack(f"<{len(vals)}i", *vals))
                elif elem_type == META_F32:
                    parts.append(struct.pack(f"<{len(vals)}f", *vals))
                else:
                    raise ValueError(f"unsupported array elem type {elem_type}")
            else:
                parts.append(self._pack_scalar(vtype, val))
        return b"".join(parts)

    def write(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")

        header = bytearray()
        header.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kv)))
        header.extend(self._pack_kv())

        offset = 0
        for name, gguf_shape, type_id, raw in self.tensors:
            header.extend(self._pack_str(name))
            header.extend(struct.pack("<I", len(gguf_shape)))
            header.extend(struct.pack(f"<{len(gguf_shape)}Q", *gguf_shape))
            header.extend(struct.pack("<IQ", type_id, offset))
            offset += len(raw)
            offset += (-offset) % self.alignment

        pad_hdr = (-len(header)) % self.alignment
        if pad_hdr:
            header.extend(b"\x00" * pad_hdr)

        digest = hashlib.sha256()
        with tmp.open("wb") as fh:
            fh.write(header)
            digest.update(header)
            for _, _, _, raw in self.tensors:
                fh.write(raw)
                digest.update(raw)
                pad = (-len(raw)) % self.alignment
                if pad:
                    z = b"\x00" * pad
                    fh.write(z)
                    digest.update(z)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
        return digest.hexdigest()


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> little-endian bfloat16 bytes."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    u32 = a.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + (0x7FFF + lsb)
    return (rounded >> 16).astype("<u2").tobytes()


def quantize_q8_0(arr: np.ndarray) -> tuple[bytes, dict[str, float]]:
    """Quantize a contiguous float32 array (last dim multiple of 32) to GGUF Q8_0 blocks.

    Block layout (34 bytes per 32 weights):
      - 2 bytes: IEEE-754 float16 scale `d = max(|x|) / 127.0`
      - 32 bytes: signed int8 quantized values `clip(round(x / float(d)), -127, 127)`
    Returns (raw_bytes, quality_metrics).
    """
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("non-finite values encountered before Q8_0 quantization")
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"last dim {a.shape[-1]} is not divisible by 32 for Q8_0")

    blocks = a.reshape(-1, 32)
    n_blocks = blocks.shape[0]
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / 127.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)

    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv_d[:, None]), -127.0, 127.0).astype(np.int8)

    # Pack [n_blocks, 34] bytes
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = q.view(np.uint8)

    # Reconstruct for quality audit
    recon = q.astype(np.float32) * d_f32[:, None]
    diff = blocks - recon
    max_abs_err = float(np.max(np.abs(diff)))
    rmse = float(math.sqrt(float(np.mean(diff.astype(np.float64) ** 2))))
    dot = float(np.sum(blocks.astype(np.float64) * recon.astype(np.float64)))
    n_orig = float(np.linalg.norm(blocks.astype(np.float64)))
    n_rec = float(np.linalg.norm(recon.astype(np.float64)))
    cos_sim = dot / (n_orig * n_rec) if (n_orig > 0.0 and n_rec > 0.0) else 1.0
    return out.tobytes(), {"max_abs_err": max_abs_err, "rmse": rmse, "cos_sim": cos_sim}


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def load_st_tensor_f32(fh, data_base: int, meta: dict[str, Any]) -> np.ndarray:
    start, end = meta["data_offsets"]
    fh.seek(data_base + start)
    raw = fh.read(end - start)
    dtype = meta["dtype"]
    shape = tuple(int(d) for d in meta["shape"])
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    raise ValueError(f"unsupported safetensors dtype {dtype}")


def load_vocab_tokens(tokenizer_json: Path | None, vocab_size: int) -> list[str]:
    if tokenizer_json is None or not tokenizer_json.is_file():
        return [f"<tok_{i}>" for i in range(vocab_size)]
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data.get("model", {}).get("vocab", {})
    tokens = [""] * vocab_size
    for tok, idx in vocab.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = tok
    for item in data.get("added_tokens", []):
        idx = int(item["id"])
        if 0 <= idx < vocab_size:
            tokens[idx] = str(item["content"])
    return tokens


def convert_dfly21(
    safetensors_path: Path,
    config_path: Path,
    out_path: Path,
    dtype: str = "q8_0",
    tokenizer_json: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    tc = cfg["text_config"]

    n_layers = int(cfg["dfly_num_hidden_layers"])
    block_size = int(cfg["dfly_block_size"])
    n_embd = int(tc["hidden_size"])
    n_ff = int(cfg["dfly_intermediate_size"])
    n_head = int(tc["num_attention_heads"])
    q_lora = int(tc["q_lora_rank"])
    kv_lora = int(tc["kv_lora_rank"])
    qk_nope = int(tc["qk_nope_head_dim"])
    qk_rope = int(tc["qk_rope_head_dim"])
    qk_head = int(tc["qk_head_dim"])
    v_head = int(tc["v_head_dim"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = int(tc["max_position_embeddings"])
    mask_id = int(cfg["dfly_mask_token_id"])
    target_kv_layers = [int(x) for x in cfg["dfly_target_kv_layers"]]
    target_ix_layers = [int(x) for x in cfg["dfly_target_index_layer"]]
    target_top_k = int(cfg["dfly_target_index_topk"])
    rms_eps = float(cfg.get("dfly_rms_norm_eps", tc["rms_norm_eps"]))
    rope_base = float(tc["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"])
    mrope_sections = [int(x) for x in tc["rope_parameters"]["deepseek_sparse_attention"]["mrope_section"]]
    mtp_fusion = str(cfg["dfly_mtp_fusion"])
    lc_rank = int(cfg["dfly_logit_correction_rank"])
    lc_inter = int(cfg["dfly_logit_correction_intermediate_size"])
    lc_slots = int(cfg["dfly_logit_correction_num_slots"])
    conf_with_lc = bool(cfg.get("dfly_confidence_head_with_lc", True))

    assert n_layers == 5, f"expected 5 DFly2.1 layers, got {n_layers}"
    assert block_size == 8, f"expected dfly_block_size=8, got {block_size}"
    assert mtp_fusion == "fuse012", f"expected dfly_mtp_fusion='fuse012', got {mtp_fusion!r}"
    assert lc_rank == 128 and lc_slots == 7, f"unexpected logit_correction config: rank={lc_rank}, slots={lc_slots}"
    assert qk_nope + qk_rope == qk_head

    data_base, hdr = read_safetensors_header(safetensors_path)
    st_keys = sorted(k for k in hdr if k != "__metadata__")
    if len(st_keys) != 91:
        raise ValueError(f"expected 91 DFly2.1 tensors in {safetensors_path.name}, found {len(st_keys)}")

    writer = CleanGGUFWriter(GGUF_ALIGNMENT)
    A = "hy_v4_next_dfly."
    writer.add_str("general.architecture", "hy_v4_next_dfly")
    writer.add_str("general.type", "model")
    writer.add_str("general.name", "Hy4.1-flash-DFly2.1")
    writer.add_str("general.size_label", "850M")
    writer.add_u32(A + "schema_version", 2)
    writer.add_str(A + "dfly_version", "2.1")
    writer.add_u32(A + "block_size", block_size)
    writer.add_u32(A + "max_draft_tokens", block_size - 1)
    writer.add_bool(A + "attention.causal", bool(cfg.get("dfly_attn_causal", True)))
    writer.add_u32(A + "block_count", n_layers)
    writer.add_u32(A + "context_length", ctx_len)
    writer.add_u32(A + "embedding_length", n_embd)
    writer.add_u32(A + "feed_forward_length", n_ff)
    writer.add_u32(A + "attention.head_count", n_head)
    writer.add_u32(A + "attention.head_count_kv", 1)
    writer.add_u32(A + "attention.q_lora_rank", q_lora)
    writer.add_u32(A + "attention.kv_lora_rank", kv_lora)
    writer.add_u32(A + "attention.key_length", kv_lora + qk_rope)
    writer.add_u32(A + "attention.value_length", kv_lora)
    writer.add_u32(A + "attention.key_length_mla", qk_head)
    writer.add_u32(A + "attention.value_length_mla", v_head)
    writer.add_u32(A + "rope.dimension_count", qk_rope)
    writer.add_f32(A + "rope.freq_base", rope_base)
    writer.add_f32(A + "attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_array(A + "target_kv_layers", META_U32, target_kv_layers)
    writer.add_array(A + "target_index_layers", META_U32, target_ix_layers)
    writer.add_u32(A + "target_index_top_k", target_top_k)
    writer.add_str(A + "mtp_fusion", mtp_fusion)
    writer.add_bool(A + "has_hidden_correction", bool(cfg.get("dfly_enable_hidden_correction", False)))
    writer.add_bool(A + "has_logit_correction", bool(cfg.get("dfly_enable_logit_correction", True)))
    writer.add_u32(A + "logit_correction_length", lc_inter)
    writer.add_u32(A + "logit_correction_rank", lc_rank)
    writer.add_u32(A + "logit_correction_num_slots", lc_slots)
    writer.add_bool(A + "has_confidence_head", bool(cfg.get("dfly_enable_confidence_head", True)))
    writer.add_bool(A + "confidence_head_with_lc", conf_with_lc)
    writer.add_bool(A + "sample_from_anchor", bool(cfg.get("dfly_sample_from_anchor", True)))
    writer.add_str(A + "rope_layout", "norm_adjacent")
    writer.add_array(A + "source_mrope_sections", META_U32, mrope_sections)
    writer.add_u32("general.file_type", FTYPE_Q8_0 if dtype == "q8_0" else FTYPE_BF16)
    writer.add_u32("general.quantization_version", 2)

    tokens = load_vocab_tokens(tokenizer_json, vocab_size)
    writer.add_str("tokenizer.ggml.model", "gpt2")
    writer.add_str("tokenizer.ggml.pre", "hy_v4")
    writer.add_u32("tokenizer.ggml.mask_token_id", mask_id)
    writer.add_u32("tokenizer.ggml.bos_token_id", int(tc["bos_token_id"]))
    writer.add_u32("tokenizer.ggml.eos_token_id", int(tc["eos_token_id"]))
    writer.add_u32("tokenizer.ggml.padding_token_id", int(tc["pad_token_id"]))
    writer.add_array("tokenizer.ggml.tokens", META_STRING, tokens)

    consumed_src: set[str] = set()
    tensor_metrics: list[dict[str, Any]] = []
    worst_cos = 1.0
    worst_max_err = 0.0

    def emit_f32(dst_name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError(f"non-finite F32 tensor: {dst_name}")
        gguf_shape = list(reversed(a.shape))
        writer.add_tensor(dst_name, gguf_shape, TYPE_F32, a.tobytes())
        tensor_metrics.append({"name": dst_name, "type": "F32", "gguf_shape": gguf_shape, "bytes": a.nbytes})

    def emit_mat(dst_name: str, arr: np.ndarray) -> None:
        nonlocal worst_cos, worst_max_err
        gguf_shape = list(reversed(arr.shape))
        if dtype == "q8_0":
            raw, qm = quantize_q8_0(arr)
            writer.add_tensor(dst_name, gguf_shape, TYPE_Q8_0, raw)
            worst_cos = min(worst_cos, qm["cos_sim"])
            worst_max_err = max(worst_max_err, qm["max_abs_err"])
            tensor_metrics.append({"name": dst_name, "type": "Q8_0", "gguf_shape": gguf_shape, "bytes": len(raw), **qm})
        else:
            raw = f32_to_bf16_bytes(arr)
            writer.add_tensor(dst_name, gguf_shape, TYPE_BF16, raw)
            tensor_metrics.append({"name": dst_name, "type": "BF16", "gguf_shape": gguf_shape, "bytes": len(raw)})

    with safetensors_path.open("rb") as fh:
        def get_src(key: str) -> np.ndarray:
            if key not in hdr:
                raise KeyError(f"missing source tensor: {key}")
            consumed_src.add(key)
            return load_st_tensor_f32(fh, data_base, hdr[key])

        # 5 DFly2.1 layers (15 src -> 16 dst per layer = 80 GGUF tensors)
        for i in range(n_layers):
            sp = f"model.dfly_layers.{i}."
            dp = f"blk.{i}."
            emit_f32(dp + "attn_norm.weight", get_src(sp + "input_layernorm.weight"))
            emit_mat(dp + "attn_q_a.weight", get_src(sp + "self_attn.q_a_proj.weight"))
            emit_f32(dp + "attn_q_a_norm.weight", get_src(sp + "self_attn.q_a_layernorm.weight"))
            emit_mat(dp + "attn_q_b.weight", get_src(sp + "self_attn.q_b_proj.weight"))
            emit_mat(dp + "attn_kv_a_mqa.weight", get_src(sp + "self_attn.kv_a_proj_with_mqa.weight"))
            emit_f32(dp + "attn_kv_a_norm.weight", get_src(sp + "self_attn.kv_a_layernorm.weight"))

            # Split kv_b_proj [H*(qk_nope + v_head), kv_lora] -> attn_k_b [qk_nope, kv_lora, H] & attn_v_b [kv_lora, v_head, H]
            kv_b = get_src(sp + "self_attn.kv_b_proj.weight")
            assert kv_b.shape == (n_head * (qk_nope + v_head), kv_lora), f"unexpected kv_b shape {kv_b.shape}"
            kv_b_h = kv_b.reshape(n_head, qk_nope + v_head, kv_lora)
            k_b = np.ascontiguousarray(kv_b_h[:, :qk_nope, :].transpose(0, 2, 1))  # (H, kv_lora, qk_nope) -> GGUF [192, 512, 32]
            v_b = np.ascontiguousarray(kv_b_h[:, qk_nope:, :])                   # (H, v_head, kv_lora)  -> GGUF [512, 256, 32]
            emit_mat(dp + "attn_k_b.weight", k_b)
            emit_mat(dp + "attn_v_b.weight", v_b)

            emit_f32(dp + "attn_sinks.weight", get_src(sp + "self_attn.learnable_sink_param"))
            emit_mat(dp + "attn_gate.weight", get_src(sp + "self_attn.linear_gate.weight"))
            emit_mat(dp + "attn_output.weight", get_src(sp + "self_attn.o_proj.weight"))
            emit_f32(dp + "post_attention_norm.weight", get_src(sp + "self_attn.post_proj_norm.weight"))
            emit_f32(dp + "ffn_norm.weight", get_src(sp + "post_attention_layernorm.weight"))
            emit_mat(dp + "ffn_gate.weight", get_src(sp + "mlp.gate_proj.weight"))
            emit_mat(dp + "ffn_up.weight", get_src(sp + "mlp.up_proj.weight"))
            emit_mat(dp + "ffn_down.weight", get_src(sp + "mlp.down_proj.weight"))

        # Global tensors (16 src -> 16 dst)
        emit_f32("output_norm.weight", get_src("model.dfly_layers.final_norm.weight"))
        emit_f32("dfly_fusion_enorm.weight", get_src("model.dfly_layers.mtp_fusion.enorm.weight"))
        emit_f32("dfly_fusion_hnorm.weight", get_src("model.dfly_layers.mtp_fusion.hnorm.weight"))
        emit_mat("dfly_fusion_eh.weight", get_src("model.dfly_layers.mtp_fusion.eh_proj.weight"))
        emit_f32("dfly_fusion_gate.weight", get_src("model.dfly_layers.mtp_fusion.gate"))
        emit_f32("dfly_fusion_gate1.weight", get_src("model.dfly_layers.mtp_fusion.gate1"))
        emit_f32("dfly_fusion_gate2.weight", get_src("model.dfly_layers.mtp_fusion.gate2"))

        emit_f32("dfly_logit_correction_hnorm.weight", get_src("model.dfly_layers.logit_correction.hidden_norm.weight"))
        emit_f32("dfly_logit_correction_enorm.weight", get_src("model.dfly_layers.logit_correction.embed_norm.weight"))
        emit_mat("dfly_logit_correction_gate.weight", get_src("model.dfly_layers.logit_correction.gate_proj.weight"))
        emit_mat("dfly_logit_correction_up.weight", get_src("model.dfly_layers.logit_correction.up_proj.weight"))
        emit_mat("dfly_logit_correction_down.weight", get_src("model.dfly_layers.logit_correction.down_proj.weight"))
        emit_mat("dfly_logit_correction_out.weight", get_src("model.dfly_layers.logit_correction.out_proj.weight"))
        emit_f32("dfly_logit_correction_slot_scale.weight", get_src("model.dfly_layers.logit_correction.slot_scale"))

        conf_w = get_src("model.dfly_layers.confidence_head.proj.weight")
        assert conf_w.shape == (1, n_embd + lc_rank), f"unexpected confidence weight shape {conf_w.shape}"
        emit_f32("dfly_confidence.weight", conf_w.reshape(-1))
        emit_f32("dfly_confidence.bias", get_src("model.dfly_layers.confidence_head.proj.bias").reshape(1))

    unconsumed = sorted(set(st_keys) - consumed_src)
    if unconsumed:
        raise RuntimeError(f"unconsumed source tensors: {unconsumed}")

    sha256 = writer.write(out_path)
    # Round-trip structural verification with Strata's own GGUFFile reader
    parsed = GGUFFile(out_path)
    assert parsed.metadata["general.architecture"] == "hy_v4_next_dfly"
    assert parsed.metadata[A + "schema_version"] == 2
    assert parsed.metadata[A + "block_size"] == 8
    assert parsed.metadata[A + "mtp_fusion"] == "fuse012"
    assert len(parsed.tensors) == 96, f"expected 96 GGUF tensors, got {len(parsed.tensors)}"
    file_size = out_path.stat().st_size
    for t in parsed.tensors:
        exp = t.expected_bytes()
        assert exp is not None and exp > 0, f"bad geometry for {t.name}"
        assert parsed.data_start + t.offset + exp <= file_size, f"tensor {t.name} exceeds file size"

    elapsed = time.monotonic() - t0
    summary = {
        "output": str(out_path),
        "dtype": dtype,
        "size_bytes": file_size,
        "sha256": sha256,
        "source_tensors": len(consumed_src),
        "gguf_tensors": len(parsed.tensors),
        "worst_cos_sim": worst_cos,
        "worst_max_abs_err": worst_max_err,
        "elapsed_sec": round(elapsed, 2),
        "by_type": parsed.by_type(),
        "tensors": tensor_metrics,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DFly2.1 {dtype.upper()}] wrote {out_path} ({file_size:,} B = {file_size / (1024**2):.2f} MiB) "
        f"in {elapsed:.1f}s | {len(consumed_src)} src -> {len(parsed.tensors)} GGUF tensors "
        f"| worst_cos={worst_cos:.7f} worst_max_err={worst_max_err:.6e} | sha256={sha256}",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safetensors", type=Path, required=True, help="Path to model-00132-of-00132.safetensors")
    ap.add_argument("--config", type=Path, required=True, help="Path to tencent/Hy4.1-flash config.json")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Optional tokenizer.json for vocab metadata")
    ap.add_argument("--out", type=Path, required=True, help="Output GGUF path (e.g. Hy4.1-flash-DFly2.1-Q8_0.gguf)")
    ap.add_argument("--dtype", choices=["q8_0", "bf16"], default="q8_0")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON verification report output")
    args = ap.parse_args()
    convert_dfly21(args.safetensors, args.config, args.out, args.dtype, args.tokenizer_json, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
