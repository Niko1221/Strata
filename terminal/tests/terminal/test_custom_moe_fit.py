"""Tests for Strata's metadata-driven 3-tier VRAM/RAM/SSD MoE + LoRA fit planner and GGUF inspection."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from strata_control import custom_moe_fit, gguf_preflight


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    meta: dict[str, tuple[int, object]],
    tensors: list[tuple[str, list[int], int]],
    alignment: int = 32,
) -> None:
    """Write a minimal valid GGUF v3 file with exact tensor directory and zeroed payload."""
    # GGUF types: 4=uint32, 6=float32, 8=string
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, (vtype, val) in meta.items():
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == 8:
            buf += _pack_gguf_str(str(val))
        elif vtype == 4:
            buf += struct.pack("<I", int(val))
        elif vtype == 6:
            buf += struct.pack("<f", float(val))
        else:
            raise ValueError(f"unsupported test vtype {vtype}")

    # F16 (type_id=1) = 2 bytes per element, block=1
    offset = 0
    for name, dims, type_id in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        elems = 1
        for d in dims:
            buf += struct.pack("<Q", d)
            elems *= d
        buf += struct.pack("<IQ", type_id, offset)
        nbytes = elems * (2 if type_id == 1 else 4)
        offset = ((offset + nbytes) + alignment - 1) // alignment * alignment

    pad = ((len(buf) + alignment - 1) // alignment * alignment) - len(buf)
    buf += b"\x00" * (pad + offset)
    path.write_bytes(bytes(buf))


def test_inspect_moe_lora_separates_dense_expert_and_lora_bytes(tmp_path: Path) -> None:
    model_path = tmp_path / "custom-moe.gguf"
    _write_synthetic_gguf(
        model_path,
        meta={
            "general.architecture": (8, "qwen3moe"),
            "general.name": (8, "My-FineTuned-MoE"),
            "qwen3moe.block_count": (4, 24),
            "qwen3moe.context_length": (4, 65536),
            "qwen3moe.embedding_length": (4, 2048),
            "qwen3moe.attention.head_count": (4, 16),
            "qwen3moe.attention.head_count_kv": (4, 4),
            "qwen3moe.expert_count": (4, 64),
            "qwen3moe.expert_used_count": (4, 8),
        },
        tensors=[
            ("token_embd.weight", [2048, 64], 1),       # F16 dense: 262,144 B
            ("blk.0.attn_q.weight", [2048, 64], 1),     # F16 dense: 262,144 B
            ("blk.0.ffn_gate_exps.weight", [64, 64, 8], 1),  # F16 expert: 65,536 B
            ("blk.0.ffn_down_exps.weight", [64, 64, 8], 1),  # F16 expert: 65,536 B
        ],
    )
    info = gguf_preflight.inspect_moe_lora(model_path)
    assert info["architecture"] == "qwen3moe"
    assert info["block_count"] == 24
    assert info["expert_count"] == 64
    assert info["expert_used_count"] == 8
    assert info["dense_bytes"] == 2 * 2048 * 64 * 2
    assert info["expert_bytes"] == 2 * 64 * 64 * 8 * 2
    assert info["lora_dense_bytes"] == 0
    assert info["lora_expert_bytes"] == 0

    lora_path = tmp_path / "my-moe-lora.gguf"
    _write_synthetic_gguf(
        lora_path,
        meta={
            "general.architecture": (8, "qwen3moe"),
            "general.type": (8, "adapter"),
            "adapter.type": (8, "lora"),
            "adapter.lora.alpha": (6, 32.0),
        },
        tensors=[
            ("blk.0.attn_q.weight.lora_a", [2048, 16], 1),
            ("blk.0.attn_q.weight.lora_b", [16, 2048], 1),
            ("blk.0.ffn_gate_exps.weight.lora_a", [16, 64, 8], 1),
            ("blk.0.ffn_gate_exps.weight.lora_b", [64, 16, 8], 1),
        ],
    )
    linfo = gguf_preflight.inspect_moe_lora(lora_path)
    assert linfo["general_type"] == "adapter"
    assert linfo["adapter_type"] == "lora"
    assert linfo["lora_alpha"] == pytest.approx(32.0)
    assert linfo["lora_rank"] == 16
    assert linfo["lora_dense_bytes"] == 2 * 2048 * 16 * 2
    assert linfo["lora_expert_bytes"] == 2 * 16 * 64 * 8 * 2


def test_place_custom_3tier_splits_vram_ram_ssd_and_pins_loras() -> None:
    # 70 GB MoE: 4 GB dense trunk + 66 GB routed experts across 48 layers x 64 experts = 3072 experts
    profile = {
        "block_count": 48,
        "embedding_length": 4096,
        "head_count": 32,
        "head_count_kv": 4,
        "key_length": 128,
        "value_length": 128,
        "expert_count": 64,
        "expert_used_count": 8,
        "dense_bytes": int(4.0 * 1e9),
        "expert_bytes": int(66.0 * 1e9),
    }
    loras = [{
        "path": "/models/my-finetune-lora.gguf",
        "scale": 0.85,
        "lora_dense_bytes": int(0.2 * 1e9),
        "lora_expert_bytes": int(1.5 * 1e9),
    }]

    # 12 GiB GPU + 32 GiB RAM -> must spill into all 3 tiers (VRAM, RAM, SSD)
    plan = custom_moe_fit.place_custom_3tier(profile, vram_gib=12.0, ram_gib=32.0, ctx=32768, loras=loras)
    assert plan["fits"] is True
    assert plan["tier_mode"] == "3tier_ssd"
    assert plan["vram_gb"] > 0.0
    assert plan["ram_gb"] > 0.0
    assert plan["ssd_gb"] > 0.0
    # Dense LoRA stays in VRAM; routed-expert LoRA stays in VRAM/RAM (0 spilled to SSD!)
    assert plan["lora_vram_gb"] >= 0.2
    assert plan["lora_ssd_gb"] == 0.0
    # Expert slot counts partition total_experts cleanly
    assert plan["vram_experts"] + plan["ram_experts"] + plan["ssd_experts"] == 48 * 64
    assert plan["vram_experts"] > 0
    assert plan["ram_experts"] > 0
    assert plan["ssd_experts"] > 0
    assert "--ssd-stream" in plan["engine_args"]
    assert "on" in plan["engine_args"]
    assert "--lora" in plan["engine_args"]
    assert "/models/my-finetune-lora.gguf:0.85" in plan["engine_args"]


def test_place_custom_3tier_all_vram_and_ssd_off_guard() -> None:
    profile = {
        "block_count": 24,
        "embedding_length": 2048,
        "head_count": 16,
        "head_count_kv": 4,
        "expert_count": 32,
        "dense_bytes": int(2.0 * 1e9),
        "expert_bytes": int(12.0 * 1e9),
    }
    # 24 GiB GPU holds everything in VRAM
    big = custom_moe_fit.place_custom_3tier(profile, vram_gib=24.0, ram_gib=32.0, ctx=16384)
    assert big["fits"] is True
    assert big["tier_mode"] == "all_vram"
    assert big["ssd_gb"] == 0.0
    assert big["ram_gb"] == 0.0
    assert big["vram_experts"] == 24 * 32

    # 8 GiB GPU + 10 GiB RAM with --ssd-stream off cannot fit
    tight = custom_moe_fit.place_custom_3tier(profile, vram_gib=8.0, ram_gib=10.0, ctx=16384, ssd_stream="off")
    assert tight["fits"] is False
    assert tight["ssd_gb"] > 0.0
    assert any("--ssd-stream is off" in w for w in tight["warnings"])


def test_place_custom_3tier_uma_and_cpu_only() -> None:
    profile = {
        "block_count": 32,
        "embedding_length": 2048,
        "head_count": 16,
        "head_count_kv": 4,
        "expert_count": 64,
        "dense_bytes": int(3.0 * 1e9),
        "expert_bytes": int(40.0 * 1e9),
    }
    uma = custom_moe_fit.place_custom_3tier(profile, vram_gib=None, ram_gib=64.0, ctx=32768, unified=True)
    assert uma["fits"] is True
    assert uma["tier_mode"] == "uma"
    assert uma["ssd_gb"] == 0.0

    cpu_ssd = custom_moe_fit.place_custom_3tier(profile, vram_gib=None, ram_gib=24.0, ctx=8192, unified=False)
    assert cpu_ssd["fits"] is True
    assert cpu_ssd["tier_mode"] == "cpu_ssd"
    assert cpu_ssd["vram_gb"] == 0.0
    assert cpu_ssd["ram_gb"] > 0.0
    assert cpu_ssd["ssd_gb"] > 0.0


def test_custom_models_and_shape_engine_wiring() -> None:
    from strata_control import custom_models, shape_engine

    assert "custom-moe" in custom_models.SUPPORTED_FAMILIES
    assert custom_models.DISPLAY_FAMILY["custom-moe"] == "Custom MoE"
    assert shape_engine.valid(shape_engine.CUSTOM_MOE_SHAPE)
    assert shape_engine.component_id(shape_engine.CUSTOM_MOE_SHAPE) == "strata-custom-moe"
    assert shape_engine.exe_name(shape_engine.CUSTOM_MOE_SHAPE, target="linux-x64") == "strata-custom-moe"
    assert shape_engine.exe_name(shape_engine.CUSTOM_MOE_SHAPE, target="windows-x64") == "strata-custom-moe.exe"

    cfg = {
        "custom": True,
        "base_family": "custom-moe",
        "base_model": "custom",
        "custom_bytes": int(50 * 1e9),
        "moe_profile": {
            "block_count": 32,
            "embedding_length": 2048,
            "head_count": 16,
            "head_count_kv": 4,
            "expert_count": 64,
            "dense_bytes": int(3.0 * 1e9),
            "expert_bytes": int(47.0 * 1e9),
        },
        "loras": [{"path": "/tmp/a.gguf", "scale": 1.0, "lora_dense_bytes": int(0.1 * 1e9), "lora_expert_bytes": int(0.5 * 1e9)}],
    }
    placement = custom_models.fit_placement(cfg, vram_gib=12.0, ram_gib=32.0, ctx=16384)
    assert placement is not None
    assert placement["tier_mode"] == "3tier_ssd"
    assert placement["lora_ssd_gb"] == 0.0
    assert placement["vram_experts"] + placement["ram_experts"] + placement["ssd_experts"] == 32 * 64
