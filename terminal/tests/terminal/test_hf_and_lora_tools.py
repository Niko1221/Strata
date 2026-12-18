"""End-to-end tests for PEFT MoE LoRA -> GGUF conversion, HF safetensors inspection, plan_custom_llm, and CLI LoRA attach/detach."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from strata_cli.launch import custom as cli_custom
from strata_control import gguf_preflight, models
from tools import hf_import, lora_gguf


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, (shape, vals) in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        lo = len(payload)
        payload += raw
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [lo, len(payload)]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def test_peft_moe_lora_converts_to_gguf_and_passes_preflight(tmp_path: Path) -> None:
    peft_dir = tmp_path / "my-moe-peft"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA",
        "base_model_name_or_path": "Qwen/Qwen3-30B-A3B-MoE",
        "r": 4,
        "lora_alpha": 16.0,
        "target_modules": ["q_proj", "gate_proj"],
    }), encoding="utf-8")

    # 1 dense attention LoRA (in=8, out=8, r=4) + 2 routed-expert LoRAs (experts 0 and 1, in=8, out=6, r=4)
    _write_safetensors(peft_dir / "adapter_model.safetensors", {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ([4, 8], [0.1] * 32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ([8, 4], [0.2] * 32),
        "base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_A.weight": ([4, 8], [0.3] * 32),
        "base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_B.weight": ([6, 4], [0.4] * 24),
        "base_model.model.model.layers.0.mlp.experts.1.gate_proj.lora_A.weight": ([4, 8], [0.5] * 32),
        "base_model.model.model.layers.0.mlp.experts.1.gate_proj.lora_B.weight": ([6, 4], [0.6] * 24),
    })

    # Inspect via hf_import & models.plan_lora_import
    hf_plan = hf_import.inspect_local_hf_dir(peft_dir)
    assert hf_plan["kind"] == "peft_lora"
    pre_plan = models.plan_lora_import(str(peft_dir))
    assert pre_plan["format"] == "peft_safetensors"
    assert pre_plan["needs_conversion"] is True

    # Convert to GGUF v3 LoRA
    out_gguf = tmp_path / "converted-moe-lora.gguf"
    res = lora_gguf.convert_peft_to_gguf(peft_dir, out_gguf)
    assert res["architecture"] == "qwen3moe"
    assert res["tensor_count"] == 4  # 2 dense + 2 stacked 3D expert tensors
    assert res["expert_groups"] == 2

    # Verify gguf_preflight and models.plan_lora_import parse it cleanly
    info = gguf_preflight.inspect_moe_lora(out_gguf)
    assert info["general_type"] == "adapter"
    assert info["adapter_type"] == "lora"
    assert info["lora_rank"] == 4
    assert info["lora_alpha"] == 16.0
    assert info["lora_dense_bytes"] == (32 + 32) * 4
    assert info["lora_expert_bytes"] == (2 * 32 + 2 * 24) * 4

    gguf_plan = models.plan_lora_import(str(out_gguf))
    assert gguf_plan["format"] == "gguf_lora"
    assert gguf_plan["kind"] == "moe"
    assert gguf_plan["needs_conversion"] is False


def test_hf_local_safetensors_moe_detection_and_cli_lora_attach_detach(tmp_path: Path) -> None:
    st_dir = tmp_path / "finetuned-moe"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": 32,
        "hidden_size": 2048,
        "num_experts": 64,
    }), encoding="utf-8")
    (st_dir / "model-00001-of-00001.safetensors").write_bytes(b"0" * 128)
    info = hf_import.inspect_local_hf_dir(st_dir)
    assert info["kind"] == "safetensors_moe"
    assert info["recommended_family"] == "custom-moe"
    assert info["expert_count"] == 64

    # Test CLI attach_lora / list_loras / detach_lora on a custom run config
    cfg_path = tmp_path / "strata-custom-moe-custom-demo.json"
    cfg_path.write_text(json.dumps({
        "custom": True,
        "display_name": "Demo MoE",
        "base_family": "custom-moe",
        "base_model": "custom",
    }), encoding="utf-8")

    lora_a = tmp_path / "coding.gguf"
    lora_a.write_bytes(b"GGUF")
    attached = cli_custom.attach_lora(cfg_path, f"{lora_a}:0.75")
    assert len(attached) == 1
    assert attached[0]["scale"] == 0.75
    assert len(cli_custom.list_loras(cfg_path)) == 1
    remaining = cli_custom.detach_lora(cfg_path, "coding")
    assert remaining == []
    assert cli_custom.list_loras(cfg_path) == []


def test_resolve_lora_for_launch_auto_converts_peft_folder(tmp_path: Path) -> None:
    from strata_cli.launch import cmd as launch_cmd

    assert hf_import.is_hf_spec("hf://OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov")
    assert hf_import.is_hf_spec("https://huggingface.co/owner/repo")
    assert not hf_import.is_hf_spec(r"C:\models\my-model.gguf")

    peft_dir = tmp_path / "auto-peft"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3-30B-A3B-MoE", "r": 2, "lora_alpha": 8.0,
    }), encoding="utf-8")
    _write_safetensors(peft_dir / "adapter_model.safetensors", {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ([2, 4], [0.1] * 8),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ([4, 2], [0.2] * 8),
    })
    cache = tmp_path / "cache"

    # --plan does not write files yet, reports auto_action
    planned = launch_cmd._resolve_lora_for_launch(f"{peft_dir}:0.8", cache, plan_only=True)
    assert planned["auto_action"] == "convert_peft_to_gguf"
    assert planned["scale"] == 0.8
    assert not Path(planned["path"]).exists()

    # Live resolve auto-converts PEFT -> GGUF into cache
    resolved = launch_cmd._resolve_lora_for_launch(f"{peft_dir}:0.8", cache, plan_only=False)
    out_gguf = Path(resolved["path"])
    assert out_gguf.is_file()
    info = gguf_preflight.inspect_moe_lora(out_gguf)
    assert info["general_type"] == "adapter" and info["lora_rank"] == 2
