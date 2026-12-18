"""Tests for zero-WMI NPU detection, targets matrix, standalone NPU fit, and hybrid NPU + 3-tier MoE/LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from strata_control import custom_moe_fit, npu_probe, targets


def test_targets_matrix_supports_npu_across_all_major_platforms() -> None:
    for plat in ("windows-x86_64", "windows-arm64", "linux-x86_64", "macos-arm64"):
        ok, _ = targets.backend_supported("npu", plat)
        assert ok, plat
    ok, _ = targets.backend_supported("npu", "macos-x86_64")
    assert not ok


def test_linux_sysfs_accel_probe_detects_amd_xdna_and_intel_vpu(tmp_path: Path) -> None:
    amd = tmp_path / "accel0" / "device"
    amd.mkdir(parents=True)
    (amd / "vendor").write_text("0x1022\n", encoding="utf-8")
    (amd / "uevent").write_text("DRIVER=amdxdna\n", encoding="utf-8")

    intel = tmp_path / "accel1" / "device"
    intel.mkdir(parents=True)
    (intel / "vendor").write_text("0x8086\n", encoding="utf-8")
    (intel / "uevent").write_text("DRIVER=intel_vpu\n", encoding="utf-8")

    found = npu_probe._probe_linux(tmp_path)
    assert len(found) == 2
    assert found[0]["vendor"] == "amd" and found[0]["provider"] == "ryzen_ai"
    assert found[1]["vendor"] == "intel" and found[1]["provider"] == "openvino"


def test_env_override_primary_npu_prefers_ready_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATA_TEST_NPU", json.dumps([
        {"vendor": "intel", "name": "Intel AI Boost", "provider": "openvino", "runtime_ready": False},
        {"vendor": "amd", "name": "AMD Ryzen AI XDNA 2", "provider": "ryzen_ai", "runtime_ready": True},
    ]))
    best = npu_probe.primary_npu()
    assert best is not None
    assert best["vendor"] == "amd"
    assert best["provider"] == "ryzen_ai"


def test_standalone_npu_and_hybrid_npu_3tier_moe_lora_planning() -> None:
    dense_profile = {
        "block_count": 32,
        "embedding_length": 4096,
        "head_count": 32,
        "head_count_kv": 8,
        "expert_count": 0,
        "dense_bytes": int(4.5 * 1e9),
        "expert_bytes": 0,
    }
    npu_dev = {"vendor": "intel", "provider": "openvino", "runtime_ready": True}
    standalone = custom_moe_fit.place_custom_3tier(
        dense_profile, vram_gib=None, ram_gib=32.0, ctx=16384, device_mode="npu", npu=npu_dev,
    )
    assert standalone["fits"] is True
    assert standalone["tier_mode"] == "npu"
    assert standalone["npu_gb"] > 4.5
    assert standalone["npu_provider"] == "openvino"
    assert "--device" in standalone["engine_args"] and "npu" in standalone["engine_args"]

    moe_profile = {
        "block_count": 32,
        "embedding_length": 2048,
        "head_count": 16,
        "head_count_kv": 4,
        "expert_count": 64,
        "dense_bytes": int(3.0 * 1e9),
        "expert_bytes": int(40.0 * 1e9),
    }
    loras = [{
        "path": "/models/moe-lora.gguf",
        "scale": 0.9,
        "lora_dense_bytes": int(0.15 * 1e9),
        "lora_expert_bytes": int(0.8 * 1e9),
    }]
    amd_npu = {"vendor": "amd", "provider": "ryzen_ai", "runtime_ready": True}
    hybrid = custom_moe_fit.place_custom_3tier(
        moe_profile, vram_gib=None, ram_gib=32.0, ctx=16384, loras=loras,
        device_mode="npu-hybrid", npu=amd_npu,
    )
    assert hybrid["fits"] is True
    assert hybrid["tier_mode"] == "hybrid_npu_3tier"
    assert hybrid["npu_gb"] >= 3.15
    assert hybrid["ram_gb"] > 0.0
    assert hybrid["ssd_gb"] > 0.0
    assert hybrid["lora_ssd_gb"] == 0.0  # routed-expert LoRA pinned in RAM ahead of cold experts
    assert hybrid["ram_experts"] + hybrid["ssd_experts"] == 32 * 64
    assert "--npu-provider" in hybrid["engine_args"] and "ryzen_ai" in hybrid["engine_args"]
    assert "--npu-offload" in hybrid["engine_args"]
    assert "--ssd-stream" in hybrid["engine_args"] and "on" in hybrid["engine_args"]


def test_openvino_without_openvino_genai_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: base `openvino` alone must never report ready (OpenVinoNpuProvider.load requires openvino_genai)."""
    from serve import npu_backend

    npu_probe.clear_runtime_cache()
    monkeypatch.setattr(npu_probe, "_module_present", lambda name: name == "openvino")
    rd = npu_probe.provider_readiness("openvino", hardware_detected=True)
    assert rd["hardware_detected"] is True
    assert rd["genai_available"] is False
    assert rd["runtime_initializable"] is False
    assert rd["ready"] is False
    assert rd["reason"] == "missing_genai"
    assert "openvino-genai" in rd["hint"]

    ready, hint = npu_probe.check_provider_runtime("openvino")
    assert ready is False
    assert "openvino-genai" in hint

    prov = npu_backend.OpenVinoNpuProvider()
    assert prov.is_available()[0] is False
    with pytest.raises(npu_backend.NpuUnavailable):
        prov.load("/tmp/fake-ov-model", [], {})


def test_linux_accel_present_but_missing_level_zero_userspace_driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: /dev/accel/accel0 + openvino_genai present, but OpenVINO only exposes ['CPU'] -> not ready."""
    npu_probe.clear_runtime_cache()
    intel = tmp_path / "accel0" / "device"
    intel.mkdir(parents=True)
    (intel / "vendor").write_text("0x8086\n", encoding="utf-8")
    (intel / "uevent").write_text("DRIVER=intel_vpu\n", encoding="utf-8")

    monkeypatch.setattr(npu_probe.sysinfo, "system", lambda: "Linux")
    monkeypatch.setattr(npu_probe, "_module_present", lambda name: name in ("openvino", "openvino_genai"))
    monkeypatch.setattr(npu_probe, "_probe_openvino_npu_device", lambda: (False, ["CPU"], ""))

    found = npu_probe._probe_linux(tmp_path)
    assert len(found) == 1
    dev = found[0]
    assert dev["hardware_detected"] is True
    assert dev["genai_available"] is True
    assert dev["runtime_initializable"] is False
    assert dev["runtime_ready"] is False
    assert dev["readiness_reason"] == "missing_userspace_driver"
    assert dev["available_devices"] == ["CPU"]
    assert "Level Zero" in dev["runtime_hint"] and "/dev/accel" in dev["runtime_hint"]


def test_linux_accel_with_npu0_device_and_runtime_init_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    npu_probe.clear_runtime_cache()
    intel = tmp_path / "accel0" / "device"
    intel.mkdir(parents=True)
    (intel / "vendor").write_text("0x8086\n", encoding="utf-8")
    (intel / "uevent").write_text("DRIVER=intel_vpu\n", encoding="utf-8")

    monkeypatch.setattr(npu_probe, "_module_present", lambda name: name in ("openvino", "openvino_genai"))
    monkeypatch.setattr(npu_probe, "_probe_openvino_npu_device", lambda: (True, ["CPU", "NPU.0"], ""))
    found = npu_probe._probe_linux(tmp_path)
    assert found[0]["runtime_ready"] is True
    assert found[0]["hardware_detected"] is True
    assert found[0]["genai_available"] is True
    assert found[0]["runtime_initializable"] is True
    assert found[0]["readiness_reason"] == "ready"

    monkeypatch.setattr(npu_probe, "_probe_openvino_npu_device", lambda: (False, [], "RuntimeError: zeInit failed"))
    rd = npu_probe.provider_readiness("openvino", hardware_detected=True)
    assert rd["ready"] is False
    assert rd["reason"] == "runtime_init_failed"
    assert "zeInit failed" in rd["hint"]
