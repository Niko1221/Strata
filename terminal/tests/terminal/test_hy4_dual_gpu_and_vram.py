"""Regression tests for Hy4.1-Flash dual-GPU ordering/roles (#12341) and Linux VRAM detection (#12308)."""
from __future__ import annotations

import types
from pathlib import Path
from unittest import mock

import pytest

from serve.server import ordered_gpus
from strata_cli.launch import settings as LS
from strata_control import hy4_flash


def test_ordered_gpus_preserves_main_first_for_hy4_peer_heterogeneous():
    """#12341: RTX 5090 (GPU 0, faster/larger) + RTX 4080 (GPU 1) must stay [0, 1], never reversed to [1, 0]."""
    cfg = {
        "arch": "hy4-flash",
        "backend": "cuda",
        "gpu": [0, 1],
        "args": ["--native", "model.gguf", "--hy4-peer-device", "1"],
    }
    # Scores: GPU 0 (5090) much faster than GPU 1 (4080). Layer-split would put faster last ([1, 0]);
    # main-first Hy4 peer engine MUST keep [0, 1]!
    out = ordered_gpus(cfg, scores={0: 500000.0, 1: 200000.0}, vrams={0: 32607, 1: 16303})
    assert out == [0, 1]


def test_hy4_defaults_accepts_gpu_roles_and_auto_split_engine(tmp_path):
    """#12341: --gpu-roles 0=main,1=helper and default --split-engine auto work cleanly for hy4-flash."""
    import struct
    gguf_v3 = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    model = tmp_path / "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
    shard2 = tmp_path / "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
    model.write_bytes(gguf_v3)
    shard2.write_bytes(gguf_v3)
    pack = tmp_path / "pack"
    (pack / "tokenizer").mkdir(parents=True)
    for rel in ("index.txt", "dense.bin", "native_experts.txt", "engram_token_map.bin",
                "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"):
        (pack / rel).write_bytes(b"{}")
    fake_exe = tmp_path / "strata-hy4"
    fake_exe.write_bytes(b"strata-hy4-gguf")
    fake_exe.chmod(0o755)

    s = LS.LaunchSettings(
        family="hy4-flash",
        model="Q4_K_M",
        model_path=str(model),
        pack_path=str(pack),
        context=131072,
        vision="off",
        kv="int8",
        tune="skip",
        split_engine="auto",
        gpu_roles={"0": "main", "1": "helper"},
        engine_path=str(fake_exe),
    )
    comp = types.SimpleNamespace(
        usable_gpus=[
            {"vendor": "nvidia", "index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.8, "driver": False},
            {"vendor": "nvidia", "index": 1, "name": "NVIDIA GeForce RTX 4080", "vram_gb": 15.9, "driver": False},
        ],
        engine_vendor="nvidia",
    )
    with mock.patch.object(hy4_flash, "runtime_capabilities", return_value={"gguf", "kv_q8"}):
        hy4_flash.defaults(s, comp, tmp_path)
        assert s.gpus == [0, 1]
        assert s.gpu_roles is None
        cfg = hy4_flash.config(s, tmp_path)
        assert "--hy4-peer-device" in cfg["args"]
        idx = cfg["args"].index("--hy4-peer-device")
        assert cfg["args"][idx + 1] == "1"


def test_available_vram_gib_credits_running_strata_vram():
    """#12308: VRAM held by a running Strata model (credited at Step 1) is added back on top of memory.free."""
    card = {
        "vendor": "nvidia",
        "index": 0,
        "name": "NVIDIA GeForce RTX 5090",
        "vram_gb": 31.84,
        "driver": True,
        "own_strata_vram_gb": 29.0,
    }
    with mock.patch("subprocess.check_output", return_value="2027\n"):
        avail = hy4_flash.available_vram_gib(card)
    # 2027/1024 = 1.98 GiB + 29.0 GiB credit = 30.98 GiB (capped at 31.84 - 0.62 = 31.22 GiB)
    assert avail > 30.0
    assert avail <= 31.23


def test_available_vram_gib_ignores_amd_sysfs_when_nvidia_selected():
    """#12308: An NVIDIA RTX 5090 must query nvidia-smi, never AMD sysfs (1.98 GiB Ryzen iGPU)."""
    card = {
        "vendor": "nvidia",
        "index": 0,
        "name": "NVIDIA GeForce RTX 5090",
        "vram_gb": 31.84,
        "driver": True,
    }
    with mock.patch.object(hy4_flash, "_drm_free_vram_gib", return_value=1.98) as drm_mock, \
         mock.patch("subprocess.check_output", return_value="31921\n"):
        avail = hy4_flash.available_vram_gib(card)
    assert not drm_mock.called
    assert avail > 30.0
