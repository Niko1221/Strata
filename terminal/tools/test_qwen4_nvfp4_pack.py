"""CPU-only tests for the Qwen4 ModelOpt NVFP4 -> Strata expert pack adapter."""
import json
import pathlib
import struct
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import iq_pack
import nvfp4_local_pack as local
import qwen4_nvfp4_pack as qwen4


def _write_shard(path, tensors):
    header, data, offset = {}, bytearray(), 0
    for name, (dtype, shape, buf) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(buf)]}
        data += buf
        offset += len(buf)
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(encoded)) + encoded + data)


def _source_checkpoint(tmp_path, experts=2):
    tensors = {}
    rng = np.random.default_rng(20261204)
    for layer in range(1):
        for expert in range(experts):
            for role, (width, rows) in qwen4.GEO.items():
                prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj."
                weight = rng.integers(0, 256, size=(rows, width // 2), dtype=np.uint8)
                scale = rng.integers(0x30, 0x40, size=(rows, width // 16), dtype=np.uint8)
                tensors[prefix + "weight"] = ("U8", list(weight.shape), weight.tobytes())
                tensors[prefix + "weight_scale"] = ("U8", list(scale.shape), scale.tobytes())
                scale2 = np.float32(0.01 + expert * 0.001)
                tensors[prefix + "weight_scale_2"] = ("F32", [1], scale2.tobytes())
                tensors[prefix + "input_scale"] = ("F32", [1], np.float32(0.5).tobytes())
    _write_shard(tmp_path / "model.safetensors", tensors)
    return local.Checkpoint(tmp_path)


class _Model:
    def __init__(self, source):
        self.where = {"dummy": (None, None, None, source)}
        self.files = [types.SimpleNamespace(metadata={})]

    def bytes(self, name):
        raise KeyError(name)


def _synthetic_pack(tmp_path, experts=2):
    old_layers, old_experts = qwen4.N_LAYERS, qwen4.N_EXPERT
    qwen4.N_LAYERS, qwen4.N_EXPERT = 1, experts
    ck = _source_checkpoint(tmp_path, experts)
    model = _Model(tmp_path / "dense.gguf")
    qwen4.experts_from_checkpoint(model, ck)
    for role in qwen4.ROLES:
        router_name = "blk.0.ffn_gate_inp.weight"
        if router_name not in model.where:
            router = local._VTensor(router_name, [2048, experts], 0, "BF16", 0)
            model.where[router_name] = (local._VGguf(), router, None, tmp_path / "dense.gguf")
    layout, text, n_expert, total = iq_pack.expert_layout(model, tmp_path / "dense.gguf")
    assert n_expert == experts and len(layout) == 1
    layer, _, _, offset, blob, tensors = layout[0]
    assert layer == 0 and offset == 0 and total == blob * experts
    parts = [model.bytes(t.name).reshape(experts, -1) for t in tensors]
    scales = []
    for role in qwen4.ROLES:
        values = []
        for expert in range(experts):
            name = f"model.language_model.layers.0.mlp.experts.{expert}.{role}_proj.weight_scale_2"
            values.append(ck.array(name, np.float32).reshape(-1)[0])
        scales.append(np.asarray(values, dtype=np.float32))
    tail = np.zeros((experts, 4), dtype=np.float32)
    tail[:, 0], tail[:, 1], tail[:, 2] = scales
    chunk = np.concatenate(parts + [tail.view(np.uint8)], axis=1)
    assert chunk.shape == (experts, blob)
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "experts.bin").write_bytes(chunk.tobytes())
    (pack / "native_experts.txt").write_text(text, encoding="utf-8")
    qwen4.N_LAYERS, qwen4.N_EXPERT = old_layers, old_experts
    return ck, pack


def test_plain_scale_rejects_sign_and_nan(tmp_path):
    _write_shard(tmp_path / "s.safetensors", {
        "negative": ("U8", [1], np.array([0x80], np.uint8).tobytes()),
        "nan": ("U8", [1], np.array([0x7F], np.uint8).tobytes()),
    })
    ck = local.Checkpoint(tmp_path)
    with pytest.raises(ValueError, match="sign bit"):
        qwen4._plain_scale(ck, "negative")
    with pytest.raises(ValueError, match="NaN"):
        qwen4._plain_scale(ck, "nan")


def test_virtual_experts_have_the_qwen4_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen4, "N_LAYERS", 1)
    monkeypatch.setattr(qwen4, "N_EXPERT", 2)
    _, pack = _synthetic_pack(tmp_path)
    offset, blob = qwen4.read_expert_table(pack)[0]
    role_bytes = 512 * (2048 // 64) * 36
    assert offset == 0
    assert blob == 3 * role_bytes + qwen4.NVFP4_TAIL
    assert (pack / "experts.bin").stat().st_size == 2 * blob


def test_verification_against_modelopt_is_lossless(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen4, "N_LAYERS", 1)
    monkeypatch.setattr(qwen4, "N_EXPERT", 2)
    _, pack = _synthetic_pack(tmp_path)
    args = types.SimpleNamespace(model=tmp_path, pack=pack, samples=4)
    assert qwen4.cmd_verify(args) == 0
