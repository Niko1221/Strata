"""Exercise both GGUF shards without external model files."""
import hashlib
import json
import mmap
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import pytest

import muse_moe4_split as tool
from muse_moe4_split import GgufHeader, _encode_string as enc, restore, split, verify
from muse_weight_io import MuseBusyError, _mutex


def make_model(path, tensor_bytes=32):
    names = ["token_embd.weight", "blk.0.ffn_up_exps.weight",
             "blk.0.attn_norm.weight", "blk.0.ffn_down_exps.weight"]
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(names), 2))
    data += enc("general.architecture") + struct.pack("<I", 8) + enc("muse-glimmer")
    data += enc("muse-glimmer.expert_count") + struct.pack("<II", 4, 4)
    for i, name in enumerate(names):
        data += enc(name) + struct.pack("<IQIQ", 1, tensor_bytes // 4, 0, i * tensor_bytes)
    n = len(names) * tensor_bytes
    data += bytes(-len(data) % 32) + bytes(range(256)) * (n // 256) + bytes(range(n % 256))
    path.write_bytes(data)
    return data, hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("damage", [None, "header", 0, 1])
def test_split_and_restore(tmp_path, damage):
    source = tmp_path / "model.gguf"
    data, sha = make_model(source)
    folder = tmp_path / "shards"
    result = split(source, folder, expected=sha, reserve=0)
    receipt = folder / "model.split.json"
    parts = [folder / item["file"] for item in result["shards"]]
    for i, part in enumerate(parts):
        parsed = GgufHeader(part)
        assert parsed.values["split.no"] == i
        assert len(parsed.tensors) == 2
        assert all(("_exps." in t.name) == bool(i) for t in parsed.tensors)
        assert hashlib.sha256(part.read_bytes()).hexdigest() == result["shards"][i]["sha256"]
    with pytest.raises(FileExistsError):
        split(source, folder, expected=sha, reserve=0)
    source.unlink()
    dest = tmp_path / "restored.gguf"
    if damage is None:
        assert verify(receipt, expected=sha) == result
        assert not dest.exists()
        assert restore(receipt, dest, expected=sha, reserve=0) == sha
        assert dest.read_bytes() == data
        return
    part = receipt.with_suffix(".header") if damage == "header" else parts[damage]
    raw = part.read_bytes()
    part.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        verify(receipt, expected=sha)
    with pytest.raises(ValueError):
        restore(receipt, dest, expected=sha, reserve=0)
    assert not dest.exists()


def test_verify_only_unaligned_tails(tmp_path):
    source = tmp_path / "検証.gguf"
    _, sha = make_model(source, tensor_bytes=(1 << 19) + 32)
    folder = tmp_path / "parts"
    result = split(source, folder, expected=sha, reserve=0)
    source.unlink()
    receipt = folder / "検証.split.json"
    assert len(list(folder.iterdir())) == 4
    before = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    assert verify(receipt, expected=sha) == result
    assert {p: p.stat().st_mtime_ns for p in folder.iterdir()} == before
    for shard in result["shards"]:
        data = (folder / shard["file"]).read_bytes()
        assert len(data) == shard["bytes"] > 1 << 20
        assert hashlib.sha256(data).hexdigest() == shard["sha256"]
    result["shards"][0]["sha256"] = "0" * 64
    receipt.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="receipt"):
        verify(receipt, expected=sha)


def test_bad_source_never_commits(tmp_path):
    source = tmp_path / "tiny.gguf"
    make_model(source)
    folder = tmp_path / "parts"
    with pytest.raises(ValueError, match="digest"):
        split(source, folder, expected="0" * 64, reserve=0)
    assert not list(folder.glob("*.gguf"))
    assert not list(folder.glob("*.split.json"))


@pytest.mark.skipif(os.name != "nt", reason="Windows direct file and mutex protocol")
def test_busy_source_or_shard_and_full_operation_locks(tmp_path, monkeypatch):
    source = tmp_path / "tiny.gguf"
    _, sha = make_model(source)
    folder = tmp_path / "parts"
    with source.open("rb"), pytest.raises(MuseBusyError):
        split(source, folder, expected=sha, reserve=0)
    original = tool._check

    def busy(name):
        with pytest.raises(MuseBusyError), _mutex(name):
            pytest.fail("acquired a protected mutex")

    def inspect(parts, *args):
        with ThreadPoolExecutor(1) as pool:
            for name in (r"Global\Strata.Muse.Launch.v1", r"Global\Strata.Muse.GgufIO.v1"):
                pool.submit(busy, name).result(timeout=5)
        for part in parts:
            with pytest.raises(PermissionError):
                part.path.read_bytes()
        if parts[0].path.suffix == ".pending":
            with pytest.raises(PermissionError):
                source.read_bytes()
        return original(parts, *args)

    monkeypatch.setattr(tool, "_check", inspect)
    manifest = split(source, folder, expected=sha, reserve=0)
    receipt = folder / "tiny.split.json"
    second = folder / manifest["shards"][1]["file"]
    with second.open("rb") as handle:
        with pytest.raises(MuseBusyError):
            verify(receipt, expected=sha)
        view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    with view:
        assert view[:4] == b"GGUF"
        with pytest.raises(MuseBusyError):
            verify(receipt, expected=sha)
    assert verify(receipt, expected=sha) == manifest
