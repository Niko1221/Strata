"""Exercise both GGUF shards without external model files."""
import hashlib
import struct

import pytest

from muse_moe4_split import GgufHeader, _encode_string as enc, restore, split


def make_model(path):
    names = ["token_embd.weight", "blk.0.ffn_up_exps.weight",
             "blk.0.attn_norm.weight", "blk.0.ffn_down_exps.weight"]
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(names), 2))
    data += enc("general.architecture") + struct.pack("<I", 8) + enc("muse-glimmer")
    data += enc("muse-glimmer.expert_count") + struct.pack("<II", 4, 4)
    for i, name in enumerate(names):
        data += enc(name) + struct.pack("<IQIQ", 1, 8, 0, i * 32)
    data += bytes(-len(data) % 32) + bytes(range(128))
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
        assert restore(receipt, dest, expected=sha, reserve=0) == sha
        assert dest.read_bytes() == data
        return
    part = receipt.with_suffix(".header") if damage == "header" else parts[damage]
    raw = part.read_bytes()
    part.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        restore(receipt, dest, expected=sha, reserve=0)
    assert not dest.exists()
