from muse_practical import assess


def test_tariff():
    good = """def parking_fee(minutes):
    if minutes < 0:
        return -1
    days = minutes // 1440
    tail = minutes % 1440
    due = (tail + 14) // 30 * 200
    if due > 1500:
        due = 1500
    return days * 1500 + due"""
    assert assess("python", good) == {"tests_passed": 22, "tests": 22}
    assert assess("python", good.replace("+ 14", "+ 15"))["tests_passed"] < 22
    assert "check_error" in assess("python", "def parking_fee(x): return open(x)")
    assert "check_error" in assess("python", "def parking_fee(x): return x ** x")


def test_artifacts():
    assert assess("pelican", "<svg><circle/></svg>")["svg_root"]
    assert "check_error" in assess("pelican", "<svg>")
    assert not assess("pagoda", "<html>")["closed_html"]
    assert assess("pagoda", "<html><script></script></html>")["visual_review"] == "pending"


def test_shared_index(tmp_path, monkeypatch):
    import pytest
    import muse_practical as bench
    a, b = tmp_path / "dense" / "a", tmp_path / "moe" / "b"
    a.parent.mkdir()
    b.parent.mkdir()
    assert bench.shared_index(a, b, None) == "off"
    ix = a.parent / "muse.qsa"
    ix.write_bytes(b"ok")
    monkeypatch.setattr(bench, "QSA_SHA", bench.digest(ix))
    assert bench.shared_index(a, b, None) == str(ix.resolve())
    (b.parent / "muse.qsa").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="QSA digest"):
        bench.shared_index(a, b, None)
    assert bench.shared_index(a, b, "off") == "off"


def test_practical_logits(tmp_path):
    import pytest
    import struct
    from muse_practical import prompt_parity
    rows = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
    (tmp_path / "dense.f32").write_bytes(rows)
    other = tmp_path / "moe.f32"
    other.write_bytes(rows)
    assert prompt_parity(tmp_path, "moe", range(3), 2)["passed"]
    other.write_bytes(rows[:-4] + struct.pack("<f", 7))
    result = prompt_parity(tmp_path, "moe", range(3), 2)
    assert result["exact_rows"] == 2 and result["mean_kl"] > 0
    assert result["kl_by_prompt"][0] == result["kl_by_prompt"][1] == 0
    assert result["kl_by_prompt"][2] > 0
    with pytest.raises(ValueError, match="prompt count"):
        prompt_parity(tmp_path, "moe", range(2), 2)


def test_bad_input_blocks_inference(tmp_path):
    from types import SimpleNamespace
    import pytest
    from muse_practical import identities
    damaged = tmp_path / "bad.gguf"
    damaged.write_bytes(bytes(32))
    with pytest.raises(ValueError, match="dense digest mismatch"):
        identities(SimpleNamespace(dense=damaged, moe=damaged))
