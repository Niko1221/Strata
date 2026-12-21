from muse_practical import assess


GOOD = """def parking_fee(minutes):
    if minutes < 0:
        return -1
    days = minutes // 1440
    tail = minutes % 1440
    due = (tail + 14) // 30 * 200
    if due > 1500:
        due = 1500
    return days * 1500 + due"""


def test_tariff():
    good = GOOD
    assert assess("python", good) == {"tests_passed": 22, "tests": 22}
    assert assess("python", good.replace("+ 14", "+ 15"))["tests_passed"] < 22
    assert "check_error" in assess("python", "def parking_fee(x): return open(x)")
    assert "check_error" in assess("python", "def parking_fee(x): return x ** x")


def test_artifacts():
    assert assess("pelican", "<svg><circle/></svg>")["svg_root"]
    assert "check_error" in assess("pelican", "<svg>")
    comment = '<svg xmlns="http://www.w3.org/2000/svg"><!-- Background --><rect/></svg>'
    assert assess("pelican", comment)["elements"] == 2
    for invalid in ("<!DOCTYPE svg><svg/>", '<!ENTITY x "text"><svg/>',
                    "<svg><![CDATA[hello]]></svg>", "<svg><!-- unclosed</svg>",
                    '<!-- comment --><!DOCTYPE svg [<!ENTITY x "text">]><svg>&x;</svg>'):
        assert "check_error" in assess("pelican", invalid)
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


def test_arithmetic_requires_a_correct_answer():
    assert assess("arithmetic_ja", "2\n")["correct"]
    for answer in ("", "12", "2+2", "}{bbin", "two"):
        assert not assess("arithmetic_ja", answer)["correct"]


def test_publication_rejects_matching_bad_answers(tmp_path, monkeypatch):
    import json
    import pytest
    import publish_muse_moe4 as upload
    receipt = dict(dense="a", candidate="b", engine="c", qsa_sha256=None)
    (tmp_path / "sha256.json").write_text(json.dumps(dict(dense="a", moe="b", engine="c", qsa=None)))
    monkeypatch.setattr(upload, "prompt_parity", lambda *a: dict(passed=True, max_kl=0))
    for name, text in (("arithmetic_ja", "junk"), ("python", "def parking_fee(x): return 0"),
                       ("pelican", "<svg/>"), ("pagoda", "<html><script></script></html>")):
        for arm in ("dense", "moe"):
            (tmp_path / f"{arm}-{name}.txt").write_text(text)
    with pytest.raises(ValueError, match="arithmetic"):
        upload.practical_evidence(tmp_path, receipt)
    with pytest.raises(ValueError, match="configuration"):
        upload.practical_evidence(tmp_path, dict(receipt, engine="other"))
    for arm in ("dense", "moe"):
        (tmp_path / f"{arm}-arithmetic_ja.txt").write_text("2")
        (tmp_path / f"{arm}-python.txt").write_text(GOOD)
    scores = upload.practical_evidence(tmp_path, receipt)
    assert scores["python"]["tests_passed"] == 22
    assert scores["pelican"]["visual_review"] == "pending"
    (tmp_path / "moe-arithmetic_ja.txt").write_text("3")
    with pytest.raises(ValueError, match="different"):
        upload.practical_evidence(tmp_path, receipt)
