"""Exercise the scorer with tiny independent STRLOGIT v1 captures."""
import math
import struct

import pytest

from compare_kv_logits import compare


FIXTURE = """{"prompt":[0,1],"targets":[1,0]}
{"prompt":[1],"targets":[]}
{"prompt":[1,0],"targets":[1,0]}
"""
INDEX = [
    "STRLOGIT request=0 prompt=9a691200c548b748 input=2 first_row=0 rows=2 forced=2",
    "STRLOGIT request=1 prompt=44bd2ad473ccf5e6 input=1 first_row=2 rows=0 forced=0",
    "STRLOGIT request=2 prompt=9a65ad00c545d5d2 input=2 first_row=2 rows=2 forced=2",
]


def dump(x, y):
    return struct.pack("<8sIIQ", b"STRLOGIT", 1, 2, 4) + b"".join(
        struct.pack("<QQIIff", 0, pos, target, 0, x, y)
        for pos, target in [(1, 1), (2, 0)] * 2)


@pytest.fixture
def pair(tmp_path):
    fixture, ref, stderr, test, log = [tmp_path / name for name in
                                      ("fixture.jsonl", "ref.bin", "ref.log", "test.bin", "test.log")]
    fixture.write_text(FIXTURE)
    for file in (stderr, log):
        file.write_text("other diagnostic\n" + "\n".join(INDEX) + "\n")
    ref.write_bytes(dump(10000, 10000))
    test.write_bytes(dump(0, math.log(3)))
    return fixture, ref, stderr, test, log, 2


def test_scores(pair):
    result = compare(*pair)
    assert result == pytest.approx(dict(requests=3, rows=4, vocab=2, ref_ppl=2,
                                        test_ppl=4 / math.sqrt(3), top1_percent=0,
                                        mean_kl=math.log(4 / 3) / 2, max_kl=math.log(4 / 3) / 2))
    pair[3].write_bytes(pair[1].read_bytes())
    same = compare(*pair)
    assert same["top1_percent"] == 100 and same["mean_kl"] == 0


@pytest.mark.parametrize("lines", [
    INDEX[:2], INDEX + INDEX[:1], INDEX[::-1], [INDEX[0], INDEX[0], INDEX[2]],
    [INDEX[0].replace("9a691200c548b748", "9a65ad00c545d5d2"), *INDEX[1:]],
    [INDEX[0].replace("input=2", "input=1"), *INDEX[1:]],
    [INDEX[0].replace("forced=2", "forced=1"), *INDEX[1:]],
    [INDEX[0], INDEX[1].replace("rows=0", "rows=1"), INDEX[2]],
    [*INDEX[:2], INDEX[2].replace("first_row=2", "first_row=0")],
])
def test_wrong_requests_even_if_logs_match(pair, lines):
    for log in (pair[2], pair[4]):
        log.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="request"):
        compare(*pair)


@pytest.mark.parametrize("offset", [0, 8, 12, 16, 24, 32, 40, 44, 64])
def test_corrupt_header_or_row(pair, offset):
    data = bytearray(pair[3].read_bytes())
    data[offset] ^= 1
    pair[3].write_bytes(data)
    with pytest.raises(ValueError, match="header|row"):
        compare(*pair)


@pytest.mark.parametrize("data", [
    b"", dump(1, 2)[:-1], dump(1, 2) + b"x", dump(math.nan, 0), dump(0, math.inf),
])
def test_bad_reference(pair, data):
    pair[1].write_bytes(data)
    with pytest.raises(ValueError, match="header|nonfinite"):
        compare(*pair)


@pytest.mark.parametrize("fixture", [
    "", '{"prompt":[1],"targets":[]}', '{"prompt":[],"targets":[1]}',
    '{"prompt":[true],"targets":[1]}', '{"prompt":[0],"targets":[2]}',
])
def test_invalid_fixture(pair, fixture):
    pair[0].write_text(fixture)
    with pytest.raises(ValueError, match="no forced|empty prompt|invalid token"):
        compare(*pair)


@pytest.mark.parametrize("key", ["prompt", "targets"])
def test_duplicate_fixture_key(pair, key):
    pair[0].write_text(FIXTURE.replace("{", f'{{"{key}":[1],', 1))
    with pytest.raises(ValueError, match="duplicate fixture key"):
        compare(*pair)
