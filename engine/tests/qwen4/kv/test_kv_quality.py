"""CPU-only checks for the long retrieval probe. No real pack or GPU required."""
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import kv_quality as quality
from kv_parity import Invalid


def record(pos, rows):
    data = np.array(rows, dtype="<f4")
    return struct.pack("<iiiiq", 0x53474F4C, *data.shape, 0, pos) + data.tobytes()


def test_full_vocabulary_kl_orientation_and_extreme_logits():
    p = np.log([0.75, 0.25])
    q = np.log([0.5, 0.5])
    huge = np.array([10000., -20000.])
    result = quality.compare([p, huge], [q, huge], [0, 1])
    expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert result["rows"][0]["kl_nats"] == pytest.approx(expected)
    assert result["rows"][1]["kl_nats"] == 0
    assert result["rows"][1]["candidate_nll"] == 30000
    assert result["mean_kl_nats"] == pytest.approx(expected / 2)


@pytest.mark.parametrize("bad", [[], [np.array([1., 2., 3.])], [np.array([0., np.inf])]])
def test_unmatched_logits_fail(bad):
    with pytest.raises(Invalid):
        quality.compare([np.array([0., 1.])], bad, [0])


def test_only_fresh_row_at_exact_position(tmp_path):
    path = tmp_path / "dump"
    stale = record(42, [[1, 2]])
    path.write_bytes(stale + record(39, [[1, 1]]) + record(41, [[3, 4], [5, 6]]))
    assert quality.last_row(path, len(stale), 43, 2).tolist() == [5, 6]
    with pytest.raises(Invalid):
        quality.last_row(path, 0, 43, 2)  # Ambiguous positions.


@pytest.mark.parametrize("bad", [b"", b"x", record(41, [[1, 2]]), record(42, [[1, 2]])[:-1],
                                 record(42, [[1, np.nan]]), record(42, [[1]])])
def test_invalid_dump_is_not_a_measurement(tmp_path, bad):
    path = tmp_path / "dump"
    offset = record(42, [[1, 2]])
    path.write_bytes(offset + bad)
    with pytest.raises(Invalid):
        quality.last_row(path, len(offset), 43, 2)


class FakeTokenizer:
    ids = {"<|im_end|>": 0}
    tokens = list(range(128))

    def encode(self, text, parse_special=False):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_deterministic_needle_depth_and_length():
    template = SimpleNamespace(render=lambda msgs, **kwargs: msgs[0]["content"])
    tok = FakeTokenizer()
    early = quality.workload(tok, template, 4096, 0.1, 739)
    late = quality.workload(tok, template, 4096, 0.9, 739)
    assert early == quality.workload(tok, template, 4096, 0.1, 739)
    assert len(early[0]) == len(late[0]) == 4096
    for ids, label, target in (early, late):
        assert tok.decode(ids).count(label) == 1
        assert tok.decode(target[:-1]) == label and target[-1] == 0
    assert tok.decode(early[0]).index(early[1]) < tok.decode(late[0]).index(late[1])


@pytest.mark.parametrize("generated,finish,hit", [("AC", "stop", False), ("AB", "stop", True),
                                               ("AB", "length", False), ("ABC", "stop", False)])
def test_forced_positions_do_not_follow_free_prediction(monkeypatch, tmp_path, generated, finish, hit):
    dump = tmp_path / "dump"
    sent = []

    class Engine:
        logs = []

        def ready(self):
            return {}

        def stats(self):
            return {}

        def close(self, ok):
            assert ok

    def reply(engine, prefix, limit, pin):
        sent.append(prefix[256:])
        assert pin == 128
        if limit > 1:
            dump.write_bytes(record(255, [[0] * 128]))
            return FakeTokenizer().encode(generated) + [0], finish
        with dump.open("ab") as f:
            f.write(record(len(prefix) - 1, [[0, 1] + [0] * 126]))
        return [1], "length"

    monkeypatch.setattr(quality.kv, "command", lambda *args: ([], {}, {}))
    monkeypatch.setattr(quality.kv, "Engine", lambda *args: Engine())
    monkeypatch.setattr(quality.kv, "check_info", lambda *args: None)
    monkeypatch.setattr(quality.kv, "check_stats", lambda *args: [])
    monkeypatch.setattr(quality, "generate", reply)
    job = ([10] * 256, "AB", [65, 66, 0])
    case = SimpleNamespace(exe=None, timeout=1, decode=32)
    result, rows = quality.measure(case, {}, "int8", FakeTokenizer(), job, dump)
    assert result["exact"] is hit
    assert sent == [[], [], [65], [65, 66]]
    assert len(rows) == 3


@pytest.mark.parametrize("done", ["DONE 1 16 1 1 nonfinite 0 0 0 0 0 0 0 0 16",
                                 "DONE 1 16 1 1 length 0 0 0 0 0 0 0 0 15",
                                 "DONE 1 16 1 1 length 0 1 0 0 0 0 0 0 16"])
def test_reject_bad_native_evidence(done):
    events = iter([(0, ["T", "4"]), (1, done.split())])
    engine = SimpleNamespace(begin=lambda: None, send=lambda cmd: None, read=lambda: next(events))
    with pytest.raises(Invalid):
        quality.generate(engine, [1] * 16, 1, 8)
