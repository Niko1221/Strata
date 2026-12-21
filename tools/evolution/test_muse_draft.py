"""Offline proposal content, leakage, coverage and correction tests."""
import json
import numpy as np
import pytest

import muse_draft_replay as replay
from muse_julietta_draft import (
    F, H, N, RECORD, VOCAB, arrays, build_priors, encode, features,
    metrics, priors, split_corpus,
)


def network():
    a = np.zeros((H, F), np.float32)
    a[0, 14] = 1
    a[1, 3] = 1
    a[2, 1] = 1
    b = np.zeros((1, H), np.float32)
    b[0, :3] = [1, 1, .25]
    return a, b


def test_private_split_and_no_future(tmp_path):
    file = tmp_path / "corpus"
    text = json.dumps({"split": "train", "ids": [2, 1]*5}) + "\n"
    file.write_text(text + text.replace("train", "holdout"))
    with pytest.raises(ValueError, match="duplicate"):
        split_corpus(file)
    file.write_text(text + json.dumps({"split": "holdout", "ids": [2, 8]*5}))
    train, held_out = split_corpus(file)
    table = build_priors(train)
    assert priors(table, 2)[1] == [(1, 1.)]
    a, x = features([2, 8, 2, 4], 3, [0], table)
    b, y = features([2, 8, 2, 9], 3, [0], table)
    assert a == b == [-1, 1, 8] and np.array_equal(x, y)
    with pytest.raises(ValueError, match="future"):
        features([2, 8, 2, 4], 3, [2], table)
    assert priors(table, 2)[1] == [(1, 1.)] and len(held_out) == 1


def test_file_and_validation(tmp_path):
    train = [[1, 2]*20]
    raw = encode(*network(), build_priors(train))
    assert len(raw) == 8 + 4*H*(F+1) + RECORD.size*N + 4
    file = tmp_path / "proposal.mgd"
    file.write_bytes(raw)
    net = replay.weights(file, train)
    assert replay.predict([1], net)[0] == [1, 2]*4
    assert replay.predict([1], net, vocab=256)[0] is None
    assert replay.predict([1], net, floor=1)[0] is None
    assert replay.predict([1, 2]*30, net, vocab=256)[0] == [2, 1]*4
    with pytest.raises(ValueError):
        replay.weights(file, [[1, 4]*20])
    for data in (raw[1:], raw + b"x", raw[:101] + bytes([raw[101] ^ 1]) + raw[102:]):
        file.write_bytes(data)
        with pytest.raises(ValueError):
            replay.weights(file, train)
    for ids in ([], [-1], [VOCAB]):
        with pytest.raises(ValueError):
            replay.predict(ids, net)


def test_proposals_consume_only_verified_and_one_correction():
    net = (*network(), build_priors([[1, 2]*20]))
    assert replay.replay([2, 1], [2, 7], net, 0)["scalar"] == 1
    miss = replay.replay([2, 1], [2, 7, 4, 5], net, 0)
    assert miss["histogram"][1] == 1 and miss["target_calls"] == 3
    match = replay.replay([2], [1, 2]*4+[1], net, 0)
    assert match["target_calls"] == 1 and match["histogram"][8] == 1
    qsa = replay.replay([2]*2051, [1, 2]*4+[1], net, 0)
    assert qsa["scalar"] >= 1
    assert replay.replay([2], [1], net, 0)["target_calls"] == 0


def test_mask_and_equal_count():
    train = [[1, 2]*20]
    x, target = arrays(train, build_priors(train), 1)
    result = metrics(x, target, *network())
    assert result["total"] == result["proposed"] == result["correct"] == 36
    assert result["history_at_equal_count"] == result["history_on_proposed"] == 36
    assert result["forced_correct"] == 36
    bad, b = network()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        encode(bad, b, {})


def test_equal_feature_rows_remain_tied():
    from muse_julietta_draft import infer, SLOTS
    rng = np.random.default_rng(76)
    x = np.tile(rng.random(F, dtype=np.float32), (SLOTS, 1))
    scores = infer(x, rng.random((H, F), dtype=np.float32), rng.random((1, H), dtype=np.float32))
    assert np.all(scores == scores[0]) and int(scores[1:].argmax()) == 0


def test_draft_counts():
    from muse_compare import draft_counts
    log = ("CUDA 1 Muse Julietta neural draft\n"
           "Muse Julietta draft: 4 attempts, 2 accepted for verification\n"
           "Muse history verification: 2 batches, 7 predictions delivered\n")
    assert draft_counts(log) == dict(attempts=4, batches=2, delivered=7, tokens_per_batch=3.5)
    for bad in ("", log.replace("2 batches", "3 batches"), log.replace("7 predictions", "17 predictions")):
        with pytest.raises(ValueError):
            draft_counts(bad)
