from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from muse_expert_probe import best_independent
from muse_q4_experts import BLOCKS, write_stack


def test_oracle():
    for k in range(1, 5):
        assert best_independent(np.eye(4), k) == pytest.approx(np.sqrt(1-k/4))
    assert best_independent(np.ones((4, 4)), 1) == pytest.approx(0)


@pytest.mark.parametrize("role", ["gate", "up"])
def test_rows(role):
    raw = np.arange(78*256*144, dtype=np.uint8).reshape(78, 256, 144)
    t = SimpleNamespace(role=role, dense=SimpleNamespace(offset=0), n_embd=256,
                        starts=(0, 5120, 10240, 15104), sizes=(5120, 5120, 4864, 4864),
                        stack_ff=5120)
    buf = BytesIO()
    write_stack(BytesIO(raw.tobytes()), buf, 0, t, 8192)
    result = np.frombuffer(buf.getvalue(), np.uint8).reshape(4, 20, 256, 144)
    assert not result[2:, 19].any()
    assert np.array_equal(np.concatenate([r[:b] for r,b in zip(result, BLOCKS)]), raw)


def test_down(tmp_path):
    raw = np.arange(2*78*144, dtype=np.uint8).reshape(2, 78, 144)
    raw[:, :, :4].view("<f2")[:] = [0.25, 0.5]
    src = tmp_path / "down"
    raw.tofile(src)
    t = SimpleNamespace(role="down", dense=SimpleNamespace(offset=0, nbytes=lambda: raw.nbytes),
                        n_embd=2)
    buf = BytesIO()
    with src.open("rb") as f:
        write_stack(f, buf, 0, t, 8192)
    result = np.frombuffer(buf.getvalue(), np.uint8).reshape(4, 2, 20, 144)
    assert not result[2:, :, 19].any()
    restored = np.concatenate([r[:, :b] for r,b in zip(result, BLOCKS)], axis=1)
    restored[:, :, :4].view("<f2")[:] *= 0.25
    assert np.array_equal(raw, restored)


def test_kl_strict(tmp_path):
    from muse_kl import compare
    a, b = tmp_path / "a", tmp_path / "b"
    np.array([0, 0, 0, 0], dtype="<f4").tofile(a)
    b.write_bytes(a.read_bytes())
    assert compare(a, b, 2)["passed"]
    np.array([0, 0, 0, np.log(3)], dtype="<f4").tofile(b)
    r = compare(a, b, 2)
    assert r["max_kl"] == pytest.approx(0.5 * np.log(4/3))
    assert not r["passed"] and r["exact_rows"] == 1
    np.array([1, 1, 0, 0], dtype="<f4").tofile(b)
    assert not compare(a, b, 2)["passed"]
    np.array([0, 0, 0, np.nan], dtype="<f4").tofile(b)
    with pytest.raises(ValueError):
        compare(a, b, 2)
    b.write_bytes(b"")
    with pytest.raises(ValueError):
        compare(a, b, 2)
