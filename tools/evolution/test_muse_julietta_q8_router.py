"""Synthetic checks only. No model, network, Julietta installation or GPU required."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

# The router and split tools use sibling imports and modify the search
# path themselves. Restore the entire list after isolated collection.
_saved_path = sys.path[:]
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import muse_julietta_q8_router as router
finally:
    sys.path[:] = _saved_path
    del _saved_path


class Blocks:
    """Tiny direct reader that invalidates previous read views on every read."""

    def __init__(self, data):
        self.data, self.length, self.pos = data, len(data), 0
        self.buf = bytearray(router.MIB)
        self.skips = []

    def skip_to(self, offset):
        assert self.pos < offset <= self.length and offset % router.MIB == 0
        self.skips.append((self.pos, offset))
        self.pos = offset

    def read_block(self):
        piece = self.data[self.pos:self.pos + router.MIB]
        self.pos += len(piece)
        self.buf[:len(piece)] = piece
        return memoryview(self.buf)[:len(piece)]


def test_forward_direct_reads_copy_live_views_and_skip_only_whole_blocks(monkeypatch):
    monkeypatch.setattr(router, "MIB", 8)
    raw = bytes(range(39))
    blocks = Blocks(raw)
    reader = router.ForwardReader(blocks, 512)
    a = reader.read_at(2, 3)
    b = reader.read_at(6, 5)
    c = reader.read_at(25, 11)
    assert (a, b, c) == (raw[2:5], raw[6:11], raw[25:36])
    assert blocks.skips == [(16, 24)]
    assert reader.physical == 31
    for start, count in ((35, 1), (36, 4), (36, 0)):
        with pytest.raises(ValueError):
            reader.read_at(start, count)


def test_stale_header_and_nonuniform_router_fail_closed():
    name = "blk.0.ffn_gate_inp.weight"
    t = SimpleNamespace(name=name, offset=0, dims=[1, 4], type_id=0)
    for header, weight, reason in [(b"no", 0.25, "header"), (b"ok", 0.125, "uniform")]:
        raw = header + np.full(4, weight, dtype="<f4").tobytes()
        with pytest.raises(ValueError, match=reason):
            router.read_layer(router.ForwardReader(Blocks(raw), 512), b"ok", [t], [])


def test_q8_signed_codes_signed_scale_and_truncation():
    raw = np.zeros((2, 34), "u1")
    raw[:, :2].view("<f2")[:, 0] = [-0.25, 0.5]
    raw[:, 2:6] = [0, 127, 128, 255]
    actual = router.q8_matrix(raw, 32)
    np.testing.assert_array_equal(actual[:, :4], [[0, -31.75, 32, 0.25], [0, 63.5, -64, -0.5]])
    with pytest.raises(ValueError):
        router.q8_matrix(raw.tobytes()[:-1], 32)
    raw[0, :2].view("<f2")[0] = np.inf
    with pytest.raises(ValueError, match="scale"):
        router.q8_matrix(raw, 32)


def synthetic(rng, *shape):
    assert shape[-1] == 32
    codes = rng.integers(-10, 11, shape, dtype=np.int8)
    raw = np.empty((*shape[:-1], 34), dtype="u1")
    raw[..., :2].view("<f2")[...] = 1 / 64
    raw[..., 2:] = codes.view("u1")
    return raw.tobytes(), codes.astype(np.float64) / 64


def linear(inputs, rows):
    return inputs @ rows.T


def test_length_one_grouped_attention_gating_residual_and_sandwich_norm():
    rng = np.random.default_rng(7)
    data = {}
    data["token_embd.weight"], emb = synthetic(rng, 5, 32)
    data["blk.0.attn_v.weight"], v = synthetic(rng, 16, 32)
    data["blk.0.attn_gate.weight"], z = synthetic(rng, 32, 32)
    data["blk.0.attn_output.weight"], out = synthetic(rng, 32, 32)
    for name in ("attn_norm", "post_attention_norm", "ffn_norm"):
        data[f"blk.0.{name}.weight"] = rng.uniform(0.2, 1.2, 32).astype("f4")

    def norm(x, eps=1e-5):
        return x / np.sqrt((x ** 2).mean(axis=1)[:, None] + eps)

    x = norm(emb)
    # The embedding and first pre-attention inputs each have their own RMSNorm.
    h = norm(x) * data["blk.0.attn_norm.weight"]
    # Two 8-wide KV heads, each shared by two query heads.
    a, b = np.split(h @ v.T, 2, axis=1)
    values = np.concatenate([a, a, b, b], axis=1)
    attended = (values / (1 + np.exp(-(h @ z.T)))) @ out.T
    x += norm(attended, 1e-8) * data["blk.0.post_attention_norm.weight"]
    expected = norm(x) * data["blk.0.ffn_norm.weight"]
    actual = router.ffn_input(data, linear, embd=32, head_dim=8)
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


def test_teacher_preserves_all_four_expert_slices_in_file_order():
    rng = np.random.default_rng(8)
    h = rng.normal(size=(7, 32)).astype("f4")
    data = {}
    data["blk.0.ffn_gate_exps.weight"], gate = synthetic(rng, 4, 32, 32)
    data["blk.0.ffn_up_exps.weight"], up = synthetic(rng, 4, 32, 32)
    data["blk.0.ffn_down_exps.weight"], down = synthetic(rng, 4, 32, 32)
    terms = []
    for e in range(4):
        g = h @ gate[e].T
        f = g / (1 + np.exp(-g)) * (h @ up[e].T)
        terms.append(np.log(np.linalg.norm(f @ down[e].T / 4, axis=1)))
    expected = np.stack(terms, axis=1)
    expected -= expected.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(router.teacher(h, data, linear, width=32), expected, atol=3e-6)


def test_stratified_sample_reproducible_and_holdout_excluded_from_fit():
    runs = router.sample_windows(513, 9)
    assert runs == router.sample_windows(513, 9)
    ids = [token for start, count in runs for token in range(start, start + count)]
    assert len(ids) == 513 and ids == sorted(set(ids))
    assert ids[0] >= 0 and ids[-1] < router.VOCAB
    h = np.eye(16, dtype="f4")
    y = np.tile(np.array([3, 1, -1, -3], "f4"), (16, 1))
    holdout = np.random.default_rng(7).permutation(16)[:4]
    y[holdout] *= -1

    def train(x, target):
        assert x.shape == (12, 16) and not x[:, holdout].any()
        assert np.all(target[:, 0] == 3)
        return np.repeat(target[:1].T, 16, axis=1)

    _, report = router.fit(h, y, 7, train)
    assert report["train"]["n"] == 12 and report["holdout"]["n"] == 4
    for method in ("router", "constant"):
        assert report["train"][method] == dict(top1=1.0, pairwise=1.0, mse=0.0)
        assert report["holdout"][method] == dict(top1=0.0, pairwise=0.0, mse=20.0)


def test_exact_native_order_only_sidecar_contract():
    w = np.arange(4 * 6656, dtype=">f4").reshape(6656, 4).T
    payload = router.encode(w)
    assert payload[:8] == b"MGJQ8001" and len(payload) == 106504
    np.testing.assert_array_equal(np.frombuffer(payload, "<f4", offset=8).reshape(4, 6656), w)
    for invalid in (w.T, np.zeros_like(w), np.full_like(w, np.nan)):
        with pytest.raises(ValueError):
            router.encode(invalid)
