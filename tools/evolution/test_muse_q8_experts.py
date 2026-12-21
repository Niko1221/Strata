"""Small pure-data tests for Q8_0 conversion. No Hub or model required."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pytest

import muse_q8_experts as q


def test_preserves_every_q8_value_and_scale_with_real_expert_width():
    # A row holds four 4,992-wide expert fragments. Positive, negative and
    # subnormal FP16 scales, signed zeros, edge codes and distinct rows.
    x = np.random.default_rng(4).integers(0, 256, (9, 4, 156, 34), dtype=np.uint8)
    scales = x[..., :2].view("<f2")
    scales[:] = np.resize(np.array([0., -0., 2**-24, -0.125, 0.0625, 0.001], "<f2"), scales.shape)
    y = np.frombuffer(q.down(x, n_embd=9), "u1").reshape(4, 9, 156, 34)
    for expert in range(4):
        np.testing.assert_array_equal(y[expert, ..., 2:], x[:, expert, :, 2:])
        np.testing.assert_array_equal(y[expert, ..., :2].view("<f2").astype(float),
                                      4*scales[:, expert].astype(float))
    assert q.down(y, n_embd=9, inverse=True).tobytes() == x.tobytes()


def test_rejects_overflow_nonfinite_truncation_and_unaligned_experts():
    for scale in (np.inf, np.nan, 17000.0):
        x = np.zeros((4, 34), dtype="u1")
        x[:, :2].view("<f2")[:] = scale
        with pytest.raises((FloatingPointError, ValueError)):
            q.down(x, 1, 32)
    with pytest.raises(ValueError):
        q.down(bytes(135), 1, 32)
    with pytest.raises(ValueError):
        q.down(bytes(136), 1, 33)
    with pytest.raises(ValueError):
        q.plan(b"GGUF")


def test_ranges_reassemble_in_order_across_arbitrary_tensor_boundaries():
    data = bytes(range(200))
    with mock.patch.object(q, "fetch", side_effect=lambda a, b: data[a:b]), ThreadPoolExecutor(3) as pool:
        r = q.Ranges(pool, 3, start=1, end=len(data), step=18)
        for n, lo in ((2, 1), (30, 3), (166, 33), (1, 199)):
            assert b"".join(r.take(n)) == data[lo:lo+n]
        assert r.pos == 200
        with pytest.raises(EOFError):
            b"".join(r.take(1))


def test_output_readback_rejects_modified_router_and_scale():
    from dense_to_moe_gguf import PlannedTensor, uniform_router_bytes
    import io
    h, dense = b"test header", b"source header"
    x = np.zeros((4, 34), dtype="u1")
    x[:, :2].view("<f2")[:] = -0.25
    router = uniform_router_bytes(1, 4)
    expected = hashlib.sha256(dense + x.tobytes()).hexdigest()
    layout = [PlannedTensor("r", [1, 4], 0, n_embd=1, role="router"),
              PlannedTensor("down", [32, 1, 4], 8, n_embd=1, role="down", offset=len(router), stack_ff=32)]
    buf = h + router + q.down(x, 1, 32).tobytes()

    class TestReader(io.BytesIO):
        @property
        def pos(self):
            return self.tell()

    with mock.patch.object(q, "DIGEST", expected):
        f = TestReader(buf)
        f.size = len(buf)
        assert q.verify(f, dense, h, layout, len(buf), False) == hashlib.sha256(buf).hexdigest()
        for pos in (0, len(h), len(h)+len(router), -1):
            bad = bytearray(buf)
            bad[pos] ^= 1
            f = TestReader(bad)
            f.size = len(buf)
            with pytest.raises(ValueError):
                q.verify(f, dense, h, layout, len(buf), False)


def test_xet_reader_rejects_missing_and_surplus_bytes():
    reader = q.XetReader([b"", b"xy", b"abcd", b"123", b""], 211)
    assert b"".join(reader.take(5)) == b"xyabc"
    assert reader.pos == 216
    assert b"".join(reader.take(4)) == b"d123"
    reader.finish()
    with pytest.raises(EOFError):
        b"".join(reader.take(1))
    with pytest.raises(ValueError):
        q.XetReader([b"unexpected"], 0).finish()


@pytest.mark.skipif(q.os.name != "nt", reason="exclusive Windows direct I/O")
def test_resume_preserves_unaligned_prefix_and_refuses_complete_file(tmp_path):
    from contextlib import ExitStack
    from dense_to_moe_gguf import PlannedTensor
    from muse_digest import direct_blocks
    dest = tmp_path / "fixture.gguf"
    path = q._pending(dest)
    h = b"h" * (q.MIB + 384)
    t = [PlannedTensor("a", [128], 0), PlannedTensor("b", [q.MIB], 0, offset=512)]
    a = bytes(range(256))*2
    b = b"z" * (q.MIB*4)
    path.write_bytes((h + a + b"?"*q.MIB)[:2*q.MIB])
    with ExitStack() as stack:
        f = q._Stream(stack, path, 128, resume_staging=True)
        sha = hashlib.sha256()
        index, pos = q.resume_prefix(f, h, t, sha)
        assert index == 1 and pos == q.HEADER_SIZE + len(a)
        assert sha.digest() == hashlib.sha256(a).digest()
        f.write(b)
        f.finish()
        assert f.read(f.size) == h+a+b
        f.rename_to(dest)
    with pytest.raises(ValueError):
        with direct_blocks(dest, resume_staging=True):
            pytest.fail("accepted final file")
    assert dest.read_bytes() == h+a+b
