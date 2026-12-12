"""pytest for q4_bridge_train.py (Strata Cache Bridge calibration + `.strata-bridge` exporter).

The C++ cross-checks (C++ writes the golden file, C++ loads a Python-exported bridge) run when STRATA_Q4_BRIDGE_TEST_EXE
names a built test_q4_cache_bridge; the pinned golden size/CRC test runs everywhere.  The torch gradient check is skipped
without torch.  Measured numbers are printed (pytest -s shows them)."""
import dataclasses
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4_bridge_train as q  # noqa: E402

EXE = os.environ.get("STRATA_Q4_BRIDGE_TEST_EXE", "")
needs_exe = pytest.mark.skipif(not EXE or not Path(EXE).is_file(), reason="STRATA_Q4_BRIDGE_TEST_EXE not set to a built test_q4_cache_bridge")


# ---- container ------------------------------------------------------------------------------------------------------------
def test_golden_layout_pinned():
    b = q.serialize(q.golden_bridge())
    assert len(b) == q.GOLDEN_BYTES
    assert zlib.crc32(b) == q.GOLDEN_CRC32
    # field positions shared with strata_bridge_file.hpp
    assert b[0:8] == b"STRATABR"
    assert struct.unpack_from("<IIII", b, 8) == (1, 512, 160, 38)
    index_offset, data_offset, file_bytes = struct.unpack_from("<QQQ", b, 24)
    assert (index_offset, data_offset % 64, file_bytes) == (512, 0, len(b))
    assert struct.unpack_from("<III", b, 448) == (64, 6, 3)   # alignment, token_dim, l0_dim
    assert b[512:512 + 9] == b"qsa.0.wk\0"
    assert struct.unpack_from("<II", b, 512 + 64) == (q.DTYPE_BF16, 2)
    print(f"golden: {len(b)} bytes, crc32 {zlib.crc32(b):08x}")


def test_roundtrip_and_semantics(tmp_path):
    bf = q.golden_bridge()
    p = tmp_path / "g.strata-bridge"
    q.write_bridge(str(p), bf)
    back = q.load_bridge(str(p))
    q.validate_semantics(back)
    assert back.src == bf.src and back.dst == bf.dst and back.flags == bf.flags
    for a, b in zip(bf.tensors, back.tensors):
        assert a.name == b.name and a.dtype == b.dtype
        want = q.bf16_to_f32(q.f32_to_bf16(a.data)) if a.dtype == q.DTYPE_BF16 else a.data
        assert np.array_equal(want.reshape(b.data.shape), b.data)


def _refresh_crc(b: bytearray) -> None:
    n = struct.unpack_from("<I", b, 20)[0]
    struct.pack_into("<I", b, 48, 0)
    struct.pack_into("<I", b, 48, zlib.crc32(bytes(b[512:512 + 160 * n]), zlib.crc32(bytes(b[:512]))))


def test_corruption_refused():
    good = q.serialize(q.golden_bridge())
    cases = {"truncated by 1": good[:-1], "half": good[: len(good) // 2], "header only": good[:300], "trailing": good + b"\0"}
    b = bytearray(good); b[0] ^= 1; cases["magic"] = bytes(b)
    b = bytearray(good); b[8] = 2; cases["version"] = bytes(b)
    b = bytearray(good); b[-1] ^= 1; cases["payload flip"] = bytes(b)
    b = bytearray(good); b[70] ^= 1; cases["header flip"] = bytes(b)
    b = bytearray(good); struct.pack_into("<Q", b, 512 + 160 + 120, 8); _refresh_crc(b); cases["misaligned"] = bytes(b)
    b = bytearray(good); struct.pack_into("<Q", b, 512 + 128, 12); _refresh_crc(b); cases["nbytes"] = bytes(b)
    refused = 0
    for name, data in cases.items():
        with pytest.raises(q.BridgeFormatError):
            q.parse(data)
        refused += 1
    bad = q.golden_bridge()
    bad.tensors.pop()
    with pytest.raises(q.BridgeFormatError):
        q.validate_semantics(bad)
    print(f"{refused}/{len(cases)} corrupt files refused")


@needs_exe
def test_cpp_golden_bytes_equal_python(tmp_path):
    p = tmp_path / "cpp_golden.strata-bridge"
    r = subprocess.run([EXE, "--write-golden", str(p)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert p.read_bytes() == q.serialize(q.golden_bridge())
    print(r.stdout.strip())


@needs_exe
def test_cpp_loads_python_export(tmp_path):
    p = tmp_path / "demo.strata-bridge"
    bf = q.demo(str(p))
    r = subprocess.run([EXE, "--load", str(p)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.startswith("OK"), r.stdout + r.stderr
    total = sum(float(np.asarray(t.data, np.float64).sum()) for t in q.load_bridge(str(p)).tensors)
    cpp_sum = float(r.stdout.strip().split("sum=")[1])
    assert abs(cpp_sum - total) <= 1e-3 * max(1.0, abs(total))
    # and a corrupted export is refused by C++
    b = bytearray(p.read_bytes()); b[-3] ^= 0x40
    p.write_bytes(bytes(b))
    r2 = subprocess.run([EXE, "--load", str(p)], capture_output=True, text=True, timeout=60)
    assert r2.returncode != 0 and "REFUSED" in r2.stdout
    print(r.stdout.strip(), "|", r2.stdout.strip(), f"| {len(bf.tensors)} tensors")


def test_depth_matching_matches_cpp():
    # test_q4_cache_bridge prints the same table ("pairing rules + depth matching")
    assert [q.depth_matched_layers(l, 12, 10, 2) for l in range(12)] == [
        [0, 1], [1, 0], [1, 2], [2, 3], [3, 4], [4, 3], [5, 4], [6, 5], [6, 7], [7, 8], [8, 9], [9, 8]]
    assert [q.depth_matched_layers(l, 36, 30, 1)[0] for l in (0, 1, 17, 34, 35)] == [0, 1, 14, 28, 29]
    assert all(q.depth_matched_layers(l, 10, 10, 2)[0] == l for l in range(10))


# ---- Stage 1 ----------------------------------------------------------------------------------------------------------------
def test_ridge_recovers_planted_qsa_map():
    """K/V map through the real pipeline: rotated source keys -> analytic un-rotation at positions up to 2^20 ->
    [K_s1 || K_s2 || e_T(id)] -> ridge; recovers the planted W, b."""
    rng = np.random.default_rng(1)
    T, kv, tok, out = 3000, 64, 16, 48
    pos = rng.integers(0, 1 << 20, T)
    c, s = q.rope_cos_sin(pos, 16, 1e7)
    src_unrot = [rng.normal(size=(T, kv)) for _ in range(3)]
    src_rot = [q.rope_apply(x.reshape(T, 2, 32), c, s, 16).reshape(T, kv) for x in src_unrot]
    emb = rng.normal(size=(T, tok))
    unrot = [q.rope_apply(x.reshape(T, 2, 32), c, s, 16, inverse=True).reshape(T, kv) for x in src_rot]
    assert max(np.abs(a - b).max() for a, b in zip(unrot, src_unrot)) < 1e-9
    X = q.qsa_inputs(unrot, 1, 3, 2, emb)
    W = rng.normal(size=(out, X.shape[1])) / np.sqrt(X.shape[1])
    b = rng.normal(size=out)
    Y = X @ W.T + b + 1e-3 * rng.normal(size=(T, out))
    Wf, bf = q.ridge_fit(X, Y, lam=1e-6)
    ew = np.linalg.norm(Wf - W) / np.linalg.norm(W)
    eb = np.abs(bf - b).max()
    print(f"ridge: rel|W err| {ew:.2e}, max|b err| {eb:.2e}")
    assert ew < 1e-3 and eb < 1e-3


def test_bilinear_ridge_recovers_planted_ab():
    rng = np.random.default_rng(2)
    rows = []
    for V in (2, 3):
        A = np.eye(128)[None] + 0.3 * rng.normal(size=(V, 128, 128)) / np.sqrt(128)
        B = np.eye(128)[None] + 0.3 * rng.normal(size=(V, 128, 128)) / np.sqrt(128)
        X = rng.normal(size=(32, V, 128, 128))
        Y = q.bilinear_apply(X, A, B)
        Xt = rng.normal(size=(4, V, 128, 128))
        Yt = q.bilinear_apply(Xt, A, B)
        hist = []
        A2, B2 = q.bilinear_ridge(X, Y, passes=2, lam=1e-6, history=hist)
        e2 = q.bilinear_rel_error(Xt, Yt, A2, B2)
        hist16 = []
        A16, B16 = q.bilinear_ridge(X, Y, passes=16, lam=1e-6, history=hist16)
        e16 = q.bilinear_rel_error(Xt, Yt, A16, B16)
        rows.append(f"VPK_src={V}: held-out rel err 2 passes {e2:.3e}, 16 passes {e16:.3e} (train {hist16[0]:.2e} -> {hist16[-1]:.2e})")
        assert all(b <= a * 1.0001 for a, b in zip(hist16, hist16[1:])), "alternating ridge must not increase the error"
        assert e2 < 0.2 and e16 < 0.02
    print("bilinear: " + "; ".join(rows))


def test_gdn_layer_fit_is_pairing_invariant():
    rng = np.random.default_rng(3)
    hk, hv_s, hv_t, d = 2, 4, 6, 8
    phys = rng.normal(size=(16, hv_s, d, d))
    tgt = rng.normal(size=(16, hv_t, d, d))
    grouped = q.canonical_states(phys, hk, "grouped")
    # the same logical heads stored in the GGUF order: physical vh = v * hk + qh
    tiled_phys = np.empty_like(phys)
    for qh in range(hk):
        for v in range(hv_s // hk):
            tiled_phys[:, v * hk + qh] = phys[:, qh * (hv_s // hk) + v]
    tiled = q.canonical_states(tiled_phys, hk, "tiled")
    assert np.array_equal(grouped, tiled)
    tc = q.canonical_states(tgt, hk, "grouped")
    A1, B1 = q.fit_gdn_layer(grouped, tc)
    A2, B2 = q.fit_gdn_layer(tiled, tc)
    assert A1.shape == (hk, 3, 2, d, d) and np.array_equal(A1, A2) and np.array_equal(B1, B2)


def _indexer_world(seed=4, T=2048, d_in=48, idx=32, nq=48, rope=16):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, d_in))
    P_true = rng.normal(size=(idx, d_in)) / np.sqrt(d_in)
    c_true = 0.1 * rng.normal(size=idx)
    gamma = 1 + 0.1 * rng.normal(size=idx)
    native = q.pool_indexer(X @ P_true.T + c_true, gamma, 1e-6, rope, 1e7, f16=False)
    nb = native.shape[0]
    needle_blocks = rng.integers(0, nb, nq)
    Q = native[needle_blocks] + 1.0 * rng.normal(size=(nq, idx))   # needle-seeking queries
    return X, Q, native, gamma, needle_blocks, P_true, c_true


def test_kl_fit_lowers_kl_and_keeps_needles():
    X, Q, native, gamma, needles, _, _ = _indexer_world()
    P, c, hist = q.kl_fit_indexer(X, Q, native, gamma, rope_dims=16, tau=2.0, steps=300, lr=2e-2, seed=0)
    pred = q.pool_indexer(X @ P.astype(np.float64).T + c, gamma, 1e-6, 16, 1e7, f16=False)

    def retained(keys, k=16):
        sc = Q @ keys.T
        return float(np.mean([(sc[i] > sc[i, n]).sum() < k for i, n in enumerate(needles)]))

    r_nat, r_pred = retained(native), retained(pred)
    print(f"KL fit: {hist[0]:.4f} -> {hist[-1]:.4f} over 300 Adam steps; needle top-16 of {native.shape[0]} blocks: native {100 * r_nat:.1f}%, "
          f"predicted {100 * r_pred:.1f}%")
    assert hist[-1] < 0.25 * hist[0]
    assert r_pred >= r_nat - 0.05


def test_kl_gradient_matches_finite_differences():
    X, Q, native, gamma, _, _, _ = _indexer_world(T=256, d_in=12, idx=8, nq=6, rope=4)
    rng = np.random.default_rng(9)
    nb = X.shape[0] // 4
    Xbar = X[: nb * 4].reshape(nb, 4, -1).mean(axis=1)
    cos, sin = q.rope_cos_sin(4 * np.arange(nb), 4, 1e7)
    p = q._softmax(Q @ native.T)
    P = rng.normal(size=(8, 12)) * 0.3
    c = rng.normal(size=8) * 0.1
    _, gP, gc = q.indexer_kl(P, c, Xbar, Q, p, gamma, 1e-6, cos, sin, 4, 1.0)
    h, worst = 1e-6, 0.0
    for (i, j) in [(0, 0), (3, 5), (7, 11)]:
        Pp, Pm = P.copy(), P.copy()
        Pp[i, j] += h
        Pm[i, j] -= h
        fd = (q.indexer_kl(Pp, c, Xbar, Q, p, gamma, 1e-6, cos, sin, 4, 1.0, grad=False)[0] -
              q.indexer_kl(Pm, c, Xbar, Q, p, gamma, 1e-6, cos, sin, 4, 1.0, grad=False)[0]) / (2 * h)
        worst = max(worst, abs(fd - gP[i, j]) / max(1e-8, abs(fd)))
    cp, cm = c.copy(), c.copy()
    cp[2] += h
    cm[2] -= h
    fd = (q.indexer_kl(P, cp, Xbar, Q, p, gamma, 1e-6, cos, sin, 4, 1.0, grad=False)[0] -
          q.indexer_kl(P, cm, Xbar, Q, p, gamma, 1e-6, cos, sin, 4, 1.0, grad=False)[0]) / (2 * h)
    worst = max(worst, abs(fd - gc[2]) / max(1e-8, abs(fd)))
    print(f"KL gradient vs central differences: worst rel err {worst:.2e}")
    assert worst < 1e-4


def test_kl_gradient_matches_torch():
    torch = pytest.importorskip("torch")
    X, Q, native, gamma, _, _, _ = _indexer_world(T=256, d_in=12, idx=8, nq=6, rope=4)
    nb = X.shape[0] // 4
    Xbar = X[: nb * 4].reshape(nb, 4, -1).mean(axis=1)
    cos, sin = q.rope_cos_sin(4 * np.arange(nb), 4, 1e7)
    p = q._softmax(Q @ native.T)
    rng = np.random.default_rng(10)
    P = rng.normal(size=(8, 12)) * 0.3
    c = rng.normal(size=8) * 0.1
    kl, gP, gc = q.indexer_kl(P, c, Xbar, Q, p, gamma, 1e-6, cos, sin, 4, 1.0)
    tP = torch.tensor(P, requires_grad=True, dtype=torch.float64)
    tc = torch.tensor(c, requires_grad=True, dtype=torch.float64)
    m = torch.tensor(Xbar) @ tP.T + tc
    n = torch.tensor(gamma) * m / torch.sqrt((m * m).mean(dim=1, keepdim=True) + 1e-6)
    a, z = n[:, :2], n[:, 2:4]
    C, S = torch.tensor(cos), torch.tensor(sin)
    k = torch.cat([a * C - z * S, a * S + z * C, n[:, 4:]], dim=1)
    logq = torch.log_softmax(torch.tensor(Q) @ k.T, dim=1)
    tp = torch.tensor(p)
    tkl = (tp * (torch.log(tp) - logq)).sum() / Q.shape[0]
    tkl.backward()
    assert abs(float(tkl.detach()) - kl) < 1e-10
    assert np.allclose(tP.grad.numpy(), gP, rtol=1e-8, atol=1e-12) and np.allclose(tc.grad.numpy(), gc, rtol=1e-8, atol=1e-12)


# ---- Stage 2 ----------------------------------------------------------------------------------------------------------------
def test_stage2_hook_runs_on_synthetic_continuation():
    """A stand-in for 'target continuation logits from a translated cache': logits = H W, distilled toward the native
    logits H W* with forward KL on random batches (the callback owns the forward passes; the hook owns the optimizer)."""
    rng = np.random.default_rng(5)
    H = rng.normal(size=(4096, 24))
    W_star = rng.normal(size=(24, 40)) / 3
    params = {"W": np.zeros((24, 40))}

    def loss_and_grad(p, step):
        idx = np.random.default_rng(step).integers(0, H.shape[0], 8 * 16)   # batch = 8 sequences x 16 positions
        h = H[idx]
        pt = q._softmax(h @ W_star)
        pq = q._softmax(h @ p["W"])
        kl = float(np.sum(pt * (np.log(pt) - np.log(pq))) / len(idx))
        return kl, {"W": h.T @ (pq - pt) / len(idx)}

    hist = q.stage2_continuation_kl(params, loss_and_grad, steps=300, lr=5e-2, clip=1.0)
    first, last = float(np.mean(hist[:10])), float(np.mean(hist[-10:]))
    print(f"stage 2: continuation KL {first:.4f} -> {last:.4f} over 300 steps (batch 8 x 16)")
    assert last < 0.2 * first and np.abs(params["W"]).sum() > 0


# ---- export -----------------------------------------------------------------------------------------------------------------
def test_exporter_roundtrip(tmp_path):
    p = tmp_path / "demo.strata-bridge"
    bf = q.demo(str(p))
    back = q.load_bridge(str(p))
    q.validate_semantics(back)
    assert [t.name for t in back.tensors] == [t.name for t in bf.tensors]
    worst = 0.0
    for a, b in zip(bf.tensors, back.tensors):
        if a.dtype == q.DTYPE_F32:
            assert np.array_equal(a.data, b.data)
        else:
            assert np.array_equal(q.bf16_to_f32(q.f32_to_bf16(a.data)).reshape(b.data.shape), b.data)
            worst = max(worst, float(np.max(np.abs(a.data - b.data) / np.maximum(np.abs(a.data), 1e-30))))
    print(f"export: {len(bf.tensors)} tensors, {p.stat().st_size} bytes, worst BF16 rel rounding {worst:.2e}")
    assert worst <= 2.0 ** -8


def test_real_geometry_shapes():
    bf = q.BridgeFile(src=q.qwen4_35b_a3b(), dst=q.qwen38_flash_next(), token_dim=2560)
    shapes = dict(q.expected_tensors(bf))
    assert shapes["qsa.0.wk"] == (512, 2 * 512 + 2560) and shapes["qsa.11.ixp"] == (128, 512 + 2560)
    assert shapes["gdn.35.a"] == (16, 3, 2, 128, 128) and len([n for n in shapes if n.startswith("gdn.")]) == 72
    n_params = sum(int(np.prod(s)) for s in shapes.values())
    print(f"qwen4-35b-a3b -> qwen3.8-flash-next: {len(shapes)} tensors, {n_params / 1e6:.1f} M parameters, "
          f"{2 * n_params / 2**20:.0f} MiB in BF16")
    s36 = q.qwen36_35b_a3b()
    same = dict(q.expected_tensors(q.BridgeFile(src=s36, dst=q.qwen4_35b_a3b(), token_dim=0)))
    assert same["gdn.0.a"] == (16, 2, 2, 128, 128)
    assert dataclasses.replace(s36, idx_dim=128, ple_hist=9) == q.qwen4_35b_a3b()
