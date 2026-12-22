"""tools/xing4_quant.py - the quant encoders a full-size Xing4 GGUF needs.

gguf-py ships the decoders for every type the engine reads, and encoders for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/BF16/TQ1_0/
TQ2_0, but not for the 256-element K-quants.  Q6_K is the official Xing4.0-29B-A4B size, so a conversion without
it stops at `NotImplementedError`; Q4_K is the other size the converter offers.  IQ4_XS is the comparison size that
matches the Qwen4 UD-IQ4_XS baseline.  All three functions here are line-for-line ports of ggml's reference encoders:

    quantize_row_q6_K_ref  -> make_qx_quants(16, 32, ..., rmse_type=1)
    quantize_row_q4_K_ref  -> make_qkx2_quants(32, 15, ..., rmin=-1, rdelta=0.1, nstep=20, use_mad=false)
    quantize_row_iq4_xs_ref -> quantize_row_iq4_nl_impl(..., ntry=7) with no importance weights

in engine/third_party/strata-ggml/ggml/src/ggml-quants.c.  The block layouts (210 and 144 bytes) match
gguf.quants.Q6_K / Q4_K / IQ4_XS, so a tensor encoded here dequantizes with the library and reads in the engine.

`nearest_int` is the C helper's semantics: round to nearest, ties to even.  The C trick adds 1.5*2^23 and keeps the
mantissa bits, so the processor's round-to-nearest-even decides a tie; numpy's rint does the same.
"""
from __future__ import annotations

import multiprocessing
import os
import sys

import numpy as np

QK_K = 256
GROUP_MAX_EPS = np.float32(1e-15)


def _nearest_int(x: np.ndarray) -> np.ndarray:
    return np.rint(x).astype(np.int32)


def _sum_last_f32(a: np.ndarray) -> np.ndarray:
    """Sum the last axis left to right in float32, the order the C loops accumulate in.  np.sum's pairwise
    summation is more accurate but can differ from the reference by an ulp, which flips a scale choice."""
    a = np.asarray(a, dtype=np.float32)
    s = np.zeros(a.shape[:-1], dtype=np.float32)
    for i in range(a.shape[-1]):
        s = s + a[..., i]
    return s


def _make_qx_quants_16_32(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """make_qx_quants(16, 32, x, L, 1, NULL): x (..., 16) -> (scale (...,), L (..., 16) in 0..63)."""
    absx = np.abs(x)
    idx = np.argmax(absx, axis=-1)[..., None]
    amax = np.take_along_axis(absx, idx, axis=-1)[..., 0]
    mx = np.take_along_axis(x, idx, axis=-1)[..., 0]
    zero = amax < GROUP_MAX_EPS
    safe_mx = np.where(zero, np.float32(1.0), mx)
    w = x * x

    def candidate(iscale: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        l = np.clip(_nearest_int(iscale[..., None] * x), -32, 31)
        lf = l.astype(np.float32)
        sumlx = _sum_last_f32((w * x) * lf)
        suml2 = _sum_last_f32((w * lf) * lf)
        return l, sumlx, suml2

    iscale = np.float32(-32.0) / safe_mx
    l, sumlx, suml2 = candidate(iscale)
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, np.float32(1.0)),
                     np.float32(0.0)).astype(np.float32)
    best = scale * sumlx
    L = l + 32
    for step in range(-9, 10):
        if step == 0:
            continue
        iscale = -(np.float32(32.0) + np.float32(0.1) * np.float32(step)) / safe_mx
        l, sumlx, suml2 = candidate(iscale)
        cand = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, np.float32(1.0)),
                        np.float32(0.0)).astype(np.float32)
        better = (suml2 > 0) & (sumlx * sumlx > best * suml2)
        L = np.where(better[..., None], l + 32, L)
        scale = np.where(better, cand, scale)
        best = np.where(better, cand * sumlx, best)
    L = np.where(zero[..., None], 0, L)
    scale = np.where(zero, np.float32(0.0), scale)
    return scale.astype(np.float32), L.astype(np.uint8)


def quantize_q6_k(blocks: np.ndarray) -> np.ndarray:
    """blocks (n, 256) float32 -> (n, 210) uint8, ggml block_q6_K."""
    blocks = np.ascontiguousarray(blocks, dtype=np.float32)
    if blocks.ndim != 2 or blocks.shape[1] != QK_K:
        raise ValueError("Q6_K wants (n, %d) blocks, got %r" % (QK_K, blocks.shape))
    n = blocks.shape[0]
    x = blocks.reshape(n, 16, 16)
    scales, L = _make_qx_quants_16_32(x)

    abss = np.abs(scales)
    idx = np.argmax(abss, axis=-1)[..., None]
    max_abs = np.take_along_axis(abss, idx, axis=-1)[..., 0]
    max_scale = np.take_along_axis(scales, idx, axis=-1)[..., 0]
    zero = max_abs < GROUP_MAX_EPS
    safe_ms = np.where(zero, np.float32(1.0), max_scale)
    iscale = np.float32(-128.0) / safe_ms
    d16 = (np.float32(1.0) / iscale).astype(np.float16)
    d16 = np.where(zero, np.float16(0.0), d16).astype(np.float16)
    d = d16.astype(np.float32)

    si = np.clip(np.rint(iscale[..., None] * scales), -128, 127).astype(np.int8)
    si = np.where(zero[..., None], np.int8(0), si).astype(np.int8)
    dq = d[..., None] * si.astype(np.float32)
    nz = dq != 0
    l = np.clip(np.rint(x / np.where(nz[..., None], dq[..., None], np.float32(1.0))), -32, 31) + 32
    L = np.where(nz[..., None], l.astype(np.uint8), L).astype(np.uint8)
    L = np.where(zero[..., None, None], np.uint8(0), L).astype(np.uint8)
    L = L.reshape(n, QK_K)

    ql = np.empty((n, 128), dtype=np.uint8)
    qh = np.empty((n, 64), dtype=np.uint8)
    for j in (0, 128):
        q1 = L[:, j:j + 32]
        q2 = L[:, j + 32:j + 64]
        q3 = L[:, j + 64:j + 96]
        q4 = L[:, j + 96:j + 128]
        ql[:, j // 2:j // 2 + 32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
        ql[:, j // 2 + 32:j // 2 + 64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
        qh[:, j // 4:j // 4 + 32] = ((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6))

    return np.concatenate([ql, qh, si.view(np.uint8), d16.view(np.uint8).reshape(n, 2)], axis=1)


def _make_qkx2_quants_32_15(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """make_qkx2_quants(32, 15, x, weights, L, &min, Laux, -1, 0.1, 20, false).
    x, w (..., 32) -> scale (...,), the_min (...,), L (..., 32) in 0..15."""
    mn = np.minimum(np.min(x, axis=-1), np.float32(0.0))
    mx = np.max(x, axis=-1)
    same = mx == mn
    span = np.where(same, np.float32(1.0), mx - mn)
    sum_w = _sum_last_f32(w)
    sum_x = _sum_last_f32(w * x)

    iscale = np.float32(15.0) / span
    scale = np.float32(1.0) / iscale
    l = np.clip(_nearest_int(iscale[..., None] * (x - mn[..., None])), 0, 15)
    lf = l.astype(np.float32)
    diff = scale[..., None] * lf + mn[..., None] - x
    best_error = _sum_last_f32(w * (diff * diff))
    L = l

    for step in range(0, 21):
        # C updates `min` whenever a candidate wins, so later candidates divide by (max - the current min).
        span_now = mx - mn
        span_now = np.where(span_now != 0, span_now, np.float32(1.0))
        iscale = (np.float32(-1.0) + np.float32(0.1) * np.float32(step) + np.float32(15.0)) / span_now
        laux = np.clip(_nearest_int(iscale[..., None] * (x - mn[..., None])), 0, 15)
        lauf = laux.astype(np.float32)
        wl = w * lauf
        sum_l = _sum_last_f32(wl)
        sum_l2 = _sum_last_f32(wl * lauf)
        sum_xl = _sum_last_f32(wl * x)
        den = sum_w * sum_l2 - sum_l * sum_l
        valid = den > 0
        safe_den = np.where(valid, den, np.float32(1.0))
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / safe_den
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / safe_den
        clamp_min = this_min > 0
        this_min = np.where(clamp_min, np.float32(0.0), this_min)
        this_scale = np.where(clamp_min, sum_xl / np.where(sum_l2 > 0, sum_l2, np.float32(1.0)), this_scale)
        diff = this_scale[..., None] * lauf + this_min[..., None] - x
        cur_error = _sum_last_f32(w * (diff * diff))
        better = valid & (cur_error < best_error)
        L = np.where(better[..., None], laux, L)
        best_error = np.where(better, cur_error, best_error)
        scale = np.where(better, this_scale, scale)
        mn = np.where(better, this_min, mn)

    L = np.where(same[..., None], 0, L)
    scale = np.where(same, np.float32(0.0), scale)
    the_min = -mn
    return scale.astype(np.float32), the_min.astype(np.float32), L.astype(np.uint8)


def quantize_q4_k(blocks: np.ndarray) -> np.ndarray:
    """blocks (n, 256) float32 -> (n, 144) uint8, ggml block_q4_K."""
    blocks = np.ascontiguousarray(blocks, dtype=np.float32)
    if blocks.ndim != 2 or blocks.shape[1] != QK_K:
        raise ValueError("Q4_K wants (n, %d) blocks, got %r" % (QK_K, blocks.shape))
    n = blocks.shape[0]
    x = blocks.reshape(n, 8, 32)
    av_x = np.sqrt(_sum_last_f32(x * x) / np.float32(32.0))
    w = av_x[..., None] + np.abs(x)
    scales, mins, L = _make_qkx2_quants_32_15(x, w)

    # C starts both maxima at +0 and only takes a value that is strictly greater, so an all-zero group keeps +0
    # (a bare np.max could return -0.0 and write dmin = 0x8000 instead of 0x0000).
    max_scale = np.max(scales, axis=-1)
    max_scale = np.where(max_scale > 0, max_scale, np.float32(0.0))
    max_min = np.max(mins, axis=-1)
    max_min = np.where(max_min > 0, max_min, np.float32(0.0))
    inv_scale = np.where(max_scale > 0, np.float32(63.0) / np.where(max_scale > 0, max_scale, np.float32(1.0)),
                         np.float32(0.0))
    inv_min = np.where(max_min > 0, np.float32(63.0) / np.where(max_min > 0, max_min, np.float32(1.0)),
                       np.float32(0.0))
    ls = np.clip(np.rint(inv_scale[..., None] * scales), 0, 63).astype(np.uint8)
    lm = np.clip(np.rint(inv_min[..., None] * mins), 0, 63).astype(np.uint8)

    d16 = (max_scale / np.float32(63.0)).astype(np.float16)
    m16 = (max_min / np.float32(63.0)).astype(np.float16)
    sc = np.zeros((n, 12), dtype=np.uint8)
    for j in range(8):
        if j < 4:
            sc[:, j] = ls[:, j]
            sc[:, j + 4] = lm[:, j]
        else:
            sc[:, j + 4] = ((ls[:, j] & 0x0F) | ((lm[:, j] & 0x0F) << 4)).astype(np.uint8)
            sc[:, j - 4] |= ((ls[:, j] >> 4) << 6).astype(np.uint8)
            sc[:, j] |= ((lm[:, j] >> 4) << 6).astype(np.uint8)

    dd = d16.astype(np.float32)[..., None] * ls.astype(np.float32)
    dm = m16.astype(np.float32)[..., None] * lm.astype(np.float32)
    nz = dd != 0
    l = np.clip(np.rint((x + dm[..., None]) / np.where(nz[..., None], dd[..., None], np.float32(1.0))), 0, 15)
    L = np.where(nz[..., None], l.astype(np.uint8), L).astype(np.uint8)
    L = L.reshape(n, QK_K)

    qs = np.empty((n, 128), dtype=np.uint8)
    for j in (0, 64, 128, 192):
        qs[:, j // 2:j // 2 + 32] = (L[:, j:j + 32] | (L[:, j + 32:j + 64] << 4)).astype(np.uint8)
    return np.concatenate([d16.view(np.uint8).reshape(n, 2), m16.view(np.uint8).reshape(n, 2), sc, qs], axis=1)


_IQ4_XS_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                          dtype=np.float32)


def _best_index_iq4(x: np.ndarray) -> np.ndarray:
    """best_index_int8(16, kvalues_iq4nl, x): the nearest codebook value, ties to the higher index."""
    idx = np.searchsorted(_IQ4_XS_VALUES, x, side="left")
    idx = np.clip(idx, 1, 15)
    lo = idx - 1
    lower = _IQ4_XS_VALUES[lo]
    upper = _IQ4_XS_VALUES[idx]
    out = np.where(x - lower < upper - x, lo, idx)
    out = np.where(x <= _IQ4_XS_VALUES[0], 0, out)
    out = np.where(x >= _IQ4_XS_VALUES[-1], 15, out)
    return out.astype(np.uint8)


def _iq4_xs_scale_codes(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(n, 8) float sub-block scales -> (d fp16, d fp32, 6-bit codes, code-minus-32 values)."""
    abss = np.abs(scales)
    idx = np.argmax(abss, axis=-1)[..., None]
    max_scale = np.take_along_axis(scales, idx, axis=-1)[..., 0]
    d = (-max_scale / np.float32(32.0)).astype(np.float32)
    id_ = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1.0)), np.float32(0.0))
    l = np.clip(_nearest_int(id_[..., None] * scales), -32, 31)
    return d.astype(np.float16), d, (l + 32).astype(np.uint8), l.astype(np.float32)


def quantize_iq4_xs(blocks: np.ndarray) -> np.ndarray:
    """blocks (n, 256) float32 -> (n, 136) uint8, ggml block_iq4_xs.

    The reference uses no importance weights (quant_weights == NULL), so each 32-value sub-block is weighted by
    x*x and the codebook search runs the seven +/- trials of `quantize_row_iq4_nl_impl`.
    """
    blocks = np.ascontiguousarray(blocks, dtype=np.float32)
    if blocks.ndim != 2 or blocks.shape[1] != QK_K:
        raise ValueError("IQ4_XS wants (n, %d) blocks, got %r" % (QK_K, blocks.shape))
    n = blocks.shape[0]
    x = blocks.reshape(n, 8, 32)
    weight = x * x

    absx = np.abs(x)
    idx = np.argmax(absx, axis=-1)[..., None]
    amax = np.take_along_axis(absx, idx, axis=-1)[..., 0]
    mx = np.take_along_axis(x, idx, axis=-1)[..., 0]
    zero = amax < GROUP_MAX_EPS
    safe_mx = np.where(zero, np.float32(1.0), mx).astype(np.float32)

    def candidate(iscale: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        l = _best_index_iq4(iscale[..., None] * x)
        q = _IQ4_XS_VALUES[l]
        wl = weight * q
        sumqx = _sum_last_f32(wl * x)
        sumq2 = _sum_last_f32(wl * q)
        return l, sumqx, sumq2

    d = -safe_mx / _IQ4_XS_VALUES[0]
    id_ = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1.0)), np.float32(0.0))
    l, sumqx, sumq2 = candidate(id_)
    scale = np.where(sumq2 > 0, sumqx / np.where(sumq2 > 0, sumq2, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
    best = scale * sumqx
    L = l
    for itry in range(-7, 8):
        probe = (np.float32(itry) + _IQ4_XS_VALUES[0]) / safe_mx
        l, sumqx, sumq2 = candidate(probe)
        better = (sumq2 > 0) & (sumqx * sumqx > best * sumq2)
        cand = np.where(sumq2 > 0, sumqx / np.where(sumq2 > 0, sumq2, np.float32(1.0)),
                        np.float32(0.0)).astype(np.float32)
        L = np.where(better[..., None], l, L).astype(np.uint8)
        scale = np.where(better, cand, scale)
        best = np.where(better, cand * sumqx, best)
    L = np.where(zero[..., None], np.uint8(0), L).astype(np.uint8)
    scale = np.where(zero, np.float32(0.0), scale).astype(np.float32)

    d16, d32, l6, ls = _iq4_xs_scale_codes(scale)
    dl = d32[:, None, None] * ls[:, :, None]
    idl = np.where(dl != 0, np.float32(1.0) / np.where(dl != 0, dl, np.float32(1.0)), np.float32(0.0))
    L = _best_index_iq4(idl * x)

    scales_l = np.zeros((n, 4), dtype=np.uint8)
    scales_h = np.zeros((n,), dtype=np.uint16)
    for ib in range(8):
        code = l6[:, ib]
        if ib % 2 == 0:
            scales_l[:, ib // 2] = code & 0x0F
        else:
            scales_l[:, ib // 2] |= (code & 0x0F) << 4
        scales_h |= (code >> 4).astype(np.uint16) << (2 * ib)

    qs = np.empty((n, 128), dtype=np.uint8)
    for ib in range(8):
        qs[:, 16 * ib:16 * ib + 16] = (L[:, ib, :16] | (L[:, ib, 16:] << 4)).astype(np.uint8)

    return np.concatenate([d16.view(np.uint8).reshape(n, 2), scales_h.view(np.uint8).reshape(n, 2),
                           scales_l, qs], axis=1)


_ENCODERS = {"Q6_K": (quantize_q6_k, 210), "Q4_K": (quantize_q4_k, 144), "IQ4_XS": (quantize_iq4_xs, 136)}
_CHUNK_BLOCKS = 8192


def default_workers() -> int:
    """The process count quantize_tensor uses: XING4_QUANT_WORKERS, else 1 (the serial loop).

    A block is quantized independently of every other block, so splitting the rows across forked children
    can only change the order the independent results are joined back in -- never a byte.  The default is
    still 1: on a busy machine the fork pool measured slower than the plain loop, while on a quiet one it
    measured about 3.5x (336 MB expert-shaped tensor: 34.0s -> 9.2s at 8 workers, byte-identical).  A full
    29B conversion on a quiet machine can set XING4_QUANT_WORKERS=8..16."""
    raw = os.environ.get("XING4_QUANT_WORKERS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 1


_WORKER: dict[str, object] = {}


def _init_worker(rows: np.ndarray, name: str) -> None:
    """Fork-time handoff: the child reads the parent's block rows through copy-on-write, no pipe copy."""
    _WORKER["rows"] = rows
    _WORKER["name"] = name


def _quantize_bounds(bounds: tuple[int, int]) -> np.ndarray:
    lo, hi = bounds
    name = _WORKER["name"]
    return _ENCODERS[name][0](_WORKER["rows"][lo:hi])


def quantize_tensor(arr: np.ndarray, qtype, workers: int | None = None) -> np.ndarray:
    """A float array -> the raw bytes the GGUF writer expects for Q6_K / Q4_K / IQ4_XS; other types raise KeyError.

    `workers` overrides default_workers(): rows are split into that many contiguous parts and each part is
    quantized in a forked child.  The bytes are identical to the serial loop below."""
    name = qtype.name if hasattr(qtype, "name") else str(qtype)
    try:
        encoder, type_size = _ENCODERS[name]
    except KeyError:
        raise KeyError("xing4_quant has no encoder for %s" % name) from None
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape[-1] % QK_K:
        raise ValueError("%s needs the last dimension a multiple of %d, got %r" % (name, QK_K, arr.shape))
    rows = arr.reshape(-1, QK_K)
    n = rows.shape[0]
    n_workers = default_workers() if workers is None else max(1, int(workers))
    # One part per worker, but never a part smaller than one 8192-block chunk's worth of work.
    parts = min(n_workers, max(1, n // 2048))
    if parts > 1 and sys.platform == "linux":
        bounds = [(i * n // parts, (i + 1) * n // parts) for i in range(parts)]
        with multiprocessing.get_context("fork").Pool(parts, initializer=_init_worker,
                                                      initargs=(rows, name)) as pool:
            out = np.concatenate(pool.map(_quantize_bounds, bounds), axis=0)
    else:
        out = np.empty((n, type_size), dtype=np.uint8)
        for at in range(0, n, _CHUNK_BLOCKS):
            out[at:at + _CHUNK_BLOCKS] = encoder(rows[at:at + _CHUNK_BLOCKS])
    return out.reshape(*arr.shape[:-1], arr.shape[-1] // QK_K * type_size)
