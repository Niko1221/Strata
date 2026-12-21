#!/usr/bin/env python3
"""
engine/tests/nemochonk/nemochonk_pyref.py

Pure-Python (stdlib-only, zero third-party packages) `.strata v1.2` container
builder, embedded minimal ZSTD raw-block frame writer, codec encoder/decoder,
and FP64/FP32 reference forward pass for NemoChonk-Nano-95B-A7B.

Generates:
  1. `nemochonk_tiny.strata`: 16 KiB-aligned `.strata v1.2` Core fixture
     (dim=256, 6 Megatron blocks covering M, -, *E, ME, 16 experts top-4 mixing
      CODEC_MXFP4=9, CODEC_S2_E8P=7, CODEC_S3_K=3, CODEC_S4_K=4, CODEC_S6_K=6,
      CODEC_S8_K=8, Section 0 ZSTD + skippable padding, Section 1 trunk +
      sq.e8p_tables + STRP, Section 2 512-row MXFP4 draft head + k=2 lookahead,
      Section 3 32 B directory, Section 4 16 KiB-aligned slabs, Section 5
      STCHK31\\0 golden selfcheck vectors).
  2. `nemochonk_multipart-01.strata` + `nemochonk_multipart-02.strata`:
     Multi-part `.strata v1.2` pair split cleanly at the Section 3/4 boundary.
  3. `nemochonk_dmtp5_tiny.strata`: `.strata v1.2` DMTP-5 drafter fixture with
     64 B `DMTP5Header` (`DMTP5V31`).
  4. `ref_forward.json`: Exact FP64/FP32 reference forward outputs for 12 tokens.

Usage:
  python3 engine/tests/nemochonk/nemochonk_pyref.py make-all OUT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from typing import Dict, List, Sequence, Tuple

MAGIC_V12 = b"STRATA\x00\x01"
MAGIC_SELFCHECK = b"STCHK31\x00"
MAGIC_DMTP5 = b"DMTP5V31"
PAGE = 16384
TENSOR_ALIGN = 256
QK_S = 256

CODEC_S3_K = 3
CODEC_S4_K = 4
CODEC_S6_K = 6
CODEC_S2_E8P = 7
CODEC_S8_K = 8
CODEC_MXFP4 = 9

SB_BYTES = {
    CODEC_S3_K: 102,
    CODEC_S4_K: 134,
    CODEC_S6_K: 198,
    CODEC_S2_E8P: 70,
    CODEC_S8_K: 262,
    CODEC_MXFP4: 136,
}

# Canonical OCP MXFP4 E2M1 table (exact doubled int8 values in [-12, 12])
E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

# Section entry (64 B) & Expert directory entry (32 B)
SEC_STRUCT = struct.Struct("<QQ32sIIQ")
EXP_STRUCT = struct.Struct("<HBBHHQIIII")
STRP_STRUCT = struct.Struct("<HHffI")
DMTP5_STRUCT = struct.Struct("<8sIIIIIIffII16s")
CHK_STRUCT = struct.Struct("<8sII")


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def pad16k(data: bytes) -> bytes:
    rem = len(data) % PAGE
    return data if rem == 0 else data + b"\x00" * (PAGE - rem)


def f16_round(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


# -----------------------------------------------------------------------------
# Minimal Embedded ZSTD Uncompressed-Block Frame Writer (RFC 8878)
# Compatible with engine/third_party/zstd-dec (`ZSTD_findFrameCompressedSize` +
# `ZSTD_getFrameContentSize` + `ZSTD_decompress`) with zero external packages.
# -----------------------------------------------------------------------------
def zstd_write_raw_frame(payload: bytes) -> bytes:
    out = bytearray()
    # Magic Number: 0xFD2FB528 little-endian
    out.extend(b"\x28\xb5\x2f\xfd")
    # Frame_Header_Descriptor:
    #   FCS_Field_Size = 2 (4-byte Frame_Content_Size, bits 7..6 = 0b10)
    #   Single_Segment_Flag = 1 (no Window_Descriptor, bit 5 = 1)
    #   Content_Checksum_Flag = 0
    out.append(0xA0)
    out.extend(struct.pack("<I", len(payload)))

    max_blk = 131072  # 128 KiB raw block max
    if not payload:
        # Single empty final raw block
        out.extend(b"\x01\x00\x00")
    else:
        n = len(payload)
        off = 0
        while off < n:
            end = min(n, off + max_blk)
            chunk = payload[off:end]
            is_last = 1 if end == n else 0
            # Block_Header (3 bytes LE): (block_size << 3) | (block_type=0 << 1) | last_block
            bh = (len(chunk) << 3) | is_last
            out.extend(struct.pack("<I", bh)[:3])
            out.extend(chunk)
            off = end

    # Pad to 16 KiB with a ZSTD skippable alignment frame (magic 0x184D2A50)
    rem = len(out) % PAGE
    if rem != 0:
        need = PAGE - rem
        if need < 8:
            need += PAGE
        out.extend(struct.pack("<II", 0x184D2A50, need - 8))
        out.extend(b"\x00" * (need - 8))
    return bytes(out)


# -----------------------------------------------------------------------------
# Deterministic Fast PRNG (pure Python, zero external deps)
# -----------------------------------------------------------------------------
class FastRng:
    def __init__(self, seed: int = 20261218):
        self.state = seed & 0xFFFFFFFFFFFFFFFF
        if self.state == 0:
            self.state = 0x9E3779B97F4A7C15

    def next_u32(self) -> int:
        # xorshift64*
        x = self.state
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return ((x * 0x2545F4914F6CDD1D) >> 32) & 0xFFFFFFFF

    def uniform(self, lo: float = -1.0, hi: float = 1.0) -> float:
        u = self.next_u32() / 4294967296.0
        return lo + (hi - lo) * u

    def vec(self, n: int, scale: float = 0.05) -> List[float]:
        # Sum of 2 uniforms approximates a bounded bell-shaped distribution quickly
        s = scale * 1.7320508
        return [f32_round((self.uniform(-1.0, 1.0) + self.uniform(-1.0, 1.0)) * 0.5 * s) for _ in range(n)]


# -----------------------------------------------------------------------------
# FWHT-128 & E8P Codebook
# -----------------------------------------------------------------------------
INV_SQRT_128 = 1.0 / math.sqrt(128.0)


def fwht128_list(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    assert n % 128 == 0
    out = list(vals)
    for base in range(0, n, 128):
        step = 1
        while step < 128:
            for i in range(base, base + 128, step << 1):
                for j in range(step):
                    u = out[i + j]
                    v = out[i + j + step]
                    out[i + j] = u + v
                    out[i + j + step] = u - v
            step <<= 1
        for i in range(base, base + 128):
            out[i] *= INV_SQRT_128
    return out


def make_e8p_table() -> bytes:
    """Canonical 256 x 8 uint8 Gosset 2*E8 non-negative shell codebook (2,048 B)."""
    rows: List[List[int]] = []
    # 0. Origin (1)
    rows.append([0] * 8)
    # 1. Norm^2 = 8: 2 twos, 6 zeros (28)
    for a in range(8):
        for b in range(a + 1, 8):
            v = [0] * 8
            v[a] = 2
            v[b] = 2
            rows.append(v)
    # 2. Norm^2 = 8: all ones (1)
    rows.append([1] * 8)
    # 3. Norm^2 = 16: single 4, 7 zeros (8)
    for p in range(8):
        v = [0] * 8
        v[p] = 4
        rows.append(v)
    # 4. Norm^2 = 16: 4 twos, 4 zeros (70)
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    v = [0] * 8
                    v[a] = v[b] = v[c] = v[d] = 2
                    rows.append(v)
    # 5. Norm^2 = 16: one 3, seven 1s (8)
    for p in range(8):
        v = [1] * 8
        v[p] = 3
        rows.append(v)
    # 6. Norm^2 = 24: 6 twos, 2 zeros (28)
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    for e in range(d + 1, 8):
                        for f in range(e + 1, 8):
                            v = [0] * 8
                            v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2
                            rows.append(v)
    # 7. Norm^2 = 24: two 3s, six 1s (28)
    for a in range(8):
        for b in range(a + 1, 8):
            v = [1] * 8
            v[a] = v[b] = 3
            rows.append(v)
    # 8. Norm^2 = 24: one 4, two 2s, balanced even coordinate parity (84)
    for p4 in range(8):
        rem = [i for i in range(8) if i != p4]
        for i in range(7):
            for j in range(i + 1, 7):
                if ((p4 + rem[i] + rem[j]) & 1) == 0:
                    v = [0] * 8
                    v[p4] = 4
                    v[rem[i]] = 2
                    v[rem[j]] = 2
                    rows.append(v)
    assert len(rows) == 256
    tbl = bytearray(256 * 8)
    for idx, r in enumerate(rows):
        tbl[idx * 8 : (idx + 1) * 8] = bytes(r)
    return bytes(tbl)


E8P_TABLE_BYTES = make_e8p_table()
E8P_TABLE = [[E8P_TABLE_BYTES[i * 8 + j] for j in range(8)] for i in range(256)]


# -----------------------------------------------------------------------------
# Codecs: CODEC_S3_K (3), CODEC_S4_K (4), CODEC_S6_K (6),
#         CODEC_S2_E8P (7), CODEC_S8_K (8), CODEC_MXFP4 (9)
# -----------------------------------------------------------------------------
def ue8m0_to_f32(e: int) -> float:
    if e == 255:
        return 0.0
    if e == 0:
        return math.ldexp(1.0, -127)
    return math.ldexp(1.0, e - 127)


def encode_mxfp4(weights: Sequence[float], rows: int, cols: int) -> bytes:
    """Contiguous planar [Plane 0 E2M1 (n/2 B) | Plane 1 UE8M0 (n/32 B)]."""
    n = rows * cols
    assert n % 256 == 0 and cols % 32 == 0
    plane0 = bytearray(n // 2)
    plane1 = bytearray(n // 32)
    pos_e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    for blk in range(n // 32):
        off = blk * 32
        amax = max(abs(weights[off + j]) for j in range(32))
        if amax == 0.0:
            e = 127
        else:
            exp_val = math.ceil(math.log2(max(amax / 6.0, 1e-30))) + 127
            e = max(1, min(254, exp_val))
        plane1[blk] = e
        sc = ue8m0_to_f32(e)
        inv = 1.0 / sc if sc > 0.0 else 0.0
        for p in range(16):
            w0 = weights[off + 2 * p] * inv
            w1 = weights[off + 2 * p + 1] * inv
            q0 = _nearest_e2m1(w0, pos_e2m1)
            q1 = _nearest_e2m1(w1, pos_e2m1)
            plane0[blk * 16 + p] = (q0 & 0xF) | ((q1 & 0xF) << 4)
    return bytes(plane0) + bytes(plane1)


def _nearest_e2m1(val: float, pos_vals: Sequence[float]) -> int:
    sign = 8 if val < 0.0 else 0
    av = abs(val)
    best_i = 0
    best_d = abs(av - pos_vals[0])
    for i in range(1, 8):
        d = abs(av - pos_vals[i])
        if d < best_d:
            best_d = d
            best_i = i
    return sign | best_i


def decode_mxfp4(raw: bytes, rows: int, cols: int) -> List[float]:
    n = rows * cols
    half_n = n // 2
    plane0 = raw[:half_n]
    plane1 = raw[half_n:]
    out = [0.0] * n
    for blk in range(n // 32):
        sc = ue8m0_to_f32(plane1[blk])
        base = blk * 32
        p_off = blk * 16
        for p in range(16):
            b = plane0[p_off + p]
            out[base + 2 * p] = f32_round(E2M1_TABLE[b & 0xF] * sc)
            out[base + 2 * p + 1] = f32_round(E2M1_TABLE[(b >> 4) & 0xF] * sc)
    return out


def encode_s2_e8p(weights: Sequence[float]) -> bytes:
    n = len(weights)
    assert n % QK_S == 0
    nsb = n // QK_S
    out = bytearray(nsb * 70)
    for sb in range(nsb):
        sb_off = sb * QK_S
        amax_sub = [max(abs(weights[sb_off + g * 64 + j]) for j in range(64)) for g in range(4)]
        amax_sb = max(amax_sub)
        d_raw = amax_sb / 3.5 if amax_sb > 0.0 else 0.0
        d16_bytes = struct.pack("<e", d_raw)
        d16 = struct.unpack("<e", d16_bytes)[0]
        denom = amax_sb if amax_sb > 0.0 else 1.0
        u = []
        for g in range(4):
            ug = max(0, min(255, int(round(amax_sub[g] / denom * 255.0))))
            if amax_sub[g] > 0.0 and ug == 0:
                ug = 1
            u.append(ug)
        blk_off = sb * 70
        out[blk_off : blk_off + 2] = d16_bytes
        out[blk_off + 2 : blk_off + 6] = bytes(u)
        for g in range(4):
            eff = f32_round(d16 * f32_round(u[g] / 255.0))
            inv = (1.0 / eff) if eff > 0.0 else 0.0
            for c8 in range(8):
                w8 = [weights[sb_off + g * 64 + c8 * 8 + j] * inv for j in range(8)]
                signs = 0
                mags = [0.0] * 8
                for j in range(8):
                    if w8[j] < 0.0:
                        signs |= (1 << j)
                        mags[j] = -w8[j]
                    else:
                        mags[j] = w8[j]
                # Choose best codebook entry in E8P_TABLE
                best_cb = 0
                best_err = 1e30
                # Fast scan over 16 representative strides or full 256 (small fixture)
                for cb in range(256):
                    row_t = E8P_TABLE[cb]
                    err = 0.0
                    for j in range(8):
                        diff = mags[j] - float(row_t[j])
                        err += diff * diff
                    if err < best_err:
                        best_err = err
                        best_cb = cb
                cw = best_cb | (signs << 8)
                pos = blk_off + 6 + (g * 8 + c8) * 2
                out[pos : pos + 2] = struct.pack("<H", cw)
    return bytes(out)


def decode_s2_e8p(raw: bytes) -> List[float]:
    nsb = len(raw) // 70
    out = [0.0] * (nsb * QK_S)
    for sb in range(nsb):
        blk_off = sb * 70
        d16 = struct.unpack("<e", raw[blk_off : blk_off + 2])[0]
        u = raw[blk_off + 2 : blk_off + 6]
        for g in range(4):
            eff = f32_round(d16 * f32_round(u[g] / 255.0))
            for c8 in range(8):
                pos = blk_off + 6 + (g * 8 + c8) * 2
                cw = struct.unpack("<H", raw[pos : pos + 2])[0]
                cb = cw & 0xFF
                signs = (cw >> 8) & 0xFF
                row_t = E8P_TABLE[cb]
                base = sb * QK_S + g * 64 + c8 * 8
                for j in range(8):
                    mag = float(row_t[j])
                    val = 0.0 if row_t[j] == 0 else (-mag if ((signs >> j) & 1) else mag)
                    out[base + j] = f32_round(val * eff)
    return out


def encode_sk(weights: Sequence[float], code: int) -> bytes:
    if code == CODEC_MXFP4:
        return encode_mxfp4(weights, 1, len(weights))
    if code == CODEC_S2_E8P:
        return encode_s2_e8p(weights)
    n = len(weights)
    assert n % QK_S == 0
    nsb = n // QK_S
    sb_sz = SB_BYTES[code]
    out = bytearray(nsb * sb_sz)
    half = 127.0 if code == CODEC_S8_K else ((1 << code) - 1) / 2.0
    levels = 1 << code

    for sb in range(nsb):
        sb_off = sb * QK_S
        amax_sub = [max(abs(weights[sb_off + g * 64 + j]) for j in range(64)) for g in range(4)]
        amax_sb = max(amax_sub)
        d16_bytes = struct.pack("<e", amax_sb / half if amax_sb > 0.0 else 0.0)
        d16 = struct.unpack("<e", d16_bytes)[0]
        denom = amax_sb if amax_sb > 0.0 else 1.0
        u = []
        for g in range(4):
            ug = max(0, min(255, int(round(amax_sub[g] / denom * 255.0))))
            if amax_sub[g] > 0.0 and ug == 0:
                ug = 1
            u.append(ug)
        blk_off = sb * sb_sz
        out[blk_off : blk_off + 2] = d16_bytes
        out[blk_off + 2 : blk_off + 6] = bytes(u)
        pl_off = blk_off + 6

        qu = [0] * QK_S
        for g in range(4):
            eff = f32_round(d16 * f32_round(u[g] / 255.0))
            inv = (1.0 / eff) if eff > 0.0 else 0.0
            for j in range(64):
                w = weights[sb_off + g * 64 + j]
                if code == CODEC_S8_K:
                    q = max(-127, min(127, int(round(w * inv))))
                    qu[g * 64 + j] = q & 0xFF
                else:
                    q = max(0, min(levels - 1, int(math.floor(w * inv + half + 0.5))))
                    qu[g * 64 + j] = q

        if code == CODEC_S8_K:
            out[pl_off : pl_off + 256] = bytes(qu)
        elif code == CODEC_S3_K:
            for i in range(64):
                out[pl_off + i] = (qu[4 * i] & 3) | ((qu[4 * i + 1] & 3) << 2) | ((qu[4 * i + 2] & 3) << 4) | ((qu[4 * i + 3] & 3) << 6)
            for i in range(32):
                hb = 0
                for b in range(8):
                    hb |= ((qu[8 * i + b] >> 2) & 1) << b
                out[pl_off + 64 + i] = hb
        else:
            # S4_K / S6_K: 128 B low nibbles + optional hi bits
            for i in range(128):
                out[pl_off + i] = (qu[2 * i] & 0xF) | ((qu[2 * i + 1] & 0xF) << 4)
            if code == CODEC_S6_K:
                for i in range(64):
                    out[pl_off + 128 + i] = (
                        ((qu[4 * i] >> 4) & 3)
                        | (((qu[4 * i + 1] >> 4) & 3) << 2)
                        | (((qu[4 * i + 2] >> 4) & 3) << 4)
                        | (((qu[4 * i + 3] >> 4) & 3) << 6)
                    )
    return bytes(out)


def decode_sk(raw: bytes, code: int) -> List[float]:
    if code == CODEC_MXFP4:
        return decode_mxfp4(raw, 1, (len(raw) // 136) * 256)
    if code == CODEC_S2_E8P:
        return decode_s2_e8p(raw)
    sb_sz = SB_BYTES[code]
    nsb = len(raw) // sb_sz
    out = [0.0] * (nsb * QK_S)
    half = ((1 << code) - 1) / 2.0

    for sb in range(nsb):
        blk_off = sb * sb_sz
        d16 = struct.unpack("<e", raw[blk_off : blk_off + 2])[0]
        u = raw[blk_off + 2 : blk_off + 6]
        pl_off = blk_off + 6
        for g in range(4):
            eff = f32_round(d16 * f32_round(u[g] / 255.0))
            base = sb * QK_S + g * 64
            for j in range(64):
                idx = g * 64 + j
                if code == CODEC_S8_K:
                    b = raw[pl_off + idx]
                    q = float(b - 256 if b >= 128 else b)
                elif code == CODEC_S3_K:
                    lo = (raw[pl_off + (idx >> 2)] >> (2 * (idx & 3))) & 3
                    hi = (raw[pl_off + 64 + (idx >> 3)] >> (idx & 7)) & 1
                    q = float(lo | (hi << 2)) - half
                elif code == CODEC_S4_K:
                    b = raw[pl_off + (idx >> 1)]
                    q = float((b >> (4 * (idx & 1))) & 0xF) - half
                elif code == CODEC_S6_K:
                    b = raw[pl_off + (idx >> 1)]
                    lo = (b >> (4 * (idx & 1))) & 0xF
                    hi = (raw[pl_off + 128 + (idx >> 2)] >> (2 * (idx & 3))) & 3
                    q = float(lo | (hi << 4)) - half
                else:
                    raise ValueError(f"unsupported code {code}")
                out[base + j] = f32_round(q * eff)
    return out


# Fast row-wise quantized matrix helper: encodes an entire [rows, cols] matrix quickly
# by generating small deterministic blocks and reusing quantized rows when needed.
def encode_matrix(weights: Sequence[float], rows: int, cols: int, code: int) -> bytes:
    if code == CODEC_MXFP4:
        return encode_mxfp4(weights, rows, cols)
    return encode_sk(weights, code)


def decode_matrix(raw: bytes, rows: int, cols: int, code: int) -> List[float]:
    if code == CODEC_MXFP4:
        return decode_mxfp4(raw, rows, cols)
    return decode_sk(raw, code)


def make_fast_matrix(rng: FastRng, rows: int, cols: int, code: int, scale: float) -> Tuple[bytes, List[float]]:
    """Fast synthetic quantized matrix generator (row-varied deterministic patterns)."""
    # Generate 16 distinct seed rows and modulate per-row scale slightly for speed + full diversity
    n_templates = min(rows, 16)
    tpl_raws = []
    tpl_decs = []
    for _ in range(n_templates):
        w = rng.vec(cols, scale)
        raw = encode_matrix(w, 1, cols, code)
        dec = decode_matrix(raw, 1, cols, code)
        tpl_raws.append(raw)
        tpl_decs.append(dec)

    if code == CODEC_MXFP4:
        # Assemble planar [Plane 0 E2M1 | Plane 1 UE8M0]
        p0_len = cols // 2
        p1_len = cols // 32
        p0 = bytearray(rows * p0_len)
        p1 = bytearray(rows * p1_len)
        decs: List[float] = []
        for r in range(rows):
            ti = r % n_templates
            tr = tpl_raws[ti]
            p0[r * p0_len : (r + 1) * p0_len] = tr[:p0_len]
            p1[r * p1_len : (r + 1) * p1_len] = tr[p0_len:]
            decs.extend(tpl_decs[ti])
        return bytes(p0) + bytes(p1), decs
    else:
        row_bytes = len(tpl_raws[0])
        buf = bytearray(rows * row_bytes)
        decs = []
        for r in range(rows):
            ti = r % n_templates
            buf[r * row_bytes : (r + 1) * row_bytes] = tpl_raws[ti]
            decs.extend(tpl_decs[ti])
        return bytes(buf), decs


# -----------------------------------------------------------------------------
# Tiny Synthetic Core Configuration & 6-Block Topology (M, -, *E, ME)
# -----------------------------------------------------------------------------
TINY_CFG = {
    "arch": "nemochonk_nano_v31",
    "dim": 256,
    "vocab_size": 512,
    "tekken_special_tokens": 16,
    "max_context": 4096,
    "n_logical_sublayers": 9,
    "n_megatron_blocks": 6,
    "n_gdp_layers": 3,
    "gdp_heads": 4,
    "gdp_dk": 128,
    "gdp_dv": 64,
    "gdp_householder_p": 3,
    "gdp_conv_kernel": 4,
    "n_dsa_layers": 2,
    "dsa_q_heads": 16,
    "dsa_kv_heads": 1,
    "dsa_head_dim": 256,
    "dsa_kv_latent_dim": 512,
    "dsa_idx_heads": 4,
    "dsa_idx_dim": 128,
    "dsa_topk": 64,
    "nope": True,
    "n_dense_layers": 1,
    "dense_hidden_dim": 512,
    "n_moe_layers": 3,
    "n_experts": 16,
    "experts_top_k": 4,
    "latent_dim": 256,
    "expert_hidden_dim": 256,
    "shared_hidden_dim": 256,
    "routed_scale": 3.16,
    "clamp_scale": 16.0,
    "wide_streams": 3,
    "wide_max_forget": 0.1,
    "rms_eps": 1e-5,
    "expert_norm_absorbed": True,
    "screen_vocab_size": 512,
    "draft_ctx_rows": 64,
}

# 6 Megatron blocks covering all 4 topologies: M, -, ME, *E
TINY_BLOCKS = [
    {"lid": 0, "topo": "M",  "mixer": "gdp_p3",      "ffn": "none",         "mixer_slot": 0, "ffn_slot": -1},
    {"lid": 1, "topo": "-",  "mixer": "none",        "ffn": "dense_relu2",  "mixer_slot": -1, "ffn_slot": 0},
    {"lid": 2, "topo": "ME", "mixer": "gdp_p3",      "ffn": "shortcut_moe", "mixer_slot": 1, "ffn_slot": 0},
    {"lid": 3, "topo": "*E", "mixer": "nope_dsa_mqa","ffn": "shortcut_moe", "mixer_slot": 0, "ffn_slot": 1},
    {"lid": 4, "topo": "M",  "mixer": "gdp_p3",      "ffn": "none",         "mixer_slot": 2, "ffn_slot": -1},
    {"lid": 5, "topo": "*E", "mixer": "nope_dsa_mqa","ffn": "shortcut_moe", "mixer_slot": 1, "ffn_slot": 2},
]

CODEC_NAMES = {
    CODEC_S3_K: "S3_K",
    CODEC_S4_K: "S4_K",
    CODEC_S6_K: "S6_K",
    CODEC_S2_E8P: "S2_E8P",
    CODEC_S8_K: "S8_K",
    CODEC_MXFP4: "MXFP4",
}

ALL_FIXTURE_CODECS = (CODEC_MXFP4, CODEC_S2_E8P, CODEC_S3_K, CODEC_S4_K, CODEC_S6_K, CODEC_S8_K)


def pack_f32_list(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def build_core_sections(seed: int = 20261218) -> Dict[str, object]:
    rng = FastRng(seed)
    c = TINY_CFG
    D = c["dim"]
    V = c["vocab_size"]
    n_moe = c["n_moe_layers"]
    n_exp = c["n_experts"]

    sec1 = bytearray()
    idx1: List[dict] = []
    tensors_f64: Dict[str, List[float]] = {}

    def add1_raw(name: str, fmt: str, shape: List[int], raw: bytes, f64_vals: List[float] | None = None) -> None:
        pad = (-len(sec1)) % TENSOR_ALIGN
        if pad:
            sec1.extend(b"\x00" * pad)
        off = len(sec1)
        sec1.extend(raw)
        idx1.append({"name": name, "format": fmt, "shape": shape, "offset": off, "bytes": len(raw)})
        if f64_vals is not None:
            tensors_f64[name] = f64_vals

    def add1_f32(name: str, shape: List[int], vals: List[float]) -> None:
        add1_raw(name, "F32", shape, pack_f32_list(vals), [float(x) for x in vals])

    def add1_quant(name: str, rows: int, cols: int, code: int, scale: float) -> None:
        raw, dec = make_fast_matrix(rng, rows, cols, code, scale)
        add1_raw(name, CODEC_NAMES[code], [rows, cols], raw, dec)

    # Trunk embeddings, norm, lm_head, E8P table, and STRP profile
    add1_quant("model.word_embeddings.weight", V, D, CODEC_S8_K, 0.25)
    add1_f32("model.norm.weight", [D], [1.0 + 0.05 * x for x in rng.vec(D, 1.0)])
    add1_quant("lm_head.weight", V, D, CODEC_S8_K, 0.12)
    add1_raw("sq.e8p_tables", "U8", [256, 8], E8P_TABLE_BYTES)

    # Build Section 3 + 4 experts first so STRP records exact slab sizes
    sec3 = bytearray(n_moe * n_exp * 32)
    sec4 = bytearray()
    strp_bytes = bytearray()
    experts_decoded: Dict[Tuple[int, int], Tuple[List[float], List[float], int, int]] = {}
    lat_dim = c["latent_dim"]
    exp_hid = c["expert_hidden_dim"]

    for m in range(n_moe):
        moe_lid = [b["lid"] for b in TINY_BLOCKS if b["ffn_slot"] == m][0]
        for eid in range(n_exp):
            # Mix all 6 codecs deterministically
            c1 = ALL_FIXTURE_CODECS[(m * 5 + eid) % len(ALL_FIXTURE_CODECS)]
            c2 = ALL_FIXTURE_CODECS[(m * 5 + eid + 1) % len(ALL_FIXTURE_CODECS)]
            w1_raw, w1_dec = make_fast_matrix(rng, exp_hid, lat_dim, c1, 0.08)
            w2_raw, w2_dec = make_fast_matrix(rng, lat_dim, exp_hid, c2, 0.08)
            w2_off = align_up(len(w1_raw), TENSOR_ALIGN)
            pad_mid = w2_off - len(w1_raw)
            slab = pad16k(w1_raw + (b"\x00" * pad_mid) + w2_raw)
            body_off = len(sec4)
            sec4.extend(slab)

            p_hit = f32_round(max(0.01, (n_exp - eid) / float(n_exp * 2)))
            gate_mass = f32_round(p_hit * 1.25)
            # flags bit 1 = w2_fwht128
            flags = 0x2
            struct.pack_into(
                EXP_STRUCT.format, sec3, (m * n_exp + eid) * 32,
                eid, c1, c2, len(slab) // PAGE, flags,
                body_off, len(slab), w2_off, moe_lid, f32_to_bits(p_hit)
            )
            strp_bytes.extend(STRP_STRUCT.pack(m, eid, p_hit, gate_mass, len(slab)))
            experts_decoded[(m, eid)] = (w1_dec, w2_dec, c1, c2)

    strp_blob = b"STRP" + struct.pack("<I", n_moe * n_exp) + bytes(strp_bytes)
    add1_raw("sq.expert_profile_strp", "U8", [len(strp_blob)], strp_blob)

    # Per-block weights (WideResidual logits + norms + mixers + FFNs)
    H_gdp = c["gdp_heads"]
    dk_gdp = c["gdp_dk"]
    dv_gdp = c["gdp_dv"]
    P_gdp = c["gdp_householder_p"]
    q_dim = H_gdp * dk_gdp
    k_dim = H_gdp * P_gdp * dk_gdp
    v_dim = H_gdp * P_gdp * dv_gdp
    conv_ch = q_dim + k_dim + v_dim
    gate_dim = H_gdp * dv_gdp

    for blk in TINY_BLOCKS:
        lid = blk["lid"]
        p = f"model.layers.{lid}"
        # WideResidual logits
        add1_f32(f"{p}.wide.read_logits", [3], rng.vec(3, 0.3))
        add1_f32(f"{p}.wide.write_logits", [3], rng.vec(3, 0.3))
        add1_f32(f"{p}.wide.ret_logits", [3], rng.vec(3, 0.3))

        if blk["mixer"] != "none":
            add1_f32(f"{p}.input_layernorm.weight", [D], [1.0 + 0.05 * x for x in rng.vec(D, 1.0)])
            pa = f"{p}.attention"
            if blk["mixer"] == "gdp_p3":
                add1_quant(f"{pa}.q_proj.weight", q_dim, D, CODEC_S4_K, 0.08)
                add1_quant(f"{pa}.k_proj.weight", k_dim, D, CODEC_S4_K, 0.08)
                add1_quant(f"{pa}.v_proj.weight", v_dim, D, CODEC_S4_K, 0.08)
                add1_quant(f"{pa}.g_proj.weight", gate_dim, D, CODEC_S4_K, 0.08)
                add1_quant(f"{pa}.o_proj.weight", D, gate_dim, CODEC_S8_K, 0.06)
                add1_f32(f"{pa}.conv1d.weight", [conv_ch, 4], rng.vec(conv_ch * 4, 0.25))
                add1_f32(f"{pa}.f_proj.weight", [H_gdp, D], rng.vec(H_gdp * D, 0.1))
                add1_f32(f"{pa}.b_proj.weight", [H_gdp * P_gdp, D], rng.vec(H_gdp * P_gdp * D, 0.1))
                add1_f32(f"{pa}.A_log", [H_gdp], [math.log(0.8 + 0.1 * i) for i in range(H_gdp)])
                add1_f32(f"{pa}.dt_bias", [H_gdp], rng.vec(H_gdp, 0.2))
                add1_f32(f"{pa}.o_norm.weight", [dv_gdp], [1.0 + 0.05 * x for x in rng.vec(dv_gdp, 1.0)])
            elif blk["mixer"] == "nope_dsa_mqa":
                qh = c["dsa_q_heads"]
                hd = c["dsa_head_dim"]
                kvl = c["dsa_kv_latent_dim"]
                add1_quant(f"{pa}.q_proj.weight", qh * hd, D, CODEC_S8_K, 0.06)
                add1_quant(f"{pa}.kv_proj.weight", kvl, D, CODEC_S8_K, 0.06)
                add1_quant(f"{pa}.o_proj.weight", D, qh * hd, CODEC_S8_K, 0.06)
                add1_f32(f"{pa}.attn_sinks", [qh], rng.vec(qh, 0.1))
                add1_quant(f"{pa}.idx_q_proj.weight", c["dsa_idx_heads"] * c["dsa_idx_dim"], D, CODEC_S4_K, 0.08)
                add1_quant(f"{pa}.idx_k_proj.weight", c["dsa_idx_dim"], D, CODEC_S4_K, 0.08)

        if blk["ffn"] != "none":
            add1_f32(f"{p}.post_attention_layernorm.weight", [D], [1.0 + 0.05 * x for x in rng.vec(D, 1.0)])
            pm = f"{p}.mlp"
            if blk["ffn"] == "dense_relu2":
                add1_quant(f"{pm}.w1.weight", c["dense_hidden_dim"], D, CODEC_S8_K, 0.08)
                add1_quant(f"{pm}.w2.weight", D, c["dense_hidden_dim"], CODEC_S8_K, 0.06)
            elif blk["ffn"] == "shortcut_moe":
                add1_f32(f"{pm}.gate.weight", [n_exp, D], rng.vec(n_exp * D, 0.12))
                add1_f32(f"{pm}.gate.expert_bias", [n_exp], rng.vec(n_exp, 0.04))
                add1_quant(f"{pm}.shared_expert.w1.weight", c["shared_hidden_dim"], D, CODEC_S6_K, 0.08)
                add1_quant(f"{pm}.shared_expert.w2.weight", D, c["shared_hidden_dim"], CODEC_S6_K, 0.06)

    sec1_b = pad16k(bytes(sec1))
    sec3_b = pad16k(bytes(sec3))
    sec4_b = pad16k(bytes(sec4))

    # Section 2: 512-row MXFP4 draft screening head + k=2 lookahead router
    sec2 = bytearray()
    idx2: List[dict] = []

    def add2_raw(name: str, fmt: str, shape: List[int], raw: bytes) -> None:
        pad = (-len(sec2)) % TENSOR_ALIGN
        if pad:
            sec2.extend(b"\x00" * pad)
        off = len(sec2)
        sec2.extend(raw)
        idx2.append({"name": name, "format": fmt, "shape": shape, "offset": off, "bytes": len(raw)})

    scr_raw, _ = make_fast_matrix(rng, c["screen_vocab_size"], D, CODEC_MXFP4, 0.1)
    add2_raw("dmtp5.screen_head.weight", "MXFP4", [c["screen_vocab_size"], D], scr_raw)
    for m in range(n_moe):
        la_raw, _ = make_fast_matrix(rng, n_exp, D, CODEC_S8_K, 0.1)
        add2_raw(f"lookahead_router_k2.layers.{m}.weight", "S8_K", [n_exp, D], la_raw)
        add2_raw(f"lookahead_router_k2.layers.{m}.bias", "F32", [n_exp], pack_f32_list(rng.vec(n_exp, 0.05)))
    sec2_b = pad16k(bytes(sec2))

    # Section 5: "STCHK31\0" binary self-check golden vectors for all 6 codecs
    # Exact wire format (§2.6): 16 B header ("STCHK31\0", num_records, flags) followed by
    # per-codec records: [u32 code_id, u32 raw_bytes_len, raw_bytes, pad_to_4, 256 x float32 ref]
    w5 = rng.vec(256, 0.08)
    sec5_raw = bytearray()
    sec5_raw.extend(CHK_STRUCT.pack(MAGIC_SELFCHECK, len(ALL_FIXTURE_CODECS), 0))
    for code in ALL_FIXTURE_CODECS:
        enc = encode_matrix(w5, 1, 256, code)
        dec = decode_matrix(enc, 1, 256, code)
        sec5_raw.extend(struct.pack("<II", int(code), len(enc)))
        sec5_raw.extend(enc)
        pad4 = (-len(sec5_raw)) % 4
        if pad4:
            sec5_raw.extend(b"\x00" * pad4)
        sec5_raw.extend(pack_f32_list(dec))
    sec5_b = pad16k(bytes(sec5_raw))

    manifest = {
        "format": "strata/1.2",
        "arch": c["arch"],
        "page_alignment_bytes": PAGE,
        "num_physical_layers": n_moe,
        "num_experts_per_layer": n_exp,
        "config": c,
        "blocks": TINY_BLOCKS,
        "trunk_tensors": idx1,
        "section2_tensors": idx2,
    }
    return {
        "manifest": manifest,
        "sec1": sec1_b,
        "sec2": sec2_b,
        "sec3": sec3_b,
        "sec4": sec4_b,
        "sec5": sec5_b,
        "tensors_f64": tensors_f64,
        "experts_decoded": experts_decoded,
    }


def write_strata_v12(out_path: str, sections: Dict[int, bytes], flags: int = 1,
                     profile: int = 0, part_index: int = 0, part_count: int = 0,
                     companion_sha256: bytes = b"\x00" * 32) -> None:
    """Writes a 16 KiB page-aligned `.strata v1.2` file (Sections 0..5)."""
    order = [1, 2, 3, 4, 5, 0]
    cur = PAGE
    entries: Dict[int, bytes] = {}
    for sid in order:
        sb = sections.get(sid, b"")
        assert len(sb) % PAGE == 0
        sha = hashlib.sha256(sb).digest()
        off = cur if len(sb) > 0 else 0
        entries[sid] = SEC_STRUCT.pack(off, len(sb), sha, sid, 0, len(sb))
        cur += len(sb)

    hdr = bytearray(PAGE)
    hdr[0:8] = MAGIC_V12
    struct.pack_into("<IHHHHH", hdr, 8, flags, profile, 6, 1, part_index, part_count)
    for sid in range(6):
        hdr[0x20 + 64 * sid : 0x20 + 64 * (sid + 1)] = entries[sid]
    hdr[0x1A0:0x1C0] = companion_sha256[:32]

    with open(out_path, "wb") as f:
        f.write(hdr)
        for sid in order:
            sb = sections.get(sid, b"")
            if sb:
                f.write(sb)


def write_dmtp5_fixture(out_path: str, seed: int = 20261219) -> None:
    rng = FastRng(seed)
    c = TINY_CFG
    D = c["dim"]
    rank = 64
    slots = 4

    sec1 = bytearray()
    idx1: List[dict] = []

    def add1(name: str, fmt: str, shape: List[int], raw: bytes) -> None:
        pad = (-len(sec1)) % TENSOR_ALIGN
        if pad:
            sec1.extend(b"\x00" * pad)
        off = len(sec1)
        sec1.extend(raw)
        idx1.append({"name": name, "format": fmt, "shape": shape, "offset": off, "bytes": len(raw)})

    dmtp_hdr = DMTP5_STRUCT.pack(
        MAGIC_DMTP5, 310, slots, rank, 64, c["screen_vocab_size"], 8,
        2.4, 0.35, 64, 1024, b"\x00" * 16
    )
    add1("dmtp5.header", "U8", [64], dmtp_hdr)
    add1("dmtp5.lora_A", "F32", [slots, rank, D], pack_f32_list(rng.vec(slots * rank * D, 0.05)))
    add1("dmtp5.lora_B", "F32", [slots, D, rank], pack_f32_list(rng.vec(slots * D * rank, 0.05)))
    add1("dmtp5.litetree_proj", "F32", [64, D], pack_f32_list(rng.vec(64 * D, 0.05)))
    sec1_b = pad16k(bytes(sec1))

    scr_raw, _ = make_fast_matrix(rng, c["screen_vocab_size"], D, CODEC_MXFP4, 0.1)
    idx2 = [{"name": "dmtp5.screen_head.weight", "format": "MXFP4", "shape": [c["screen_vocab_size"], D], "offset": 0, "bytes": len(scr_raw)}]
    sec2_b = pad16k(scr_raw)

    manifest = {
        "format": "strata/1.2",
        "arch": "nemochonk_dmtp5_v31",
        "page_alignment_bytes": PAGE,
        "profile": 4,
        "dmtp5": {
            "version": 310,
            "num_continuation_slots": slots,
            "lora_rank": rank,
            "screen_vocab_size": c["screen_vocab_size"],
            "dynamic_ctx_rows": 1024,
        },
        "trunk_tensors": idx1,
        "section2_tensors": idx2,
    }
    sec0_b = zstd_write_raw_frame(json.dumps(manifest).encode("utf-8"))
    write_strata_v12(out_path, {0: sec0_b, 1: sec1_b, 2: sec2_b}, flags=1, profile=4)


# -----------------------------------------------------------------------------
# Exact FP64/FP32 Reference Forward Pass for 12 Tokens
# -----------------------------------------------------------------------------
def _rms(vec: Sequence[float], w: Sequence[float] | None, eps: float) -> List[float]:
    d = len(vec)
    ss = sum(x * x for x in vec)
    inv = 1.0 / math.sqrt(ss / d + eps)
    if w is None:
        return [vec[i] * inv for i in range(d)]
    return [vec[i] * inv * w[i] for i in range(d)]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _matvec(mat: Sequence[float], rows: int, cols: int, x: Sequence[float]) -> List[float]:
    out = [0.0] * rows
    for r in range(rows):
        base = r * cols
        acc = 0.0
        for c in range(cols):
            acc += mat[base + c] * x[c]
        out[r] = acc
    return out


def compute_reference_forward(core: Dict[str, object], token_ids: Sequence[int]) -> Dict[str, object]:
    c = TINY_CFG
    D = c["dim"]
    V = c["vocab_size"]
    eps = c["rms_eps"]
    T = len(token_ids)
    t_f64: Dict[str, List[float]] = core["tensors_f64"]  # type: ignore[assignment]
    exp_dec: Dict[Tuple[int, int], Tuple[List[float], List[float], int, int]] = core["experts_decoded"]  # type: ignore[assignment]

    emb_w = t_f64["model.word_embeddings.weight"]
    embeds = [list(emb_w[tok * D : (tok + 1) * D]) for tok in token_ids]

    # 3-stream WideResidual initialized equally across streams
    H_streams = [[[embeds[t][d] for d in range(D)] for _ in range(3)] for t in range(T)]

    block_outputs: Dict[str, List[List[float]]] = {}
    for blk in TINY_BLOCKS:
        lid = blk["lid"]
        p = f"model.layers.{lid}"
        r_l = t_f64[f"{p}.wide.read_logits"]
        w_l = t_f64[f"{p}.wide.write_logits"]
        ret_l = t_f64[f"{p}.wide.ret_logits"]
        alpha = [_sigmoid(r_l[s]) for s in range(3)]
        w_wr = [2.0 * _sigmoid(w_l[s]) for s in range(3)]
        gamma = [1.0 - c["wide_max_forget"] * _sigmoid(-ret_l[s]) for s in range(3)]

        # Read mix
        x_in = [
            [sum(alpha[s] * H_streams[t][s][d] for s in range(3)) for d in range(D)]
            for t in range(T)
        ]

        # Mixer sublayer
        if blk["mixer"] != "none":
            in_nw = t_f64[f"{p}.input_layernorm.weight"]
            h_norm = [_rms(x_in[t], in_nw, eps) for t in range(T)]
            pa = f"{p}.attention"
            if blk["mixer"] == "gdp_p3":
                H_gdp, dk, dv, P = c["gdp_heads"], c["gdp_dk"], c["gdp_dv"], c["gdp_householder_p"]
                q_dim, k_dim, v_dim = H_gdp * dk, H_gdp * P * dk, H_gdp * P * dv
                gate_dim = H_gdp * dv
                conv_w = t_f64[f"{pa}.conv1d.weight"]
                ql = [_matvec(t_f64[f"{pa}.q_proj.weight"], q_dim, D, h_norm[t]) for t in range(T)]
                kl = [_matvec(t_f64[f"{pa}.k_proj.weight"], k_dim, D, h_norm[t]) for t in range(T)]
                vl = [_matvec(t_f64[f"{pa}.v_proj.weight"], v_dim, D, h_norm[t]) for t in range(T)]
                gl = [_matvec(t_f64[f"{pa}.g_proj.weight"], gate_dim, D, h_norm[t]) for t in range(T)]
                fl = [_matvec(t_f64[f"{pa}.f_proj.weight"], H_gdp, D, h_norm[t]) for t in range(T)]
                bl = [_matvec(t_f64[f"{pa}.b_proj.weight"], H_gdp * P, D, h_norm[t]) for t in range(T)]
                A_log = t_f64[f"{pa}.A_log"]
                dt_bias = t_f64[f"{pa}.dt_bias"]
                onorm_w = t_f64[f"{pa}.o_norm.weight"]
                o_proj_w = t_f64[f"{pa}.o_proj.weight"]

                # Conv1d(k=4) + SiLU
                def run_conv(seq_mat: List[List[float]], ch_off: int, ch_len: int) -> List[List[float]]:
                    res = []
                    for t in range(T):
                        row = [0.0] * ch_len
                        for ch in range(ch_len):
                            w4 = conv_w[(ch_off + ch) * 4 : (ch_off + ch + 1) * 4]
                            acc = 0.0
                            for j in range(4):
                                idx = t - 3 + j
                                if idx >= 0:
                                    acc += w4[j] * seq_mat[idx][ch]
                            row[ch] = _silu(acc)
                        res.append(row)
                    return res

                qc = run_conv(ql, 0, q_dim)
                kc = run_conv(kl, q_dim, k_dim)
                vc = run_conv(vl, q_dim + k_dim, v_dim)
                S_gdp = [[[0.0] * dk for _ in range(dv)] for _ in range(H_gdp)]
                mix_out = [[0.0] * D for _ in range(T)]
                for t in range(T):
                    o_concat = []
                    for h in range(H_gdp):
                        q_h = qc[t][h * dk : (h + 1) * dk]
                        qn = math.sqrt(sum(v * v for v in q_h) + 1e-6)
                        q_h = [v / qn / math.sqrt(dk) for v in q_h]
                        decay = math.exp(-5.0 * _sigmoid(math.exp(A_log[h]) * (fl[t][h] + dt_bias[h])))
                        for r in range(dv):
                            for k_i in range(dk):
                                S_gdp[h][r][k_i] *= decay
                        for p_step in range(P):
                            ks = (h * P + p_step) * dk
                            vs = (h * P + p_step) * dv
                            k_p = kc[t][ks : ks + dk]
                            kn = math.sqrt(sum(v * v for v in k_p) + 1e-6)
                            k_p = [v / kn for v in k_p]
                            v_p = vc[t][vs : vs + dv]
                            beta = _sigmoid(bl[t][h * P + p_step])
                            for r in range(dv):
                                pred = sum(S_gdp[h][r][k_i] * k_p[k_i] for k_i in range(dk))
                                delta = beta * (v_p[r] - pred)
                                for k_i in range(dk):
                                    S_gdp[h][r][k_i] += k_p[k_i] * delta
                        o_h = [sum(S_gdp[h][r][k_i] * q_h[k_i] for k_i in range(dk)) for r in range(dv)]
                        o_n = _rms(o_h, onorm_w, eps)
                        g_h = gl[t][h * dv : (h + 1) * dv]
                        o_concat.extend([o_n[r] * _silu(g_h[r]) for r in range(dv)])
                    mix_out[t] = _matvec(o_proj_w, D, gate_dim, o_concat)
            else:
                # NoPE 16:1 512-Latent Sparse-MQA + DSA Top-K Indexer
                qh, hd, kvl = c["dsa_q_heads"], c["dsa_head_dim"], c["dsa_kv_latent_dim"]
                idx_h, idx_d, topk = c["dsa_idx_heads"], c["dsa_idx_dim"], c["dsa_topk"]
                q_all = [_matvec(t_f64[f"{pa}.q_proj.weight"], qh * hd, D, h_norm[t]) for t in range(T)]
                kv_all = [_matvec(t_f64[f"{pa}.kv_proj.weight"], kvl, D, h_norm[t]) for t in range(T)]
                iq_all = [_matvec(t_f64[f"{pa}.idx_q_proj.weight"], idx_h * idx_d, D, h_norm[t]) for t in range(T)]
                ik_all = [_matvec(t_f64[f"{pa}.idx_k_proj.weight"], idx_d, D, h_norm[t]) for t in range(T)]
                sinks = t_f64[f"{pa}.attn_sinks"]
                o_proj_w = t_f64[f"{pa}.o_proj.weight"]
                scale = 1.0 / math.sqrt(hd)
                mix_out = [[0.0] * D for _ in range(T)]
                for t in range(T):
                    # Lightning indexer causal top-k
                    sc_idx = []
                    for j in range(t + 1):
                        s_tot = sum(max(0.0, sum(iq_all[t][h * idx_d + d] * ik_all[j][d] for d in range(idx_d))) for h in range(idx_h))
                        sc_idx.append((s_tot, j))
                    sc_idx.sort(key=lambda pair: (-pair[0], pair[1]))
                    sel = [pair[1] for pair in sc_idx[:topk]]
                    out_h = []
                    for h in range(qh):
                        qh_vec = q_all[t][h * hd : (h + 1) * hd]
                        logits_k = [sum(qh_vec[d] * kv_all[j][d] for d in range(hd)) * scale for j in sel]
                        m_max = max([sinks[h]] + logits_k)
                        ws = [math.exp(v - m_max) for v in logits_k]
                        z = math.exp(sinks[h] - m_max) + sum(ws)
                        ctx = [sum((ws[idx_pos] / z) * kv_all[j][256 + d] for idx_pos, j in enumerate(sel)) for d in range(hd)]
                        out_h.extend(ctx)
                    mix_out[t] = _matvec(o_proj_w, D, qh * hd, out_h)

            for t in range(T):
                for s in range(3):
                    for d in range(D):
                        H_streams[t][s][d] = gamma[s] * H_streams[t][s][d] + w_wr[s] * mix_out[t][d]
            x_in = [
                [sum(alpha[s] * H_streams[t][s][d] for s in range(3)) for d in range(D)]
                for t in range(T)
            ]

        # FFN sublayer
        if blk["ffn"] != "none":
            post_nw = t_f64[f"{p}.post_attention_layernorm.weight"]
            cur = [_rms(x_in[t], post_nw, eps) for t in range(T)]
            pm = f"{p}.mlp"
            if blk["ffn"] == "dense_relu2":
                w1 = t_f64[f"{pm}.w1.weight"]
                w2 = t_f64[f"{pm}.w2.weight"]
                ffn_out = []
                for t in range(T):
                    h1 = _matvec(w1, c["dense_hidden_dim"], D, cur[t])
                    a1 = [min(max(v, 0.0), c["clamp_scale"]) ** 2 for v in h1]
                    ffn_out.append(_matvec(w2, D, c["dense_hidden_dim"], a1))
            else:
                m_slot = blk["ffn_slot"]
                gw = t_f64[f"{pm}.gate.weight"]
                gb = t_f64[f"{pm}.gate.expert_bias"]
                sw1 = t_f64[f"{pm}.shared_expert.w1.weight"]
                sw2 = t_f64[f"{pm}.shared_expert.w2.weight"]
                ffn_out = []
                for t in range(T):
                    r_logits = _matvec(gw, c["n_experts"], D, cur[t])
                    sigs = [_sigmoid(v) for v in r_logits]
                    scs = [(sigs[e] + gb[e], -e) for e in range(c["n_experts"])]
                    scs.sort(reverse=True)
                    chosen = [-pair[1] for pair in scs[: c["experts_top_k"]]]
                    sum_sig = sum(sigs[e] for e in chosen) + 1e-20
                    weights = [(sigs[e] / sum_sig) * c["routed_scale"] for e in chosen]

                    routed_acc = [0.0] * D
                    for k_i, eid in enumerate(chosen):
                        w1_dec, w2_dec, _, _ = exp_dec[(m_slot, eid)]
                        h1 = _matvec(w1_dec, c["expert_hidden_dim"], D, cur[t])
                        a1 = [min(max(v, 0.0), c["clamp_scale"]) ** 2 for v in h1]
                        a1_fwht = fwht128_list(a1)
                        ye = _matvec(w2_dec, D, c["expert_hidden_dim"], a1_fwht)
                        for d in range(D):
                            routed_acc[d] += weights[k_i] * ye[d]
                    routed_norm1 = _rms(routed_acc, None, eps)
                    sh_h = _matvec(sw1, c["shared_hidden_dim"], D, cur[t])
                    sh_a = [min(max(v, 0.0), c["clamp_scale"]) ** 2 for v in sh_h]
                    sh_y = _matvec(sw2, D, c["shared_hidden_dim"], sh_a)
                    ffn_out.append([routed_norm1[d] + sh_y[d] for d in range(D)])

            for t in range(T):
                for s in range(3):
                    for d in range(D):
                        H_streams[t][s][d] = gamma[s] * H_streams[t][s][d] + w_wr[s] * ffn_out[t][d]
            x_in = [
                [sum(alpha[s] * H_streams[t][s][d] for s in range(3)) for d in range(D)]
                for t in range(T)
            ]

        block_outputs[f"block_{lid}_f32"] = [[f32_round(v) for v in row] for row in x_in]

    final_nw = t_f64["model.norm.weight"]
    lm_w = t_f64["lm_head.weight"]
    final_normed = [_rms(x_in[t], final_nw, eps) for t in range(T)]
    logits = [_matvec(lm_w, V, D, final_normed[t]) for t in range(T)]
    top1 = [max(range(V), key=lambda i, row=logits[t]: (row[i], -i)) for t in range(T)]
    top8 = [
        [idx for _, idx in sorted([(logits[t][i], -i) for i in range(V)], reverse=True)[:8]]
        for t in range(T)
    ]
    top8 = [[-neg_i for neg_i in row] for row in top8]

    return {
        "token_ids": list(token_ids),
        "dim": D,
        "vocab_size": V,
        "embed_f32": [[f32_round(v) for v in row] for row in embeds],
        "block_outputs": block_outputs,
        "final_norm_f32": [[f32_round(v) for v in row] for row in final_normed],
        "logits_f32": [[f32_round(v) for v in row] for row in logits],
        "logits_f64_last": logits[-1],
        "top1_tokens": top1,
        "top8_tokens": top8,
    }


def make_all(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    core = build_core_sections(seed=20261218)

    # 1. Core `.strata v1.2` fixture
    sec0_core = zstd_write_raw_frame(json.dumps(core["manifest"]).encode("utf-8"))  # type: ignore[arg-type]
    core_path = os.path.join(out_dir, "nemochonk_tiny.strata")
    write_strata_v12(
        core_path,
        {
            0: sec0_core,
            1: core["sec1"],  # type: ignore[dict-item]
            2: core["sec2"],  # type: ignore[dict-item]
            3: core["sec3"],  # type: ignore[dict-item]
            4: core["sec4"],  # type: ignore[dict-item]
            5: core["sec5"],  # type: ignore[dict-item]
        },
        flags=1,
        profile=0,
    )

    # 2. Multi-part pair split cleanly at Section 3/4 boundary
    sec4_bytes: bytes = core["sec4"]  # type: ignore[assignment]
    sec3_bytes: bytes = core["sec3"]  # type: ignore[assignment]
    sec4_sha = hashlib.sha256(sec4_bytes).digest()
    sec3_sha = hashlib.sha256(sec3_bytes).digest()

    mp_manifest_1 = dict(core["manifest"])  # type: ignore[arg-type]
    mp_manifest_1["multipart"] = {
        "part_index": 1,
        "part_count": 2,
        "split_section": 4,
        "parts": ["nemochonk_multipart-01.strata", "nemochonk_multipart-02.strata"],
    }
    mp_sec0_1 = zstd_write_raw_frame(json.dumps(mp_manifest_1).encode("utf-8"))
    mp_path_1 = os.path.join(out_dir, "nemochonk_multipart-01.strata")
    write_strata_v12(
        mp_path_1,
        {0: mp_sec0_1, 1: core["sec1"], 2: core["sec2"], 3: sec3_bytes, 5: core["sec5"]},  # type: ignore[dict-item]
        flags=0x101,
        profile=0,
        part_index=1,
        part_count=2,
        companion_sha256=sec4_sha,
    )

    mp_manifest_2 = {
        "format": "strata/1.2",
        "arch": TINY_CFG["arch"],
        "page_alignment_bytes": PAGE,
        "multipart": {"part_index": 2, "part_count": 2, "split_section": 4},
    }
    mp_sec0_2 = zstd_write_raw_frame(json.dumps(mp_manifest_2).encode("utf-8"))
    mp_path_2 = os.path.join(out_dir, "nemochonk_multipart-02.strata")
    write_strata_v12(
        mp_path_2,
        {0: mp_sec0_2, 4: sec4_bytes},
        flags=0x101,
        profile=0,
        part_index=2,
        part_count=2,
        companion_sha256=sec3_sha,
    )

    # 3. DMTP-5 drafter fixture
    dmtp5_path = os.path.join(out_dir, "nemochonk_dmtp5_tiny.strata")
    write_dmtp5_fixture(dmtp5_path)

    # 4. 12-token FP64/FP32 forward reference
    token_ids = [5, 17, 100, 42, 7, 300, 12, 9, 33, 2, 64, 201]
    ref_out = compute_reference_forward(core, token_ids)
    ref_path = os.path.join(out_dir, "ref_forward.json")
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(ref_out, f, indent=2)

    print(
        f"make-all wrote: {core_path} ({os.path.getsize(core_path)} B), "
        f"{mp_path_1} ({os.path.getsize(mp_path_1)} B), "
        f"{mp_path_2} ({os.path.getsize(mp_path_2)} B), "
        f"{dmtp5_path} ({os.path.getsize(dmtp5_path)} B), {ref_path}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk Python Reference & .strata v1.2 Fixture Generator")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p_all = sp.add_parser("make-all", help="Generate core, multipart, DMTP-5, and ref_forward.json fixtures")
    p_all.add_argument("out_dir")
    args = ap.parse_args()
    if args.cmd == "make-all":
        make_all(args.out_dir)


if __name__ == "__main__":
    main()
