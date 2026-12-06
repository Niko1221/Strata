# qwen4_strata_reader.py - .strata v1.1 reader with numpy decoders (S1.5, S2_K..S6_K, S2_E8P, S8_K) and FWHT-128, from the Q4-REFPY reference (engine/tests/q4lite/ref/q4_strata.py).
# The manifest is read with zstandard when it is installed, else from the JSON file named by Q4S_MANIFEST.
"""Minimal .strata v1.1 reader + codec decoders for the Qwen4 reference (numpy only for decode, torch for glue).

Container (see engine/src/artifact/strata_reader.cpp + strata_layout.hpp):
  header frame 16 KiB: magic 'STRATA\\0 01 01', <IHH flags profile nsec at 8, section table at 0x20 (64 B entries:
  <QQ32sIIQ file_offset byte_length sha256 section_id flags reserved).  S0 manifest is zstd (at the END of the file),
  S1 trunk tensors (manifest offsets relative to S1.file_offset), S2 pre-knowing, S3 expert directory (32 B entries),
  S4 expert bodies (S4.file_offset + body_offset), S5 selfcheck.
Codec decoders follow the Ling hand-off golden (ling32_squant_codecs_v11.py): superblock of 256 weights =
  fp16 D (2 B), 4 x u8 sub-scales u (eff = D*u/255 per 64 weights), payload.
S2_E8P uses the file's own sq.e8p_tables (U8 [256,8]).
"""
from __future__ import annotations

import json
import mmap
import struct
from typing import Dict, List, Tuple

import numpy as np
try:
    import zstandard
except ImportError:
    zstandard = None

QK_S = 256
CODE_IDS = {"S1.25": 0, "S1.5": 1, "S2_K": 2, "S3_K": 3, "S4_K": 4, "S5_K": 5, "S6_K": 6, "S2_E8P": 7, "S8_K": 8}
ID_TO_NAME = {v: k for k, v in CODE_IDS.items()}
SB_BYTES = {"S1.25": 48, "S1.5": 58, "S2_K": 70, "S2_E8P": 70, "S3_K": 102, "S4_K": 134, "S5_K": 166, "S6_K": 198,
            "S8_K": 262}

_T5 = np.zeros((256, 5), dtype=np.int8)
for _v in range(243):
    _x = _v
    for _j in range(5):
        _T5[_v, _j] = (_x % 3) - 1
        _x //= 3


def decode_sk(raw, code: str, e8p_table: np.ndarray | None = None) -> np.ndarray:
    """raw: bytes-like / uint8 array of n_sb superblocks -> float32 1-D array of n_sb*256 weights."""
    sb = SB_BYTES[code]
    b = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw.reshape(-1)
    b = b.reshape(-1, sb)
    n = b.shape[0]
    D = np.ascontiguousarray(b[:, :2]).view(np.float16).reshape(n).astype(np.float32)
    u = b[:, 2:6].astype(np.float32)
    eff = (D[:, None] * (u / 255.0))[:, :, None]  # [n,4,1]
    pl = b[:, 6:]
    if code == "S2_E8P":
        pairs = pl.reshape(n, 4, 8, 2)
        idx = pairs[..., 0].astype(np.int64)
        sgn = pairs[..., 1].astype(np.int32)
        mag = e8p_table.astype(np.float32)[idx]  # [n,4,8,8]
        sh = np.arange(8, dtype=np.int32)
        neg = ((sgn[..., None] >> sh) & 1).astype(np.float32)
        signed = mag * (1.0 - 2.0 * neg)
        return (signed.reshape(n, 4, 64) * eff).reshape(n * QK_S)
    if code == "S1.5":
        tr = _T5[pl.astype(np.int64)].reshape(n, 260)[:, :256].reshape(n, 4, 64).astype(np.float32)
        return (tr * eff).reshape(n * QK_S)
    if code == "S8_K":
        q = pl.view(np.int8).astype(np.float32).reshape(n, 4, 64)
        return (q * eff).reshape(n * QK_S)
    bits = int(code[1])
    half = ((1 << bits) - 1) / 2.0
    if bits == 2:
        q = np.stack([(pl >> (2 * j)) & 3 for j in range(4)], axis=2).reshape(n, QK_S)
    elif bits == 3:
        p_lo, p_hi = pl[:, :64], pl[:, 64:96]
        lo = np.stack([(p_lo >> (2 * j)) & 3 for j in range(4)], axis=2).reshape(n, QK_S)
        hi = np.stack([(p_hi >> j) & 1 for j in range(8)], axis=2).reshape(n, QK_S)
        q = lo | (hi << 2)
    elif bits == 4:
        q = np.stack([pl & 15, (pl >> 4) & 15], axis=2).reshape(n, QK_S)
    elif bits == 5:
        p_lo, p_hi = pl[:, :128], pl[:, 128:160]
        lo = np.stack([p_lo & 15, (p_lo >> 4) & 15], axis=2).reshape(n, QK_S)
        hi = np.stack([(p_hi >> j) & 1 for j in range(8)], axis=2).reshape(n, QK_S)
        q = lo | (hi << 4)
    elif bits == 6:
        p_lo, p_hi = pl[:, :128], pl[:, 128:192]
        lo = np.stack([p_lo & 15, (p_lo >> 4) & 15], axis=2).reshape(n, QK_S)
        hi = np.stack([(p_hi >> (2 * j)) & 3 for j in range(4)], axis=2).reshape(n, QK_S)
        q = lo | (hi << 4)
    else:
        raise ValueError(code)
    qf = q.astype(np.float32).reshape(n, 4, 64) - half
    return (qf * eff).reshape(n * QK_S)


def decode_sk_parts(raw, code: str):
    """The same weights as decode_sk, as (qi, dd): integer codes qi int8 [n, 256] and the scale of each 64-group dd float32 [n, 4], with
    weight = qi * dd exactly (the half-integer codes S2_K..S6_K are doubled: qi = 2 (q - half), dd = eff / 2).  S1.5 and S8_K: qi = the trit / the int8, dd = eff.
    Not for S2_E8P (magnitudes from a table)."""
    sb = SB_BYTES[code]
    b = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw.reshape(-1)
    b = b.reshape(-1, sb)
    n = b.shape[0]
    D = np.ascontiguousarray(b[:, :2]).view(np.float16).reshape(n).astype(np.float32)
    u = b[:, 2:6].astype(np.float32)
    eff = D[:, None] * (u / 255.0)   # [n, 4]
    pl = b[:, 6:]
    if code == "S1.5":
        tr = _T5[pl.astype(np.int64)].reshape(n, 260)[:, :256]
        return tr.astype(np.int8), eff.astype(np.float32)
    if code == "S8_K":
        return pl.view(np.int8).reshape(n, 256).copy(), eff.astype(np.float32)
    if code == "S2_E8P":
        raise ValueError(code)
    bits = int(code[1])
    full = decode_sk(raw, code, None).reshape(n, 4, 64)
    # recover the integer codes from the float weights' own scale: q2 = 2 (q - half) = round(2 w / eff)
    with np.errstate(divide="ignore", invalid="ignore"):
        q2 = np.where(eff[:, :, None] > 0, np.rint(2.0 * full / eff[:, :, None]), 0.0)
    if np.abs(q2).max() > 127:
        raise ValueError("%s: code out of the int8 range" % code)
    return q2.reshape(n, 256).astype(np.int8), (eff / 2.0).astype(np.float32)


def fwht128_cols(x: np.ndarray) -> np.ndarray:
    """Normalised Walsh-Hadamard (Sylvester order) on every consecutive 128 block of the last axis."""
    shp = x.shape
    a = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 128).copy()
    h = 1
    while h < 128:
        a = a.reshape(-1, 128 // (2 * h), 2, h)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, 128)
        h *= 2
    a *= np.float32(1.0 / np.sqrt(128.0))
    return a.reshape(shp)


class Strata:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr = self.mm[:4096]
        assert hdr[:8] == b"STRATA\x00\x01", hdr[:8]
        self.flags, self.profile, self.nsec = struct.unpack_from("<IHH", hdr, 8)
        probe = struct.unpack_from("<Q", hdr, 0x10)[0]
        off = 0x20 if probe < 4096 else 0x10
        self.sec: List[Tuple[int, int]] = []
        for i in range(self.nsec):
            fo, bl = struct.unpack_from("<QQ", hdr, off + i * 64)
            sid, fl = struct.unpack_from("<II", hdr, off + i * 64 + 48)
            assert sid == i
            self.sec.append((fo, bl))
        fo, bl = self.sec[0]
        import os
        mp = os.environ.get("Q4S_MANIFEST")
        self.manifest = json.load(open(mp)) if mp else json.loads(zstandard.ZstdDecompressor().decompressobj().decompress(self.mm[fo:fo + bl]))
        self.tensors: Dict[str, dict] = {t["name"]: t for t in self.manifest["trunk_tensors"]}
        d = self.mm[self.sec[3][0]:self.sec[3][0] + self.sec[3][1]]
        n = len(d) // 32
        ents = []
        for i in range(n):
            eid, gu, dn, cl, fl, o, bb, dno, a0, a1 = struct.unpack_from("<HBBHHQIIII", d, i * 32)
            ents.append((eid, gu, dn, cl, fl, o, bb, dno, a0, a1))
        self.dir = ents
        self.e8p = None
        if "sq.e8p_tables" in self.tensors:
            self.e8p = self.raw("sq.e8p_tables").reshape(256, 8)

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        o = self.sec[1][0] + t["offset"]
        return np.frombuffer(self.mm, dtype=np.uint8, count=t["bytes"], offset=o)

    def get(self, name: str) -> np.ndarray:
        """Decode a trunk tensor to float32 with its manifest shape."""
        t = self.tensors[name]
        fmt = t["format"]
        shp = tuple(t["shape"])
        r = self.raw(name)
        if fmt == "F32":
            return r.view(np.float32).reshape(shp).copy()
        if fmt == "BF16":
            a = r.view(np.uint16).astype(np.uint32) << 16
            return a.view(np.float32).reshape(shp).copy()
        if fmt == "F16":
            return r.view(np.float16).astype(np.float32).reshape(shp)
        if fmt in SB_BYTES:
            return decode_sk(r, fmt, self.e8p).reshape(shp)
        raise ValueError(fmt)

    def get_rows(self, name: str, rows) -> np.ndarray:
        """Decode selected rows of a 2-D S_K tensor (rows are multiples of K/256 superblocks)."""
        t = self.tensors[name]
        fmt = t["format"]
        R, K = t["shape"]
        sb = SB_BYTES[fmt]
        nsb = K // QK_S
        base = self.sec[1][0] + t["offset"]
        out = np.empty((len(rows), K), dtype=np.float32)
        for i, r in enumerate(rows):
            raw = np.frombuffer(self.mm, dtype=np.uint8, count=nsb * sb, offset=base + int(r) * nsb * sb)
            out[i] = decode_sk(raw, fmt, self.e8p)
        return out

    def expert_raw(self, layer: int, e: int):
        ent = self.dir[layer * 256 + e]
        o = self.sec[4][0] + ent[5]
        return ent, np.frombuffer(self.mm, dtype=np.uint8, count=ent[6], offset=o)
