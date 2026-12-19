#!/usr/bin/env python3
"""
tools/nemochonk_pack_audit.py

Zero-day Strata `.strata v1.2 / v3.1` pack auditor, R2 release-directory
verifier, and live `/v1/chat/completions` quality-gate regression harness for
`NemoChonk-Nano-95B-A7B` (`Ultra`, `Compact`, `DMTP5`, `Vision`).

100% first-party Strata Python tool (standard library only; optional `zstandard`
or Python 3.14 `compression.zstd` with pure-Python RFC 8878 stored/RLE fallback
and `zstd` / `strata-nemochonk` CLI fallback).

Usage:
  python3 tools/nemochonk_pack_audit.py --file path/to/model.strata [--verify-sha256] [--json]
  python3 tools/nemochonk_pack_audit.py --release-dir path/to/release [--strict] [--verify-sha256] [--json]
  python3 tools/nemochonk_pack_audit.py --quality-gate-endpoint http://127.0.0.1:8080 [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAGIC_V12 = b"STRATA\x00\x01"
MAGIC_SELFCHECK = b"STCHK31\x00"
MAGIC_DMTP5 = b"DMTP5V31"
PAGE_ALIGN = 16384
TENSOR_ALIGN = 256
NUM_SECTIONS = 6
MAX_MANIFEST_BYTES = 256 * 1024 * 1024
SHA_CHUNK_BYTES = 4 * 1024 * 1024

SEC_STRUCT = struct.Struct("<QQ32sIIQ")
EXP_STRUCT = struct.Struct("<HBBHHQIIII")
STRP_STRUCT = struct.Struct("<HHffI")
DMTP5_STRUCT = struct.Struct("<8sIIIIIIffII16s")
CHK_STRUCT = struct.Struct("<8sII")

PROFILE_NAMES = {
    0: "TieredCore",
    1: "UnifiedCore",
    3: "VisionShard",
    4: "DrafterShard",
}

# (profile, architecture) -> (kind, real). The real release packs use the
# `nemochonk_mistral5_*` / `nemochonk_pixtral_*` tags (the real DMTP5 pack is header
# profile 0); the synthetic CTest fixtures use the older `nemochonk_*_v31` tags.
ARCH_RULES = {
    (0, "nemochonk_mistral5_nano_95b_a7b"): ("core", True),
    (1, "nemochonk_mistral5_nano_95b_a7b"): ("core", True),
    (0, "nemochonk_mistral5_nano_95b_a7b_dmtp5"): ("drafter", True),
    (4, "nemochonk_mistral5_nano_95b_a7b_dmtp5"): ("drafter", True),
    (3, "nemochonk_pixtral_vision_30l"): ("vision", True),
    (0, "nemochonk_nano_v31"): ("core", False),
    (1, "nemochonk_nano_v31"): ("core", False),
    (3, "nemochonk_vision_v31"): ("vision", False),
    (4, "nemochonk_dmtp5_v31"): ("drafter", False),
}


def accepted_archs(profile: int) -> List[str]:
    return [a for (p, a) in ARCH_RULES if p == profile]


CODEC_IDS_BY_NAME = {
    "S2_K": 2, "S3_K": 3, "S4_K": 4, "S5_K": 5, "S6_K": 6, "S2_E8P": 7, "S8_K": 8, "MXFP4": 9,
    "BF16": 16, "F32": 17, "I32": 18, "I16": 19, "U16": 20, "F16": 20, "U8": 21, "I8": 21,
}
ELEM_BYTES = {16: 2, 17: 4, 18: 4, 19: 2, 20: 2, 21: 1}


def encoded_matrix_bytes(rows: int, cols: int, code: int) -> Optional[int]:
    n = rows * cols
    if code in ELEM_BYTES:
        return n * ELEM_BYTES[code]
    if code == CODEC_MXFP4:
        return n // 2 + n // 32
    sb = SB_BYTES_256.get(code)
    return None if sb is None else (n // 256) * sb


def tensor_code_id(t: Dict[str, Any]) -> Optional[int]:
    cid = t.get("code_id")
    if isinstance(cid, int) and not isinstance(cid, bool):
        return cid
    fmt = t.get("format") or t.get("dtype") or t.get("codec")
    return CODEC_IDS_BY_NAME.get(str(fmt).upper()) if fmt is not None else None


def shape_rows_cols(shape: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(shape, list) or not shape or not all(isinstance(d, int) and d >= 0 for d in shape):
        return None
    if len(shape) == 1:
        return 1, shape[0]
    r = 1
    for d in shape[:-1]:
        r *= d
    return r, shape[-1]


def fwht128(x: List[float]) -> List[float]:
    """Normalized 128-block Walsh-Hadamard transform (same as engine fwht128_inplace)."""
    out = list(x)
    inv = 1.0 / math.sqrt(128.0)
    for b0 in range(0, len(out) - len(out) % 128, 128):
        h = 1
        while h < 128:
            for i in range(b0, b0 + 128, 2 * h):
                for j in range(i, i + h):
                    u, v = out[j], out[j + h]
                    out[j], out[j + h] = u + v, u - v
            h *= 2
        for i in range(b0, b0 + 128):
            out[i] *= inv
    return out

CODEC_S2_K = 2
CODEC_S3_K = 3
CODEC_S4_K = 4
CODEC_S5_K = 5
CODEC_S6_K = 6
CODEC_S2_E8P = 7
CODEC_S8_K = 8
CODEC_MXFP4 = 9
CODEC_BF16 = 16
CODEC_F32 = 17

CODEC_NAMES = {
    CODEC_S2_K: "S2_K",
    CODEC_S3_K: "S3_K",
    CODEC_S4_K: "S4_K",
    CODEC_S5_K: "S5_K",
    CODEC_S6_K: "S6_K",
    CODEC_S2_E8P: "S2_E8P",
    CODEC_S8_K: "S8_K",
    CODEC_MXFP4: "MXFP4",
    CODEC_BF16: "BF16",
    CODEC_F32: "F32",
}

SB_BYTES_256 = {
    CODEC_S2_K: 70,
    CODEC_S3_K: 102,
    CODEC_S4_K: 134,
    CODEC_S5_K: 166,
    CODEC_S6_K: 198,
    CODEC_S2_E8P: 70,
    CODEC_S8_K: 262,
    CODEC_MXFP4: 136,
    CODEC_BF16: 512,
    CODEC_F32: 1024,
}

E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _build_canonical_e8p_table() -> List[Tuple[int, ...]]:
    rows: List[Tuple[int, ...]] = []
    rows.append((0,) * 8)
    for a in range(8):
        for b in range(a + 1, 8):
            v = [0] * 8
            v[a] = 2
            v[b] = 2
            rows.append(tuple(v))
    rows.append((1,) * 8)
    for p in range(8):
        v = [0] * 8
        v[p] = 4
        rows.append(tuple(v))
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    v = [0] * 8
                    v[a] = v[b] = v[c] = v[d] = 2
                    rows.append(tuple(v))
    for p in range(8):
        v = [1] * 8
        v[p] = 3
        rows.append(tuple(v))
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    for e in range(d + 1, 8):
                        for f in range(e + 1, 8):
                            v = [0] * 8
                            v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2
                            rows.append(tuple(v))
    for a in range(8):
        for b in range(a + 1, 8):
            v = [1] * 8
            v[a] = v[b] = 3
            rows.append(tuple(v))
    for p4 in range(8):
        rem = [i for i in range(8) if i != p4]
        for i in range(7):
            for j in range(i + 1, 7):
                if ((p4 + rem[i] + rem[j]) & 1) == 0:
                    v = [0] * 8
                    v[p4] = 4
                    v[rem[i]] = 2
                    v[rem[j]] = 2
                    rows.append(tuple(v))
    assert len(rows) == 256
    return rows


_E8P_TABLE = _build_canonical_e8p_table()


def _dequant_selfcheck_record(code_id: int, raw: bytes, e8p_tab: Optional[List[Tuple[int, ...]]] = None) -> List[float]:
    if code_id == CODEC_F32:
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw))
    if code_id == CODEC_BF16:
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}H", raw)
        return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in vals]
    if code_id == CODEC_MXFP4:
        n_blk = len(raw) // 17
        n = n_blk * 32
        half_n = n // 2
        plane0 = raw[:half_n]
        plane1 = raw[half_n:]
        out = [0.0] * n
        for b in range(n_blk):
            e = plane1[b]
            sc = float("nan") if e == 255 else math.ldexp(1.0, e - 127)
            base = b * 32
            po = b * 16
            for j in range(16):
                bv = plane0[po + j]
                out[base + 2 * j] = E2M1_TABLE[bv & 0xF] * sc
                out[base + 2 * j + 1] = E2M1_TABLE[(bv >> 4) & 0xF] * sc
        return out
    if code_id == CODEC_S2_E8P:
        tab = e8p_tab or _E8P_TABLE
        nsb = len(raw) // 70
        out = [0.0] * (nsb * 256)
        for sb in range(nsb):
            bo = sb * 70
            d16 = struct.unpack_from("<e", raw, bo)[0]
            u = raw[bo + 2 : bo + 6]
            for g in range(4):
                eff = d16 * (u[g] / 255.0)
                for c8 in range(8):
                    pos = bo + 6 + (g * 8 + c8) * 2
                    cb = raw[pos]
                    sgn = raw[pos + 1]
                    row = tab[cb]
                    base = sb * 256 + g * 64 + c8 * 8
                    for j in range(8):
                        mag = float(row[j])
                        val = 0.0 if row[j] == 0 else (-mag if ((sgn >> j) & 1) else mag)
                        out[base + j] = val * eff
        return out

    sb_sz = SB_BYTES_256.get(code_id, 0)
    if sb_sz <= 0 or code_id not in (CODEC_S2_K, CODEC_S3_K, CODEC_S4_K, CODEC_S5_K, CODEC_S6_K, CODEC_S8_K):
        raise ValueError(f"Unsupported Section 5 codec id {code_id}")
    nsb = len(raw) // sb_sz
    out = [0.0] * (nsb * 256)
    half = 0.0 if code_id == CODEC_S8_K else ((1 << code_id) - 1) * 0.5
    for sb in range(nsb):
        bo = sb * sb_sz
        d16 = struct.unpack_from("<e", raw, bo)[0]
        u = raw[bo + 2 : bo + 6]
        pl = bo + 6
        for g in range(4):
            eff = d16 * (u[g] / 255.0)
            base = sb * 256 + g * 64
            for j in range(64):
                idx = g * 64 + j
                if code_id == CODEC_S8_K:
                    b = raw[pl + idx]
                    q = float(b - 256 if b >= 128 else b)
                elif code_id == CODEC_S2_K:
                    q = float((raw[pl + (idx >> 2)] >> (2 * (idx & 3))) & 0x3) - half
                elif code_id == CODEC_S3_K:
                    lo = (raw[pl + (idx >> 2)] >> (2 * (idx & 3))) & 0x3
                    hi = (raw[pl + 64 + (idx >> 3)] >> (idx & 7)) & 0x1
                    q = float(lo | (hi << 2)) - half
                elif code_id == CODEC_S4_K:
                    q = float((raw[pl + (idx >> 1)] >> (4 * (idx & 1))) & 0xF) - half
                elif code_id == CODEC_S5_K:
                    lo = (raw[pl + (idx >> 1)] >> (4 * (idx & 1))) & 0xF
                    hi = (raw[pl + 128 + (idx >> 3)] >> (idx & 7)) & 0x1
                    q = float(lo | (hi << 4)) - half
                else:  # CODEC_S6_K
                    lo = (raw[pl + (idx >> 1)] >> (4 * (idx & 1))) & 0xF
                    hi = (raw[pl + 128 + (idx >> 2)] >> (2 * (idx & 3))) & 0x3
                    q = float(lo | (hi << 4)) - half
                out[base + j] = q * eff
    return out


def _verify_section5_json(
    s5: bytes, e8p_tab: Optional[List[Tuple[int, ...]]]
) -> Tuple[bool, List[Dict[str, Any]], int, str]:
    """Real-pack Section 5: u32 json_len + JSON {version, seed, x_offset, records[]} + blob.

    Each record's encoded bytes are decoded and compared to the stored fp16 reference
    (1e-3 relative) and to dot_f32 = dot(dec, x), dot_fwht128 = dot(dec, FWHT128(x))
    (1e-4 of sum |dec * x|). Offsets are relative to the blob start (4 + json_len).
    Returns (ok, records, version, error).
    """
    recs_out: List[Dict[str, Any]] = []
    json_len = struct.unpack_from("<I", s5, 0)[0]
    if json_len == 0 or 4 + json_len > len(s5) or s5[4:5] != b"{":
        return False, recs_out, 0, f"Invalid Section 5: neither STCHK31\\0 header nor u32 json_len + JSON (json_len={json_len})"
    try:
        j = json.loads(s5[4 : 4 + json_len].decode("utf-8"))
    except Exception as exc:
        return False, recs_out, 0, f"Section 5 JSON parse error: {exc}"
    ver = j.get("version") if isinstance(j, dict) else None
    recs = j.get("records") if isinstance(j, dict) else None
    x_off = j.get("x_offset") if isinstance(j, dict) else None
    if ver not in (31, 11) or not isinstance(recs, list) or not recs or not isinstance(x_off, int):
        return False, recs_out, ver if isinstance(ver, int) else 0, \
            f"Section 5 JSON has unsupported version={ver!r} or no records / x_offset"
    blob = s5[4 + json_len :]
    for ri, r in enumerate(recs):
        where = f"Section 5 record {ri}"
        try:
            cid, n = int(r["code_id"]), int(r["n_elems"])
            eo, eb, do = int(r["enc_offset"]), int(r["enc_bytes"]), int(r["dec_f16_offset"])
        except Exception:
            return False, recs_out, ver, f"{where} lacks code_id / n_elems / enc_offset / enc_bytes / dec_f16_offset"
        cname = CODEC_NAMES.get(cid)
        if cname is None or cid in (CODEC_BF16, CODEC_F32):
            return False, recs_out, ver, f"{where} has unsupported code_id={cid}"
        if r.get("code") is not None and r.get("code") != cname:
            return False, recs_out, ver, f"{where} code {r.get('code')!r} does not match code_id={cid} ({cname})"
        unit = 32 if cid == CODEC_MXFP4 else 256
        if n <= 0 or n % unit != 0 or n % 128 != 0:
            return False, recs_out, ver, f"{where} ({cname}) has invalid n_elems={n}"
        if eb != encoded_matrix_bytes(1, n, cid):
            return False, recs_out, ver, f"{where} ({cname}) enc_bytes={eb} != {encoded_matrix_bytes(1, n, cid)}"
        if eo + eb > len(blob) or do + 2 * n > len(blob) or x_off + 4 * n > len(blob) or min(eo, do, x_off) < 0:
            return False, recs_out, ver, f"{where} ({cname}) enc/dec/x range exceeds the Section 5 blob"
        got = _dequant_selfcheck_record(cid, blob[eo : eo + eb], e8p_tab)
        ref = struct.unpack_from(f"<{n}e", blob, do)
        x = struct.unpack_from(f"<{n}f", blob, x_off)
        max_abs = 0.0
        max_rel = 0.0
        for ei in range(n):
            d = abs(got[ei] - ref[ei])
            if math.isnan(d) or d > 1e-3 * abs(ref[ei]) + 1e-7:
                return False, recs_out, ver, f"{where} ({cname}) decode mismatch at elem {ei}: got={got[ei]}, fp16 reference={ref[ei]}"
            max_abs = max(max_abs, d)
            if ref[ei] != 0.0:
                max_rel = max(max_rel, d / abs(ref[ei]))
        rec = {"code": cname, "code_id": cid, "n_elems": n, "max_abs_err": max_abs, "max_rel_err": max_rel}
        if "dot_f32" in r and "dot_fwht128" in r:
            xf = fwht128(list(x))
            dot = sum(g * xv for g, xv in zip(got, x))
            dotw = sum(g * xv for g, xv in zip(got, xf))
            mag = sum(abs(g * xv) for g, xv in zip(got, x))
            magw = sum(abs(g * xv) for g, xv in zip(got, xf))
            rec.update({"dot_f32_ref": r["dot_f32"], "dot_f32_got": dot,
                        "dot_fwht_ref": r["dot_fwht128"], "dot_fwht_got": dotw})
            if not abs(dot - float(r["dot_f32"])) <= 1e-4 * mag + 1e-6:
                return False, recs_out, ver, f"{where} ({cname}) dot(dec, x)={dot} != stored dot_f32 {r['dot_f32']}"
            if not abs(dotw - float(r["dot_fwht128"])) <= 1e-4 * magw + 1e-6:
                return False, recs_out, ver, f"{where} ({cname}) dot(dec, FWHT128(x))={dotw} != stored dot_fwht128 {r['dot_fwht128']}"
        rec["ok"] = True
        recs_out.append(rec)
    return True, recs_out, ver, ""


# -----------------------------------------------------------------------------
# ZSTD Decompression (stdlib 3.14 / zstandard / pure-Python raw+RLE / CLI fallback)
# -----------------------------------------------------------------------------
def _decompress_zstd_raw_or_rle(raw: bytes) -> Optional[bytes]:
    """Decode ZSTD frames containing only stored/RLE blocks and skippable frames."""
    pos = 0
    n = len(raw)
    while pos + 4 <= n:
        magic = struct.unpack_from("<I", raw, pos)[0]
        if (magic & 0xFFFFFFF0) == 0x184D2A50:
            if pos + 8 > n:
                raise ValueError("Truncated ZSTD skippable frame")
            slen = struct.unpack_from("<I", raw, pos + 4)[0]
            pos += 8 + slen
            continue
        if magic != 0xFD2FB528:
            raise ValueError("Section 0 is not a valid ZSTD frame")
        if pos + 5 > n:
            raise ValueError("Truncated ZSTD frame header")
        desc = raw[pos + 4]
        pos += 5
        single = bool((desc >> 5) & 1)
        if not single:
            pos += 1
        dict_id_flag = desc & 3
        pos += (0, 1, 2, 4)[dict_id_flag]
        fcs_flag = desc >> 6
        fcs_bytes = (1 if single else 0, 2, 4, 8)[fcs_flag]
        pos += fcs_bytes
        has_checksum = bool((desc >> 2) & 1)
        out = bytearray()
        while True:
            if pos + 3 > n:
                raise ValueError("Truncated ZSTD block header")
            bh = raw[pos] | (raw[pos + 1] << 8) | (raw[pos + 2] << 16)
            pos += 3
            last = bh & 1
            btype = (bh >> 1) & 3
            bsize = bh >> 3
            if btype == 0:
                if pos + bsize > n:
                    raise ValueError("Truncated ZSTD raw block")
                out.extend(raw[pos : pos + bsize])
                pos += bsize
            elif btype == 1:
                if pos + 1 > n:
                    raise ValueError("Truncated ZSTD RLE block")
                out.extend(raw[pos : pos + 1] * bsize)
                pos += 1
            else:
                return None  # compressed block requires zstd decoder
            if len(out) > MAX_MANIFEST_BYTES:
                raise ValueError("Section 0 manifest exceeds maximum allowed size")
            if last:
                if has_checksum:
                    pos += 4
                return bytes(out)
    raise ValueError("Section 0 contains no ZSTD manifest payload")


def decompress_section0(raw: bytes, path: Optional[Path] = None, strata_bin: Optional[str] = None) -> Tuple[bytes, str]:
    """Return (decompressed_bytes, decoder_used)."""
    if not raw:
        raise ValueError("Section 0 manifest is empty")
    try:
        from compression import zstd as py_zstd  # type: ignore[import-not-found]
        return py_zstd.decompress(raw), "python-stdlib-compression.zstd"
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]
        dctx = zstandard.ZstdDecompressor()
        # Step over any leading skippable frames cleanly
        pos = 0
        while pos + 8 <= len(raw):
            magic = struct.unpack_from("<I", raw, pos)[0]
            if (magic & 0xFFFFFFF0) == 0x184D2A50:
                pos += 8 + struct.unpack_from("<I", raw, pos + 4)[0]
                continue
            break
        return dctx.decompress(raw[pos:], max_output_size=MAX_MANIFEST_BYTES), "python-zstandard"
    except ImportError:
        pass

    raw_decoded = _decompress_zstd_raw_or_rle(raw)
    if raw_decoded is not None:
        return raw_decoded, "python-rfc8878-raw"

    zstd_cli = shutil.which("zstd")
    if zstd_cli:
        proc = subprocess.run([zstd_cli, "-dc", "--no-check"], input=raw, capture_output=True, timeout=30)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout, "cli-zstd"

    if path is not None:
        exe = strata_bin or shutil.which("strata-nemochonk")
        if exe and os.path.isfile(exe):
            proc = subprocess.run([exe, "--gpu-plan", "--json", "--model", str(path)],
                                  capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and proc.stdout.strip():
                raise RuntimeError(
                    "Section 0 uses ZSTD compression and neither Python zstandard nor zstd CLI is installed "
                    f"(strata-nemochonk header probe succeeded: {proc.stdout.strip()[:200]})"
                )
    raise RuntimeError("Section 0 uses ZSTD compression and no ZSTD decoder (python zstandard / zstd CLI) is available")


# -----------------------------------------------------------------------------
# Multipart & Header Helpers
# -----------------------------------------------------------------------------
_MP_RE = re.compile(r"^(?P<prefix>.+-)(?P<digits>\d{2,6})\.strata$")


def parse_multipart_suffix(path: Path) -> Optional[Tuple[str, int, int]]:
    m = _MP_RE.match(str(path))
    if not m:
        return None
    digits = m.group("digits")
    num = int(digits)
    if num == 0 or num > 65535:
        return None
    return m.group("prefix"), num, len(digits)


def format_part_path(prefix: str, part_num: int, width: int) -> Path:
    return Path(f"{prefix}{part_num:0{width}d}.strata")


def stream_file_range_sha256(fp, offset: int, length: int) -> str:
    fp.seek(offset)
    h = hashlib.sha256()
    rem = length
    while rem > 0:
        chunk = fp.read(min(SHA_CHUNK_BYTES, rem))
        if not chunk:
            raise ValueError(f"Unexpected EOF while hashing at offset {offset + (length - rem)}")
        h.update(chunk)
        rem -= len(chunk)
    return h.hexdigest()


def stream_whole_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(SHA_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_single_part_header(path: Path) -> Tuple[int, Dict[str, Any], List[Dict[str, Any]]]:
    if not path.exists():
        raise ValueError(f"Missing .strata file: {path}")
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Not a regular file: {path}")
    fsize = st.st_size
    if fsize < PAGE_ALIGN:
        raise ValueError(f"Truncated .strata file '{path}' ({fsize} < {PAGE_ALIGN} B)")
    if fsize % PAGE_ALIGN != 0:
        raise ValueError(f"File size {fsize} B is not 16 KiB ({PAGE_ALIGN} B) aligned in '{path}'")

    with open(path, "rb") as fp:
        frame = fp.read(PAGE_ALIGN)
    if len(frame) != PAGE_ALIGN:
        raise ValueError(f"Short 16 KiB header read in '{path}'")
    if frame[:8] != MAGIC_V12:
        raise ValueError(f"Invalid .strata magic in '{path}' (expected STRATA\\0\\x01)")

    flags, profile, num_sec, tile_layout_id, part_index, part_count = struct.unpack_from("<IHHHHH", frame, 8)
    if num_sec != NUM_SECTIONS:
        raise ValueError(f"Invalid num_sections={num_sec} in '{path}'")
    if tile_layout_id >= 4096:
        raise ValueError(f"Invalid tile_layout_id={tile_layout_id} in '{path}'")
    if profile not in PROFILE_NAMES:
        raise ValueError(f"Unsupported profile={profile} in '{path}'")

    sections: List[Dict[str, Any]] = []
    live_ranges: List[Tuple[int, int, int]] = []
    for s in range(NUM_SECTIONS):
        fo, bl, sha_b, sid, sflags, res = SEC_STRUCT.unpack_from(frame, 0x20 + s * 64)
        if sid != s:
            raise ValueError(f"Section {s} entry has mismatched section_id={sid} in '{path}'")
        if bl > 0:
            if fo % PAGE_ALIGN != 0:
                raise ValueError(f"Section {s} file_offset={fo} is not 16 KiB aligned in '{path}'")
            if bl % PAGE_ALIGN != 0:
                raise ValueError(f"Section {s} byte_length={bl} is not 16 KiB aligned in '{path}'")
            if fo < PAGE_ALIGN or fo + bl > fsize:
                raise ValueError(f"Section {s} range [{fo}, +{bl}) exceeds file size {fsize} in '{path}'")
            live_ranges.append((fo, fo + bl, s))
        sections.append({
            "section_id": s,
            "file_offset": fo,
            "byte_length": bl,
            "sha256": sha_b.hex(),
            "sha256_bytes": sha_b,
            "flags": sflags,
            "reserved": res,
        })

    if not live_ranges:
        raise ValueError(f"All 6 sections are empty in '{path}'")
    live_ranges.sort()
    for i in range(1, len(live_ranges)):
        if live_ranges[i][0] < live_ranges[i - 1][1]:
            raise ValueError(f"Sections {live_ranges[i - 1][2]} and {live_ranges[i][2]} overlap in '{path}'")

    companion_sha = frame[0x1A0:0x1C0]
    hdr_info = {
        "flags": flags,
        "profile": profile,
        "num_sections": num_sec,
        "tile_layout_id": tile_layout_id,
        "part_index": part_index,
        "part_count": part_count,
        "companion_sha256": companion_sha.hex(),
        "companion_sha256_bytes": companion_sha,
    }
    return fsize, hdr_info, sections


def _find_manifest_key(manifest: Dict[str, Any], key: str) -> Any:
    mc = manifest.get("model_config") if isinstance(manifest.get("model_config"), dict) else None
    cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else None
    tc = cfg.get("text_config") if (cfg and isinstance(cfg.get("text_config"), dict)) else None
    for d in (mc, tc, cfg, manifest):
        if d is not None and key in d:
            return d[key]
    return None


def _find_first_present(manifest: Dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        v = _find_manifest_key(manifest, k)
        if v is not None:
            return v
    return None


def _read_unified_section(parts: List[Dict[str, Any]], section_id: int) -> bytes:
    chunks = []
    for pt in parts:
        sec = pt["sections"][section_id]
        if sec["byte_length"] > 0:
            with open(pt["path"], "rb") as fp:
                fp.seek(sec["file_offset"])
                chunks.append(fp.read(sec["byte_length"]))
    return b"".join(chunks)


def _read_unified_range(parts: List[Dict[str, Any]], section_id: int, rel_offset: int, byte_len: int) -> bytes:
    out = bytearray()
    cur = rel_offset
    rem = byte_len
    logical_base = 0
    for pt in parts:
        sec = pt["sections"][section_id]
        bl = sec["byte_length"]
        if bl == 0:
            continue
        sl_end = logical_base + bl
        if cur < sl_end:
            in_off = cur - logical_base
            take = min(rem, bl - in_off)
            with open(pt["path"], "rb") as fp:
                fp.seek(sec["file_offset"] + in_off)
                out.extend(fp.read(take))
            cur += take
            rem -= take
            if rem == 0:
                return bytes(out)
        logical_base = sl_end
    if rem != 0:
        raise ValueError(f"Incomplete unified read in section {section_id}")
    return bytes(out)


def audit_strata_file(
    path: Path,
    verify_sha256: bool = False,
    strata_bin: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "ok": False,
        "path": str(path),
        "part_paths": [],
        "profile": None,
        "profile_name": None,
        "arch": None,
        "vocab_size": None,
        "n_moe_layers": None,
        "n_experts": None,
        "total_file_bytes": 0,
        "part_count": 0,
        "section5_checked": False,
        "section5_ok": False,
        "section5_vectors_checked": 0,
        "sha256_verified_all": False,
        "elapsed_ms": 0.0,
        "codec_histogram": {},
        "sections": [],
        "errors": [],
        "warnings": [],
    }

    def finish() -> Dict[str, Any]:
        report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        report["ok"] = len(report["errors"]) == 0
        return report

    try:
        fsize1, hdr1, secs1 = _validate_single_part_header(path)
    except ValueError as exc:
        report["errors"].append(str(exc))
        return finish()

    profile = hdr1["profile"]
    report["profile"] = profile
    report["profile_name"] = PROFILE_NAMES[profile]

    mp_info = parse_multipart_suffix(path)
    if hdr1["part_index"] > 1 or (hdr1["part_count"] > 1 and hdr1["part_index"] != 1):
        report["errors"].append(
            f"Non-Part-1 shard entrypoint refused: '{path}' has part_index={hdr1['part_index']} "
            f"(part_count={hdr1['part_count']}); open -01.strata instead"
        )
        return finish()
    if hdr1["part_count"] <= 1 and mp_info is not None and mp_info[1] != 1:
        report["errors"].append(f"Non-Part-1 shard entrypoint refused: '{path}' carries suffix -{mp_info[1]}.strata")
        return finish()

    parts: List[Dict[str, Any]] = [{"path": path, "size": fsize1, "hdr": hdr1, "sections": secs1, "part_index": 1}]
    if hdr1["part_count"] > 1:
        n_parts = hdr1["part_count"]
        if mp_info is None or mp_info[1] != 1:
            report["errors"].append(
                f"Multi-part file '{path}' has part_count={n_parts} without -01.strata suffix"
            )
            return finish()
        if (hdr1["flags"] & 0x100) == 0:
            report["warnings"].append(f"Multi-part header flags lack 0x100 bit on '{path}'")
        prefix, _, width = mp_info
        for pi in range(2, n_parts + 1):
            pk_path = format_part_path(prefix, pi, width)
            try:
                fszk, hdrk, secsk = _validate_single_part_header(pk_path)
            except ValueError as exc:
                report["errors"].append(str(exc))
                return finish()
            if hdrk["part_index"] != pi:
                report["errors"].append(f"Shard '{pk_path}' has part_index={hdrk['part_index']}, expected {pi}")
                return finish()
            if hdrk["part_count"] != n_parts:
                report["errors"].append(f"Shard '{pk_path}' has part_count={hdrk['part_count']}, expected {n_parts}")
                return finish()
            if hdrk["profile"] != profile:
                report["errors"].append(f"Shard '{pk_path}' profile={hdrk['profile']} mismatches Part 1 ({profile})")
                return finish()
            if hdrk["tile_layout_id"] != hdr1["tile_layout_id"]:
                report["errors"].append(f"Shard '{pk_path}' tile_layout_id mismatches Part 1")
                return finish()
            parts.append({"path": pk_path, "size": fszk, "hdr": hdrk, "sections": secsk, "part_index": pi})

        if n_parts == 2:
            h1, s1 = parts[0]["hdr"], parts[0]["sections"]
            h2, s2 = parts[1]["hdr"], parts[1]["sections"]
            if any(h1["companion_sha256_bytes"]) and s1[4]["byte_length"] == 0 and s2[4]["byte_length"] > 0:
                if h1["companion_sha256"] not in (s2[4]["sha256"], h2["companion_sha256"]):
                    report["errors"].append("Part 1 companion_sha256 does not match Part 2 Section 4 digest")
            if any(h2["companion_sha256_bytes"]) and s2[3]["byte_length"] == 0 and s1[3]["byte_length"] > 0:
                if h2["companion_sha256"] not in (s1[3]["sha256"], h1["companion_sha256"]):
                    report["errors"].append("Part 2 companion_sha256 does not match Part 1 Section 3 digest")

    report["part_count"] = len(parts)
    report["part_paths"] = [str(p["path"]) for p in parts]
    report["total_file_bytes"] = sum(p["size"] for p in parts)

    if secs1[0]["byte_length"] == 0:
        report["errors"].append(f"Missing Section 0 ZSTD manifest in '{path}'")
        return finish()

    manifests: List[Dict[str, Any]] = []
    for idx, pt in enumerate(parts):
        s0 = pt["sections"][0]
        if s0["byte_length"] == 0:
            continue
        with open(pt["path"], "rb") as fp:
            fp.seek(s0["file_offset"])
            raw0 = fp.read(s0["byte_length"])
        try:
            jbytes, _ = decompress_section0(raw0, pt["path"], strata_bin=strata_bin)
            m = json.loads(jbytes.decode("utf-8"))
        except Exception as exc:
            report["errors"].append(f"Part {idx + 1} Section 0 ZSTD/JSON error: {exc}")
            return finish()
        if not isinstance(m, dict):
            report["errors"].append(f"Part {idx + 1} Section 0 manifest is not a JSON object")
            return finish()
        part_arch = _find_manifest_key(m, "arch") or _find_manifest_key(m, "architecture")
        if not isinstance(part_arch, str) or not part_arch:
            report["errors"].append(f"Part {idx + 1} Section 0 manifest missing 'arch'")
            return finish()
        if (profile, part_arch) not in ARCH_RULES:
            report["errors"].append(
                f"Part {idx + 1} arch mismatch for profile {profile}: got '{part_arch}', "
                f"expected one of {accepted_archs(profile)}"
            )
        manifests.append(m)

    manifest = manifests[0]
    report["arch"] = _find_manifest_key(manifest, "arch") or _find_manifest_key(manifest, "architecture")
    kind, real_pack = ARCH_RULES.get((profile, report["arch"]), ("unknown", False))
    report["kind"] = kind
    # Golden-36 top-1 recorded by the packer (committed QAT step, or step 0 on fallback)
    sq = manifest.get("stage3_qat_summary")
    if isinstance(sq, dict):
        g36 = sq.get("step0_golden36") if sq.get("fallback_to_step0") else sq.get("continuous_best_golden36")
        if not isinstance(g36, dict):
            g36 = sq.get("step0_golden36")
        if isinstance(g36, dict) and isinstance(g36.get("top1"), (int, float)):
            report["golden36_top1_pct"] = round(float(g36["top1"]) * 100.0, 4)
            report["golden36_positions"] = g36.get("positions")
    if real_pack:
        fv = manifest.get("format_version")
        if not isinstance(fv, str):
            report["errors"].append("Real pack manifest missing 'format_version'")
        elif fv != "strata_v3.1_c1.2":
            report["warnings"].append(f"Manifest format_version {fv!r} (this audit knows strata_v3.1_c1.2)")
        mp = manifest.get("profile")
        if isinstance(mp, int) and not isinstance(mp, bool) and mp != profile:
            report["errors"].append(f"Manifest profile {mp} does not match header profile {profile}")
        if isinstance(mp, str) and (("VISION" in mp) != (profile == 3)):
            report["errors"].append(f"Manifest profile {mp!r} does not match header profile {profile}")

    trunk_tensors = manifest.get("trunk_tensors") if isinstance(manifest.get("trunk_tensors"), list) else []
    trunk_map = {t["name"]: t for t in trunk_tensors if isinstance(t, dict) and isinstance(t.get("name"), str)}

    # vocab_size: the key (fixtures) or, on real core packs, the tok_embeddings / output.weight rows
    vocab_val = _find_manifest_key(manifest, "vocab_size")
    if vocab_val is not None:
        if not isinstance(vocab_val, int) or isinstance(vocab_val, bool) or vocab_val <= 0 or vocab_val > 16777216:
            report["errors"].append(f"Invalid manifest vocab_size={vocab_val!r}")
        else:
            report["vocab_size"] = vocab_val
    elif kind == "core" and ("tok_embeddings.weight" in trunk_map or "output.weight" in trunk_map):
        rows = set()
        for nm in ("tok_embeddings.weight", "output.weight"):
            shp = trunk_map.get(nm, {}).get("shape")
            if nm in trunk_map:
                rows.add(shp[0] if isinstance(shp, list) and len(shp) == 2 and isinstance(shp[0], int) else -1)
        if len(rows) != 1 or min(rows) <= 0 or max(rows) > 16777216:
            report["errors"].append(f"Vocab from tok_embeddings / output.weight rows is inconsistent: {sorted(rows)}")
        else:
            report["vocab_size"] = rows.pop()
    elif kind == "core":
        report["errors"].append("Core pack manifest has neither 'vocab_size' nor tok_embeddings / output.weight")
    elif profile == 4:
        sv = _find_manifest_key(manifest, "screen_vocab_size")
        if sv is None and isinstance(manifest.get("dmtp5"), dict):
            sv = manifest["dmtp5"].get("screen_vocab_size")
        if isinstance(sv, int) and sv > 0:
            report["vocab_size"] = sv

    sec1_len = sum(p["sections"][1]["byte_length"] for p in parts)
    sec2_len = sum(p["sections"][2]["byte_length"] for p in parts)
    sec3_len = sum(p["sections"][3]["byte_length"] for p in parts)
    sec4_len = sum(p["sections"][4]["byte_length"] for p in parts)
    sec5_len = sum(p["sections"][5]["byte_length"] for p in parts)

    sec2_list = (
        manifest.get("section2_preknowing")
        or manifest.get("section2_layout")
        or manifest.get("section2_tensors")
    )
    sec2_items: List[Dict[str, Any]] = []
    if isinstance(sec2_list, list):
        sec2_items = [x for x in sec2_list if isinstance(x, dict) and isinstance(x.get("name"), str)]
    elif isinstance(sec2_list, dict):
        sec2_items = [{"name": k, **v} for k, v in sec2_list.items() if isinstance(v, dict)]
    sec2_map = {x["name"]: x for x in sec2_items}

    for t in trunk_tensors:
        if not isinstance(t, dict):
            continue
        off = t.get("offset", -1)
        byt = t.get("bytes", -1)
        if not isinstance(off, int) or not isinstance(byt, int) or off < 0 or byt <= 0 or off + byt > sec1_len:
            report["errors"].append(f"Trunk tensor {t.get('name')!r} out of Section 1 bounds")
            break
    for b in sec2_items:
        off = b.get("offset", -1)
        byt = b.get("bytes", -1)
        if not isinstance(off, int) or not isinstance(byt, int) or off < 0 or byt <= 0 or off + byt > sec2_len:
            report["errors"].append(f"Section 2 blob {b.get('name')!r} out of Section 2 bounds")
            break

    # Real packs: bytes == shape x codec, 256 B aligned offsets, no overlapping trunk tensors
    def check_layout(what: str, t: Dict[str, Any]) -> bool:
        nm = t.get("name")
        code = tensor_code_id(t)
        rc = shape_rows_cols(t.get("shape"))
        if code is None or rc is None:
            report["errors"].append(f"{what} {nm!r} has unknown format/dtype or shape")
            return False
        rows, cols = rc
        n = rows * cols
        if n == 0 or (code in SB_BYTES_256 and code not in (CODEC_MXFP4, CODEC_BF16, CODEC_F32) and n % 256 != 0) or \
                (code == CODEC_MXFP4 and cols % 32 != 0):
            report["errors"].append(f"{what} {nm!r} shape {t.get('shape')} does not fit codec {code}")
            return False
        want = encoded_matrix_bytes(rows, cols, code)
        if want is None or t.get("bytes") != want:
            report["errors"].append(f"{what} {nm!r} bytes={t.get('bytes')} != {want} for shape {t.get('shape')} codec {code}")
            return False
        if t.get("offset", -1) % TENSOR_ALIGN != 0:
            report["errors"].append(f"{what} {nm!r} offset {t.get('offset')} is not 256 B aligned")
            return False
        return True

    if real_pack:
        spans = []
        for t in trunk_tensors:
            if not isinstance(t, dict) or not check_layout("Trunk tensor", t):
                break
            spans.append((t["offset"], t["offset"] + t["bytes"], t["name"]))
        spans.sort()
        for k in range(1, len(spans)):
            if spans[k][0] < spans[k - 1][1]:
                report["errors"].append(f"Trunk tensors {spans[k - 1][2]!r} and {spans[k][2]!r} overlap")
                break
        for b in sec2_items:
            if not check_layout("Section 2 blob", b):
                break

    # Profile-specific deep validation
    e8p_tab: Optional[List[Tuple[int, ...]]] = None
    if "sq.e8p_tables" in trunk_map and trunk_map["sq.e8p_tables"].get("bytes") == 2048:
        raw_e8p = _read_unified_range(parts, 1, trunk_map["sq.e8p_tables"]["offset"], 2048)
        e8p_tab = [tuple(raw_e8p[i * 8 : (i + 1) * 8]) for i in range(256)]

    if kind == "core" or (kind == "drafter" and real_pack):
        if sec1_len == 0:
            report["errors"].append("Core pack missing non-empty Section 1 trunk arena")

        n_moe = _find_first_present(manifest, ("n_moe_layers", "num_moe_layers", "num_physical_layers"))
        n_exp = _find_first_present(manifest, ("n_experts", "num_experts_per_layer", "num_experts"))
        if n_moe is None:
            # Real DMTP5 pack: no layer-count key; one MoE layer (`mtp_layers.0.router_biases`)
            rb = [t for t in trunk_tensors if isinstance(t, dict) and str(t.get("name", "")).endswith(".router_biases")]
            if rb:
                n_moe = len(rb)
                if n_exp is None and isinstance(rb[0].get("shape"), list) and rb[0]["shape"]:
                    n_exp = rb[0]["shape"][0]
        # expert matrix shapes: w1 [expert_hidden, latent], w2 [latent, expert_hidden]
        latent = 768
        for t in trunk_tensors:
            if isinstance(t, dict) and str(t.get("name", "")).endswith("routed_expert_down_proj.weight") and \
                    isinstance(t.get("shape"), list) and t["shape"]:
                latent = t["shape"][0]
                break
        expert_hidden = _find_first_present(manifest, ("expert_hidden_dim", "moe_intermediate_size")) or 4096
        if not isinstance(n_moe, int) or isinstance(n_moe, bool) or not isinstance(n_exp, int) or isinstance(n_exp, bool) or n_moe <= 0 or n_exp <= 0:
            report["errors"].append("Core pack manifest missing valid n_moe_layers / n_experts")
        else:
            report["n_moe_layers"] = n_moe
            report["n_experts"] = n_exp
            expected_experts = n_moe * n_exp
            if sec3_len == 0 or sec4_len == 0:
                report["errors"].append("Core pack missing non-empty Section 3 directory or Section 4 expert slabs")
            else:
                s3_raw = _read_unified_section(parts, 3)
                s3_flags = 0
                for pt in parts:
                    s3_flags |= pt["sections"][3]["flags"]
                # Section 3 flags bit 0 announces a trailing u16 vram_load_order; the real packs set
                # flags=1 on every section without one, so the order is taken only when it fits.
                has_order = (s3_flags & 1) != 0
                need_bytes = expected_experts * (34 if has_order else 32)
                if has_order and (not (need_bytes <= len(s3_raw) < need_bytes + PAGE_ALIGN) or
                                  not any(s3_raw[expected_experts * 32 : expected_experts * 34])):
                    has_order = False  # no order written, or only the all-zero 16 KiB padding
                    need_bytes = expected_experts * 32
                if len(s3_raw) < need_bytes or (len(s3_raw) - need_bytes) >= PAGE_ALIGN:
                    report["errors"].append(
                        f"Section 3 byte length {len(s3_raw)} does not match expected {expected_experts} experts"
                    )
                else:
                    slabs: List[Tuple[int, int, int]] = []
                    hist: Dict[str, int] = {}
                    entries = [EXP_STRUCT.unpack_from(s3_raw, i * 32) for i in range(expected_experts)]
                    # Real packs: aux0/aux1 = w1/w2 byte lengths (aux0 == w2_offset); fixtures: lid / p_hit float
                    aux_bytes = all(e[9] != 0 and e[8] == e[7] for e in entries)
                    report["expert_aux"] = "w1_w2_bytes" if aux_bytes else "lid_p_hit"
                    for i in range(expected_experts):
                        eid, c1, c2, _, _, boff, bbytes, w2off, aux0, aux1 = entries[i]
                        if eid >= n_exp:
                            report["errors"].append(f"Expert entry {i} has expert_id={eid} >= {n_exp}")
                            break
                        if boff % PAGE_ALIGN != 0 or bbytes <= 0 or bbytes % PAGE_ALIGN != 0:
                            report["errors"].append(f"Expert entry {i} slab not 16 KiB aligned (off={boff}, bytes={bbytes})")
                            break
                        if w2off <= 0 or w2off % TENSOR_ALIGN != 0 or w2off >= bbytes:
                            report["errors"].append(f"Expert entry {i} invalid w2_offset={w2off}")
                            break
                        if boff + bbytes > sec4_len:
                            report["errors"].append(f"Expert entry {i} slab exceeds Section 4 bounds")
                            break
                        if c1 not in CODEC_NAMES or c2 not in CODEC_NAMES:
                            report["errors"].append(f"Expert entry {i} invalid codec ids ({c1}, {c2})")
                            break
                        if aux_bytes:
                            w1_b = encoded_matrix_bytes(expert_hidden, latent, c1)
                            w2_b = encoded_matrix_bytes(latent, expert_hidden, c2)
                            want_body = ((w2off + aux1 + PAGE_ALIGN - 1) // PAGE_ALIGN) * PAGE_ALIGN
                            if aux0 != w1_b or aux1 != w2_b or bbytes != want_body:
                                report["errors"].append(
                                    f"Expert entry {i} ({CODEC_NAMES[c1]}, {CODEC_NAMES[c2]}) w1/w2 bytes {aux0}/{aux1} "
                                    f"body {bbytes} do not match codec sizes {w1_b}/{w2_b}"
                                )
                                break
                        else:
                            p_hit = struct.unpack("<f", struct.pack("<I", aux1))[0]
                            if not math.isfinite(p_hit) or p_hit < 0.0 or p_hit > 1.0:
                                report["errors"].append(f"Expert entry {i} invalid STRP p_hit={p_hit}")
                                break
                        if real_pack and eid != i % n_exp:
                            report["errors"].append(f"Expert entry {i} has expert_id={eid} (expected {i % n_exp})")
                            break
                        n1 = CODEC_NAMES[c1]
                        n2 = CODEC_NAMES[c2]
                        hist[n1] = hist.get(n1, 0) + 1
                        hist[n2] = hist.get(n2, 0) + 1
                        slabs.append((boff, boff + bbytes, i))

                    report["codec_histogram"] = dict(sorted(hist.items()))
                    slabs.sort()
                    for k in range(1, len(slabs)):
                        if slabs[k][0] < slabs[k - 1][1]:
                            report["errors"].append(
                                f"Section 4 expert slabs overlap between entries {slabs[k - 1][2]} and {slabs[k][2]}"
                            )
                            break

                    if has_order:
                        ord_off = expected_experts * 32
                        ord_vals = struct.unpack_from(f"<{expected_experts}H", s3_raw, ord_off)
                        if len(set(ord_vals)) != expected_experts or any(v >= expected_experts for v in ord_vals):
                            report["errors"].append("Section 3 vram_load_order contains invalid or duplicate indices")

        if "sq.expert_profile_strp" in trunk_map:
            t_strp = trunk_map["sq.expert_profile_strp"]
            raw_strp = _read_unified_range(parts, 1, t_strp["offset"], t_strp["bytes"])
            if len(raw_strp) < 8 or raw_strp[:4] != b"STRP":
                report["errors"].append("sq.expert_profile_strp missing 'STRP' magic")
            else:
                cnt = struct.unpack_from("<I", raw_strp, 4)[0]
                if len(raw_strp) < 8 + cnt * 16:
                    report["errors"].append("sq.expert_profile_strp payload truncated")
                elif isinstance(n_moe, int) and isinstance(n_exp, int) and cnt != n_moe * n_exp:
                    report["errors"].append(f"sq.expert_profile_strp count={cnt} mismatches {n_moe * n_exp}")
                else:
                    for r in range(cnt):
                        ms, eid, p_hit, gmass, _ = STRP_STRUCT.unpack_from(raw_strp, 8 + r * 16)
                        if (isinstance(n_moe, int) and ms >= n_moe) or (isinstance(n_exp, int) and eid >= n_exp):
                            report["errors"].append(f"STRP record {r} out-of-range slot/expert")
                            break
                        if not math.isfinite(p_hit) or p_hit < 0.0 or p_hit > 1.0:
                            report["errors"].append(f"STRP record {r} p_hit={p_hit} out of [0, 1]")
                            break
                        if not math.isfinite(gmass) or gmass < 0.0:
                            report["errors"].append(f"STRP record {r} invalid gate_mass={gmass}")
                            break
        elif "strp_prior_f32" in sec2_map:
            t_pr = sec2_map["strp_prior_f32"]
            raw_pr = _read_unified_range(parts, 2, t_pr["offset"], t_pr["bytes"])
            n_floats = len(raw_pr) // 4
            vals = struct.unpack(f"<{n_floats}f", raw_pr[: n_floats * 4])
            for idx_p, p in enumerate(vals):
                if not math.isfinite(p) or p < 0.0 or p > 1.0:
                    report["errors"].append(f"strp_prior_f32[{idx_p}]={p} out of [0, 1]")
                    break

        if real_pack:
            # The manifest's own expert codec counts must match the directory
            cc = manifest.get("rco_summary", {}).get("codec_counts") if isinstance(manifest.get("rco_summary"), dict) else None
            if isinstance(cc, dict):
                for cname, cnt in cc.items():
                    have = report["codec_histogram"].get(cname, 0)
                    if have != cnt:
                        report["errors"].append(f"rco_summary.codec_counts[{cname}]={cnt} but the directory has {have}")
            tre = manifest.get("total_routed_experts")
            if tre is not None and isinstance(n_moe, int) and isinstance(n_exp, int) and tre != n_moe * n_exp:
                report["errors"].append(f"total_routed_experts={tre} but the directory has {n_moe * n_exp}")

        if kind == "drafter" and real_pack:
            for req in ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
                        "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wk.weight",
                        "mtp_layers.0.attention.wv.weight", "mtp_layers.0.attention.wo.weight",
                        "mtp_layers.0.gate.weight", "mtp_layers.0.router_biases",
                        "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w2.weight",
                        "dmtp5.slot_pos_emb", "dmtp5.lora_A", "dmtp5.lora_B", "dmtp5.W_tree",
                        "dmtp5.conf_head.weight", "dmtp5.conf_head.bias", "sq.e8p_tables"):
                if req not in trunk_map:
                    report["errors"].append(f"DMTP5 pack missing trunk tensor {req!r}")
            hot = manifest.get("hot_mxfp4_experts")
            cold = manifest.get("cold_s2_e8p_experts")
            hot_ids = manifest.get("hot_expert_ids")
            n_dir = (n_moe * n_exp) if isinstance(n_moe, int) and isinstance(n_exp, int) else -1
            if not isinstance(hot, int) or not isinstance(cold, int) or not isinstance(hot_ids, list) or \
                    hot + cold != n_dir or len(hot_ids) != hot:
                report["errors"].append(f"DMTP5 manifest hot/cold expert counts do not add up to the directory ({n_dir})")
            elif sec3_len > 0:
                s3_raw = _read_unified_section(parts, 3)
                hot_set = set(hot_ids)
                for i in range(n_dir):
                    eid, c1, c2 = EXP_STRUCT.unpack_from(s3_raw, i * 32)[:3]
                    want = CODEC_MXFP4 if eid in hot_set else CODEC_S2_E8P
                    if c1 != want or c2 != want:
                        report["errors"].append(f"DMTP5 expert {eid} codec does not match its hot/cold class")
                        break
            # Section 2 is a bare float32[n_experts] MTP routing prior that sums to 1
            if n_dir > 0 and sec2_len >= 4 * n_dir and not sec2_items:
                prior = struct.unpack_from(f"<{n_dir}f", _read_unified_range(parts, 2, 0, 4 * n_dir))
                if any((not math.isfinite(p)) or p < 0.0 or p > 1.0 for p in prior) or abs(sum(prior) - 1.0) > 1e-3:
                    report["errors"].append(f"DMTP5 Section 2 routing prior is not a float32[{n_dir}] distribution (sum={sum(prior)})")
            else:
                report["errors"].append("DMTP5 Section 2 does not hold the float32 routing prior")

    elif profile == 3:
        if real_pack:
            nl = manifest.get("num_hidden_layers")
            pre = "vision_encoder.transformer.layers."
            lids = {t["name"][len(pre):].split(".", 1)[0] for t in trunk_tensors
                    if isinstance(t, dict) and str(t.get("name", "")).startswith(pre)}
            if nl != len(lids):
                report["errors"].append(f"Vision num_hidden_layers={nl} but Section 1 holds {len(lids)} encoder layers")
        if sec1_len == 0:
            report["errors"].append("VisionShard missing non-empty Section 1")
        else:
            vis_tensors = trunk_tensors if trunk_tensors else (
                manifest.get("tensors") if isinstance(manifest.get("tensors"), list) else []
            )
            if not vis_tensors:
                report["errors"].append("VisionShard manifest declares 0 tensors")
            else:
                for vt in vis_tensors:
                    if not isinstance(vt, dict):
                        continue
                    off = vt.get("offset", -1)
                    byt = vt.get("bytes", -1)
                    if not isinstance(off, int) or not isinstance(byt, int) or off < 0 or byt <= 0 or off + byt > sec1_len:
                        report["errors"].append(f"VisionShard tensor {vt.get('name')!r} out of Section 1 bounds")
                        break

    elif profile == 4:
        if sec1_len == 0 or sec2_len == 0:
            report["errors"].append("DrafterShard requires non-empty Section 1 and Section 2")
        for req_name in ("dmtp5.header", "dmtp5.lora_A", "dmtp5.lora_B", "dmtp5.litetree_proj"):
            if req_name not in trunk_map:
                report["errors"].append(f"DrafterShard missing required '{req_name}' in Section 1")
        d5_vocab = None
        if "dmtp5.header" in trunk_map:
            hm = trunk_map["dmtp5.header"]
            if hm.get("bytes") != 64:
                report["errors"].append(f"DrafterShard 'dmtp5.header' must be 64 bytes (got {hm.get('bytes')})")
            else:
                raw_d5 = _read_unified_range(parts, 1, hm["offset"], 64)
                magic_d5, ver, nslots, lrank, _, svocab, _, _, _, lpdim, _, _ = DMTP5_STRUCT.unpack(raw_d5)
                if magic_d5 != MAGIC_DMTP5:
                    report["errors"].append(f"DrafterShard 'dmtp5.header' magic mismatch: {magic_d5!r}")
                if ver != 310:
                    report["errors"].append(f"DrafterShard 'dmtp5.header' version={ver} (expected 310)")
                if nslots == 0 or lrank == 0 or svocab == 0 or lpdim == 0:
                    report["errors"].append("DrafterShard 'dmtp5.header' contains zero dimension field")
                d5_vocab = svocab
                if report["vocab_size"] is None:
                    report["vocab_size"] = svocab

        if "dmtp5.screen_head.weight" not in sec2_map:
            report["errors"].append("DrafterShard missing required 'dmtp5.screen_head.weight' in Section 2")
        else:
            sm = sec2_map["dmtp5.screen_head.weight"]
            fmt = sm.get("format") or sm.get("dtype") or sm.get("codec")
            cid = sm.get("code_id")
            if cid != CODEC_MXFP4 and str(fmt).upper() != "MXFP4":
                report["errors"].append(f"DrafterShard 'dmtp5.screen_head.weight' must use MXFP4 (got {fmt!r})")
            else:
                report["codec_histogram"]["MXFP4"] = report["codec_histogram"].get("MXFP4", 0) + 1
            shp = sm.get("shape")
            if isinstance(shp, list) and len(shp) >= 2:
                rows, cols = int(shp[0]), int(shp[-1])
                if d5_vocab is not None and rows != d5_vocab:
                    report["errors"].append(
                        f"DrafterShard 'dmtp5.screen_head.weight' rows={rows} mismatches dmtp5.screen_vocab_size={d5_vocab}"
                    )
                if cols <= 0 or cols % 32 != 0:
                    report["errors"].append(f"DrafterShard 'dmtp5.screen_head.weight' cols={cols} not multiple of 32")
                exp_b = (rows * cols) // 2 + (rows * cols) // 32
                if sm.get("bytes") != exp_b:
                    report["errors"].append(
                        f"DrafterShard 'dmtp5.screen_head.weight' bytes={sm.get('bytes')} != expected {exp_b}"
                    )

    # Section 5 STCHK31\0 golden vector verification when present
    if sec5_len > 0:
        report["section5_checked"] = True
        s5_raw = _read_unified_section(parts, 5)
        if len(s5_raw) >= 16 and s5_raw[:8] != MAGIC_SELFCHECK:
            s5_ok, s5_recs, s5_ver, s5_err = _verify_section5_json(s5_raw, e8p_tab)
            report["section5_format"] = "json"
            report["section5_version"] = s5_ver
            report["section5_records"] = s5_recs
            report["section5_vectors_checked"] = len(s5_recs)
            report["section5_ok"] = s5_ok
            if not s5_ok:
                report["errors"].append(s5_err)
        elif len(s5_raw) < 16:
            report["errors"].append("Section 5 truncated (< 16 B header)")
        else:
            report["section5_format"] = "STCHK31"
            m5, n_rec, _ = CHK_STRUCT.unpack_from(s5_raw, 0)
            report["section5_vectors_checked"] = n_rec
            if m5 != MAGIC_SELFCHECK:
                report["errors"].append(f"Invalid Section 5 magic {m5!r} (expected STCHK31\\0)")
            elif n_rec == 0:
                report["errors"].append("Section 5 contains 0 golden records")
            else:
                pos = 16
                s5_ok = True
                for ri in range(n_rec):
                    if pos + 8 > len(s5_raw):
                        report["errors"].append(f"Section 5 record {ri} truncated")
                        s5_ok = False
                        break
                    cid, raw_len = struct.unpack_from("<II", s5_raw, pos)
                    if cid == CODEC_MXFP4:
                        if raw_len == 0 or raw_len % 17 != 0:
                            report["errors"].append(f"Section 5 MXFP4 record {ri} invalid raw_len={raw_len}")
                            s5_ok = False
                            break
                        n_elems = (raw_len // 17) * 32
                    elif cid == CODEC_BF16:
                        n_elems = raw_len // 2
                    elif cid == CODEC_F32:
                        n_elems = raw_len // 4
                    else:
                        sb = SB_BYTES_256.get(cid, 0)
                        if sb == 0 or raw_len == 0 or raw_len % sb != 0:
                            report["errors"].append(f"Section 5 record {ri} invalid code_id={cid} raw_len={raw_len}")
                            s5_ok = False
                            break
                        n_elems = (raw_len // sb) * 256
                    ref_off = ((8 + raw_len + 3) // 4) * 4
                    rec_sz = ref_off + n_elems * 4
                    if pos + rec_sz > len(s5_raw):
                        report["errors"].append(f"Section 5 record {ri} extends past Section 5 end")
                        s5_ok = False
                        break
                    raw_enc = s5_raw[pos + 8 : pos + 8 + raw_len]
                    refs = struct.unpack_from(f"<{n_elems}f", s5_raw, pos + ref_off)
                    try:
                        got = _dequant_selfcheck_record(cid, raw_enc, e8p_tab)
                    except Exception as exc:
                        report["errors"].append(f"Section 5 record {ri} decode error: {exc}")
                        s5_ok = False
                        break
                    for ei, (gv, rv) in enumerate(zip(got, refs)):
                        if math.isnan(gv) or abs(gv - rv) > 1e-4:
                            report["errors"].append(
                                f"Section 5 mismatch code_id={cid} elem={ei}: got={gv}, expected={rv}"
                            )
                            s5_ok = False
                            break
                    if not s5_ok:
                        break
                    pos += rec_sz
                report["section5_ok"] = s5_ok
    elif profile in (0, 1):
        report["warnings"].append("Core pack has empty Section 5 STCHK31 self-check")

    # Section summaries + optional streaming SHA-256 verification
    all_sha_ok = True
    for pt in parts:
        fp = open(pt["path"], "rb") if verify_sha256 else None
        try:
            for sec in pt["sections"]:
                if sec["byte_length"] == 0:
                    continue
                entry: Dict[str, Any] = {
                    "section_id": sec["section_id"],
                    "part_index": pt["part_index"],
                    "file_offset": sec["file_offset"],
                    "byte_length": sec["byte_length"],
                    "sha256_checked": bool(verify_sha256),
                    "sha256_ok": False,
                    "sha256": sec["sha256"],
                }
                if fp is not None:
                    actual_hex = stream_file_range_sha256(fp, sec["file_offset"], sec["byte_length"])
                    if actual_hex != sec["sha256"]:
                        all_sha_ok = False
                        entry["sha256_ok"] = False
                        report["errors"].append(
                            f"SHA-256 mismatch in part {pt['part_index']} section {sec['section_id']}: "
                            f"header={sec['sha256']}, computed={actual_hex}"
                        )
                    else:
                        entry["sha256_ok"] = True
                report["sections"].append(entry)
        finally:
            if fp is not None:
                fp.close()

    report["sha256_verified_all"] = bool(verify_sha256 and all_sha_ok)
    return finish()


# -----------------------------------------------------------------------------
# Mode 2: Release Directory Auditor (`--release-dir`)
# -----------------------------------------------------------------------------
def _extract_golden36_top1(report_obj: Dict[str, Any], variant: str) -> Optional[float]:
    """Extract Golden-36 Top-1 (%) for 'ultra' or 'compact' across flexible JSON layouts."""
    vlow = variant.lower()

    def norm_pct(val: Any) -> Optional[float]:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            f = float(val)
            return f * 100.0 if 0.0 <= f <= 1.0 else f
        return None

    def scan_dict(d: Dict[str, Any]) -> Optional[float]:
        for k in ("golden36_top1_pct", "golden36_top1", "top1_pct", "top1", "golden_36_top1_pct", "golden_36_top1"):
            if k in d:
                v = norm_pct(d[k])
                if v is not None:
                    return v
        if isinstance(d.get("golden36"), dict):
            v = scan_dict(d["golden36"])
            if v is not None:
                return v
        if isinstance(d.get("golden_36"), dict):
            v = scan_dict(d["golden_36"])
            if v is not None:
                return v
        return None

    for key in (f"{vlow}_golden36_top1_pct", f"{vlow}_golden36_top1", f"{vlow}_top1_pct", f"{vlow}_top1"):
        if key in report_obj:
            v = norm_pct(report_obj[key])
            if v is not None:
                return v

    for container_key in (None, "variants", "models", "shards", "results", "golden36", "golden_36", "quality_gates"):
        node = report_obj if container_key is None else report_obj.get(container_key)
        if not isinstance(node, dict):
            continue
        for k, sub in node.items():
            if k.lower() == vlow or vlow in k.lower():
                if isinstance(sub, dict):
                    v = scan_dict(sub)
                    if v is not None:
                        return v
                else:
                    v = norm_pct(sub)
                    if v is not None:
                        return v
    return None


def _parse_sha256sums(path: Path) -> Tuple[Dict[str, str], List[str]]:
    entries: Dict[str, str] = {}
    errs: List[str] = []
    line_re = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
    for idx, raw_ln in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = line_re.match(ln)
        if not m:
            errs.append(f"SHA256SUMS.txt line {idx} has invalid format: {ln!r}")
            continue
        fname = os.path.basename(m.group(2).strip())
        entries[fname] = m.group(1).lower()
    return entries, errs


def audit_release_dir(
    release_dir: Path,
    strict: bool = False,
    verify_sha256: bool = False,
    strata_bin: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "ok": False,
        "release_dir": str(release_dir),
        "strict": strict,
        "verify_sha256": verify_sha256,
        "shards": {},
        "golden36": {},
        "sha256sums_checked": False,
        "errors": [],
        "warnings": [],
        "elapsed_ms": 0.0,
    }

    if not release_dir.is_dir():
        report["errors"].append(f"Release directory does not exist: {release_dir}")
        report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return report

    # Accepted arch per shard: the real release tag first, then the synthetic-fixture tag.
    expected_shards = [
        ("Ultra", "NemoChonk-Nano-95B-A7B-Ultra", (0, 1),
         ("nemochonk_mistral5_nano_95b_a7b", "nemochonk_nano_v31")),
        ("Compact", "NemoChonk-Nano-95B-A7B-Compact", (0, 1),
         ("nemochonk_mistral5_nano_95b_a7b", "nemochonk_nano_v31")),
        ("DMTP5", "NemoChonk-Nano-95B-A7B-DMTP5", (0, 4),
         ("nemochonk_mistral5_nano_95b_a7b_dmtp5", "nemochonk_dmtp5_v31")),
        ("Vision", "NemoChonk-Nano-95B-A7B-Vision", (3,),
         ("nemochonk_pixtral_vision_30l", "nemochonk_vision_v31")),
    ]
    report["notes"] = []

    discovered_files: List[Path] = []
    for label, stem, valid_profiles, exp_arch in expected_shards:
        single = release_dir / f"{stem}.strata"
        part1 = release_dir / f"{stem}-01.strata"
        target = single if single.is_file() else (part1 if part1.is_file() else None)
        if target is None:
            report["errors"].append(f"Missing required release shard '{stem}.strata' (or '{stem}-01.strata')")
            continue
        res = audit_strata_file(target, verify_sha256=verify_sha256, strata_bin=strata_bin)
        if res["profile"] not in valid_profiles:
            res["errors"].append(
                f"{label} shard profile={res['profile']} not in expected {valid_profiles}"
            )
            res["ok"] = False
        if res["arch"] not in exp_arch:
            res["errors"].append(f"{label} shard arch={res['arch']!r} not in expected {exp_arch!r}")
            res["ok"] = False
        if label == "DMTP5" and res.get("kind") not in ("drafter", None):
            res["errors"].append(f"DMTP5 shard is not a drafter pack (kind={res.get('kind')!r})")
            res["ok"] = False
        report["shards"][label] = res
        for pp in res["part_paths"]:
            discovered_files.append(Path(pp))
        if not res["ok"]:
            report["errors"].extend([f"[{label}] {e}" for e in res["errors"]])
        if res["warnings"]:
            report["warnings"].extend([f"[{label}] {w}" for w in res["warnings"]])

    sums_path = release_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        report["errors"].append("Missing required SHA256SUMS.txt")
    else:
        sums, sum_errs = _parse_sha256sums(sums_path)
        report["errors"].extend(sum_errs)
        for p in discovered_files:
            if p.name not in sums:
                report["errors"].append(f"SHA256SUMS.txt missing entry for '{p.name}'")
        for fname, expected_hex in sums.items():
            fpath = release_dir / fname
            if not fpath.is_file():
                report["errors"].append(f"SHA256SUMS.txt lists missing file '{fname}'")
            elif verify_sha256:
                actual_hex = stream_whole_file_sha256(fpath)
                if actual_hex != expected_hex:
                    report["errors"].append(
                        f"SHA256SUMS mismatch for '{fname}': expected={expected_hex}, got={actual_hex}"
                    )
        report["sha256sums_checked"] = True

    rep_path = release_dir / "MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json"
    if not rep_path.is_file():
        # The published release carries no master report; each core pack's manifest records
        # its own Golden-36 top-1 (stage3_qat_summary). Gate on those.
        ultra_top1 = report["shards"].get("Ultra", {}).get("golden36_top1_pct")
        compact_top1 = report["shards"].get("Compact", {}).get("golden36_top1_pct")
        report["golden36"] = {
            "source": "pack manifests (stage3_qat_summary)",
            "ultra_top1_pct": ultra_top1,
            "ultra_gate_pct": 98.0,
            "compact_top1_pct": compact_top1,
            "compact_gate_pct": 94.0,
        }
        report["notes"].append("No MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json; Golden-36 read from the pack manifests")
        for lbl, val, gate in (("Ultra", ultra_top1, 98.0), ("Compact", compact_top1, 94.0)):
            if lbl not in report["shards"]:
                continue
            if val is None:
                report["errors"].append(f"{lbl} pack manifest has no Golden-36 top-1 (stage3_qat_summary)")
            elif val < gate:
                report["errors"].append(f"{lbl} Golden-36 Top-1 {val:.2f}% < {gate:.1f}% gate")
    else:
        try:
            rep_json = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception as exc:
            report["errors"].append(f"Failed to parse MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json: {exc}")
            rep_json = {}
        if isinstance(rep_json, dict):
            ultra_top1 = _extract_golden36_top1(rep_json, "Ultra")
            compact_top1 = _extract_golden36_top1(rep_json, "Compact")
            report["golden36"] = {
                "ultra_top1_pct": ultra_top1,
                "ultra_gate_pct": 98.0,
                "compact_top1_pct": compact_top1,
                "compact_gate_pct": 94.0,
            }
            if ultra_top1 is None:
                report["errors"].append("MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json missing Ultra Golden-36 Top-1 metric")
            elif ultra_top1 < 98.0:
                report["errors"].append(f"Ultra Golden-36 Top-1 {ultra_top1:.2f}% < 98.0% gate")
            if compact_top1 is None:
                report["errors"].append("MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json missing Compact Golden-36 Top-1 metric")
            elif compact_top1 < 94.0:
                report["errors"].append(f"Compact Golden-36 Top-1 {compact_top1:.2f}% < 94.0% gate")

    if strict and report["warnings"]:
        report["errors"].extend([f"[strict] {w}" for w in report["warnings"]])

    report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    report["ok"] = len(report["errors"]) == 0
    return report


# -----------------------------------------------------------------------------
# Mode 3: Live `/v1/chat/completions` Quality-Gate Harness
# -----------------------------------------------------------------------------
def compute_4gram_repetition_ratio(text: str) -> float:
    tokens = re.findall(r"\S+", text)
    if len(tokens) < 8:
        return 0.0
    grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / float(len(grams)))


def has_12gram_cycle(text: str) -> bool:
    tokens = re.findall(r"\S+", text)
    if len(tokens) < 24:
        return False
    seen = set()
    for i in range(len(tokens) - 11):
        g = tuple(tokens[i : i + 12])
        if g in seen:
            return True
        seen.add(g)
    return False


def _strip_code_spans(text: str) -> str:
    """Remove fenced ```...``` blocks and inline `...` code spans so prose script purity can be checked."""
    no_fence = re.sub(r"```.*?```", " ", text, flags=re.S)
    no_inline = re.sub(r"`[^`\n]*`", " ", no_fence)
    return no_inline


def _classify_text_scripts(text: str) -> Dict[str, int]:
    counts = {"han": 0, "hangul": 0, "cyrillic": 0, "kana": 0, "latin": 0}
    for ch in text:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF):
            counts["han"] += 1
        elif (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
            counts["hangul"] += 1
        elif (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F):
            counts["cyrillic"] += 1
        elif (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF):
            counts["kana"] += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["latin"] += 1
    return counts


def check_code_fence_script_drift(response_text: str, expected_script: str) -> Tuple[bool, str]:
    """Verify code fences keep ASCII/Latin code while prose outside fences has no unexpected script drift."""
    prose = _strip_code_spans(response_text)
    sc = _classify_text_scripts(prose)
    if expected_script == "cjk":
        bad = {k: sc[k] for k in ("cyrillic", "hangul") if sc[k] > 0}
    elif expected_script == "cyrillic":
        bad = {k: sc[k] for k in ("han", "hangul", "kana") if sc[k] > 0}
    elif expected_script == "latin":
        bad = {k: sc[k] for k in ("han", "hangul", "cyrillic", "kana") if sc[k] > 0}
    else:
        bad = {}
    if bad:
        return False, f"Script drift outside code fences for {expected_script}: {bad}"
    return True, "ok"


def validate_tool_call_message(msg: Dict[str, Any]) -> Tuple[bool, str]:
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        for idx, tc in enumerate(tool_calls):
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                return False, f"tool_calls[{idx}] missing function.name"
            args = fn.get("arguments", "")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except json.JSONDecodeError as exc:
                    return False, f"tool_calls[{idx}] invalid JSON arguments: {exc}"
                if not isinstance(parsed, dict):
                    return False, f"tool_calls[{idx}] JSON arguments is not an object"
        return True, "ok"

    content = str(msg.get("content") or "").strip()
    if not content:
        return False, "Empty assistant tool-call message"
    if "[TOOL_CALLS]" in content:
        tail = content.split("[TOOL_CALLS]", 1)[1].strip()
        try:
            parsed = json.loads(tail)
        except json.JSONDecodeError as exc:
            return False, f"Malformed [TOOL_CALLS] JSON payload: {exc}"
        if not isinstance(parsed, (list, dict)):
            return False, "[TOOL_CALLS] payload is not JSON list/object"
        return True, "ok"
    m = re.search(r"(\{.*\}|\[.*\])", content, flags=re.S)
    if not m:
        return False, "No JSON object/array or tool_calls found in tool-call response"
    try:
        json.loads(m.group(1))
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON in tool-call response: {exc}"
    return True, "ok"


def _post_chat_completion(
    endpoint: str,
    payload: Dict[str, Any],
    timeout: float,
) -> Tuple[int, Dict[str, Any], str]:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), ""
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return exc.code, {}, f"HTTP {exc.code}: {err_body[:300]}"
    except Exception as exc:
        return 0, {}, str(exc)


def run_quality_gate_endpoint(
    endpoint: str,
    model_name: str = "nemochonk-nano-95b-a7b",
    timeout: float = 60.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "ok": False,
        "endpoint": endpoint,
        "model": model_name,
        "checks": [],
        "errors": [],
        "warnings": [],
        "elapsed_ms": 0.0,
    }

    # Optional health probe
    try:
        hurl = endpoint.rstrip("/") + "/health"
        with urllib.request.urlopen(hurl, timeout=min(timeout, 10.0)) as resp:
            report["health_status"] = resp.status
    except Exception as exc:
        report["warnings"].append(f"/health probe warning: {exc}")

    cases = [
        {
            "name": "coding_generation",
            "payload": {
                "model": model_name,
                "messages": [{"role": "user", "content": "Write a Python function binary_search(nums, target) inside a ```python code block."}],
                "temperature": 0.0,
                "max_tokens": 256,
            },
            "kind": "code",
            "script": "latin",
        },
        {
            "name": "anti_looping_4gram",
            "payload": {
                "model": model_name,
                "messages": [{"role": "user", "content": "List 5 distinct advantages of 16 KiB aligned expert slabs in Mixture-of-Experts inference."}],
                "temperature": 0.6,
                "max_tokens": 320,
            },
            "kind": "loop",
            "script": "latin",
        },
        {
            "name": "script_drift_cjk",
            "payload": {
                "model": model_name,
                "messages": [{"role": "user", "content": "请用中文解释快速排序，并在 ```python 代码块中写出 quicksort(arr) 函数。"}],
                "temperature": 0.2,
                "max_tokens": 256,
            },
            "kind": "script",
            "script": "cjk",
        },
        {
            "name": "script_drift_cyrillic",
            "payload": {
                "model": model_name,
                "messages": [{"role": "user", "content": "Объясни на русском языке бинарный поиск и напиши функцию binary_search(a, x) в блоке ```python."}],
                "temperature": 0.2,
                "max_tokens": 256,
            },
            "kind": "script",
            "script": "cyrillic",
        },
        {
            "name": "script_drift_latin",
            "payload": {
                "model": model_name,
                "messages": [{"role": "user", "content": "Explain RMSNorm in English and show a short ```python helper function."}],
                "temperature": 0.2,
                "max_tokens": 256,
            },
            "kind": "script",
            "script": "latin",
        },
        {
            "name": "json_tool_call",
            "payload": {
                "model": model_name,
                "messages": [{"role": "user", "content": "Call read_file for path 'engine/CMakeLists.txt' and reply ONLY with a valid JSON tool call."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a workspace file",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                        },
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 192,
            },
            "kind": "tool",
            "script": "latin",
        },
    ]

    for case in cases:
        status, data, err = _post_chat_completion(endpoint, case["payload"], timeout)
        rec: Dict[str, Any] = {"name": case["name"], "http_status": status, "ok": False}
        if err or status != 200:
            rec["error"] = err or f"Unexpected HTTP status {status}"
            report["errors"].append(f"[{case['name']}] {rec['error']}")
            report["checks"].append(rec)
            continue

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            rec["error"] = "Response missing choices[0]"
            report["errors"].append(f"[{case['name']}] {rec['error']}")
            report["checks"].append(rec)
            continue

        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        rep4 = compute_4gram_repetition_ratio(content)
        cyc12 = has_12gram_cycle(content)
        rec["chars"] = len(content)
        rec["repetition_4gram_ratio"] = round(rep4, 4)
        rec["has_12gram_cycle"] = cyc12

        if "\ufffd" in content:
            rec["error"] = "Unicode replacement char U+FFFD detected"
            report["errors"].append(f"[{case['name']}] {rec['error']}")
        elif rep4 > 0.25 or cyc12:
            rec["error"] = f"Runaway repetition detected (4-gram={rep4:.3f}, cycle12={cyc12})"
            report["errors"].append(f"[{case['name']}] {rec['error']}")
        elif case["kind"] == "code":
            if not content.strip():
                rec["error"] = "Empty coding response"
                report["errors"].append(f"[{case['name']}] {rec['error']}")
            elif content.count("```") % 2 != 0:
                rec["error"] = "Unbalanced Markdown code fence in coding generation"
                report["errors"].append(f"[{case['name']}] {rec['error']}")
            elif not any(kw in content for kw in ("def ", "return", "binary_search", "{", "}")):
                rec["error"] = "Coding generation lacks expected code tokens"
                report["errors"].append(f"[{case['name']}] {rec['error']}")
            else:
                rec["ok"] = True
        elif case["kind"] == "tool":
            ok_tool, why = validate_tool_call_message(msg)
            if not ok_tool:
                rec["error"] = why
                report["errors"].append(f"[{case['name']}] {why}")
            else:
                rec["ok"] = True
        else:
            if not content.strip():
                rec["error"] = "Empty response"
                report["errors"].append(f"[{case['name']}] {rec['error']}")
            else:
                ok_scr, why = check_code_fence_script_drift(content, case["script"])
                if not ok_scr:
                    rec["error"] = why
                    report["errors"].append(f"[{case['name']}] {why}")
                else:
                    rec["ok"] = True

        report["checks"].append(rec)

    report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    report["ok"] = len(report["errors"]) == 0
    return report


# -----------------------------------------------------------------------------
# Human Formatters & CLI Entrypoint
# -----------------------------------------------------------------------------
def _format_file_human(r: Dict[str, Any]) -> str:
    lines = [
        f"Strata NemoChonk Pack Audit: {'PASS' if r['ok'] else 'FAIL'}",
        f"  Path            : {r['path']}",
        f"  Profile         : {r['profile']} ({r['profile_name']})",
        f"  Architecture    : {r['arch']}",
        f"  Vocab Size      : {r['vocab_size']}",
        f"  Parts / Bytes   : {r['part_count']} part(s), {r['total_file_bytes']} B",
        f"  Section 5 Check : {'SKIPPED' if not r['section5_checked'] else ('PASS' if r['section5_ok'] else 'FAIL')} ({r['section5_vectors_checked']} vectors)",
        f"  SHA-256 Stream  : {'VERIFIED' if r['sha256_verified_all'] else 'SKIPPED'}",
        f"  Elapsed         : {r['elapsed_ms']} ms",
    ]
    if r.get("section5_format"):
        lines.insert(7, f"  Section 5 Format: {r['section5_format']} v{r.get('section5_version', 31)}")
    for rec in r.get("section5_records", []):
        line = f"    {rec['code']:<7} n={rec['n_elems']} max_abs={rec['max_abs_err']:.3e} max_rel={rec['max_rel_err']:.3e}"
        if "dot_f32_got" in rec:
            line += (f" dot_f32 {rec['dot_f32_got']:.7f}/{rec['dot_f32_ref']:.7f}"
                     f" dot_fwht128 {rec['dot_fwht_got']:.7f}/{rec['dot_fwht_ref']:.7f} (got/stored)")
        lines.append(line)
    if r.get("golden36_top1_pct") is not None:
        lines.append(f"  Golden-36 Top-1 : {r['golden36_top1_pct']}% ({r.get('golden36_positions')} positions, pack manifest)")
    if r["codec_histogram"]:
        mix = " ".join(f"{k}={v}" for k, v in r["codec_histogram"].items())
        lines.append(f"  Codec Mix       : {mix}")
    for w in r["warnings"]:
        lines.append(f"  [WARN] {w}")
    for e in r["errors"]:
        lines.append(f"  [ERR ] {e}")
    return "\n".join(lines)


def _format_release_human(r: Dict[str, Any]) -> str:
    lines = [
        f"Strata NemoChonk Release Audit: {'PASS' if r['ok'] else 'FAIL'}",
        f"  Release Dir     : {r['release_dir']}",
        f"  Strict / SHA256 : strict={r['strict']}, verify_sha256={r['verify_sha256']}",
    ]
    for name, sh in r["shards"].items():
        lines.append(
            f"  Shard {name:<8}  : {'PASS' if sh['ok'] else 'FAIL'} "
            f"(profile={sh['profile']}, arch={sh['arch']}, bytes={sh['total_file_bytes']})"
        )
    if r.get("golden36"):
        g = r["golden36"]
        lines.append(
            f"  Golden-36 Gates : Ultra={g.get('ultra_top1_pct')}% (>=98.0%), "
            f"Compact={g.get('compact_top1_pct')}% (>=94.0%)"
            + (f" [{g['source']}]" if g.get("source") else "")
        )
    for n in r.get("notes", []):
        lines.append(f"  [NOTE] {n}")
    for w in r["warnings"]:
        lines.append(f"  [WARN] {w}")
    for e in r["errors"]:
        lines.append(f"  [ERR ] {e}")
    return "\n".join(lines)


def _format_endpoint_human(r: Dict[str, Any]) -> str:
    lines = [
        f"Strata NemoChonk Quality Gate: {'PASS' if r['ok'] else 'FAIL'}",
        f"  Endpoint        : {r['endpoint']} (model={r['model']})",
    ]
    for c in r["checks"]:
        lines.append(
            f"  Check {c['name']:<22}: {'PASS' if c['ok'] else 'FAIL'} "
            f"(http={c.get('http_status')}, rep4={c.get('repetition_4gram_ratio', '-')})"
        )
    for e in r["errors"]:
        lines.append(f"  [ERR ] {e}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Strata NemoChonk-Nano-95B-A7B Zero-Day Pack Auditor & Quality Gate")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--file", help="Audit a single .strata (or -01.strata multipart) file")
    mode.add_argument("--release-dir", help="Audit a full R2/local release folder (Ultra, Compact, DMTP5, Vision)")
    mode.add_argument("--quality-gate-endpoint", help="Run live HTTP /v1/chat/completions quality gates")
    ap.add_argument("--verify-sha256", action="store_true", help="Stream-verify every section (and SHA256SUMS.txt) digest")
    ap.add_argument("--strict", action="store_true", help="Treat warnings as errors and enforce strict release invariants")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--strata-bin", default=None, help="Optional path to strata-nemochonk binary")
    ap.add_argument("--model", default="nemochonk-nano-95b-a7b", help="Model ID for --quality-gate-endpoint")
    ap.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    args = ap.parse_args(argv)

    if args.file:
        res = audit_strata_file(Path(args.file), verify_sha256=args.verify_sha256, strata_bin=args.strata_bin)
        if args.strict and res["warnings"]:
            res["errors"].extend([f"[strict] {w}" for w in res["warnings"]])
            res["ok"] = False
        print(json.dumps(res, indent=2) if args.json else _format_file_human(res))
        return 0 if res["ok"] else 1

    if args.release_dir:
        res = audit_release_dir(
            Path(args.release_dir),
            strict=args.strict,
            verify_sha256=args.verify_sha256,
            strata_bin=args.strata_bin,
        )
        print(json.dumps(res, indent=2) if args.json else _format_release_human(res))
        return 0 if res["ok"] else 1

    res = run_quality_gate_endpoint(args.quality_gate_endpoint, model_name=args.model, timeout=args.timeout)
    print(json.dumps(res, indent=2) if args.json else _format_endpoint_human(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
