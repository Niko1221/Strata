#!/usr/bin/env python3
"""
repack_ncx_trunk.py - Cleanroom deterministic Mistral-only fixed-trunk repacker for NemoChonk .strata v3.1 packs.

Repacks selected Section 1 fixed-trunk S8_K tensors into native S4_K (4.1875 bpw), S3_K (3.1875 bpw),
or MXFP4 (4.25 bpw) while preserving Section 2 (priors), Section 3 (expert directory), Section 4 (routed
expert slabs), Section 5 (golden vectors), and tok_embeddings.weight verbatim.

Configs:
  A  : S4_K for GDP + Dense FFN + Shared FFN; keep lm_head + DSA at S8_K
  B  : S4_K for all GPU-resident fixed S8_K tensors (GDP + FFN + DSA + lm_head)
  C  : S3_K for all GPU-resident fixed S8_K tensors (GDP + FFN + DSA + lm_head)
  MX : MXFP4 for all GPU-resident fixed S8_K tensors (no FWHT)

Source weights are read from --orig-dir (original BF16 safetensors) when provided, otherwise decoded from
the source .strata pack's S8_K superblocks.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import math
import mmap
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

PAGE_ALIGN = 16384
TENSOR_ALIGN = 256
QK = 256


def align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


# ---- zstd wrapper (uses python zstandard if present, else libzstd.so.1 via ctypes) ----
def _load_zstd():
    try:
        import zstandard  # type: ignore

        def decompress(buf: bytes) -> bytes:
            return zstandard.ZstdDecompressor().decompress(buf, max_output_size=64 << 20)

        def compress(buf: bytes, level: int = 3) -> bytes:
            return zstandard.ZstdCompressor(level=level).compress(buf)

        return decompress, compress
    except ImportError:
        pass

    libname = ctypes.util.find_library("zstd") or "libzstd.so.1"
    lib = ctypes.CDLL(libname)
    lib.ZSTD_findFrameCompressedSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_findFrameCompressedSize.restype = ctypes.c_size_t
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint

    def decompress(buf: bytes) -> bytes:
        csz = lib.ZSTD_findFrameCompressedSize(buf, len(buf))
        if lib.ZSTD_isError(csz):
            raise RuntimeError("ZSTD_findFrameCompressedSize failed")
        dsz = lib.ZSTD_getFrameContentSize(buf, csz)
        if dsz >= (1 << 62):
            dsz = 64 << 20
        out = ctypes.create_string_buffer(int(dsz))
        r = lib.ZSTD_decompress(out, int(dsz), buf, csz)
        if lib.ZSTD_isError(r):
            raise RuntimeError("ZSTD_decompress failed")
        return out.raw[:r]

    def compress(buf: bytes, level: int = 3) -> bytes:
        bnd = lib.ZSTD_compressBound(len(buf))
        out = ctypes.create_string_buffer(int(bnd))
        r = lib.ZSTD_compress(out, int(bnd), buf, len(buf), level)
        if lib.ZSTD_isError(r):
            raise RuntimeError("ZSTD_compress failed")
        return out.raw[:r]

    return decompress, compress


zstd_decompress, zstd_compress = _load_zstd()


# ---- Minimal mmap reader for original BF16 consolidated safetensors ----
class OrigSafetensors:
    _DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8, "I8": torch.int8}

    def __init__(self, orig_dir: Path):
        self._files = []
        self._mmaps = []
        self._bufs = []
        self.index: Dict[str, Tuple[int, str, Tuple[int, ...], int, int]] = {}
        shards = sorted(orig_dir.glob("consolidated-*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No consolidated-*.safetensors in {orig_dir}")
        for sp in shards:
            f = open(sp, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack_from("<Q", mm, 0)[0]
            hdr = json.loads(memoryview(mm)[8 : 8 + hlen].tobytes().decode("utf-8"))
            base = 8 + hlen
            s_idx = len(self._mmaps)
            self._files.append(f)
            self._mmaps.append(mm)
            self._bufs.append(torch.frombuffer(mm, dtype=torch.uint8))
            for k, meta in hdr.items():
                if k == "__metadata__" or k.endswith("qscale_weight"):
                    continue
                o0, o1 = meta["data_offsets"]
                self.index[k] = (s_idx, meta["dtype"], tuple(meta["shape"]), base + o0, base + o1)

    def get_f32(self, key: str, device: torch.device) -> torch.Tensor:
        if key not in self.index and key.startswith("model."):
            key = key[len("model.") :]
        s_idx, dt_str, shp, o0, o1 = self.index[key]
        t = self._bufs[s_idx][o0:o1].view(self._DT[dt_str]).view(shp)
        return t.to(device=device, dtype=torch.float32)

    def close(self) -> None:
        self._bufs.clear()
        for mm in self._mmaps:
            mm.close()
        self._mmaps.clear()
        for f in self._files:
            f.close()
        self._files.clear()


# ---- Exact normalized 128-point Walsh-Hadamard transform along columns ----
_H128_CACHE: Dict[torch.device, torch.Tensor] = {}


def fwht128_cols(W: torch.Tensor) -> torch.Tensor:
    dev = W.device
    if dev not in _H128_CACHE:
        H = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
        for _ in range(7):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H128_CACHE[dev] = H * (1.0 / math.sqrt(128.0))
    N, K = W.shape
    assert K % 128 == 0
    return (W.reshape(N * (K // 128), 128) @ _H128_CACHE[dev]).reshape(N, K)


# ---- Decode S8_K wire bytes back to rotated f32 [N, K] (fallback if --orig-dir not given) ----
@torch.no_grad()
def decode_s8k_rotated(raw: memoryview | bytes, shape: Tuple[int, int], device: torch.device) -> torch.Tensor:
    N, K = shape
    nsb = (N * K) // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nsb, 262)
    D = torch.from_numpy(arr[:, :2].copy().view(np.float16).reshape(nsb)).to(device=device, dtype=torch.float32)
    u = torch.from_numpy(arr[:, 2:6].copy()).to(device=device, dtype=torch.float32)
    q = torch.from_numpy(arr[:, 6:].copy().view(np.int8)).to(device=device, dtype=torch.float32)
    eff = D.unsqueeze(-1) * (u / 255.0)  # [nsb, 4]
    w = q.reshape(nsb, 4, 64) * eff.unsqueeze(-1)
    return w.reshape(N, K)


# ---- Cleanroom S4_K / S3_K quantizer (21-point clip search + 3-step Lloyd-Max polish) ----
@torch.no_grad()
def quantize_sk_chunk(W_rot: torch.Tensor, bits: int) -> Tuple[bytes, float, float]:
    """Quantize rotated f32 [N, K] (K % 256 == 0) into wire S4_K (134 B/256w) or S3_K (102 B/256w)."""
    N, K = W_rot.shape
    assert K % 256 == 0 and bits in (3, 4)
    dev = W_rot.device
    levels = 1 << bits
    half = (levels - 1) * 0.5  # 7.5 for S4_K, 3.5 for S3_K
    nsb = (N * K) // 256

    W_sb = W_rot.reshape(nsb, 4, 64)
    amax_sub = W_sb.abs().amax(dim=2)  # [nsb, 4]

    # Stage A: 21-point MSE clip search per 64-weight sub-block
    r_min = 0.56 if bits == 3 else 0.72
    r_grid = torch.linspace(r_min, 1.04, steps=21, device=dev, dtype=torch.float32).tolist()
    best_clip = amax_sub.clone()
    best_err = torch.full_like(amax_sub, float("inf"))
    for r in r_grid:
        cand = amax_sub * r
        s = torch.where(cand > 0.0, cand / half, torch.ones_like(cand)).unsqueeze(-1)
        inv = torch.where(cand > 0.0, half / cand, torch.zeros_like(cand)).unsqueeze(-1)
        qf = torch.clamp(torch.floor(W_sb * inv + half + 0.5), 0.0, float(levels - 1)) - half
        err = (W_sb - qf * s).pow(2).mean(dim=2)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_clip = torch.where(better, cand, best_clip)

    # Stage B: 3-step alternating Lloyd-Max closed-form scale refinement
    cur_s = torch.where(best_clip > 0.0, best_clip / half, torch.zeros_like(best_clip))
    for _ in range(3):
        inv = torch.where(cur_s > 0.0, 1.0 / cur_s, torch.zeros_like(cur_s)).unsqueeze(-1)
        qf = torch.clamp(torch.floor(W_sb * inv + half + 0.5), 0.0, float(levels - 1)) - half
        num = (W_sb * qf).sum(dim=2)
        den = (qf * qf).sum(dim=2).clamp(min=1e-12)
        s_new = torch.where(amax_sub > 0.0, (num / den).clamp(min=1e-12), torch.zeros_like(cur_s))
        cur_s = s_new

    # Project per-sub-block scales onto wire (FP16 D, uint8 u[4])
    s_max = cur_s.amax(dim=1)  # [nsb]
    D_f16 = s_max.to(torch.float16)
    D_eff = D_f16.to(torch.float32)
    denom = torch.where(D_eff > 0.0, D_eff, torch.ones_like(D_eff)).unsqueeze(-1)
    u = torch.clamp(torch.round((cur_s / denom) * 255.0), 0.0, 255.0).to(torch.uint8)
    u = torch.where((amax_sub > 0.0) & (u == 0), torch.ones_like(u), u)
    eff = D_eff.unsqueeze(-1) * (u.to(torch.float32) / 255.0)  # [nsb, 4]

    # Final integer codes q in 0..(levels-1)
    inv_eff = torch.where(eff > 0.0, 1.0 / eff, torch.zeros_like(eff)).unsqueeze(-1)
    q_int = torch.clamp(torch.floor(W_sb * inv_eff + half + 0.5), 0.0, float(levels - 1)).to(torch.uint8)
    recon = (q_int.to(torch.float32) - half) * eff.unsqueeze(-1)
    se = float((W_sb - recon).pow(2).sum().item())
    sr = float(W_sb.pow(2).sum().item())

    # Pack wire superblocks on CPU numpy (fast contiguous ops)
    D_bytes = D_f16.cpu().numpy().view(np.uint8).reshape(nsb, 2)
    u_bytes = u.cpu().numpy().reshape(nsb, 4)
    q_flat = q_int.reshape(nsb, 256).cpu().numpy()

    if bits == 4:
        # 134 B/sb: 2 B D + 4 B u + 128 B packed nibbles (even in low nibble, odd in high nibble)
        q_pack = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).astype(np.uint8)
        out = np.empty((nsb, 134), dtype=np.uint8)
        out[:, 0:2] = D_bytes
        out[:, 2:6] = u_bytes
        out[:, 6:134] = q_pack
    else:
        # 102 B/sb: 2 B D + 4 B u + 64 B low 2-bit fields + 32 B high 1-bit fields
        lo = q_flat & 3
        hi = (q_flat >> 2) & 1
        lo_pack = (lo[:, 0::4] | (lo[:, 1::4] << 2) | (lo[:, 2::4] << 4) | (lo[:, 3::4] << 6)).astype(np.uint8)
        hi_pack = (
            hi[:, 0::8]
            | (hi[:, 1::8] << 1)
            | (hi[:, 2::8] << 2)
            | (hi[:, 3::8] << 3)
            | (hi[:, 4::8] << 4)
            | (hi[:, 5::8] << 5)
            | (hi[:, 6::8] << 6)
            | (hi[:, 7::8] << 7)
        ).astype(np.uint8)
        out = np.empty((nsb, 102), dtype=np.uint8)
        out[:, 0:2] = D_bytes
        out[:, 2:6] = u_bytes
        out[:, 6:70] = lo_pack
        out[:, 70:102] = hi_pack

    return out.tobytes(), se, sr


# ---- Cleanroom OCP MXFP4 quantizer (32-element UE8M0 block, {-1,0,+1} exponent search) ----
_MX_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_MX_THR = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


@torch.no_grad()
def quantize_mxfp4_chunk(W: torch.Tensor) -> Tuple[bytes, bytes, float, float]:
    N, K = W.shape
    assert K % 32 == 0
    dev = W.device
    x = W.reshape(-1, 32)
    amax = x.abs().amax(dim=-1).clamp(min=1e-30)
    e_base = torch.ceil(torch.log2(amax / 6.0) + 127.0).clamp(1.0, 254.0).to(torch.int32)
    thr = x.new_tensor(_MX_THR)
    lut = x.new_tensor(_MX_LUT)
    best_err = torch.full((x.shape[0],), float("inf"), device=dev, dtype=torch.float32)
    best_e = e_base.clone()
    best_nib = torch.zeros_like(x, dtype=torch.uint8)
    for de in (-1, 0, 1):
        ec = (e_base + de).clamp(0, 254)
        sc = torch.exp2(ec.to(torch.float32) - 127.0).unsqueeze(-1)
        mag = torch.bucketize(x.abs() / sc.clamp(min=1e-38), thr).to(torch.uint8)
        nib = mag | (((x < 0.0).to(torch.uint8)) << 3)
        recon = lut[nib.long()] * sc
        err = (x - recon).pow(2).mean(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_e = torch.where(better, ec, best_e)
        best_nib = torch.where(better.unsqueeze(-1), nib, best_nib)
    recon = lut[best_nib.long()] * torch.exp2(best_e.to(torch.float32) - 127.0).unsqueeze(-1)
    se = float((x - recon).pow(2).sum().item())
    sr = float(x.pow(2).sum().item())
    w_pack = (best_nib[:, 0::2] | (best_nib[:, 1::2] << 4)).reshape(N, K // 2).cpu().numpy().tobytes()
    s_pack = best_e.to(torch.uint8).reshape(N, K // 32).cpu().numpy().tobytes()
    return w_pack, s_pack, se, sr


def classify_s8_tensor(name: str, shape: List[int]) -> str:
    if name == "output.weight":
        return "lm_head"
    if name == "tok_embeddings.weight":
        return "embed"
    if "attention.w_gdp_in" in name or ("attention.wo" in name and tuple(shape) == (3072, 1536)):
        return "gdp"
    if "attention.wq" in name or ("attention.wo" in name and tuple(shape) == (3072, 4096)):
        return "dsa"
    if "ffn.ffn." in name:
        return "dense_ffn"
    if "shared_experts." in name:
        return "shared_ffn"
    return "other"


def target_format_for(config: str, kind: str) -> Optional[str]:
    if kind == "embed":
        return None  # tok_embeddings stays in host RAM untouched
    if config == "A":
        return "S4_K" if kind in ("gdp", "dense_ffn", "shared_ffn") else None
    if config == "B":
        return "S4_K" if kind in ("gdp", "dense_ffn", "shared_ffn", "dsa", "lm_head") else None
    if config == "C":
        return "S3_K" if kind in ("gdp", "dense_ffn", "shared_ffn", "dsa", "lm_head") else None
    if config == "MX":
        return "MXFP4" if kind in ("gdp", "dense_ffn", "shared_ffn", "dsa", "lm_head") else None
    raise ValueError(f"Unknown config: {config}")


def repack_tensor(W_orig: torch.Tensor, target_fmt: str) -> Tuple[bytes, bool, float, float]:
    """Chunk over rows (max 8192) to keep peak GPU memory low (especially for 262144x3072 lm_head)."""
    N, K = W_orig.shape
    chunk_rows = 8192
    if target_fmt == "MXFP4":
        w_parts, s_parts = [], []
        tot_se, tot_sr = 0.0, 0.0
        for r0 in range(0, N, chunk_rows):
            r1 = min(r0 + chunk_rows, N)
            wb, sb, se, sr = quantize_mxfp4_chunk(W_orig[r0:r1])
            w_parts.append(wb)
            s_parts.append(sb)
            tot_se += se
            tot_sr += sr
        return b"".join(w_parts) + b"".join(s_parts), False, tot_se, tot_sr

    bits = 4 if target_fmt == "S4_K" else 3
    parts = []
    tot_se, tot_sr = 0.0, 0.0
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        W_rot = fwht128_cols(W_orig[r0:r1])
        b, se, sr = quantize_sk_chunk(W_rot, bits)
        parts.append(b)
        tot_se += se
        tot_sr += sr
    return b"".join(parts), True, tot_se, tot_sr


def copy_range(src_f, dst_f, off: int, length: int, buf_size: int = 64 << 20) -> None:
    src_f.seek(off)
    rem = length
    while rem > 0:
        chunk = src_f.read(min(rem, buf_size))
        if not chunk:
            raise EOFError("Unexpected EOF while copying section")
        dst_f.write(chunk)
        rem -= len(chunk)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cleanroom Mistral-only fixed-trunk repacker for NemoChonk .strata v3.1")
    ap.add_argument("--src", required=True, help="Source .strata pack (Compact or Ultra)")
    ap.add_argument("--out", required=True, help="Output repacked .strata pack path")
    ap.add_argument("--config", required=True, choices=["A", "B", "C", "MX"], help="Repack config: A, B, C, or MX")
    ap.add_argument("--orig-dir", default="", help="Optional original BF16 safetensors dir (avoids S8_K double-quant)")
    ap.add_argument("--device", default="cuda:0", help="Torch device (default cuda:0)")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    orig_sf = OrigSafetensors(Path(args.orig_dir)) if args.orig_dir else None

    with open(args.src, "rb") as sf:
        hdr = bytearray(sf.read(PAGE_ALIGN))
        assert hdr[:8] == b"STRATA\x00\x01", "Not a .strata v1 container"
        sec_off = [0] * 6
        sec_len = [0] * 6
        for i in range(6):
            sec_off[i], sec_len[i] = struct.unpack_from("<QQ", hdr, 0x20 + 64 * i)
        sf.seek(sec_off[0])
        manifest_raw = zstd_decompress(sf.read(sec_len[0]))
        manifest = json.loads(manifest_raw.decode("utf-8"))

        # Check sections 2..5 are contiguous right after section 1
        assert sec_off[1] == PAGE_ALIGN, f"Unexpected sec1 offset {sec_off[1]}"
        assert sec_off[2] == sec_off[1] + sec_len[1], "Non-contiguous sec2"

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stats: Dict[str, List[float]] = {}  # kind -> [count, old_bytes, new_bytes, se, sr]
        repacked_count = 0
        from_orig_bf16 = 0
        from_s8_fallback = 0

        with open(out_path, "wb") as df:
            # Reserve header page
            df.write(bytes(PAGE_ALIGN))
            cur_sec1_off = 0

            for t in manifest["trunk_tensors"]:
                name = t["name"]
                fmt = t["format"]
                shp = t["shape"]
                old_off = int(t["offset"])
                old_bytes = int(t["bytes"])
                kind = classify_s8_tensor(name, shp) if fmt == "S8_K" else "non_s8"
                tgt = target_format_for(args.config, kind) if fmt == "S8_K" else None

                # Align tensor offset inside Section 1
                pad = align_up(cur_sec1_off, TENSOR_ALIGN) - cur_sec1_off
                if pad:
                    df.write(bytes(pad))
                    cur_sec1_off += pad

                if tgt is None:
                    # Copy raw tensor verbatim
                    t["offset"] = cur_sec1_off
                    copy_range(sf, df, sec_off[1] + old_off, old_bytes)
                    cur_sec1_off += old_bytes
                else:
                    N, K = int(shp[0]), int(shp[1])
                    if orig_sf is not None and (name in orig_sf.index or (name.startswith("model.") and name[6:] in orig_sf.index)):
                        W_f32 = orig_sf.get_f32(name, device)
                        if tuple(W_f32.shape) != (N, K):
                            raise ValueError(f"Shape mismatch for {name}: orig {tuple(W_f32.shape)} vs pack {(N, K)}")
                        from_orig_bf16 += 1
                    else:
                        sf.seek(sec_off[1] + old_off)
                        raw_s8 = sf.read(old_bytes)
                        W_rot = decode_s8k_rotated(raw_s8, (N, K), device)
                        W_f32 = fwht128_cols(W_rot) if t.get("fwht128", False) else W_rot
                        from_s8_fallback += 1

                    enc_bytes, use_fwht, se, sr = repack_tensor(W_f32, tgt)
                    del W_f32
                    df.write(enc_bytes)
                    t["format"] = tgt
                    t["fwht128"] = use_fwht
                    t["offset"] = cur_sec1_off
                    t["bytes"] = len(enc_bytes)
                    cur_sec1_off += len(enc_bytes)
                    repacked_count += 1
                    st = stats.setdefault(kind, [0.0, 0.0, 0.0, 0.0, 0.0])
                    st[0] += 1
                    st[1] += old_bytes
                    st[2] += len(enc_bytes)
                    st[3] += se
                    st[4] += sr

            # Pad Section 1 to 16 KiB page boundary
            new_sec1_len = align_up(cur_sec1_off, PAGE_ALIGN)
            if new_sec1_len > cur_sec1_off:
                df.write(bytes(new_sec1_len - cur_sec1_off))

            t_s1 = time.time()
            print(f"[repack] Config {args.config}: repacked {repacked_count} tensors "
                  f"(orig_bf16={from_orig_bf16}, s8_fallback={from_s8_fallback}) in {t_s1 - t0:.1f}s "
                  f"(sec1 {sec_len[1]/1e9:.3f} GB -> {new_sec1_len/1e9:.3f} GB)", flush=True)
            for k, (cnt, ob, nb, se, sr) in sorted(stats.items()):
                rel_l2 = math.sqrt(se / max(sr, 1e-30))
                snr = -20.0 * math.log10(max(rel_l2, 1e-12))
                print(f"  {k:12s}: n={int(cnt):3d}  {ob/1e6:7.1f} MB -> {nb/1e6:7.1f} MB  relL2={rel_l2:.4f}  SNR={snr:.2f} dB", flush=True)

            # Copy Sections 2, 3, 4, 5 verbatim (preserving relative order & alignment)
            new_sec_off = list(sec_off)
            new_sec_len = list(sec_len)
            new_sec_off[1] = PAGE_ALIGN
            new_sec_len[1] = new_sec1_len

            cur_file_off = PAGE_ALIGN + new_sec1_len
            for si in (2, 3, 4, 5):
                cur_file_off = align_up(cur_file_off, PAGE_ALIGN)
                if df.tell() < cur_file_off:
                    df.write(bytes(cur_file_off - df.tell()))
                new_sec_off[si] = cur_file_off
                new_sec_len[si] = sec_len[si]
                copy_range(sf, df, sec_off[si], sec_len[si])
                cur_file_off += sec_len[si]

            # Write updated Section 0 (zstd manifest) at end of file
            cur_file_off = align_up(cur_file_off, PAGE_ALIGN)
            if df.tell() < cur_file_off:
                df.write(bytes(cur_file_off - df.tell()))
            manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
            manifest_zst = zstd_compress(manifest_bytes, level=3)
            new_sec0_len = align_up(len(manifest_zst), PAGE_ALIGN)
            new_sec_off[0] = cur_file_off
            new_sec_len[0] = new_sec0_len
            df.write(manifest_zst)
            if new_sec0_len > len(manifest_zst):
                df.write(bytes(new_sec0_len - len(manifest_zst)))

            # Patch header section table
            for i in range(6):
                struct.pack_into("<QQ", hdr, 0x20 + 64 * i, new_sec_off[i], new_sec_len[i])
            df.seek(0)
            df.write(hdr)

    if orig_sf is not None:
        orig_sf.close()
    print(f"[repack] DONE -> {out_path} ({os.path.getsize(out_path)/1e9:.3f} GB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
