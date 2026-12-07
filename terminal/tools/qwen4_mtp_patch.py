"""tools/qwen4_mtp_patch.py - fetch, apply, and convert ISTA-DASLab's Dec-7 Qwen4 MTP patch (`mtp-patch-20261207`).

Supports Qwen's updated December 7, 2026 MTP head (`Qwen/Qwen4-35B-A3B` commit `e45bb95`) published in
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`mtp-patch/mtp-patch-20261207.bin` + `mtp-patch-20261207.json`) across ALL
three Qwen4-35B-A3B model formats:

  1. GSQ-RCO GGUFs (`patch-gguf` or `build-rt`):
       Patches older shard-1 GGUFs in-place to the Dec-7 SHA-256, or builds an `mtp-rt/` directory directly from the
       486 MB patch without touching the 13-17 GB GGUF shard.
  2. Unsloth `UD-*` GGUFs (`build-rt`):
       Builds a drop-in `mtp-rt/` directory (`dense.bin`, `dense.txt`, `experts.bin`, `experts.txt`) directly from
       `mtp-patch-20261207.bin` (`--experts native` preserves raw Q4_K blocks; `iq4_nl` / `q4_0` / `q8_0` optional).
  3. `.strata` packs (`Compact.strata`, `Balanced.strata`, `Ultra.strata` via `build-strata`):
       Builds a 16 KiB-aligned `.strata v1.2` `mtp_drafter_1L` shard (`Qwen4-35B-A3B-MTP-20261207.strata`) with
       zero-centered `w - 1.0` norms, plain BF16/F32 trunk tensors, and FWHT-128 input-rotated `S4_K` / `S8_K`
       routed experts read natively by `strata-q4-lite --mtp`.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import hashlib
import json
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import strata_quants as quants  # noqa: E402
import mtp_pack as MTP_PACK  # noqa: E402
import qwen4_strata_reader as q4s  # noqa: E402

try:
    from strata_control import tls  # noqa: E402
    tls.install()
except Exception:  # noqa: BLE001
    pass

PATCH_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
PATCH_REVISION = "44ffdcf79f095f919c39039aec829d7591813fe9"
PATCH_BIN_NAME = "mtp-patch-20261207.bin"
PATCH_JSON_NAME = "mtp-patch-20261207.json"
PATCH_BIN_REMOTE = f"mtp-patch/{PATCH_BIN_NAME}"
PATCH_JSON_REMOTE = f"mtp-patch/{PATCH_JSON_NAME}"
PATCH_BIN_SIZE = 486_792_192
PATCH_BIN_SHA256 = "05cb20f2a2d2b78535ddf8fdd2a3463feb179c9904f117d1584dd90516bfad7f"

# Exact Qwen4-35B-A3B blk.40 tensor types and logical shapes in mtp-patch-20261207.bin:
#   (ggml_type_name, shape)
PATCH_TENSOR_SPECS: dict[str, tuple[str, tuple[int, ...]]] = {
    "blk.40.attn_k.weight": ("Q4_K", (512, 2048)),
    "blk.40.attn_k_norm.weight": ("F32", (256,)),
    "blk.40.attn_output.weight": ("Q4_K", (2048, 4096)),
    "blk.40.attn_q.weight": ("Q4_K", (8192, 2048)),
    "blk.40.attn_q_norm.weight": ("F32", (256,)),
    "blk.40.attn_v.weight": ("Q4_K", (512, 2048)),
    "blk.40.ffn_down_exps.weight": ("Q4_K", (256, 2048, 512)),
    "blk.40.ffn_down_shexp.weight": ("Q4_K", (2048, 512)),
    "blk.40.ffn_gate_exps.weight": ("Q4_K", (256, 512, 2048)),
    "blk.40.ffn_gate_inp.weight": ("F32", (256, 2048)),
    "blk.40.ffn_gate_inp_shexp.weight": ("F32", (1, 2048)),
    "blk.40.ffn_gate_shexp.weight": ("Q4_K", (512, 2048)),
    "blk.40.ffn_up_exps.weight": ("Q4_K", (256, 512, 2048)),
    "blk.40.ffn_up_shexp.weight": ("Q4_K", (512, 2048)),
    "blk.40.hc_attn_down_inject.weight": ("Q4_K", (260, 8192)),
    "blk.40.hc_attn_norm.weight": ("F32", (8192,)),
    "blk.40.hc_attn_up.weight": ("Q4_K", (8192, 256)),
    "blk.40.hc_ffn_down_inject.weight": ("Q4_K", (260, 8192)),
    "blk.40.hc_ffn_norm.weight": ("F32", (8192,)),
    "blk.40.hc_ffn_up.weight": ("Q4_K", (8192, 256)),
    "blk.40.indexer.k_norm.weight": ("F32", (128,)),
    "blk.40.indexer.k_proj.weight": ("BF16", (128, 2048)),
    "blk.40.indexer.q_norm.weight": ("F32", (128,)),
    "blk.40.indexer.q_proj.weight": ("BF16", (512, 2048)),
    "blk.40.nextn.eh_proj.weight": ("Q4_K", (2048, 4096)),
    "blk.40.nextn.enorm.weight": ("F32", (2048,)),
    "blk.40.nextn.hc_head_down.weight": ("Q4_K", (256, 8192)),
    "blk.40.nextn.hc_head_norm.weight": ("F32", (8192,)),
    "blk.40.nextn.hc_head_up.weight": ("Q4_K", (8192, 256)),
    "blk.40.nextn.hnorm.weight": ("F32", (8192,)),
}

Q4_K_ID = int(gguf.GGMLQuantizationType.Q4_K)
Q8_0_ID = int(gguf.GGMLQuantizationType.Q8_0)
Q4_0_ID = int(gguf.GGMLQuantizationType.Q4_0)
IQ4_NL_ID = int(gguf.GGMLQuantizationType.IQ4_NL)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hf_url(remote: str, revision: str = PATCH_REVISION) -> str:
    ep = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or "https://huggingface.co"
    return f"{ep}/{PATCH_REPO}/resolve/{revision}/{remote}"


def fetch_patch(out_dir: Path, verify: bool = True) -> tuple[Path, Path]:
    """Download mtp-patch-20261207.json and mtp-patch-20261207.bin (resumable, SHA-256 verified)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / PATCH_JSON_NAME
    bin_path = out_dir / PATCH_BIN_NAME

    if not json_path.is_file():
        with urllib.request.urlopen(hf_url(PATCH_JSON_REMOTE), timeout=60) as resp:
            json_path.write_bytes(resp.read())

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    want_size = int(meta.get("patch_size", PATCH_BIN_SIZE))
    want_sha = str(meta.get("patch_sha256", PATCH_BIN_SHA256)).lower()

    if bin_path.is_file() and bin_path.stat().st_size == want_size:
        if not verify or sha256_file(bin_path) == want_sha:
            return bin_path, json_path

    part_path = out_dir / (PATCH_BIN_NAME + ".part")
    have = part_path.stat().st_size if part_path.is_file() else 0
    if have > want_size:
        part_path.unlink()
        have = 0

    while have < want_size:
        headers = {"Range": f"bytes={have}-"} if have > 0 else {}
        req = urllib.request.Request(hf_url(PATCH_BIN_REMOTE), headers=headers)
        with urllib.request.urlopen(req, timeout=120) as resp:
            code = getattr(resp, "status", 200)
            mode = "ab" if (have > 0 and code == 206) else "wb"
            if mode == "wb":
                have = 0
            with open(part_path, mode) as out_f:
                while True:
                    buf = resp.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    have += len(buf)

    got_sha = sha256_file(part_path)
    if got_sha != want_sha:
        raise ValueError(f"{PATCH_BIN_NAME}: SHA-256 mismatch ({got_sha} != {want_sha})")
    part_path.replace(bin_path)
    return bin_path, json_path


def load_patch_tensors(patch_bin: Path, patch_json: Path) -> dict[str, tuple[int, int]]:
    """Return {tensor_name: (patch_offset, byte_length)} validated against PATCH_TENSOR_SPECS."""
    meta = json.loads(patch_json.read_text(encoding="utf-8"))
    builds = meta.get("builds") or []
    if not builds:
        raise ValueError(f"{patch_json}: no builds entries")
    tensors = {t["name"]: (int(t["patch_offset"]), int(t["length"])) for t in builds[0]["tensors"]}
    bsize = patch_bin.stat().st_size
    for name, (tname, shape) in PATCH_TENSOR_SPECS.items():
        if name not in tensors:
            raise KeyError(f"missing required tensor in patch: {name}")
        po, ln = tensors[name]
        if po < 0 or ln <= 0 or po + ln > bsize:
            raise ValueError(f"{name}: range [{po}, {po + ln}) exceeds patch size {bsize}")
    return tensors


def decode_patch_tensor_f32(raw_mm: np.ndarray, po: int, ln: int, name: str) -> np.ndarray:
    tname, shape = PATCH_TENSOR_SPECS[name]
    sl = np.ascontiguousarray(raw_mm[po : po + ln])
    numel = int(np.prod(shape))
    if tname == "F32":
        arr = sl.view(np.float32).copy()
    elif tname == "BF16":
        u16 = sl.view(np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        arr = quants.dequantize(sl, tname).astype(np.float32, copy=False)
    if arr.size != numel:
        raise ValueError(f"{name}: decoded {arr.size} elements, expected {numel} for {shape}")
    arr = arr.reshape(shape)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: non-finite values detected")
    return arr


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16).tobytes()


def quant_q8_0_bytes(arr: np.ndarray) -> bytes:
    return quants.quantize(np.ascontiguousarray(arr, dtype=np.float32), "Q8_0").tobytes()


def _quant_rt_expert_matrix(arr_f32: np.ndarray, fmt: str) -> bytes:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if fmt == "iq4_nl":
        return MTP_PACK.iq4_nl(arr).tobytes()
    if fmt == "q4_0":
        return quants.quantize(arr, "Q4_0").tobytes()
    if fmt == "q8_0":
        return quants.quantize(arr, "Q8_0").tobytes()
    raise ValueError(f"unsupported expert format: {fmt}")


def build_mtp_rt_from_patch(
    patch_bin: Path,
    patch_json: Path,
    out_dir: Path,
    experts_fmt: str = "native",
) -> dict:
    """Build Strata `mtp-rt` (`dense.bin`, `dense.txt`, `experts.bin`, `experts.txt`) from mtp-patch-20261207."""
    tmap = load_patch_tensors(patch_bin, patch_json)
    raw_mm = np.memmap(patch_bin, dtype=np.uint8, mode="r")
    try:
        N, FF, FF_SH, NE, HC, LR = 2048, 512, 512, 256, 4, 256
        HC_DIM = HC * N
        NH, NKV, HD = 16, 2, 256

        def dec(suffix: str) -> np.ndarray:
            full = f"blk.40.{suffix}"
            po, ln = tmap[full]
            return decode_patch_tensor_f32(raw_mm, po, ln, full)

        out_dir.mkdir(parents=True, exist_ok=True)
        entries: list[tuple[str, str, int, int, bytes]] = []

        def add_norm(dst: str, suffix: str, size: int) -> None:
            # GGUF blk.40 norms already carry the +1.0 Gemma offset expected by Strata's MtpDrafter.
            arr = dec(suffix).reshape(size)
            entries.append((dst, "f32", 1, size, np.ascontiguousarray(arr, dtype=np.float32).tobytes()))

        def add_q8_arr(dst: str, arr: np.ndarray, rows: int, cols: int) -> None:
            entries.append((dst, "q8_0", rows, cols, quant_q8_0_bytes(arr.reshape(rows, cols))))

        def add_bf16_arr(dst: str, arr: np.ndarray, rows: int, cols: int) -> None:
            entries.append((dst, "bf16", rows, cols, f32_to_bf16_bytes(arr.reshape(rows, cols))))

        def add_hc_pair(dst_prefix: str, src_prefix: str) -> None:
            di = dec(f"{src_prefix}_down_inject.weight").reshape(LR + HC, HC_DIM)
            up = dec(f"{src_prefix}_up.weight").reshape(HC_DIM, LR)
            add_bf16_arr(f"{dst_prefix}.input_mix_weight_down.weight", di[:LR, :], LR, HC_DIM)
            add_bf16_arr(f"{dst_prefix}.block_inject_weight.weight", di[LR : LR + HC, :], HC, HC_DIM)
            add_bf16_arr(f"{dst_prefix}.input_mix_weight_up.weight", up, HC_DIM, LR)

        add_norm("pre_fc_norm_embedding.weight", "nextn.enorm.weight", N)
        add_norm("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", HC_DIM)
        eh = dec("nextn.eh_proj.weight").reshape(N, 2 * N)
        add_q8_arr("fc_embedding.weight", eh[:, :N], N, N)
        add_q8_arr("fc_hidden.weight", eh[:, N:], N, N)

        add_norm("attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", HC_DIM)
        add_hc_pair("attn_hyper_connection", "hc_attn")
        add_q8_arr("self_attn.q_proj.weight", dec("attn_q.weight"), NH * 2 * HD, N)
        add_q8_arr("self_attn.k_proj.weight", dec("attn_k.weight"), NKV * HD, N)
        add_q8_arr("self_attn.v_proj.weight", dec("attn_v.weight"), NKV * HD, N)
        add_q8_arr("self_attn.o_proj.weight", dec("attn_output.weight"), N, NH * HD)
        add_norm("self_attn.q_norm.weight", "attn_q_norm.weight", HD)
        add_norm("self_attn.k_norm.weight", "attn_k_norm.weight", HD)

        # Include QSA indexer weights (stacked [q_proj; k_proj] -> [640, 2048])
        ix_q = dec("indexer.q_proj.weight").reshape(512, N)
        ix_k = dec("indexer.k_proj.weight").reshape(128, N)
        add_q8_arr("self_attn.indexer.index_qk_proj.weight", np.vstack([ix_q, ix_k]), 640, N)
        add_norm("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", 128)
        add_norm("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", 128)

        add_norm("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", HC_DIM)
        add_hc_pair("mlp_hyper_connection", "hc_ffn")
        add_bf16_arr("mlp.gate.weight", dec("ffn_gate_inp.weight"), NE, N)
        add_bf16_arr("mlp.shared_expert_gate.weight", dec("ffn_gate_inp_shexp.weight"), 1, N)
        add_q8_arr("mlp.shared_expert.gate_proj.weight", dec("ffn_gate_shexp.weight"), FF_SH, N)
        add_q8_arr("mlp.shared_expert.up_proj.weight", dec("ffn_up_shexp.weight"), FF_SH, N)
        add_q8_arr("mlp.shared_expert.down_proj.weight", dec("ffn_down_shexp.weight"), N, FF_SH)

        add_norm("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", HC_DIM)
        add_bf16_arr("hyper_connection_mixer.input_mix_weight_down.weight", dec("nextn.hc_head_down.weight"), LR, HC_DIM)
        add_bf16_arr("hyper_connection_mixer.input_mix_weight_up.weight", dec("nextn.hc_head_up.weight"), HC_DIM, LR)

        entries.sort(key=lambda e: e[0])
        dense_lines: list[str] = []
        off = 0
        with open(out_dir / "dense.bin", "wb") as df:
            for name, kind, rows, cols, raw in entries:
                pad = (-off) % 256
                if pad:
                    df.write(b"\0" * pad)
                    off += pad
                df.write(raw)
                dense_lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
                off += len(raw)
        (out_dir / "dense.txt").write_text("\n".join(dense_lines) + "\n", encoding="utf-8")

        g_po, g_ln = tmap["blk.40.ffn_gate_exps.weight"]
        u_po, u_ln = tmap["blk.40.ffn_up_exps.weight"]
        d_po, d_ln = tmap["blk.40.ffn_down_exps.weight"]

        if experts_fmt == "native":
            gu_type = d_type = Q4_K_ID
            gu_row = (N // 256) * 144
            d_row = (FF // 256) * 144
            blob_bytes = 2 * FF * gu_row + N * d_row
            g_raw = raw_mm[g_po : g_po + g_ln].reshape(NE, FF * gu_row)
            u_raw = raw_mm[u_po : u_po + u_ln].reshape(NE, FF * gu_row)
            d_raw = raw_mm[d_po : d_po + d_ln].reshape(NE, N * d_row)
            with open(out_dir / "experts.bin", "wb") as ef:
                for e in range(NE):
                    ef.write(g_raw[e].tobytes())
                    ef.write(u_raw[e].tobytes())
                    ef.write(d_raw[e].tobytes())
            exp_desc = "native Q4_K/Q4_K"
        else:
            type_map = {"iq4_nl": IQ4_NL_ID, "q4_0": Q4_0_ID, "q8_0": Q8_0_ID}
            gu_type = d_type = type_map[experts_fmt]
            gu_enum = gguf.GGMLQuantizationType(gu_type)
            gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
            gu_row = (N // gu_blk) * gu_bsz
            d_row = (FF // gu_blk) * gu_bsz
            blob_bytes = 2 * FF * gu_row + N * d_row
            g_all = decode_patch_tensor_f32(raw_mm, g_po, g_ln, "blk.40.ffn_gate_exps.weight")
            u_all = decode_patch_tensor_f32(raw_mm, u_po, u_ln, "blk.40.ffn_up_exps.weight")
            d_all = decode_patch_tensor_f32(raw_mm, d_po, d_ln, "blk.40.ffn_down_exps.weight")
            with open(out_dir / "experts.bin", "wb") as ef:
                for e in range(NE):
                    blob = (
                        _quant_rt_expert_matrix(g_all[e], experts_fmt)
                        + _quant_rt_expert_matrix(u_all[e], experts_fmt)
                        + _quant_rt_expert_matrix(d_all[e], experts_fmt)
                    )
                    if len(blob) != blob_bytes:
                        raise ValueError(f"expert {e}: blob size {len(blob)} != {blob_bytes}")
                    ef.write(blob)
            exp_desc = f"native {gu_enum.name}/{gu_enum.name}"

        (out_dir / "experts.txt").write_text(
            f"format native\n"
            f"gu_type {gu_type}\n"
            f"d_type {d_type}\n"
            f"n_expert {NE}\n"
            f"n_embd {N}\n"
            f"n_ff {FF}\n"
            f"blob_bytes {blob_bytes}\n",
            encoding="utf-8",
        )
        return {
            "dense_tensors": len(entries),
            "dense_bytes": off,
            "experts_bytes": NE * blob_bytes,
            "experts_desc": exp_desc,
            "gu_type": gu_type,
            "d_type": d_type,
            "blob_bytes": blob_bytes,
        }
    finally:
        mm_obj = getattr(raw_mm, "_mmap", None)
        if mm_obj is not None:
            mm_obj.close()


def encode_sk(arr_f32: np.ndarray, code: str) -> bytes:
    """Encode float32 array (numel % 256 == 0) into .strata S4_K or S8_K superblocks."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 4, 64)
    n = a.shape[0]
    if code == "S8_K":
        amax = np.abs(a).max(axis=2)  # [n, 4]
        eff_want = amax / np.float32(127.0)
        d_f16 = eff_want.max(axis=1).astype(np.float16)
        d = d_f16.astype(np.float32)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(d > 0, np.clip(np.rint(255.0 * eff_want / d), 0, 255), 0).astype(np.uint8)
        eff = d * (u.astype(np.float32) / np.float32(255.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(eff[:, :, None] > 0, np.clip(np.rint(a / eff[:, :, None]), -127, 127), 0).astype(np.int8)
        out = np.empty((n, 262), dtype=np.uint8)
        out[:, :2] = d_f16.view(np.uint8).reshape(n, 2)
        out[:, 2:6] = u
        out[:, 6:] = q.view(np.uint8).reshape(n, 256)
        return out.tobytes()

    if code == "S4_K":
        amax = np.abs(a).max(axis=2)  # [n, 4]
        eff_want = amax / np.float32(7.5)
        d_f16 = eff_want.max(axis=1).astype(np.float16)
        d = d_f16.astype(np.float32)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(d > 0, np.clip(np.rint(255.0 * eff_want / d), 0, 255), 0).astype(np.uint8)
        eff = d * (u.astype(np.float32) / np.float32(255.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            bits = np.where(eff[:, :, None] > 0, np.clip(np.rint(a / eff[:, :, None] + 7.5), 0, 15), 7).astype(np.uint8)
        b256 = bits.reshape(n, 256)
        pl = (b256[:, 0::2] | (b256[:, 1::2] << 4)).astype(np.uint8)
        out = np.empty((n, 134), dtype=np.uint8)
        out[:, :2] = d_f16.view(np.uint8).reshape(n, 2)
        out[:, 2:6] = u
        out[:, 6:] = pl
        return out.tobytes()

    raise ValueError(f"unsupported .strata S_K export code: {code}")


def _zstd_compress_16k(json_bytes: bytes) -> bytes:
    """Compress manifest JSON into a 16 KiB-aligned Section 0 frame (zstd + skippable padding frame if needed)."""
    try:
        import zstandard
        cbytes = zstandard.ZstdCompressor(level=3, write_content_size=True).compress(json_bytes)
    except ImportError:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "m.json"
            outp = Path(td) / "m.json.zst"
            inp.write_bytes(json_bytes)
            subprocess.check_call(["zstd", "-q", "-3", "-f", str(inp), "-o", str(outp)])
            cbytes = outp.read_bytes()

    rem = (-len(cbytes)) % 16384
    if rem == 0:
        return cbytes
    if rem >= 8:
        skip_len = rem - 8
        return cbytes + struct.pack("<II", 0x184D2A50, skip_len) + (b"\0" * skip_len)
    # Need an extra 16 KiB page so the skippable header (8 B) fits cleanly
    skip_len = (rem + 16384) - 8
    return cbytes + struct.pack("<II", 0x184D2A50, skip_len) + (b"\0" * skip_len)


def build_mtp_strata_from_patch(
    patch_bin: Path,
    patch_json: Path,
    out_strata: Path,
    experts_code: str = "S4_K",
) -> dict:
    """Build a 16 KiB-aligned `.strata v1.2` `mtp_drafter_1L` file directly from mtp-patch-20261207."""
    code_up = experts_code.upper()
    if code_up not in ("S4_K", "S8_K"):
        raise ValueError(f"experts_code must be S4_K or S8_K, got {experts_code!r}")
    code_id = q4s.CODE_IDS[code_up]
    sb_sz = q4s.SB_BYTES[code_up]

    tmap = load_patch_tensors(patch_bin, patch_json)
    raw_mm = np.memmap(patch_bin, dtype=np.uint8, mode="r")
    try:
        N, FF, NE, HC, LR = 2048, 512, 256, 4, 256
        HC_DIM = HC * N

        def dec(suffix: str) -> np.ndarray:
            full = f"blk.40.{suffix}"
            po, ln = tmap[full]
            return decode_patch_tensor_f32(raw_mm, po, ln, full)

        # Build the 29 trunk tensors matching Qwen4-35B-A3B-MTP.strata's exact names, shapes, and (w - 1.0) zero-centered norms.
        trunk_items: list[tuple[str, str, list[int], bytes]] = []

        def put_bf16(name: str, arr: np.ndarray, shape: list[int]) -> None:
            trunk_items.append((name, "BF16", shape, f32_to_bf16_bytes(arr.reshape(shape))))

        def put_norm_f32(name: str, suffix: str, size: int) -> None:
            w_zero = dec(suffix).reshape(size) - np.float32(1.0)
            trunk_items.append((name, "F32", [size], np.ascontiguousarray(w_zero, dtype=np.float32).tobytes()))

        def put_norm_bf16(name: str, suffix: str, size: int) -> None:
            w_zero = dec(suffix).reshape(size) - np.float32(1.0)
            trunk_items.append((name, "BF16", [size], f32_to_bf16_bytes(w_zero)))

        eh = dec("nextn.eh_proj.weight").reshape(N, 2 * N)
        put_bf16("mtp.fc_embedding.weight", eh[:, :N], [N, N])
        put_bf16("mtp.fc_hidden.weight", eh[:, N:], [N, N])

        put_norm_f32("mtp.hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", HC_DIM)
        put_bf16("mtp.hyper_connection_mixer.input_mix_weight_down.weight", dec("nextn.hc_head_down.weight"), [LR, HC_DIM])
        put_bf16("mtp.hyper_connection_mixer.input_mix_weight_up.weight", dec("nextn.hc_head_up.weight"), [HC_DIM, LR])

        ahc_di = dec("hc_attn_down_inject.weight").reshape(LR + HC, HC_DIM)
        put_bf16("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", ahc_di[LR : LR + HC, :], [HC, HC_DIM])
        put_norm_f32("mtp.layers.0.attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", HC_DIM)
        put_bf16("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", ahc_di[:LR, :], [LR, HC_DIM])
        put_bf16("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", dec("hc_attn_up.weight"), [HC_DIM, LR])

        put_bf16("mtp.layers.0.mlp.gate.weight", dec("ffn_gate_inp.weight"), [NE, N])
        put_bf16("mtp.layers.0.mlp.shared_expert.down_proj.weight", dec("ffn_down_shexp.weight"), [N, FF])
        put_bf16("mtp.layers.0.mlp.shared_expert.gate_proj.weight", dec("ffn_gate_shexp.weight"), [FF, N])
        put_bf16("mtp.layers.0.mlp.shared_expert.up_proj.weight", dec("ffn_up_shexp.weight"), [FF, N])
        put_bf16("mtp.layers.0.mlp.shared_expert_gate.weight", dec("ffn_gate_inp_shexp.weight"), [1, N])

        mhc_di = dec("hc_ffn_down_inject.weight").reshape(LR + HC, HC_DIM)
        put_bf16("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", mhc_di[LR : LR + HC, :], [HC, HC_DIM])
        put_norm_f32("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", HC_DIM)
        put_bf16("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", mhc_di[:LR, :], [LR, HC_DIM])
        put_bf16("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", dec("hc_ffn_up.weight"), [HC_DIM, LR])

        ix_q = dec("indexer.q_proj.weight").reshape(512, N)
        ix_k = dec("indexer.k_proj.weight").reshape(128, N)
        put_bf16("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", np.vstack([ix_q, ix_k]), [640, N])
        put_norm_bf16("mtp.layers.0.self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", 128)
        put_norm_bf16("mtp.layers.0.self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", 128)

        put_norm_f32("mtp.layers.0.self_attn.k_norm.weight", "attn_k_norm.weight", 256)
        put_bf16("mtp.layers.0.self_attn.k_proj.weight", dec("attn_k.weight"), [512, N])
        put_bf16("mtp.layers.0.self_attn.o_proj.weight", dec("attn_output.weight"), [N, 4096])
        put_norm_f32("mtp.layers.0.self_attn.q_norm.weight", "attn_q_norm.weight", 256)
        put_bf16("mtp.layers.0.self_attn.q_proj.weight", dec("attn_q.weight"), [8192, N])
        put_bf16("mtp.layers.0.self_attn.v_proj.weight", dec("attn_v.weight"), [512, N])

        put_norm_f32("mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight", N)
        put_norm_f32("mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight", HC_DIM)

        trunk_items.sort(key=lambda x: x[0])

        s1_chunks: list[bytes] = []
        manifest_tensors: list[dict] = []
        s1_off = 0
        for name, fmt, shape, bdata in trunk_items:
            pad = (-s1_off) % 256
            if pad:
                s1_chunks.append(b"\0" * pad)
                s1_off += pad
            manifest_tensors.append({
                "name": name,
                "format": fmt,
                "shape": shape,
                "offset": s1_off,
                "bytes": len(bdata),
            })
            s1_chunks.append(bdata)
            s1_off += len(bdata)
        s1_pad = (-s1_off) % 16384
        if s1_pad:
            s1_chunks.append(b"\0" * s1_pad)
            s1_off += s1_pad
        s1_bytes = b"".join(s1_chunks)
        s1_sha = hashlib.sha256(s1_bytes).digest()

        # Section 4: 256 routed experts (FWHT-128 rotated input columns: gate [512, 2048], up [512, 2048], down [2048, 512])
        g_po, g_ln = tmap["blk.40.ffn_gate_exps.weight"]
        u_po, u_ln = tmap["blk.40.ffn_up_exps.weight"]
        d_po, d_ln = tmap["blk.40.ffn_down_exps.weight"]
        g_all = decode_patch_tensor_f32(raw_mm, g_po, g_ln, "blk.40.ffn_gate_exps.weight")
        u_all = decode_patch_tensor_f32(raw_mm, u_po, u_ln, "blk.40.ffn_up_exps.weight")
        d_all = decode_patch_tensor_f32(raw_mm, d_po, d_ln, "blk.40.ffn_down_exps.weight")

        sb_gu = (2 * FF * N) // 256
        gu_b = sb_gu * sb_sz
        gu_al = (gu_b + 255) & ~255
        gu_pad = gu_al - gu_b
        sb_dn = (N * FF) // 256
        dn_b = sb_dn * sb_sz
        raw_body_len = gu_al + dn_b
        stride = (raw_body_len + 16383) & ~16383
        tail_pad = stride - raw_body_len

        out_strata.parent.mkdir(parents=True, exist_ok=True)
        s1_file_off = 16384
        s4_file_off = s1_file_off + len(s1_bytes)
        s4_len = NE * stride
        s3_file_off = s4_file_off + s4_len
        s3_len = 16384  # 256 * 32 B = 8192 B + 8192 B page padding

        manifest_obj = {
            "format": "strata_v1.2",
            "shard_role": "mtp_drafter_1L",
            "tag": "ista_mtp_patch_20261207_e45bb95",
            "source_model": "Qwen/Qwen4-35B-A3B@e45bb95",
            "patch_repo": f"{PATCH_REPO}@{PATCH_REVISION}",
            "fwht_block": 128,
            "num_physical_layers": 1,
            "num_experts_per_layer": NE,
            "num_experts": NE,
            "top_k": 8,
            "experts_code": code_up,
            "trunk_tensors": manifest_tensors,
        }
        s0_bytes = _zstd_compress_16k(json.dumps(manifest_obj, indent=2).encode("utf-8"))
        s0_sha = hashlib.sha256(s0_bytes).digest()
        s0_file_off = s3_file_off + s3_len

        s3_buf = bytearray(s3_len)
        s4_hasher = hashlib.sha256()

        with open(out_strata, "wb") as f:
            # Placeholder 16 KiB header page
            f.write(b"\0" * 16384)
            f.write(s1_bytes)
            for eid in range(NE):
                gu_mat = np.vstack([g_all[eid], u_all[eid]])  # [1024, 2048]
                gu_rot = q4s.fwht128_cols(gu_mat)
                dn_rot = q4s.fwht128_cols(d_all[eid])         # [2048, 512]
                gu_enc = encode_sk(gu_rot, code_up)
                dn_enc = encode_sk(dn_rot, code_up)
                ebody = gu_enc + (b"\0" * gu_pad) + dn_enc + (b"\0" * tail_pad)
                if len(ebody) != stride:
                    raise ValueError(f"expert {eid}: body len {len(ebody)} != {stride}")
                f.write(ebody)
                s4_hasher.update(ebody)
                struct.pack_into(
                    "<HBBHHQIIII",
                    s3_buf,
                    eid * 32,
                    eid,
                    code_id,
                    code_id,
                    1,
                    1,
                    eid * stride,
                    raw_body_len,
                    gu_al,
                    0,
                    0,
                )
            s3_sha = hashlib.sha256(s3_buf).digest()
            f.write(s3_buf)
            f.write(s0_bytes)

            # Build and write the 16 KiB Page16K header frame at offset 0
            hdr = bytearray(16384)
            hdr[0:8] = b"STRATA\x00\x01"
            struct.pack_into("<IHH", hdr, 8, 1, 0, 6)  # flags=1, profile=Tiered(0), num_sections=6
            struct.pack_into("<H", hdr, 0x10, 1)       # tile_layout_id=1 (16 KiB layout table at 0x20)
            sec_specs = [
                (s0_file_off, len(s0_bytes), s0_sha, 0, 0),
                (s1_file_off, len(s1_bytes), s1_sha, 1, 0),
                (0, 0, b"\0" * 32, 2, 0),
                (s3_file_off, s3_len, s3_sha, 3, 0),
                (s4_file_off, s4_len, s4_hasher.digest(), 4, 0),
                (0, 0, b"\0" * 32, 5, 0),
            ]
            for idx, (fo, bl, sha, sid, sfl) in enumerate(sec_specs):
                struct.pack_into("<QQ32sIIQ", hdr, 0x20 + idx * 64, fo, bl, sha, sid, sfl, 0)
            f.seek(0)
            f.write(hdr)

        return {
            "file": str(out_strata),
            "total_bytes": s0_file_off + len(s0_bytes),
            "trunk_tensors": len(manifest_tensors),
            "experts": NE,
            "experts_code": code_up,
        }
    finally:
        mm_obj = getattr(raw_mm, "_mmap", None)
        if mm_obj is not None:
            mm_obj.close()


def patch_gsq_gguf(gguf_path: Path, patch_bin: Path, patch_json: Path) -> str:
    """Apply mtp-patch-20261207.bin in-place to an unpatched GSQ-RCO shard-1 GGUF and verify new_sha256."""
    meta = json.loads(patch_json.read_text(encoding="utf-8"))
    size = gguf_path.stat().st_size
    matches = [b for b in meta.get("builds", []) if int(b["size"]) == size and b["file"] == gguf_path.name]
    if not matches:
        matches = [b for b in meta.get("builds", []) if int(b["size"]) == size]
    if not matches:
        raise ValueError(f"{gguf_path.name}: file size {size} does not match any GSQ-RCO build in {patch_json.name}")
    build = matches[0]
    cur_sha = sha256_file(gguf_path)
    if cur_sha == build["new_sha256"]:
        return cur_sha
    if cur_sha != build["old_sha256"]:
        raise ValueError(f"{gguf_path.name}: unexpected SHA-256 {cur_sha} (neither old nor new)")

    patch_data = patch_bin.read_bytes()
    with open(gguf_path, "r+b") as f:
        for t in build["tensors"]:
            po, ln, off = int(t["patch_offset"]), int(t["length"]), int(t["offset"])
            f.seek(off)
            f.write(patch_data[po : po + ln])
    new_sha = sha256_file(gguf_path)
    if new_sha != build["new_sha256"]:
        raise ValueError(f"{gguf_path.name}: post-patch SHA-256 {new_sha} != expected {build['new_sha256']}")
    return new_sha


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Download mtp-patch-20261207.bin + .json from Hugging Face")
    p_fetch.add_argument("--dir", required=True, help="Destination directory")

    p_rt = sub.add_parser("build-rt", help="Build GGUF engine mtp-rt/ folder (for Unsloth UD-* and GSQ-RCO GGUFs)")
    p_rt.add_argument("--patch-dir", required=True, help="Directory holding mtp-patch-20261207.{bin,json} (fetched if missing)")
    p_rt.add_argument("--out", required=True, help="Output mtp-rt directory")
    p_rt.add_argument("--experts", choices=("native", "iq4_nl", "q4_0", "q8_0"), default="native")

    p_st = sub.add_parser("build-strata", help="Build .strata v1.2 MTP shard (for Compact/Balanced/Ultra .strata packs)")
    p_st.add_argument("--patch-dir", required=True, help="Directory holding mtp-patch-20261207.{bin,json} (fetched if missing)")
    p_st.add_argument("--out", required=True, help="Output .strata MTP file path")
    p_st.add_argument("--experts", choices=("s4_k", "s8_k", "S4_K", "S8_K"), default="S4_K")

    p_gg = sub.add_parser("patch-gguf", help="Patch an older GSQ-RCO shard-1 GGUF in place to Dec-7 weights")
    p_gg.add_argument("--patch-dir", required=True)
    p_gg.add_argument("--gguf", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        bpath, jpath = fetch_patch(Path(a.dir))
        print(f"fetched {bpath} ({bpath.stat().st_size} B) and {jpath}")
        return 0

    pdir = Path(a.patch_dir)
    bpath = pdir / PATCH_BIN_NAME
    jpath = pdir / PATCH_JSON_NAME
    if not (bpath.is_file() and jpath.is_file()):
        bpath, jpath = fetch_patch(pdir)

    if a.cmd == "build-rt":
        info = build_mtp_rt_from_patch(bpath, jpath, Path(a.out), experts_fmt=a.experts)
        print(
            f"wrote {a.out}: experts.bin {info['experts_bytes']} B [{info['experts_desc']}], "
            f"dense.bin {info['dense_bytes']} B ({info['dense_tensors']} tensors)"
        )
        return 0

    if a.cmd == "build-strata":
        info = build_mtp_strata_from_patch(bpath, jpath, Path(a.out), experts_code=a.experts)
        print(
            f"wrote {info['file']}: {info['total_bytes']} B "
            f"({info['trunk_tensors']} trunk tensors, {info['experts']} {info['experts_code']} experts)"
        )
        return 0

    if a.cmd == "patch-gguf":
        sha = patch_gsq_gguf(Path(a.gguf), bpath, jpath)
        print(f"patched {a.gguf}: sha256={sha}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
