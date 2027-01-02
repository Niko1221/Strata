"""Fast streaming trunk40 GGUF splitter for Qwen4-35B-A3B fused GGUFs.

Avoids full-file memmap thrashing and disables NTFS transparent compression on the
newly created output file before streaming tensor payloads in 32 MiB chunks.
Produces byte-identical trunk40 layout to terminal/tools/qwen4_split_gguf.py.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import logging
from pathlib import Path
import struct
import sys
import time
from typing import Any

from tqdm import tqdm

LOGGER = logging.getLogger("qwen4_split_fast")

NEON_TOOLS = Path(
    r"C:\Users\downl\.local\share\opencode\worktree\6ac03e\neon-orchid\terminal\tools"
)
if str(NEON_TOOLS) not in sys.path:
    sys.path.insert(0, str(NEON_TOOLS))

import strata_gguf as gguf  # type: ignore[import-not-found]

FSCTL_SET_COMPRESSION = 0x0009C040
COMPRESSION_FORMAT_NONE = 0
CHUNK_BYTES = 32 * 1024 * 1024


def disable_ntfs_compression(path: Path) -> bool:
    """Clear NTFS compression on an empty/new file via DeviceIoControl (no admin needed)."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    FILE_SHARE_READ = 1
    FILE_SHARE_WRITE = 2
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        None,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == INVALID_HANDLE_VALUE:
        LOGGER.warning("CreateFileW failed for compression clear: err=%d", ctypes.get_last_error())
        return False
    try:
        fmt = ctypes.c_ushort(COMPRESSION_FORMAT_NONE)
        returned = wintypes.DWORD(0)
        ok = kernel32.DeviceIoControl(
            handle,
            FSCTL_SET_COMPRESSION,
            ctypes.byref(fmt),
            ctypes.sizeof(fmt),
            None,
            0,
            ctypes.byref(returned),
            None,
        )
        if not ok:
            LOGGER.warning("FSCTL_SET_COMPRESSION failed: err=%d", ctypes.get_last_error())
        return bool(ok)
    finally:
        kernel32.CloseHandle(handle)


def merged_splits(meta: dict[str, Any]) -> dict[str, list[tuple[str, int, int]]]:
    """Return llama.cpp fused-tensor row split ranges matching qwen4_split_gguf.py."""
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out: dict[str, list[tuple[str, int, int]]] = {}
    for layer in range(trunk):
        b = f"blk.{layer}."
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out


def pad_to(offset: int, align: int) -> int:
    """Round offset up to a multiple of align."""
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def split_gguf_streaming(src_path: Path, out_path: Path) -> int:
    """Stream-copy src_path into a trunk40 GGUF at out_path with zero re-quantization."""
    t0 = time.perf_counter()
    LOGGER.info("Reading header: %s", src_path)
    reader = gguf.GGUFReader(str(src_path))
    meta = {k: f.contents() for k, f in reader.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        LOGGER.error("Unsupported architecture %r (expected qwen4exp)", arch)
        return 1

    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    splits = merged_splits(meta)
    drop_prefix = f"blk.{trunk}."
    align = int(reader.alignment)

    # Plan output tensors: (out_name, gguf_dims, dtype, src_file_offset, nbytes)
    plan: list[tuple[str, list[int], int, int, int]] = []
    total_bytes = 0
    for t in reader.tensors:
        if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
            continue
        src_abs_off = int(t.data_offset)
        nbytes = int(t.n_bytes)
        gguf_dims = [int(d) for d in t.shape]  # GGUF ne0, ne1, ...
        if t.name in splits:
            rows = gguf_dims[1] if len(gguf_dims) > 1 else 1
            if rows <= 0 or nbytes % rows != 0:
                LOGGER.error("Invalid row geometry for %s: dims=%s nbytes=%d", t.name, gguf_dims, nbytes)
                return 1
            row_bytes = nbytes // rows
            for out_name, r0, r1 in splits[t.name]:
                part_bytes = (r1 - r0) * row_bytes
                part_dims = [gguf_dims[0], r1 - r0] + gguf_dims[2:]
                plan.append((out_name, part_dims, int(t.tensor_type), src_abs_off + r0 * row_bytes, part_bytes))
                total_bytes += part_bytes
        else:
            plan.append((t.name, gguf_dims, int(t.tensor_type), src_abs_off, nbytes))
            total_bytes += nbytes

    LOGGER.info(
        "Planned %d output tensors (%.2f GiB), trunk=%d (+%d MTP dropped), align=%d",
        len(plan),
        total_bytes / (1024**3),
        trunk,
        n_mtp,
        align,
    )

    # Pre-create empty file and clear NTFS compression before writing bytes.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out_path.touch()
    uncompressed = disable_ntfs_compression(out_path)
    LOGGER.info("NTFS compression disabled on output: %s", uncompressed)

    writer = gguf.GGUFWriter(str(out_path), arch="qwen4exp")
    writer.data_alignment = align

    for key, f in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        # Keep block_count=41, nextn_predict_layers=1, and full compress_ratios/recurrent_layers
        # to match Strata q4_lite's compiled kCompiledGeometry (n_layers=40, n_mtp_layers=1).
        writer.add_key_value(key, val, vtype, subtype)

    # Write header + KV section via GGUFWriter, then stream TI + tensor data directly.
    writer.fout = open(out_path, "wb", buffering=CHUNK_BYTES)
    writer.fout.write(struct.pack("<4sIQQ", b"GGUF", 3, len(plan), len(writer.kv_data)))
    writer.state = "header"
    writer.write_kv_data_to_file()

    # Build tensor info table
    ti = bytearray()
    rel_off = 0
    for out_name, dims, dtype, _src_off, nbytes in plan:
        ti += writer._pack_val(out_name, gguf.GGUFValueType.STRING, add_vtype=False)
        ti += struct.pack("<I", len(dims))
        for d in dims:
            ti += struct.pack("<Q", d)
        ti += struct.pack("<I", dtype)
        ti += struct.pack("<Q", rel_off)
        rel_off = pad_to(rel_off + nbytes, align)
    writer.fout.write(ti)
    pad = pad_to(writer.fout.tell(), align) - writer.fout.tell()
    if pad:
        writer.fout.write(bytes(pad))

    # Release memmap inside reader before streaming with a plain file handle.
    reader.close() if hasattr(reader, "close") else None
    del reader

    with open(src_path, "rb", buffering=CHUNK_BYTES) as fin:
        with tqdm(total=total_bytes, unit="B", unit_scale=True, desc=out_path.name) as bar:
            for _out_name, _dims, _dtype, src_off, nbytes in plan:
                fin.seek(src_off)
                rem = nbytes
                while rem > 0:
                    chunk = fin.read(min(rem, CHUNK_BYTES))
                    if not chunk:
                        raise IOError(f"Unexpected EOF at offset {src_off}")
                    writer.fout.write(chunk)
                    rem -= len(chunk)
                    bar.update(len(chunk))
                tpad = pad_to(nbytes, align) - nbytes
                if tpad:
                    writer.fout.write(bytes(tpad))

    writer.close()
    elapsed = time.perf_counter() - t0
    rate = (total_bytes / (1024**2)) / max(elapsed, 0.001)
    LOGGER.info("Finished %s in %.1fs (%.1f MiB/s)", out_path, elapsed, rate)
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description="Fast streaming Qwen4 trunk40 GGUF splitter.")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    return split_gguf_streaming(Path(args.gguf), Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
