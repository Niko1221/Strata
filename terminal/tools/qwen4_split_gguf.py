"""tools/qwen4_split_gguf.py - a trunk-view GGUF for Qwen4-35B-A3B, from the published Unsloth file.

The published file is llama.cpp's layout: `block_count` 41 (40 trunk layers + the in-file MTP block `blk.40`) and
merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).  Strata's qwen4exp layout wants the trunk
alone, with those tensors apart.  This tool writes one GGUF that is exactly that:

  * `qwen4exp.block_count` = trunk (block_count - nextn_predict_layers), and `nextn_predict_layers` is dropped;
    `attention.compress_ratios` and `attention.recurrent_layers` are cut to the trunk, so the engine's geometry
    guard reads 40 and every layer keeps its GDN/QSA kind.
  * the merged tensors are split along the output dimension (GGUF ne1) in llama.cpp's order
    (src/models/qwen4exp.cpp `create_merged`): qkv then gate, beta then alpha, down then inject.  A quantized row
    is self-contained - Q8_0/Q5_K/Q4_K/IQ4_XS all block along ne0 - so the parts are byte-exact slices of the
    source rows, not a re-quantization.
  * `blk.<trunk>.*` (the MTP block) and `per_layer_token_embd.weight` (the 20B n-gram table) are left out: the
    former is a separate drafter, the latter is read from the original file with `--ple-gguf`.
  * with `--iq1s-as-iq1m`, a routed-expert tensor (`blk.N.ffn_{gate,up,down}_exps.weight`) stored as IQ1_S is
    written as IQ1_M, which dequantizes to the same float32 values, bit for bit.  ISTA-DASLab's GSQ-RCO IQ2_S file
    keeps the gate/up experts of layers 1, 4 and 5 in IQ1_S; an engine build without IQ1_S expert kernels refuses
    them at start, and IQ1_M is a type the expert kernels take.  Both types use the same 2048-entry grid and the same
    +-0.125 delta; IQ1_M only stores them more finely: a 3-bit scale per 16 values (IQ1_S: per 32), a delta sign per 8
    values (IQ1_S: per 32) and the fp16 block scale spread over the top nibbles of its four scale words.  So each
    50-byte IQ1_S block maps to one 56-byte IQ1_M block that repeats its scale and sign (iq1s_to_iq1m).  Without the
    flag every tensor is copied as before, and the tool prints a one-line note when it copied routed IQ1_S experts.

    python tools/qwen4_split_gguf.py --gguf model-00001-of-00002.gguf --out model-trunk40.gguf

The default path streams the tensor payloads in 32 MiB chunks straight from the source file (no full-file
memory map, so a 36 GB shard never gets touched page by page), and clears NTFS transparent compression on the
output before the bytes land.  `--mmap` keeps the legacy whole-file memory-map path (a numpy view per tensor).

The output is a normal single-shard GGUF.  Use it as `--native` (and `--native-dense-gguf` where that is wanted);
`--ple-gguf` keeps pointing at the original shard 1 so the PLE table is still found in shard 2.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import ctypes
from ctypes import wintypes
import struct
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

CHUNK_BYTES = 32 * 1024 * 1024
FSCTL_SET_COMPRESSION = 0x0009C040


def disable_ntfs_compression(path: Path) -> bool:
    """Clear NTFS transparent compression on an empty/new output file (no admin needed)."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
    FILE_SHARE_READ, FILE_SHARE_WRITE = 1, 2
    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL = 3, 0x80
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    handle = kernel32.CreateFileW(str(path), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if handle == INVALID_HANDLE_VALUE:
        return False
    try:
        fmt = ctypes.c_ushort(0)  # COMPRESSION_FORMAT_NONE
        returned = wintypes.DWORD(0)
        return bool(kernel32.DeviceIoControl(handle, FSCTL_SET_COMPRESSION, ctypes.byref(fmt),
                                             ctypes.sizeof(fmt), None, 0, ctypes.byref(returned), None))
    finally:
        kernel32.CloseHandle(handle)


def merged_splits(meta: dict) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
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
    out = {}
    for l in range(trunk):
        b = "blk.%d." % l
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
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def split_streaming(src: Path, out_path: Path, *, keep_geometry: bool = False) -> int:
    """Stream-copy src into a trunk-view GGUF at out_path: chunked payloads, no full-file memmap."""
    r = gguf.GGUFReader(str(src))
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    if n_mtp <= 0:
        print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)
    splits = merged_splits(meta)
    drop_prefix = "blk.%d." % trunk
    align = int(r.alignment)

    # Plan the output tensors: (name, dims, dtype, source offset, bytes).  The merged tensors become byte-exact
    # row slices; everything else copies whole.  The MTP block and the PLE table stay out.
    plan = []
    total = 0
    kept_iq1s = 0
    for t in r.tensors:
        if ROUTED_EXPERTS.fullmatch(t.name) and t.tensor_type == gguf.GGMLQuantizationType.IQ1_S:
            kept_iq1s += 1
        if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
            continue
        src_off, nbytes = int(t.data_offset), int(t.n_bytes)
        dims = [int(d) for d in t.shape]
        if t.name in splits:
            rows = dims[1] if len(dims) > 1 else 1
            row_bytes = nbytes // rows if rows and nbytes % rows == 0 else 0
            if row_bytes <= 0:
                print("%s: no output rows" % t.name)
                return 1
            for name, r0, r1 in splits[t.name]:
                plan.append((name, [dims[0], r1 - r0] + dims[2:], int(t.tensor_type), src_off + r0 * row_bytes, (r1 - r0) * row_bytes))
                total += (r1 - r0) * row_bytes
        else:
            plan.append((t.name, dims, int(t.tensor_type), src_off, nbytes))
            total += nbytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out_path.touch()
    disable_ntfs_compression(out_path)

    w = gguf.GGUFWriter(str(out_path), arch="qwen4exp")
    w.data_alignment = align
    # The Hakua q4_lite reader subtracts nextn itself and checks the original
    # array lengths. Both layouts omit the draft tensors and the PLE table.
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + "block_count" and not keep_geometry:
            val = trunk
        elif key == p + "nextn_predict_layers" and not keep_geometry:
            continue
        elif not keep_geometry and key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    # Header + KV section via the writer, then the tensor-info table and the payloads streamed by hand.
    w.fout = open(out_path, "wb", buffering=CHUNK_BYTES)
    w.fout.write(struct.pack("<4sIQQ", b"GGUF", 3, len(plan), len(w.kv_data)))
    w.state = "header"
    w.write_kv_data_to_file()
    ti = bytearray()
    rel = 0
    for name, dims, dtype, _off, nbytes in plan:
        ti += w._pack_val(name, gguf.GGUFValueType.STRING, add_vtype=False)
        ti += struct.pack("<I", len(dims))
        for d in dims:
            ti += struct.pack("<Q", d)
        ti += struct.pack("<I", dtype)
        ti += struct.pack("<Q", rel)
        rel = pad_to(rel + nbytes, align)
    w.fout.write(ti)
    pad = pad_to(w.fout.tell(), align) - w.fout.tell()
    if pad:
        w.fout.write(bytes(pad))
    r.close() if hasattr(r, "close") else None
    del r

    written = 0
    with open(src, "rb", buffering=CHUNK_BYTES) as fin:
        for name, _dims, _dtype, src_off, nbytes in plan:
            fin.seek(src_off)
            rem = nbytes
            while rem > 0:
                chunk = fin.read(min(rem, CHUNK_BYTES))
                if not chunk:
                    raise IOError("unexpected EOF at offset %d" % src_off)
                w.fout.write(chunk)
                rem -= len(chunk)
            tpad = pad_to(nbytes, align) - nbytes
            if tpad:
                w.fout.write(bytes(tpad))
            written += 1
    w.close()
    if kept_iq1s:
        print("note: %d routed-expert tensors are IQ1_S; use --iq1s-as-iq1m for engines without IQ1_S." % kept_iq1s)
    print("wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits, streamed"
          % (out_path, written, trunk, n_mtp, sum(len(v) for v in splits.values())))
    return 0


IQ1_S_BYTES, IQ1_M_BYTES = 50, 56            # bytes per 256-value block (ggml's block_iq1_s / block_iq1_m)
ROUTED_EXPERTS = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")


def iq1s_to_iq1m(blocks: np.ndarray) -> np.ndarray:
    """IQ1_S blocks (any uint8 array of whole 50-byte blocks) -> the IQ1_M blocks (n, 56) with the same values.

    block_iq1_s: d (fp16) | qs[32] | qh[8] (uint16 per 32 values: index high bits 3 x 4, scale bits 12-14, delta sign 15).
    block_iq1_m: qs[32] | qh[16] (a byte per 16 values: index high bits 0-2 / 4-6, delta signs 3 / 7) | scales[4] (uint16:
    two 3-bit scales per 32 values in bits 0-11, nibble k of d in bits 12-15 of word k).  qs is the same; each IQ1_S
    scale and delta sign is repeated for the two halves / four eighths of its 32 values."""
    src = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, IQ1_S_BYTES)
    n = src.shape[0]
    d = np.ascontiguousarray(src[:, 0:2]).view("<u2").reshape(n)
    qh = np.ascontiguousarray(src[:, 34:50]).view("<u2").reshape(n, 8)
    hi = [((qh >> (3 * l)) & 7).astype(np.uint8) for l in range(4)]
    sign = ((qh >> 15) & 1).astype(np.uint8)
    scale = (qh >> 12) & 7
    out = np.empty((n, IQ1_M_BYTES), dtype=np.uint8)
    out[:, 0:32] = src[:, 2:34]
    qhm = out[:, 32:48].reshape(n, 8, 2)
    qhm[:, :, 0] = hi[0] | (sign << 3) | (hi[1] << 4) | (sign << 7)
    qhm[:, :, 1] = hi[2] | (sign << 3) | (hi[3] << 4) | (sign << 7)
    sc = np.empty((n, 4), dtype="<u2")
    for k in range(4):
        a, b = scale[:, 2 * k], scale[:, 2 * k + 1]
        sc[:, k] = a | (a << 3) | (b << 6) | (b << 9) | (((d >> (4 * k)) & 0xF) << 12)
    out[:, 48:56] = sc.view(np.uint8).reshape(n, 8)
    return out


def iq1s_tensor_to_iq1m(data: np.ndarray, chunk_blocks: int = 1 << 16) -> np.ndarray:
    """A reader tensor's IQ1_S bytes (last axis: whole rows of blocks) -> the IQ1_M bytes, same leading axes."""
    if data.shape[-1] % IQ1_S_BYTES:
        raise ValueError("an IQ1_S row of %d bytes is not whole blocks" % data.shape[-1])
    flat = data.reshape(-1, IQ1_S_BYTES)
    out = np.empty((flat.shape[0], IQ1_M_BYTES), dtype=np.uint8)
    for i in range(0, flat.shape[0], chunk_blocks):
        out[i:i + chunk_blocks] = iq1s_to_iq1m(flat[i:i + chunk_blocks])
    return out.reshape(*data.shape[:-1], data.shape[-1] // IQ1_S_BYTES * IQ1_M_BYTES)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iq1s-as-iq1m", action="store_true",
                    help="write IQ1_S routed-expert tensors as IQ1_M with the same values (for engine builds without IQ1_S expert kernels)")
    ap.add_argument("--keep-q4-lite-geometry", action="store_true",
                    help="keep the original block counts and per-layer arrays for Hakua q4_lite")
    ap.add_argument("--mmap", action="store_true",
                    help="the legacy whole-file memory-map path (the default streams in chunks)")
    a = ap.parse_args()
    src = Path(a.gguf)
    if Path(a.out).resolve() == src.resolve() or (Path(a.out).exists() and src.samefile(a.out)):
        ap.error("the output must be a different file from the input")
    if not a.mmap and not a.iq1s_as_iq1m:
        return split_streaming(src, Path(a.out), keep_geometry=a.keep_q4_lite_geometry)
    r = gguf.GGUFReader(str(src))
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    if n_mtp <= 0:
        print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)
    splits = merged_splits(meta)
    drop_prefix = "blk.%d." % trunk

    w = gguf.GGUFWriter(a.out, arch="qwen4exp")
    w.data_alignment = r.alignment
    written = transcoded = kept_iq1s = 0
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + "block_count" and not a.keep_q4_lite_geometry:
            val = trunk
        elif key == p + "nextn_predict_layers" and not a.keep_q4_lite_geometry:
            continue
        elif not a.keep_q4_lite_geometry and key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    for t in r.tensors:
        if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
            continue
        data = t.data
        if t.name in splits:
            rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            if rows <= 0:
                print("%s: no output rows" % t.name)
                return 1
            row_bytes = data.nbytes // rows
            flat = data.reshape(-1).view(np.uint8)
            for name, r0, r1 in splits[t.name]:
                part = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                w.add_tensor(name, part, raw_dtype=t.tensor_type)
                written += 1
        elif t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and ROUTED_EXPERTS.match(t.name) and a.iq1s_as_iq1m:
            w.add_tensor(t.name, iq1s_tensor_to_iq1m(data), raw_dtype=gguf.GGMLQuantizationType.IQ1_M)
            written += 1
            transcoded += 1
            print("%s: IQ1_S -> IQ1_M (the same values; %d -> %d bytes)"
                  % (t.name, data.nbytes, data.nbytes // IQ1_S_BYTES * IQ1_M_BYTES), flush=True)
        else:
            if t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and ROUTED_EXPERTS.match(t.name):
                kept_iq1s += 1
            elif t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and a.iq1s_as_iq1m:
                print("%s: IQ1_S, copied unchanged (not a routed-expert tensor)" % t.name)
            w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
            written += 1
        if written % 64 == 0:
            print("%d tensors" % written, flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits%s"
          % (a.out, written, trunk, n_mtp, sum(len(v) for v in splits.values()),
             ", %d IQ1_S -> IQ1_M" % transcoded if a.iq1s_as_iq1m else ""))
    if kept_iq1s:
        print("note: %d routed-expert tensors are IQ1_S; an engine build without IQ1_S expert kernels refuses them at start. "
              "--iq1s-as-iq1m writes them as IQ1_M with the same values." % kept_iq1s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
