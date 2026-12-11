#!/usr/bin/env python3
"""Extract the 8-bit int8row PLE/Engram table from a FITQ 1.0 file into a bit-exact Q8_0 GGUF for Strata."""
import argparse
import json
import os
import pathlib
import struct
import sys
import time
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_STRING = 8
GGML_TYPE_Q8_0 = 8
ALIGN = 32


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq", required=True, help="Input .fitq checkpoint file")
    ap.add_argument("--out", required=True, help="Output Q8_0 PLE .gguf path")
    ap.add_argument("--chunk-rows", type=int, default=65536, help="Rows per vectorized chunk")
    args = ap.parse_args()

    t0 = time.time()
    in_path = pathlib.Path(args.fitq)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with open(in_path, "rb") as fin:
        magic, ver, hlen, flags = struct.unpack("<4sIII", fin.read(16))
        if magic != b"FITQ" or ver != 1:
            sys.exit(f"Not a FITQ file: magic={magic!r}")
        header = json.loads(fin.read(hlen))
        data_base = (16 + hlen + 63) & ~63

        shards = []
        for k, v in header["tensors"].items():
            if "ngram_embedding.shard_" in k and k.endswith(".weight"):
                idx = int(k.rsplit("shard_", 1)[1].split(".")[0])
                shards.append((idx, k, v))
        shards.sort(key=lambda x: x[0])
        if not shards:
            sys.exit("No ngram_embedding.shard_*.weight tensors found in FITQ file")

        dim = int(shards[0][2]["shape"][1])
        if dim % 32 != 0:
            sys.exit(f"PLE dim {dim} not divisible by 32")
        n_blocks = dim // 32
        row_bytes = n_blocks * 34
        total_rows = 0
        for idx, k, v in shards:
            if v.get("kind") != "int8row":
                sys.exit(f"Expected int8row for {k}, got {v.get('kind')}")
            if int(v["shape"][1]) != dim:
                sys.exit(f"Mismatched dim in {k}: {v['shape']}")
            total_rows += int(v["shape"][0])

        print(f"FITQ PLE: {len(shards)} shards, {total_rows:,} rows x {dim} -> Q8_0 ({row_bytes} B/row, {total_rows * row_bytes / (1024**3):.2f} GiB)", flush=True)

        # Build GGUF v3 header (single tensor per_layer_token_embd.weight, general.architecture = strata-ple)
        hdr = bytearray()
        hdr += GGUF_MAGIC
        hdr += struct.pack("<IQQ", GGUF_VERSION, 1, 1)
        # KV 0: general.architecture = "strata-ple"
        hdr += gguf_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + gguf_str("strata-ple")
        # Tensor 0: per_layer_token_embd.weight, dims=[dim, total_rows], type=Q8_0, offset=0
        hdr += gguf_str("per_layer_token_embd.weight")
        hdr += struct.pack("<IQQIQ", 2, dim, total_rows, GGML_TYPE_Q8_0, 0)
        pad = (ALIGN - (len(hdr) % ALIGN)) % ALIGN
        hdr += b"\x00" * pad

        out_buf = np.empty((args.chunk_rows, n_blocks, 34), dtype=np.uint8)
        rows_done = 0

        with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as fout:
            fout.write(hdr)
            for s_i, (idx, k, v) in enumerate(shards):
                n_rows = int(v["shape"][0])
                sc_off, sc_len = v["parts"]["scale"]
                u8_off, u8_len = v["parts"]["u8"]
                assert sc_len == n_rows * 2, f"{k} scale len mismatch"
                assert u8_len == n_rows * dim, f"{k} u8 len mismatch"

                # Read shard scales + u8 in chunks
                pos = 0
                while pos < n_rows:
                    m = min(args.chunk_rows, n_rows - pos)
                    fin.seek(data_base + sc_off + pos * 2)
                    sc_raw = np.frombuffer(fin.read(m * 2), dtype=np.uint8).reshape(m, 1, 2)
                    fin.seek(data_base + u8_off + pos * dim)
                    u8_raw = np.frombuffer(fin.read(m * dim), dtype=np.uint8).reshape(m, n_blocks, 32)

                    view = out_buf[:m]
                    view[:, :, :2] = sc_raw
                    np.bitwise_xor(u8_raw, 0x80, out=view[:, :, 2:])
                    fout.write(memoryview(view))
                    pos += m
                    rows_done += m

                if (s_i + 1) % 32 == 0 or (s_i + 1) == len(shards):
                    dt = time.time() - t0
                    gb = (rows_done * row_bytes) / (1024**3)
                    print(f"  shard {s_i + 1}/{len(shards)} ({rows_done:,}/{total_rows:,} rows, {gb:.2f} GiB, {gb / max(dt, 1e-6):.2f} GiB/s)", flush=True)

            fout.flush()

        expected_size = len(hdr) + total_rows * row_bytes
        actual_size = os.path.getsize(tmp_path)
        assert actual_size == expected_size, f"Size mismatch: {actual_size} != {expected_size}"
        os.replace(tmp_path, out_path)
        print(f"DONE: {out_path} ({actual_size:,} bytes, {actual_size / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
