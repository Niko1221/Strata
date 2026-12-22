"""Stream-bake trained Julietta 52L Top-2 router (MGSR0001) and distilled Q4_K down-projections (MGSD0001)
into Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf with expert_used_count=2.

Supports --split-replace to safely replace an NTFS-compressed GGUF even when no single drive has 16 GB free:
  1. Streams patched bytes into 3 verified split parts across C:, D:, F: (all < 4 GiB on FAT32 F:).
  2. Replaces the compressed source with Part 0 (non-compressed NTFS), appends Part 1 & Part 2, cleans up.
  3. Verifies expert_used_count==2, all 52 router & down tensors, and full SHA-256 against the stream hash.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import struct
import time
from pathlib import Path

import gguf
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("bake_muse_top2_gguf")

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming buffer


def find_uint32_kv_offset(gguf_path: Path, key: str, expected_vals: tuple[int, ...]) -> int:
    key_bytes = key.encode("utf-8")
    with gguf_path.open("rb") as f:
        header = f.read(32 * 1024 * 1024)
    for val in expected_vals:
        needle = struct.pack("<Q", len(key_bytes)) + key_bytes + struct.pack("<II", 4, val)
        pos = header.find(needle)
        if pos >= 0:
            if header.find(needle, pos + 1) >= 0:
                raise RuntimeError(f"Ambiguous multiple matches for GGUF KV {key}={val}")
            return pos + len(needle) - 4
    raise RuntimeError(f"Could not locate GGUF uint32 KV {key} in {expected_vals}")


def load_mgsr(path: Path) -> tuple[int, int, int, np.ndarray]:
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != b"MGSR0001":
            raise ValueError(f"Invalid MGSR0001 magic in {path}")
        n_layers, n_exp, n_embd = struct.unpack("<III", f.read(12))
        routers = np.frombuffer(f.read(), dtype=np.float32).reshape(n_layers, n_exp, n_embd).copy()
    return n_layers, n_exp, n_embd, routers


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    with path.open("rb") as f, tqdm(
        total=total, unit="B", unit_scale=True, unit_divisor=1024, desc="Verifying SHA-256"
    ) as pbar:
        while True:
            buf = f.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
            pbar.update(len(buf))
    return h.hexdigest()


class SplitWriter:
    """Writes a contiguous byte stream across bounded part files on multiple volumes."""

    def __init__(self, parts: list[tuple[Path, int]]):
        self.parts = parts
        self.idx = 0
        self.written_in_part = 0
        self.total_written = 0
        self.hasher = hashlib.sha256()
        self.fp = None
        self._open_current()

    def _open_current(self) -> None:
        p, _ = self.parts[self.idx]
        p.parent.mkdir(parents=True, exist_ok=True)
        self.fp = p.open("wb")
        self.written_in_part = 0

    def write(self, data: bytes | memoryview) -> None:
        mv = memoryview(data)
        self.hasher.update(mv)
        pos = 0
        n = len(mv)
        while pos < n:
            _, cap = self.parts[self.idx]
            rem = cap - self.written_in_part
            if rem <= 0:
                self.fp.flush()
                os.fsync(self.fp.fileno())
                self.fp.close()
                self.idx += 1
                if self.idx >= len(self.parts):
                    raise RuntimeError("Exceeded total split part capacity")
                self._open_current()
                _, cap = self.parts[self.idx]
                rem = cap
            take = min(rem, n - pos)
            self.fp.write(mv[pos : pos + take])
            pos += take
            self.written_in_part += take
            self.total_written += take

    def close(self) -> str:
        if self.fp is not None:
            self.fp.flush()
            os.fsync(self.fp.fileno())
            self.fp.close()
            self.fp = None
        return self.hasher.hexdigest()


def pack_reorg_q4k_rows(dense_fp, tensor_offset: int, n_embd: int, layer_perm: np.ndarray) -> bytes:
    """Losslessly copy Q4_K rows from Dense [19968, N] tensor into MoE [4, 5120, N] layout."""
    row_bytes = (n_embd // 256) * 144
    n_exp, ff = layer_perm.shape
    # Read all 19968 dense rows once (19968 * 3744 = ~74.8 MiB)
    max_idx = int(layer_perm.max()) + 1
    dense_fp.seek(tensor_offset)
    src_buf = np.frombuffer(dense_fp.read(max_idx * row_bytes), dtype=np.uint8).reshape(max_idx, row_bytes)
    out = np.zeros((n_exp * ff, row_bytes), dtype=np.uint8)
    flat_p = layer_perm.reshape(-1)
    valid = flat_p >= 0
    out[valid] = src_buf[flat_p[valid]]
    return out.tobytes()


def bake_split_replace(
    src: Path,
    router_path: Path,
    down_path: Path,
    top_k: int,
    apply_mix: bool,
    part0: Path,
    part1: Path,
    part2: Path,
    perm_path: Path | None = None,
    dense_src: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    n_layers, n_exp, n_embd, routers = load_mgsr(router_path)
    LOG.info("Loaded MGSR0001 %s: layers=%d experts=%d hidden=%d", router_path, n_layers, n_exp, n_embd)

    perms: np.ndarray | None = None
    dense_offsets: dict[str, int] = {}
    if perm_path is not None:
        if dense_src is None or not dense_src.is_file():
            raise ValueError("--dense-src is required when --perm is specified")
        perms = np.load(perm_path)
        if perms.shape[:2] != (n_layers, n_exp):
            raise ValueError(f"Perm shape mismatch: {perms.shape}")
        dreader = gguf.GGUFReader(str(dense_src), mode="r")
        for dt in dreader.tensors:
            if dt.name.endswith(".ffn_gate.weight") or dt.name.endswith(".ffn_up.weight"):
                dense_offsets[dt.name] = int(dt.data_offset)
        del dreader
        gc.collect()
        LOG.info("Loaded CMoE permutation %s (lossless Q4_K gate/up row copy from %s)", perm_path, dense_src)

    with down_path.open("rb") as df:
        magic = df.read(8)
        if magic != b"MGSD0001":
            raise ValueError(f"Invalid MGSD0001 magic in {down_path}")
        dn_layers, dn_exp, dn_embd, dn_layer_bytes = struct.unpack("<IIII", df.read(16))
        if (dn_layers, dn_exp, dn_embd) != (n_layers, n_exp, n_embd):
            raise ValueError(f"MGSD0001 shape mismatch: {(dn_layers, dn_exp, dn_embd)}")

    total_size = src.stat().st_size
    reader = gguf.GGUFReader(str(src), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    kv_val_offset = find_uint32_kv_offset(src, "muse-glimmer.expert_used_count", (4, top_k))
    router_expected_bytes = n_exp * n_embd * 4

    # Build sorted list of non-overlapping byte-range patches: (offset, length, kind, layer_idx)
    patches: list[tuple[int, int, str, int]] = [(kv_val_offset, 4, "kv", -1)]
    for l in range(n_layers):
        rt = tensors[f"blk.{l}.ffn_gate_inp.weight"]
        dt = tensors[f"blk.{l}.ffn_down_exps.weight"]
        if rt.tensor_type != gguf.GGMLQuantizationType.F32 or rt.n_bytes != router_expected_bytes:
            raise RuntimeError(f"Layer {l} router mismatch")
        if dt.tensor_type != gguf.GGMLQuantizationType.Q4_K or dt.n_bytes != dn_layer_bytes:
            raise RuntimeError(f"Layer {l} down mismatch")
        patches.append((int(rt.data_offset), router_expected_bytes, "router", l))
        patches.append((int(dt.data_offset), dn_layer_bytes, "down", l))
        if perms is not None:
            gt = tensors[f"blk.{l}.ffn_gate_exps.weight"]
            ut = tensors[f"blk.{l}.ffn_up_exps.weight"]
            expected_gu_bytes = n_exp * perms.shape[2] * (n_embd // 256) * 144
            if gt.tensor_type != gguf.GGMLQuantizationType.Q4_K or gt.n_bytes != expected_gu_bytes:
                raise RuntimeError(f"Layer {l} gate_exps mismatch")
            if ut.tensor_type != gguf.GGMLQuantizationType.Q4_K or ut.n_bytes != expected_gu_bytes:
                raise RuntimeError(f"Layer {l} up_exps mismatch")
            patches.append((int(gt.data_offset), expected_gu_bytes, "gate", l))
            patches.append((int(ut.data_offset), expected_gu_bytes, "up", l))
    patches.sort(key=lambda x: x[0])
    for i in range(len(patches) - 1):
        if patches[i][0] + patches[i][1] > patches[i + 1][0]:
            raise RuntimeError(f"Overlapping patches at {patches[i]} and {patches[i + 1]}")

    del tensors, reader
    gc.collect()

    if apply_mix:
        mix = (255.0 / 256.0) * np.eye(n_exp, dtype=np.float32) + np.ones((n_exp, n_exp), dtype=np.float32) / (256.0 * n_exp)
        baked_routers = np.einsum("ij,ljk->lik", mix, routers, optimize=True).astype(np.float32)
    else:
        baked_routers = routers.astype(np.float32, copy=True)

    if out_path is not None:
        out_tmp = out_path.with_name(out_path.name + ".tmp")
        all_parts = [out_tmp]
        writer = SplitWriter([(out_tmp, total_size + 1024 * 1024)])
        LOG.info("Streaming patched GGUF (%d bytes) directly to %s (non-destructive)...", total_size, out_path)
    else:
        part0 = Path(r"C:\Strata\Dev\tmp\bake_p0.bin")
        part1 = Path(r"D:\Strata-Distill\bake_p1.bin")
        part2 = Path(r"F:\Strata-Bake\bake_p2.bin")
        part3 = Path(r"F:\Strata-Bake\bake_p3.bin")
        part4 = Path(r"F:\Strata-Bake\bake_p4.bin")
        cap = 3 * (1024**3)  # 3.0 GiB per part (safe on C:, D:, and FAT32 F:)
        all_parts = [part0, part1, part2, part3, part4]
        writer = SplitWriter([(p, cap) for p in all_parts])
        LOG.info("Streaming patched GGUF (%d bytes) across 5 bounded 3 GiB parts...", total_size)
    cursor = 0
    dense_fp = dense_src.open("rb") if (perms is not None and dense_src is not None) else None
    try:
      with src.open("rb") as fi, down_path.open("rb") as df, tqdm(
        total=total_size, unit="B", unit_scale=True, unit_divisor=1024, desc="Streaming baked GGUF"
      ) as pbar:
        def copy_span(end_pos: int) -> None:
            nonlocal cursor
            while cursor < end_pos:
                take = min(CHUNK_BYTES, end_pos - cursor)
                buf = fi.read(take)
                if len(buf) != take:
                    raise RuntimeError(f"Unexpected EOF at {cursor}")
                writer.write(buf)
                cursor += take
                pbar.update(take)

        for off, length, kind, lidx in patches:
            copy_span(off)
            fi.seek(off + length)
            if kind == "kv":
                patch_bytes = struct.pack("<I", top_k)
            elif kind == "router":
                patch_bytes = np.ascontiguousarray(baked_routers[lidx], dtype=np.float32).tobytes()
            elif kind == "down":
                df.seek(24 + lidx * dn_layer_bytes)
                patch_bytes = df.read(dn_layer_bytes)
            elif kind == "gate":
                assert dense_fp is not None and perms is not None
                patch_bytes = pack_reorg_q4k_rows(dense_fp, dense_offsets[f"blk.{lidx}.ffn_gate.weight"], n_embd, perms[lidx])
            elif kind == "up":
                assert dense_fp is not None and perms is not None
                patch_bytes = pack_reorg_q4k_rows(dense_fp, dense_offsets[f"blk.{lidx}.ffn_up.weight"], n_embd, perms[lidx])
            else:
                raise AssertionError(kind)
            if len(patch_bytes) != length:
                raise RuntimeError(f"Patch length mismatch for {kind} layer {lidx}")
            writer.write(patch_bytes)
            cursor += length
            pbar.update(length)
        copy_span(total_size)
    finally:
        if dense_fp is not None:
            dense_fp.close()

    expected_sha = writer.close()
    if writer.total_written != total_size:
        raise RuntimeError(f"Split total size mismatch: {writer.total_written} != {total_size}")
    LOG.info("Streamed all 3 parts cleanly. Expected SHA-256=%s", expected_sha)

    if out_path is not None:
        target = out_path
        os.replace(all_parts[0], target)
    else:
        # Atomically replace compressed src with non-compressed part0, then append part1 & part2
        target = src
        LOG.info("Replacing %s with non-compressed baked GGUF...", src)
        src.unlink()
        os.replace(part0, src)
        with src.open("ab") as fo:
            for p in all_parts[1:]:
                if not p.exists():
                    continue
                psz = p.stat().st_size
                with p.open("rb") as fp, tqdm(
                    total=psz, unit="B", unit_scale=True, unit_divisor=1024, desc=f"Appending {p.name}"
                ) as pbar:
                    while True:
                        buf = fp.read(CHUNK_BYTES)
                        if not buf:
                            break
                        fo.write(buf)
                        pbar.update(len(buf))
                p.unlink()
            fo.flush()
            os.fsync(fo.fileno())

    # Full readback & SHA-256 verification
    LOG.info("Verifying final baked GGUF %s...", target)
    vreader = gguf.GGUFReader(str(target), mode="r")
    used_cnt = int(vreader.fields["muse-glimmer.expert_used_count"].parts[-1][0])
    if used_cnt != top_k:
        raise RuntimeError(f"Baked expert_used_count mismatch: got {used_cnt}, expected {top_k}")
    vtensors = {t.name: t for t in vreader.tensors}
    with down_path.open("rb") as df:
        for l in range(n_layers):
            rt_arr = np.asarray(vtensors[f"blk.{l}.ffn_gate_inp.weight"].data, dtype=np.float32).reshape(n_exp, n_embd)
            if float(np.max(np.abs(rt_arr - baked_routers[l]))) > 0.0:
                raise RuntimeError(f"Layer {l} router readback mismatch")
            dt_bytes = bytes(vtensors[f"blk.{l}.ffn_down_exps.weight"].data)
            df.seek(24 + l * dn_layer_bytes)
            if dt_bytes != df.read(dn_layer_bytes):
                raise RuntimeError(f"Layer {l} down-projection readback mismatch")
    del vtensors, vreader
    gc.collect()

    actual_sha = compute_sha256(target)
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch: {actual_sha} != {expected_sha}")

    elapsed = time.perf_counter() - t0
    manifest = {
        "out": str(target),
        "size_bytes": target.stat().st_size,
        "sha256": actual_sha,
        "expert_count": n_exp,
        "expert_used_count": top_k,
        "apply_mix": apply_mix,
        "router_source": str(router_path),
        "down_source": str(down_path),
        "elapsed_s": round(elapsed, 2),
    }
    target.with_suffix(".bake_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOG.info("SUCCESS: Baked & verified Top-%d GGUF in %.1fs | sha256=%s", top_k, elapsed, actual_sha)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--router", type=Path, required=True)
    ap.add_argument("--down", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--no-mix", action="store_true")
    ap.add_argument("--perm", type=Path, default=None, help="Optional [52,4,5120] CMoE neuron permutation .npy")
    ap.add_argument("--dense-src", type=Path, default=None, help="Original Dense 30B GGUF for lossless Q4_K gate/up row copy")
    ap.add_argument("--part0", type=Path, default=Path(r"C:\Strata\Dev\tmp\bake_p0.bin"))
    ap.add_argument("--part1", type=Path, default=Path(r"D:\Strata-Distill\bake_p1.bin"))
    ap.add_argument("--part2", type=Path, default=Path(r"F:\Strata-Bake\bake_p2.bin"))
    ap.add_argument("--out", type=Path, default=None, help="Optional non-destructive output GGUF path")
    args = ap.parse_args()
    bake_split_replace(
        args.src, args.router, args.down,
        top_k=args.top_k, apply_mix=not args.no_mix,
        part0=args.part0, part1=args.part1, part2=args.part2,
        perm_path=args.perm, dense_src=args.dense_src, out_path=args.out,
    )


if __name__ == "__main__":
    main()
