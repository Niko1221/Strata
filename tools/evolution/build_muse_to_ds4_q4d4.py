"""Build Q4D4 v2 binary alignment map from Muse-Glimmer 1.5 30B (262,144 vocab) -> DeepSeek-V4.1-Flash-1214 (DSE1 ctok).

Output binary is directly consumable by the hardened pure-C11 `d4q4_qwen4_ngram.h` (`d4q4_map_load` + `d4q4_stream_push`)
inside `engine/src/muse_glimmer/muse_dsv41_mhc_q8.cuh` with O(1) fast-path + exact boundary re-segmentation.
"""
from __future__ import annotations

import argparse
import logging
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ds4_to_qwen4_engram"))

from ds4_engram_hash import Ds4EngramSpec
from muse_engram_cache import pack_tokenizer
from strata_tokenizer import Tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("build_muse_to_ds4_q4d4")

FLAG_IS_SPECIAL = 1 << 0
FLAG_BOUNDARY_SAFE_LEFT = 1 << 1
FLAG_BOUNDARY_SAFE_RIGHT = 1 << 2
FLAG_RAW_UTF8_FRAGMENT = 1 << 3
FAST_COUNT_FALLBACK = 0xFF


def _is_boundary_delim(b: int) -> bool:
    return b in (0x20, 0x09, 0x0A, 0x0D) or (0x21 <= b <= 0x2F) or (0x3A <= b <= 0x40) or (0x5B <= b <= 0x60) or (0x7B <= b <= 0x7E)


def build_trie(ds_tok: Tokenizer, spec: Ds4EngramSpec) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Build compact sorted-edge byte trie mapping DSV4.1 token UTF-8 bytes -> compressed `ctok` ID."""
    children: list[dict[int, int]] = [{}]
    ctok_at: list[int] = [-1]

    for tid in tqdm(range(len(ds_tok.tokens)), desc="Building DSV4.1 Trie", unit="tok"):
        if ds_tok.token_types and ds_tok.token_types[tid] in (3, 4):
            continue
        try:
            text = ds_tok.decode([tid], errors="strict")
        except Exception:
            continue
        raw = text.encode("utf-8", errors="ignore")
        if not raw or len(raw) > 64:
            continue
        ctok = int(spec.token_map[tid]) if tid < spec.vocab else spec.pad
        node = 0
        for b in raw:
            nxt = children[node].get(b)
            if nxt is None:
                nxt = len(children)
                children[node][b] = nxt
                children.append({})
                ctok_at.append(-1)
            node = nxt
        if ctok_at[node] < 0:
            ctok_at[node] = ctok

    nodes: list[tuple[int, int, int]] = []
    edges: list[tuple[int, int]] = []
    for nid, ch in enumerate(children):
        start = len(edges)
        for b in sorted(ch.keys()):
            edges.append((b, ch[b]))
        nodes.append((start, len(ch), ctok_at[nid]))
    return nodes, edges


def build_q4d4_map(muse_gguf: Path, ds4_pack: Path, out_path: Path) -> None:
    t0 = time.perf_counter()
    muse_tok = Tokenizer.from_gguf(muse_gguf)
    ds_tok = pack_tokenizer(ds4_pack / "tokenizer")
    spec = Ds4EngramSpec.from_engram_bin(ds4_pack / "engram.bin")

    muse_vocab = len(muse_tok.tokens)
    LOG.info("Aligning Muse vocab (%d) -> DSV4.1 vocab (%d, nl=%d, ngram=%d, heads=%d)",
             muse_vocab, spec.vocab, spec.nl, spec.ngram, spec.heads)

    utf8_chunks: list[bytes] = []
    utf8_cursor = 0
    entries = bytearray(muse_vocab * 24)

    fast_hits = 0
    for tid in tqdm(range(muse_vocab), desc="Mapping Muse->DSV4.1", unit="tok"):
        is_special = bool(muse_tok.token_types and muse_tok.token_types[tid] in (3, 4))
        if is_special:
            struct.pack_into("<IHBB4i", entries, tid * 24, 0, 0, FAST_COUNT_FALLBACK, FLAG_IS_SPECIAL, -1, -1, -1, -1)
            continue
        try:
            text = muse_tok.decode([tid], errors="strict")
            raw = text.encode("utf-8")
            is_frag = False
        except Exception:
            raw = b""
            is_frag = True

        if not raw or len(raw) > 65535:
            flags = FLAG_RAW_UTF8_FRAGMENT if is_frag else FLAG_IS_SPECIAL
            struct.pack_into("<IHBB4i", entries, tid * 24, 0, 0, FAST_COUNT_FALLBACK, flags, -1, -1, -1, -1)
            continue

        off = utf8_cursor
        utf8_chunks.append(raw)
        utf8_cursor += len(raw)

        flags = 0
        if _is_boundary_delim(raw[0]):
            flags |= FLAG_BOUNDARY_SAFE_LEFT
        if _is_boundary_delim(raw[-1]):
            flags |= FLAG_BOUNDARY_SAFE_RIGHT

        ds_ids = ds_tok.encode(text, parse_special=False)
        ctoks = [int(spec.token_map[j]) if (0 <= j < spec.vocab) else spec.pad for j in ds_ids]
        if 1 <= len(ctoks) <= 4:
            fc = len(ctoks)
            padded = (ctoks + [-1, -1, -1, -1])[:4]
            fast_hits += 1
        else:
            fc = FAST_COUNT_FALLBACK
            padded = [-1, -1, -1, -1]
        struct.pack_into("<IHBB4i", entries, tid * 24, off, len(raw), fc, flags, padded[0], padded[1], padded[2], padded[3])

    utf8_blob = b"".join(utf8_chunks)
    nodes, edges = build_trie(ds_tok, spec)
    LOG.info("Fast-path mapped: %d/%d (%.1f%%) | utf8_blob=%.2f MB | trie=%d nodes, %d edges",
             fast_hits, muse_vocab, 100.0 * fast_hits / max(muse_vocab, 1),
             len(utf8_blob) / (1024 * 1024), len(nodes), len(edges))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(b"Q4D4")
        f.write(struct.pack("<7Ii", 2, muse_vocab, spec.vocab, spec.nl, spec.ngram, spec.heads, spec.hd, spec.pad))
        f.write(np.ascontiguousarray(spec.multipliers, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(spec.primes, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(spec.offsets, dtype="<i8").tobytes())
        f.write(entries)
        f.write(struct.pack("<I", len(utf8_blob)))
        f.write(utf8_blob)
        f.write(struct.pack("<I", len(nodes)))
        node_buf = bytearray(len(nodes) * 12)
        for i, (es, ec, cid) in enumerate(nodes):
            struct.pack_into("<IHH i", node_buf, i * 12, es, ec, 0, cid)
        f.write(node_buf)
        f.write(struct.pack("<I", len(edges)))
        edge_buf = bytearray(len(edges) * 8)
        for i, (bv, nn) in enumerate(edges):
            struct.pack_into("<B3xI", edge_buf, i * 8, bv, nn)
        f.write(edge_buf)
    os.replace(tmp, out_path)
    LOG.info("Wrote Muse->DSV4.1 Q4D4 v2 map to %s (%.2f MB) in %.1fs",
             out_path, out_path.stat().st_size / (1024 * 1024), time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--muse-gguf", type=Path, default=Path(r"C:\Strata\models\muse-recovery-20261221\Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf"))
    ap.add_argument("--ds4-pack", type=Path, default=Path(r"C:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\hakua-ds4"))
    ap.add_argument("--out", type=Path, default=Path(r"D:\Strata-Distill\muse_to_ds4_q4d4.bin"))
    args = ap.parse_args()
    build_q4d4_map(args.muse_gguf, args.ds4_pack, args.out)


if __name__ == "__main__":
    main()
