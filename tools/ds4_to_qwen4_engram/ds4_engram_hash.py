"""Exact DS41214 (DeepSeek-V4.1-Flash-1214) Engram hash, Q8_0 on-demand reader, and Dual-Tokenizer Aligner.

Matches C++ implementation in Strata:
  - engine/dsv41/src/ds4_model.cu (lines 463-475, 7838-7875)
  - control/tools/dsv41/pack_gguf.py (write_engram DSE1 layout)
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Sequence

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

DEFAULT_DS4_PACK = Path(r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\hakua-ds4")
DEFAULT_DS4_SHARD3 = Path(
    r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs"
    r"\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"
)
DEFAULT_QWEN4_PACK = Path(r"H:\Strata\models\pack-trunk40")

# Exact byte offsets and shapes from hakua-ds4/tensors.txt (file 2, Q8_0: 8 blocks x 34 bytes = 272 bytes/row)
DS4_ENGRAM_LAYERS = (1, 14)
DS4_ENGRAM_LAYOUT = {
    1:  {"offset": 192,             "rows": 384_006_168, "dim": 256, "row_bytes": 272},
    14: {"offset": 104_449_677_888, "rows": 384_016_682, "dim": 256, "row_bytes": 272},
}


def _c_i64(x: int) -> int:
    """Wrap integer to signed 64-bit two's complement (C++ int64_t)."""
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _c_mod_i64(a: int, b: int) -> int:
    """C++ signed int64_t remainder (truncation toward zero)."""
    rem = abs(a) % abs(b)
    return -rem if a < 0 else rem


@dataclass
class Ds4EngramSpec:
    vocab: int
    nl: int
    ngram: int
    heads: int
    hd: int
    pad: int
    token_map: np.ndarray    # int32 [vocab]
    multipliers: np.ndarray  # int64 [nl, ngram]
    primes: np.ndarray       # int64 [nl, cols]
    offsets: np.ndarray      # int64 [nl, cols]

    @property
    def cols(self) -> int:
        return (self.ngram - 1) * self.heads

    @property
    def concat_dim(self) -> int:
        return self.cols * self.hd

    @classmethod
    def from_engram_bin(cls, path: str | Path = DEFAULT_DS4_PACK / "engram.bin") -> "Ds4EngramSpec":
        p = Path(path)
        with p.open("rb") as f:
            magic, vocab, nl, ngram, heads, hd, pad = struct.unpack("<4s6i", f.read(28))
            if magic != b"DSE1":
                raise ValueError(f"{p}: expected DSE1 magic, got {magic!r}")
            cols = (ngram - 1) * heads
            token_map = np.frombuffer(f.read(vocab * 4), dtype="<i4").copy()
            mult = np.frombuffer(f.read(nl * ngram * 8), dtype="<i8").reshape(nl, ngram).copy()
            primes = np.frombuffer(f.read(nl * cols * 8), dtype="<i8").reshape(nl, cols).copy()
            offs = np.frombuffer(f.read(nl * cols * 8), dtype="<i8").reshape(nl, cols).copy()
        return cls(vocab, nl, ngram, heads, hd, pad, token_map, mult, primes, offs)

    def compress_tokens(self, raw_token_ids: Sequence[int]) -> np.ndarray:
        """Map raw DS4 token IDs through engram_token_map -> ctoks."""
        out = np.empty(len(raw_token_ids), dtype=np.int32)
        for i, tid in enumerate(raw_token_ids):
            if tid < 0:
                out[i] = -1
            elif tid < self.vocab:
                out[i] = int(self.token_map[tid])
            else:
                out[i] = self.pad
        return out

    def hash_rows(self, ctoks: Sequence[int], layer_idx: int) -> np.ndarray:
        """Compute exact row IDs [T, cols] matching ds4_model.cu:7844-7856."""
        t_len = len(ctoks)
        cols = self.cols
        mult = [int(x) for x in self.multipliers[layer_idx]]
        primes = [int(x) for x in self.primes[layer_idx]]
        offs = [int(x) for x in self.offsets[layer_idx]]
        out = np.empty((t_len, cols), dtype=np.int64)

        for p in range(t_len):
            if ctoks[p] < 0:
                out[p, :] = -1
                continue
            prod = [0] * self.ngram
            blocked = False
            for s in range(self.ngram):
                blocked = blocked or (p < s) or (ctoks[p - s] < 0)
                tk = self.pad if blocked else int(ctoks[p - s])
                prod[s] = _c_i64(tk * mult[s])
            rolling = prod[0]
            for n in range(1, self.ngram):
                rolling = _c_i64(rolling ^ prod[n])
                for h in range(self.heads):
                    c = (n - 1) * self.heads + h
                    row_id = _c_mod_i64(rolling, primes[c]) + offs[c]
                    out[p, c] = row_id
        return out


class Ds4Q8EngramReader:
    """On-demand Q8_0 row reader for DS41214 shard 00003-of-00007.gguf with bounded LRU row cache."""

    def __init__(self, shard3_path: str | Path = DEFAULT_DS4_SHARD3, cache_rows: int = 65536):
        self.path = Path(shard3_path)
        self.fp = self.path.open("rb")
        self.cache_cap = cache_rows
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def close(self) -> None:
        self.fp.close()

    def __enter__(self) -> "Ds4Q8EngramReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_q8_row(self, layer_id: int, row_id: int) -> np.ndarray:
        if row_id < 0:
            return np.zeros(256, dtype=np.float32)
        key = (layer_id, row_id)
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return cached

        meta = DS4_ENGRAM_LAYOUT[layer_id]
        if row_id >= meta["rows"]:
            raise IndexError(f"layer {layer_id}: row_id {row_id} >= {meta['rows']}")
        self.misses += 1
        self.fp.seek(meta["offset"] + row_id * meta["row_bytes"])
        buf = self.fp.read(meta["row_bytes"])
        if len(buf) != meta["row_bytes"]:
            raise IOError(f"Short read at layer {layer_id} row {row_id}: {len(buf)} bytes")
        blocks = np.frombuffer(buf, dtype=np.uint8).reshape(8, 34)
        scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # [8, 1]
        quants = blocks[:, 2:].view(np.int8).astype(np.float32)            # [8, 32]
        vec = (quants * scales).reshape(256)

        if self.cache_cap > 0:
            self._cache[key] = vec
            if len(self._cache) > self.cache_cap:
                self._cache.popitem(last=False)
        return vec

    def gather_layer_embeddings(self, layer_id: int, row_ids: np.ndarray) -> np.ndarray:
        """Gather [T, cols] row IDs into concatenated [T, cols * 256] float32 embeddings."""
        t_len, cols = row_ids.shape
        out = np.empty((t_len, cols, 256), dtype=np.float32)
        for t in range(t_len):
            for c in range(cols):
                out[t, c] = self._read_q8_row(layer_id, int(row_ids[t, c]))
        return out.reshape(t_len, cols * 256)


def load_pack_bpe_tokenizer(tok_dir: str | Path) -> Tokenizer:
    """Build a fast HuggingFace ByteLevel BPE Tokenizer from Strata pack vocab.json + merges.txt."""
    d = Path(tok_dir)
    vocab_path = str(d / "vocab.json")
    merges_path = str(d / "merges.txt")
    tok = Tokenizer(BPE.from_file(vocab_path, merges_path))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    return tok


class DualTokenizerAligner:
    """Align Qwen4 token positions to DS41214 token positions via character end offsets."""

    def __init__(
        self,
        ds4_tok_dir: str | Path = DEFAULT_DS4_PACK / "tokenizer",
        qwen4_tok_dir: str | Path = DEFAULT_QWEN4_PACK / "tokenizer",
    ):
        self.ds4_tok = load_pack_bpe_tokenizer(ds4_tok_dir)
        self.qwen4_tok = load_pack_bpe_tokenizer(qwen4_tok_dir)

    def encode_and_align(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """Return (qwen4_ids, ds4_ids, aligned_ds4_pos_for_each_qwen4_tok)."""
        q_enc = self.qwen4_tok.encode(text)
        d_enc = self.ds4_tok.encode(text)
        q_offsets = q_enc.offsets
        d_offsets = d_enc.offsets

        aligned: list[int] = []
        d_ptr = 0
        n_d = len(d_offsets)
        for _, q_end in q_offsets:
            while d_ptr + 1 < n_d and d_offsets[d_ptr + 1][1] <= q_end:
                d_ptr += 1
            aligned.append(d_ptr if n_d > 0 else -1)
        return list(q_enc.ids), list(d_enc.ids), aligned
