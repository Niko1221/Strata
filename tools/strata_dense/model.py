"""Read a single Qwen3 dense GGUF with Strata's own header reader."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from tools.gguf_reader import GGUFFile


# Numeric IDs matter. Other dialects reuse these names with different layouts.
BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2), 142: (128, 34), 143: (128, 28)}


class _Metadata(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise ValueError(f"Duplicate GGUF metadata key {key!r}")
        super().__setitem__(key, value)


class _Header(GGUFFile):
    # The general reader also serves much larger, multi-shard models. Bound
    # allocations here before reading strings/arrays from a dense candidate.
    def _parse(self, fh):
        self.metadata = _Metadata()
        super()._parse(fh)

    def _read(self, fh, n):
        if self._pos + n > 64 << 20:
            raise ValueError("GGUF header exceeds 64 MiB")
        return super()._read(fh, n)

    def _str(self, fh):
        n, = self._unpack(fh, "<Q")
        if n > 1 << 20:
            raise ValueError("Oversized metadata string")
        return self._read(fh, n).decode("utf-8")

    def _count(self, fh, count, min_bytes, what):
        limit = {"tensors": 8192, "metadata entries": 8192, "dimensions": 2}.get(what, 1 << 20)
        if count > limit:
            raise ValueError(f"Too many {what}")
        return super()._count(fh, count, min_bytes, what)


@dataclass(frozen=True)
class Tensor:
    name: str
    kind: int
    columns: int
    rows: int
    offset: int
    nbytes: int


def _identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True)
class Model:
    path: Path
    vocab: int
    dim: int
    layers: int
    ff: int
    heads: int
    kv_heads: int
    head_dim: int
    max_context: int
    rms_eps: float
    rope_base: float
    tensors: tuple[Tensor, ...] = field(repr=False)
    metadata: dict = field(repr=False)
    identity: tuple[int, ...] = field(repr=False)

    def unchanged(self):
        if _identity(self.path) != self.identity:
            raise ValueError("GGUF file changed after inspection")

    def summary(self):
        return {
            "architecture": "qwen3", "vocab": self.vocab, "dim": self.dim, "layers": self.layers,
            "ff": self.ff, "heads": self.heads, "kv_heads": self.kv_heads, "head_dim": self.head_dim,
            "max_context": self.max_context, "tensors": len(self.tensors),
            "tensor_bytes": sum(t.nbytes for t in self.tensors),
            "kv_bytes_per_token": 2 * self.layers * self.kv_heads * self.head_dim * 4,
            "types": sorted({t.kind for t in self.tensors}),
            "tied_output": not any(t.name == "output.weight" for t in self.tensors),
        }


def _positive(n, name: str, limit: int) -> int:
    if type(n) is not int or not 1 <= n <= limit:
        raise ValueError(f"Invalid or missing {name}")
    return n


def _real(n, name: str, limit: float) -> float:
    if type(n) not in (int, float) or not math.isfinite(n) or not 1e-30 <= n <= limit:
        raise ValueError(f"Invalid or missing {name}")
    return float(n)


def inspect(path: str | Path) -> Model:
    """Check geometry, codecs and all spans without mapping any weight data."""
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected one regular GGUF file")
    identity = _identity(path)
    header = _Header(path)
    m = header.metadata
    if m.get("general.architecture") != "qwen3" or m.get("general.type", "model") != "model":
        raise ValueError("Expected a Qwen3 dense GGUF model")
    if m.get("split.count", 1) != 1 or m.get("split.no", 0) != 0:
        raise ValueError("Only an unsplit GGUF is supported")
    if m.get("qwen3.expert_count", 0) or m.get("qwen3.attention.sliding_window", 0):
        raise ValueError("Expert and sliding-window models are unsupported")
    if any("hadamard" in k.lower() or "fwht" in k.lower() for k in m):
        raise ValueError("Hadamard transformed weights are unsupported")
    if m.get("qwen3.rope.scaling.type", "none") != "none" or m.get("qwen3.rope.scaling.factor", 1) != 1:
        raise ValueError("Scaled RoPE is unsupported")
    dim = _positive(m.get("qwen3.embedding_length"), "embedding_length", 65536)
    layers = _positive(m.get("qwen3.block_count"), "block_count", 512)
    ff = _positive(m.get("qwen3.feed_forward_length"), "feed_forward_length", 1 << 20)
    heads = _positive(m.get("qwen3.attention.head_count"), "head_count", 512)
    kv = _positive(m.get("qwen3.attention.head_count_kv"), "head_count_kv", heads)
    hd = _positive(m.get("qwen3.attention.key_length"), "key_length", 512)
    if heads % kv or hd % 2 or m.get("qwen3.attention.value_length", hd) != hd:
        raise ValueError("Incompatible Qwen3 attention dimensions")
    if m.get("qwen3.rope.dimension_count", hd) != hd:
        raise ValueError("Partial RoPE is unsupported")
    ctx = _positive(m.get("qwen3.context_length"), "context_length", 1 << 20)
    eps = _real(m.get("qwen3.attention.layer_norm_rms_epsilon"), "RMS epsilon", 1)
    base = _real(m.get("qwen3.rope.freq_base"), "RoPE base", 1e12)
    if base <= 1:
        raise ValueError("RoPE base must exceed 1")
    tensors = {t.name: t for t in header.tensors}
    if len(tensors) != len(header.tensors):
        raise ValueError("Duplicate tensor name")
    if "token_embd.weight" not in tensors or len(tensors["token_embd.weight"].shape) != 2:
        raise ValueError("Missing or invalid token_embd.weight")
    vocab = _positive(tensors["token_embd.weight"].shape[1], "vocab", 1 << 20)
    expected = {"token_embd.weight": [dim, vocab], "output_norm.weight": [dim]}
    if "output.weight" in tensors:
        expected["output.weight"] = [dim, vocab]
    block = {
        "attn_norm": [dim], "attn_q": [dim, heads * hd], "attn_k": [dim, kv * hd],
        "attn_v": [dim, kv * hd], "attn_output": [heads * hd, dim],
        "attn_q_norm": [hd], "attn_k_norm": [hd], "ffn_norm": [dim],
        "ffn_gate": [dim, ff], "ffn_up": [dim, ff], "ffn_down": [ff, dim],
    }
    for i in range(layers):
        expected.update({f"blk.{i}.{key}.weight": shape for key, shape in block.items()})
    if expected.keys() != tensors.keys():
        raise ValueError(f"Unexpected or missing tensor {min(expected.keys() ^ tensors.keys())!r}")
    if header.alignment & (header.alignment - 1):
        raise ValueError("Expected a power-of-two GGUF alignment")
    spans = []
    end = header.data_start
    for t in sorted(header.tensors, key=lambda x: x.offset):
        if t.shape != expected[t.name]:
            raise ValueError(f"Incorrect shape for {t.name}")
        if t.type_id not in BLOCKS:
            raise ValueError(f"Unsupported type {t.type_id} for {t.name}")
        width, size = BLOCKS[t.type_id]
        if t.shape[0] % width:
            raise ValueError(f"Partial weight block in {t.name}")
        offset = header.data_start + t.offset
        nbytes = t.elements // width * size
        if t.offset % header.alignment or offset < end or offset + nbytes > identity[2]:
            raise ValueError(f"Misaligned, overlapping or truncated tensor {t.name}")
        spans.append(Tensor(t.name, t.type_id, t.shape[0], t.elements // t.shape[0], offset, nbytes))
        end = offset + nbytes
    model = Model(path, vocab, dim, layers, ff, heads, kv, hd, ctx, eps, base, tuple(spans), m, identity)
    model.unchanged()
    return model
