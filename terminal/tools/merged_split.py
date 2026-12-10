"""llama.cpp's merges, split back into the tensors this engine reads.

Four of Qwen4's matmuls are written as ONE weight by `conversion/qwen4exp.py`
(`_SHARED_INPUT_MERGES`), because both halves read the same input and one matmul is cheaper than two:

    hc_attn_down_inject  = [ hc_attn_down | hc_attn_inject ]
    hc_ffn_down_inject   = [ hc_ffn_down  | hc_ffn_inject  ]
    attn_qkv_gate        = [ attn_qkv     | attn_gate      ]
    ssm_beta_alpha_cat   = [ ssm_beta     | ssm_alpha      ]

The merge is a concatenation along **ne1**, the non-contiguous axis, so each half is a CONTIGUOUS byte range of the
parent: the parent's `raw.nbytes / ne1` is one row, and rows `[k0, k1)` are `raw[k0*row : k1*row]`.  That holds for
floats and for ggml's quantized blocks alike (a row is a whole number of blocks: ne0 is 2048 or 8192 here, and every
block size divides it), which is why this is a slice and not a dequantize-and-repack.

What the engine needs, and the one that costs: `attn_qkv_gate` is quantized in the published files, so its halves
cannot be served natively - the native path binds a payload to a tensor by its GGUF NAME, and half of one has no
address.  `iq_pack.py` therefore splits it only when `--compat-bf16` lets it dequantize both halves into the pack
(the fast path would be a row offset in the index plus an alias in NativeDense, which does not exist yet).  Its
widths come from geometry_checks.hpp's pinned GDN constants, not from metadata: see `_QKV_FIXED`.
"""
from __future__ import annotations

import re

# The hyper-connection width is pinned to 4 by include/strata/core/geometry_checks.hpp ("register and shared arrays
# hold 4 streams"), so the inject tail is 4 rows and the down projection is the rest.
_HC = 4

# attn_qkv_gate = [attn_qkv | attn_gate], and the two are not equal: qkv carries the conv taps and is
# 2*state*k_heads wider than the value part.  Both are pinned by geometry_checks.hpp (ssm.state_size 128,
# ssm.group_count 16), so the value part is (ne1 - 4096) / 2 and the split needs no metadata.
_QKV_FIXED = 2 * 128 * 16

# base name (without `blk.N.`) -> (first half, second half, rows of the second half)
PAIRS: dict[str, tuple[str, str, int]] = {
    "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight", _HC),
    "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight", _HC),
    # llama.cpp's name for the pair is `ssm_beta_alpha`; `_cat` is the id it had in an earlier revision of the
    # converter, and both spellings are accepted because a file either carries one or the other.
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight", -1),
    "ssm_beta_alpha_cat.weight": ("ssm_beta.weight", "ssm_alpha.weight", -1),
}

# merged names that are quantized in the published files: their halves are served natively from the GGUF, and
# NativeDense maps both to the one payload by row offset (the pack holds two shape-only rows).
NATIVE_ONLY = {"attn_qkv_gate.weight"}


def base_name(name: str) -> str:
    """`blk.12.hc_attn_down_inject.weight` -> `hc_attn_down_inject.weight`; anything else unchanged."""
    return re.sub(r"^blk\.\d+\.", "", name)


def children(base: str, ne1: int) -> list[tuple[str, int, int]] | None:
    """The halves of a merged weight, as (child base name, first row, one past the last row).

    None when `base` is not one of the four merges.  Raises ValueError when the parent's shape cannot be the merge it
    claims to be - a wrong split is a plausible tensor, which is the one outcome worth refusing.
    """
    if base in NATIVE_ONLY:
        rest = ne1 - _QKV_FIXED
        if rest <= 0 or rest % 2:
            raise ValueError(f"{base} has {ne1} columns, too few or odd for the {_QKV_FIXED}-column qkv/conv part")
        value = rest // 2
        return [("attn_qkv.weight", 0, ne1 - value), ("attn_gate.weight", ne1 - value, ne1)]
    spec = PAIRS.get(base)
    if spec is None:
        return None
    first, second, tail = spec
    if tail == -1:
        if ne1 % 2:
            raise ValueError(f"{base} has {ne1} columns, which is not two equal halves")
        tail = ne1 // 2
    if ne1 <= tail:
        raise ValueError(f"{base} has {ne1} columns, too few for a {tail}-column second half")
    cut = ne1 - tail
    return [(first, 0, cut), (second, cut, ne1)]


def slice_raw(raw, ne1: int, k0: int, k1: int):
    """Rows [k0, k1) of a parent tensor's bytes.  `raw` is a buffer (memoryview or ndarray of bytes)."""
    n = raw.nbytes if hasattr(raw, "nbytes") else len(raw)
    if ne1 <= 0 or n % ne1:
        raise ValueError(f"a tensor of {n} bytes does not divide into {ne1} rows")
    row = n // ne1
    return raw[k0 * row:k1 * row]
