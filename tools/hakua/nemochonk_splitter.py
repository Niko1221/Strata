#!/usr/bin/env python3
"""NemoChonkSplitter — stream-split NemoChonk GGUF shards for tiered placement.

Roles (same as ``nemochonk_split_gguf.py``):
  dense, experts, shared, mtp, dflash2

Example:
  python tools/hakua/nemochonk_splitter.py --input-dir .\\nc-shards --out-dir .\\split \\
      --roles dense,experts,mtp --delete-consumed --json

This file is the documented CLI name; implementation lives in ``nemochonk_split_gguf.py``.
"""
from __future__ import annotations

from nemochonk_split_gguf import ROLES, main

__all__ = ("ROLES", "main")

if __name__ == "__main__":
    raise SystemExit(main())