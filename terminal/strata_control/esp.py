"""The engine flags of an experimental-speed-projection control vector (data/experimental-speed-projection), from the
JSON beside its GGUF (same name, .json): mode, dir, scale and layer_range, so each model's vector carries its own
profile instead of one range written into setup.  A vector without a JSON (the person's own file) gets `default`.
"""
from __future__ import annotations

import json
from pathlib import Path

#: Qwen3.8-Flash-Next's package profile (its JSON says the same): the setup default since the vector shipped
FLASH_NEXT_DEFAULT = {"mode": "project", "dir": "per-layer", "scale": 1.0, "layer_range": [4, 44]}


def profile(gguf, default: dict | None = None) -> dict:
    """mode / dir / scale / layer_range of the vector: its JSON's values where given, else `default`'s."""
    p = dict(default or FLASH_NEXT_DEFAULT)
    side = Path(gguf).with_suffix(".json")
    try:
        meta = json.loads(side.read_text(encoding="utf-8")) if side.is_file() else {}
    except (OSError, ValueError):
        meta = {}
    for k in ("mode", "dir", "scale", "layer_range"):
        if k in meta:
            p[k] = meta[k]
    return p


def engine_args(gguf, default: dict | None = None) -> list[str]:
    """llama.cpp's flags (strata.exe and strata-q4-lite take the same): --control-vector-scaled FILE:S, the range, the mode."""
    p = profile(gguf, default)
    first, last = (int(x) for x in p["layer_range"])
    return ["--control-vector-scaled", f"{gguf}:{float(p['scale'])}", "--control-vector-layer-range", str(first), str(last),
            "--cvec-mode", str(p["mode"]), "--cvec-dir", str(p["dir"])]
