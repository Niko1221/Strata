"""The engine flags of an experimental-speed-projection control vector (data/experimental-speed-projection), from the
JSON beside its GGUF (same name, .json): mode, dir, scale and layer_range, so each model's vector carries its own
profile instead of one range written into setup.  A vector without a JSON (the person's own file) gets `default`.

Rank 2 (or more): `"extra_files": ["second.gguf", ...]` (beside the first, scale `scale` each unless `"extra_scales"`)
with `"combine": "separate"` - each file is its own projection (`--cvec-combine separate`), as a rank-2 ablation is.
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
    for k in ("mode", "dir", "scale", "layer_range", "extra_files", "extra_scales", "combine"):
        if k in meta:
            p[k] = meta[k]
    return p


def engine_args(gguf, default: dict | None = None) -> list[str]:
    """llama.cpp's flags (strata.exe and strata-q4-lite take the same): --control-vector-scaled FILE:S, the range, the mode."""
    p = profile(gguf, default)
    first, last = (int(x) for x in p["layer_range"])
    scale = float(p["scale"])
    args = ["--control-vector-scaled", f"{gguf}:{scale}"]
    extra = list(p.get("extra_files") or [])
    scales = list(p.get("extra_scales") or [scale] * len(extra))
    for name, s in zip(extra, scales):
        args += ["--control-vector-scaled", f"{Path(gguf).parent / name}:{float(s)}"]
    args += ["--control-vector-layer-range", str(first), str(last), "--cvec-mode", str(p["mode"]), "--cvec-dir", str(p["dir"])]
    if extra and p.get("combine") == "separate":
        args += ["--cvec-combine", "separate"]
    return args
