"""What a .strata file is, from its header and its manifest (Section 0); the weights are never read.

A .strata file starts with the magic STRATA\\0\\1.  Its manifest (zstd-compressed JSON, read with the `zstandard` module the
Terminal ships) names the architecture, the model's own config (Hugging Face config.json, with text_config and
vision_config), the tier (Compact / Balanced / Ultra) and the format.  Companion files (the MTP draft layer, the Vision
shard) are .strata files too; they are told apart by their manifest and, failing that, by their name.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"STRATA\x00\x01"
TIERS = ("Compact", "Balanced", "Ultra")


@dataclass
class StrataInfo:
    path: Path
    size: int
    ok: bool = False
    error: str | None = None
    manifest_read: bool = False
    arch: str | None = None
    family: str | None = None
    model_type: str | None = None
    tier: str | None = None
    format: str | None = None
    geometry: str | None = None
    model_name: str | None = None
    config: dict = field(default_factory=dict)
    role: str = "model"                      # model | mtp | vision

    @property
    def text_config(self) -> dict:
        tc = self.config.get("text_config") if isinstance(self.config, dict) else None
        return tc if isinstance(tc, dict) else (self.config if isinstance(self.config, dict) else {})

    @property
    def context_length(self) -> int | None:
        value = self.text_config.get("max_position_embeddings")
        return int(value) if isinstance(value, int) and value > 0 else None

    @property
    def has_vision_config(self) -> bool:
        return isinstance(self.config, dict) and isinstance(self.config.get("vision_config"), dict)

    def summary(self) -> dict:
        tc = self.text_config
        return {"architecture": self.arch, "family": self.family, "model_type": self.model_type, "tier": self.tier, "format": self.format,
                "context_length": self.context_length, "layers": tc.get("num_hidden_layers"), "experts": tc.get("num_experts"),
                "experts_per_token": tc.get("num_experts_per_tok"), "hidden": tc.get("hidden_size"), "vocab": tc.get("vocab_size"),
                "manifest": self.manifest_read}


def _name_role(name: str) -> str:
    low = name.lower()
    words = [w for w in re.split(r"[^a-z0-9]+", low) if w]
    if "vision" in words or "mmproj" in words:
        return "vision"
    if "mtp" in words or "draft" in words:
        return "mtp"
    return "model"


def _name_tier(name: str) -> str | None:
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]
    hits = [t for t in TIERS if t.lower() in words]
    return hits[0] if len(hits) == 1 else None


def read(path) -> StrataInfo:
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as exc:
        return StrataInfo(path=p, size=0, error=str(exc))
    info = StrataInfo(path=p, size=size)
    try:
        with open(p, "rb") as stream:
            head = stream.read(8)
    except OSError as exc:
        info.error = str(exc)
        return info
    if head[:6] != b"STRATA":
        info.error = "not a .strata file (no STRATA header)"
        return info
    info.ok = True
    info.role = _name_role(p.name)
    try:
        from strata_control import strata_manifest
        manifest = strata_manifest.read_manifest(p)
        info.manifest_read = True
        info.arch = manifest.get("arch") if isinstance(manifest.get("arch"), str) else None
        info.family = strata_manifest.family_of_manifest(manifest)
        cfg = manifest.get("config")
        info.config = cfg if isinstance(cfg, dict) else {}
        info.model_type = (info.config.get("model_type") if isinstance(info.config.get("model_type"), str) else None) or \
            (info.text_config.get("model_type") if isinstance(info.text_config.get("model_type"), str) else None)
        for key in ("tier", "format", "geometry", "model_name"):
            value = manifest.get(key)
            if isinstance(value, str) and value:
                setattr(info, key, value)
        kind = " ".join(str(manifest.get(k) or "") for k in ("kind", "role", "arch", "format")).lower()
        if "vision" in kind or "vit" in kind.split():
            info.role = "vision"
        elif "mtp" in kind.split() or "draft" in kind:
            info.role = "mtp"
    except Exception as exc:                              # noqa: BLE001 - no zstd module, a damaged manifest: the name and size decide
        info.error = f"manifest not read ({exc.__class__.__name__}: {exc})"
    if info.tier:
        info.tier = next((t for t in TIERS if t.lower() == info.tier.lower()), info.tier)
    if info.role == "model" and not info.tier:
        info.tier = _name_tier(p.name)
        if not info.tier:
            try:
                from strata_control import qwen4_family
                info.tier = qwen4_family.build_of_file(str(p))
            except Exception:                             # noqa: BLE001
                info.tier = None
    if not info.family:
        low = p.name.lower().replace("_", "-")
        if "qwen4" in low and ("35b" in low or "a3b" in low):
            info.family = "qwen4-35b-a3b"
    return info


def is_qwen4(info: StrataInfo) -> bool:
    return (info.family or "").startswith("qwen4") or (info.model_type or "").startswith("qwen4")
