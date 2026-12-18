"""Hugging Face repo (`hf://org/repo`) and local safetensors fine-tune / PEFT LoRA importer for Strata.

Inspects `config.json` / `adapter_config.json` or remote HF repo file listings and produces a
Strata import plan (recommending Strata's 3-tier VRAM/RAM/SSD custom-MoE path, NPU/Hybrid-NPU,
PEFT->GGUF LoRA conversion, or managed `llama-server` fallback).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HF_SPEC_RE = re.compile(r"^(?:hf://|https?://huggingface\.co/)?([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:@([A-Za-z0-9._/-]+))?\Z")


def parse_hf_spec(spec: str) -> tuple[str, str]:
    """Parse `hf://owner/repo[@rev]` or `owner/repo` into `(repo_id, revision)`."""
    m = HF_SPEC_RE.fullmatch(str(spec or "").strip())
    if not m:
        raise ValueError(f"Invalid Hugging Face repository specifier: {spec!r}")
    return m.group(1), (m.group(2) or "main")


def inspect_local_hf_dir(folder: Path) -> dict[str, Any]:
    """Inspect a local Hugging Face fine-tune or PEFT LoRA directory without modifying files."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a directory: {folder}")

    adapter_cfg = folder / "adapter_config.json"
    model_cfg = folder / "config.json"
    ggufs = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".gguf" and not p.name.lower().startswith("mmproj"))
    safetensors = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors")
    total_bytes = sum(p.stat().st_size for p in safetensors)

    if adapter_cfg.is_file():
        acfg = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        return {
            "source": str(folder),
            "kind": "peft_lora",
            "peft_type": acfg.get("peft_type", "LORA"),
            "base_model": acfg.get("base_model_name_or_path"),
            "rank": acfg.get("r"),
            "alpha": acfg.get("lora_alpha"),
            "target_modules": acfg.get("target_modules") or [],
            "total_bytes": total_bytes,
            "action": "convert_peft_lora_to_gguf",
        }

    if ggufs:
        return {
            "source": str(folder),
            "kind": "gguf_dir",
            "gguf_files": ggufs,
            "action": "import_gguf_in_place",
        }

    if model_cfg.is_file():
        mcfg = json.loads(model_cfg.read_text(encoding="utf-8"))
        model_type = str(mcfg.get("model_type") or "").lower()
        n_experts = int(mcfg.get("num_experts") or mcfg.get("num_local_experts") or mcfg.get("n_routed_experts") or 0)
        is_moe = n_experts > 1 or "moe" in model_type
        return {
            "source": str(folder),
            "kind": "safetensors_moe" if is_moe else "safetensors_dense",
            "model_type": model_type,
            "architectures": mcfg.get("architectures") or [],
            "num_hidden_layers": int(mcfg.get("num_hidden_layers") or 0),
            "hidden_size": int(mcfg.get("hidden_size") or 0),
            "expert_count": n_experts,
            "safetensors_count": len(safetensors),
            "total_bytes": total_bytes,
            "recommended_family": "custom-moe" if is_moe else "custom-gguf",
            "action": "convert_safetensors_to_gguf_or_strata",
        }

    raise ValueError(f"Directory contains no GGUF, config.json, or adapter_config.json: {folder}")


def inspect_remote_hf_repo(spec: str, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Query Hugging Face's public repo metadata API to classify a remote custom LLM / LoRA repo."""
    repo_id, revision = parse_hf_spec(spec)
    url = f"https://huggingface.co/api/models/{repo_id}/revision/{revision}"
    req = urllib.request.Request(url, headers={"User-Agent": "Strata/custom-llm-importer"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise RuntimeError(f"Could not inspect Hugging Face repo {repo_id}@{revision}: {exc}") from None

    siblings = [str(s.get("rfilename") or "") for s in (doc.get("siblings") or []) if isinstance(s, dict)]
    ggufs = sorted(f for f in siblings if f.lower().endswith(".gguf") and not Path(f).name.lower().startswith("mmproj"))
    has_adapter = "adapter_config.json" in siblings
    has_safetensors = any(f.lower().endswith(".safetensors") for f in siblings)
    kind = "peft_lora" if has_adapter else ("gguf_repo" if ggufs else ("safetensors_repo" if has_safetensors else "unknown"))
    return {
        "repo": repo_id,
        "revision": revision,
        "kind": kind,
        "gguf_files": ggufs,
        "has_adapter": has_adapter,
        "has_safetensors": has_safetensors,
    }
