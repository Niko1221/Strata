"""tools/nemochonk_tokenizer.py - extract serve tokenizer files from a NemoChonk GGUF."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))


def convert_gguf(gguf_path: Path, out_dir: Path) -> None:
    """Write vocab.json, merges.txt, token_type.json, and tokenizer_config.json from a GGUF file."""
    from gguf_reader import GGUFFile

    g = GGUFFile(Path(gguf_path))
    meta = g.metadata
    tokens = meta.get("tokenizer.ggml.tokens")
    merges = meta.get("tokenizer.ggml.merges")
    types = meta.get("tokenizer.ggml.token_type")
    if not tokens or merges is None or not types:
        raise ValueError(f"{gguf_path}: missing tokenizer.ggml.* metadata")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = {str(t): i for i, t in enumerate(tokens)}
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out_dir / "merges.txt").write_text("\n".join(str(m) for m in merges), encoding="utf-8")
    (out_dir / "token_type.json").write_text(json.dumps(list(types)), encoding="utf-8")
    special_ids = {}
    for name in ("bos", "eos", "unknown", "padding"):
        val = meta.get(f"tokenizer.ggml.{name}_token_id")
        if val is not None:
            special_ids[name] = int(val)
    tok_json = {
        "pre": str(meta.get("tokenizer.ggml.pre") or "tekken-num3"),
        "special_ids": special_ids,
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
    cfg_path = out_dir / "tokenizer_config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8")
