"""tools/nemochonk_tokenizer.py - extract serve tokenizer files from a NemoChonk GGUF or tekken.json."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))


def _write_serve_files(
    out_dir: Path,
    tokens: list[str],
    merges: list[str],
    types: list[int],
    pre: str,
    special_ids: dict[str, int],
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = {str(t): i for i, t in enumerate(tokens)}
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out_dir / "merges.txt").write_text("\n".join(str(m) for m in merges), encoding="utf-8")
    (out_dir / "token_type.json").write_text(json.dumps(list(types)), encoding="utf-8")
    tok_json = {
        "pre": pre,
        "special_ids": special_ids,
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
    cfg_path = out_dir / "tokenizer_config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8")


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

    special_ids = {}
    for name in ("bos", "eos", "unknown", "padding"):
        val = meta.get(f"tokenizer.ggml.{name}_token_id")
        if val is not None:
            special_ids[name] = int(val)
    _write_serve_files(
        out_dir,
        [str(t) for t in tokens],
        [str(m) for m in merges],
        list(types),
        str(meta.get("tokenizer.ggml.pre") or "tekken-num3"),
        special_ids,
    )


def convert_tekken(tekken_path: Path, out_dir: Path) -> None:
    """Write serve tokenizer files from a native Mistral `tekken.json`."""
    from strata_tokenizer import BYTE_TO_UNICODE

    data = json.loads(Path(tekken_path).read_text(encoding="utf-8"))
    cfg = data.get("config") or {}
    num_special = int(cfg.get("default_num_special_tokens") or 0)
    vocab_size = int(cfg.get("default_vocab_size") or 0)
    if vocab_size <= 0:
        raise ValueError(f"{tekken_path}: missing or invalid config.default_vocab_size")

    tokens = [f"<SPECIAL_{i}>" if i < num_special else f"<UNUSED_{i}>" for i in range(vocab_size)]
    types = [3] * vocab_size
    special_ids: dict[str, int] = {}
    special_names = {"<s>": "bos", "</s>": "eos", "<unk>": "unknown", "[UNK]": "unknown", "<pad>": "padding", "[PAD]": "padding"}

    for entry in data.get("special_tokens") or ():
        rank = int(entry.get("rank", -1))
        if 0 <= rank < vocab_size:
            tstr = str(entry.get("token_str") or tokens[rank])
            tokens[rank] = tstr
            types[rank] = 3 if entry.get("is_control", True) else 4
            if tstr in special_names:
                special_ids[special_names[tstr]] = rank

    for entry in data.get("vocab") or ():
        rank = int(entry.get("rank", -1))
        tid = num_special + rank
        if rank >= 0 and 0 <= tid < vocab_size:
            raw = base64.b64decode(entry["token_bytes"])
            tokens[tid] = "".join(BYTE_TO_UNICODE[b] for b in raw)
            types[tid] = 1

    _write_serve_files(out_dir, tokens, [], types, "tekken-num3", special_ids)
