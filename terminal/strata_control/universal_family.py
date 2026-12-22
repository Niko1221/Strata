"""Strata Pure-Native Universal GGUF Family (`strata-universal`).

Supports ANY standard Transformer, MoE, QSA (Query-Sparse Attention), Mamba-2 (SSD), or Hybrid
GGUF model across all 27 native quantization formats (including mixed quantization / GSQ-RCO)
using Strata's own C11 multi-ISA + C++20 + CUDA 13.5 engine — zero llama.cpp runtime dependencies.
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

FAMILY = "universal"
TAG = "universal-"
MODEL_NAME = "Universal Native GGUF"
ARCH = "universal"
SHAPE = "universal"
COMPONENT = "strata-universal"
EXE = "strata-universal.exe" if os.name == "nt" else "strata-universal"
TITLE = "Strata Universal Native GGUF"
BY = "Strata Pure-Native Engine (C11 multi-ISA + C++20 + CUDA 13.5)"

DEFAULT_CONTEXT = 8192
MAX_CONTEXT = 1048576
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)

UNIVERSAL_ARCHITECTURES = frozenset({
    "llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "qwen3next",
    "gemma", "gemma2", "gemma3",
    "phi2", "phi3", "phimoe",
    "mistral", "mistral3", "mixtral",
    "internlm2", "starcoder2", "command-r", "cohere2",
    "granite", "granitehybrid", "olmo2", "olmoe",
    "smollm3", "stablelm", "nemotron", "nemotron_h",
    "mamba2", "jamba", "bamba", "plamo2", "gptneox", "falcon_h1",
})

SUPPORTED_QUANT_TYPES = frozenset({
    "F32", "F16", "BF16",
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
    "TQ1_0", "TQ2_0", "MXFP4", "NVFP4", "Q2_0",
})

SAMPLING_DEFAULTS = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.0,
}

_QUANT_RE = re.compile(
    r"(GSQ[-_]RCO[-_][A-Za-z0-9_]+|UD[-_][A-Za-z0-9_]+|IQ[1-4]_[A-Z]+|Q[2-8]_K(?:_[A-Z]+)?|"
    r"Q[2458]_[01]|MXFP4|NVFP4|TQ[12]_0|BF16|F16|F32)",
    re.I,
)


def infer_local_build(path: Path | str | None, tensor_types: dict[str, int] | None = None) -> str:
    """Best human-readable quant tag for a local GGUF file (supports mixed-quant GGUFs)."""
    if path is not None:
        m = _QUANT_RE.search(Path(path).name)
        if m:
            return m.group(1).upper().replace("-", "_")
    if tensor_types:
        qonly = sorted(t for t in tensor_types if t not in ("F32", "F16", "BF16"))
        if len(qonly) == 1:
            return qonly[0]
        if len(qonly) > 1:
            return "MIXED_" + qonly[0]
        if tensor_types:
            return next(iter(tensor_types))
    return "LOCAL"


def local_model_in(path: Path | str | None) -> Path | None:
    if not path:
        return None
    p = Path(path).expanduser()
    if p.is_file() and p.suffix.lower() == ".gguf":
        return p
    if p.is_dir():
        cands = sorted(f for f in p.glob("*.gguf") if not f.name.lower().startswith(("mmproj", "dflash", "dspark")))
        if cands:
            return cands[0]
    return None


def _read_gguf_tokenizer_kv(path: Path) -> dict:
    """Pure-Python GGUF v2/v3 metadata reader extracting tokenizer arrays (no size cap)."""
    want = {
        "general.architecture", "general.name",
        "tokenizer.ggml.model", "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens", "tokenizer.ggml.merges",
        "tokenizer.ggml.scores", "tokenizer.ggml.token_type",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id", "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token",
        "tokenizer.chat_template",
    }
    scalar_fmt = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }
    scalar_size = {k: struct.calcsize(v) for k, v in scalar_fmt.items()}

    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_str(f) -> None:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)

    def read_val(f, kind: int, keep: bool):
        if kind == 8:
            return read_str(f) if keep else (skip_str(f), None)[1]
        if kind in scalar_fmt:
            raw = f.read(scalar_size[kind])
            return struct.unpack(scalar_fmt[kind], raw)[0] if keep else None
        if kind == 9:
            elem_kind, count = struct.unpack("<IQ", f.read(12))
            if not keep:
                if elem_kind in scalar_size:
                    f.seek(count * scalar_size[elem_kind], os.SEEK_CUR)
                elif elem_kind == 8:
                    for _ in range(count):
                        skip_str(f)
                else:
                    for _ in range(count):
                        read_val(f, elem_kind, False)
                return None
            if elem_kind == 8:
                return [read_str(f) for _ in range(count)]
            if elem_kind in scalar_fmt:
                fmt = scalar_fmt[elem_kind]
                sz = scalar_size[elem_kind]
                raw = f.read(count * sz)
                return [x[0] for x in struct.iter_unpack(fmt, raw)]
            return [read_val(f, elem_kind, True) for _ in range(count)]
        raise ValueError(f"unsupported GGUF metadata type {kind}")

    out: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, _ntensors, nkv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        for _ in range(nkv):
            key = read_str(f)
            kind = struct.unpack("<I", f.read(4))[0]
            keep = key in want or key.endswith(".context_length")
            val = read_val(f, kind, keep)
            if keep:
                out[key] = val
    return out


def export_tokenizer(gguf_path: Path, dst_dir: Path) -> Path:
    """Export HuggingFace-compatible tokenizer files directly from a GGUF header."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta = _read_gguf_tokenizer_kv(gguf_path)
    tokens = meta.get("tokenizer.ggml.tokens") or []
    merges = meta.get("tokenizer.ggml.merges") or []
    token_types = meta.get("tokenizer.ggml.token_type") or []
    scores = meta.get("tokenizer.ggml.scores") or []
    tok_model = str(meta.get("tokenizer.ggml.model") or "gpt2")
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    eot_id = meta.get("tokenizer.ggml.eot_token_id")
    chat_template = meta.get("tokenizer.chat_template")

    vocab = {tok: i for i, tok in enumerate(tokens)}
    if vocab:
        (dst_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    if merges:
        (dst_dir / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
    if isinstance(chat_template, str) and chat_template.strip():
        (dst_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")

    # Build a clean HuggingFace tokenizer.json so Strata's serve tokenizer loads natively.
    added_tokens = []
    for idx, tok in enumerate(tokens):
        ttype = token_types[idx] if idx < len(token_types) else 1
        if ttype in (3, 4):  # CONTROL or USER_DEFINED
            added_tokens.append({
                "id": idx, "content": tok, "single_word": False,
                "lstrip": False, "rstrip": False, "normalized": False,
                "special": ttype == 3,
            })

    if tok_model == "llama" and not merges and scores:
        model_obj = {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [[tok, float(scores[i] if i < len(scores) else 0.0)] for i, tok in enumerate(tokens)],
        }
        pre_tok = {"type": "Metaspace", "replacement": "\u2581", "add_prefix_space": True}
        decoder = {"type": "Metaspace", "replacement": "\u2581", "add_prefix_space": True}
    else:
        model_obj = {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "vocab": vocab,
            "merges": merges,
        }
        pre_tok = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
        decoder = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": pre_tok,
        "post_processor": None,
        "decoder": decoder,
        "model": model_obj,
    }
    (dst_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    cfg = {
        "model_type": tok_model,
        "bos_token": tokens[bos_id] if isinstance(bos_id, int) and 0 <= bos_id < len(tokens) else None,
        "eos_token": tokens[eos_id] if isinstance(eos_id, int) and 0 <= eos_id < len(tokens) else None,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "eot_token_id": eot_id,
        "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", tok_model == "llama")),
        "vocab_size": len(tokens),
    }
    if isinstance(chat_template, str) and chat_template.strip():
        cfg["chat_template"] = chat_template
    (dst_dir / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dst_dir
