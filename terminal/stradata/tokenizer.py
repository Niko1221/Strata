"""The tokenizer folder the server reads (vocab.json, merges.txt, tokenizer.json, chat_template.jinja), made from the
model's own Hugging Face tokenizer files.

The chat template is the model's own: the folder's chat_template.jinja, else the one in tokenizer_config.json, else (a
GGUF model) the template stored in the GGUF.  For a Qwen4 `.strata` pack the three small files fall back to the copies
Strata ships (pinned to the published bytes); tokenizer.json must come with the model or be downloaded.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from stradata import paths

STAMP = ".stradata-source.json"


def _digest(files: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        p = Path(files[name])
        try:
            st = p.stat()
            h.update(f"{name}|{p}|{st.st_size}|{st.st_mtime_ns}\n".encode())
        except OSError:
            h.update(f"{name}|missing\n".encode())
    return h.hexdigest()


def template_text(files: dict) -> str | None:
    """The model's chat template from its own files."""
    p = files.get("chat_template.jinja")
    if p and Path(p).is_file():
        return Path(p).read_text(encoding="utf-8").replace("\r\n", "\n")
    cfg = files.get("tokenizer_config.json")
    if cfg and Path(cfg).is_file():
        try:
            value = json.loads(Path(cfg).read_text(encoding="utf-8")).get("chat_template")
        except (OSError, ValueError):
            value = None
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):                        # [{"name": "default", "template": "..."}]
            for item in value:
                if isinstance(item, dict) and item.get("name") == "default" and isinstance(item.get("template"), str):
                    return item["template"]
    return None


def generation_config(files: dict) -> dict:
    p = files.get("generation_config.json")
    if not p:
        return {}
    try:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def with_shipped_qwen4(files: dict) -> dict:
    """The model's files, the shipped Qwen4 copies for the small ones it lacks."""
    out = dict(files)
    for name in ("tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        p = paths.SHIPPED_QWEN4_TOKENIZER / name
        if name not in out and p.is_file():
            out[name] = p
    return out


def prepare(model_id: str, files: dict, *, pre: str = "qwen35", force: bool = False) -> Path:
    """The server's tokenizer folder for this model (made once, again when a source file changes)."""
    if "tokenizer.json" not in files:
        raise FileNotFoundError("tokenizer.json is not with the model; download it first")
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in model_id)[:80]
    base = paths.ensure(paths.tokenizers_dir() / safe)
    out = base / "tokenizer"
    digest = _digest(files)
    stamp = base / STAMP
    try:
        if not force and json.loads(stamp.read_text(encoding="utf-8")).get("digest") == digest and (out / "vocab.json").is_file():
            return out
    except (OSError, ValueError):
        pass
    raw = paths.ensure(base / "hf")
    for name, p in files.items():
        shutil.copyfile(p, raw / name)
    tpl = template_text(files)
    if tpl is not None:
        (raw / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    if str(paths.TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(paths.TOOLS_DIR))
    import strata_tokenizer
    strata_tokenizer.extract_hf(raw, base, pre=pre)
    if not (out / "vocab.json").is_file():
        raise RuntimeError("the tokenizer could not be converted")
    stamp.write_text(json.dumps({"digest": digest, "files": {k: str(v) for k, v in files.items()}}), encoding="utf-8")
    return out
