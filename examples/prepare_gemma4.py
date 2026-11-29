#!/usr/bin/env python3
"""prepare_gemma4.py: stage the Gemma 4 26B-A4B-IT input bundle for the Metal engine.

    python3 examples/prepare_gemma4.py --gguf FILE --tokenizer-dir DIR --out DIR [--worktree DIR]

Reads the source GGUF's metadata with engine/metal/tools/metal_repack.py::Reader
(no GGUF parsing is duplicated here), verifies the fixed file (16,487,610,080
bytes, SHA256 675de4b1...2b, general.architecture == "gemma4") and the tokenizer,
then writes <out>/ with:

    <out>/gemma-4-26B-A4B-it-UD-Q4_K_S.gguf   symlink -> the source GGUF
    <out>/tokenizer/tokenizer.json
    <out>/tokenizer/tokenizer_config.json
    <out>/tokenizer/chat_template.jinja      verbatim tokenizer.chat_template from the GGUF
    <out>/resident.json                      engine config (resident weights)
    <out>/stream.json                        engine config (SSD expert arena)

Reruns never copy the weights and never touch unrelated files; a managed file
that already exists with different bytes stops the run with a non-zero exit
instead of being overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine" / "metal" / "tools"))
from metal_repack import Reader  # noqa: E402  (the repo's GGUF reader; GGUF parsing is not redone here)

EXPECTED_SIZE = 16487610080
EXPECTED_SHA256 = "675de4b188a3072c9da8260fe2eddfdb7d03b16f615b6619021989d929a51b2b"
EXPECTED_ARCH = "gemma4"
GGUF_NAME = "gemma-4-26B-A4B-it-UD-Q4_K_S.gguf"
CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
TOKENS_KEY = "tokenizer.ggml.tokens"
DEFAULT_WORKTREE = "/Volumes/Samsung970EVOPlus/dev-projects/strata-gemma4-26b-a4b"

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _decode_val(buf: bytes, pos: int, typ: int):
    """Decode one GGUF value at pos; returns (value, next pos). Arrays decode inline."""
    if typ == 8:
        (n,) = struct.unpack_from("<Q", buf, pos)
        return buf[pos + 8: pos + 8 + n].decode("utf-8"), pos + 8 + n
    if typ == 9:
        at, n = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        out = []
        for _ in range(n):
            v, pos = _decode_val(buf, pos, at)
            out.append(v)
        return out, pos
    fmt = "<" + _SCALAR[typ]
    return struct.unpack_from(fmt, buf, pos)[0], pos + struct.calcsize(fmt)


WANTED = ("general.architecture", CHAT_TEMPLATE_KEY)


def metadata(reader: Reader) -> dict:
    """Decode the scalar/string metadata we verify, plus the token-list count.
    The 262144-entry token list itself is never materialized; only its length
    (the array header's element count) is read."""
    out: dict = {}
    for _key, raw in reader.kv:
        (klen,) = struct.unpack_from("<Q", raw, 0)
        key = raw[8: 8 + klen].decode("utf-8", "replace")
        if key not in WANTED and key != TOKENS_KEY:
            continue
        typ = struct.unpack_from("<I", raw, 8 + klen)[0]
        pos = 8 + klen + 4
        if key == TOKENS_KEY:
            if typ != 9:
                sys.exit(f"{reader.path}: {TOKENS_KEY} is not an array")
            (_at, n) = struct.unpack_from("<IQ", raw, pos)
            out[key] = n
        else:
            val, _ = _decode_val(raw, pos, typ)
            out[key] = val
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_exact(path: Path, data: bytes) -> bool:
    """Write path iff absent; identical content is a no-op (returns False).
    Different content is an error: report and exit non-zero without overwriting."""
    if path.exists() or path.is_symlink():
        if path.read_bytes() == data:
            return False
        sys.exit(f"{path}: already exists with different content; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def link_exact(path: Path, target: Path) -> bool:
    if path.is_symlink():
        if Path(path.readlink()) == target:
            return False
        sys.exit(f"{path}: already a symlink to {path.readlink()}; refusing to repoint")
    if path.exists():
        sys.exit(f"{path}: already exists and is not the expected symlink; refusing to replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage the Gemma 4 26B-A4B-IT Metal input bundle.")
    ap.add_argument("--gguf", required=True, help="source GGUF file")
    ap.add_argument("--tokenizer-dir", required=True, help="dir with tokenizer.json + tokenizer_config.json")
    ap.add_argument("--out", required=True, help="output bundle dir")
    ap.add_argument("--worktree", default=DEFAULT_WORKTREE)
    a = ap.parse_args()

    gguf = Path(a.gguf)
    tokdir = Path(a.tokenizer_dir)
    out = Path(a.out)
    worktree = a.worktree

    if not gguf.is_file():
        sys.exit(f"{gguf}: GGUF file not found")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (tokdir / name).is_file():
            sys.exit(f"{tokdir / name}: tokenizer file not found")

    size = gguf.stat().st_size
    if size != EXPECTED_SIZE:
        sys.exit(f"{gguf}: size {size} != expected {EXPECTED_SIZE}")
    digest = sha256_of(gguf)
    if digest != EXPECTED_SHA256:
        sys.exit(f"{gguf}: SHA256 {digest} != expected {EXPECTED_SHA256}")

    meta = metadata(Reader(gguf))
    if meta.get("general.architecture") != EXPECTED_ARCH:
        sys.exit(f"{gguf}: general.architecture={meta.get('general.architecture')!r} != {EXPECTED_ARCH!r}")
    template = meta.get(CHAT_TEMPLATE_KEY)
    if not isinstance(template, str) or not template:
        sys.exit(f"{gguf}: {CHAT_TEMPLATE_KEY} metadata missing or empty")
    n_gguf_tokens = meta.get(TOKENS_KEY)
    if not isinstance(n_gguf_tokens, int):
        sys.exit(f"{gguf}: {TOKENS_KEY} metadata missing")

    tok_json = json.loads((tokdir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok_json.get("model", {}).get("vocab")
    if not isinstance(vocab, dict):
        sys.exit(f"{tokdir / 'tokenizer.json'}: no model.vocab object to compare against {TOKENS_KEY}")
    if len(vocab) != n_gguf_tokens:
        sys.exit(f"tokenizer.json vocab {len(vocab)} != GGUF {TOKENS_KEY} count {n_gguf_tokens}")

    gguf_link = out / GGUF_NAME
    link_exact(gguf_link, gguf.resolve())
    tok_out = out / "tokenizer"
    wrote_cfg = write_exact(tok_out / "tokenizer.json", (tokdir / "tokenizer.json").read_bytes())
    wrote_cfg |= write_exact(tok_out / "tokenizer_config.json", (tokdir / "tokenizer_config.json").read_bytes())
    wrote_tpl = write_exact(tok_out / "chat_template.jinja", template.encode("utf-8"))

    common = {
        "arch": "gemma4",
        "model_name": "gemma-4-26b-a4b-it",
        "exe": f"{worktree}/engine/build-metal/strata-gemma4-metal",
        "cwd": worktree,
        "tokenizer": str(out / "tokenizer"),
        "host": "127.0.0.1",
        "parallel": 1,
        "mtp": False,
        "reasoning_effort": "none",
    }
    resident = dict(common, args=["--native", str(gguf_link), "--max-context", "8192"])
    stream = dict(common, args=["--native", str(gguf_link), "--max-context", "8192",
                                "--stream", "--arena-gb", "4"])
    wrote_res = write_exact(out / "resident.json", (json.dumps(resident, indent=2) + "\n").encode())
    wrote_stm = write_exact(out / "stream.json", (json.dumps(stream, indent=2) + "\n").encode())

    print(f"{tok_out / 'chat_template.jinja'} written" if wrote_tpl else
          f"{tok_out / 'chat_template.jinja'} unchanged")
    if wrote_cfg:
        print(f"{tok_out / 'tokenizer.json'} written")
    print(f"{out / 'resident.json'} written" if wrote_res else f"{out / 'resident.json'} unchanged")
    print(f"{out / 'stream.json'} written" if wrote_stm else f"{out / 'stream.json'} unchanged")


if __name__ == "__main__":
    main()
