#!/usr/bin/env python3
"""Qwen4 tokenizer sidecar for the host: JSON-lines encode/decode RPC.

Usage: qwen4-tokenizer-sidecar.py <shard1.gguf>
Reads {"id":n,"op":"encode","text":"..."} / {"id":n,"op":"decode","ids":[...]}
and writes one JSON response line per request, flushing each time. Loads
terminal/tools/strata_tokenizer.py relative to the repo root so the host
never duplicates tokenizer logic.
"""
import json
import sys
from pathlib import Path


def main():
    gguf = sys.argv[1]
    here = Path(__file__).resolve().parent
    # Vendored copy lives beside this sidecar (bundled app); in the repo the
    # canonical module is terminal/tools/strata_tokenizer.py.
    sys.path.insert(0, str(here))
    try:
        import strata_tokenizer  # noqa: F401
    except ImportError:
        tools = Path(__file__).resolve().parents[3] / "terminal" / "tools"
        sys.path.insert(0, str(tools))
    from strata_tokenizer import Tokenizer

    tok = Tokenizer.from_gguf(gguf)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        try:
            if req.get("op") == "encode":
                resp = {"id": req.get("id"), "ids": tok.encode(req.get("text", ""), parse_special=False)}
            elif req.get("op") == "decode":
                resp = {"id": req.get("id"), "text": tok.decode(req.get("ids", []))}
            else:
                resp = {"id": req.get("id"), "error": f"unknown op {req.get('op')!r}"}
        except Exception as exc:  # keep the sidecar alive across bad requests
            resp = {"id": req.get("id"), "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
