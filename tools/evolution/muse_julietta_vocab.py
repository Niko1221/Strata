"""Check exact token IDs and merge tables before sharing a Julietta proposal file."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from muse_q8_experts import GgufHeader, _Stream
from muse_weight_io import model_io


def tokenizer(records):
    result = {}
    for key, raw in records:
        if not key.startswith("tokenizer."):
            continue
        if key in result:
            raise ValueError(f"duplicate tokenizer record {key}")
        result[key] = hashlib.sha256(raw).hexdigest()
    for key in ("model", "tokens", "merges"):
        if "tokenizer.ggml." + key not in result:
            raise ValueError(f"missing tokenizer.ggml.{key}")
    return result


def compare(reference, target):
    a = tokenizer(reference)
    b = tokenizer(target)
    mismatch = [key for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)]
    return {"exact": not mismatch, "mismatch": mismatch, "reference": a, "target": b}


def read(path):
    if path.suffix.lower() != ".gguf":
        raise ValueError("only completed GGUF files are accepted")
    with ExitStack() as stack:
        source = _Stream(stack, path, 96)
        header = GgufHeader(path, reader=source)
    return header.records


@model_io()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="GGUF used to build the draft corpus")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    report = compare(read(args.reference), read(args.target))
    print(json.dumps(report, indent=2))
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
