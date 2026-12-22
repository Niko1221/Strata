#!/usr/bin/env python3
"""Step 1: download the Xing4.0-29B-A4B HF weights (BF16, 24 files, ~58 GiB).

    python3 10_download.py [--out /data/xing4/pipeline/hf] [--source modelscope|hf]

ModelScope is the fast mirror here (the 2026-12-16 pull used it); --source hf
switches to HuggingFace. Idempotent: an existing complete snapshot is only
verified, not re-downloaded.
"""
import argparse
import os
import subprocess
import sys

MODEL_ID = "XingChen-AGI/Xing4.0-29B-A4B"
EXPECT_FILES = 24          # 12 safetensors shards + config/index/tokenizer etc.
KEY_FILES = ("config.json", "tokenizer.model", "chat_template.jinja")


def have_it(out_dir: str) -> bool:
    """True when the snapshot looks complete (shard count + key files)."""
    d = os.path.join(out_dir, "Xing4.0-29B-A4B")
    if not os.path.isdir(d):
        return False
    shards = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    keys_ok = all(os.path.isfile(os.path.join(d, k)) for k in KEY_FILES)
    return len(shards) == 12 and keys_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/xing4/pipeline/hf")
    ap.add_argument("--source", choices=("modelscope", "hf"), default="modelscope")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if have_it(args.out):
        d = os.path.join(args.out, "Xing4.0-29B-A4B")
        n = len([f for f in os.listdir(d) if not f.startswith(".")])
        print(f"[download] already complete: {d} ({n} files), nothing to do")
        return 0

    if args.source == "modelscope":
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError:
            print("[download] pip install modelscope first", file=sys.stderr)
            return 2
        path = snapshot_download(MODEL_ID, cache_dir=args.out)
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print("[download] pip install huggingface_hub first", file=sys.stderr)
            return 2
        path = snapshot_download(MODEL_ID, cache_dir=args.out)

    n = len([f for f in os.listdir(path) if not f.startswith(".")])
    shards = len([f for f in os.listdir(path) if f.endswith(".safetensors")])
    print(f"[download] {path}: {n} files, {shards} shards")
    if shards != 12:
        print(f"[download] WARN: expected 12 shards, got {shards}; re-run to resume", file=sys.stderr)
        return 1
    size_gib = 0.0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                size_gib += os.path.getsize(os.path.join(root, f)) / (1 << 30)
            except OSError:
                pass
    print(f"[download] total {size_gib:.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
