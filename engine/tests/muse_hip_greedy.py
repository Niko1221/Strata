"""Compare target-only and draft-enabled greedy tokens via strata-glimmer CLI.

STATUS: Unintegrated staged HIP harness awaiting external PR #60 rebase onto
strata-glimmer. Currently exercises the unified strata-glimmer CLI contract
(--ids, --max-tokens, --capacity, --kv, --draft, and `ids:` output parsing).
"""
import argparse
import os
from pathlib import Path
import re
import subprocess


def run(args, ids_text, use_draft):
    command = [
        str(args.binary),
        "--model", str(args.model),
        "--kv", args.kv,
        "--capacity", "8192",
        "--temp", "0.0",
        "--max-tokens", "33",
        "--ids", ids_text,
    ]
    if use_draft:
        command.extend(["--draft", str(args.draft)])
    env = dict(os.environ)
    env.setdefault("GLIMMER_PREFILL_CHUNK", "256")
    output = subprocess.check_output(command, text=True, env=env)
    match = re.search(r"^ids:\s*([0-9]+(?:\s+[0-9]+)*)\s*$", output, re.M)
    if not match:
        raise ValueError("missing or malformed `ids:` output line")
    ids = [int(tok) for tok in match.group(1).split()]
    if not 1 <= len(ids) <= 33:
        raise ValueError(f"unexpected decode length: expected 1..33 tokens (EOS/EOT may end early), got {len(ids)}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("prompt", type=Path, help="comma-separated token IDs, e.g. a real prompt")
    parser.add_argument("--kv", default="q8_0")
    parser.add_argument("--boundary", action="store_true")
    args = parser.parse_args()
    ids = [tok.strip() for tok in args.prompt.read_text(encoding="utf-8").strip().split(",") if tok.strip()]
    if args.boundary:
        if len(ids) < 2:
            parser.error("need at least two prompt tokens")
        ids = ids[:1] + (ids[1:] * 2046)[:2046]
    ids_text = ",".join(ids)
    plain = run(args, ids_text, use_draft=False)
    checked = run(args, ids_text, use_draft=True)
    if checked != plain:
        i = next(idx for idx, pair in enumerate(zip(plain, checked)) if pair[0] != pair[1])
        raise ValueError(f"draft mismatch at position {i}: {checked[i]} != {plain[i]}")
    print(f"draft matched {len(plain)} tokens")


if __name__ == "__main__":
    main()
