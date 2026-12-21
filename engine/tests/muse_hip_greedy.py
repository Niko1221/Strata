"""Compare target and verified tokens, including a partial final block. Uses one GPU."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def run(args, prompt, draft):
    command = [args.binary, "--model", args.model, "--kv", args.kv, "--ctx", "8192",
               "--chunk", "256", "--tier-hot", str(args.hot), "--ids-file", prompt, "--n", "33"]
    if draft:
        command.extend(["--dflash", args.draft, "--draft-tokens", str(draft)])
    output = subprocess.check_output(command, text=True,
                                     env=dict(os.environ, MUSE_HOST_EMBED="1", MUSE_HIP_Q4="1"))
    ids = list(map(int, re.search(r"^gen:([ 0-9]+)$", output, re.M)[1].split()))
    if len(ids) != 33:
        raise ValueError("short decode")
    if draft:
        stats = re.search(r"dflash proposed=(\d+) accepted=(\d+)", output)
        if not stats or not 0 <= int(stats[2]) <= int(stats[1]) or not int(stats[1]):
            raise ValueError("invalid speculation counters")
        print(stats[0])
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("prompt", type=Path, help="comma-separated token IDs, e.g. a real prompt from llama.cpp")
    parser.add_argument("--hot", type=int, default=40)
    parser.add_argument("--kv", default="q8")
    parser.add_argument("--boundary", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as path:
        prompt = args.prompt
        if args.boundary:
            ids = prompt.read_text().strip().split(",")
            if len(ids) < 2:
                parser.error("need at least two prompt tokens")
            prompt = Path(path) / "boundary.ids"
            prompt.write_text(",".join(ids[:1] + (ids[1:] * 2046)[:2046]))
        plain = run(args, prompt, 0)
        for draft in [1, 4, 15]:
            checked = run(args, prompt, draft)
            if checked != plain:
                i = next(i for i, pair in enumerate(zip(plain, checked)) if pair[0] != pair[1])
                raise ValueError(f"draft length {draft}, position {i}: {checked[i]} != {plain[i]}")
            print(f"draft length {draft} matched {len(plain)} tokens")


if __name__ == "__main__":
    main()
