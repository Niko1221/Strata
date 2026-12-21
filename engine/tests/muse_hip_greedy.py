"""Compare target and verified tokens, including a partial final block. Uses one GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def run(args, prompt, draft):
    command = [args.binary, "--serve", "--model", args.model, "--kv", args.kv,
               "--capacity", str(args.capacity), "--chunk", str(args.chunk), "--tier-hot", str(args.hot)]
    if draft:
        command.extend(["--draft", args.draft, "--draft-tokens", str(draft)])
    tokens = ",".join(str(int(i)) for i in prompt.read_text().strip().split(","))
    ids = []
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, MUSE_HOST_EMBED="1", MUSE_HIP_Q4="1")) as proc:
        try:
            if not proc.stdout.readline().startswith(f"READY {args.capacity} "):
                raise RuntimeError("engine did not become ready")
            print(f"GEN 33 temperature=0 ignore_eos=1 {tokens}", file=proc.stdin, flush=True)
            for line in proc.stdout:
                fields = line.split()
                if line.startswith("T "):
                    ids.append(int(fields[1]))
                elif line.startswith("DONE "):
                    if len(ids) != 33 or fields[1] != "33" or fields[5] != "length":
                        raise ValueError("short decode")
                    accepted, proposed = map(int, fields[6:8])
                    if not 0 <= accepted <= proposed or bool(proposed) != bool(draft):
                        raise ValueError("invalid speculation counters")
                    break
                elif not line.startswith("PP "):
                    raise RuntimeError(line)
            else:
                raise RuntimeError("engine exited before DONE")
            print("QUIT", file=proc.stdin, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=15):
                raise RuntimeError("engine failed to exit cleanly")
        finally:
            if proc.poll() is None:
                proc.kill()
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("prompt", type=Path, help="comma-separated token IDs, e.g. a real prompt from llama.cpp")
    parser.add_argument("--hot", type=int, default=40)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=128)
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
