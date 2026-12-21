"""Compare target-only and draft-enabled greedy tokens on the HIP serve path."""
import argparse
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time


def _start_reader(stream):
    lines = queue.Queue()

    def _pump():
        try:
            for line in stream:
                lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=_pump, daemon=True).start()
    return lines


def _readline_deadline(lines, deadline, what):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"timed out waiting for {what}")
    try:
        line = lines.get(timeout=remaining)
    except queue.Empty as exc:
        raise TimeoutError(f"timed out waiting for {what}") from exc
    if line is None:
        raise RuntimeError(f"engine exited before {what}")
    return line


def run(args, prompt, draft):
    command = [
        str(args.binary), "--serve", "--model", str(args.model), "--kv", args.kv,
        "--capacity", str(args.capacity), "--chunk", str(args.chunk), "--tier-hot", str(args.hot),
    ]
    if draft:
        command.extend(["--draft", str(args.draft), "--draft-tokens", str(draft)])
    tokens = ",".join(str(int(i)) for i in prompt.read_text(encoding="utf-8").strip().split(",") if i.strip())
    if not tokens:
        raise ValueError("prompt file contains no token IDs")
    ids = []
    env = dict(os.environ, MUSE_HOST_EMBED="1", MUSE_HIP_Q4="1")
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        lines = _start_reader(proc.stdout)
        try:
            ready_deadline = time.monotonic() + args.ready_timeout
            while True:
                line = _readline_deadline(lines, ready_deadline, "READY")
                if line.startswith("INFO "):
                    continue
                if line.startswith(f"READY {args.capacity} "):
                    break
                raise RuntimeError(f"unexpected startup line: {line.rstrip()}")
            print(f"GEN 33 temperature=0 ignore_eos=1 {tokens}", file=proc.stdin, flush=True)
            req_deadline = time.monotonic() + args.request_timeout
            while True:
                line = _readline_deadline(lines, req_deadline, "DONE")
                fields = line.split()
                if line.startswith("T "):
                    ids.append(int(fields[1]))
                elif line.startswith("DONE "):
                    if len(fields) != 16:
                        raise ValueError(f"expected 16-field DONE record, got {len(fields)}: {line.rstrip()}")
                    if len(ids) != 33 or fields[1] != "33" or fields[5] != "length":
                        raise ValueError(f"short decode: {line.rstrip()}")
                    prompt_n = int(fields[2])
                    accepted, proposed, cached_n = map(int, fields[6:9])
                    fresh_n = int(fields[14])
                    if not 0 <= accepted <= proposed or bool(proposed) != bool(draft):
                        raise ValueError(f"invalid speculation counters: {accepted}/{proposed}")
                    if cached_n < 0 or fresh_n < 0 or cached_n + fresh_n != prompt_n:
                        raise ValueError(f"invalid cache counters: cached={cached_n} fresh={fresh_n} prompt={prompt_n}")
                    print(f"draft={draft} accepted={accepted} proposed={proposed}", flush=True)
                    break
                elif not line.startswith(("PP ", "RESUME ")):
                    raise RuntimeError(line.rstrip())
            print("QUIT", file=proc.stdin, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=15):
                raise RuntimeError("engine failed to exit cleanly")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("prompt", type=Path, help="comma-separated token IDs")
    parser.add_argument("--hot", type=int, default=40)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--kv", default="q8_0")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--ready-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=180.0)
    args = parser.parse_args()
    prompt = args.prompt
    with tempfile.TemporaryDirectory() as td:
        if args.boundary:
            ids = [tok.strip() for tok in prompt.read_text(encoding="utf-8").strip().split(",") if tok.strip()]
            if len(ids) < 2:
                parser.error("need at least two prompt tokens")
            prompt = Path(td) / "boundary.txt"
            prompt.write_text(",".join(ids[:1] + (ids[1:] * 2046)[:2046]), encoding="utf-8")
        plain = run(args, prompt, draft=0)
        for k in (1, 4, 15):
            checked = run(args, prompt, draft=k)
            if checked != plain:
                i = next(idx for idx, pair in enumerate(zip(plain, checked)) if pair[0] != pair[1])
                raise ValueError(f"draft k={k} mismatch at position {i}: {checked[i]} != {plain[i]}")
            print(f"draft k={k} matched {len(plain)} tokens")


if __name__ == "__main__":
    main()
