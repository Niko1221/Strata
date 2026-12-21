"""Check fixed greedy references and DFlash counters on the gfx1030 Q4_K pack."""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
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


def check(args, cases, draft):
    cmd = [
        str(args.binary), "--serve", "--model", str(args.model), "--capacity", "131072",
        "--kv", "q8", "--chunk", "128", "--tier-hot", "38", "--tier-slots", "4",
    ]
    if draft:
        cmd.extend(["--draft", str(args.draft), "--draft-tokens", "4"])
    env = dict(os.environ, MUSE_HOST_EMBED="1", MUSE_HIP_Q4="1", OMP_NUM_THREADS="12")
    with subprocess.Popen(cmd, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        lines = _start_reader(proc.stdout)
        try:
            ready_deadline = time.monotonic() + args.ready_timeout
            while True:
                line = _readline_deadline(lines, ready_deadline, "READY")
                if line.startswith("INFO "):
                    continue
                if line.startswith("READY 131072 "):
                    break
                raise RuntimeError(f"engine did not start cleanly: {line.rstrip()}")
            for case in cases:
                prompt = ",".join(map(str, case["ids"]))
                n = len(case["tokens"])
                print(f"GEN {n} temperature=0 ignore_eos=1 cache_prompt=0 {prompt}", file=proc.stdin, flush=True)
                tokens = []
                req_deadline = time.monotonic() + args.request_timeout
                while True:
                    line = _readline_deadline(lines, req_deadline, "DONE")
                    fields = line.split()
                    if line.startswith("T "):
                        tokens.append(int(fields[1]))
                    elif line.startswith("DONE "):
                        if len(fields) != 16:
                            raise ValueError(f"expected 16-field DONE record, got {len(fields)}: {line.rstrip()}")
                        prompt_n = int(fields[2])
                        cached_n = int(fields[8])
                        fresh_n = int(fields[14])
                        if cached_n < 0 or fresh_n < 0 or cached_n + fresh_n != prompt_n:
                            raise ValueError(
                                f"invalid cache counters: cached={cached_n} fresh={fresh_n} prompt={prompt_n}"
                            )
                        break
                    elif not line.startswith(("PP ", "RESUME ")):
                        raise RuntimeError(line.rstrip())
                name = case["case"]
                if tokens != case["tokens"] or fields[5] != "length":
                    raise ValueError(f"{name}: greedy output mismatch")
                counts = tuple(map(int, fields[6:8]))
                expected = (case["accepted"], case["proposed"]) if draft else (0, 0)
                print(f"{name}: matched {n} tokens, accepted/proposed {counts}", flush=True)
                if counts != expected:
                    raise ValueError(f"{name}: expected accepted/proposed {expected}")
            print("QUIT", file=proc.stdin, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=15):
                raise RuntimeError("engine did not exit cleanly")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "draft"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--ready-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=180.0)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("greedy.json").read_text(encoding="utf-8"))
    for draft in (False, True):
        check(args, cases, draft)
