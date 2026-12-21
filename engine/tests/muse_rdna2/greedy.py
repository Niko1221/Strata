"""Check fixed greedy references and DFlash counters on the gfx1030 Q4_K pack."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def check(args, cases, draft):
    cmd = [args.binary, "--serve", "--model", args.model, "--capacity", "131072",
           "--kv", "q8", "--chunk", "128", "--tier-hot", "38", "--tier-slots", "4"]
    if draft:
        cmd.extend(["--draft", args.draft, "--draft-tokens", "4"])
    env = dict(os.environ, MUSE_HOST_EMBED="1", MUSE_HIP_Q4="1", OMP_NUM_THREADS="12")
    with subprocess.Popen(cmd, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            if not proc.stdout.readline().startswith("READY 131072 "):
                raise RuntimeError("engine did not start")
            for case in cases:
                prompt = ",".join(map(str, case["ids"]))
                n = len(case["tokens"])
                print(f"GEN {n} temperature=0 ignore_eos=1 cache_prompt=0 {prompt}", file=proc.stdin, flush=True)
                tokens = []
                for line in proc.stdout:
                    fields = line.split()
                    if line.startswith("T "):
                        tokens.append(int(fields[1]))
                    elif line.startswith("DONE "):
                        break
                    elif not line.startswith("PP "):
                        raise RuntimeError(line)
                else:
                    raise RuntimeError("missing DONE")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "draft"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("greedy.json").read_text())
    for draft in (False, True):
        check(args, cases, draft)
