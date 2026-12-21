"""Compare native NemoChonk outputs and checkpoints on one GPU.

Run on one GPU. No model is downloaded. Use --reference to include an
unmodified ncsy executable. The two processes never share the device.
"""
import argparse
import contextlib
import json
from pathlib import Path
import subprocess
import sys


@contextlib.contextmanager
def engine(exe, args, cache):
    command = [str(exe), "--serve", "--model", str(args.model),
               "--ctx", str(args.ctx), "--prefix-cache", str(int(cache))]
    if args.ram_gib is not None:
        command += ["--ram-gib", str(args.ram_gib)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as p:
        try:
            for line in p.stdout:
                if line.startswith("INFO "):
                    if "mtp=0" not in line.split():
                        raise RuntimeError(line.strip())
                    print(line.strip(), flush=True)
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError("engine exited before READY")
            yield p
        finally:
            if p.poll() is None:
                try:
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                except BrokenPipeError:
                    pass
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
            if p.wait() != 0 and sys.exc_info()[0] is None:
                raise RuntimeError(f"engine exited with {p.returncode}")


def generate(p, tokens, length, temp=0, prefill=False, cancel=False):
    csv = ",".join(map(str, tokens))
    p.stdin.write(f"GEN {length} temperature={temp} seed=42 prefill={int(prefill)} {csv}\n")
    p.stdin.flush()
    output = []
    for line in p.stdout:
        f = line.split()
        if line.startswith("ERR "):
            raise RuntimeError(line.strip())
        if line.startswith("T "):
            output.append(int(f[1]))
            if cancel and len(output) == 3:
                p.stdin.write("STOP\n")
                p.stdin.flush()
        if line.startswith("DONE "):
            if len(output) != int(f[1]) or int(f[2]) != len(tokens) or len(output) > length:
                raise RuntimeError(line.strip())
            return dict(output=output, finish=f[5], accepted=int(f[6]), drafted=int(f[7]), reused=int(f[8]))
    raise RuntimeError("engine closed during a request")


def cancel_and_resume(p, samples, expected):
    _, tokens, length, _ = next(c for c in samples if c[0] == "small")
    stopped = generate(p, tokens, 128, cancel=True)
    if stopped["finish"] != "stopped":
        raise RuntimeError("STOP was not honored")
    resumed = generate(p, tokens, length)
    print(json.dumps({"cancelled": stopped, "after_stop": resumed}), flush=True)
    if (resumed["output"], resumed["finish"]) != expected:
        raise RuntimeError("state diverged after STOP")


def cases(args):
    # The low IDs are Tekken v15 control tokens. The others are text IDs.
    text = [75588, 203731, 90876, 28418, 1318, 1051, 14479, 22463, 1389, 1770, 103321, 2886]
    def prompt(n):
        return [1, 3] + (text * (n // len(text) + 1))[:n - 3] + [4]
    prompt_a, prompt_b = prompt(71), prompt(93)
    prompt_b[2] = 1045
    return [
        ("one", [1], 1, {}),
        ("two", [1, 3], 5, {}),
        ("three", [1, 3, 75588], 7, {}),
        ("tail", prompt(31), 2, {}),
        ("small", prompt_a, 39, {}),
        ("continuation", prompt_a + [1007, 1011, 1003], 32, {}),
        ("different", prompt_b, 27, {}),
        ("revisit", prompt_a + [1123, 1888, 2001], 31, {}),
        ("sample", prompt_b, 17, {"temp": 0.7}),
        ("after_sample", prompt_b + [1748, 1453], 28, {}),
        ("warm", prompt_a, 0, {"prefill": True}),
        ("after_warm", prompt_a + [1111], 30, {}),
        ("dense_to_sparse", prompt(2047), 35, {}),
        ("chunk_tail", prompt(2049), 32, {}),
        ("longer", prompt(4097), 29, {}),
        ("ctx_boundary", prompt(args.ctx - 2), 8, {}),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=4352)
    parser.add_argument("--ram-gib", type=float)
    opts = parser.parse_args()
    if opts.ctx < 4130:
        parser.error("the boundary tests need --ctx >= 4130")
    arms = [("plain", opts.exe)]
    if opts.reference:
        arms.insert(0, ("upstream", opts.reference))
    ref = {}
    for arm, exe in arms:
        with engine(exe, opts, True) as p:
            for name, tokens, length, kw in cases(opts):
                # Measure after_sample with fresh state on each executable.
                if name == "after_sample":
                    generate(p, [1], 1)
                record = generate(p, tokens, length, **kw)
                print(json.dumps({"arm": arm, "name": name, **record}), flush=True)
                expected = ref.setdefault(name, (record["output"], record["finish"]))
                if expected != (record["output"], record["finish"]):
                    raise RuntimeError(f"{arm} {name}: output IDs or finish reason differ from {arms[0][0]}")
                if record["accepted"] or record["drafted"]:
                    raise RuntimeError(f"{name}: unexpected draft")
                if name in ("continuation", "after_warm") and record["reused"] != 71:
                    raise RuntimeError(f"{name}: missed a compatible prefix")
                if name in ("revisit", "after_sample") and record["reused"]:
                    raise RuntimeError(f"{name}: reused stale state")
            cancel_and_resume(p, cases(opts), ref["small"])
        print(arm, "passed", len(ref), "cases", flush=True)


if __name__ == "__main__":
    main()
