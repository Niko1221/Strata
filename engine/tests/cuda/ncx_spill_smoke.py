"""GPU integration check. Run with python3 ncx_spill_smoke.py /path/to/ncx /path/to/model.strata [--dmtp5 PACK]."""
import argparse
import queue
import subprocess
import tempfile
import threading
from pathlib import Path


def exercise(args, root, requests, cap):
    outputs = []
    cmd = [args.ncx, "serve", "--model", args.model, "--ctx", str(args.ctx),
           "--conversation-cache-mib", "1", "--conversation-cache-slots", "1",
           "--conversation-cache-min-tokens", "1024", "--conversation-spill-dir", root,
           "--conversation-spill-mib", str(cap), "--conversation-spill-persist",
           "--conversation-spill-idle-s", "0"]
    if args.dmtp5:
        cmd.extend(["--dmtp5", args.dmtp5])
    # Inherit stderr so verbose engine diagnostics cannot fill an unread pipe.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, universal_newlines=True) as proc:
        lines = queue.Queue()

        def read():
            for line in proc.stdout:
                lines.put(line.strip())
            lines.put(None)

        def until(tag):
            result = []
            while True:
                line = lines.get(timeout=args.timeout)
                if line is None or line.startswith("ERR"):
                    raise RuntimeError("expected {}, got {!r}".format(tag, line))
                result.append(line)
                if line.startswith(tag + " "):
                    return result

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            until("READY")
            for ids, expected in requests:
                proc.stdin.write("GEN 4 temperature=0 " + ",".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                reply = until("DONE")
                done = reply[-1].split()
                reused = int(done[8])
                tokens = [int(line.split()[1]) for line in reply if line.startswith("T ")]
                if not tokens or len(tokens) != int(done[1]) or int(done[2]) != len(ids):
                    raise RuntimeError("unexpected generation: {}".format(reply))
                outputs.append(tokens)
                print("prompt={} reused={} prefill_ms={} tokens={}".format(len(ids), reused, done[3], tokens), flush=True)
                if reused != expected or (expected and "RESUME {}".format(expected) not in reply):
                    raise RuntimeError("expected {} reused tokens, got {}".format(expected, reply))
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=args.timeout):
                raise RuntimeError("ncx exited with {}".format(proc.returncode))
        finally:
            if proc.poll() is None:
                proc.kill()
            reader.join(timeout=5)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ncx")
    parser.add_argument("model")
    parser.add_argument("--dmtp5")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    a = [100 + i % 2000 for i in range(6000)]
    b = list(range(9000, 9200))
    with tempfile.TemporaryDirectory(prefix="ncx-spill-") as root:
        baseline = exercise(args, root, [(a, 0), (b, 0), (a + [42], 0), (b, 0), (a + [42, 43], 0)], 0)
        if list(Path(root).rglob("*.bin")):
            raise RuntimeError("disabled spill wrote a snapshot")
        switched = exercise(args, root, [(a, 0), (b, 0), (a + [42], len(a))], 1024)
        restarted = exercise(args, root, [(a + [42, 43], len(a) + 1)], 1024)
        if switched != baseline[:3] or restarted[0] != baseline[4]:
            raise RuntimeError("greedy output differs: baseline={} switched={} restarted={}".format(
                baseline, switched, restarted))
    print("NCX spill disable, eviction, restore and restart passed")


if __name__ == "__main__":
    main()
