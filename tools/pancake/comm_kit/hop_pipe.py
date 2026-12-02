#!/usr/bin/env python3
"""hop_pipe.py - what the server <-> engine pipe costs, one TSV row per number (LEADS.md Part Z, MOD_PLAN.md "Product health 2026-12-01", spec 800).

No engine, no GPU, no model.  A child process stands in for the engine and speaks the engine's pipe in the SERVER'S OWN way (text mode, utf-8,
bufsize=1, `for line in proc.stdout`, as terminal/serve/server.py StrataEngine does), so the numbers are the cost of the hop itself.

    python3 hop_pipe.py [--n 20000] [--sizes 64,1024,102400,614400] [--child python|cat] [--out hop_pipe.tsv]

Rows: hop, metric, value, unit, n, note.
  pipe_rtt      parent writes one line + flush, the child echoes a short line + flush, the parent reads it: the round trip, by size of the line sent
                (a GEN line of a 100k-token prompt is about 600 kB: the id list as text)
  pump_queue    the same but the parent reads in a thread that puts each line into queue.Queue and the caller gets it (the server's _pump -> lines.get)
  burst         the child writes B lines in one flush (a window's tokens); per-line cost in the parent (reader loop only, and with the queue hop)
  cpu           parent CPU time per line for the burst case (process_time), in us
  --child cat   (Linux only) a real `cat` as the echo, so the child is not Python.
Run on an idle machine; on the box run it with nothing else running.  The Windows PC numbers are NOT the box's: label them.
"""
from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time

ECHO = r'''
import sys
for l in sys.stdin:
    if l.startswith("BURST"):
        k = int(l.split()[1])
        sys.stdout.write("".join("T %d\n" % i for i in range(k)) + "DONE\n")
        sys.stdout.flush()
        continue
    sys.stdout.write("T 1\n")
    sys.stdout.flush()
'''


def spawn(child: str) -> subprocess.Popen:
    cmd = ["cat"] if child == "cat" else [sys.executable, "-u", "-c", ECHO]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)


def row(out, metric: str, value: float, unit: str, n: int, note: str = "") -> None:
    out.write(f"pipe\t{metric}\t{value:.3f}\t{unit}\t{n}\t{note}\n")
    out.flush()


def rtt(proc, size: int, n: int) -> float:
    line = ("x" * max(0, size - 1)) + "\n"
    w, r = proc.stdin, proc.stdout
    for _ in range(min(50, n)):
        w.write(line); w.flush(); r.readline()
    t0 = time.perf_counter()
    for _ in range(n):
        w.write(line)
        w.flush()
        r.readline()
    return (time.perf_counter() - t0) / n * 1e6


def pump_rtt(proc, size: int, n: int) -> float:
    q: queue.Queue = queue.Queue()

    def pump():
        for line in proc.stdout:
            q.put(line)
        q.put(None)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    line = ("x" * max(0, size - 1)) + "\n"
    w = proc.stdin
    for _ in range(min(50, n)):
        w.write(line); w.flush(); q.get()
    t0 = time.perf_counter()
    for _ in range(n):
        w.write(line)
        w.flush()
        q.get()
    us = (time.perf_counter() - t0) / n * 1e6
    return us


def burst(child: str, k: int, rounds: int, use_queue: bool) -> tuple[float, float]:
    """(wall us per line from the BURST request to the DONE, parent CPU us per line)."""
    proc = spawn(child)
    try:
        if child == "cat":
            return float("nan"), float("nan")
        q: queue.Queue = queue.Queue()
        if use_queue:
            def pump():
                for line in proc.stdout:
                    q.put(line)
            threading.Thread(target=pump, daemon=True).start()
        w, r = proc.stdin, proc.stdout
        def one():
            w.write(f"BURST {k}\n"); w.flush()
            if use_queue:
                while True:
                    line = q.get()
                    if line.startswith("DONE"):
                        break
                    if line.startswith("T "):
                        int(line[2:])
            else:
                for line in r:
                    if line.startswith("DONE"):
                        break
                    if line.startswith("T "):
                        int(line[2:])
        for _ in range(20):
            one()
        c0, t0 = time.process_time(), time.perf_counter()
        for _ in range(rounds):
            one()
        wall = (time.perf_counter() - t0) / (rounds * k) * 1e6
        cpu = (time.process_time() - c0) / (rounds * k) * 1e6
        return wall, cpu
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.kill()
        proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--sizes", default="64,1024,102400,614400")
    ap.add_argument("--child", choices=("python", "cat"), default="python")
    ap.add_argument("--bursts", default="1,3,5,16", help="lines per window flush")
    ap.add_argument("--out", default="-")
    a = ap.parse_args()
    out = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8", newline="\n")
    out.write("hop\tmetric\tvalue\tunit\tn\tnote\n")
    for size in [int(s) for s in a.sizes.split(",") if s]:
        n = max(200, a.n if size <= 1024 else a.n // max(1, size // 1024))
        proc = spawn(a.child)
        try:
            row(out, f"pipe_rtt_{size}B", rtt(proc, size, n), "us", n, f"child={a.child}, line of {size} bytes, text mode bufsize=1")
        finally:
            proc.kill(); proc.wait()
        proc = spawn(a.child)
        try:
            row(out, f"pump_queue_rtt_{size}B", pump_rtt(proc, size, n), "us", n, f"child={a.child}, reader thread + queue.Queue as the server's _pump")
        finally:
            proc.kill(); proc.wait()
    for k in [int(b) for b in a.bursts.split(",") if b]:
        rounds = max(100, a.n // 10)
        w1, c1 = burst(a.child, k, rounds, False)
        w2, c2 = burst("python", k, rounds, True) if a.child == "python" else (float("nan"), float("nan"))
        row(out, f"burst{k}_per_line_wall", w1, "us", rounds * k, "request to DONE / lines, reader loop only (child's own work included)")
        row(out, f"burst{k}_per_line_cpu", c1, "us", rounds * k, "parent process_time per line, reader loop only")
        row(out, f"burst{k}_queue_per_line_wall", w2, "us", rounds * k, "with the reader thread + queue.Queue hop")
        row(out, f"burst{k}_queue_per_line_cpu", c2, "us", rounds * k, "parent process_time per line with the queue hop")
    if out is not sys.stdout:
        out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
