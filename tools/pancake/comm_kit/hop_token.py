#!/usr/bin/env python3
"""hop_token.py - the engine -> client token path through the REAL server code, one TSV row per number (LEADS.md Part Z, spec 800).

A fake engine process (this file with --child) prints the engine's wire format (T <id> lines, one flush per window, then DONE) at a set
window rate, and a real `serve.server.StrataEngine` (its reader thread `_pump`, the line queue and `generate()`) reads it.  The child
stamps every token with time.monotonic_ns() when it flushes; the parent stamps when `generate()` yields it: the difference is the cost of
pipe + reader thread + queue + generator.  No GPU, no model.

    python3 hop_token.py [--tokens 600] [--window-ms 30] [--per-window 3] [--repeat 3] [--out hop_token.tsv]   (run from anywhere)

Rows: hop, metric, value, unit, n, note.   latency_* = flush to yield; cpu_per_token = parent process_time / token; window_overhead_share =
mean latency of the LAST token of a window (what the client waits for) over the window length.
The monotonic clock is system-wide on Linux and Windows, so the two processes compare directly.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

CHILD = r'''
import sys, time
args = sys.argv[1:]
stamps = args[args.index("--stamps") + 1]
window = float(args[args.index("--window-ms") + 1]) / 1000.0
per = int(args[args.index("--per-window") + 1])
print("INFO engine=0.1.39", flush=True)
print("READY 4096 stop", flush=True)
for l in sys.stdin:
    l = l.strip()
    if l == "QUIT":
        break
    if not l.startswith("GEN "):
        continue
    f = l.split()
    max_new = int(f[1])
    sent, out = [], 0
    nxt = time.monotonic()
    while out < max_new:
        nxt += window
        d = nxt - time.monotonic()
        if d > 0:
            time.sleep(d)
        k = min(per, max_new - out)
        t = time.monotonic_ns()
        sys.stdout.write("".join("T %d\n" % (65 + (out + i) % 26) for i in range(k)))
        sys.stdout.flush()
        sent += [t] * k
        out += k
    print("DONE %d 10 5.0 %.1f length 0 0 0" % (out, out * window * 1000), flush=True)
    with open(stamps, "w") as g:
        g.write("\n".join(str(x) for x in sent))
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=600)
    ap.add_argument("--window-ms", type=float, default=30.0)
    ap.add_argument("--per-window", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="-")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[3]
    for cand in (root / "terminal", root):
        if (cand / "serve" / "server.py").exists():
            sys.path.insert(0, str(cand))
            break
    import serve.server as server
    from serve.server import StrataEngine

    out = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8", newline="\n")
    out.write("hop\tmetric\tvalue\tunit\tn\tnote\n")
    tmp = tempfile.TemporaryDirectory()
    script = Path(tmp.name) / "fake_engine.py"
    script.write_text(CHILD, encoding="utf-8")
    stamps = Path(tmp.name) / "stamps.txt"
    real = server.subprocess.Popen
    extra = ["--stamps", str(stamps), "--window-ms", str(a.window_ms), "--per-window", str(a.per_window)]
    patch = mock.patch.object(server.subprocess, "Popen",
                              lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:], *extra], **kw))
    patch.start()
    engine = None
    try:
        engine = StrataEngine("strata", [])
        engine.silence_s = 20
        lat, last_lat, cpu = [], [], []
        for rep in range(a.repeat):
            recv = []
            if stamps.exists():
                stamps.unlink()
            c0 = time.process_time()
            for tok in engine.generate([1, 2, 3, 4], a.tokens, {}, threading.Event()):
                if isinstance(tok, int):
                    recv.append(time.monotonic_ns())
            c1 = time.process_time()
            sent = []
            for _ in range(60):                               # the child writes its stamps right after DONE
                time.sleep(0.05)
                if stamps.exists():
                    sent = [int(x) for x in stamps.read_text().split()]
                    if len(sent) == len(recv):
                        break
            if len(sent) != len(recv):
                out.write(f"token\terror\t0\t-\t0\tsent {len(sent)} received {len(recv)}\n")
                continue
            d = [(r - s) / 1000.0 for r, s in zip(recv, sent)]
            lat += d
            last_lat += [d[i] for i in range(len(d)) if (i + 1) % a.per_window == 0 or i == len(d) - 1]
            cpu.append((c1 - c0) / max(1, len(recv)) * 1e6)
        note = f"real StrataEngine reader+queue+generate; window {a.window_ms} ms, {a.per_window} tokens per flush; {sys.platform}"
        if lat:
            lat.sort()
            n = len(lat)
            rows = [("latency_mean", statistics.fmean(lat), "us"), ("latency_p50", lat[n // 2], "us"),
                    ("latency_p99", lat[int(n * 0.99)], "us"), ("latency_max", lat[-1], "us"),
                    ("last_token_of_window_mean", statistics.fmean(last_lat), "us"),
                    ("cpu_per_token", statistics.fmean(cpu), "us"),
                    ("window_overhead_share", statistics.fmean(last_lat) / (a.window_ms * 1000.0) * 100.0, "percent")]
            for name, v, unit in rows:
                out.write(f"token\t{name}\t{v:.3f}\t{unit}\t{n}\t{note}\n")
    finally:
        try:
            if engine is not None:
                engine.unload()
        except Exception:                                     # noqa: BLE001
            pass
        patch.stop()
        tmp.cleanup()
        if out is not sys.stdout:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
