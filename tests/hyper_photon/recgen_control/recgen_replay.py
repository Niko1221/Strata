"""Deterministic recurrence experiment. Python 3.10+, standard library only."""
import csv
import platform
import statistics
import sys
import time
from pathlib import Path

N = 256
D = 256                    # integer ticks per state unit
CHUNKS = tuple(D * ((17 * g + 5) % 23 - 11) for g in range(N))
PERIODS = (1, 2, 4, 8, 16, 32)
REPEATS, BATCH = 21, 4
START = (0, 0)
ROOT = Path(__file__).resolve().parent


def step(state, z):
    """A joint transition (KV, U), with both coordinates in integer ticks."""
    kv, _ = state
    return kv + z, kv - z


def dist(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def replay(s):
    state = START
    for j in range(s):
        state = step(state, CHUNKS[j])
    return state


def run(k, *, check=False, last_only=False):
    """Every approximate update executes. Refresh after s updates if s < N."""
    state = ref = START
    pre = post = replayed = refreshes = 0
    for s, chunk in enumerate(CHUNKS, 1):
        before = state
        state = step(before, chunk + 1)
        if check:
            ref = step(ref, chunk)
            assert dist(step(before, chunk), state) == 1
            if not last_only:
                assert dist(ref, state) == (s - 1) % k + 1
        if s % k == 0 and s < N:
            if check:
                pre = max(pre, dist(ref, state))
            if last_only:
                state = step(before, chunk)
                replayed += 1
            else:
                state = replay(s)
                replayed += s
            refreshes += 1
            if check:
                after = dist(ref, state)
                assert after == (refreshes * (k - 1) if last_only else 0)
                post = max(post, after)
    if check:
        m = (N - 1) // k
        assert m == refreshes
        assert replayed == (m if last_only else k * m * (m + 1) // 2)
        if not last_only:
            assert pre == k and post == 0 and dist(ref, state) == N - k * m
        else:
            assert dist(ref, state) == N - m
    return state, pre, post, replayed, refreshes


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain the numerical assertions")
    exact = {k: run(k, check=True) for k in PERIODS}
    latest = {k: run(k, check=True, last_only=True) for k in PERIODS}
    for k in PERIODS:
        for _ in range(2):
            assert run(k)[0] == exact[k][0]
    samples = []
    for r in range(REPEATS):
        shift = r % len(PERIODS)
        for k in PERIODS[shift:] + PERIODS[:shift]:
            start = time.perf_counter_ns()
            for _ in range(BATCH):
                state = run(k)[0]
            elapsed = time.perf_counter_ns() - start
            assert state == exact[k][0]
            samples.append(dict(period=k, repeat=r + 1, batch=BATCH, chunks=N, elapsed_ns=elapsed))
    results = []
    for k in PERIODS:
        _, pre, post, count, m = exact[k]
        elapsed = [r["elapsed_ns"] for r in samples if r["period"] == k]
        latency = statistics.median(elapsed) / (BATCH * N * 1000)
        results.append(dict(period=k, chunks=N, delta=1/D, refreshes=m,
                            replayed_chunks=count, bound=k/D, max_pre=pre/D, max_post=post/D,
                            last_only_max_post=latest[k][2]/D, median_us_per_chunk=f"{latency:.6f}"))
    write_csv("results.csv", results)
    write_csv("timings.csv", samples)
    print(platform.python_implementation(), sys.version.split()[0], platform.system(), platform.machine())
    print((ROOT / "results.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
