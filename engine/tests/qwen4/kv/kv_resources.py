"""Windows system memory samples for a native kv_parity.py campaign.

Start before the runner. Wait for READY, then launch the runner separately.
  python kv_resources.py watch TRACE.jsonl --stop STOP --gpus 0 1
After the runner exits, create STOP and wait for the monitor to exit.
  python kv_resources.py report RESULTS.jsonl PEAKS.jsonl TRACE.jsonl
Supply earlier traces too when RESULTS contains resumed arms. Use fresh names.
Verify NVML index to CUDA device mapping separately. These are system-wide
sampled peaks including other workloads, not engine allocations or guaranteed
maxima. Compare timestamps against the original logs. Keep all raw files.
Reports return 1 on incomplete sampling or failed/missing benchmark arms.
"""
import argparse
from bisect import bisect_left, bisect_right
import ctypes
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time


class Performance(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")
    ] + [(name, ctypes.c_uint32) for name in ("HandleCount", "ProcessCount", "ThreadCount")]


class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("total", "free", "used")]


def check(ok):
    if not ok:
        raise ValueError("invalid resource data")


class Windows:
    """One NVML session for the entire campaign. Never spawn nvidia-smi per sample."""

    def __init__(self, gpus):
        self.host = ctypes.WinDLL("psapi.dll", winmode=0x800).GetPerformanceInfo
        self.host.argtypes = [ctypes.POINTER(Performance), ctypes.c_uint32]
        self.lib = ctypes.CDLL("nvml.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        self.handles = {}
        check(self.lib.nvmlInit_v2() == 0)
        try:
            for index in gpus:
                handle = ctypes.c_void_p()
                check(self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)) == 0)
                self.handles[index] = handle
        except Exception:
            self.close()
            raise

    def close(self):
        check(self.lib.nvmlShutdown() == 0)

    def sample(self):
        p = Performance()
        p.cb = ctypes.sizeof(p)
        check(self.host(ctypes.byref(p), p.cb))
        result = {"physical": [p.PhysicalTotal * p.PageSize, p.PhysicalAvailable * p.PageSize],
                  "commit": [p.CommitLimit * p.PageSize, (p.CommitLimit - p.CommitTotal) * p.PageSize]}
        for gpu, handle in self.handles.items():
            m = Memory()
            check(self.lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(m)) == 0)
            result[f"gpu{gpu}"] = [m.total, m.free, m.used]
        return result


def validate(values, gpus):
    check(set(values) == {"physical", "commit", *(f"gpu{gpu}" for gpu in gpus)})
    for key, data in values.items():
        check(len(data) == (3 if key.startswith("gpu") else 2))
        check(all(type(n) is int and 0 <= n <= data[0] for n in data) and data[0] > 0)


def emit(out, **fields):
    print(json.dumps(fields, allow_nan=False, separators=(",", ":")), file=out, flush=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def watch(args):
    check(not args.stop.exists() and args.trace.resolve() != args.stop.resolve())
    with args.trace.open("x", encoding="utf8") as out:
        emit(out, interval_ms=args.interval_ms, gpus=args.gpus, units="bytes",
             layout="total,available[,nvml_used]")
        failed = ready = False
        try:
            source = Windows(args.gpus)
            try:
                while not args.stop.exists():
                    tick = time.monotonic()
                    start = now()
                    try:
                        values = source.sample()
                        validate(values, args.gpus)
                    except (OSError, ValueError, AttributeError) as error:
                        emit(out, start=start, end=now(), error=type(error).__name__)
                        failed = True
                        if not ready:
                            break
                    else:
                        emit(out, start=start, end=now(), values=values)
                        if not ready:
                            print("READY", flush=True)
                            ready = True
                    time.sleep(max(0, args.interval_ms / 1000 - (time.monotonic() - tick)))
            finally:
                source.close()
        except (OSError, AttributeError, ValueError) as error:
            emit(out, stopped=now(), error=type(error).__name__)
            return 1
        emit(out, stopped=now(), errors=failed)
        return int(failed or not ready)


def stamp(value):
    result = datetime.fromisoformat(value)
    check(result.tzinfo == timezone.utc)
    return result.timestamp()


def trace(path, gpus):
    samples = []
    closed = False
    with path.open(encoding="utf8") as src:
        header = json.loads(next(src))
        cadence = header["interval_ms"] / 1000
        check(header["gpus"] == gpus and header["units"] == "bytes" and .1 <= cadence <= 5)
        for line in src:
            row = json.loads(line)
            if "stopped" in row:
                closed = "error" not in row
                check(not src.read(1))
                break
            start, end = stamp(row["start"]), stamp(row["end"])
            check(start <= end and (not samples or samples[-1][1] <= start))
            if "error" not in row:
                validate(row["values"], gpus)
            samples.append((start, end, row))
    return dict(cadence=cadence, closed=closed, samples=samples, times=[s[0] for s in samples])


def measure(arm, traces):
    """Join only samples contained in an arm. Do not credit adjacent arms' memory."""
    start, end = stamp(arm["started"]), stamp(arm["ended"])
    check(start < end and type(arm["round"]) is int)
    check(re.fullmatch(r"int8|fp8|fp16|k8v4|q4_0|kvarn[2-8](/kvarn[2-8])?", arm["kv"]))
    result = dict(kv=arm["kv"], round=arm["round"], started=arm["started"], ended=arm["ended"],
                  count=0, errors=0, issues=[], peaks={})
    issues = result["issues"]
    if arm["status"] != "measured":
        issues.append("arm_not_measured")
    matches = []
    for i, t in enumerate(traces):
        lo, hi = bisect_left(t["times"], start), bisect_right(t["times"], end)
        rows = [s for s in t["samples"][max(lo - 1, 0):hi]
                if (start <= s[0] and s[1] <= end)
                or ("error" in s[2] and s[1] >= start)]
        if rows:
            matches.append((i, t, rows))
    if len(matches) != 1:
        issues.append("multiple_traces" if matches else "no_samples")
        return result
    i, t, rows = matches[0]
    result["trace_index"] = i
    result["interval_ms"] = round(t["cadence"] * 1000)
    if not t["closed"]:
        issues.append("trace_not_closed")
    previous = start
    gap = 0
    for a, b, row in rows:
        if "error" in row:
            result["errors"] += 1
            continue
        gap = max(gap, b - previous)
        previous = a
        result["count"] += 1
        for key, data in row["values"].items():
            total, free = data[:2]
            used = data[2] if len(data) == 3 else total - free
            entry = result["peaks"].setdefault(key, {})
            if used > entry.get("peak_used", -1):
                entry.update(peak_used=used, peak_at=row["end"], total_at_peak=total)
            if free < entry.get("min_available", math.inf):
                entry.update(min_available=free, minimum_at=row["end"])
    gap = max(gap, end - previous)
    result["max_gap_ms"] = round(1000 * gap, 2)
    if result["errors"]:
        issues.append("read_error")
    if result["count"] < 2:
        issues.append("insufficient_samples")
    if gap > 2 * t["cadence"]:
        issues.append("sampling_gap")
    return result


def report(args):
    with args.results.open(encoding="utf8") as src:
        case = json.loads(next(src))["case"]
        traces = [trace(p, case["gpus"]) for p in args.traces]
        formats = [f for f in ("int8", "q4_0", "k8v4", "fp8", "fp16", case["candidate"])
                   if f not in case["exclude"]]
        expected = [(r, kv) for r in range(case["rounds"])
                    for kv in (formats if r % 2 == 0 else formats[::-1])]
        seen = []
        issues = []
        footer = False
        with args.output.open("x", encoding="utf8") as out:
            emit(out, units="bytes", scope="system", gpus=case["gpus"], traces=len(traces),
                 trace_order="zero-based index in command argument order")
            for line in src:
                arm = json.loads(line)
                if "kv" not in arm:
                    footer = arm["status"] in ("smoke", "pass", "fail", "inconclusive")
                    check(not src.read(1))
                    break
                result = measure(arm, traces)
                seen.append((arm["round"], arm["kv"]))
                if result["issues"] and "sampling_incomplete" not in issues:
                    issues.append("sampling_incomplete")
                emit(out, **result)
            if seen != expected or not footer:
                issues.append("campaign_incomplete")
            emit(out, arms=len(seen), expected=len(expected), issues=issues)
    return int(bool(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True, dest="command")
    capture = commands.add_parser("watch")
    capture.add_argument("trace", type=Path)
    capture.add_argument("--stop", type=Path, required=True)
    capture.add_argument("--gpus", type=int, nargs="+", required=True)
    capture.add_argument("--interval-ms", type=int, default=500)
    summary = commands.add_parser("report")
    summary.add_argument("results", type=Path)
    summary.add_argument("output", type=Path)
    summary.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "report":
            return report(args)
        check(100 <= args.interval_ms <= 5000 and len(set(args.gpus)) == len(args.gpus) and min(args.gpus) >= 0)
        return watch(args)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, OverflowError) as error:
        print("Resource evidence incomplete", type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
