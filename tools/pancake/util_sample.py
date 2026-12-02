#!/usr/bin/env python3
"""util_sample.py - per-CPU and GPU utilisation time series around ONE streamed decode request (Linux box).

Run it on an IDLE box while the engine is serving and no other job runs (the box agent does that).  It

  1. samples /proc/stat per logical CPU and the amdgpu gpu_busy_percent every --interval seconds (default 0.05),
     optionally also the engine's own threads (--pid: per-thread CPU time, thread name, last CPU);
  2. sends one streaming chat request (stdlib only) and stamps the request start, every streamed token and the end;
  3. splits the time into phases: idle-before, prefill (request start to first token), decode (first token to the
     end), idle-after; prints per-CPU / per-physical-core / per-CCD utilisation and the GPU busy share per phase, and
     writes the raw series (cpu.csv, gpu.csv, threads.csv, tokens.csv, summary.txt) to --out.

    python3 tools/pancake/util_sample.py run --out /home/dan/auto-runs/util-<day> --url http://127.0.0.1:8080 \\
        --prompt-file prompt.txt --max-tokens 400 --pid $(pgrep -f 'build-hip/strata' | head -1)
    python3 tools/pancake/util_sample.py summarize --out <dir>     # re-print the tables of a finished run
    python3 tools/pancake/util_sample.py selftest                  # parser and phase maths on fixture data (any OS)

Read the numbers with these limits: gpu_busy_percent is the driver's own average over its last sampling window
(about 1-100 ms, not instantaneous), so the GPU series is a share, not a kernel trace; /proc/stat ticks are 10 ms, so a
50 ms sample has a 20 percent quantum per CPU (use the means over a phase, not single samples); a spinning thread counts
as busy (the host's doorbell spin and the pool workers' spin before they park show as 100 percent, so "busy" here is
"not parked", and the engine's own STRATA_DECODE_TIMING split says how much of it was work).
"""
import argparse
import csv
import json
import os
import statistics
import sys
import threading
import time
import urllib.request


# ---------------------------------------------------------------- parsers (pure, tested by selftest)

def parse_proc_stat(text):
    """{cpu index: (busy_ticks, total_ticks)} from /proc/stat text.  busy = total - idle - iowait."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("cpu") or line.startswith("cpu "):
            continue
        parts = line.split()
        try:
            idx = int(parts[0][3:])
            v = [int(x) for x in parts[1:9]]
        except (ValueError, IndexError):
            continue
        v += [0] * (8 - len(v))
        total = sum(v[:8])           # user nice system idle iowait irq softirq steal
        idle = v[3] + v[4]
        out[idx] = (total - idle, total)
    return out


def util_between(a, b):
    """Per-CPU busy fraction 0..1 between two parse_proc_stat results (missing CPU -> None)."""
    out = {}
    for cpu, (b1, t1) in b.items():
        if cpu not in a:
            out[cpu] = None
            continue
        b0, t0 = a[cpu]
        dt = t1 - t0
        out[cpu] = None if dt <= 0 else max(0.0, min(1.0, (b1 - b0) / dt))
    return out


def parse_cpu_list(text):
    """'0-3,16' -> [0,1,2,3,16]"""
    out = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def read_text(path):
    try:
        with open(path, "r") as f:
            return f.read()
    except OSError:
        return None


def topology(sys_root, cpus):
    """({cpu: core key}, {cpu: ccd key}) from sysfs: thread_siblings_list and the L3 shared_cpu_list.  Unknown ->
    the CPU alone / group 0."""
    core, ccd = {}, {}
    for c in cpus:
        base = "%s/devices/system/cpu/cpu%d" % (sys_root, c)
        s = read_text(base + "/topology/thread_siblings_list")
        core[c] = tuple(parse_cpu_list(s)) if s else (c,)
        l3 = read_text(base + "/cache/index3/shared_cpu_list")
        ccd[c] = tuple(parse_cpu_list(l3)) if l3 else (0,)
    return core, ccd


def find_gpu(sys_root, wanted=None):
    """Path of the amdgpu device directory (the one with gpu_busy_percent), or None."""
    drm = sys_root + "/class/drm"
    try:
        names = sorted(os.listdir(drm))
    except OSError:
        return None
    for n in names:
        if not n.startswith("card") or "-" in n:
            continue
        if wanted and n != wanted:
            continue
        d = "%s/%s/device" % (drm, n)
        if os.path.exists(d + "/gpu_busy_percent"):
            return d
    return None


def phase_of(t, marks):
    """marks: dict t0 (request start), t1 (first token), t2 (end), plus the sampling window ends."""
    if t < marks["t0"]:
        return "idle-before"
    if marks["t1"] is None or t < marks["t1"]:
        return "prefill" if t < marks["t2"] else "idle-after"
    if t < marks["t2"]:
        return "decode"
    return "idle-after"


# ---------------------------------------------------------------- sampler

class Sampler(threading.Thread):
    def __init__(self, proc_root, sys_root, interval, gpu_dir, pid):
        super().__init__(daemon=True)
        self.proc_root, self.sys_root, self.interval = proc_root, sys_root, interval
        self.gpu_dir, self.pid = gpu_dir, pid
        self.stop = threading.Event()
        self.cpu_rows = []    # (t, {cpu: util})
        self.gpu_rows = []    # (t, busy, mem_busy)
        self.thr_rows = []    # (t, tid, name, cpu, util)
        self._prev_thr = {}
        self.clk = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100

    def _read_gpu(self):
        if not self.gpu_dir:
            return None
        def num(name):
            s = read_text(self.gpu_dir + "/" + name)
            try:
                return float(s.strip())
            except (AttributeError, ValueError):
                return None
        return num("gpu_busy_percent"), num("mem_busy_percent")

    def _read_threads(self, t, dt):
        base = "%s/%d/task" % (self.proc_root, self.pid)
        try:
            tids = os.listdir(base)
        except OSError:
            return
        for tid in tids:
            s = read_text("%s/%s/stat" % (base, tid))
            if not s:
                continue
            # comm may hold spaces/parens: split after the last ')'
            r = s.rfind(")")
            name = s[s.find("(") + 1:r]
            f = s[r + 2:].split()
            try:
                ticks = int(f[11]) + int(f[12])      # utime stime (fields 14, 15)
                last_cpu = int(f[36])                # processor (field 39)
            except (IndexError, ValueError):
                continue
            prev = self._prev_thr.get(tid)
            self._prev_thr[tid] = ticks
            if prev is None or dt <= 0:
                continue
            u = max(0.0, min(1.0, (ticks - prev) / (self.clk * dt)))
            self.thr_rows.append((t, int(tid), name, last_cpu, u))

    def run(self):
        prev = parse_proc_stat(read_text(self.proc_root + "/stat") or "")
        tp = time.time()
        while not self.stop.is_set():
            time.sleep(self.interval)
            t = time.time()
            cur = parse_proc_stat(read_text(self.proc_root + "/stat") or "")
            self.cpu_rows.append((t, util_between(prev, cur)))
            prev = cur
            g = self._read_gpu()
            if g is not None:
                self.gpu_rows.append((t, g[0], g[1]))
            if self.pid:
                self._read_threads(t, t - tp)
            tp = t


# ---------------------------------------------------------------- request

def stream_request(url, model, prompt, max_tokens, temperature=0.0, timeout=600):
    """One streaming chat completion.  Returns dict(t0, t1, t2, tokens=[t...], text_chars, error)."""
    body = json.dumps({"model": model, "stream": True, "max_tokens": max_tokens, "temperature": temperature,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    res = {"t0": time.time(), "t1": None, "t2": None, "tokens": [], "text_chars": 0, "error": None}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {})
                except (ValueError, KeyError, IndexError):
                    continue
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.time()
                    if res["t1"] is None:
                        res["t1"] = now
                    res["tokens"].append(now)
                    res["text_chars"] += len(piece)
    except Exception as e:  # noqa: BLE001 - reported, the series is still written
        res["error"] = "%s: %s" % (type(e).__name__, e)
    res["t2"] = time.time()
    return res


# ---------------------------------------------------------------- tables

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(cpu_rows, gpu_rows, marks, core, ccd, out):
    """Prints the per-phase tables to `out` (a file-like) and returns them as a dict (for the test)."""
    phases = ["idle-before", "prefill", "decode", "idle-after"]
    cpus = sorted({c for _, row in cpu_rows for c in row})
    res = {}
    out.write("sampling: %d CPU samples, %d GPU samples\n" % (len(cpu_rows), len(gpu_rows)))
    for ph in phases:
        rows = [row for t, row in cpu_rows if phase_of(t, marks) == ph]
        grows = [(b, m) for t, b, m in gpu_rows if phase_of(t, marks) == ph]
        if not rows:
            continue
        dur = sum(1 for _ in rows)
        per_cpu = {c: mean([r.get(c) for r in rows]) for c in cpus}
        # physical core = the SMT group; its first CPU is the "primary", the others are siblings
        groups = {}
        for c in cpus:
            groups.setdefault(core.get(c, (c,)), []).append(c)
        prim = [c for g in groups for c in g[:1]]
        sib = [c for g in groups for c in g[1:]]
        ccds = {}
        for c in cpus:
            ccds.setdefault(ccd.get(c, (0,)), []).append(c)
        busy_gt50 = sum(1 for c in cpus if per_cpu[c] > 0.5)
        res[ph] = {"samples": dur, "per_cpu": per_cpu, "primary": mean([per_cpu[c] for c in prim]),
                   "sibling": mean([per_cpu[c] for c in sib]), "busy_gt50": busy_gt50,
                   "ccd": {k: mean([per_cpu[c] for c in v]) for k, v in ccds.items()},
                   "gpu_busy": mean([b for b, _ in grows]), "gpu_mem": mean([m for _, m in grows]),
                   "gpu_ge90": (sum(1 for b, _ in grows if b is not None and b >= 90) / len(grows)) if grows else float("nan")}
        r = res[ph]
        out.write("\n== %s: %d samples ==\n" % (ph, dur))
        out.write("  CPUs above 50%% busy: %d of %d; primary threads mean %.1f%%, SMT sibling threads mean %.1f%%\n"
                  % (busy_gt50, len(cpus), 100 * r["primary"], 100 * r["sibling"]))
        for k, v in sorted(r["ccd"].items()):
            out.write("  L3 group %s: mean %.1f%%\n" % ("%d-%d" % (min(k), max(k)) if len(k) > 1 else str(k[0]), 100 * v))
        out.write("  per physical core (cpu list: busy%% each): ")
        out.write("; ".join("%s: %s" % ("+".join(str(c) for c in g), "/".join("%.0f" % (100 * per_cpu[c]) for c in g))
                            for g in groups.values()))
        out.write("\n")
        if grows:
            out.write("  GPU busy mean %.1f%%, memory busy mean %.1f%%, samples at >=90%% busy: %.0f%%\n"
                      % (r["gpu_busy"], r["gpu_mem"], 100 * r["gpu_ge90"]))
        else:
            out.write("  GPU: no gpu_busy_percent file found\n")
    # 0.5 s bins of the decode phase: primary threads, sibling threads, GPU
    dec = [(t, row) for t, row in cpu_rows if phase_of(t, marks) == "decode"]
    if dec:
        groups = {}
        for c in cpus:
            groups.setdefault(core.get(c, (c,)), []).append(c)
        prim = [g[0] for g in groups.values()]
        sib = [c for g in groups.values() for c in g[1:]]
        out.write("\n== decode time series, 0.5 s bins (s since first token: primary%% sibling%% gpu%%) ==\n")
        t1 = marks["t1"]
        b = 0
        while True:
            lo, hi = t1 + 0.5 * b, t1 + 0.5 * (b + 1)
            rs = [row for t, row in dec if lo <= t < hi]
            if not rs and lo > marks["t2"]:
                break
            if rs:
                gs = [bb for t, bb, _ in gpu_rows if lo <= t < hi]
                out.write("  %5.1f  %5.1f  %5.1f  %5.1f\n" % (0.5 * b, 100 * mean([mean([r.get(c) for c in prim]) for r in rs]),
                                                              100 * mean([mean([r.get(c) for c in sib]) for r in rs]) if sib else float("nan"),
                                                              mean(gs)))
            b += 1
            if b > 4000:
                break
    return res


def write_series(outdir, cpu_rows, gpu_rows, thr_rows, tokens, marks):
    os.makedirs(outdir, exist_ok=True)
    cpus = sorted({c for _, row in cpu_rows for c in row})
    with open(os.path.join(outdir, "cpu.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase"] + ["cpu%d" % c for c in cpus])
        for t, row in cpu_rows:
            w.writerow(["%.3f" % t, phase_of(t, marks)] + ["" if row.get(c) is None else "%.3f" % row[c] for c in cpus])
    with open(os.path.join(outdir, "gpu.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "gpu_busy_percent", "mem_busy_percent"])
        for t, b, m in gpu_rows:
            w.writerow(["%.3f" % t, phase_of(t, marks), b, m])
    with open(os.path.join(outdir, "threads.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "tid", "name", "last_cpu", "util"])
        for t, tid, name, cpu, u in thr_rows:
            w.writerow(["%.3f" % t, phase_of(t, marks), tid, name, cpu, "%.3f" % u])
    with open(os.path.join(outdir, "tokens.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"])
        for t in tokens:
            w.writerow(["%.4f" % t])
    with open(os.path.join(outdir, "marks.json"), "w") as f:
        json.dump(marks, f)


def read_series(outdir):
    cpu_rows, gpu_rows = [], []
    with open(os.path.join(outdir, "cpu.csv")) as f:
        rd = csv.reader(f)
        head = next(rd)
        cpus = [int(h[3:]) for h in head[2:]]
        for row in rd:
            cpu_rows.append((float(row[0]), {c: (float(v) if v != "" else None) for c, v in zip(cpus, row[2:])}))
    with open(os.path.join(outdir, "gpu.csv")) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            gpu_rows.append((float(row[0]), float(row[2]) if row[2] not in ("", "None") else None,
                             float(row[3]) if row[3] not in ("", "None") else None))
    with open(os.path.join(outdir, "marks.json")) as f:
        marks = json.load(f)
    return cpu_rows, gpu_rows, marks


def thread_table(thr_rows, marks, out):
    """Per engine thread name, decode phase: mean util over samples, count of distinct tids, last CPUs seen."""
    by = {}
    for t, tid, name, cpu, u in thr_rows:
        if phase_of(t, marks) != "decode":
            continue
        d = by.setdefault(name, {"u": {}, "cpus": set()})
        d["u"].setdefault(tid, []).append(u)
        d["cpus"].add(cpu)
    if not by:
        return
    out.write("\n== engine threads during decode (name: threads, mean util of each, CPUs seen) ==\n")
    for name, d in sorted(by.items(), key=lambda kv: -sum(mean(v) for v in kv[1]["u"].values())):
        means = sorted((mean(v) for v in d["u"].values()), reverse=True)
        out.write("  %-22s %3d threads, util %s%s, cpus %s\n" % (
            name[:22], len(means), " ".join("%.0f%%" % (100 * m) for m in means[:6]), " ..." if len(means) > 6 else "",
            ",".join(str(c) for c in sorted(d["cpus"]))[:60]))


# ---------------------------------------------------------------- commands

def cmd_run(a):
    pr = a.proc_root
    cpus = sorted(parse_proc_stat(read_text(pr + "/stat") or ""))
    if not cpus:
        sys.exit("util_sample: no cpuN lines in %s/stat (Linux only)" % pr)
    core, ccd = topology(a.sys_root, cpus)
    gpu = find_gpu(a.sys_root, a.gpu_card)
    if a.prompt_file:
        with open(a.prompt_file) as f:
            prompt = f.read()
    else:
        prompt = ("Write a long, detailed essay about the history of computing. " * max(1, a.prompt_words // 11)).strip()
    s = Sampler(pr, a.sys_root, a.interval, gpu, a.pid)
    s.start()
    time.sleep(a.idle_s)
    res = stream_request(a.url, a.model, prompt, a.max_tokens)
    t_end = time.time()
    time.sleep(a.idle_s)
    s.stop.set()
    s.join()
    marks = {"t0": res["t0"], "t1": res["t1"], "t2": res["t2"], "gpu_dir": gpu, "error": res["error"],
             "tokens": len(res["tokens"]), "interval": a.interval}
    write_series(a.out, s.cpu_rows, s.gpu_rows, s.thr_rows, res["tokens"], marks)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("request: %s; %d streamed pieces; prefill %.2f s; decode %.2f s\n" % (
            res["error"] or "ok", len(res["tokens"]), (res["t1"] or res["t2"]) - res["t0"],
            (res["t2"] - res["t1"]) if res["t1"] else 0.0))
        summarize(s.cpu_rows, s.gpu_rows, marks, core, ccd, f)
        thread_table(s.thr_rows, marks, f)
    sys.stdout.write(open(os.path.join(a.out, "summary.txt")).read())
    return 0 if not res["error"] else 1


def cmd_summarize(a):
    cpu_rows, gpu_rows, marks = read_series(a.out)
    cpus = sorted({c for _, r in cpu_rows for c in r})
    core, ccd = topology(a.sys_root, cpus)
    summarize(cpu_rows, gpu_rows, marks, core, ccd, sys.stdout)
    return 0


def cmd_selftest(_a):
    import io
    import tempfile
    fails = []

    def check(c, what):
        if not c:
            fails.append(what)
    s1 = "cpu  1 1 1 1 1 1 1 1\ncpu0 100 0 50 800 50 0 0 0\ncpu1 10 0 10 970 10 0 0 0\nintr 1\n"
    s2 = "cpu  1 1 1 1 1 1 1 1\ncpu0 200 0 100 850 50 0 0 0\ncpu1 10 0 10 1070 10 0 0 0\nintr 1\n"
    a, b = parse_proc_stat(s1), parse_proc_stat(s2)
    check(a[0] == (150, 1000), "parse cpu0 %r" % (a[0],))
    u = util_between(a, b)
    check(abs(u[0] - 0.75) < 1e-9 and abs(u[1]) < 1e-9, "util maths %r" % u)
    check(util_between({}, b)[0] is None, "missing cpu -> None")
    check(parse_cpu_list("0-3,16") == [0, 1, 2, 3, 16], "cpu list")
    marks = {"t0": 10.0, "t1": 12.0, "t2": 20.0}
    check([phase_of(t, marks) for t in (9, 10, 11.9, 12, 19.9, 20)] ==
          ["idle-before", "prefill", "prefill", "decode", "decode", "idle-after"], "phases")
    check(phase_of(11, {"t0": 10.0, "t1": None, "t2": 20.0}) == "prefill", "no first token = all prefill")
    # fixture sysfs: 4 CPUs, 2 cores (i, i+2), one L3
    with tempfile.TemporaryDirectory() as d:
        for c in range(4):
            os.makedirs("%s/devices/system/cpu/cpu%d/topology" % (d, c))
            os.makedirs("%s/devices/system/cpu/cpu%d/cache/index3" % (d, c))
            with open("%s/devices/system/cpu/cpu%d/topology/thread_siblings_list" % (d, c), "w") as f:
                f.write("%d,%d\n" % (c % 2, c % 2 + 2))
            with open("%s/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list" % (d, c), "w") as f:
                f.write("0-3\n")
        os.makedirs(d + "/class/drm/card0/device")
        os.makedirs(d + "/class/drm/card0-DP-1")
        with open(d + "/class/drm/card0/device/gpu_busy_percent", "w") as f:
            f.write("93\n")
        core, ccd = topology(d, [0, 1, 2, 3])
        check(core[0] == (0, 2) and core[3] == (1, 3), "topology cores %r" % core)
        check(ccd[1] == (0, 1, 2, 3), "topology l3")
        check(find_gpu(d) == d + "/class/drm/card0/device", "find gpu")
        check(find_gpu(d, "card7") is None, "gpu name filter")
        cpu_rows = [(10.5 + 0.05 * i, {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.2}) for i in range(100)]
        gpu_rows = [(10.5 + 0.05 * i, 95.0, 40.0) for i in range(100)]
        marks = {"t0": 10.0, "t1": 11.0, "t2": 15.0}
        buf = io.StringIO()
        r = summarize(cpu_rows, gpu_rows, marks, core, ccd, buf)
        check("decode" in r and abs(r["decode"]["primary"] - 1.0) < 1e-9, "decode primary mean")
        check(abs(r["decode"]["sibling"] - 0.1) < 1e-9, "decode sibling mean %r" % r["decode"]["sibling"])
        check(r["decode"]["busy_gt50"] == 2, "busy count")
        check(abs(r["decode"]["gpu_busy"] - 95.0) < 1e-9 and r["decode"]["gpu_ge90"] == 1.0, "gpu mean")
        # series round trip
        write_series(d + "/out", cpu_rows, gpu_rows, [], [11.0, 11.1], marks)
        c2, g2, m2 = read_series(d + "/out")
        check(len(c2) == 100 and len(g2) == 100 and m2["t1"] == 11.0, "csv round trip")
        thr = [(12.0 + i * 0.05, 7, "strata-pool", 3, 0.9) for i in range(5)]
        buf = io.StringIO()
        thread_table(thr, marks, buf)
        check("strata-pool" in buf.getvalue() and "90%" in buf.getvalue(), "thread table")
    # a comm with spaces and a paren in /proc/<pid>/task/<tid>/stat is parsed after the last ')'
    fl = ["0"] * 50
    fl[0], fl[11], fl[12], fl[36] = "S", "40", "10", "5"
    stat = "123 (a b) c) " + " ".join(fl)
    r = stat.rfind(")")
    f = stat[r + 2:].split()
    check(int(f[11]) + int(f[12]) == 50 and int(f[36]) == 5, "thread stat fields %r" % f[11:13])
    if fails:
        sys.stderr.write("util_sample selftest FAILED: %s\n" % "; ".join(fails))
        return 1
    sys.stdout.write("util_sample selftest: ok\n")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="http://127.0.0.1:8080")
    r.add_argument("--model", default="qwen3.8-flash-next-iq2_xs")
    r.add_argument("--prompt-file")
    r.add_argument("--prompt-words", type=int, default=60, help="synthetic prompt length when no --prompt-file")
    r.add_argument("--max-tokens", type=int, default=400)
    r.add_argument("--interval", type=float, default=0.05)
    r.add_argument("--idle-s", type=float, default=1.0, help="idle seconds sampled before and after the request")
    r.add_argument("--pid", type=int, default=0, help="engine pid: also sample its threads")
    r.add_argument("--gpu-card", help="drm card name, e.g. card0 (default: first with gpu_busy_percent)")
    r.add_argument("--proc-root", default="/proc")
    r.add_argument("--sys-root", default="/sys")
    sm = sub.add_parser("summarize")
    sm.add_argument("--out", required=True)
    sm.add_argument("--sys-root", default="/sys")
    sub.add_parser("selftest")
    a = p.parse_args(argv)
    return {"run": cmd_run, "summarize": cmd_summarize, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
