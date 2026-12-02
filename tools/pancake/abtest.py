"""abtest.py - pancake-strata A/B harness for the 7900 XT (MOD_PLAN phase 14: "automatic A/B harness").

Runs arms of a server config in interleaved order (A B B A ...), each arm a fresh server, and only on a quiet machine:
  - before a run: waits (if --max-load > 0) for the 1-minute load, while memory reclaim runs, and until no foreign process (not this harness, not the
    server's process tree) used more than --foreign-cpu % of a core over a 5 s sample; prints what it waited for;
  - during a run: samples the CPU time of every foreign process; a run whose foreign load averaged above
    --foreign-cpu % of a core is marked noisy, discarded and repeated (at most --retries times per run);
  - per request it reads the engine's own log line (prompt tokens, prompt tok/s, decode tok/s, drafts accepted).
Summary per arm and case: mean, 95% interval (t), difference vs the first arm with its interval, and a verdict
(better / worse / no difference).  Results also go to --out as JSON lines.

Spec (JSON):
  {"base": "pancake-flashnext-iq2_xs-rdna3test.json",
   "arms": {"base": {}, "kmiss": {"env": {"STRATA_ADAPT_KMISS": "2,8"}, "args": {"--adapt-swaps": "96"}}},
   "cases": ["short", "edit", "long"], "reps": 3}
  cases: short, edit (decode tok/s); long (~12K tokens), long32k, long64k (prompt tok/s, see below); longdec32k,
  longdec64k, longdec128k, longdec100k (decode tok/s AFTER a long cold prompt, see below); long1k, long3k (prompt tok/s of a cold
  1000- / 3000-token prompt, A30; long10k, long100k: the 10K / 100K members of the standard long set 10K / 32K / 64K / 100K), longdec10k (decode after a 10K read, A49).  "prefill": true marks a spec whose arms
  change prompt reading (see --tier screen).
  args: "--flag": "value" sets, "--flag": "" a bare switch, "--flag": null removes.  env: "KEY": null removes.
  Optional top-level "temperature" (default 0 = greedy), "top_p", "seed": sampling of every request, for arms that only
  matter when sampling (speculative sampling, STRATA_SPEC_PROB*).  Sampled text is not reproducible, so the text-hash
  check means nothing there.

    python tools/pancake/abtest.py SPEC.json --out bench/results/<day>-<name>.jsonl [--reps 3] [--max-load 1.0]

Test tiers (MOD_PLAN.md section 2):
  --tier screen   one A B pass, cases short + edit, 2 requests per case in the same server; verdict per arm:
                  promote (>= +2% on a case, no case below -3%) or drop.  Minutes per arm.  Use it first, always.
                  The long* cases are dropped (tens of seconds per read, and the plain screens judge decode), except the longdec*
                  ones (they judge decode; one request each), unless the spec sets "prefill": true:
                  then every case of the spec is kept, the long* ones with ONE request each (short / edit keep two), and
                  the long* cases are compared on prompt tok/s with the same promote / drop thresholds.
  --tier confirm  (default) A B B A ... up to --reps, with early stop: after every full A B B A pair, stop once every
                  arm/case is decided (interval excludes 0) or its interval is below 1.5% of base (no effect worth
                  having).  --no-early-stop runs all reps.
Prefill cases (long, long32k, long64k; metric = prompt tok/s of the engine's own log line): the prompt is source text
from the frozen corpus bench/corpus/src (long: src/spec, ~12K tokens; long32k / long64k: the first non-test src/**/*.cpp files in
sorted order, sized to 32000 / 64000 tokens at LONG_CPT chars per token).  Prompt reading is always COLD: every long*
request starts with a unique line ("[run <batch nonce>-<n>]") at the very first characters of the user message, so no
prompt cache (in memory, or on disk across server restarts) can share more than the few template tokens before it:
repeats and arms never read a warm prompt.  Consequence: the text hash of a long* case is not comparable between arms
and is not checked (short / edit still are).  long32k / long64k request max_tokens 32 (prefill only).  The server's
count_tokens endpoint is asked once per server for the prompt size of each long* case before the first request, and
the engine's reported prompt tokens are printed per run (a warning if more than 8% off the target).  Needs
--max-context above 64K for long64k (the base configs use 131072).
Long-context decode cases (longdec32k, longdec64k, longdec128k; MOD_PLAN F11): the same kind of cold source-text prompt
as long32k / long64k (32000 / 64000 tokens; longdec128k reads 120000 so that the prompt plus the 256-token reply stays
under --max-context 131072 even when LONG_CPT is 8% off), then a 256-token reply; metric = the decode tok/s of that
reply (the engine's own log line), so the attention over the long cache is in every token.  One request per server,
never read warm, text not compared (the unique first line), like the other long* cases.
Every run also records a hash of the generated text: an arm whose text is identical to base on every case is exact,
so it needs no quality gate.  A server that dies before ready is retried once; a second death aborts the batch
(memory fragmentation / oomd: see the free-2MiB-block line) instead of continuing with too few runs.
Faster confirm runs (MOD_PLAN "Testing: why 45-minute windows": about 90% of an attempt is the engine start, and 48% of the
2026-11-11 attempts were discarded by the noise proxies although they decoded as fast as the kept ones).  All off by default
(then the runs, the rows and the summary are as before):
  --block N         N passes (every case once) per engine start; an arm's config is fixed per start.  Starts in A B B A order,
                    max(2, ceil(reps / N)) starts per arm: at least 2, so start-to-start variance stays in the interval (the
                    summary pairs pass k of a start with pass k of the other arm's start in the same round, and widens its
                    intervals by the design effect of passes that share a start, see BLOCK_ICC).  Pass k >= 1 of a
                    start prefixes the short / edit prompt with "[pass k]" so it is read cold like pass 0: the same prompt again in
                    the same server comes from the conversation cache, and the edit then decoded ~35% faster (2026-11-11 screens,
                    second request: 76% -> 88% expert cache hits).  The text hash of a case is the last pass's (the same pass index
                    in every start, so arms stay comparable).
  --warmup W        W throwaway passes per start in place of the single short warm-up request; only the passes after them are
                    measured (with --block, --warmup 1 gives every measured pass the same history).  The throwaway rows go to the
                    attempt's "warmup_rows"; with --block or --warmup every row carries "pass" and "warm" (a full pass ran before
                    it in the same start).
  --outlier robust  no attempt is repeated because a proxy (foreign CPU, reclaim) crossed its threshold ("clean" still records
                    the proxies' verdict).  Judged by the outcome instead: a start more than SLOW_START (8.75%) below its arm's
                    reference start on a case (the faster of two, the median from three on) is a slow engine state - whole
                    starts 10-35% slow, 7 of the 60 attempts of 2026-11-11, with or without proxy noise - and its slot is run
                    again in the same round (up to --retries; with 2 starts per arm no median can tell which one is slow).
                    Then the summary drops only a pass (without --block: the attempt) in which a measured
                    request's metric is a robust outlier among the same arm, case and request slot:
                    |x - median| > ROBUST_Z x max(1.4826 MAD, ROBUST_FLOOR x median), with at least ROBUST_MIN values (the modified
                    z-score of Iglewicz and Hoaglin, 3.5; the 2.5% floor keeps a quiet arm's spread, see ROBUST_FLOOR).  Confirm tier
                    only: a screen has one or two values per arm, too few to judge (replayed on the 2026-11-11 screens it kept a
                    start that decoded 24% slow).  Default: the gate.
Every attempt row also records "tier" (arena / mmap / unknown) with "tier_source" (engine: its start-up lines; capped:
capped.sh's "capped: tier=..." guess; guess: capped.sh's rule on keep_gib and big_free_gib_start; see tier_of), "keep_gib"
(the STRATA_RAM_KEEP_GIB the engine used), "big_free_gib_start" and "opts" (the abtest options), so that promote.py can
refuse mixed-tier or mixed-option comparisons.  select() decides which attempts and requests a summary uses (tools/pancake/
abtest_replay.py feeds recorded jsonl files through it).
Shared start ("share_start": true in the spec; LEADS.md / TEST_LEDGER.md T-1860): arms that differ ONLY in per-request knobs run as consecutive
blocks of requests inside ONE engine start instead of one start per arm (an engine start is ~160 s, 35 s of it the pack load).  An arm carries
  "request_overrides": {"spec_min_p": 0.35}
and nothing else that differs from the other arms of its start.  Arms whose rendered server config (env, args, drafting, config, exe: the
make_config output) is identical share a start; an arm with another engine config gets a start of its own (engine args like --spec, --draft-conf,
--draft-cap and every env key are NOT per-request: the engine reads them once).  The per-request knobs the server forwards (request body
"strata_tune", terminal/serve/server.py sampling_keys; engine request keys in generate.cpp: spec_min_p, pcie_frac, pipe, aux_cpus):
  spec_min_p (0..1), pcie_frac (0..1), prefill_pipe (0..262144), aux_cpus (0 or 1).
Each start: the arms in a position-balanced order (even rounds A B C ..., odd rounds reversed; "warmup" always first, "base-late" always last, so
the drift guard measures the order effect inside the start), ABTEST_SHARE_IDLE_S (default 10) of idle between arms, then per arm one probe
request per short / edit case with the plain prompt (the same prompt in every arm: its text hash is the exactness check, the row is dropped from the
measurements, it doubles as the arm's warm-up after the knob changed), then the arm's cases as in any start.  Every measured prompt of a start is
UNIQUE (short / edit carry "[pass n]" with n never reused in the start, long* their run line): no arm reads a conversation another arm left in the
cache.  Rows, records and the summary are as in any run (one record per arm and round), plus "engine_start_id" (the same string for every arm of a
start), "start_pos" (its position in the start) and "share_group" (the arms of the start in run order).  The noise proxies never repeat a shared
start (an arm's "clean" is only recorded); the regime canary (--regime-pause) judges the start and redoes the whole start.  What is NOT reset between arms
(the engine has no per-request reset for it): the engine's learned state - expert cache contents, SwapBudget / AcceptCtl controllers, adaptive tier -
carries over from arm to arm; the balanced order, the idle and the early / late base are the countermeasures, and a knob that acts through such state
(STRATA_SPEC_ADAPT, swap budgets) belongs in separate starts.

Safety (other sessions share this machine and its one GPU): abtest stops only the servers IT started (the Popen it created and the engine
below it, never found by name), so a second abtest's, another session's or a crashed run's leftover server is not touched.  It refuses to
start (exit 3, naming the processes) while another real abtest / restore_check / engine runs - the same anchored test as tools/pancake/
queue_run.sh's BUSY pattern - or while a `serve/server.py --engine strata` is up that it did not start (a leftover is reported, not killed:
stop it yourself).  --force-busy starts anyway (for the fake-engine tests: two fake abtests side by side).
"""
import hashlib
import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The frozen prompt sources (bench/corpus/): a byte copy, from port/rdna3-decode (7ad031c57, 2026-11-27), of the files the
# prompts were cut from (its src/ .cpp files and five tools/pancake .py files).  The engine's sources moved to engine/ and
# change with every commit; the prompts must not, so that new ledger rows read the same text as the old line's last ones.
# Never edit a file there (tools/pancake/test_abtest_core.py pins the prompts' hashes).
CORPUS = ROOT / "bench" / "corpus"
# The server's interpreter: $ABTEST_PYTHON when set, else this checkout's .venv/bin/python.  The box's RD benchmark chain runs the harness
# from a downloaded tree that has no .venv and points this at an existing venv (TEST_LEDGER.md T-981).
PY = os.environ.get("ABTEST_PYTHON") or str(ROOT / ".venv/bin/python")
CLK = os.sysconf("SC_CLK_TCK")
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


LONG_CPT = 3.2                                           # chars per token of the long corpus (Qwen tokenizer; measured 2026-11-13: 3.09-3.24 on the longdec corpora)
LONG_TARGET = {"long32k": 32000, "long64k": 64000,       # prompt tokens (fit the 131072 context; 32K stays under --kv-resident 32768)
               "long10k": 10000, "long100k": 100000,     # owner 2026-11-18: the standard long set is 10K / 32K / 64K / 100K (prompt tok/s;
               "longdec100k": 100000,                    # longdec100k: decode after the 100K read); 100K goes through the KV spill path
               "long1k": 1000, "long3k": 3000,           # A30: agent-sized prompt deltas (the CPU-share window), prompt tok/s
               "longdec10k": 10000,                      # A49: decode after a 10K read (attention share of the window vs 64K / 128K)
               "longdec32k": 32000, "longdec64k": 64000, "longdec128k": 120000}   # decode after the read (F11)
LONG_DEC = ("longdec10k", "longdec32k", "longdec64k", "longdec100k", "longdec128k")   # long* cases judged on the decode tok/s of the reply after the read
MAXTOK = {"long32k": 32, "long64k": 32, "long10k": 32, "long100k": 32, "longdec100k": 256, "long1k": 32, "long3k": 32, "longdec10k": 256,                # prefill-only cases: no 512-token decode at 32K / 64K context
          "longdec32k": 256, "longdec64k": 256, "longdec128k": 256}
PEP8_ASK = "Rewrite the following Python file, adding type hints to every function. Output only the full code.\n\n"
EDIT_ASK = "Rewrite the following C++ file, renaming every variable to snake_case. Output only the full code.\n\n"
PEP8_SRC = [CORPUS / "tools/pancake" / n for n in ("abtest_replay.py", "bfla_recall.py", "conv_cache_sim.py", "fit_lookahead.py", "gate_importance.py")]
ROT_VARIANTS = {}   # --rotate-prompts (LEADS.md Part P L12): case -> same-length texts from different files, filled by prompts()
ROT = [0, 0]        # [on, the round (rep) of the start being run: every arm of a round reads the same variant]
SUMMARIZE = "Summarize what each of these source files does, one paragraph per file.\n\n"


def is_long(c):
    """A prefill case: judged on prompt tok/s, one request per server, unique cold prefix per request."""
    return c.startswith("long")


def metric(c):
    return "prompt_tps" if is_long(c) and c not in LONG_DEC else "decode_tps"


def corpus(chars):
    """Deterministic source text of `chars` characters: the frozen corpus's src/**/*.cpp (not *_test.cpp) in sorted
    order, each file cut at 20000 characters and headed by its path."""
    out, n = [], 0
    for f in sorted((CORPUS / "src").rglob("*.cpp")):
        if f.name.endswith("_test.cpp"):
            continue
        part = f"// ==== {f.relative_to(CORPUS).as_posix()}\n" + f.read_text(encoding="utf-8", errors="replace")[:20000] + "\n"
        out.append(part)
        n += len(part)
        if n >= chars:
            return "".join(out)[:chars]
    raise SystemExit(f"abtest: bench/corpus/src has only {n} characters of non-test .cpp, {chars} needed for the long* cases")


def prompts(cases=()):
    src = (CORPUS / "src/spec/draft_policy.cpp").read_text(encoding="utf-8")
    files = sorted((CORPUS / "src/spec").glob("*.cpp"))[:4]
    long_text = "".join(f.read_text(encoding="utf-8")[:20000] for f in files)[:64000]
    P = {
        "short": "Write a detailed explanation of how a hash map works, with an example in Python.",
        "edit": "Rewrite the following C++ file, renaming every variable to snake_case. Output only the full code.\n\n" + src[:6000],
        "long": SUMMARIZE + long_text,
        # LEADS.md Part P L2: Python in PEP-8 layout (two blank lines between top-level defs = runs of 3 newlines, which
        # STRATA_PROMPT_NL_NORMALIZE changes); `edit` has none, so only this case can show that lever
        "pep8": PEP8_ASK + PEP8_SRC[0].read_text(encoding="utf-8", errors="replace")[:6000],
    }
    ROT_VARIANTS["edit"] = [P["edit"]] + [EDIT_ASK + f.read_text(encoding="utf-8")[:6000] for f in sorted((CORPUS / "src/spec").glob("*.cpp"))
                                          if f.name != "draft_policy.cpp" and f.stat().st_size >= 6000][:4]
    ROT_VARIANTS["pep8"] = [PEP8_ASK + f.read_text(encoding="utf-8", errors="replace")[:6000] for f in PEP8_SRC]
    want = [c for c in cases if c in LONG_TARGET]   # built only when a spec asks for them (up to 190K characters)
    if want:
        big = corpus(int(max(LONG_TARGET[c] for c in want) * LONG_CPT))
        for c in want:
            P[c] = SUMMARIZE + big[:int(LONG_TARGET[c] * LONG_CPT)]
    return P


NONCE = f"{os.getpid():x}{time.time_ns() // 1000:x}"
_SEQ = [0]


def case_text(P, c, k=0):
    """The prompt text of one request of case c in pass k of a start.  A long* case gets a unique first line, so its prompt
    is always read cold (never from a prompt cache): the id is never reused within a batch, across arms, reps or servers.
    short / edit: pass 0 as is, pass k >= 1 with a "[pass k]" first line (read cold in the same server, the same text in
    every start)."""
    if not is_long(c):
        text = P[c]
        if ROT[0] and c in ROT_VARIANTS:   # --rotate-prompts: this round's file, the next file for each later pass
            text = ROT_VARIANTS[c][(ROT[1] + k) % len(ROT_VARIANTS[c])]
        return text if k == 0 else f"[pass {k}]\n" + text
    _SEQ[0] += 1
    return f"[run {NONCE}-{_SEQ[0]}]\n" + P[c]


# ---- processes: the server's tree vs everything else
def proc_table():
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                st = f.read()
            r = st.rindex(")")
            comm = st[st.index("(") + 1:r]
            f2 = st[r + 2:].split()
            out[int(d)] = (int(f2[1]), comm, int(f2[11]) + int(f2[12]))   # ppid, comm, utime+stime ticks
        except (OSError, ValueError, IndexError):
            pass
    return out


def tree(tab, roots):
    keep = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _, _) in tab.items():
            if ppid in keep and pid not in keep:
                keep.add(pid)
                changed = True
    return keep


def foreign_cpu(seconds, own_roots):
    """Average % of one core used by processes outside `own_roots`' trees over `seconds`, and the top users."""
    a = proc_table()
    time.sleep(seconds)
    b = proc_table()
    own = tree(b, own_roots) | {os.getpid()}
    use = {}
    for pid, (_, comm, t) in b.items():
        if pid in own or pid not in a:
            continue
        d = t - a[pid][2]
        if d > 0:
            use[comm] = use.get(comm, 0) + d
    total = sum(use.values()) / CLK / seconds * 100
    top = sorted(use.items(), key=lambda x: -x[1])[:3]
    reclaim = sum(v for c, v in use.items() if c.startswith(RECLAIM)) / CLK / seconds * 100
    foreign_cpu.reclaim = reclaim   # memory reclaim / compaction threads' share of the same sample
    return total, [(c, round(v / CLK / seconds * 100)) for c, v in top]


# kernel memory reclaim / compaction: little CPU, but a run during it decodes ~25% slower (test phase 03 / 04)
RECLAIM = ("kswapd", "kcompactd")
RECLAIM_MAX = 1.0   # % of a core: above it before a run -> wait; averaged above it during a run -> noisy, repeat


def big_free_gib():
    """GiB of free RAM in blocks of 2 MiB or more (/proc/buddyinfo, order >= 9).  The engine locks a 33 GiB arena in a
    few seconds; with this low the kernel stalls in compaction during the load (slow runs, or systemd-oomd kills the
    engine: 2026-11-10).  tools/pancake/os_tune.sh compacts / installs background compaction."""
    try:
        total = 0
        for line in open("/proc/buddyinfo"):
            f = line.split()
            if f[3] in ("Normal", "DMA32"):
                total += sum(int(n) * (4096 << o) for o, n in enumerate(f[4:]) if o >= 9)
        return total / 2**30
    except (OSError, ValueError, IndexError):
        return -1.0


def quiet_gate(max_load, max_foreign, own_roots, max_wait=3600):
    """max_load <= 0 (default): no load-average wait.  The 1-minute load right after a run is the finished server's own
    16 threads decaying (~2 min to fall below 1, 45 of test 04's 70 min) - the foreign-CPU sample already sees any
    other process, so the load wait only cost time.  Also waits while memory reclaim / compaction is running."""
    t0 = time.time()
    said = False
    big = big_free_gib()
    if 0 <= big < 20:
        print(f"  WARNING: only {big:.0f} GiB of free RAM in 2 MiB blocks (the arena locks 33 GiB): this run may be slow or "
              f"killed while loading - 'sudo tools/pancake/os_tune.sh compact' (or 'install' once)", flush=True)
    while time.time() - t0 < max_wait:
        load = os.getloadavg()[0] if max_load > 0 else 0.0
        fc, top = foreign_cpu(5, own_roots)
        rc = foreign_cpu.reclaim
        if load <= max(max_load, 0) and fc < max_foreign and rc < RECLAIM_MAX:
            if said:
                print(f"  quiet after {time.time() - t0:.0f} s", flush=True)
            return True
        if not said or int(time.time() - t0) % 120 < 6:
            print(f"  waiting for a quiet machine: load {load:.2f}, foreign CPU {fc:.0f}% {top}, reclaim {rc:.1f}%",
                  flush=True)
            said = True
    print("  machine never got quiet: running anyway (the run will likely be marked noisy)", flush=True)
    return False


def _gpu_dir():
    for d in sorted(Path("/sys/class/drm").glob("card*/device")):
        if (d / "pp_dpm_sclk").exists() and list(d.glob("hwmon/hwmon*")):
            return d
    return None


GPU_DIR = _gpu_dir()
IGPU_DIR = next((d for d in sorted(Path("/sys/class/drm").glob("card*/device"))
                 if d != GPU_DIR and (d / "gpu_busy_percent").exists()), None)
CPU_FREQ = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"))
K10 = next((h for h in Path("/sys/class/hwmon").glob("hwmon*") if (h / "name").read_text().strip() == "k10temp"), None)


def host_sample():
    """APU side (Ryzen 7 5700G): the iGPU drives the desktop / remote desktop and shares the package power and the
    DDR4 with the CPU expert threads - mean core clock (MHz), iGPU busy %, iGPU video-engine busy %, fabric clock, Tctl."""
    def num(p, div=1):
        try:
            return int(p.read_text().split()[0]) / div
        except (OSError, ValueError, IndexError):
            return 0.0
    out = {"cpu_mhz": round(sum(num(f, 1000) for f in CPU_FREQ) / max(1, len(CPU_FREQ))),
           "tctl": num(K10 / "temp1_input", 1000) if K10 else 0.0}
    if IGPU_DIR is not None:
        out["igpu_busy"] = num(IGPU_DIR / "gpu_busy_percent")
        out["igpu_vcn"] = num(IGPU_DIR / "vcn_busy_percent")
        try:
            out["fclk"] = next(int("".join(c for c in l.split(":")[1] if c.isdigit()))
                               for l in (IGPU_DIR / "pp_dpm_fclk").read_text().splitlines() if l.strip().endswith("*"))
        except (OSError, StopIteration, ValueError):
            out["fclk"] = 0
    return out


def gpu_sample():
    """GPU telemetry (amdgpu sysfs): current shader / memory clock (MHz), edge / junction / memory temperature (C),
    power (W), PCIe link speed.  Test 04b showed bimodal runs (~25% slower decode AND prompt read, no foreign CPU,
    no reclaim): this tells a clock / thermal / link state apart from a host-side cause."""
    if GPU_DIR is None:
        return {}
    def rd(n):
        try:
            return (GPU_DIR / n).read_text()
        except OSError:
            return ""
    def cur_mhz(n):
        for line in rd(n).splitlines():
            if line.strip().endswith("*"):
                return int("".join(ch for ch in line.split(":")[1] if ch.isdigit()) or 0)
        return 0
    h = next(GPU_DIR.glob("hwmon/hwmon*"))
    def hw(n, div):
        try:
            return int((h / n).read_text()) / div
        except (OSError, ValueError):
            return 0.0
    return {"sclk": cur_mhz("pp_dpm_sclk"), "mclk": cur_mhz("pp_dpm_mclk"), "t_edge": hw("temp1_input", 1000),
            "t_junc": hw("temp2_input", 1000), "t_mem": hw("temp3_input", 1000), "watt": hw("power1_average", 1e6),
            "link": rd("current_link_speed").strip(),
            "vram_mib": int(rd("mem_info_vram_used") or 0) >> 20, "gtt_mib": int(rd("mem_info_gtt_used") or 0) >> 20}


class NoiseMonitor(threading.Thread):
    def __init__(self, own_roots):
        super().__init__(daemon=True)
        self.own_roots, self.samples, self.stop_ev = own_roots, [], threading.Event()
        self.gpu = []

    def gpu_summary(self):
        """Busy samples only (sclk above idle): mean shader / memory clock, max temperatures, mean power, link."""
        busy = [g for g in self.gpu if g and g["sclk"] > 500] or [g for g in self.gpu if g]
        if not busy:
            return {}
        mean = lambda k: round(sum(g[k] for g in busy) / len(busy))
        top = lambda k: round(max(g[k] for g in busy))
        return {"sclk": mean("sclk"), "mclk": mean("mclk"), "t_junc_max": top("t_junc"), "t_mem_max": top("t_mem"),
                "watt": mean("watt"), "link": sorted({g["link"] for g in busy}), "n": len(busy),
                "vram_mib_max": top("vram_mib"), "gtt_mib_max": top("gtt_mib"),
                "cpu_mhz": mean("cpu_mhz"), "tctl_max": top("tctl"),
                **({"igpu_busy": mean("igpu_busy"), "igpu_vcn": mean("igpu_vcn"), "fclk_min": min(g["fclk"] for g in busy)}
                   if "igpu_busy" in busy[0] else {})}   # GTT growth = VRAM evicted to RAM

    def run(self):
        while not self.stop_ev.is_set():
            fc, top = foreign_cpu(3, self.own_roots)
            self.samples.append((fc, top, foreign_cpu.reclaim))
            self.gpu.append({**gpu_sample(), **host_sample()})

    def result(self):
        self.stop_ev.set()
        self.join(timeout=10)
        if not self.samples:
            self.reclaim = 0.0
            return 0.0, []
        avg = sum(s[0] for s in self.samples) / len(self.samples)
        self.reclaim = sum(s[2] for s in self.samples) / len(self.samples)
        worst = max(self.samples, key=lambda s: s[0])
        return avg, worst[1]


# ---- server runs
def render_preset(text, repo=None):
    """Fills the preset placeholders the way night_queue.py does (<REPO>, <STRATA_DATA>, <MODELS>), so a spec's base
    preset can be run directly; without it the server starts with a literal <STRATA_DATA> and dies before ready."""
    repo = repo or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    return (text.replace("<REPO>", repo)
                .replace("<STRATA_DATA>", "/home/dan/clone-of-d/Strata-data")
                .replace("<MODELS>", "/home/dan/clone-of-d/models"))


def make_config(base, arm, path):
    c = json.loads(render_preset(open(base, encoding="utf-8").read()))
    for k, v in (arm.get("env") or {}).items():
        if v is None:
            c["env"].pop(k, None)
        else:
            c["env"][k] = render_preset(str(v))   # an arm's value may carry <REPO> / <STRATA_DATA> / <MODELS> too (spec 126: the server died "cannot open <REPO>/data/...")
    a = c["args"]
    for k, v in (arm.get("args") or {}).items():
        if k in a:
            i = a.index(k)
            n = 2 if i + 1 < len(a) and not a[i + 1].startswith("--") else 1
            del a[i:i + n]
        if v is not None:
            a += [k] + ([render_preset(str(v))] if v != "" else [])
    if arm.get("drafting"):
        c["drafting"] = arm["drafting"]
    for k, v in (arm.get("config") or {}).items():   # server config keys (reasoning_budget_by_effort, rumination_close ...)
        if v is None:
            c.pop(k, None)
        else:
            c[k] = render_preset(v) if isinstance(v, str) else v   # (a "turn_log" of an arm carries <REPO> like the preset's)
    if arm.get("exe"):   # another build of the engine (e.g. build-hip-native/strata)
        exe = arm["exe"] if os.path.isabs(arm["exe"]) else str(ROOT / arm["exe"])
        c["exe"] = exe
    json.dump(c, open(path, "w"), indent=1)
    return c


OWN = []   # the server processes (Popen) this abtest started: stop_servers() ends these and what runs below them, nothing else
# "Another test or engine is running": the SAME anchored test as tools/pancake/queue_run.sh's BUSY pattern (test_abtest_core pins that it is the
# same string) - a real python running abtest.py / restore_check.py, or the build-hip engine binary - not a shell whose command line only
# mentions them.  SERVER adds the Python server of an engine, the process a crashed run leaves behind.  Both are matched against the command
# line with the arguments joined by single spaces, as pgrep -f does.
BUSY = r"^[^ ]*python[0-9.]* ([^ ]+ )*[^ ]*tools/pancake/(abtest|restore_check)\.py( |$)|^[^ ]*/build-(hip|updated)/strata( |$)"
SERVER = r"^[^ ]*python[0-9.]* ([^ ]+ )*[^ ]*serve/server\.py ([^ ]+ )*--engine strata( |$)"


def busy_processes():
    """(pid, command line) of the processes that make a start unsafe: a real abtest / restore_check / engine, or a server, that this
    abtest did not start (itself and what it started are skipped)."""
    tab = proc_table()
    mine, found, busy = tree(tab, [os.getpid()]), [], re.compile(f"{BUSY}|{SERVER}")
    for pid in sorted(set(tab) - mine):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").rstrip()
        except OSError:
            continue
        if busy.search(cmd):
            found.append((pid, cmd))
    return found


def running(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return st[st.rindex(")") + 2] not in "ZX"   # a zombie is over


def stop_servers(wait=120):
    """Ends the servers THIS abtest started and waits until they and the engines below them are gone (at most `wait` s, then the server is
    killed).  A signal goes only to a Popen of ours, never to a process found by name: another abtest's server, another session's server
    and a crashed run's leftover are left alone (before 2026-11-11 it ended every `server.py --engine strata` of the machine and waited
    for any process named strata)."""
    servers = [p for p in OWN if p.poll() is None]
    below = tree(proc_table(), [p.pid for p in servers]) - {p.pid for p in servers} if servers else set()   # the engine exe
    t0 = time.time()
    for p in servers:
        p.terminate()   # the server stops its engine and exits
    for p in servers:
        try:
            p.wait(max(1, wait - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            print(f"  WARNING: server pid {p.pid} still running {wait} s after SIGTERM: killing it", flush=True)
            p.kill()
            p.wait()
    OWN.clear()
    while time.time() - t0 < wait and any(running(pid) for pid in below):
        time.sleep(2)
    if servers:
        diag_at_stop()   # T-1006: the run's length for the settle and the next STARTDIAG
    for pid in sorted(x for x in below if running(x)):
        print(f"  WARNING: engine pid {pid} of this abtest's server still running {wait} s after it", flush=True)


SHARE_TUNE = {   # the "strata_tune" keys of a request (server.py sampling_keys): name -> (low, high, integer only)
    "spec_min_p": (0.0, 1.0, False), "pcie_frac": (0.0, 1.0, False), "prefill_pipe": (0.0, 262144.0, False), "aux_cpus": (0.0, 1.0, True)}
TUNE = {}   # the strata_tune object every request of the arm being run carries (empty: none)


def validate_overrides(ov):
    """[error] for an arm's "request_overrides": a dict of SHARE_TUNE keys with numbers inside their range (what the server forwards; anything
    else would be dropped silently by it and the arm would measure the base)."""
    if not isinstance(ov, dict):
        return [f"request_overrides must be an object, got {type(ov).__name__}"]
    bad = []
    for k, v in ov.items():
        if k not in SHARE_TUNE:
            bad.append(f"request_overrides.{k}: not a per-request knob the server forwards (one of {', '.join(sorted(SHARE_TUNE))})")
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            bad.append(f"request_overrides.{k}={v!r}: a number is expected")
        else:
            lo, hi, whole = SHARE_TUNE[k]
            if not lo <= float(v) <= hi or (whole and float(v) not in (0.0, 1.0)):
                bad.append(f"request_overrides.{k}={v!r}: outside {lo:g}..{hi:g}" + (" (0 or 1)" if whole else ""))
    return bad


SAMPLING = {"temperature": 0}   # the spec's "temperature" / "top_p" / "seed" keys replace it (see main)


class SlowLoad(Exception):
    """T-1022: the engine did not become ready (HTTP 503 / connection refused) within ABTEST_READY_MAX_S: the start is abandoned, not the block."""


def ready_max_s(env=None):
    """ABTEST_READY_MAX_S (default 900): the longest an engine start may stay 'not ready' (readiness wait + first requests)."""
    try:
        return float((env if env is not None else os.environ).get("ABTEST_READY_MAX_S", "900"))
    except ValueError:
        return 900.0


ENGINE_DIED = re.compile(r"stopped unexpectedly|restarts it|EngineDied|engine died|engine is stuck", re.I)   # serve/server.py: died_note() / EngineDied texts


def http_error_note(e):
    """The error message of an HTTPError's JSON body ("" when there is none)."""
    try:
        body = json.loads(e.read().decode("utf-8", "replace"))
        err = body.get("error", body) if isinstance(body, dict) else body
        return str(err.get("message", err) if isinstance(err, dict) else err)[:300]
    except (OSError, ValueError, AttributeError, TypeError):
        return ""


def engine_up():
    return any(p.poll() is None for p in OWN)


def request(url, text, max_tokens=512, clock=time.time, sleep=time.sleep, up=None, say=None, poll_s=5.0):
    """Returns the generated text.  T-1022 (2026-11-21, block us-p1-usS1-5of5x-b01 crashed on 'HTTP Error 503' while the engine was still loading at 0.2 GiB/s):
    HTTP 503 or a refused / reset connection while our engine process is alive means 'still loading': wait (poll_s), logging
    'SLOWLOAD waiting for the engine: HTTP 503, elapsed N s' every 30 s, until ABTEST_READY_MAX_S, then SlowLoad.  Engine gone (T-630: the 503 came
    after it exited): the error goes on as before."""
    body = {"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, **SAMPLING,
            "chat_template_kwargs": {"enable_thinking": False}}
    if TUNE:
        body["strata_tune"] = dict(TUNE)   # a shared start: this arm's per-request knobs
    t0, last = clock(), None
    while True:
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=1800))
            break
        except urllib.error.HTTPError as e:
            if e.code != 503 or ENGINE_DIED.search(http_error_note(e)):   # a 503 that says the engine died is a failed arm, not a load to wait for
                raise
            why, err = "HTTP 503", e
        except (urllib.error.URLError, ConnectionError) as e:
            why, err = f"{type(getattr(e, 'reason', e)).__name__}", e
        if not (up or engine_up)():
            raise err
        el = clock() - t0
        if el >= ready_max_s():
            raise SlowLoad(f"{why} after {el:.0f} s")
        if last is None or el - last >= 30:
            last = el
            (say or (lambda m: print(m, flush=True)))(f"SLOWLOAD waiting for the engine: {why}, elapsed {el:.0f} s")
        sleep(poll_s)
    try:
        return r["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


LINE = re.compile(r"prompt (\d+) tokens.*?read in \d+ ms \(([\d.]+) tok/s\), (\d+) generated in \d+ ms \(([\d.]+) tok/s\)"
                  r"(?:, drafts accepted (\d+) of (\d+))?")
KEEP_LINE = re.compile(r"--ram-keep-gib ([\d.]+):")
CAPPED_LINE = re.compile(r"capped: tier=(\w+) keep_gib=([\d.]+)")   # capped.sh's guess before the start (stderr -> the .out)
ARENA_KEEP_MAX, ARENA_BIG_GIB = 12, 33   # capped.sh's rule: the arena only with keep <= 12 GiB and >= 33 GiB free in 2 MiB blocks


def tier_of(text, keep=None, big=-1.0):
    """(tier, source) of one engine start, from its start-up lines (engine log) and the .out (server narration, capped.sh's
    stderr).  source "engine": what the engine did - "mmap" when it says "experts via mmap" (also after "not enough RAM for
    the expert arena": STRATA_RAM_KEEP_GIB above what the arena leaves, ~8% slower decode) or the server maps them
    (--mmap-experts), "arena" for "expert arena: ..." or the server's "experts loaded: N GiB at R GiB/s" (said after an
    arena load only; its "loading the experts into RAM" line comes for both tiers).  Else "capped": capped.sh's
    "capped: tier=..." line (its guess before the start).  Else "guess": capped.sh's rule on keep and big (big_free_gib
    before the start).  Else ("unknown", "none")."""
    if any(s in text for s in ("experts via mmap", "not enough RAM for the expert arena", "mapping the experts from the model files")):
        return "mmap", "engine"
    if "expert arena:" in text or "experts loaded:" in text:
        return "arena", "engine"
    m = CAPPED_LINE.search(text)
    if m:
        return m[1], "capped"
    if keep is not None and big >= 0:
        return ("arena" if keep <= ARENA_KEEP_MAX and big >= ARENA_BIG_GIB else "mmap"), "guess"
    return "unknown", "none"


def keep_gib(text, env):
    """STRATA_RAM_KEEP_GIB of one engine start: the engine's own "--ram-keep-gib W:" line, else capped.sh's "keep_gib=N",
    else the config's env, else this process's env (capped.sh passes it on), else capped.sh's default 12."""
    m = KEEP_LINE.search(text) or CAPPED_LINE.search(text)
    if m:
        return float(m[1] if m.re is KEEP_LINE else m[2])
    return float(env.get("STRATA_RAM_KEEP_GIB") or os.environ.get("STRATA_RAM_KEEP_GIB") or 12)


def log_lines(log):
    return Path(log).read_text(errors="replace").splitlines() if log and Path(log).exists() else []


def save_engine_log(log, s0, path):
    """Copies this start's lines of the shared engine log (the preset's "log", appended to by every start: the lines after
    the first s0; all of them if the file got shorter) to path, the attempt's <arm>-r<rep>-a<attempt>.engine.log."""
    lines = log_lines(log)
    Path(path).write_text("".join(line + "\n" for line in lines[s0 if s0 <= len(lines) else 0:]))


def regime_of(res, out_path, min_prefill, min_load):
    """T-1006: (slow, cold 64K prefill tok/s or None, pack load GiB/s or None) of one start.  The usS1 screen switched, for 10-15 min at a time, between a FAST state
    (cold 64K prompt 2150-2180 tok/s, engine log 'loaded 33.02 GiB at 1.2-1.4 GiB/s': the pack read came from the page cache) and a SLOW one (1470-1620 tok/s,
    0.36-0.55 GiB/s: the pack read came from the SSD); 14 of 14 slow starts and none of the fast ones were below 0.8 GiB/s."""
    pf = next((x.get("prompt_tps") for x in res.get("rows", []) if is_long(x["case"]) and x.get("prompt_tps")), None)
    lr = None
    try:
        m = re.findall(r"loaded [0-9.]+ GiB at ([0-9.]+) GiB/s", Path(out_path).with_suffix(".engine.log").read_text(errors="replace"))
        lr = float(m[-1]) if m else None
    except OSError:
        pass
    slow = (pf is not None and pf < min_prefill) or (lr is not None and lr < min_load)
    return slow, (round(pf) if pf else None), lr


def regime_pause(seconds, paths):
    """Idle `seconds`; meanwhile read `paths` once (sequential, read-only: the page cache gets the pack back).  Waits for the longer of the two."""
    t0 = time.time()
    for p in paths:
        files = [Path(p)] if Path(p).is_file() else sorted(x for x in Path(p).rglob("*") if x.is_file())
        for f in files:
            try:
                with open(f, "rb") as fh:
                    while fh.read(8 << 20):
                        pass
            except OSError:
                pass
    left = seconds - (time.time() - t0)
    if left > 0:
        time.sleep(left)


PREREAD_BLOCK = 16 << 20          # T-1006: read block of the pre-read (16 MiB)
PREREAD_AHEAD = 256 << 20         # posix_fadvise(WILLNEED) window kept ahead of the read position
PREREAD_FILES = ("--pack", "--native", "--ple-gguf")   # the config args whose files the engine loads (a directory: its regular files)


def preread_mode():
    """ABTEST_PREREAD: 0 / unset = off, 1 = the pre-read before the start (T-1006 first form), 2 = the just-in-time prefetch beside the engine's
    own load (T-1006 analysis: the engine pins its whole arena BEFORE it reads the file, so the cache a pre-read filled is evicted)."""
    v = os.environ.get("ABTEST_PREREAD", "0").strip()
    return 2 if v == "2" else 0 if v in ("", "0") else 1


def preread_enabled():
    """ABTEST_PREREAD=1 turns the pre-start pre-read on (the box's chains export 1; unset / 0 / 2 anywhere else: no pre-start read)."""
    return preread_mode() == 1


def preread_paths(cfg):
    """The model files the engine of this config loads, in the order of PREREAD_FILES, taken from the config's args: the --pack
    directory's regular files (not the tokenizer subdirectory), the --native gguf, the --ple-gguf.  Missing paths are left out."""
    args = cfg.get("args") or []
    out = []
    for flag in PREREAD_FILES:
        for i, v in enumerate(args[:-1]):
            if v != flag:
                continue
            p = Path(render_preset(str(args[i + 1])))
            found = sorted(x for x in p.iterdir() if x.is_file()) if p.is_dir() else [p] if p.is_file() else []
            out += [x for x in found if x not in out]
    return out


def cached_fraction(path):
    """Fraction of the file's pages in the page cache (mincore of a read-only mapping: no page is touched or read).  None when it
    cannot be told (no mincore, an error): the caller then reads."""
    try:
        import ctypes
        import mmap as _mm
        size = os.path.getsize(path)
        if size == 0:
            return 1.0
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, _mm.PROT_READ, _mm.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                return None
            try:
                page = os.sysconf("SC_PAGE_SIZE")
                n = (size + page - 1) // page
                vec = ctypes.create_string_buffer(n)
                if libc.mincore(addr, size, vec) != 0:
                    return None
                return sum(b & 1 for b in vec.raw[:n]) / n
            finally:
                libc.munmap(addr, size)
        finally:
            os.close(fd)
    except (OSError, ImportError, AttributeError, ValueError, TypeError):   # TypeError: no libc handle (Windows)
        return None


def preread_files(paths, max_s=90.0, budget=None, skip_at=0.95, cached=cached_fraction, say=None, clock=time.time):
    """T-1006 proactive pre-read: reads every file of `paths` once, sequentially (O_RDONLY, 16 MiB blocks, posix_fadvise WILLNEED a window
    ahead, data discarded) so the page cache holds the model when the engine starts and its load streams from RAM instead of faulting the
    SSD (the SLOW box state: pack load 0.36-0.9 GiB/s vs 1.2-1.4).  A file already >= `skip_at` cached is skipped; the total time is
    capped at `max_s`; a file that would take the planned total over `budget` bytes (what the page cache can hold) is skipped (reading it
    would evict the files read before).  Prints `PREREAD <file> <GiB> <seconds> ...`.  Returns the list of (name, bytes_read, seconds)."""
    say = say or (lambda m: print(m, flush=True))
    t0, planned, done = clock(), 0, []
    buf = bytearray(PREREAD_BLOCK)
    for p in paths:
        p = Path(p)
        try:
            size = p.stat().st_size
        except OSError:
            continue
        frac = cached(p)
        if frac is not None and frac >= skip_at:
            say(f"PREREAD {p.name} 0.00 0.0 s: skipped, {frac * 100:.0f}% of {size / 2**30:.2f} GiB already cached")
            done.append((p.name, 0, 0.0))
            continue
        if budget is not None and planned + size > budget:
            say(f"PREREAD {p.name} 0.00 0.0 s: skipped, {size / 2**30:.2f} GiB would take the planned {(planned + size) / 2**30:.1f} GiB over "
                f"the {budget / 2**30:.1f} GiB the page cache can hold")
            continue
        planned += size
        t1, n, capped = clock(), 0, False
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                adv = getattr(os, "posix_fadvise", None)
                if adv:
                    adv(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                ahead = 0
                with os.fdopen(fd, "rb", buffering=0, closefd=False) as fh:
                    while True:
                        if adv and n + PREREAD_AHEAD > ahead:
                            adv(fd, ahead, PREREAD_AHEAD, os.POSIX_FADV_WILLNEED)
                            ahead += PREREAD_AHEAD
                        got = fh.readinto(buf)
                        if not got:
                            break
                        n += got
                        if clock() - t0 > max_s:
                            capped = True
                            break
            finally:
                os.close(fd)
        except OSError as e:
            say(f"PREREAD {p.name} {n / 2**30:.2f} {clock() - t1:.1f} s: stopped ({type(e).__name__})")
            done.append((p.name, n, clock() - t1))
            continue
        dt = clock() - t1
        was = "?" if frac is None else f"{frac * 100:.0f}"
        say(f"PREREAD {p.name} {n / 2**30:.2f} {dt:.1f} s ({n / 2**30 / max(dt, 1e-9):.2f} GiB/s; was {was}% cached)"
            + (f": CAPPED at {max_s:g} s" if capped else ""))
        done.append((p.name, n, dt))
        if capped:
            break
    return done


PREREAD_STAMP = {}   # paths -> time of the last pre-read that no engine start has followed yet (start_server clears it)


def preread_for_config(cfg_or_path, once=False):
    """The pre-read of the files one config loads, when ABTEST_PREREAD is on (else nothing).  Called before the quiet gate of every start
    (the gate's foreign-CPU sample must not count it) and again, cheaply (the files are cached by then), inside start_server.  Budget:
    ABTEST_PREREAD_BUDGET_GIB (default 80% of RAM); time cap ABTEST_PREREAD_MAX_S (default 90).  once=True (start_server): nothing when the
    caller's pre-read for this config has run and no engine started since (a capped read is not repeated after the quiet gate)."""
    if not preread_enabled():
        return []
    try:
        cfg = cfg_or_path if isinstance(cfg_or_path, dict) else json.loads(Path(cfg_or_path).read_text(encoding="utf-8"))
        paths = preread_paths(cfg)
        if once and tuple(paths) in PREREAD_STAMP:
            return []
        PREREAD_STAMP[tuple(paths)] = time.time()
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        budget = float(os.environ.get("ABTEST_PREREAD_BUDGET_GIB", "0")) * 2**30 or 0.8 * ram
        return preread_files(paths, float(os.environ.get("ABTEST_PREREAD_MAX_S", "90")), budget)
    except (OSError, ValueError, KeyError, AttributeError) as e:   # never stops a test: the regime canary / REGIME-PAUSE stay the fallback
        print(f"PREREAD failed ({type(e).__name__}: {e}): carrying on", flush=True)
        return []


PREFETCH_LEAD = 4 << 30           # ABTEST_PREFETCH_LEAD_GIB: the most the prefetch may be ahead of the engine's own reads (the cache holds ~17 GiB beside the pinned arena)
PREFETCH_ARENA_MIN = 16 << 30     # ABTEST_PREFETCH_ARENA_MIN_GIB: anonymous RSS the engine has to reach (its pinned arena) before the prefetch starts
PREFETCH_WAIT_S = 40.0            # ABTEST_PREFETCH_WAIT_S: start anyway after this long without seeing the arena (a different engine, no /proc)


def proc_descendants(pid):
    """pids below `pid` (children, grandchildren ...) from /proc; [] when /proc cannot be read."""
    kids = {}
    try:
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    st = Path(f"/proc/{d}/stat").read_text()
                    kids.setdefault(int(st[st.rindex(")") + 2:].split()[1]), []).append(int(d))
                except (OSError, ValueError, IndexError):
                    pass
    except OSError:
        return []
    out, todo = [], [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k)
            todo.append(k)
    return out


def find_engine_pid(root_pid, want=("--serve",)):
    """The engine process under the server wrapper `root_pid`: the descendant whose command line has every string of `want` and 'strata'; None."""
    for k in proc_descendants(root_pid):
        try:
            cmd = Path(f"/proc/{k}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if all(w in cmd for w in want) and "strata" in cmd:
            return k
    return None


def _proc_field(path, key):
    try:
        for ln in Path(path).read_text().splitlines():
            if ln.startswith(key):
                return int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def proc_anon_rss(pid):
    """RssAnon of a process in bytes (/proc/<pid>/status), None when unreadable."""
    kb = _proc_field(f"/proc/{pid}/status", "RssAnon:")
    return None if kb is None else kb * 1024


def proc_rchar(pid):
    """Bytes the process has read with read() calls (/proc/<pid>/io rchar: its own, readable without privileges), None when unreadable."""
    return _proc_field(f"/proc/{pid}/io", "rchar:")


def prefetch_follow(path, pid, stop, lead=PREFETCH_LEAD, arena_min=PREFETCH_ARENA_MIN, wait_s=PREFETCH_WAIT_S, max_s=150.0, say=None,
                    clock=time.time, sleep=time.sleep, anon=proc_anon_rss, rchar=proc_rchar, block=PREREAD_BLOCK, alive=None):
    """T-1006 just-in-time prefetch (ABTEST_PREREAD=2): while the engine `pid` loads its experts from the gguf `path`, a reader keeps the file's
    next bytes in the page cache, in file order, never more than `lead` bytes ahead of what the engine itself has read (its rchar since the
    prefetch began).  Why not before the start: the engine pins its whole arena first (33 GiB, evicting the cache a pre-read filled; the cache
    beside it holds ~17 GiB of the 36.5 GiB file), then reads the file in layer order with 6 threads (0.5-1.3 GiB/s; one stream with 16 MiB
    blocks and WILLNEED reads 1.4-2.9 GiB/s on the same drive).  Waits until the engine's anonymous RSS has reached `arena_min` and stopped
    growing (the arena is pinned), or `wait_s` passed.  Stops at the end of the file, when `stop` is set (the server is ready) or after `max_s`.
    Returns (bytes_read, seconds, why)."""
    say = say or (lambda m: print(m, flush=True))
    alive = alive or (lambda: True)
    t0 = clock()
    last, still = -1, 0.0
    while not stop.is_set() and alive():
        a = anon(pid)
        if a is not None and a >= arena_min:
            if a == last and clock() - still >= 0.5:
                break
            if a != last:
                last, still = a, clock()
        if clock() - t0 > wait_s:
            break
        sleep(0.1)
    if stop.is_set() or not alive():
        say(f"PREFETCH {Path(path).name} 0.00 0.0 s: the engine was ready or gone before its arena was pinned")
        return 0, 0.0, "early"
    base = rchar(pid) or 0
    t1, n, why = clock(), 0, "eof"
    buf = bytearray(block)
    adv = getattr(os, "posix_fadvise", None)
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            if adv:
                adv(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            ahead = 0
            with os.fdopen(fd, "rb", buffering=0, closefd=False) as fh:
                while True:
                    if stop.is_set() or not alive():
                        why = "stopped"
                        break
                    if clock() - t0 > max_s:
                        why = "capped"
                        break
                    r = rchar(pid)
                    if r is not None and n - (r - base) > lead:     # far enough ahead: let the engine catch up
                        sleep(0.02)
                        continue
                    if adv and n + PREREAD_AHEAD > ahead:
                        adv(fd, ahead, PREREAD_AHEAD, os.POSIX_FADV_WILLNEED)
                        ahead += PREREAD_AHEAD
                    got = fh.readinto(buf)
                    if not got:
                        break
                    n += got
        finally:
            os.close(fd)
    except OSError as e:
        why = type(e).__name__
    dt = clock() - t1
    say(f"PREFETCH {Path(path).name} {n / 2**30:.2f} {dt:.1f} s ({n / 2**30 / max(dt, 1e-9):.2f} GiB/s; {why}; waited {t1 - t0:.1f} s for the arena)")
    return n, dt, why


def start_prefetch(cfg_path, srv_pid, say=None):
    """ABTEST_PREREAD=2: starts the just-in-time prefetch thread for the engine under server process `srv_pid` (the config's --native gguf: the
    file the experts are read from; the PLE table is read directly and the pack's files are small).  Returns (thread, stop_event), or
    (None, None) when the mode is off or the config has no --native file.  Never raises."""
    if preread_mode() != 2:
        return None, None
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        args = cfg.get("args") or []
        files = [Path(render_preset(str(args[i + 1]))) for i, v in enumerate(args[:-1]) if v == "--native"]
        files = [f for f in files if f.is_file()]
        if not files:
            return None, None
        env = os.environ
        kw = dict(lead=int(float(env.get("ABTEST_PREFETCH_LEAD_GIB", "4")) * 2**30),
                  arena_min=int(float(env.get("ABTEST_PREFETCH_ARENA_MIN_GIB", "16")) * 2**30),
                  wait_s=float(env.get("ABTEST_PREFETCH_WAIT_S", str(PREFETCH_WAIT_S))), max_s=float(env.get("ABTEST_PREREAD_MAX_S", "150")), say=say)
        stop = threading.Event()

        def run():
            try:
                t0, pid = time.time(), None
                while pid is None and not stop.is_set() and time.time() - t0 < 30:
                    pid = find_engine_pid(srv_pid)
                    if pid is None:
                        time.sleep(0.2)
                if pid is None:
                    (say or print)("PREFETCH: no engine process found under the server: nothing prefetched")
                    return
                prefetch_follow(files[0], pid, stop, alive=lambda: Path(f"/proc/{pid}").exists(), **kw)
            except Exception as e:   # noqa: BLE001 - never stops a test
                print(f"PREFETCH failed ({type(e).__name__}: {e}): carrying on", flush=True)
        th = threading.Thread(target=run, name="prefetch", daemon=True)
        th.start()
        return th, stop
    except (OSError, ValueError, KeyError, AttributeError) as e:
        print(f"PREFETCH failed ({type(e).__name__}: {e}): carrying on", flush=True)
        return None, None


# ---- T-1006: settle after a long run + one STARTDIAG / STARTLOAD line pair per engine start (reads of /proc and /sys only, nothing here may stop a test)
SETTLE_RUN_S = 130.0   # ABTEST_SETTLE_RUN_S: a previous engine run (start to stop) of at least this long (the runs that hold the 64K long-decode case) triggers the settle
DIAG = {"start": None, "stop": None, "run_s": None, "snap": None}   # time of the last engine start / stop, the run's length, the diag snapshot taken at that start
_LOADED = re.compile(r"loaded ([0-9.]+) GiB at ([0-9.]+) GiB/s")


def settle_after_long(say=print, sleep=time.sleep, env=None):
    """ABTEST_SETTLE_AFTER_LONG_S (default 0 = off): when the previous engine run of this process lasted >= ABTEST_SETTLE_RUN_S (130) s, idle this many seconds
    BEFORE the next engine start (called before the pre-read and the quiet gate; no process of ours runs: stop_servers() has ended the engine, the prefetch
    thread is joined).  ABTEST_SETTLE_MIN_S (T-1020 RIGOR, default 0 = off): idle at least this many seconds before EVERY start, the first one of the process too; the longer of the two
    applies.  Logs `SETTLE <s> after a <run> s run` (`after a NA s run` before a process's first start).  Returns the seconds waited (0: nothing)."""
    try:
        env = os.environ if env is None else env
        s_long = float(env.get("ABTEST_SETTLE_AFTER_LONG_S", "0") or 0)
        s_min = float(env.get("ABTEST_SETTLE_MIN_S", "0") or 0)
        run = DIAG["run_s"]
        s = s_long if (s_long > 0 and run is not None and run >= float(env.get("ABTEST_SETTLE_RUN_S", str(SETTLE_RUN_S)))) else 0.0
        s = max(s, s_min)
        if s <= 0:
            return 0.0
        say(f"SETTLE {s:g} after a {('%.0f' % run) if run is not None else 'NA'} s run")
        sleep(s)
        return s
    except (ValueError, TypeError, OSError):
        return 0.0


def _kv(path, keys):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) > 1 and p[0].rstrip(":") in keys:
                out[p[0].rstrip(":")] = int(p[1])
    return out


def diag_snapshot(proc="/proc", sysd="/sys", dev="nvme0n1"):
    """The numbers of one STARTDIAG line, each None when unreadable: nvme sectors read / written and io_ticks (ms) from diskstats, meminfo Cached /
    Mlocked / MemAvailable (kB), the nvme hwmon temperature (C), compact_stall from vmstat.  Reads of /proc and /sys only."""
    d = {"rd": None, "wr": None, "io": None, "cached": None, "mlocked": None, "avail": None, "temp": None, "stall": None}
    try:
        for line in Path(f"{proc}/diskstats").read_text().splitlines():
            p = line.split()
            if len(p) > 12 and p[2] == dev:
                d["rd"], d["wr"], d["io"] = int(p[5]), int(p[9]), int(p[12])
    except (OSError, ValueError):
        pass
    try:
        m = _kv(f"{proc}/meminfo", ("Cached", "Mlocked", "MemAvailable"))
        d["cached"], d["mlocked"], d["avail"] = m.get("Cached"), m.get("Mlocked"), m.get("MemAvailable")
    except (OSError, ValueError):
        pass
    try:
        d["stall"] = _kv(f"{proc}/vmstat", ("compact_stall",)).get("compact_stall")
    except (OSError, ValueError):
        pass
    try:
        cands = sorted(Path(sysd).glob("class/nvme/nvme0/hwmon*/temp1_input")) or sorted(Path(sysd).glob("class/hwmon/hwmon*/temp1_input"))
        for c in cands:
            if "nvme" in str(c) or "nvme" in c.parent.joinpath("name").read_text().strip():
                d["temp"] = int(c.read_text()) / 1000.0
                break
    except (OSError, ValueError):
        pass
    return d


def startdiag_line(snap, prev, prev_run_s, gap_s, now):
    """`STARTDIAG <ts> prev_run_s=.. gap_s=.. rd_sect=.. wr_sect=.. io_ticks_ms=.. d_rd_sect=.. d_wr_sect=.. d_io_ticks_ms=.. cached_kb=.. mlocked_kb=..
    memavail_kb=.. nvme_temp_c=.. compact_stall_d=..` (deltas since the previous engine start of this process; NA where unknown)."""
    def f(v, fmt="{}"):
        return "NA" if v is None else fmt.format(v)

    def dl(k):
        return None if snap.get(k) is None or not prev or prev.get(k) is None else snap[k] - prev[k]
    return (f"STARTDIAG {time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now))} prev_run_s={f(prev_run_s, '{:.0f}')} gap_s={f(gap_s, '{:.0f}')} "
            f"rd_sect={f(snap['rd'])} wr_sect={f(snap['wr'])} io_ticks_ms={f(snap['io'])} d_rd_sect={f(dl('rd'))} d_wr_sect={f(dl('wr'))} "
            f"d_io_ticks_ms={f(dl('io'))} cached_kb={f(snap['cached'])} mlocked_kb={f(snap['mlocked'])} memavail_kb={f(snap['avail'])} "
            f"nvme_temp_c={f(snap['temp'], '{:.0f}')} compact_stall_d={f(dl('stall'))}")


def startload_line(text, now):
    """`STARTLOAD <ts> loaded X GiB at Y GiB/s rate=Y` from the last 'loaded X GiB at Y GiB/s' of `text` (NA when there is none)."""
    m = _LOADED.findall(text or "")
    body = f"loaded {m[-1][0]} GiB at {m[-1][1]} GiB/s rate={m[-1][1]}" if m else "loaded NA GiB at NA GiB/s rate=NA"
    return f"STARTLOAD {time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now))} {body}"


def diag_at_start(say=print, now=time.time, snapshot=diag_snapshot):
    """Called right before an engine starts: prints the STARTDIAG line and records this start.  Never raises."""
    try:
        t = now()
        snap = snapshot()
        gap = None if DIAG["start"] is None else t - DIAG["start"]
        say(startdiag_line(snap, DIAG["snap"], DIAG["run_s"], gap, t))
        DIAG.update(start=t, stop=None, snap=snap)
    except Exception as e:   # noqa: BLE001 - the diag never stops a test
        try:
            say(f"STARTDIAG failed ({type(e).__name__}): carrying on")
        except Exception:   # noqa: BLE001
            pass


def diag_at_stop(now=time.time):
    """Called when stop_servers() ended at least one server: the length of the run that just ended (start to stop).  Never raises."""
    try:
        if DIAG["start"] is not None and DIAG["stop"] is None:
            DIAG["stop"] = now()
            DIAG["run_s"] = DIAG["stop"] - DIAG["start"]
    except Exception:   # noqa: BLE001
        pass


def diag_load(log_out, cfg_path, log_size, say=print, now=time.time):
    """Called when the engine is ready: the STARTLOAD line from the server's output, else from what the engine log gained since `log_size`."""
    try:
        text = Path(log_out).read_text(errors="replace")
        if not _LOADED.search(text):
            try:
                log = json.loads(Path(cfg_path).read_text()).get("log")
                with open(log, "rb") as fh:
                    fh.seek(log_size or 0)
                    text = fh.read().decode("utf-8", "replace")
            except (OSError, ValueError, TypeError):
                pass
        say(startload_line(text, now()))
    except Exception as e:   # noqa: BLE001 - the diag never stops a test
        try:
            say(f"STARTLOAD failed ({type(e).__name__}): carrying on")
        except Exception:   # noqa: BLE001
            pass


def start_server(cfg_path, log_out, port, ready_wait=None):
    """Starts the engine server for a config and waits for its "ready: http" line.  Returns (process, None), or
    (None, "server died before ready" / "slow load: server not ready after N s") - the caller stops the servers.  T-1022: ready_wait
    defaults to ABTEST_READY_MAX_S (900 s); past it the start is abandoned (it used to carry on into a first request that crashed on HTTP 503)."""
    if ready_wait is None:
        ready_wait = ready_max_s()
    env = dict(os.environ, LD_LIBRARY_PATH="/opt/rocm/core-10.0/lib", HIP_VISIBLE_DEVICES="0")
    env.setdefault("STRATA_TUNED_FLAGS", "0")   # an arm is exactly its config: the server adds no per-hardware tuned flags (strata_control/tuned_flags.py)
    preread_for_config(cfg_path, once=True)   # T-1006: a no-op when the caller did it already, or ABTEST_PREREAD is off
    try:
        log_size = os.path.getsize(json.loads(Path(cfg_path).read_text()).get("log"))   # STARTLOAD: the engine log is appended to
    except (OSError, ValueError, TypeError):
        log_size = 0
    diag_at_start(lambda s: print(s, flush=True))   # T-1006: STARTDIAG, one line per engine start
    with open(log_out, "w") as lf:
        srv = subprocess.Popen([str(ROOT / "tools/pancake/capped.sh"), PY, "terminal/serve/server.py", "--engine", "strata", "--config",
                                cfg_path, "--port", str(port)], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
    OWN.append(srv)
    PREREAD_STAMP.clear()   # this engine evicts the files: the next start reads them again
    pf_thread, pf_stop = start_prefetch(cfg_path, srv.pid)   # T-1006 ABTEST_PREREAD=2: beside the engine's own load; (None, None) when off
    try:
        t0, say_at = time.time(), 60
        while time.time() - t0 < ready_wait:
            txt = Path(log_out).read_text(errors="replace")
            if "ready: http" in txt:
                diag_load(log_out, cfg_path, log_size, lambda s: print(s, flush=True))   # T-1006: STARTLOAD, the load rate of this start
                return srv, None
            if srv.poll() is not None or "EngineDied" in txt:
                return None, "server died before ready"
            if time.time() - t0 >= say_at:   # T-1022: a slow load says so (the same line as the first request's wait)
                say_at += 60
                print(f"SLOWLOAD waiting for the engine: not ready, elapsed {time.time() - t0:.0f} s", flush=True)
            time.sleep(1)      # T-1006: was 3 s (about 1.5 s lost per start on average); the file is read again, nothing else waits
        if ready_wait <= 0:
            return srv, None   # (tests: no wait)
        return None, f"slow load: server not ready after {ready_wait:.0f} s"   # T-1022: abandoned; the caller stops the engine and redoes the start once
    finally:
        if pf_stop is not None:   # no read may run beside a measured request: the prefetch stops with the first of ready / died / not ready in time
            pf_stop.set()
            pf_thread.join(5)
            if pf_thread.is_alive():   # a read stuck in the kernel: daemon thread, it never holds the engine, it only ends late
                print("PREFETCH: still inside a read after the stop: left to end by itself", flush=True)


def token_check(url, P, cases):
    """Prints the server's own token count (count_tokens: renders and tokenizes, the model does not run) of each long* case
    before it is sent.  Best effort: a server without the endpoint, or a failure, only prints a note."""
    for c in cases:
        if not is_long(c):
            continue
        try:
            body = {"model": "x", "messages": [{"role": "user", "content": P[c]}]}
            req = urllib.request.Request(url + "/v1/messages/count_tokens", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            n = json.load(urllib.request.urlopen(req, timeout=300))["input_tokens"]
            tgt = LONG_TARGET.get(c)
            off = f" (target {tgt}{'' if abs(n / tgt - 1) <= 0.08 else ', MORE THAN 8% OFF'})" if tgt else ""
            print(f"  {c}: {n} prompt tokens by count_tokens{off}", flush=True)
        except Exception as e:   # noqa: BLE001 - informational only
            print(f"  {c}: count_tokens unavailable ({type(e).__name__})", flush=True)


def n_requests(c, per_run):
    """Requests per server for case c: a prefill case is read once (minutes each), the others per_run times."""
    return 1 if is_long(c) else per_run


def run_arm(name, cfg_path, cfg, cases, P, log_out, port, *args, **kw):
    """_run_arm; when it raises (a request fails with HTTP 503 after the engine exited, T-630) the attempt's engine log is
    still copied to <arm>-r<rep>-a<attempt>.engine.log before the error goes on: it used to be lost with the crash."""
    log = cfg.get("log")
    s0 = len(log_lines(log))   # as _run_arm: this start's lines come after s0
    try:
        return _run_arm(name, cfg_path, cfg, cases, P, log_out, port, *args, **kw)
    except SlowLoad as e:   # T-1022: the engine never became ready: the start is abandoned (engine stopped, log kept), the caller redoes it once
        try:
            save_engine_log(log, s0, Path(log_out).with_suffix(".engine.log"))
        except OSError:
            pass
        stop_servers()
        return None, f"slow load: {e}"
    except BaseException:
        try:
            save_engine_log(log, s0, Path(log_out).with_suffix(".engine.log"))
        except OSError:
            pass
        raise


def _run_arm(name, cfg_path, cfg, cases, P, log_out, port, per_run=1, passes=1, warmup=0):
    """One engine start: warmup throwaway passes, then `passes` measured passes (a pass = every case once, n_requests each).
    warmup 0: the single short warm-up request instead (as before)."""
    log = cfg.get("log")
    s0, big0 = len(log_lines(log)), big_free_gib()   # the engine log is appended to: this start's lines come after s0
    engine_log = Path(log_out).with_suffix(".engine.log")   # this start's engine lines (promote.py / switch_report.py read it)
    srv, err = start_server(cfg_path, log_out, port)
    if err:
        save_engine_log(log, s0, engine_log)
        if err.startswith("slow load"):
            stop_servers()   # the engine is alive but not ready: end it before the redo
        return None, err
    url = f"http://127.0.0.1:{port}"
    if not warmup:
        request(url, P["short"])                          # warm-up, not counted
    token_check(url, P, cases)
    lines = log_lines(log)
    n0 = len(lines)
    start_text = "\n".join(lines[s0 if s0 <= n0 else 0:])
    plan = [(k, c) for k in range(warmup + passes) for c in cases for _ in range(n_requests(c, per_run))]
    nwarm = sum(1 for k, _ in plan if k < warmup)
    for k, c in plan[:nwarm]:
        request(url, case_text(P, c, k), MAXTOK.get(c, 512))
    mon = NoiseMonitor([srv.pid])
    mon.start()
    texts = {}
    for k, c in plan[nwarm:]:
        t = request(url, case_text(P, c, k), MAXTOK.get(c, 512))
        if not is_long(c):   # a long* prompt has a unique first line: its text is not comparable between arms
            texts[c] = hashlib.sha1(t.encode()).hexdigest()[:16]
    noise, top = mon.result()
    save_engine_log(log, s0, engine_log)
    rows = []
    for line in log_lines(log)[n0:]:
        m = LINE.search(line)
        # Flash-Next: "strata serve: prompt N tokens ..."; the Qwen3.6 (q36) engine: "strata serve: session S: prompt N tokens ..."
        if m and ("strata serve: prompt" in line or "strata serve: session" in line):
            acc = int(m[5]) / int(m[6]) if m[5] and int(m[6]) > 0 else None
            rows.append({"prompt": int(m[1]), "prompt_tps": float(m[2]), "gen": int(m[3]), "decode_tps": float(m[4]),
                         "accept": acc})
    stop_servers()
    want = len(plan)
    if len(rows) > want:   # an extra engine line (a retried / re-read request): the last ones are the cases'
        rows = rows[-want:]
    if len(rows) != want:
        return None, f"expected {want} engine lines, got {len(rows)}"
    for (k, c), r in zip(plan, rows):
        r["case"] = c
        if passes > 1 or warmup:   # block / warm-up runs only: the old single-pass rows stay as they were
            r["pass"], r["warm"] = k, k > 0
        if is_long(c) and LONG_TARGET.get(c) and abs(r["prompt"] / LONG_TARGET[c] - 1) > 0.08:
            print(f"  WARNING {c}: the engine read {r['prompt']} prompt tokens, target {LONG_TARGET[c]} (more than 8% off: adjust LONG_CPT)",
                  flush=True)
    res = {"rows": rows[nwarm:], "texts": texts, "noise": noise, "noise_top": top, "reclaim": round(mon.reclaim, 2),
           "gpu": mon.gpu_summary(), "big_free_gib": round(big_free_gib(), 1)}
    if warmup:
        res["warmup_rows"] = rows[:nwarm]
    start_text += "\n" + Path(log_out).read_text(errors="replace")
    keep = keep_gib(start_text, cfg.get("env") or {})
    tier, source = tier_of(start_text, keep, big0)
    res.update(tier=tier, tier_source=source, keep_gib=keep, big_free_gib_start=round(big0, 1))
    return res, None


SHARE_IDLE_S = 10.0   # ABTEST_SHARE_IDLE_S: idle between two arms inside a shared start


def share_idle_s():
    try:
        return max(0.0, float(os.environ.get("ABTEST_SHARE_IDLE_S", SHARE_IDLE_S)))
    except ValueError:
        return SHARE_IDLE_S


def share_groups(base, spec, arms, work):
    """[[arms]] in order of first appearance: the arms whose rendered server config is identical (make_config's output; request_overrides are not
    part of it) share an engine start.  Also checks the overrides; a bad one raises SystemExit naming the arm."""
    keys, groups = {}, []
    for arm in arms:
        a = spec["arms"][arm]
        errs = validate_overrides(a.get("request_overrides") or {})
        if errs:
            raise SystemExit(f"abtest: arm {arm!r}: " + "; ".join(errs))
        cfg = make_config(base, a, str(work / f"_key-{len(keys)}.json"))
        cfg.pop("log", None)
        key = json.dumps(cfg, sort_keys=True)
        if key not in keys:
            keys[key] = len(groups)
            groups.append([])
        groups[keys[key]].append(arm)
    for p in work.glob("_key-*.json"):
        p.unlink()
    return groups


def share_order(group, r):
    """The arms of one shared start in run order: the warm-up arm first, the closing base last, the others A B C ... in even rounds and reversed in odd
    ones (position balance across the rounds)."""
    first = [x for x in group if x == WARM_ARM]
    last = [x for x in group if x == DRIFT_ARM]
    mid = [x for x in group if x not in (WARM_ARM, DRIFT_ARM)]
    return first + (mid if r % 2 == 0 else mid[::-1]) + last


def run_group(order, arm_specs, cfg_path, cfg, cases, P, log_out, port, per_run=1, passes=1, warmup=0, idle=0.0, sleep=time.sleep):
    """One engine start for the arms in `order`: ({arm: result in _run_arm's shape}, None), or (None, error).  See the module doc ("Shared start")."""
    log = cfg.get("log")
    s0, big0 = len(log_lines(log)), big_free_gib()
    engine_log = Path(log_out).with_suffix(".engine.log")
    srv, err = start_server(cfg_path, log_out, port)
    if err:
        save_engine_log(log, s0, engine_log)
        if err.startswith("slow load"):
            stop_servers()
        return None, err
    url = f"http://127.0.0.1:{port}"
    TUNE.clear()
    if not warmup:
        request(url, P["short"])   # the start's warm-up, not counted
    token_check(url, P, cases)
    lines = log_lines(log)
    n0 = len(lines)
    start_text = "\n".join(lines[s0 if s0 <= n0 else 0:])
    plain = [c for c in cases if not is_long(c)]
    entries, texts, noise = [], {}, {}
    tag = 0   # the "[pass n]" number: never reused in this start, so no arm reads another arm's cached conversation
    for pos, arm in enumerate(order):
        TUNE.clear()
        TUNE.update(arm_specs[arm].get("request_overrides") or {})
        if pos:
            sleep(idle)
        texts[arm] = {}
        for c in plain:   # the probe: the plain prompt, the same in every arm (text hash = exactness), its row is dropped
            t = request(url, case_text(P, c, 0), MAXTOK.get(c, 512))
            entries.append((arm, "probe", c, 0))
            texts[arm][c] = hashlib.sha1(t.encode()).hexdigest()[:16]
        plan = [(k, c) for k in range(warmup + passes) for c in cases for _ in range(n_requests(c, per_run))]
        nwarm = sum(1 for k, _ in plan if k < warmup)
        for k, c in plan[:nwarm]:
            tag += 1
            request(url, case_text(P, c, tag), MAXTOK.get(c, 512))
            entries.append((arm, "warm", c, k))
        mon = NoiseMonitor([srv.pid])
        mon.start()
        for k, c in plan[nwarm:]:
            tag += 1
            request(url, case_text(P, c, tag), MAXTOK.get(c, 512))
            entries.append((arm, "meas", c, k))
        noise[arm] = mon.result() + (round(mon.reclaim, 2), mon.gpu_summary())
    TUNE.clear()
    save_engine_log(log, s0, engine_log)
    rows = []
    for line in log_lines(log)[n0:]:
        m = LINE.search(line)
        if m and ("strata serve: prompt" in line or "strata serve: session" in line):
            acc = int(m[5]) / int(m[6]) if m[5] and int(m[6]) > 0 else None
            rows.append({"prompt": int(m[1]), "prompt_tps": float(m[2]), "gen": int(m[3]), "decode_tps": float(m[4]), "accept": acc})
    stop_servers()
    if len(rows) > len(entries):
        rows = rows[-len(entries):]
    if len(rows) != len(entries):
        return None, f"expected {len(entries)} engine lines, got {len(rows)}"
    start_text += "\n" + Path(log_out).read_text(errors="replace")
    keep = keep_gib(start_text, cfg.get("env") or {})
    tier, source = tier_of(start_text, keep, big0)
    out = {}
    for pos, arm in enumerate(order):
        mine = [(e, r) for e, r in zip(entries, rows) if e[0] == arm]
        meas, warm = [], []
        for (_, kind, c, k), r in mine:
            if kind == "probe":
                continue
            r["case"] = c
            if passes > 1 or warmup:
                r["pass"], r["warm"] = k, k > 0
            if is_long(c) and LONG_TARGET.get(c) and abs(r["prompt"] / LONG_TARGET[c] - 1) > 0.08:
                print(f"  WARNING {arm} {c}: the engine read {r['prompt']} prompt tokens, target {LONG_TARGET[c]} (more than 8% off: adjust LONG_CPT)", flush=True)
            (warm if kind == "warm" else meas).append(r)
        nz, top, recl, gpu = noise[arm]
        res = {"rows": meas, "texts": texts[arm], "noise": nz, "noise_top": top, "reclaim": recl, "gpu": gpu, "big_free_gib": round(big_free_gib(), 1)}
        if warmup:
            res["warmup_rows"] = warm
        res.update(tier=tier, tier_source=source, keep_gib=keep, big_free_gib_start=round(big0, 1))
        out[arm] = res
    return out, None


def run_shared(a, spec, arms, cases, reps, per_run, base, work, P, opts, out, soft_over, deff, bar_stop, robust):
    """The shared-start loop of main(): ([records kept for the summary], exit code or None).  One engine start per (round, engine config) - see run_group."""
    groups = share_groups(base, spec, arms, work)
    rounds, passes = (reps, 1) if a.block <= 0 else (max(2, -(-reps // a.block)), a.block)
    opts["passes"], opts["share_start"] = passes, True
    print(f"shared start: {len(arms)} arms in {len(groups)} engine start(s) a round, {rounds} round(s): "
          + " | ".join(" ".join(g) for g in groups), flush=True)
    records, kept, deaths, n_start = [], [], 0, 0
    idle = share_idle_s()
    for r in range(rounds):
        if (not a.no_early_stop and a.tier == "confirm" and r >= 2 and r % 2 == 0
                and (decided_bar(select(kept)[0], arms, cases, bar_stop, least=ROBUST_MIN if robust else 2, deff=deff) if bar_stop is not None else
                     decided(select(kept)[0], arms, cases, least=ROBUST_MIN if robust else 2, deff=deff))):
            print(f"early stop after {r} rounds of shared starts", flush=True)
            break
        for gi, group in enumerate(groups):
            if soft_over():
                print(f"SOFT-STOP: no new shared start (ABTEST_SOFT_STOP_S) for round {r} group {gi}", flush=True)
                return kept, None
            order = share_order(group, r)
            regime_on = bool(a.regime_pause) and (a.regime_all or any(x in (WARM_ARM, "updated", DRIFT_ARM) or x.startswith("base-m") for x in group))
            regime_max = a.regime_retries if a.regime_all else 1
            regime_n, slow_n = 0, 0
            for attempt in range(a.retries + 1 + (regime_max if regime_on else 0) + 1):
                cfg_path = str(work / f"share{gi}.json")
                cfg = make_config(base, spec["arms"][order[0]], cfg_path)
                settle_after_long(lambda s: print(s, flush=True))
                preread_for_config(cfg)
                quiet_gate(a.max_load, a.foreign_cpu, [], a.max_wait)
                ROT[1] = r
                n_start += 1
                sid = f"{work.name}-s{n_start}"
                log_out = str(work / f"share{gi}-r{r}-a{attempt}.out")
                try:
                    res, err = run_group(order, spec["arms"], cfg_path, cfg, cases, P, log_out, a.port, per_run, passes, a.warmup, idle)
                except SlowLoad as e:
                    res, err = None, f"slow load: {e}"
                except Exception as e:   # noqa: BLE001  a traceback never kills the batch: this start is invalid
                    note = http_error_note(e) if isinstance(e, urllib.error.HTTPError) else ""
                    res, err = None, f"start crashed ({type(e).__name__}: {e}{': ' + note if note else ''})"
                    TUNE.clear()
                if err:
                    print(f"round {r} start {sid} ({' '.join(order)}): FAILED ({err})", flush=True)
                    TUNE.clear()
                    if err.startswith(("slow load", "start crashed")):
                        print(f"START-FAILED {sid} {err}", flush=True)
                        stop_servers()
                    if err.startswith("slow load") and slow_n < 1:
                        slow_n += 1
                        regime_pause(a.regime_pause, a.regime_preread or [])
                        continue
                    if "died" in err and not err.startswith("start crashed"):
                        deaths += 1
                        if deaths >= 2:
                            print(f"ABORT: the server died twice before ready (free RAM in 2 MiB blocks: {big_free_gib():.0f} GiB). Partial results below.", flush=True)
                            return kept, 2
                        continue
                    break
                recs = []
                for pos, arm in enumerate(order):
                    rs = res[arm]
                    clean = rs["noise"] <= a.foreign_cpu and rs["reclaim"] <= RECLAIM_MAX
                    nxt = max((x["attempt"] for x in records if x["arm"] == arm and x["rep"] == r), default=-1) + 1
                    recs.append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rep": r, "arm": arm, "attempt": nxt, "clean": clean, **rs, "opts": opts,
                                 "engine_start_id": sid, "start_pos": pos, "share_group": order})
                slow, pf, lr = False, None, None
                if regime_on:
                    slow, pf, lr = regime_of({"rows": [x for rr in recs for x in rr["rows"]]}, log_out, a.regime_prefill_min, a.regime_load_min)
                    for rr in recs:
                        rr["regime"] = {"slow": bool(slow), "prefill": pf, "load": lr, "discarded": bool(slow and regime_n < regime_max)}
                for rr in recs:
                    records.append(rr)
                    out.write(json.dumps(rr) + "\n")
                    out.flush()
                    desc = " ".join(f"{x['case']} {x['decode_tps']:.1f}" + (f"/{x['prompt_tps']:.0f}p {x['prompt']}t" if is_long(x["case"]) else "") for x in rr["rows"])
                    print(f"round {r} {rr['arm']:20s} [{sid} pos {rr['start_pos']}] {desc}  foreign CPU {rr['noise']:.0f}% {rr['noise_top']}"
                          f"{'' if rr['clean'] else '  noisy by the proxies: kept (a shared start is not repeated for noise)'}", flush=True)
                if regime_on and slow and regime_n < regime_max:
                    regime_n += 1
                    print(f"REGIME-PAUSE {sid}: SLOW box state (cold 64K prefill {pf}, pack load {lr} GiB/s): idle {a.regime_pause:g} s, then this start runs again", flush=True)
                    regime_pause(a.regime_pause, a.regime_preread or [])
                    continue
                kept.extend(recs)
                break
    return kept, None


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, T95.get(n - 1, 2.0) * sd / math.sqrt(n)


def paired(results, a, b, c):
    """[a - b] of case c's metric, paired by repetition: the same rep (ABBA round), pass and request slot (with every slot
    present: the same pairs as in list order; a rep or pass that one arm lacks is left out instead of shifting the rest).
    An attempt without "rep" counts by its place in the list."""
    def keyed(arm):
        return {(res.get("rep", j), row.get("pass", 0), i): row[metric(c)]
                for j, res in enumerate(results.get(arm, [])) for row, i in request_slots(res) if row["case"] == c}
    ka, kb = keyed(a), keyed(b)
    return [ka[k] - kb[k] for k in sorted(ka.keys() & kb.keys())]


def decided(results, arms, cases, floor=1.5, least=2, deff=1.0):
    """True when every arm/case either has an interval that excludes 0 or one narrower than floor % of base (and at least
    `least` values: the robust outlier rule judges only from ROBUST_MIN on; deff: as in summary)."""
    base = arms[0]
    for c in cases:
        key = metric(c)
        vals = {a: [r[key] for res in results.get(a, []) for r in res["rows"] if r["case"] == c] for a in arms}
        if len(vals[base]) < least:
            return False
        bm = sum(vals[base]) / len(vals[base])
        for a in arms[1:]:
            d = paired(results, a, base, c)
            if len(d) < least:
                return False
            dm, dh = ci(d)
            dh *= math.sqrt(deff)
            if not (abs(dm) > dh or dh / bm * 100 < floor):
                return False
    return True


def arm_status(results, arms, cases, arm, bar=2.0, floor=-3.0, least=2, deff=1.0):
    """Where one arm stands against the standing bars, from the paired differences so far: "promote" (some case's interval
    lies wholly at or above `bar` % of base and no case's lies below `floor` %), "drop" (some case's interval lies wholly below
    `floor`, or every case's lies below `bar`: the bar cannot be reached any more), else None (undecided)."""
    base = arms[0]
    his, los = [], []
    for c in cases:
        d = paired(results, arm, base, c)
        vb = [r[metric(c)] for res in results.get(base, []) for r in res["rows"] if r["case"] == c]
        if len(d) < least or not vb:
            return None
        dm, dh = ci(d)
        bm = sum(vb) / len(vb)
        if bm <= 0 or dh != dh:
            return None
        dh *= math.sqrt(deff)
        los.append((dm - dh) / bm * 100)
        his.append((dm + dh) / bm * 100)
    if any(h < floor for h in his) or all(h < bar for h in his):
        return "drop"
    if any(lo >= bar for lo in los) and all(lo >= floor for lo in los):
        return "promote"
    return None


def decided_bar(results, arms, cases, bar=2.0, floor=-3.0, least=2, deff=1.0):
    """--bar-stop: True when every non-base arm is decided against the bar (arm_status), not merely against 0 as `decided`
    does: an arm whose gain is real but below the bar stays 'no difference' for the old rule until the floor of 1.5% precision
    is reached, here it stops as soon as its interval cannot reach the bar."""
    return all(arm_status(results, arms, cases, a, bar, floor, least, deff) for a in arms[1:])


def schedule(arms, reps, block=0):
    """([(round, arm)], passes per start): engine starts in A B B A order (every arm once per round, odd rounds reversed, so
    each arm sees early and late slots equally).  block 0: one start per rep.  block N: N passes per start and
    max(2, ceil(reps / N)) rounds: at least 2 starts per arm, so start-to-start variance stays in the interval."""
    rounds, passes = (reps, 1) if block <= 0 else (max(2, -(-reps // block)), block)
    return [(r, x) for r in range(rounds) for x in (arms if r % 2 == 0 else arms[::-1])], passes


ROBUST_Z = 3.5        # modified z-score cut (Iglewicz & Hoaglin 1993: |0.6745 (x - median) / MAD| > 3.5)
ROBUST_FLOOR = 0.025  # the spread estimate never below 2.5% of the median: the MAD of 4-6 values often sits in one tight cluster
                      # (base edit 143.3-143.9, MAD 0.3%) while quiet, kept attempts spread more (186-kern-hip-confirm: base edit
                      # 133.4-143.9, SD ~2.6%); with the 3.5 cut a value must be ~9% off its median, and the slow engine states
                      # in the 2026-11-11 data are 10-35% off (short 93-111 and edit 93-111 against 124 / 143)
ROBUST_MIN = 3        # fewer values in a group: nothing is judged (a median of two is no reference)
SLOW_START = ROBUST_Z * ROBUST_FLOOR   # 8.75%: a start this far below its arm's reference start on some case is a slow engine
                      # state (whole start slow, 10-35% in the 2026-11-11 data: 7 of 60 starts); normal starts of an arm differ by
                      # an SD of 0.5% (short) to 1.9% (edit)
BLOCK_ICC = 0.45      # share of the run-to-run variance that the passes of one engine start have in common, slow starts left
                      # out (2026-11-11 screens, two requests per start, 22 starts: short 0.15, edit 0.45; abtest_replay.py
                      # --components): with --block the summary widens its intervals by sqrt(1 + (passes - 1) x BLOCK_ICC), the
                      # design effect of passes clustered in a start.  Revisit it from the first real --block run (same tool)


def design_effect(passes):
    """Variance factor of a mean over `passes` passes per start (1 without --block)."""
    return 1 + (passes - 1) * BLOCK_ICC


def robust_bounds(xs, z=ROBUST_Z, floor=ROBUST_FLOOR, least=ROBUST_MIN):
    """(lo, hi): values outside are robust outliers of xs; None when xs has fewer than `least` values."""
    if len(xs) < least:
        return None
    med = statistics.median(xs)
    s = max(1.4826 * statistics.median(abs(x - med) for x in xs), floor * abs(med))
    return med - z * s, med + z * s


def request_slots(rec):
    """(row, slot) of one attempt's measured rows: slot = the row's index among the rows of its case in its pass.  The
    screen's second request of a case is its own group (same prompt again in the server: a different regime)."""
    seen = {}
    for row in rec["rows"]:
        k = (row.get("pass", 0), row["case"])
        seen[k] = seen.get(k, -1) + 1
        yield row, seen[k]


def robust_keep(used, z=ROBUST_Z, floor=ROBUST_FLOOR, least=ROBUST_MIN):
    """{arm: [attempt]} -> (the same without the outlier passes, [dropped pass]).  A row is judged against the rows of the
    same arm, case and request slot (every start and pass pooled), on its case's metric.  A pass with an outlier row is
    dropped whole (without --block: the attempt): a slow engine state slows every case of a start (186-kern-hip-confirm,
    all3 rep 0: short -5% and edit -29% in the same start)."""
    groups = {}
    for arm, recs in used.items():
        for rec in recs:
            for row, i in request_slots(rec):
                groups.setdefault((arm, row["case"], i), []).append(row[metric(row["case"])])
    bounds = {g: robust_bounds(xs, z, floor, least) for g, xs in groups.items()}
    out, dropped = {}, []
    for arm, recs in used.items():
        out[arm] = []
        for rec in recs:
            marks = []   # (row, its bounds when it is an outlier, else None)
            for row, i in request_slots(rec):
                b = bounds[(arm, row["case"], i)]
                marks.append((row, b if b and not b[0] <= row[metric(row["case"])] <= b[1] else None))
            bad = {row.get("pass", 0) for row, b in marks if b}
            for p in sorted(bad):
                dropped.append({"arm": arm, "rep": rec.get("rep"), "attempt": rec.get("attempt"), "pass": p,
                                "rows": [(row["case"], row[metric(row["case"])], b) for row, b in marks if row.get("pass", 0) == p]})
            out[arm].append({**rec, "rows": [row for row, _ in marks if row.get("pass", 0) not in bad]})
    return out, dropped


def start_means(rec):
    """{case: mean of the attempt's measured rows on the case's metric}."""
    by = {}
    for row in rec["rows"]:
        by.setdefault(row["case"], []).append(row[metric(row["case"])])
    return {c: sum(v) / len(v) for c, v in by.items()}


def slow_starts(starts, cut=SLOW_START):
    """Indexes of the slow starts among one arm's attempts: more than `cut` below the arm's reference on some case - the
    median of the starts from 3 on, else the faster of the two (two starts cannot outvote each other; the slow engine
    states in the data were only ever slow)."""
    means = [start_means(r) for r in starts]
    slow = set()
    for c in {c for m in means for c in m}:
        vals = [m[c] for m in means if c in m]
        if len(vals) >= 2:
            ref = statistics.median(vals) if len(vals) >= 3 else max(vals)
            slow |= {i for i, m in enumerate(means) if c in m and m[c] < (1 - cut) * ref}
    return slow


def slots_of(records):
    """{(arm, rep): [attempts in file order]}."""
    out = {}
    for rec in records:
        out.setdefault((rec["arm"], rec["rep"]), []).append(rec)
    return out


def robust_picks(records):
    """{(arm, rep): the attempt a robust run uses, or None}: per slot the first attempt that is not a slow start against the
    arm's other picks (judged again after every replacement; None: every attempt of the slot so far was slow)."""
    slots = slots_of(records)
    pick = dict.fromkeys(slots, 0)
    changed = True
    while changed:
        changed = False
        for arm in dict.fromkeys(k[0] for k in slots):
            keys = [k for k in slots if k[0] == arm and pick[k] is not None]
            for j in slow_starts([slots[k][pick[k]] for k in keys]):
                k = keys[j]
                pick[k] = pick[k] + 1 if pick[k] + 1 < len(slots[k]) else None
                changed = True
    return {k: None if p is None else slots[k][p] for k, p in pick.items()}


def select(records, outlier=None, foreign_cpu=None, reclaim_max=None):
    """The attempts a summary uses, from attempt records (abtest jsonl rows in file order): ({arm: [record]} in rep order,
    [dropped]).  outlier "gate": per arm and rep the first clean attempt, else the quietest (the old rule).  "robust": per
    arm and rep the first attempt that is not a slow start (robust_picks: a robust run repeats only those), then
    robust_keep; dropped lists the slow starts left out ("pass" None) and the outlier passes.  None: the records' own
    opts.outlier (records older than it: gate).  foreign_cpu and reclaim_max (both): judge "clean" again with these limits
    (a replay of the gate with other thresholds; a stricter limit than the run's can only choose among recorded attempts)."""
    mode = outlier or next((r["opts"]["outlier"] for r in records if "opts" in r), "gate")
    slots = slots_of(records)
    clean = (lambda r: r["clean"]) if foreign_cpu is None else (lambda r: r["noise"] <= foreign_cpu and r.get("reclaim", 0.0) <= reclaim_max)
    picks = robust_picks(records) if mode == "robust" else {
        k: next((r for r in recs if clean(r)), None) or min(recs, key=lambda r: r["noise"]) for k, recs in slots.items()}
    used, slow = {}, []
    for k in sorted(slots, key=lambda k: k[1]):
        if picks[k] is not None:
            used.setdefault(k[0], []).append(picks[k])
        if mode == "robust":   # the attempts before the pick were slow starts
            n = len(slots[k]) if picks[k] is None else next(i for i, r in enumerate(slots[k]) if r is picks[k])
            slow += [{"arm": k[0], "rep": k[1], "attempt": r.get("attempt"), "pass": None,
                      "rows": [(c, v, None) for c, v in start_means(r).items()]} for r in slots[k][:n]]
    if mode != "robust":
        return used, []
    used, dropped = robust_keep(used)
    return used, slow + dropped


def print_selection(used, dropped, robust, passes=1):
    """What the selection did, printed before the summary (whose format promote.py and queue_run.sh rely on): the robust
    rule's drops, the block design effect, and a warning when the attempts used mix memory tiers (arena vs mmap: ~8%)."""
    if robust:
        starts = [d for d in dropped if d["pass"] is None]
        print(f"\noutlier rule robust: {len(starts)} slow starts left out (more than {SLOW_START * 100:g}% below the arm's "
              f"reference start on a case; a robust run repeats them), {len(dropped) - len(starts)} passes dropped (|x - median| > "
              f"{ROBUST_Z} x max(1.4826 MAD, {ROBUST_FLOOR * 100:g}% of the median) within arm, case and request slot, "
              f">= {ROBUST_MIN} values; the pass goes whole)")
        for d in dropped:
            print(f"  {d['arm']:20s} rep {d['rep']} attempt {d['attempt']} "
                  + ("slow start (means)" if d["pass"] is None else f"pass {d['pass']}") + ": " + ", ".join(
                      f"{c} {v:.1f}" + (f" outside [{b[0]:.1f}, {b[1]:.1f}]" if b else "") for c, v, b in d["rows"]))
    if passes > 1:
        print(f"\nblock of {passes} passes per start: intervals widened by sqrt(design effect {design_effect(passes):.2f}) "
              f"(1 + (passes - 1) x {BLOCK_ICC}, the start-shared share of the noise)")
    tiers = {}
    for arm, recs in used.items():
        for rec in recs:
            tiers.setdefault(rec.get("tier", "unknown"), []).append(arm)
    if len(set(tiers) - {"unknown"}) > 1:
        print("\nWARNING: the attempts used mix memory tiers (" + "; ".join(f"{t}: {len(v)} attempts ({', '.join(sorted(set(v)))})"
              for t, v in sorted(tiers.items())) + "): compare same-tier runs only (promote.py rejects mixed-tier pairs)")


DRIFT_ARM = "base-late"
WARM_ARM = "warmup"   # a spec's first arm of this name is an extra engine start of the base: run, kept in the jsonl, never reported / judged (T-1004)
DRIFT_WARN = 5.0   # % between the early and the late base run above which the screen verdict is not trusted


def base_drift(results, arms, cases):
    """{case: % of the late base run against the early one} (empty without a late base run)."""
    if DRIFT_ARM not in arms:
        return {}
    out = {}
    for c in cases:
        key = metric(c)
        e = [r[key] for res in results.get(arms[0], []) for r in res["rows"] if r["case"] == c]
        l = [r[key] for res in results.get(DRIFT_ARM, []) for r in res["rows"] if r["case"] == c]
        if e and l:
            out[c] = (sum(l) / len(l)) / (sum(e) / len(e)) * 100 - 100
    return out


def screen_verdict(results, arms, cases, drift=False):
    base = arms[0]
    print("\nscreen verdict (promote: > 0% on a case and no case below -3%; else drop)")
    bases = [base, DRIFT_ARM] if drift and DRIFT_ARM in arms else [base]
    if len(bases) > 1:
        d = base_drift(results, arms, cases)
        print("  base drift (late base run vs early): " + "  ".join(f"{c} {v:+.1f}%" for c, v in d.items())
              + (f"  -> ORDER EFFECT (more than {DRIFT_WARN:g}%): arms are judged against the mean of both base runs, "
                 "treat every PROMOTE below as unconfirmed" if d and max(abs(v) for v in d.values()) > DRIFT_WARN else ""))
    for a in arms[1:]:
        if a == DRIFT_ARM:
            continue
        deltas = {}
        for c in cases:
            key = metric(c)
            b = [r[key] for bn in bases for res in results.get(bn, []) for r in res["rows"] if r["case"] == c]
            x = [r[key] for res in results.get(a, []) for r in res["rows"] if r["case"] == c]
            if b and x:
                deltas[c] = (sum(x) / len(x)) / (sum(b) / len(b)) * 100 - 100
        ok = deltas and max(deltas.values()) > 0.0 and min(deltas.values()) > -3.0
        print(f"  {a:20s} " + "  ".join(f"{c} {d:+.1f}%" for c, d in deltas.items()) + f"  -> {'PROMOTE to confirm' if ok else 'drop'}")


def text_check(results, arms, cases):
    base = arms[0]
    bt = [res.get("texts", {}) for res in results.get(base, [])]
    if not bt:
        return
    print("\ngenerated text vs base (identical = exact: no quality gate needed; long* cases are not compared:"
          " unique prompt prefix per request)")
    for a in arms[1:]:
        at = [res.get("texts", {}) for res in results.get(a, [])]
        if not at:
            continue
        # any base pass may be the reference: a case whose base text differs between base passes is placement-dependent, and an arm
        # that equals one of them is as exact as the base is with itself
        same = all(t.get(c) in [b.get(c) for b in bt] for t in at for c in cases if c in bt[0])
        print(f"  {a:20s} {'identical on every case -> exact' if same else 'DIFFERENT text -> lossy or placement-dependent: quality gate'}")


def summary(results, arms, cases, deff=1.0):
    """deff: design effect of --block (design_effect(passes)): the intervals are widened by its square root."""
    base = arms[0]
    print("\nsummary (decode tok/s; prompt tok/s for long* but longdec*; mean +- 95% interval over clean runs, or the quietest attempt)")
    for c in cases:
        key = metric(c)
        vals = {a: [r[key] for res in results.get(a, []) for r in res["rows"] if r["case"] == c] for a in arms}
        bm, _ = ci(vals[base]) if vals[base] else (float("nan"), 0)
        for a in arms:
            if not vals[a]:
                print(f"  {c:6s} {a:20s} no clean runs")
                continue
            m, h = ci(vals[a])
            h *= math.sqrt(deff)
            line = f"  {c:6s} {a:20s} {m:8.1f} +- {h:5.1f}  (n={len(vals[a])})"
            d = paired(results, a, base, c) if a != base else []   # same ABBA round (with --block, pass k of the round)
            if d:
                dm, dh = ci(d)
                dh *= math.sqrt(deff)
                verdict = "better" if dm - dh > 0 else "worse" if dm + dh < 0 else "no difference"
                line += f"   vs {base}: {dm / bm * 100:+5.1f}% +- {dh / bm * 100:4.1f}%  -> {verdict}"
            print(line)
            if not is_long(c):
                accs = [r["accept"] for res in results.get(a, []) for r in res["rows"] if r["case"] == c and r["accept"]]
                if accs:
                    print(f"  {'':6s} {'':20s} drafts accepted {sum(accs) / len(accs):.2f}")


def main():
    global RECLAIM_MAX
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int)
    ap.add_argument("--max-load", type=float, default=0.0, help="1-minute load to wait for (0 = off)")
    ap.add_argument("--foreign-cpu", type=float, default=25.0, help="%% of one core: above it a machine is not quiet")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tier", choices=("screen", "confirm"), default="confirm")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--bar-stop", type=float, nargs="?", const=-1.0, default=None, metavar="BAR",
                    help="confirm tier: judge the early stop against the promotion bar (BAR %% of base; a bare flag takes the spec's: 2 exact, "
                         "3 when the spec has \"lossy\": true) and the -3%% floor instead of against 0: stop when every arm is wholly above the "
                         "bar or its interval cannot reach it (futility) or crosses the floor.  Falls through to all reps when undecided.  "
                         "Off: the old rule (interval excludes 0 or is narrower than 1.5%%)")
    ap.add_argument("--max-wait", type=int, default=600, help="seconds to wait for a quiet machine before running anyway")
    ap.add_argument("--reclaim-max", type=float, default=RECLAIM_MAX,
                    help="%% of one core of kswapd/kcompactd above which a run is noisy and repeated (default 1.0; "
                         "2026-11-11 data, 62 attempts: up to 3 decoded as fast as below 1, above 3 edits were ~8%% slower, "
                         "while 1.0 discarded 48%% of all attempts)")
    ap.add_argument("--block", type=int, default=0,
                    help="N passes per engine start, A B B A blocks, max(2, ceil(reps / N)) starts per arm (0 = one start per rep)")
    ap.add_argument("--warmup", type=int, default=0,
                    help="throwaway passes per start before the measured ones (0 = the single short warm-up request)")
    ap.add_argument("--outlier", choices=("gate", "robust"), default="gate",
                    help="gate: repeat an attempt the noise proxies call noisy (default); robust: keep every attempt, drop only "
                         "a pass in which a request's tok/s is a robust outlier within its arm (median / MAD, see the module doc)")
    ap.add_argument("--drift-check", action="store_true",
                    help="--tier screen only: run the base arm a second time at the end (arm 'base-late', same config) and judge every "
                         "arm against the mean of both base runs; prints the base drift.  A screen has one start per arm and the base "
                         "always ran first: in specs 83 and 93 (TEST_LEDGER.md T-606, T-622) the base ran 11-40%% below the same preset's "
                         "usual level and every arm looked like a gain.  Off: nothing changes")
    ap.add_argument("--regime-pause", type=float, default=0.0,
                    help="T-1006 (TEST_LEDGER.md): seconds of idle (the pack is read into the page cache meanwhile: --regime-preread) after a BASE start "
                         "(warmup, updated, base-mN, base-late) that ran in the SLOW box state (cold 64K prompt < --regime-prefill-min tok/s, or the engine's "
                         "pack load < --regime-load-min GiB/s: the page cache did not hold the pack); that base then runs once more before its neighbours "
                         "are judged.  Logs REGIME-PAUSE / REGIME-RECOVERED / REGIME-STILL-SLOW with the numbers.  0: off")
    ap.add_argument("--regime-all", action="store_true",
                    help="T-1020 RIGOR: the regime canary applies to EVERY start (arms too, not only the base starts): a start in the SLOW box state is discarded (its record keeps "
                         "regime.discarded = true) and runs again after --regime-pause seconds, up to --regime-retries times; the last one stands (still slow = an invalid pair for the verdict)")
    ap.add_argument("--regime-retries", type=int, default=2, help="with --regime-all: how many times a slow start is discarded and redone")
    ap.add_argument("--regime-prefill-min", type=float, default=1800.0)
    ap.add_argument("--regime-load-min", type=float, default=0.8)
    ap.add_argument("--regime-preread", action="append", default=[],
                    help="a file or directory read once (sequentially, read-only) during the pause to bring it into the page cache")
    ap.add_argument("--rotate-prompts", action="store_true",
                    help="LEADS.md Part P L12: the edit / pep8 cases read a different file per round of starts (same length, same in every "
                         "arm of a round), so an adaptive lever (learned tier, lookahead, suffix index) is judged on text it has not "
                         "seen.  Off: one prompt per case as before")
    ap.add_argument("--receipt", action="store_true",
                    help="LEADS.md Part P L9: also write <out>.receipt.json (git head, spec / binary / prompt hashes, STRATA_* env, GPU clocks)")
    ap.add_argument("--force-busy", action="store_true",
                    help="start although another abtest / restore_check / engine runs (only for the fake-engine tests: it stops "
                         "its own servers only, but a real run beside it is disturbed all the same)")
    a = ap.parse_args()
    if a.tier == "screen" and (a.block or a.outlier == "robust"):
        ap.error("--block and --outlier robust are for --tier confirm (a screen has one start and 1-2 values per arm)")
    if a.drift_check and a.tier != "screen":
        ap.error("--drift-check is for --tier screen (a confirm already runs the base A B B A)")
    busy = busy_processes()
    if busy and not a.force_busy:
        print("abtest: another test or engine is already running on this machine: not starting (a second run would disturb it, and "
              "its numbers would be wrong).  Running:\n" + "\n".join(f"  pid {pid}: {cmd[:200]}" for pid, cmd in busy)
              + "\nWait for it, or stop it yourself if it is a leftover of a crashed run (abtest never stops what it did not start).  "
              "--force-busy starts anyway (fake-engine tests only).", file=sys.stderr, flush=True)
        return 3
    if busy:
        print(f"abtest: --force-busy: running beside {len(busy)} other test / engine process(es)", flush=True)
    RECLAIM_MAX = a.reclaim_max
    spec = json.load(open(a.spec))
    arms = list(spec["arms"])
    ref_arm = next((x for x in arms if x != WARM_ARM), arms[0])   # the base of the reports (the warm-up start is none)
    drift = a.drift_check or (a.tier == "screen" and bool(spec.get("drift_check")))   # (a spec may ask for it: "drift_check": true)
    if drift:   # the base arm again, last: screen_verdict compares every arm with both
        spec["arms"][DRIFT_ARM] = dict(spec["arms"][ref_arm])
        arms.append(DRIFT_ARM)
    cases = spec.get("cases", ["short", "edit", "long"])
    reps = a.reps or spec.get("reps", 3)
    per_run = 1
    if a.tier == "screen":
        if not spec.get("prefill"):   # a prefill spec keeps its long* cases (one request each, see n_requests)
            cases = [c for c in cases if not is_long(c) or c in LONG_DEC] or ["short"]
        reps, per_run = 1, 2
    base = str(ROOT / spec["base"]) if not os.path.isabs(spec["base"]) else spec["base"]
    for k in ("temperature", "top_p", "seed"):   # optional sampling, for arms that only matter at T > 0
        if spec.get(k) is not None:
            SAMPLING[k] = spec[k]
    if SAMPLING["temperature"] > 0:
        print(f"sampling: {SAMPLING} (sampled text is not reproducible: the text-hash check below is not meaningful)",
              flush=True)
    P = prompts(cases)
    for c in cases:
        if c not in P:
            raise SystemExit(f"abtest: unknown case {c!r} (short, edit, long, pep8, {', '.join(LONG_TARGET)})")
        if is_long(c):
            print(f"case {c}: {len(P[c])} chars, sha1 {hashlib.sha1(P[c].encode()).hexdigest()[:12]}"
                  + (f", target {LONG_TARGET[c]} tokens" if c in LONG_TARGET else "") + " (a unique run line is prepended to every request)",
                  flush=True)
    if a.receipt:
        import receipt
        print(f"receipt: {receipt.write_receipt(a.out, a.spec, spec=spec, prompts=P, argv=sys.argv)}", flush=True)
    ROT[0] = int(a.rotate_prompts)
    work =Path(a.out).with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    order, passes = schedule(arms, reps, a.block)   # A B B A, then B A A B, ... : each arm sees early and late slots equally
    opts = {"test_tier": a.tier, "reps": reps, "block": a.block, "passes": passes, "warmup": a.warmup, "outlier": a.outlier,
            "foreign_cpu": a.foreign_cpu, "reclaim_max": RECLAIM_MAX, "retries": a.retries, "early_stop": not a.no_early_stop,
            "per_run": per_run}
    robust, deff = a.outlier == "robust", design_effect(passes)
    bar_stop = None
    if a.bar_stop is not None:
        bar_stop = a.bar_stop if a.bar_stop > 0 else (3.0 if spec.get("lossy") else 2.0)
        opts["bar_stop"] = bar_stop
    records = []   # every attempt of this batch (the jsonl rows); select() picks what the summary uses
    out = open(a.out, "a")
    deaths = 0

    def next_attempt(rep, arm):   # (a death is not recorded but used its number: the files are named by it)
        return max((x["attempt"] for x in records if x["arm"] == arm and x["rep"] == rep), default=-1) + 1

    for arm_name, arm_spec in spec["arms"].items():   # request_overrides are checked for every arm, shared start or not
        errs = validate_overrides(arm_spec.get("request_overrides") or {})
        if errs:
            raise SystemExit(f"abtest: arm {arm_name!r}: " + "; ".join(errs))
    shared = bool(spec.get("share_start"))
    if shared and a.tier == "screen":
        opts["share_start"] = True
    begun, i = set(), 0   # rounds begun: early stop is judged when a new even round begins
    t_begin = time.time()
    soft_stop = [False]

    def soft_over():   # T-1025: ABTEST_SOFT_STOP_S: past it no NEW engine start begins (a started arm always finishes its requests, the 64K one included)
        try:
            lim = float(os.environ.get("ABTEST_SOFT_STOP_S", "0") or 0)
        except ValueError:
            lim = 0.0
        return lim > 0 and time.time() - t_begin > lim

    if shared:   # "share_start": arms that differ only in request_overrides run as blocks inside one engine start
        kept, rc = run_shared(a, spec, arms, cases, reps, per_run, base, work, P, opts, out, soft_over, deff, bar_stop, robust)
        records.extend(kept)
        if rc:
            summary(select(records)[0], [x for x in arms if x != WARM_ARM], cases, deff)
            return rc
        order = []   # nothing left for the one-start-per-arm loop below
    while i < len(order):   # (robust: a slow start's slot is put back into the order, see below)
        r, arm = order[i]
        i += 1
        if soft_over() and not soft_stop[0]:   # the arms still planned are skipped (named below), except the closing base: the arms already run stay judged against it
            soft_stop[0] = True
            skipped = [x for _, x in order[i - 1:] if x != DRIFT_ARM]
            print(f"SOFT-STOP after {time.time() - t_begin:.0f} s (ABTEST_SOFT_STOP_S): no new start for {len(skipped)} planned arm(s): {' '.join(dict.fromkeys(skipped))}", flush=True)
        if soft_stop[0] and arm != DRIFT_ARM:
            continue
        if (not a.no_early_stop and a.tier == "confirm" and r >= 2 and r % 2 == 0 and r not in begun
                and (decided_bar(select(records)[0], arms, cases, bar_stop, least=ROBUST_MIN if robust else 2, deff=deff)
                     if bar_stop is not None else
                     decided(select(records)[0], arms, cases, least=ROBUST_MIN if robust else 2, deff=deff))):
            print(f"early stop after {r} {'rounds of starts' if a.block else 'reps'}: "
                  + (f"every arm decided against the {bar_stop:g}% bar / -3% floor" if bar_stop is not None
                     else "every arm/case decided or below 1.5% of base"), flush=True)
            break
        begun.add(r)
        quietest = None   # least noisy attempt: kept when every attempt was noisy, so the base never ends with no runs
        regime_arm = bool(a.regime_pause) and (a.regime_all or arm in (WARM_ARM, "updated", DRIFT_ARM) or arm.startswith("base-m"))
        regime_max = a.regime_retries if a.regime_all else 1
        regime_first, regime_paused, regime_n = None, None, 0
        slow_n, extra = 0, [0]   # T-1022: one redo of a start that never got ready (slow load); it does not use the noise / regime attempts

        def attempts(first, limit):
            n = first
            while n < limit + extra[0]:
                yield n
                n += 1
        first_attempt = True
        for attempt in attempts(next_attempt(r, arm), a.retries + 1 + (regime_max if regime_arm else 0)):
            if not first_attempt and soft_over():   # T-1025: a redo (slow box state, noise) does not begin past the soft limit: the start before it stands
                print(f"rep {r} {arm}: SOFT-STOP: no redo past ABTEST_SOFT_STOP_S", flush=True)
                break
            first_attempt = False
            cfg_path = str(work / f"{arm}.json")
            cfg = make_config(base, spec["arms"][arm], cfg_path)
            settle_after_long(lambda s: print(s, flush=True))   # T-1006: ABTEST_SETTLE_AFTER_LONG_S, idle before anything of ours runs
            preread_for_config(cfg)   # T-1006: BEFORE the quiet gate, so its CPU / IO is not sampled as foreign noise
            quiet_gate(a.max_load, a.foreign_cpu, [], a.max_wait)
            ROT[1] = r
            TUNE.clear()
            TUNE.update(spec["arms"][arm].get("request_overrides") or {})   # one start per arm: the arm's knob rides on every request of its start
            try:
                res, err = run_arm(arm, cfg_path, cfg, cases, P, str(work / f"{arm}-r{r}-a{attempt}.out"), a.port, per_run,
                                   passes, a.warmup)
            except SlowLoad as e:
                res, err = None, f"slow load: {e}"
            except Exception as e:   # noqa: BLE001  T-1022: a traceback never kills the block (it must end with its summary): this start is invalid, the next arm goes on
                note = http_error_note(e) if isinstance(e, urllib.error.HTTPError) else ""
                res, err = None, f"start crashed ({type(e).__name__}: {e}{': ' + note if note else ''})"
            TUNE.clear()
            if err:
                print(f"rep {r} {arm}: FAILED ({err})", flush=True)
                if err.startswith(("slow load", "start crashed")):
                    print(f"START-FAILED {arm} {err}", flush=True)
                    stop_servers()   # (no record: the start is invalid)
                if err.startswith("slow load") and slow_n < 1:
                    slow_n += 1
                    extra[0] += 1
                    print(f"REGIME-PAUSE {arm}: slow load (the engine was not ready in {ready_max_s():g} s): idle {a.regime_pause:g} s with the pack read into the page cache, "
                          f"then this start runs again", flush=True)
                    regime_pause(a.regime_pause, a.regime_preread or [])
                    continue
                if "died" in err and not err.startswith("start crashed"):
                    deaths += 1
                    if deaths >= 2:
                        print(f"ABORT: the server died twice before ready (free RAM in 2 MiB blocks: {big_free_gib():.0f} GiB;"
                              f" fix the machine first: 'sudo tools/pancake/os_tune.sh compact'). Partial results below.",
                              flush=True)
                        summary(select(records)[0], [x for x in arms if x != WARM_ARM], cases, deff)
                        return 2
                    continue   # one retry
                break
            clean = res["noise"] <= a.foreign_cpu and res["reclaim"] <= RECLAIM_MAX
            rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rep": r, "arm": arm, "attempt": attempt, "clean": clean, **res,
                   "opts": opts}
            if regime_arm:   # T-1006 / T-1020: the box state of THIS start goes into its record (sweep.py start_regime reads it)
                slow, pf, lr = regime_of(res, str(work / f"{arm}-r{r}-a{attempt}.out"), a.regime_prefill_min, a.regime_load_min)
                rec["regime"] = {"slow": bool(slow), "prefill": pf, "load": lr, "discarded": bool(slow and regime_n < regime_max)}
            records.append(rec)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            desc = " ".join(f"{x['case']} {x['decode_tps']:.1f}" + (f"/{x['prompt_tps']:.0f}p {x['prompt']}t" if is_long(x["case"]) else "")
                            for x in res["rows"])
            g = res.get("gpu") or {}
            gd = (f"  gpu {g['sclk']}/{g['mclk']} MHz {g['t_junc_max']}C {g['watt']}W gtt {g.get('gtt_mib_max', 0)}M"
                  f" cpu {g.get('cpu_mhz', 0)}MHz {g.get('tctl_max', 0)}C igpu {g.get('igpu_busy', 0)}%/vcn {g.get('igpu_vcn', 0)}%"
                  f" fclk {g.get('fclk_min', 0)}") if g else ""
            print(f"rep {r} {arm:20s} {desc}  foreign CPU {res['noise']:.0f}% {res['noise_top']}{gd}"
                  f"{'' if clean else '  noisy by the proxies: kept (outlier rule)' if robust else '  NOISY -> repeat'}", flush=True)
            if regime_arm:   # T-1006: a base start is repeated only for the SLOW box state (never for the noise proxies: they always call this box noisy)
                if slow and regime_n < regime_max:
                    regime_n += 1
                    if regime_paused is None:
                        regime_first, regime_paused = (pf, lr), time.strftime("%H:%M:%S")
                    print(f"REGIME-PAUSE {arm}: SLOW box state (cold 64K prefill {pf}, pack load {lr} GiB/s; limits {a.regime_prefill_min:g} tok/s / "
                          f"{a.regime_load_min:g} GiB/s): idle {a.regime_pause:g} s with the pack read into the page cache, then this base runs again", flush=True)
                    regime_pause(a.regime_pause, a.regime_preread)
                    continue
                if regime_paused is not None:
                    print(f"{'REGIME-STILL-SLOW' if slow else 'REGIME-RECOVERED'} {arm}: first start prefill {regime_first[0]} / load {regime_first[1]} GiB/s "
                          f"(paused {regime_paused}), second start prefill {pf} / load {lr} GiB/s", flush=True)
                break
            if clean or robust:
                break
            if quietest is None or res["noise"] < quietest["noise"]:
                quietest = res
        else:
            if quietest is not None:   # 2026-11-10 screen 05: caveman-proxy + a foreign python3 left the base with 0 runs -> all arms dropped
                print(f"rep {r} {arm}: every attempt noisy, keeping the quietest ({quietest['noise']:.0f}% foreign CPU)", flush=True)
        if robust:   # a slow start of this arm (this one, or an earlier one this start shows up): its slot runs again, same round
            again = [(rep, x) for (x, rep), p in robust_picks(records).items()
                     if x == arm and p is None and next_attempt(rep, x) <= a.retries and (rep, x) not in order[i:]]
            for rep, _ in again:
                print(f"rep {rep} {arm}: slow start (more than {SLOW_START * 100:g}% below the arm's other starts): run again",
                      flush=True)
            order[i:i] = again
    results, dropped = select(records)   # gate: per arm and rep the first clean attempt, else the quietest (as above)
    print_selection(results, dropped, robust, passes)
    rarms = [x for x in arms if x != WARM_ARM]   # the warm-up start is in the jsonl and nowhere else
    summary(results, rarms, cases, deff)
    text_check(results, rarms, cases)
    if a.tier == "screen":
        screen_verdict(results, rarms, cases, drift=drift)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))   # `kill` ends the servers too (a leftover would stop the next start)
    try:
        sys.exit(main())
    finally:
        stop_servers()   # Ctrl-C, a crash, an abort: no server of this abtest is left behind
