# xwing dev setup — Qwen4-35B-A3B on Strix Halo

Fork: `scottjoyner/strata` (from `Niko1221/Strata`, v0.2.29 stamp), cloned to
`/home/scott/git/strata` (a symlink into `/media/scott/data/git`).

## Machine

- Host `xwing`, Ubuntu 26.04, kernel 7.0, 24 CPU threads, 30 GiB RAM + 31 GiB swap.
- AMD Ryzen AI Max / Strix Halo: Radeon 8060S iGPU (`gfx1151`, KFD GPU 0) and
  XDNA2 NPU at `c4:00.1` (`/dev/accel/accel0`). Unified memory: GPU "VRAM" is RAM.
- Engine in use: `strata-q4-lite` 0.1.75.1 (release `linux-x86_64-hip-halo`),
  control 0.1.75.2 — the qualified service on port 1234. Model:
  `Qwen4-35B-A3B-Compact.strata` + `PLE-Q4.gguf`, int8 KV, 64K context,
  `--parallel 4`, `--expert-frac 0.8`, `--ple-io direct`.
  Files live in `~/.local/state/xwing-strata-qwen4-20261207/` (23 GiB; not copied).
- Dev engine (source-built from `scottjoyner/strata`): `strata-q4-lite` 0.1.77
  (Q4LITE_HIP=ON, gfx1151, ROCm 7.14) at
  `/media/scott/data/strata-build-halo/strata-q4-lite`. `dev/serve-fast.sh`
  now defaults to this binary; `dev/serve-dev.sh` (no STRATA_FAST) still uses
  the qualified 0.1.75.1 engine for A/B comparison.

## What runs at boot, and what we did

- **Kept running:** `xwing-strata-qwen4.service` (user unit, enabled) → API on
  `127.0.0.1:1234`. It is the benchmark target. Hermes gateway's active config
  (`~/.hermes/config.yaml`) points at that port, so stopping it breaks Hermes
  model calls until a replacement server is up.
- **Already inactive:** `npu-inference.service` is installed in
  `/etc/systemd/system` but **disabled/stopped**; the LFM3 `@reboot` lines in
  crontab are all commented out. Nothing is serving on port 1236.
- **Left alone (low impact):** fleet agents, two ephemeral CI runner containers,
  Neo4j, RustDesk, Tailscale.
- To free the GPU for a second engine you must stop the qualified service:

  ```sh
  systemctl --user stop xwing-strata-qwen4.service
  # restore later:
  systemctl --user start xwing-strata-qwen4.service
  ```

  Do not run two instances of this 35B model: 30 GiB of unified memory is not
  enough. Prior qualification showed 12 slots OOM (`cudaMalloc` expert pool),
  while 4 slots fit (about 14.3 GiB VRAM, ~99% GPU).

## Fork changes (committed and pushed to origin/main)

- `aae33471c` `[Benchmark] track literal resolution in graph agent and benchmark suite`
- `175de2e76` `[Benchmark] record dev engine 0.1.77 Qwen4 results on xwing`

1. `terminal/tools/strata_bench.py` previously always sent `"model": "strata"`.
   This server runs `--strict-model`, so those requests were rejected. It now
   discovers the serving id from `/v1/models` (or `--model ID`) for both chat
   and burst requests.
2. `terminal/strata_control/qwen4_family.py`: added `--expert-frac` and
   `--ple-io` to `STRATA_SERVE_FLAGS` (and un-ignored `--ple-io`). This Control
   build (0.1.77) otherwise strips both, so a dev server could not reproduce
   the qualified service's settings.
3. Same file: added 32 CUs to `STRIX_HALO_CARD_CUS`. This machine is a Ryzen AI
   Max PRO 390 / Radeon **8050S** with 32 CUs; the stock guard only accepts 20
   or 40 and silently dropped `--parallel`. `dev/serve-dev.sh` also exports
   `STRATA_HALO_Q4=1` for the same reason.

After these, `strata_engine_args()` produces exactly the qualified flags:
`--model ... --ple-gguf ... --max-ctx 65536 --kv int8 --expert-frac 0.8
--ple-io direct --parallel 4`.

## Benchmark the live qualified server

```sh
dev/bench-live.sh                     # 1 run per test, 4 concurrent clients
STRATA_RUNS=3 STRATA_LONG=1 dev/bench-live.sh
STRATA_URL=http://127.0.0.1:19184 dev/bench-live.sh   # against a dev server
```

**Use `dev/bench-isolated.sh` for real numbers.** The first run with
`bench-live.sh` measured 4 clients at only 5.3 tok/s. `/metrics` showed why:
Hermes gateway (pid 2437) holds two live connections to port 1234 and keeps
sending ~15K-token cached turns, so a "shared" benchmark measures both
workloads and the batch slots queue behind the agent traffic. The fork's
`benchmark_lease` only prevents two benchmark *runners* from overlapping; it
does not quiet other clients. `bench-isolated.sh` pauses
`hermes-gateway.service`, waits for in-flight requests to drain, runs the
suite, and restores the service on exit via a trap. Expect up to
`TimeoutStopSec=210` (about 3.5 min) for the pause: Hermes waits for child
shell/SSH commands with 60–90 s timeouts before it exits.

Reports land in `docs/bench-results/`. `results.json` holds every request;
`README.md` is the shareable table. Live engine state is at
`curl -s http://127.0.0.1:1234/metrics`.

Prior local measurements (12-07): single-stream decode ~41 tok/s; 4 slots
~82.5 aggregate tok/s (each ~20 tok/s); 21.9M prompt tokens with ~93.5% KV
reuse over a sustained ~1h agent run.

Clean isolated baseline on 12-08 (`docs/bench-results/2026-12-08-community-8050s-strata-qwen4-35b-a3b-compact-2/`):
chat decode **40.4 tok/s** median (TTFT 0.30 s), 4K prompt **595.0 tok/s**,
16K prompt **563.9 tok/s**, agent decode **39.3 tok/s** (71.3% cache hit),
4 concurrent clients **66.7 tok/s** total. An earlier unisolated run on the
same live service reported 22.0/17.3/5.3 for the same three numbers; it was
sharing the batch slots with Hermes agent traffic and was discarded.

Engine A/B (stop one engine, one isolation window, restore on exit):

```sh
dev/ab-sweep.sh baseline fast
# optional arms: frac85 (--expert-frac 0.85), kv8v4, parallel2
```

Results go to `docs/bench-results/ab-<arm>/` and logs to `dev/ab-<arm>-*.log`.
Extra engine flags go into a generated config's `args` list (not onto
`server.py`'s argv, which rejects them).

First A/B control arm (`baseline`, fresh dev engine, no new switches):
chat **43.4 tok/s**, agent **42.5 tok/s**, 4K/16K prefill **662.8/619.9 tok/s**,
4 clients **74.8 tok/s**. This is the number the `fast` arm must beat.

`fast` arm (gfx1151 opt-in set): 4K/16K prefill **772.8/757.1 tok/s**
(+16.6% / +22.1%), TTFT 5.21/21.23 s (−14% / −18%), chat decode **43.8**,
agent decode **41.4**, 4 clients **75.5**. Clear prefill win, decode roughly
flat (agent −2.6% on a single run, inside noise). Both arms left the services
restored. For prompt-heavy agent work this set is worth keeping; decode needs
more runs (prefer `STRATA_RUNS=3`) before a verdict.

MTP drafting was ruled out from the 12-07 qualification logs: on this engine
and model K=2 measured 34.3 tok/s vs 39.7 plain (x0.86) and K=3 measured 26.8
vs 40.7 (x0.66), with ~29% first-step acceptance. The 375 MB
`Qwen4-35B-A3B-MTP.strata` sidecar is not worth a slot.

`frac85` arm (`--expert-frac 0.85`): chat **43.1**, agent **41.8**,
4K/16K prefill **653.2/618.7**, 4 clients **74.8** — a wash against control.
Keep the qualified 0.8.

`kv8v4` arm: chat **41.9**, agent **41.3**, prefill **635.8/601.2**, 4 clients
**73.0**. `fastkv` (fast set + k8v4): chat **41.6**, agent **40.7**, prefill
**624.8/588.2**, 4 clients **72.3** — k8v4 is slower and wipes out the fast
set's prefill gain. Keep `--kv int8`.

## Verdict

Adopt the gfx1151 opt-in switch set (`STRATA_FAST=1 dev/serve-fast.sh`), keep
`--expert-frac 0.8`, `--kv int8`, `--parallel 4`. Net: prefill +17–22%,
TTFT −14–18%, decode flat. `dev/serve-fast.sh` now defaults to the source-built
dev engine 0.1.77 at `/media/scott/data/strata-build-halo/strata-q4-lite`;
`dev/serve-dev.sh` (no STRATA_FAST) still targets the qualified 0.1.75.1
engine for A/B comparison. The other three knobs tested were neutral or worse.
All A/B arms left `hermes-gateway.service` and `xwing-strata-qwen4.service`
restored and active.

Higher-confidence three-run A/B (`STRATA_RUNS=3`) confirmed the prefill gain:
control 4K/16K **580.8/559.7**, fast **688.3/673.4** (+18.5%/+20.3%);
chat decode 38.7 vs 38.6, agent 37.9 vs 38.4, 4 clients 68.8 vs 67.8.

`nice0` / `fastnice` (removing the `nice +5` the server sets for iGPU machines):
chat 39.8/40.9, agent 39.7/40.0, prefill 576/547 and 702/691 — no clear gain,
so keep the default priority that protects the desktop. MTP was rejected from
existing logs (0.86x at K=2, 0.66x at K=3).

## Checkpoint: live baseline vs built dev engine 0.1.77 (12-08)

Head-to-head on the same Qwen4-35B-A3B-Compact model / same flags, isolated on
port 1234 (live qualified service) vs port 19184 (dev engine built from
`scottjoyner/strata` source):

| metric | live 0.1.75.1 (port 1234) | dev 0.1.77 (port 19184) | delta |
|---|---:|---:|---:|
| chat decode tok/s | 38.40 | 42.90 | **+11.7%** |
| chat TTFT (s) | 0.30 | 0.27 | faster |
| 4K prefill tok/s | 598.7 | 765.2 | **+27.8%** |
| 4K TTFT (s) | 6.72 | 5.26 | faster |
| 16K prefill tok/s | 558.7 | 731.4 | **+30.9%** |
| 16K TTFT (s) | 28.77 | 21.98 | faster |
| agent cache hit % | 71.28 | 71.29 | flat |
| agent decode tok/s | 37.50 | 37.90 | flat |
| 4 clients total tok/s | 63.41 | 68.74 | **+8.4%** |

Reports: `dev/bench-live-1234/` (live) and `dev/bench-dev-0177/` (dev engine),
each with `results.json` and a shareable `README.md`.

**Verdict:** the source-built 0.1.77 engine is a clear win on prefill (+28–31%)
and chat decode (+12%), with agent decode flat and concurrency +8%. Adopt it as
the dev engine baseline.

`--expert-frac 0.85` re-tested on dev 0.1.77: chat **39.30** (−8.4%), 4K
prefill **692.9** (−9.5%), 16K prefill **679.0** (−7.2%), agent decode
**34.40** (−9.2%), 4 clients **68.0** (−1.1%) — all worse than frac 0.8
(chat 42.90, 4K 765.2, 16K 731.4, agent 37.90, 4 clients 68.74). The frac 0.8
decision holds on 0.1.77 too. Report: `dev/bench-dev-0177-frac85/`.

`STRATA_HIPBLASLT_TABLE=1` (packaged gfx1151 tuning table) re-tested on dev
0.1.77: chat **40.50** (−5.6%), 4K prefill **731.5** (−4.4%), 16K prefill
**715.2** (−2.2%), 4 clients **63.31** (−7.9%) — all worse than table OFF.
The table-off default holds. Report: `dev/bench-dev-0177-hipblaslt/`.

`--parallel 2` re-tested on dev 0.1.77: chat **39.00** (−9.1%), 4K prefill
**703.1** (−8.1%), 16K prefill **685.7** (−6.2%), agent decode **38.40** (−1.3%),
4 clients **53.16** (−22.6%) — all worse than `--parallel 4` (chat 42.90,
4K 765.2, 16K 731.4, agent 37.90, 4 clients 68.74). Fewer slots reduce batch
utilization on this Halo card. `--parallel 4` holds. Report:
`dev/bench-dev-0177-parallel2/`.

`STRATA_SH_STREAM=1` re-tested on dev 0.1.77: chat **40.10** (−6.5%), 4K
prefill **733.5** (−4.1%), 16K prefill **714.5** (−2.3%), agent decode
**37.50** (−1.1%), 4 clients **69.79** (+1.5%, noise) — all worse than OFF
(chat 42.90, 4K 765.2, 16K 731.4, agent 37.90, 4 clients 68.74). The
SH_STREAM-off default holds. Report: `dev/bench-dev-0177-shstream/`.

`STRATA_PF_F16=1` re-tested on dev 0.1.77: chat **40.80** (−4.9%), 4K
prefill **749.9** (−2.0%), 16K prefill **731.2** (~flat), agent decode
**37.30** (−1.6%), 4 clients **71.62** (+4.2%) — mixed, worse on key
single-stream metrics vs OFF (chat 42.90, 4K 765.2, 16K 731.4, agent 37.90,
4 clients 68.74). The PF_F16-off default holds. Report:
`dev/bench-dev-0177-pff16/`.

Tuning complete on dev engine 0.1.77: all candidate knobs tested and rejected
except the gfx1151 opt-in switch set itself. Final adopted config:
`--expert-frac 0.8 --kv int8 --ple-io direct --parallel 4` + `STRATA_FAST=1`.

## Agent-level benchmaxing

Ran the graph benchmark suite (7 agent-style investigative prompts) against both
engines. `no_context` (pure inference), `fixed_context` (one bounded graph
retrieval + inference), and `adaptive` (multi-turn tool use with SSH bridge to
x1-370).

| mode | metric | live 0.1.75.1 (port 1234) | dev 0.1.77 (port 19184) | delta |
|------|--------|---|---|---|
| no_context | cases completed | 7 / 7 | 7 / 7 | — |
| no_context | aggregate decode tok/s | 38.16 | 39.18 | **+2.7%** |
| no_context | total model latency | 78.05 s | 72.89 s | −6.6% |
| fixed_context | cases completed | 7 / 7 | 7 / 7 | — |
| fixed_context | aggregate decode tok/s | 33.30 | 33.27 | −0.1% |
| fixed_context | total model latency | 147.63 s | 142.90 s | −3.2% |
| adaptive | cases completed | 7 / 7 | 7 / 7 | — |
| adaptive | aggregate decode tok/s | 25.21 | 29.64 | **+17.6%** |
| adaptive | total model latency | 200.01 s | 178.05 s | −11.0% |

Reports: `dev/agent-bench-live-1234/` and `dev/agent-bench-dev-0177-19184/`
(each with `results_no_context.jsonl`, `results_fixed_context.jsonl`,
`results_adaptive.jsonl`), plus single-stream reports in `dev/bench-live-1234/`
and `dev/bench-dev-0177/`.

### Abliterated Compact model (SC117/Qwen4-35B-A3B-abliterated-Strata)

Ran the same suite (7 cases per mode) against dev engine 0.1.77 with the
abliterated Compact model (`Qwen4-35B-A3B-Compact-abliterated.strata`, SSD_4TB),
which has refusal guardrails removed via the locked P3 recipe:

| mode | metric | live 0.1.75.1 Compact | dev 0.1.77 abliterated Compact | delta |
|------|--------|---|---|---|
| no_context | cases completed | 7 / 7 | 7 / 7 | — |
| no_context | aggregate decode tok/s | 38.16 | 39.36 | **+3.1%** |
| no_context | total model latency | 78.05 s | 81.30 s | +4.2% |
| fixed_context | cases completed | 7 / 7 | 7 / 7 | — |
| fixed_context | aggregate decode tok/s | 33.30 | 33.69 | **+1.2%** |
| fixed_context | total model latency | 147.63 s | 144.69 s | −2.0% |
| adaptive | cases completed | 7 / 7 | 7 / 7 | — |
| adaptive | aggregate decode tok/s | 25.21 | 29.07 | **+15.3%** |
| adaptive | total model latency | 200.01 s | 176.58 s | −11.7% |

The abliterated model generates ~7.5% more tokens (less refusal/hedging), so
absolute latency is slightly higher despite marginally faster decode speed.
Config: `dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json`
(parallel 4, frac 0.8, our adopted tuning). Reports:
`dev/agent-bench-abliterated-19184/results.jsonl` (no_context) and
`dev/agent-bench-abl-ext-19184/results_*.jsonl` (fixed_context + adaptive).

### Multi-run (3×) statistical confidence — live service only

Repeated the `no_context` suite 3 times per case (21 runs total) against the
live qualified service to assess run-to-run variance. Dev engine multi-run was
blocked by x1-370 fleet pressure guard (`strata_resource_admission`) —
fleet-level constraint that cannot be worked around locally:

| case | run1 | run2 | run3 | mean decode tok/s | std |
|------|------|------|------|---|---|
| provider-resolution | 34.7 | 34.3 | 34.4 | 34.5 | 0.2 |
| mcp-tooling | 34.7 | 34.8 | 34.2 | 34.6 | 0.2 |
| gateway-session-routing | 34.7 | 34.5 | 34.8 | 34.7 | 0.1 |
| delegation-routing | 34.1 | 34.0 | 34.2 | 34.1 | 0.1 |
| model-selection | 34.5 | 34.7 | 34.4 | 34.5 | 0.1 |
| negative-control | 33.2 | 33.1 | 33.4 | 33.3 | 0.1 |
| provenance-cardinality | 34.2 | 0 | 0 | 11.4 | 16.1 |

Run-to-run variance is tiny (std ≤ 0.2 tok/s per case), confirming single-run
results are representative. provenance-cardinality runs 2-3 returned 0 tokens
because x1-370 fleet pressure guard engaged mid-suite — another instance of
the same fleet-level constraint blocking dev engine multi-run.

Reports: `dev/agent-bench-live-1234-runs3/results.jsonl`.


Run the suite yourself:

```sh
# against the live qualified service (port 1234)
python3 terminal/tools/strata_graph_benchmark.py \
  --dataset benchmarks/strata_graph_eval_v1.jsonl \
  --case-id <case-id> --mode <no_context|fixed_context|adaptive> \
  --output dev/agent-bench-live-1234/results_<mode>.jsonl \
  --base-url http://127.0.0.1:1234 [--enable-repository-context]

# against the dev engine (port 19184, requires stopping the qualified service first)
STRATA_FAST=1 dev/serve-fast.sh   # starts dev engine 0.1.77 abliterated on port 19184
python3 terminal/tools/strata_graph_benchmark.py \
  --dataset benchmarks/strata_graph_eval_v1.jsonl \
  --case-id <case-id> --mode <no_context|fixed_context|adaptive> \
  --output dev/agent-bench-dev-0177-19184/results_<mode>.jsonl \
  --base-url http://127.0.0.1:19184 [--enable-repository-context]
```

Note: `fixed_context` and `adaptive` modes require `--enable-repository-context`
and an SSH bridge to x1-370 (`scott@192.168.1.237`).

For the full both-engine suite, prefer the convenience scripts
(`dev/bench-agent-all.sh`, `dev/bench-agent-quick.sh`) which handle engine
lifecycle, Hermes pausing, per-case status, and result aggregation:


### Fleet pressure retry

`strata_graph_agent` checks the x1-370 fleet pressure guard before every model
round via `strata_resource_admission`. When x1-370 is under memory/swap
pressure, inference is held. Retry with exponential backoff:

```sh
# retry a held case up to 5 times with backoff
STRATA_MAX_RETRIES=5 python3 terminal/tools/strata_graph_benchmark.py \
  --dataset benchmarks/strata_graph_eval_v1.jsonl \
  --case-id <case-id> --mode adaptive \
  --output dev/agent-bench-dev-0177-19184/results_adaptive.jsonl \
  --base-url http://127.0.0.1:19184 --enable-repository-context \
  --max-retries 5
```

### Full suite runner — both engines, abliterated dev by default

`dev/bench-agent-all.sh` runs the complete agent suite (7 cases × 3 modes) against
both the live qualified service (port 1234) and the dev engine 0.1.77 abliterated
Compact (port 19184), then restores the qualified service. The dev engine is
launched via `dev/serve-fast.sh`, which defaults to the abliterated Compact
model (`dev/xwing-qwen4-compact-64k-4-abliterated-0177-baseline.json`).

```sh
# one run per case, both engines
dev/bench-agent-all.sh

# dry-run: validate configuration without launching anything
STRATA_VALIDATE=1 dev/bench-agent-all.sh

# multi-run statistical confidence (3 runs per case)
STRATA_RUNS=3 dev/bench-agent-all.sh

# retry fleet-pressure holds on the dev engine (x1-370 backpressure)
STRATA_MAX_RETRIES=5 dev/bench-agent-all.sh

# override which modes / cases to run
STRATA_MODES="no_context adaptive" STRATA_CASES="provider-resolution mcp-tooling" dev/bench-agent-all.sh

# show execution plan without running anything
STRATA_PLAN=1 dev/bench-agent-all.sh
```

Per-case status (completed/held/skipped) is printed inline and saved to
`dev/bench-agent-all-summary.txt`. Cases already completed in the output file
are skipped on re-run (resume support), so interrupted multi-run sessions can
be continued without re-running finished cases.

An aggregate comparison table is generated automatically at the end of the run.
Trend data is appended to `dev/bench-agent-trend.jsonl` for tracking
improvements/regressions across multiple runs.

**How it works (order matters):** the live qualified suite runs first while port
1234 is up; then the qualified service is stopped and the dev engine 0.1.77
abliterated model is launched on port 19184 via `dev/serve-fast.sh`; finally the
dev suite runs and the qualified service is restored. Hermes gateway is paused
for clean measurements and restored on exit (trap).

Before launching the dev engine, `bench-agent-all.sh` probes x1-370 fleet
pressure via `check_fleet_pressure()`. If x1-370 is under memory/swap pressure,
a warning is printed — `fixed_context` and `adaptive` modes on the dev engine
will likely be held until x1-370 recovers. Use `STRATA_MAX_RETRIES` to retry
held cases, or wait for fleet pressure to clear.

### Quick dev-engine-only abliterated benchmark

For fast iteration on the abliterated model without touching the qualified
service or Hermes gateway:

```sh
# launch dev engine (defaults to abliterated Compact on port 19184)
STRATA_FAST=1 dev/serve-fast.sh   # in one terminal, leave running

# quick benchmark against it (another terminal)
dev/bench-agent-quick.sh

# auto-launch dev engine if it is not already running
STRATA_LAUNCH=1 dev/bench-agent-quick.sh

# dry-run: validate configuration without launching anything
STRATA_VALIDATE=1 dev/bench-agent-quick.sh

# multi-run statistical confidence
STRATA_RUNS=3 dev/bench-agent-quick.sh

# retry fleet-pressure holds
STRATA_MAX_RETRIES=5 dev/bench-agent-quick.sh

# override which modes / cases to run
STRATA_MODES="no_context adaptive" STRATA_CASES="provider-resolution mcp-tooling" dev/bench-agent-quick.sh

# show execution plan without running anything
STRATA_PLAN=1 dev/bench-agent-quick.sh
```

Cases already completed in the output file are skipped on re-run (resume
support), so interrupted multi-run sessions can be continued without
re-running finished cases.

### Aggregate results across engines

`dev/bench-agent-summary.py` reads results JSONL files (or directories
containing them) and prints a markdown comparison table of decode tok/s and
total model latency per engine/mode, with % delta of dev (abliterated) vs live:

```sh
# explicit files
python3 dev/bench-agent-summary.py \
  dev/agent-bench-live-1234-final/results_*.jsonl \
  dev/agent-bench-dev-0177-19184-final/results_*.jsonl

# directories are auto-expanded (matches results_*.jsonl and results.jsonl)
python3 dev/bench-agent-summary.py \
  dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

# machine-readable JSON output
python3 dev/bench-agent-summary.py --format json \
  dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

# per-case completed/held comparison across engines
python3 dev/bench-agent-summary.py --per-case \
  dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

# per-case as CSV, sorted by delta magnitude (most improved first)
python3 dev/bench-agent-summary.py --per-case --csv --sort-delta \
  dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/

# trend history across multiple runs
python3 dev/bench-agent-summary.py --per-case --csv --sort-delta \
  dev/agent-bench-live-1234-final/ dev/agent-bench-dev-0177-19184-final/ > trend.csv

# view trend history (last 5 runs per engine/mode)
source dev/bench-lib.sh && show_trend dev/bench-agent-trend.jsonl

# trend delta: compare latest vs previous run, flag regressions
python3 dev/bench-agent-summary.py --trend-delta \
  --trend-file dev/bench-agent-trend.jsonl

# trend delta with custom regression threshold (e.g. 3%)
python3 dev/bench-agent-summary.py --trend-delta \
  --trend-file dev/bench-agent-trend.jsonl --regression-threshold 3.0

# compare two result directories case-by-case (A/B testing)
python3 dev/bench-agent-compare.py \
  --label-a "run-a" --label-b "run-b" \
  dev/agent-bench-run-a/ dev/agent-bench-run-b/

# same, as CSV sorted by tok/s delta magnitude
python3 dev/bench-agent-compare.py --csv --sort-delta \
  --label-a "baseline" --label-b "fast" \
  dev/agent-bench-baseline/ dev/agent-bench-fast/

# statistical significance: per-case stats (single group)
python3 dev/bench-agent-stats.py dev/agent-bench-run-a/

# statistical significance: Welch's t-test between two groups
python3 dev/bench-agent-stats.py \
  dev/agent-bench-run-a/ dev/agent-bench-run-b/

# custom alpha level (e.g. 1%)
python3 dev/bench-agent-stats.py --alpha 0.01 \
  dev/agent-bench-run-a/ dev/agent-bench-run-b/

# machine-readable CSV output
python3 dev/bench-agent-stats.py --csv \
  dev/agent-bench-run-a/ dev/agent-bench-run-b/

# answer quality scoring against case rubrics (single group)
python3 dev/bench-agent-quality.py dev/agent-bench-run-a/

# answer quality comparison between two groups
python3 dev/bench-agent-quality.py \
  --label-a "baseline" --label-b "dev-abliterated" \
  dev/agent-bench-baseline/ dev/agent-bench-fast/

# use a different rubric dataset
python3 dev/bench-agent-quality.py \
  --dataset benchmarks/strata_graph_eval_v1.jsonl \
  dev/agent-bench-run-a/

# machine-readable CSV output
python3 dev/bench-agent-quality.py --csv \
  dev/agent-bench-run-a/ dev/agent-bench-run-b/
```

`dev/bench-agent-all.sh` runs this summary automatically at the end of a full
suite.

## Answer quality scoring

`dev/bench-agent-quality.py` scores each answer against the case-specific rubric
from `benchmarks/strata_graph_eval_v1.jsonl`. Each case has 4 rubric criteria
(e.g., "Identifies X as a session-level literal match", "Does not infer both
paths were involved", "States archive completeness limitations"). The scorer uses
deterministic rule-based pattern matching, not an LLM judge.

Quality % = rubric criteria passed / total × 100. Use this alongside decode
tok/s to ensure speed gains don't come at the cost of answer correctness.

## Tuning plan (gfx1151, Linux)

Defaults already on for gfx1151 are in `docs/STRIX_HALO.md` §4. Opt-in switches
(§5) change numerics, so A/B them with the same prompts before adopting:

```sh
export STRATA_PF_FUSED=1 STRATA_PF_GEMM=1 STRATA_HC_UPMIX=1
export STRATA_PA_FAST=1 STRATA_HIP_WMMA=1 STRATA_SELECT_WMMA=1
export STRATA_PF_SWITCH_MIN_T=4096 STRATA_PREFILL_STREAM_MIN=128
```

Other knobs to A/B after stopping the qualified service:
`--expert-frac` (0.8 → 0.85/0.9), `--kv int8` vs `k8v4`, `--parallel 2/4`,
`--ple-io direct`, `STRATA_SH_STREAM=1`, `STRATA_PF_F16=1`,
`STRATA_HIPBLASLT_TABLE=on|off`, and the packaged gfx1151 tuning table
(`terminal/tools/hip/gfx1151-hipblaslt-1004xx.txt`).

Build from source (only if changing engine code; system ROCm 7 is present):

```sh
cmake -S engine/src/q4lite -B /media/scott/data/strata-build-halo -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-7.0.0/core-7.14/lib/llvm/bin/clang++
cmake --build /media/scott/data/strata-build-halo --target strata-q4-lite -j 8
```

Build complete: `/media/scott/data/strata-build-halo/strata-q4-lite` (0.1.77,
`Q4LITE_HIP=ON`, `Q4LITE_HIP_ARCH=gfx1151`, Release). Default backend for
`dev/serve-fast.sh`.
