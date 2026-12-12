# Benchmark harness (as used for this report)

The Python and shell code that produced every number in this folder, copied from the run with machine-specific names
removed (host and user names, the harness folder, a site-specific config path). Python 3 (the run used 3.14), stdlib plus `psutil`,
`pillow` and `tokenizers` in a venv; Linux with an AMD GPU (sysfs telemetry). Run, harness fixes and first analysis
were done by an AI coding agent (Claude Code) following a written plan; see `CHANGES.md` for every fix made during the run.

It drives a Strata server over its OpenAI-compatible API, one engine at a time, and writes one JSON line per request to
`results/<run>/records.jsonl` plus a 0.5 s hardware trace to `results/<run>/telemetry.csv`. It was written for one
machine: the production config, model paths and the local model router (`llama-swap`) are referenced by path and
can be overridden with the environment variables below. Read `bench/common.py` and `bench/engine.py` before running it
elsewhere.

## Files

| File | What it does |
| --- | --- |
| `bench/run.py` | Orchestrator: stops the local serving stack, runs the phases in order, resumes after a crash, always restores the serving stack. |
| `bench/common.py` | Paths, safety limits (RAM floor, disk cap), the record writer and the run state used for resume. |
| `bench/ctx.py` | The test context and `measure()`, the one function every request goes through; the RAM guard that restarts the engine before long prompts. |
| `bench/engine.py` | Starts / stops a Strata server from a variant of the production config (written into the run folder; the original is only read). |
| `bench/client.py` | Streaming OpenAI / Anthropic client: TTFT, stream gaps, usage, the server's `timings`. |
| `bench/telemetry.py` | 0.5 s sampler: VRAM, GTT, GPU busy / power / temperatures / clocks / fan, RAM, swap, NVMe, engine RSS / VRAM. |
| `bench/prompts.py` | Prompt corpus (Strata's own docs and source), token-length targeting, salts, needles. |
| `bench/data.py` | Known-answer items, tool-calling cases, JSON tasks, generated test images. |
| `bench/phases_core.py` | Phases P00-P08 and P11 (inventory, starts, official protocol, context / needle / output-length sweeps, quality, functional checks, agent sessions, determinism). |
| `bench/phases_ext.py` | Phases P09, P10, P12-P16 (config matrix, concurrency, edge cases, router, thermal soak, llama.cpp, diagnostics). |
| `bench/mockserver.py` | A fake Strata server for dry runs without a GPU (`BENCH_MOCK=1`). |
| `bench/hog.py` | RAM-pressure helper used by one edge case; never goes below its floor. |
| `bench/report.py` | Flattens `records.jsonl` into `tables/*.csv` and a first `summary.md`. |
| `bench/sanitize.py` | Makes a shareable copy of a run folder (addresses, host / user names via env, keys). |
| `scripts/preflight.sh` | Creates the venv and checks everything the run needs (OK / WARN / FAIL lines). |
| `scripts/launch.sh` | Starts a run detached from the terminal. |
| `scripts/status.sh` | One-screen status of a running benchmark. |
| `scripts/restore.sh` | Stops the run and any engine it started, restarts the serving stack. |
| `CHANGES.md` | Every harness fix made during the run, with time and reason. |

## Run it

```bash
bash scripts/preflight.sh                                   # venv + checks
BENCH_MOCK=1 BENCH_SCALE=0.02 .venv/bin/python -m bench.run --run-dir results/dryrun --no-restore   # no GPU
bash scripts/launch.sh run-<date>                           # the full run, detached
bash scripts/launch.sh run-<date> --phases P03 --rerun      # one phase again (records are appended, never overwritten)
.venv/bin/python -m bench.run --run-dir results/run-<date> --phases P05,P04   # several phases in the foreground
.venv/bin/python -m bench.report results/run-<date>          # tables/*.csv + summary.md
```

`bench.run` options: `--run-dir` (required), `--phases P03,P05`, `--skip P15`, `--rerun`, `--no-restore` (debugging
only), `--interval 0.5` (telemetry period, s). Finished phases are skipped on restart (resume).

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `BENCH_SCALE` | `1.0` | Scales repetitions and lengths down for smoke tests (e.g. `0.05`). |
| `BENCH_MOCK` | unset | `1` = run against `bench/mockserver.py`, never touches the GPU. |
| `BENCH_MATRIX_ONLY` | all | Comma list of P09 variants to run (e.g. `baseline,kv_fp16`). |
| `BENCH_SOAK_MIN` | `40` | Length of the P14 thermal soak, minutes. |
| `BENCH_AGENT_TURNS` | `30` (P08), `80` (P16-C) | Turns per agent session; set to 80 for the P08 rerun of this report. |
| `BENCH_RAM_RESTART_GB` | `5.0` | Restart the engine before a long prompt when MemAvailable is below this (GB = 10^9 bytes). |
| `BENCH_DIAG_PARTS` | `A,B,C,D` | Which P16 diagnostics to run. |
| `BENCH_DIAG_REQUESTS` | `45` | Requests per P16-A RAM-growth arm. |
| `BENCH_DIAG_RAM_STOP_GB` | `3.0` | P16 stops an arm when MemAvailable falls below this. |
| `BENCH_DIAG_SPILL_MIB` | `20480` | Size of the SSD conversation tier in P16-C. |
| `BENCH_ENGINE_PORT` / `BENCH_SWAP_PORT` | `18900` / `18980` | Loopback ports used by the harness's own engine and router. |
| `BENCH_PROD_CONFIG` | `/etc/strata/qwen4-35b-a3b.json` | The production engine config the variants are derived from (read only). |
| `BENCH_PROD_SWAP_CONFIG` | `/etc/llama-swap/config.yaml` | The router config (read only). |
| `BENCH_LLAMA_SWAP` | `/opt/llama-swap/bin/llama-swap` | Router binary for P13. |
| `BENCH_STRATA_PY` / `BENCH_STRATA_TERMINAL` | `/opt/strata/venv/bin/python` / `/opt/strata/terminal` | Installed Strata server. |
| `BENCH_STRATA_SRC` / `BENCH_STRATA_SRC_PY` | `~/src/Strata` / its `terminal/.venv` python | Source checkout for `strata bench run` (P02). |
| `BENCH_OFFICIAL_MODE` | `profile` | P02: `profile` (runner starts a fresh engine per arm) or `url`. |
| `BENCH_OFFICIAL_EXTRA` | empty | Extra arguments for `strata bench run`. |
| `BENCH_MODEL_REVISION`, `BENCH_CUSTOM_PACK`, `BENCH_BUILD_OPTIONS`, `BENCH_BACKGROUND`, `BENCH_TRACK_NOTES` | this run's values | Provenance passed to `strata bench run`. |
| `BENCH_REDACT_HOST_RE`, `BENCH_REDACT_USER_RE`, `BENCH_LEFTOVER_WORDS` | unset | `bench/sanitize.py`: your host / user name patterns and words to warn about. |

## Differences from the code that ran

Only text was replaced; no logic changed. The harness folder `~/<host>-bench` is called `~/strata-bench`, the
gpu-mode file is `/etc/<site>/gpu-mode`, and the sanitizer reads host / user patterns from the environment. Three test
inputs contained the machine's name and now use neutral words: the `prose` short prompt names the server "Halberd",
the string-reversal item reverses "lantern", and the OCR test image reads "LANTERN 4271" (the expected answer, 4271, is
unchanged). A rerun therefore uses a slightly different `prose` prompt and string-reversal item from the measured run.

The default of `BENCH_TRACK_NOTES` in `bench/phases_core.py` is the text that was passed to `strata bench run` and still
says "-167 mV / 300 W". That was the intended GPU tuning, but a GPU reset two days before the run had cleared it: during
the run the card ran at stock voltage, default 291 W power limit (sysfs: 0 mV offset, 291 W cap). Set your own notes.
