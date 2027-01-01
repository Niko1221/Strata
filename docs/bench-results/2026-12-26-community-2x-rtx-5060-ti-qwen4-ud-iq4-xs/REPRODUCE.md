# Reproduction notes (sanitized)

This package records a completed measurement on 2026-12-26 (UTC). **Re-running is not required to
evaluate this report** — the raw records below are the evidence; the procedures are documented so a
researcher on equivalent hardware can repeat the measurement if they choose. Reproducing it requires
the same hardware class (2x RTX 5060 Ti 16 GB or comparable sm_120 cards), the same image lineage,
and the same model files. Container names, host name, and local addresses are placeholder-ised; the
serving API key was read in-container at run time and is never recorded. The bundled suite and probe
scripts use the Python 3 standard library only (measurement ran on CPython 3.15; no third-party
dependencies). Supply your own API key via the environment placeholders shown below — never embed
keys in files or shell history.

## Environment

- Host: dual-GPU desktop workstation — Intel i9-10900X (20 threads), 125.5 GiB RAM, Fedora 45
  (kernel 7.3.11-300.fc45), 2x NVIDIA RTX 5060 Ti 16 GB (GB206/sm_120), driver 620.85.02-open,
  CUDA 13.5, Docker 29.10.2.
- Image: `ghcr.io/niko1221/strata@sha256:c6a2b2c6eb7f17d853a7995134919591e33f4783f224986b9dd2ad866462cc47`
  (Strata v0.2.44, terminal 0.1.96 @ `464a7bde8c67…`; engine q4_lite 0.1.94-linux-x86_64-cuda-cuda13
  baked in; manifest `c6c4f830…`, binary `fbff104d…`).
- Model: Qwen4-35B-A3B UD-IQ4_XS — prepared trunk40 state (`trunk40-UD-IQ4_XS.gguf`
  `2d1d1cd5…fe7f7` + `expert-profile-40x256.bin`) from
  `unsloth/Qwen4-35B-A3B-GGUF` @ `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` (shard hashes verified
  at preparation).

## Serving configuration (the measured baseline)

Engine arguments and env exactly as in `README.md` (ctx 524288, KV int8, kv-resident 32768, prefill
4096, spec 2, conversation-cache 32000 MiB, expert-cache auto, vram-reserve 512 MiB, layer-split
auto, vision, trim-stage-weights, parallel 1, `STRATA_NO_AUTO_UPDATE=1`). Config anchors:
docker.json `71213647…`, docker.choices.json `5e5e711a…` (verified re-derived after every control
restore).

## Procedure (as executed)

### A. Official standard-v1 run (custom Qwen4 track)

```text
# Attached to the already-serving server (attach mode; the runner does not start an engine):
strata bench run --url http://localhost:8080 --suite standard-v1 --track custom \
  --track-notes "<custom Qwen4 track: model, engine manifest, server config>" \
  --output json --out <dir>
strata bench report <dir>        # strict validator; status must read complete
```

The track notes recorded in `standard-v1/results.json → run.command` state the custom-track status,
the engine manifest, the parallel=1 server, and the attach mode. Expected: run status `complete`;
10/12 sanity at server-default sampling; 512-token cap reached on all performance requests;
concurrency stage not selected.

### B. Custom frozen suite + agentic suite

```text
# Suite v2 (SHA-256 24b9ef4d...), temperature 0 throughout:
HAL_KEY=<runtime-key> HAL_API=http://localhost:8080/v1 \
  python3 custom-suite/qwen4-bench-suite.py all control
```

Workload definitions are in the script (`perf_suite()`, `agentic_suite()`): P-SHORT x3 fresh
~33-token prompts (64-token cap); P-MED x2 identical 1,117-token prompt (128-token cap; trial 0
cold, trial 1 prefix-reuse); P-LONG x1 needle-in-filler (**measured 50,198 prompt tokens**; cold);
M-MULTI 3-turn continuity; TTFT-SHORT/TTFT-MED streaming single-trial; 10 agentic fixture tasks
(mock tools, programmatic scoring). Expected at this configuration: decode 127.1 / 158.4 tok/s
(P-SHORT / P-MED medians), P-LONG ~6,333 tok/s, agentic 10/10.

Reproducibility check: run the suite twice (v1/v2 pattern) and compare medians + pass/fail; expect
stable pass/fail and medians, with generative token counts varying ±10–30% (reasoning model at
temperature 0 is not bit-deterministic).

### C. Tuning candidates (single-variable; control restored each cycle)

Per candidate, as executed with the mission's candidate runner (hash `9ddda2b5…`, retained in the
contributor's evidence workspace — not in this PR):

```text
# 1. Capture exact config + hash + GPU headroom.
# 2. Stop the serving container; recreate with ONE parameter changed
#    (e.g. C4: --prefill 8192; C5: --spec 3; C2: --conversation-cache-mib 40000/48000;
#     C3: --kv-resident 40960; C6: PARALLEL=2; C1: --ulimit memlock=-1:-1).
# 3. Wait healthy; verify engine path/manifest + no download.
# 4. Run the frozen suite (step B) against the variant.
# 5. Stop the variant; restore the control (baseline launch preset + removed launch files);
#    verify anchors 71213647... / 5e5e711a... exactly.
```

C4 confirmation probe (`tuning/probe-long.py`, hash `4220039b…`): 3x repeats of the identical P-LONG
prompt per configuration; trial 0 is cold, trials 1–2 are prefix-cache hits (recorded, excluded from
the cold comparison). Expected cold values at this model/engine: control ~6,252.6 tok/s,
prefill-8192 ~6,623.5 tok/s (n=2 cold per config — under-qualified; do not treat as adoption-grade).

C6 concurrency probe (`tuning/probe-c6.sh`, sanitized copy of hash `4eb7ae43…`): two simultaneous
requests; verify parallel completion, no OOM, flat VRAM. Note the 16-token probe budget is consumed
by reasoning tokens on this model, so response-correctness checking requires a larger budget.

## Verification anchors used throughout

- Image digest, engine manifest (`c6c4f830…`), engine binary (`fbff104d…`), config anchors
  (`71213647…` / `5e5e711a…`), model file (`2d1d1cd5…`), corpus (`e75eff8b…`).
- Every control restore was verified against the config anchors before the next measurement; the
  final production state was verified identical (healthy, restarts 0, OOM false).