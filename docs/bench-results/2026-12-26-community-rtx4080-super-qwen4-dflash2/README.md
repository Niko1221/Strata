# Community benchmark on RTX 4080 SUPER

Measured on 2026-12-26 by @ericwanderlust. AI assisted with evidence reconciliation and drafting; the contributor confirmed personal review and relevant reruns. DFlash2 Q8 plus suffix drafting reduced request time by 49.40% and 49.72% for a 1,492-token sequence. For the correct, byte-identical SQLite answer, it increased request time by 11.34% and 9.67%. Both comparisons used the same downstream Qwen4 build and reversed the run order.

## Hardware and software

- RTX 4080 SUPER, 16,376 MiB (sm_89), Intel Core i7-14700KF, 64 GB system RAM, SSD-backed experts. Ubuntu 26.04.1 LTS, driver 595.99.02, CUDA 13.0.88. PCIe link width and GPU power limits are unavailable. For the ABBA runs, each arm's highest sampled whole-device framebuffer reading is in the metadata (driver-reported MB). A sample maximum is not a process or instantaneous peak. The 128K diagnostic has no framebuffer samples.
- Strata v0.2.44+2, engine 0.1.96, CUDA `q4_lite` geometry. Both arms used the same downstream binary built on upstream [`464a7bde8c67caf98a65a971fa8bc9856720941c`](https://github.com/Niko1221/Strata/commit/464a7bde8c67caf98a65a971fa8bc9856720941c). See [metadata.json](metadata.json) for its binary digest and the measured host cgroup peaks.
- The GPU was reserved for the benchmark during each run. Each arm had a 22 GiB cgroup high watermark, 24 GiB limit and disabled cgroup swap. No new cgroup high/max events or host swapout pages were recorded in the measured windows. CPU-side background load and power were not controlled.

## Model and configuration

- Swift Qwen4-35B-A3B GSQ-RCO IQ3_S (abliterated). Local trunk40 GGUF, PLE shard, tokenizer, native expert pack, and 40×256 expert profile. The exact model packaging and revision are unavailable as a public artifact.
- One active request, four configured slots, 131,072-token context, INT8 KV with 32,768 resident tokens, 18,432 prefill chunk, automatic GPU expert cache, 0.90 GiB host expert residency, 512 MiB VRAM reserve and zero conversation-cache budget. Identical diagnostic and tuning settings in both arms.
- A0 uses drafting off, `--spec 2 --suffix-draft 0 --lookup-max-t 0`. D uses DFlash2 Q8, `--spec 6 --draft-conf 0.35 --draft-tap block-input --draft-fallback none`, a local draft vocabulary, and suffix enabled by the engine. Startup logs and accepted proposals confirm four native slot drafters. D changes the combined configuration and its automatically sized expert cache.

### Launch and replay

[config-A0.json](config-A0.json) and [config-D.json](config-D.json) preserve the benchmark engine flags and performance environment with local inputs replaced by relative asset paths. The standalone replay uses an upstream-shaped loopback HTTP server and the same request bodies with a local model alias. The original client traversed a downstream request layer, and the standalone profiles omit its instrumentation. Use this replay to test the workload and inspect counters. Exact historical output bytes and timings require the original build and assets.

In the report directory, provide the existing engine at `./assets/strata`, its library directory at `./assets/lib`, and the local files named in the configs. Set `STRATA_CONTROL` to the absolute directory containing `serve/server.py` and its matching control modules. Use that release's Python environment, Bash, curl, jq, and a Linux user systemd instance. The command below starts one arm. Repeat for A1, D1, D2, A2 in each workload series, starting a fresh engine for each run.

```bash
arm=A0  # use D for either D arm
systemd-run --user --scope --quiet -p MemoryHigh=22G -p MemoryMax=24G -p MemorySwapMax=0 \
  env STRATA_NO_ACQUIRE=1 PYTHONPATH="$STRATA_CONTROL" python -B -m serve.server \
  --engine strata --offline --host 127.0.0.1 --port 8095 --no-api-key --config "config-$arm.json"
```

From another terminal in the same report directory, wait for the server to be ready and set a unique run label, using the numeric and task series in separate cold starts. Stop the foreground server between arms. The saved SSE files contain terminal engine timings. The curl total measures the complete HTTP request; client first-token and decode spans in the historical CSV use the arrival of non-empty content deltas.

```bash
set -o pipefail
url=http://127.0.0.1:8095/v1/chat/completions
run=numeric-A1
cases=(numeric)  # for tasks-A1 and the other task runs, use cases=(code sql report)
jq -ce .warmup payloads.json | curl -fsS -H 'Content-Type: application/json' --data-binary @- "$url" \
  | jq -e '.choices[0].message.content == "BLUE"'
for case_name in "${cases[@]}"; do
  jq -ce --arg k "$case_name" '.[$k]' payloads.json \
    | curl -fsSN -H 'Content-Type: application/json' --data-binary @- \
        -o "$run-$case_name.sse" -w 'total_s=%{time_total}\n' "$url" || break
done
```

## Method

Two independent same-day ABBA series each used four fresh processes in the order A1, D1, D2, A2. Each process answered a common BLUE warm-up before any measured request. The numeric series sent one request capped at 1,800 tokens. The task series sent Python, SQLite and Chinese handoff prompts in that order, each capped at 512 tokens. All scored requests used greedy sampling, no reasoning tokens, and zero prefix reuse. The expert cache could adapt within each arm. The host page cache was not reset.

[results.csv](results.csv) contains all 16 requests from the two ABBA series and two ancillary 128K requests. Prompt and decode timing columns use the engine's terminal SSE counters, cross-checked against the prompt and batch lines. Engine batch rows per second have a separate denominator and include admission. Client TTFT is time to the first non-empty answer delta. Client decode span runs from the first to the last answer delta. Client wall time runs through the completed stream and excludes startup and the common warm-up. [engine-sse-excerpts.log](engine-sse-excerpts.log) retains allowlisted verbatim engine lines and projected numeric terminal SSE fields.

## Results

Medians and ranges are over two runs per configuration and task. All rows had zero reused tokens.

| Task | Arm | Input | Output | Prefill tok/s median [min–max] | Engine decode tok/s median [min–max] | TTFT median s | Total median s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Number sequence | A0 | 97 | 1,492 | 74.65 [74.5–74.8] | 144.50 [144.4–144.6] | 1.330 | 11.646 |
| Number sequence | D | 97 | 1,492 | 68.35 [68.3–68.4] | 336.60 [335.4–337.8] | 1.452 | 5.874 |
| Python dispatch | A0 | 292 | 213–214 | 174.30 [172.4–176.2] | 83.65 [81.7–85.6] | 1.709 | 4.254 |
| Python dispatch | D | 292 | 218 | 153.15 [149.8–156.5] | 76.20 [75.8–76.6] | 1.943 | 4.793 |
| SQLite aggregation | A0 | 252 | 174 | 301.10 [299.6–302.6] | 106.45 [105.5–107.4] | 0.869 | 2.497 |
| SQLite aggregation | D | 252 | 174 | 175.35 [171.6–179.1] | 134.25 [134.0–134.5] | 1.471 | 2.759 |
| Chinese handoff report | A0 | 320 | 147 | 453.20 [421.3–485.1] | 121.05 [118.1–124.0] | 0.742 | 1.950 |
| Chinese handoff report | D | 320 | 147 | 310.75 [304.4–317.1] | 187.50 [182.7–192.3] | 1.065 | 1.841 |

Each numeric D arm accepted 1,242 of 1,251 proposals, comprising 1,225/1,230 for DFlash2 and 17/21 for suffix. In the task series, D accepted 835/1,029 overall, including 826/1,000 DFlash2 and 9/29 suffix. Summed request time for the three tasks averaged 8.701 s in A0 and 9.393 s in D. Proposal denominators come from terminal SSE and per-source counters. On the numeric task, both D runs committed 1,491 post-prefill tokens across 249 verification windows, about six rows per window. A0 used 1,491 one-row windows. Those counts explain why a combined verifier can emit hundreds of tokens per second without making hundreds of separate weight-streaming passes.

In an earlier exploratory run of five configurations, the A0 and D 128,222-input-token arms each generated 192 byte-identical output tokens. Prefill rose from 15.2562 to 16.0071 s, decode from 99.5 to 135.8 tok/s, and total latency from 17.4382 to 17.6819 s. The pair had one run per configuration, and it does not enter the ABBA totals.

## Correctness and limitations

- The four number sequences matched the expected comma-delimited integers from 1 through 400 and one another byte-for-byte. The workload is highly predictable.
- The four Python answers passed 1,360 dispatch cases each in a restricted AST interpreter, with some variation in formatting and output length.
- The four SQLite answers were byte-identical and passed two in-memory fixture sets for expected columns, rows, integer types, ties and NULL behavior. Faster D decode was outweighed by higher prefill and first-token latency in both pairs.
- All four Chinese handoff answers were identical and factually wrong. The expected totals were 110 today, up 10, 100 closed and 10 open, with open counts East 7, West 2, South 1. Every answer reported 120 today, up 20, 20 open, and placed South before West.
- The local engine's source and MMQ scans passed. The binary ggml scan flagged one raw string in the CUDA fatbin, while host and CUDA ELF symbol checks found zero matches. The binary raw-scan result remains unresolved.
- The comparison covers one GPU and two observations per arm, below the community guide's three-repetition suggestion. Stock upstream, independent suffix-off DFlash2, concurrent requests, standard-protocol benchmarks and broader numerical parity were unmeasured. The data characterize the two configurations on these prompts.
