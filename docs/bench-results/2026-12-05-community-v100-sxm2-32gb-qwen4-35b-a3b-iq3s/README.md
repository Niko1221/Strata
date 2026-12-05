# Qwen4-35B-A3B on one Tesla V100-SXM2 32 GB, 4 slots, 48K context (Windows, UD-IQ3_S)

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: Tesla V100-SXM2-32GB, 32 GiB VRAM
- CPU: Intel(R) Core(TM) i5-14600K (14 cores, 20 threads); installed RAM: 31.8 GiB; storage: AOC PCIE3.0 1TB SSD/NVMe
- OS: Windows 10 (10.0.19045); GPU driver: 582.53; CUDA (driver supports up to): 13.0
- Strata: engine 0.1.73 built from the qwen4 bring-up in #7774 (head `ac85058ca`, `q4_lite`, sm_70, CUDA 12.6.85, MSVC 14.40); not a release tag
- GPU detail (after the run, near idle): power_limit_w=300.00, power_draw_w=75.76, pcie=gen3 x16, pstate=P0, temp_c=78
- Background workloads: the server was a production install and was not drained for the run; the GPU also holds the vision tower (above)

## Model and configuration

- Model: Unsloth `UD-IQ3_S` (trunk view from `qwen4_split_gguf.py`, packed with `iq_pack.py`), PLE shard via `--ple-gguf` / `--ple-io direct`, MTP sidecar converted with `mtp_qwen4_rt.py` (q8), `--spec 4`; `strata-vision` is resident on the GPU (1,362 MiB)
- Context: 49152 tokens; parallel slots: 4
- Settings: see below; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 4 --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 137.7 (129.2-170.7) | 0.23 (0.20-0.29) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2363.7 (2236.3-2369.3) | not measured | 1.73 (1.71-1.81) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2447.5 (2397.1-2458.7) | not measured | 6.60 (6.57-6.74) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2309.0 (2302.9-2318.5) | not measured | 13.91 (13.87-13.97) |
| agent session, follow-up turns | 15591 (15575-15600) at the last turn | see below | up to 64 | 3 | see below | 126.3 (119.7-138.8) | 2.16 (1.17-3.50) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.91 s (0.83-0.95). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 685.8 | 0.833 | 138.1 |
| 1 | 5688 | 559 | 5129 | 1478.2 | 3.501 | 130.8 |
| 2 | 7208 | 5738 | 1470 | 1221.8 | 1.239 | 134.6 |
| 3 | 10496 | 7265 | 3231 | 1337.3 | 2.452 | 121.8 |
| 4 | 12617 | 10549 | 2068 | 1300.5 | 1.631 | 122.3 |
| 5 | 15591 | 12665 | 2926 | 1287.1 | 2.314 | 121.5 |

### Concurrency: 4 clients

Total 115.7 tok/s (101.9-119.4); first token p50 1.205 s, p95 1.959 s; request latency p50 4.339 s, p95 5.013 s; errors 0. Server parallel slots: 4 (requests beyond that wait their turn).

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Settings (arm B, the one in use)

```
--pack <pack> --native <trunk40.gguf> --native-dense-gguf <trunk40.gguf> --ple-gguf <shard2.gguf> --ple-io direct
--mtp <mtp-rt-q8> --spec 4 --spec-min-p 0.5 --batch-mtp
--max-context 49152 --kv int8 --expert-profile <profile> --expert-cache auto --ssd-experts
--vram-reserve-mib 1536 --prefill auto:4096 --memory-limit-mib 29696 --pcie-frac 1 --no-prefill-borrow
--conversation-cache-slots 8 --conversation-cache-min-tokens 256     (server: "parallel": 4)
```

Environment: `STRATA_PLE_AUTO_RAM=0 STRATA_MTP_STAGE0=1 STRATA_PIPED_CONCURRENT=1 STRATA_PREFILL_CPU_SHARE=0` and the nine switches of
`parallel_stack_table()` (`STRATA_CKPT_POOL=1 STRATA_CKPT_POOL_READY=4 STRATA_SLOT_CKPT_MOVE=1 STRATA_SLOT_COPY_DIRECT=1
STRATA_SLOT_COPY_BATCHSYNC=1 STRATA_BATCH_GDN_GROUPS=1 STRATA_BATCH_ATTN_ROWS=1 STRATA_BATCH_SELF_COMMIT=1 STRATA_QSA_SLOTS=1`).

10,240 / 10,240 expert pairs are resident. int8 KV for 4 x 49,152 cells fits, so `--kv-resident` is not needed.

## Tuning arms (not the standard suite)

Before the suite above, six configurations were compared with a small harness of my own (temperature 0, 256 new tokens, 36K row 128). "20K" is a 20,566-token prompt, "36K" 36,218 tokens; `warm` repeats the 20K prompt (20,488 tokens from the conversation cache). The 4-way columns are four clients sending that warm prompt with different questions at once: mean wall time of the four, mean TTFT, aggregate decode. VRAM is `nvidia-smi` used memory after the run. One run per arm; per-run data in `arms.json`.

| Arm | 20K cold prompt tok/s | 20K cold decode tok/s | 20K warm decode tok/s | 36K prompt tok/s | 4-way reply s | 4-way TTFT s | 4-way aggregate tok/s | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: `--kv-resident 20480`, no parallel switches | 2072 | 117.5 | 114.0 | 1978 | 8.59 | 1.44 | 125.3 | 24463 |
| B: A without `--kv-resident`, nine parallel switches | 2057 | 114.3 | 111.5 | 1944 | 6.84 | 0.83 | 149.8 | 25938 |
| C: B + `STRATA_PF_WMMA=1`, `--prefill auto:16384` | 2092 | 118.4 | 104.9 | 1971 | 6.95 | 0.80 | 147.8 | 25938 |
| D: C + `STRATA_Q8_INPLACE=1` | 2079 | 121.5 | 109.2 | 1959 | 7.18 | 1.20 | 151.1 | 25940 |
| E: B with `--kv k8v4` | 1839 | 112.7 | 106.5 | 1783 | 7.36 | 1.23 | 147.1 | 25396 |
| F: B with `--max-context 65536` | 2063 | 117.7 | 108.8 | 1948 | 6.95 | 0.82 | 148.6 | 27008 |

Single-stream numbers do not move beyond run-to-run noise (cold decode 109-122 tok/s, prompt about 2,060 tok/s at 20K, 1,950-1,980 at 36K). What
moves is the 4-client case: A to B takes the mean reply from 8.59 s to 6.84 s and the aggregate from 125.3 to 149.8 tok/s (+19.6%), for +1,475 MiB.
Arms C to F did not beat B, so B is what runs.

Other points:

- `k8v4` (E) saves about 540 MiB against B but prompt reading drops from 2,057 to 1,839 tok/s at 20K and MTP acceptance from 71.5% to 64.3%.
- `--max-context 65536` (F) costs 1,070 MiB more than B and measures the same.
- MTP acceptance at `--spec 4`: 64-80% on this prompt set (arm E lowest) (a templated Traditional Chinese customer-service workload, so it drafts well; random text will accept less).
- Parallel 1..5 earlier the same day, 20K prompt, int8 with `--kv-resident 20480`: five slots start and fit (about 8 GiB free) but long
  multi-turn chats with five clients went past the KV window and the mean turn time was 108.6 s against 87.8 s with four, so the sweet spot on this
  card is 4 slots. These runs used a different harness and are not in `results.json`.

The suite above is arm B. Its "4 clients" row (115.7 tok/s) uses short prompts; the 149.8 tok/s of arm B is the warm 20K case, so the two are not comparable.

## Against the other V100 report

| | this report | 1x V100, `QWEN4_35B.md` (MTP) |
| --- | --- | --- |
| Quant, context | UD-IQ3_S, 49,152 x 4 slots | Q4_K_M-class, 262,144 x 1 slot |
| chat decode tok/s | 137.7 | 82.7 |
| agent decode tok/s | 126.3 | 102.5 |
| 4K / 16K prompt tok/s | 2,364 / 2,448 | 2,406 / 2,527 |

Not like for like (smaller quant, all 10,240 experts resident here, SXM2 with a 300 W limit). Prompt reading is within a few percent; the decode difference is mostly the quant and the expert residency.

## Windows note

`arch_defaults.cpp` applies `parallel_default_env_cuda()` only on Linux CUDA (`linux_cuda`), so on Windows the nine switches above are not on
by default even with `--batch 4`; they have to be in the config's `env`. That is what arm A against B measures. I did not change the
engine here.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 137 s.

The tuning arms are one run each with a private customer-service prompt set (only token counts and timings are published); the suite rows are 3 runs. The greedy text of arms A and B was not diffed.
