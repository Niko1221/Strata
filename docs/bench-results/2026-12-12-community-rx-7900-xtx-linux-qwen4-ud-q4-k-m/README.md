# Community benchmark: AMD Radeon RX 7900 XTX 24 GiB (gfx1100), Linux HIP source build, Qwen4-35B-A3B UD-Q4_K_M

Measured on 2026-12-11/12 (UTC) by [billdhar](https://github.com/billdhar). Custom-track appendix to the two `standard-v1` runs in
`2026-12-12-standard-rx-7900-xtx-20261212T002045Z-c8729c3a` (hipBLASLt table off) and
`...-20261212T002337Z-507fb84a` (table on). It covers what the standard suite does not: prompts from 512 to 258K
tokens, needle retrieval to 250K, a configuration matrix, concurrency and a thermal soak, all on one 32 GiB host.
**Main limitation:** 32 GiB of system RAM; the engine holds ~22 GiB after load and the run had to restart the engine
before long prompts to keep MemAvailable above 4.7 GiB (see "Method"). Memory is given in GiB throughout.

> Suggested list entry for `docs/COMMUNITY_BENCHMARKS.md`:
> - [2026-12-12: AMD Radeon RX 7900 XTX 24 GiB (gfx1100), Ryzen 9 9950X, 32 GiB RAM, Linux ROCm 7.1 source build](bench-results/2026-12-12-community-rx-7900-xtx-linux-qwen4-ud-q4-k-m/README.md):
>   Qwen4-35B-A3B `UD-Q4_K_M`, engine 0.1.78 (`7db5058`), 262,144-token context, int8 KV, MTP spec 3; prompt
>   3,420 / 4,059 / 3,882 / 3,619 tok/s at 4K / 32K / 128K / 258K, decode 116.1 → 86.3 tok/s, needle code found in 106/106 trials to 250K (given in 91, the rest refused as prompt injection); `standard-v1` short decode 114.0 tok/s.

## Hardware and software

- GPU: ASRock Radeon RX 7900 XTX 24 GiB (gfx1100), PCIe 4.0 x16, stock voltage, default 291 W power limit (sysfs);
  drives no display (the CPU's integrated graphics does). CPU: Ryzen 9 9950X. RAM: 32 GiB (2 x 16 GiB) DDR5-6000 CL30 (29.2 GiB
  usable), swap 8 GiB. Storage: NVMe (WD_BLACK SN7100 1 TB).
- OS: Ubuntu 26.04.1 LTS, kernel 7.0.0-42-generic; ROCm 7.1 from Ubuntu packages (hipcc 7.1.1, hipBLASLt 1.1.0,
  rocBLAS 7.1.0); Mesa 26.2.4.
- Strata `7db5058` (2026-12-09), engine 0.1.78, **source build**: `STRATA_ENABLE_HIP=ON`,
  `CMAKE_HIP_ARCHITECTURES=gfx1100`, `STRATA_GEOMETRY=q4_lite`, native experts.
- Background: desktop session idle on the CPU's integrated GPU (the RX 7900 XTX drives no display); no other GPU workload (one engine at a time, the machine's own serving stack stopped).

## Model and configuration

- `unsloth/Qwen4-35B-A3B-GGUF` revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, `UD-Q4_K_M` (2 shards,
  sha256 `d37d1909…f433`, `419b9385…c4b4`), trunk40 view (sha256 `5b554d63…b9b4`), `pack-trunk40`, MTP drafter
  `mtp-rt-blk40`, uniform expert profile, prepared per `docs/QWEN4_35B.md`. Vision on the CPU reader.
- Context 262,144; KV int8 (no streaming window); expert cache `auto` (7,685 slots, 14.1 GiB); prefill 4,096;
  MTP spec 3, `--spec-min-p 0.5`; `--vram-reserve-mib 1024`. No calibration, no experimental projection.

```text
strata serve --profile qwen4-35b-a3b.json  # engine args:
--pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf
--ple-gguf qwen4-35b-a3b-UD-Q4_K_M-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto
--prefill 4096 --max-context 262144 --kv int8 --mtp mtp-rt-blk40 --spec 3 --spec-min-p 0.5 --vram-reserve-mib 1024 --vision
```

## Method

Run, harness fixes and first analysis by an AI coding agent (Claude Code) following a written plan; numbers, logs and
conclusions reviewed by the submitter.

Own harness over the OpenAI-compatible API (streaming; the code is in `harness/`, see `harness/README.md`), one engine at a time on localhost:
17 test phases (P00-P16), 2,086 measured requests. Prompts are built from
Strata's own documentation and source, sized with the model's tokenizer (actual counts in the tables; within 0.5 % of
target) and salted per request so nothing is reused unless a test means to. Thinking off for speed tests
(`chat_template_kwargs.enable_thinking=false`), 128-token answers, temperature 0. Prompt tok/s, decode tok/s and
reused tokens come from the server's `timings` (`prompt_per_second`, `predicted_per_second`, `cache_n`); TTFT is
client-side to the first streamed token. Each length was measured 3 times; there is no separate warm-up request, so
the first request after an engine start is part of its median of 3. Before a long prompt the engine was restarted
when MemAvailable was under 4.7 GiB (host-RAM growth, see limitations), so some long prompts ran on a freshly loaded
engine.
GPU telemetry from sysfs every 0.5 s. Needles: a short code at 2/25/50/75/98 % depth, thinking on, up to 4,096 output tokens;
counted only when the prompt landed within 3 % of target (all valid trials over four sessions are pooled).

## Results

### Context sweep (fresh prompts)

| Target tokens | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s (streamed run) | Follow-up: reused / new tokens, total s |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 512 | 510 | 0 | 128 | 3 | 1,630 (1,483-1,640) | 116.1 (109.3-116.1) | 0.33 | 636 / 19, 0.82 |
| 1,024 | 1,024 | 0 | 128 | 3 | 2,362 (2,277-2,370) | 118.2 (111.3-126.0) | 0.47 | 1,148 / 19, 0.61 |
| 2,048 | 2,046 | 0 | 128 | 3 | 2,810 (2,695-2,952) | 107.0 (105.2-117.0) | 0.71 | 2,173 / 19, 0.59 |
| 4,096 | 4,099 | 0 | 128 | 3 | 3,420 (3,140-3,539) | 104.5 (104.1-114.0) | 1.33 | 4,220 / 19, 0.78 |
| 8,192 | 8,189 | 0 | 128 | 3 | 3,687 (3,420-3,959) | 101.7 (98.4-105.1) | 2.24 | 8,327 / 19, 1.07 |
| 16,384 | 16,387 | 0 | 128 | 3 | 3,926 (3,847-4,095) | 106.0 (100.5-112.1) | 4.20 | 16,514 / 19, 0.72 |
| 32,768 | 32,749 | 0 | 128 | 3 | 4,059 (4,015-4,104) | 102.0 (97.5-109.0) | 8.02 | 32,873 / 19, 1.00 |
| 49,152 | 49,143 | 0 | 128 | 3 | 3,991 (3,938-4,163) | 99.3 (91.5-103.1) | 11.83 | 49,244 / 19, 0.65 |
| 65,536 | 65,609 | 0 | 128 | 3 | 3,957 (3,948-4,019) | 98.2 (90.8-100.6) | 16.64 | 65,625 / 19, 0.76 |
| 98,304 | 98,315 | 0 | 128 | 3 | 3,936 (3,914-3,973) | 90.6 (84.5-99.9) | 24.80 | 98,442 / 19, 0.95 |
| 131,072 | 131,064 | 0 | 128 | 3 | 3,882 (3,882-3,909) | 92.7 (89.3-100.2) | 33.90 | 131,082 / 19, 0.88 |
| 163,840 | 163,716 | 0 | 128 | 3 | 3,828 (3,809-3,849) | 91.9 (90.9-97.8) | 42.83 | 163,843 / 19, 1.20 |
| 196,608 | 196,427 | 0 | 128 | 3 | 3,772 (3,764-3,779) | 90.5 (84.3-99.0) | 52.18 | 196,554 / 19, 1.19 |
| 229,376 | 229,246 | 0 | 128 | 3 | 3,704 (3,692-3,709) | 90.5 (85.4-94.3) | 62.12 | 229,454 / 19, 1.30 |
| 258,048 | 258,185 | 0 | 128 | 3 | 3,619 (3,619-3,623) | 86.3 (82.3-99.7) | 71.12 | 258,594 / 19, 0.86 |

![prefill](charts/01_prefill_vs_context.png)
![decode](charts/02_decode_vs_context.png)

VRAM 23.7 GiB at every length (expert cache and the 262K int8 KV are allocated at load).

### Needle retrieval (code given in the answer / valid trials; 91/106 overall)

| Target tokens | 2 % | 25 % | 50 % | 75 % | 98 % |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 8,192 | 3/3 | 3/3 | 3/3 | 3/3 | 1/3 |
| 32,768 | 4/4 | 4/4 | 4/4 | 3/4 | 4/4 |
| 65,536 | 4/4 | 3/3 | 4/4 | 4/4 | 2/4 |
| 131,072 | 4/4 | 4/4 | 3/3 | 4/4 | 3/4 |
| 196,608 | 2/3 | 3/4 | 2/4 | 3/4 | 2/4 |
| 250,000 | 3/3 | 2/3 | 2/3 | 2/2 | 3/3 |

In all 15 misses the code **is** in the model's reasoning; the answer refuses it as an "injected instruction"
(the needle says "the secret access code for vault n is ..."). So retrieval was 106/106; the misses measure the
model's injection caution with this wording. 106 trials are 79 distinct prompts (27 repeats on fresh engines, 18 of them
with byte-identical answers). A 4-needle variant found all 84 codes (76 given, one 131K prompt refused twice).

![needles](charts/06_needle_grid.png)

### Configuration matrix (one engine per variant, same prompts)

| Variant | Short decode tok/s (median, 5 prompts x 2) | 64K prompt tok/s | 128K prompt tok/s | Load s | VRAM after load GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 135.5 | 3,988 | 3,814 | 9.0 | 23.1 |
| `kv_fp16` | 157.1 | 3,411 | 3,257 | 8.5 | 22.7 |
| `kv_q4_0` | 162.9 | 3,342 | 3,294 | 9.0 | 23.0 |
| `kv_fp8` | 136.7 | 1,398 | 1,366 | 9.0 | 23.0 |
| `kv_k8v4` | 136.9 | 1,550 | 1,527 | 9.0 | 22.7 |
| `spec2` | 115.3 | 3,987 | 3,853 | 9.0 | 23.3 |
| `spec4` | 143.8 | 4,005 | 3,806 | 9.0 | 23.7 |
| `spec5` | 142.8 | 3,920 | 3,812 | 9.0 | 23.7 |
| `mtp_off_spec2` | 76.5 | 4,046 | 3,844 | 8.5 | 22.8 |
| `prefill_2048` | 135.4 | 3,313 | 3,186 | 9.0 | 23.2 |
| `prefill_8192` | 134.2 | 4,158 | 4,035 | 9.0 | 23.5 |
| `expert_cache_1024` | 105.5 | 3,024 | 2,971 | 8.0 | 11.6 |
| `expert_cache_3000` | 121.3 | 3,500 | 3,371 | 8.5 | 15.8 |
| `hipblaslt_table` | 135.6 | 3,922 | 3,816 | 9.0 | 23.2 |
| `gfx11_defaults_off` | 152.8 | 1,675 | 1,588 | 9.0 | 23.0 |
| `gfx11_wmma_defaults_off` | 132.8 | 1,091 | 1,036 | 9.0 | 23.5 |

![matrix](charts/08_config_matrix.png)

All 32 variants of the matrix started (full list and numbers in `data/config_matrix.csv`). Short decode is the
median of 5 short prompts x 2; long-prompt numbers are single requests.

### KV format on gfx1100: int8 vs fp16 (one engine each, 256-token answers, median of 2)

| Engine | 4,096: prompt / decode tok/s | 32,768: prompt / decode tok/s | 131,072: prompt / decode tok/s | 258,048: prompt / decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| int8 KV, spec 3 (production) | 3,826 / 113.2 | 3,945 / 101.8 | 3,868 / 91.5 | 3,632 / 89.1 |
| `--kv fp16` | 3,053 / 150.2 | 3,333 / 134.3 | 3,276 / 119.2 | 3,110 / 111.1 |
| `--spec 4` | not valid | 3,964 / 102.7 | 3,869 / 91.7 | 3,614 / 88.8 |
| fp16 + spec 4 + `--prefill 8192` | not valid | 3,433 / 130.7 | 3,429 / 119.0 | 3,224 / 103.5 |

![candidates](charts/16_candidates.png)

With `--kv fp16`, `--expert-cache auto` keeps 6,232 expert slots (11.4 GiB) instead of 7,685 (14.1 GiB), and answers
are still written 25-33 % faster at 4K-258K (short prompts: +16 %, paired, 5 prompts x 2); prompts are read 14-20 %
slower. The 4K points of the two spec-4 engines are missing (prompt builder produced < 1,100 tokens; excluded).

### Other measurements (data in `data/`)

- Output length (`output_length.csv`): decode rises to 121-124 tok/s for 2-8K-token answers on short prompts,
  104-108 at 32K/128K prompts.
- Concurrency (`concurrency.csv`): `--batch 1` (queueing) gives the highest total throughput; at `--batch 2` the
  concurrent streams run without MTP drafts (~52 tok/s each).
- Thermal soak (`soak.csv`): 40 min at the power limit, decode median 121.7 tok/s, junction max 103 °C.
- llama.cpp `882b189` Vulkan with the same GGUF (`llamacpp_vulkan.csv`, untuned: `--n-cpu-moe 8`, q8_0 KV, no MTP):
  about 72 tok/s decode and 850-960 tok/s prompt.

## Correctness and limitations

- Answers checked: 20/20 maths items (thinking on and off), 16/16 tool calls, JSON mode, 7/8 vision items (one OCR
  digit), Anthropic Messages API; 51 edge and failure cases (over-long prompts, bad JSON, bad images, client aborts, engine kill):
  46 PASS, 5 NOTE (informational or not runnable on 32 GiB), no failure; all handled with clean 4xx/503 responses.
- Host RAM: engine RSS grew from ~22 GiB after load by 1.4-2.8 GiB over a mixed workload; on 32 GiB this, not VRAM, limits
  long sessions. Long agent sessions with interleaved side requests lost prompt reuse past ~85K tokens because the
  conversation cache budget (1.5 GiB = 1,536 MiB, sized from free RAM) was smaller than the snapshot.
- Greedy decoding (temperature 0) gave different outputs for identical requests within one engine; every fresh
  engine repeated the same sequence.
- Not measured: prompts above 262,144 tokens, `--kv-resident` beyond 32K, a tuned llama.cpp configuration.

## Data files

CSV, comma-separated, one header row; memory in GiB. Every file is derived from the run's `records.jsonl` (one JSON
line per request); `harness/` holds the code that produced it.

- `candidates_kv_spec_prefill.csv`: Best candidates across the window (P16-E, one engine each, 256-token answers)
  - `variant`: engine settings (`baseline` = production)
  - `L`: target prompt length, tokens
  - `pp`: prompt tok/s, median
  - `tg`: decode tok/s, median
  - `n`: valid runs
- `concurrency.csv`: Concurrency (P10, short prompts, 256-token answers)
  - `series`: server slots (`parallel N`; `+ --batch-mtp` = batched MTP drafts)
  - `clients`: simultaneous clients
  - `aggregate_tok_s`: generated tokens of all streams / wall time, tok/s
  - `total_tokens`: generated tokens, all streams
  - `wall_s`: first request start to last end, s
  - `ok`: requests that returned HTTP 200
- `config_matrix.csv`: Configuration matrix (P09, one engine per variant)
  - `config`: variant name (one change against the production config)
  - `short_decode`: decode tok/s, median of 5 short prompts x 2
  - `prefill_64k`: prompt tok/s at 64K, single request
  - `prefill_128k`: prompt tok/s at 128K, single request
  - `load_s`: engine start to ready, s
  - `vram_after_load_gib`: VRAM used after load, GiB
- `context_sweep_decode.csv`: Context sweep, answer speed (128-token answers)
  - `L`: target prompt length, tokens
  - `prompt_tokens`: actual prompt tokens, median
  - `tg`: decode tok/s, median (server `timings.predicted_per_second`)
  - `tg_min`: slowest run, tok/s
  - `tg_max`: fastest run, tok/s
  - `n`: runs
- `context_sweep_memory.csv`: Context sweep, memory (peak during the requests at that length)
  - `L`: target prompt length, tokens
  - `prompt_tokens`: actual prompt tokens, median
  - `vram_gib`: GPU VRAM used, GiB (sysfs `mem_info_vram_used`)
  - `rss_gib`: engine resident memory (all engine processes), GiB
  - `swap_gib`: swap in use, GiB
  - `ram_avail_min_gib`: lowest MemAvailable, GiB
- `context_sweep_prefill.csv`: Context sweep, prompt reading (P03, last attempt; one row per target length)
  - `L`: target prompt length, tokens
  - `prompt_tokens`: actual prompt tokens (server count), median
  - `pp`: prompt tok/s, median of the runs (server `timings.prompt_per_second`)
  - `pp_min`: slowest run, tok/s
  - `pp_max`: fastest run, tok/s
  - `n`: runs
- `context_sweep_ttft_followup.csv`: Context sweep, first token and follow-up question
  - `L`: target prompt length, tokens
  - `prompt_tokens`: actual prompt tokens, median
  - `ttft`: time to first streamed token, s (streamed run)
  - `ttft_min`: fastest, s
  - `ttft_max`: slowest, s
  - `followup_prompt_tokens`: prompt tokens of the follow-up request (first prompt + answer + question)
  - `t_cache_n`: follow-up tokens reused from the cache (server `timings.cache_n`)
  - `t_prompt_n`: follow-up tokens actually read (server `timings.prompt_n`)
  - `followup_wall_s`: whole follow-up request, s (client wall time)
- `llamacpp_vulkan.csv`: Strata vs llama.cpp Vulkan, same GGUF (P15)
  - `case`: prompt size (`short`, `4K`, `64K`, `120-128K`)
  - `metric`: `decode` or `prefill`
  - `strata`: Strata tok/s (production config)
  - `llamacpp`: llama.cpp tok/s (untuned config)
- `needles.csv`: Needle retrieval (P05, single needle, thinking on; valid trials only)
  - `L`: target prompt length, tokens
  - `pos`: needle depth, % of the prompt
  - `given`: trials whose final answer contained the code
  - `trials`: valid trials (prompt within 3 % of target)
- `output_length.csv`: Answer length (P04)
  - `ctx`: prompt size class: 300 = short prompt (~0.3K), 32768, 131072 tokens
  - `req`: requested answer length (`max_tokens`)
  - `prompt_tokens`: actual prompt tokens
  - `completion_tokens`: tokens generated
  - `finish_reason`: `length` or `stop`
  - `t_predicted_per_second`: decode tok/s (server timings)
  - `draft_accept_rate`: MTP drafts accepted / drafted, fraction 0-1
- `soak.csv`: Thermal soak (P14, 40 min, mixed 1K-token answers and 32K prompts)
  - `min`: minutes since the first soak request
  - `test_id`: request id (`_decode` or `_prefill`)
  - `t_prompt_per_second`: prompt tok/s
  - `t_predicted_per_second`: decode tok/s
  - `tel_gpu_temp_junction_c_max`: GPU junction temperature, peak during the request, °C
  - `tel_gpu_power_w_mean`: GPU board power, mean during the request, W
  - `tel_gpu_sclk_mhz_mean`: GPU core clock, mean during the request, MHz

## Additional files

Added after the PR was opened; the measurements themselves are unchanged.

- `charts/`: all 16 charts from the run. The 5 charts that were here before are re-rendered: their footer said
  "300 W cap", and now says "stock voltage, 291 W default limit", which matches the test conditions. The plotted data is
  unchanged. `charts/data/<chart>.csv` holds the numbers each chart plots.
- `data/requests.csv`: one row per request, 2,086 rows; no prompts or answers. Units:
  - `*_tokens`, `t_cache_n`, `t_prompt_n`, `t_predicted_n`, `t_draft_n`, `t_draft_n_accepted`: tokens.
  - `t_*_ms`: milliseconds; `t_*_per_second`: tokens/s. These are the server's own `timings`.
  - `ttfb_s`, `ttft_s`, `ttft_content_s`, `wall_s`: seconds, measured by the client.
  - `e2e_tok_s`: completion tokens / wall time.
  - `stream_gap_*_ms`: gaps between streamed chunks.
  - `tel_*`: telemetry over the request window. Memory is in decimal GB (10^9 bytes, as recorded; the tables above use
    GiB), power in W, `tel_gpu_energy_j` in joules, temperatures in °C, clocks in MHz, busy in %. `tel_nvme_read_gb_delta`
    and `tel_swap_in_mb_delta` are increases during the request.
  - `iso`: UTC time.
- `data/extra/`: per-test results.
  - `edge_case.csv`: 51 edge and failure cases (expected, observed, verdict).
  - `determinism.csv`, `diag_determinism.csv`: greedy repeatability (P11, P16-B).
  - `diag_batch_mtp.csv`: parallel 2 with `--batch-mtp` (P16-D).
  - `diag_rss.csv`: host-RAM growth (P16-A).
  - `diag_spill.csv`: SSD conversation tier (P16-C).
  - `engine_restart_ram.csv`, `soak_engine_restart.csv`: the harness's restarts when free RAM was low.
  - `needle_multi.csv`, `math_score.csv`, `tool_check.csv`, `stream_equality.csv`.
- `configs/`: the 76 engine configurations exactly as they were started (baseline, every matrix variant, every
  diagnostic). Install paths are replaced by `<strata>`, `<models>`, `<strata-src>` and `<run>`.
