# Community benchmark on RX 9060 XT (gfx1200): a hipBLASLt 100500 tuning table for ROCm 10.2

Measured on 2026-12-06 and 2026-12-07 by Cyb3rb1ade. Prompt reading with and without a gfx1200 tuning table on the unmodified
`main` (209be8e61), one card, one model. Decode was not the subject and did not change.

## Why

With the system ROCm 10.2 (hipBLASLt library 1.5.0, reported as version 100500) the shipped `gfx1200-hipblaslt-100202.txt` is refused:
`prefill gemm: hipBLASLt version mismatch: file=100202 runtime=100500; using hipBLASEx`. There is no `gfx1200-hipblaslt-100500.txt`.
The only 100500 table for RDNA4, `gfx1201-hipblaslt-100500.txt`, is accepted by the architecture gate (gfx1200 and gfx1201 count as
siblings) but does not help this card (see Results). A gfx1200 card on ROCm 10.2 therefore reads prompts at the plain hipBLAS speed
unless the table is recalibrated.

## Hardware and software

- GPU: Radeon RX 9060 XT 16 GB (gfx1200). CPU: Ryzen 5 8600G. RAM: 62 GiB. Storage: SSD (model not recorded). PCIe link and power
  limit: not recorded (defaults).
- OS: CachyOS (Arch based), Linux 7.3.7-2-cachyos. ROCm 10.2 from the distribution packages: `hip-runtime-amd 10.2-1`,
  `hipblaslt 10.2-2`, `hipblas 10.2-1.1`, `rocblas 10.2-2`. The tuner reports `device_arch=gfx1200 hipblaslt_version=100500
  hipblaslt_header_version=1.5.0 hip_runtime_version=71700000`.
- Strata `209be8e61` ("Merge Control 0.1.75.2 and the 0.1.75.1 engine update into main"), engine 0.1.75.2, built from source:
  `cmake -S engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1200`
  (targets `strata`, `tune_hipblaslt`, `hip_prefill_hipblaslt_gemm`). No source change.
- Background: the production Strata service of the same machine was stopped for every block, so no other Strata process used the GPU. Other desktop load: not measured.

## Model and configuration

- Qwen3.8-Flash-Next Uncensored, IQ3_M, two GGUF parts (`...-00001-of-00002.gguf`), converted to a pack for the engine. Repository and
  revision: not recorded. Expert profile: the one shipped in `data/`. No vision encoder.
- Context 131,072; `--kv int8`; `--expert-cache auto`; `--prefill auto` (chunks of 8,192 tokens); MTP draft with `--spec 4`;
  conversation SSD tier off; sampling temperature 0, at most 128 new tokens. No calibration, no experimental speed projection.
- Environment of every block, taken over from the machine's normal service: `STRATA_VERIFY_TRACE=1`, `STRATA_ROUTE_TAIL_SKIP=0`,
  `STRATA_HIPBLASLT_VERBOSE=1`. The only difference between blocks is `STRATA_HIPBLASLT_TUNING`. Full arguments:
  [launch-config.json](launch-config.json).

## Method

- A fresh engine per block. Two warm-up requests (13 tokens, then 3,712 tokens), not recorded. Then 3 prompts of about 4.2K tokens,
  3 of about 19.8K tokens and 1 of about 71.9K tokens, 128 tokens at most. The prompts are synthetic log lines made by
  [bench.py](bench.py) (seed = number of lines x 10 + repetition), the same in every block. `cache_n` is 0 in every recorded request.
- Prompt tok/s is the server's `timings.prompt_per_second`. It includes a fixed cost of about 0.3 s per request, so it is about 6 %
  below the engine's own "read in ... ms" figure at 4.2K tokens, about 1 % at 19.8K and about 0.5 % at 71.9K; both are in
  [engine-log-excerpts.txt](engine-log-excerpts.txt). Ratios between tables use the server figure throughout.
- Rule fixed before looking at the numbers: a request during which the engine logged "the graphics driver paused the GPU" is left out
  of the medians. It stays in [runs.jsonl](runs.jsonl), flagged `in_medians: false`. The `gpu_pause_ms` field of the first script
  version was unreliable (the engine writes that line after the response) and was removed; the pauses come from the engine logs.
- Order of the blocks ([run-order.txt](run-order.txt)): 67 rows, none, none, 67 rows (`U1`-`U4`, 2026-12-06); then 79 rows, gfx1201
  table (`V1`, `V2`, 2026-12-07); after `V2` failed, 79 rows and 67 rows (`V3`, `V4`) and, in a third run, 79 rows twice (`V5`, `V6`). Not measured: time to first token, memory.

## Results

Prompt tok/s, median and range over the requests used. "No table" means `STRATA_HIPBLASLT_TUNING` unset.

| Table | Prompt | Requests used (of recorded) | Prompt tok/s median | Range |
| --- | --- | ---: | ---: | --- |
| **67 rows (this PR)** | ~4.2K | 9 of 9 | 807 | 785-813 |
| **67 rows (this PR)** | ~19.8K | 9 of 9 | 806 | 787-822 |
| **67 rows (this PR)** | ~71.9K | 3 of 3 | 941 | 940-941 |
| no table | ~4.2K | 6 of 6 | 393 | 390-397 |
| no table | ~19.8K | 6 of 6 | 421 | 409-429 |
| no table | ~71.9K | 2 of 2 | 435 | 435-435 |
| shipped `gfx1201-hipblaslt-100500.txt` (32 rows) | ~4.2K | 2 of 3 | 392 | 391-393 |
| shipped `gfx1201-hipblaslt-100500.txt` (32 rows) | ~19.8K | 3 of 3 | 420 | 401-429 |
| shipped `gfx1201-hipblaslt-100500.txt` (32 rows) | ~71.9K | 0 (stalled, see below) | not completed | |
| 79 rows (not part of this PR) | ~4.2K | 11 of 12 | 823 | 687-836 |
| 79 rows (not part of this PR) | ~19.8K | 12 of 12 | 858 | 825-899 |
| 79 rows (not part of this PR) | ~71.9K | 4 of 4 | 1047 | 1031-1048 |

- **67 rows against no table: 2.05x at 4.2K, 1.91x at 19.8K, 2.16x at 71.9K.** The three 67-row blocks agree with each other
  (`U1`, `U4`, `V4`), as do the two no-table blocks (`U2`, `U3`).
- **The shipped gfx1201 table gives no speed-up on this card.** Its prompt speed equals "no table". The engine prints `tuning enabled
  (32 rows, gfx1200, version 100500)`, but the verbose log of that block has 224 lines of the form `Lt fallback; solution 110420 rejects
  actual T=3707 N=320 K=10240 ldy=320 beta=0` (all in [gfx1201-table-rejects.txt](gfx1201-table-rejects.txt)): the solution the table
  names for a shape is rejected for the actual prompt size and that launch runs on hipBLASEx. I did not look into why the gfx1201
  solution ids are rejected on gfx1200, and the final summary line of that block is missing (the block ended in the stall below).
- Decode speed: median 40.6 tok/s with 67 rows (21 requests), 41.0 without a table (14), 41.7 with 79 rows (27), 42.3 with the
  gfx1201 table (5). It moves with the generated text (draft acceptance); there is no effect of the table.
- Requests left out of the medians (driver pause logged during the request): `V1` 4,175 tokens (143.6 tok/s, 24.0 s pause) and `V2`
  4,161 tokens (123.6 tok/s, 23.2 s pause). Pauses on the second warm-up request (1.6 s to 28 s) happened in several blocks and touch
  no recorded request.
- **Failure:** in `V2` (gfx1201 table) the 71.9K request ended with HTTP 503 after the engine's own stall report (`stage "reading the
  prompt (batched): layer 12 of the prompt chunk from token 55958" for 60 s; 0 layers served since the last finished step`). It happened once and I could not reproduce it: the same
  request ran in all other blocks, including `U2`/`U3` without a table. I cannot say that the table or the missing rows had
  anything to do with it. My script stopped after that block, so `V3` and `V4` were run afterwards in a second run of the same setup.
- Fallbacks: with the 67 rows the summary reads `launches=12662 fallbacks=4752 unique_fallback_shapes=48`, identical in all three
  blocks. They are four small bf16 shapes (N=1 K=2560, N=4 K=10240, N=128 K=2560, N=512 K=2560) that have no row in the shipped
  100202 table either, so they run on hipBLASEx as before.

## Correctness and limitations

- Tuner gate ([tune-summary.csv](tune-summary.csv), `tune-command.txt`): all 1,072 candidates were checked (finite, padding
  writes, relative L2, max abs); each of the 67 chosen rows is within the tolerances, worst relative L2 1.50e-05 (tolerance 1e-4),
  worst max abs 4.38e-03 (tolerance 1e-2), no padding writes. In the tuner's own micro-benchmark every chosen solution is faster than
  `hipblasGemmEx` for its shape (minimum 1.48x, median 12x; per GEMM, not per prompt).
- `hip_prefill_hipblaslt_gemm` with the table and `STRATA_HIPBLASLT_VERBOSE=1` ([smoke-test.log](smoke-test.log)): 4 of 4 cases
  PASS, relative L2 2e-07 to 2.6e-06 against hipBLASEx. It covers 2 of the 67 rows and does not verify solution ids (its own output
  says so).
- Answer text: the three 67-row blocks give identical text for all 7 prompts, the two no-table blocks too. Between 67 rows and no
  table, 4 of 7 answers differ after some tokens and 3 are identical, as expected for different GEMM kernels under greedy decoding.
  The answers were not rated for quality.
- **One card, one machine, one model, one library build.** The table was calibrated against the ROCm 10.2 packages of this
  distribution, not against the `gfx120X-all` nightly the shipped `gfx1201-hipblaslt-100500.txt` came from. Solution ids are scoped to
  the exact library, so the table needs a recalibration for another 1.5.0 build; the engine can only check the version number. It has
  not been tried with the Windows ROCm 10.2.0a nightly the `rx9070` package bundles.
- A 79-row variant (the 67 rows plus 12 for the four shapes above, so `fallbacks=0`) read prompts faster on this machine (19.8K: 858
  against 806, 71.9K: 1047 against 941, 4.2K: 823 against 807). It is **not** proposed here, because two things in four 79-row blocks
  (`V1`, `V3`, `V5`, `V6`) are not explained: (1) the 4,160-token request was slow in three of the four (687, 703 and 714 tok/s
  against 828 in `V5`), while it ran at 803-808 in all three 67-row blocks. In `V3`, `V5` and `V6` the GPU expert hits, the file reads
  and the answer text of that request are identical, so the same work took up to 0.9 s longer; no driver pause was logged for that
  request. (2) `V3`, `V5` and `V6` give identical answer text for all 7 prompts, `V1` differs from them for 2 of 7 (and its GPU expert hits
  differ from the first measured request on); `V1` is the block with a 23.7 s pause on the warm-up request and a 24 s pause in a
  measured request, but `U3` (27.6 s pause on the warm-up request) was identical to `U2`, so I cannot say the pause is the cause. The 67 rows are the
  same cases as the table that is already shipped for 100202.
