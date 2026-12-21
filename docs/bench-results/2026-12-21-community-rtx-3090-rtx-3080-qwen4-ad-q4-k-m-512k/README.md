# Community benchmark on RTX 3090 24 GB + RTX 3080 20 GB

Measured on 2026-12-21 by `@cncning`. Qwen4-35B-A3B Uncensored-AD Q4_K_M at a 512K context on
two Ampere cards in one X10DRG-Q box: `standard-v1` on each card alone, and `parallel-mixed-v1`
serving through one instance and through two instances behind a least-inflight router. Main
limitation: this is a two-shard GGUF whose trunk shard is not byte-verified against the Hub, the
standard runs are not cold-model, and the 4k/16k performance requests hit the 512-token output cap
while still thinking.

Related issue: Niko1221/Strata#10567.

## Hardware and software

- GPU 1 (main): NVIDIA RTX 3090 24 GB, GA102, PCIe 3.0 x16, 350 W limit, VBIOS 94.02.42.00.b4;
  GPU 0 (second): NVIDIA RTX 3080 20 GB, GA102, PCIe 3.0 x16, 320 W limit.
- CPU: 2x Xeon E5-2673 v4 (20C/40T each, 40C/80T total), 2 NUMA nodes; RAM 125.7 GiB
  DDR4-2133 (8x 16 GB, 1 DPC, four channels per socket).
- Storage: Predator SSD GM6 512 GB NVMe (system and model files), WDC WD40EZRZ 4 TB HDD at `/data`.
- OS: Ubuntu 24.04.2 LTS, kernel 7.0.0-44-generic; driver 580.196.11, CUDA runtime 13.0.
- Strata commit `727df1e9a0167e2ef84816f7f5ddc4d66e0dac92` (the `COMMIT` file of control 0.1.85),
  control 0.1.85, engine `strata-q4-lite` 0.1.77 (`.../shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda12`),
  release components. 0.1.84-cuda13 is installed on the box but these profiles pin 0.1.77.
- Background load: during each standard run the measured card was the only one working; the other
  card sat at 0 % utilisation. No GPU lock/unlock patch, no power-limit change, no overclock.
- Ambient/inlet temperature was not logged; the temperature figures are absolute card readings.

## Model and configuration

- `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` @ `dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd`
  (HEAD in effect when the files were fetched on 2026-12-12; the Q4_K_M shards have not changed
  upstream since 2026-12-08). Architecture `qwen4exp`, 41 blocks, 256 experts per block top-8,
  35B total / ~3B active, Q4_K_M.
- Files: PLE shard `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf` 14,080,315,584 B
  sha256 `4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651`;
  trunk shard (originally `...-00001-of-00002.gguf`) 24,496,398,624 B sha256
  `783b5d4598a9ee4f171f9a5d72396ec992c4f76d076c804d22f149a438d9aace`;
  DFlash2 pack `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` sha256 `5998c27230a72841...`;
  MTP vocab `draft_vocab.bin` sha256 `b1e1d3a7a9e4bf86...`; expert profile
  `expert-profile-40x256.bin` sha256 `2d2b771dcf90d3a9...`. Full list in `hashes.txt`.
- Hub hash check: the PLE shard matches the Hub LFS sha256 exactly; the trunk shard has the Hub's
  byte size and its first 4 KiB are byte-identical to the Hub blob, but its full-file sha256
  differs from the Hub LFS oid `0348b2cef11d8364a3c24da4ff85bcedda56e1d2bf32a8c6920f3045b107eb82`.
  The copy came through a third-party downloader rather than `huggingface_hub`, so it is not
  byte-verified. `hashes.txt` records both hashes and the open question.
- No vision encoder (no mmproj in this build).
- Custom native pack built with `tools/iq_pack.py` from `trunk40.gguf` (`dense.bin` 776,098,304 B,
  901 tensors); not shipped here.
- MTP head extracted from the trunk shard's own `blk.40` with `tools/qwen4_mtp_rt.py` (experts
  855,638,016 B native Q8_0/Q8_0, dense 67,713,024 B in 26 tensors, 106,299-token vocab).
  Re-running the extractor on the same shard reproduces both files byte-identically (sha256
  `1a5c664e...` and `e2a8a5de...`), so the drafter is the uncensored trunk's own next-token block.
- Context 524,288 (`--max-context 524288 --kv-resident 262144 --rope-scaling yarn --rope-scale 2`;
  the model was trained at 262,144), `--kv int8`, `--prefill 4096`, `--expert-cache auto`,
  `--vram-reserve-mib 512`.
- Drafting: `--mtp <mtp-rt-blk40> --draft auto --draft-model <dflash2.pack> --draft-tap block-input
  --spec 6 --draft-conf 0.35 --draft-rule learn --draft-mtp-spec 4`.
- Sampling for the standard suite is the protocol's own (temperature 1.0, top_p 0.95, top_k 20,
  thinking on, reasoning effort xhigh); no per-run overrides.
- CPU pools are partitioned so the two engines do not fight over cores (default they do, see
  the issue): 3090 `--pool-cores 1-10,20-29` (20 workers, host thread on 0),
  3080 `--pool-cores 11-19,30-38 --host-core last` (18 workers, host on 39).

```text
# one card at a time for the standard suite; both services stopped so the card is free
strata profile create q4-ad-3090 --from-config ~/.local/state/strata/launch/q4-ad-1gpu3090.json
strata bench run --profile q4-ad-3090 --track custom --suite standard-v1 \
  --model-revision dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd --quantization Q4_K_M \
  --track-notes "512K, kv int8 resident 262144, MTP+DFlash2, prefill 4096"

# serving
strata bench run --url http://127.0.0.1:8094 --suite parallel-mixed-v1 --concurrency 4 --repeat 3 \
  --condition single-3090-512k
strata bench run --url http://127.0.0.1:8095 --suite parallel-mixed-v1 --concurrency 4 --repeat 3 \
  --condition dual-router-512k
strata bench run --url http://127.0.0.1:8095 --suite parallel-mixed-v1 --concurrency 8 --repeat 3 \
  --condition dual-router-512k

# instances
strata serve --profile ~/.local/state/strata/launch/q4-ad-1gpu3090.json --host 0.0.0.0 --port 8094
strata serve --profile ~/.local/state/strata/launch/q4-ad-1gpu0-3080.json --host 0.0.0.0 --port 8098
python3 ~/.local/bin/ad-router.py      # 0.0.0.0:8095, least in-flight, ties to the 3090
```

## Method

- `strata bench run --suite standard-v1` (21 requests: warm-up, 3 cases x 3 repetitions, 12 sanity
  checks), thinking on, protocol sampling, one card per run, both service instances stopped so the
  card was idle. Model load was 1 min 2 s (3090) and 1 min 13 s (3080).
- Repetitions: 3 per case. Warm-up request excluded from the medians (it is in `results.json`).
- Output cap: 512 tokens for the performance cases; reasoning tokens count toward the cap, so all
  nine performance requests finished with `finish_reason=length` and are time-to-cap, not
  time-to-answer. `short` is a 48-token prompt, so its prompt rate is TTFT-dominated and not
  reported.
- Prompt reuse: 0 tokens reused on every performance request (`cached_tokens` 0, `read_tokens`
  equals `input_tokens`); the only reuse is the shared template prefix.
- Expert cache: warm and evolving between requests, not cold-model. Both cards run
  `--expert-cache auto`, so the slot count differs (7,685 on the 3090, 5,453 on the 3080 at 512K).
- Timing boundaries: `prompt tok/s` and `decode tok/s` are the engine's own `timings`
  (`prompt_n / prompt_ms`, `predicted_n / predicted_ms`) from the final stream chunk; TTFT and
  total are the client's monotonic clock from dispatch. Token counts come from `usage`.
- Power and temperature: `nvidia-smi --query-gpu=timestamp,index,power.draw,temperature.gpu,`
  `utilization.gpu,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500`, cut to each run's
  wall-clock window; "busy" = `utilization.gpu >= 50`. Raw samples in `runs/power/`.
- Serving: `parallel-mixed-v1`, 3 repeats per block, aggregate = generated tokens / wall clock of
  the block (counts both cards), p95 latency and p95 TTFT over the block's requests.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| RTX 3090, short (512K cfg) | 48 | 0 | 512 | 3 | not reported (TTFT-dominated) | 218.8 (206.4-275.1) | 0.38 (0.21-0.41) |
| RTX 3090, 4k | 4,064 | 0 | 512 | 3 | 3,480.3 (3,402.5-3,515.6) | 215.8 (202.2-228.4) | 1.23 (1.19-1.23) |
| RTX 3090, 16k | 16,358 | 0 | 512 | 3 | 3,867.0 (3,856.6-3,906.4) | 204.6 (199.3-214.0) | 4.27 (4.23-4.29) |
| RTX 3080, short (512K cfg) | 48 | 0 | 512 | 3 | not reported (TTFT-dominated) | 187.3 (173.3-228.2) | 0.49 (0.23-0.59) |
| RTX 3080, 4k | 4,064 | 0 | 512 | 3 | 2,607.8 (2,588.4-2,644.5) | 200.4 (172.9-208.5) | 1.59 (1.57-1.60) |
| RTX 3080, 16k | 16,358 | 0 | 512 | 3 | 2,842.2 (2,832.9-2,844.6) | 204.6 (196.9-208.3) | 5.82 (5.80-5.83) |

Total time to the 512-token cap: 3090 2.5 / 3.6 / 6.8 s (short / 4k / 16k), 3080 3.2 / 4.1 / 8.3 s.
Per-run data: `runs/standard-3090/results.json`, `runs/standard-3080/results.json`, with
`outputs.jsonl`, `config.json`, `engine.log` and the chat template next to each.

Power and temperature (busy window mean / peak):

| | RTX 3090 | RTX 3080 |
| --- | --- | --- |
| power | 284.0 W / 320.6 W (81 % of the 350 W limit) | 254.3 W / 317.6 W (79 % of 320 W) |
| temperature | 48.8 / 59 °C | 54.7 / 66 °C |
| SM clock (busy mean) | 1,800 MHz | 1,899 MHz |
| VRAM peak | 23,575 MiB | 19,507 MiB |
| decode per watt (16k) | 0.72 tok/s per W | 0.80 tok/s per W |

Chart `power-temp.png`; numbers `runs/power/power-summary.json`.

Serving (`parallel-mixed-v1`, aggregate over both cards when the router is in front):

| Setup | Single-request decode tok/s | Mixed aggregate tok/s | p95 latency | p95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| one 3090, c=4 | 199.7 | 188.6 (174.6-208.5) | 1.35 s | 1.03 s |
| two instances + router, c=4 | 192.9 | 280.1 (147.3-324.5) | 0.92 s | 0.65 s |
| two instances + router, c=8 | 186.1 | 298.0 (280.1-346.8) | 1.71 s | 1.30 s |

Every block value is recomputable from the shipped results: `runs/serving-blocks.csv` lists one row
per mixed block (output tokens, wall seconds, aggregate, p95 latency and TTFT), and
`runs/serving-summary.json` holds the medians quoted above.

At c=4 the second card is worth +48 % aggregate throughput and -32 % p95 latency; a single request
is never split across cards, so at concurrency 1 both setups equal the 3090 alone.

## Correctness and limitations

- Sanity checks: 9/12 on the 3090 (instruction 2/4, retrieval 3/4, tool calls 4/4) and 6/12 on the
  3080 (instruction 1/4, retrieval 1/4, tool calls 4/4). Every failure is one of two shapes: a
  "reply with one strict JSON value" answer arrives inside a fence or as prose (I1, I2, I3, R4), or
  a retrieval answer's text differs from the expected string (R1, R3). These items are **not stable
  at temperature 1.0**: the same 3090 config scored 8/12 in an earlier run and 9/12 here, the 3080
  8/12 and 6/12 across two runs. Tool-call checks passed on both cards in both runs. Treat the score
  as a range.
- Not cold-model: expert caches stay warm and evolve between requests; no run starts from an empty
  cache, so the numbers are steady-state, not first-request.
- All performance requests are truncated at the 512-token cap (reasoning included), so the totals
  are time-to-cap.
- The trunk shard is not byte-verified against the Hub (see Model). Numbers are self-consistent for
  this copy, but "the released Q4_K_M" is not proven.
- Ambient temperature not logged; no thermal-soak study; PCIe Gen3 x16 on both cards.
- Untested: vision (no mmproj), the 3080 as an expert helper for this model (measured as a net loss
  elsewhere: 171.5-179.9 tok/s vs 193.1 on the 3090 alone), `--batch 2` (no aggregate gain, single
  stream drops 233.7 -> 181.9 tok/s), and semantic drift of the uncensored trunk under the
  extracted MTP head over long generations.
