# Community benchmark on RTX 5070 Ti 16 GB (NemoChonk Nano IQ2_S)

Measured January 1, 2027 by scryingorb, on my Lenovo Legion. Three isolated native engine launches (one AI-assisted initial measurement and two I personally launched), each with three completed synthetic token-ID jobs. This is a non-standard community observation, not standard-v1 or a leaderboard result.

## Hardware and software

- NVIDIA GeForce RTX 5070 Ti, 16 GB GDDR7 (16,303 MiB reported), AMD Ryzen 7 9800X3D, 32 GB DDR5, NVMe SSD, Windows 11.
- NVIDIA driver 610.60, native CUDA 13.0 release build (driver reports CUDA 13.3).
- Strata v0.2.48, official native engine 0.1.100, build `41dcd0ad71a0+cuda13.0-win-x86_64`. Engine SHA-256 `947a6aa654722b2d00d6ccd9fea96449998d27dc7ba8bcb26ea32eced7799f26`.
- Both owner runs recorded a 300 W GPU power limit before launch; the earlier assisted run did not separately capture the limit. No game or active local AI request during preflight; ordinary Windows background processes remained. PCIe link width/generation not captured; engine measured pinned host-to-device bandwidth of 28.2, 28.5 and 28.2 GB/s respectively.

## Model and configuration

- [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137), `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf`, 34,051,706,464 bytes, SHA-256 `b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d`. Unmodified published quantized pack, native engine recognizes GSQ-RCO; base checkpoint revision not independently established.
- 131,072 configured context, q8_0 elastic KV, one GPU, 14 GiB VRAM budget and 3 GiB pinned host RAM budget, no pageable host cache. No vision, MTP, lookahead, prediction, or conversation cache. Temperature 0, generation seed 42. Engine's automatic expert routing profile; no new calibration or projection.
- Actual engine reports 4,266 seeded hot expert slots plus 128 scratch slots, 8.31 GiB VRAM expert pool, 3.00 GiB pinned and 0.00 GiB pageable RAM. Speculative decoding disabled.

```text
NCX_PAGEABLE_RAM_GIB=0
NCX_RAM_KEEP_GIB=8
strata-nemochonk --serve --model NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf --ctx 131072 --gpus 1 --vram-gib 14 --ram-gib 3 --kv q8_0 --kv-resident 0 --kv-grow --spec 0 --no-mtp --no-look --no-pred --conversation-cache-mib 0
```

## Method

Direct engine stdin, not the standard protocol. Send each `request` in [jobs.jsonl](jobs.jsonl) as one line, in file order, after `READY 131072`. Three prompts generated using a new Python `random.Random(seed)` per prompt: `[1] + [rng.randrange(1000,10000) for _ in range(n-1)]`. All request lines include the actual IDs; generation cap 128, temperature 0, seed 42. Capture each `T` emitted ID and `DONE` timing record, then send `QUIT`. Each launch starts the model fresh. Distinct synthetic prompts; no intended prefix reuse beyond the common first token, conversation cache disabled. No separate measurement of reused tokens. No warm-up before the three jobs. Expert cache initialized at load, may be warmed by earlier jobs; load excluded from the table. Engine prompt/decode milliseconds converted to tok/s using actual counts, not total elapsed time. No HTTP TTFT or total per-request latency measured. The two owner launches were performed manually and measured at 300 W power limit.

## Results

| Prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT |
|---:|---|---:|---:|---:|---:|---|
| 256 | not measured | 128 | 3 | 53.23 (53.12-53.79) | 12.55 (12.43-16.04) | not measured |
| 1024 | not measured | 128 | 3 | 188.79 (187.95-199.56) | 30.29 (17.46-48.36) | not measured |
| 4096 | not measured | 128 | 3 | 581.69 (390.23-583.31) | 39.94 (39.85-53.31) | not measured |

Individual per-job numbers (prompt/decode tok/s; run 1 AI-assisted, runs 2 and 3 owner):

| Prompt | Run 1 | Run 2 (owner) | Run 3 (owner) |
|---:|---:|---:|---:|
| 256 | 53.118 / 16.038 | 53.226 / 12.547 | 53.794 / 12.429 |
| 1024 | 199.558 / 48.355 | 187.949 / 30.287 | 188.792 / 17.462 |
| 4096 | 583.311 / 53.307 | 581.689 / 39.848 | 390.225 / 39.937 |

See [results.json](results.json) for all nine raw engine DONE lines, token IDs, telemetry summaries, launch settings and selected engine log evidence. All three successful launches exited 0. Run 1 load 11.3 s, sampled peak VRAM 14,490 MiB, min available system RAM 7.28 GiB, GPU 41 C. First owner run load 19.4 s, peak VRAM 14,622 MiB, min available RAM 6.71 GiB, GPU 40 C. Second owner run load 11.5 s, peak VRAM 14,629 MiB, min available RAM 7.52 GiB, GPU 41 C. An earlier attempt at a 10 GiB pinned host RAM budget was stopped by an external RAM safety guard at 1.51 GiB available RAM (peak 14,440 MiB VRAM and 34 C); zero jobs completed, no engine-crash claim. Two owner attempts between successful launches stopped in preflight because the existing service had not met the 10-minute idle requirement; neither started the engine nor generated tokens. All successful launches restored the pre-existing service; the first owner run independently confirmed 256K Glimmer ready afterward.

## Correctness and limitations

All three prompts generated exactly 128 IDs in each successful launch; output token sequences were identical across the three launches. This is basic determinism on these synthetic inputs only. In each launch, the last 126 of 128 output IDs at 1,024 prompt tokens and the last 125 at 4,096 alternate between IDs 1032 and 1048. The 256-token case does not exhibit that alternating suffix. The longer cases are useful as repeatability checks, but their decode rates should not be compared directly with ordinary text generation. The original timings and emitted IDs are retained unchanged. The owner-run decode rates varied materially despite identical output and nominal settings; cause was not isolated, and no improvement claim is made. Actual maximum prompt length 4,096, configured limit 131,072; no full-context recall, chat template, tool use, vision, MTP, task quality or standard-v1 test. Three successful launches per prompt (two personally launched); no matched baseline or energy measurement. No engine code or model weights changed. Assistance disclosed: an AI assistant prepared and performed the first isolated measurement and helped assemble the report; I personally launched the second and third runs and reviewed the results.
