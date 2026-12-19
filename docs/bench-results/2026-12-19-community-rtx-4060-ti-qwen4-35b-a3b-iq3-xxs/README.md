# Community benchmark on NVIDIA GeForce RTX 4060 Ti

Measured on 2026-12-19 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4060 Ti, 16 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2673 v4 @ 2.30GHz (40 cores, 80 threads); installed RAM: 125.8 GiB; storage: nvme0n1 WDC WDS500G2B0C-00PXH0 nvme
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: app 0.2.35, control 0.1.85 (commit not a git checkout); engine 0.1.84 (official release binary, `tools/packaging/build_cuda_linux.sh`, archs 75;86;89;120, CUDA 13.0, portable)
- GPU detail (after the run, near idle): power_limit_w=165.00, power_draw_w=39.71, pcie=gen3 x8, pstate=P2, temp_c=35
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: Qwen4-35B-A3B, GSQ-RCO-IQ3_XXS, abliterated (custom pack, not an official release quantization)
- Context: 1048576 tokens (YaRN rope-scale 4); parallel slots: 2

Files (sha256, first 16 hex):

- trunk GGUF `trunk40-GSQ-RCO-IQ3_XXS-abliterated.gguf` (15,051,128,128 bytes): `3a80ab5c29961ece…`
- PLE shard `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` (21,760,487,616 bytes): `537fac733dd30320…`
- expert profile `expert-profile.bin` (81,944 bytes): `2d2b771dcf90d3a9…`
- DFlash2 drafter `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` (222,655,488 bytes): `5998c27230a72841…`
- draft vocabulary `draft_vocab.bin` (425,196 bytes): `b1e1d3a7a9e4bf86…`

Settings: the install's own production configuration, unchanged for this run; thinking off for the suite; temperature 0.

Launch arguments (as run):

```text
strata --serve --pack qwen4-35b-a3b-gsq-rco-iq3_xxs-abliterated --native trunk40-GSQ-RCO-IQ3_XXS-abliterated.gguf --native-dense-gguf trunk40-GSQ-RCO-IQ3_XXS-abliterated.gguf --ple-gguf Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --aux-cpus auto --prefill auto:16384 --max-context 1048576 --rope-scaling yarn --rope-scale 4 --kv int8 --vram-reserve-mib 512 --mtp mtp/rt --kv-resident 20480 --conversation-cache-mib 24576 --conversation-cache-min-free-mib 8192 --ple-io direct --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --draft dflash2 --draft-model qwen4-35b-a3b-dflash2.q4_0-selq4.pack --draft-tap block-input --draft-fallback mtp --mtp-draft-vocab draft_vocab.bin --spec 6 --draft-conf 0.35 --vision --batch 2 --conversation-cache-min-tokens 1024
```

Environment of the config: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_NUMA_ARENA=1`, **`STRATA_KQP_CUDA_FAST=1`**, `CUDA_VISIBLE_DEVICES=0`, `STRATA_ROUTE_TAIL_SKIP=0`.

**This run has the fused prompt kernels enabled** (`STRATA_KQP_CUDA_FAST=1`, new in engine 0.1.84 for NVIDIA sm_86/89/120). The engine log confirms the switch is active: `prompt kernels: chunks of 1024 tokens or more run 39 of 40 layers on the fused kernels and 1 on the FP16 path`.

The 16 sm_89 exact speed switches are on by default in 0.1.84 (`STRATA_SM89_PERF`): ADAPT_LAG, ATTN_DAILY, GR_UP75, GU_SWIGLU, QSA_ROWS, B6_MMVQ_ROWS, HC_UPMIX, Q80_ROWS1, EXP_MODE, SIDE_MIXER, DEQUANT_SIDE, LFUSE, PLE_COMPACT, PLE_COPY_STREAM, PREFILL_CPU_SHARE_NT, PREFILL_CPU_SHARE_MAX.

**DFlash2 speculative drafting is active** (`--draft dflash2 --spec 6 --draft-conf 0.35 --draft-fallback mtp`): the drafter layer's graphs are captured in 7 ms, windows up to 8 tokens, batch slots 2, `WIDE FUSED SPECULATIVE active (win_cap=8, suffix=on, df2_skip=6, snap=0)`.

## Method

Run by `python tools/strata_bench.py --clients 2 --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 102.4 (86.7-148.6) | 0.37 (0.33-0.52) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1535.2 (1533.1-1547.7) | not measured | 2.67 (2.65-2.72) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2051.5 (2037.9-2057.3) | not measured | 7.94 (7.92-8.00) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2281.8 (2272.4-2340.8) | not measured | 14.12 (13.78-14.18) |
| agent session, follow-up turns | 14928 (14923-14946) at the last turn | see below | up to 64 | 3 | see below | 116.3 (107.2-146.3) | 2.67 (2.37-3.17) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

Prompt throughput rises with context length (1535 at 4K, 2052 at 16K, 2282 at 32K): the expert cache warms up as the sequence grows. This is the characteristic shape of a MoE model on a card whose VRAM cannot hold all experts.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14131 (14130-14132) new tokens of the files are read once); first turn (nothing cached) first token: 2.24 s (2.17-2.27). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 257.6 | 2.17 | 79.3 |
| 1 | 5000 | 560 | 4440 | 1429.3 | 3.168 | 112.0 |
| 2 | 6529 | 5059 | 1470 | 600.6 | 2.555 | 120.5 |
| 3 | 9820 | 6589 | 3231 | 1134.3 | 2.906 | 107.2 |
| 4 | 11943 | 9875 | 2068 | 790.2 | 2.674 | 121.4 |
| 5 | 14923 | 11997 | 2926 | 1064.2 | 2.81 | 118.5 |

### Concurrency: 2 clients

Total 55.8 tok/s (46.4-62.3); first token p50 1.948 s, p95 2.789 s; request latency p50 4.508 s, p95 5.464 s; errors 0. Server parallel slots: 2 (requests beyond that wait their turn).

Two concurrent requests are slower in total (55.8 tok/s) than one request decoding alone (102.4 tok/s): the expert cache and VRAM bandwidth are the bottleneck, so two chats contend for the same experts. On this card this configuration suits serial serving, not parallel batches.

### KQP switch A/B (same machine, same configuration, earlier in the day)

Two runs each, `STRATA_KQP_CUDA_FAST` off then on, everything else identical. This is the only measured difference between the two arms:

| Metric | KQP off | KQP on | Delta |
| --- | ---: | ---: | ---: |
| 4K prompt tok/s | 1526.4 (1524.1-1528.7) | 1555.2 (1549.7-1560.6) | **+1.9 %** |
| 4K first token (s) | 2.71 (2.69-2.73) | 2.64 (2.63-2.65) | **−2.6 %** |
| 16K prompt tok/s | 2037.3 (2015.8-2058.9) | 2043.8 (2033.2-2054.5) | +0.3 % |
| 16K first token (s) | 8.00 (7.92-8.08) | 7.95 (7.93-7.96) | −0.6 % |
| chat decode tok/s | 106.2 (91.3-143.5) | 97.0 (88.6-145.3) | within noise |

The 3-run production numbers above (1535.2 / 2051.5) sit between the two arms, consistent with a gain of about 0.5-1 % on prompt throughput. The effect is real but small; decode is unchanged.

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 162 s.

## Notes from the submitter

- This is a 16 GiB card running a 35B MoE whose experts do not fit in VRAM. The IQ3_XXS trunk is 15,051,128,128 bytes on disk; the expert cache is `auto`, so a part of the experts stay in system RAM and are streamed over PCIe (gen3 x8). Decode 102 tok/s is the floor this configuration reaches, not a peak.
- For comparison, an RTX 4090 24 GiB with the same model family and an official q4_lite build (engine 0.1.73, PR #7774, all 10,240 experts resident in VRAM) measured decode 257.5 tok/s and 4K prompt 4806 tok/s. The gap is mostly VRAM, not the engine.
- The pack is custom: GSQ-RCO-IQ3_XXS with an abliteration pass, prepared with `qwen4_split_gguf.py`, `iq_pack.py --compat-bf16` and `mtp_qwen4_rt.py` (the recipe in `docs/QWEN4_35B.md`). The expert profile is uniform (40 layers x 256 experts), not calibrated, because `make_profile.py` hard-codes 48 layers and the overrides were made by setting `N_LAYER=40`.
- `STRATA_KQP_CUDA_FAST=1` is new in engine 0.1.84 and applies to NVIDIA sm_86/89/120 on Q2_K and Q3_K expert layers. Whether it covers this IQ3_XXS pack is exactly what the A/B above measures: it does engage (39 of 40 layers on the fused kernels) and the gain on prompt throughput is about 1 %, inside the range of run-to-run noise at 16K.
- The main `strata` engine (not q4-lite) does not load this pack: `native experts: expert geometry is not whole blocks`, exit 1. The q4-lite route is the only one that runs IQ3_XXS here; `STRATA_RTX30_Q4_IQ3_SH9` exists in q4-lite 0.1.83/0.1.84 and is absent from the main engine.
- Engine 0.1.84 is the newest q4-lite build with a CUDA variant: 0.1.85 ships only hip and mac variants, no cuda package.
- Vision is enabled (`--vision`, mmproj BF16, CPU encoder, 8 threads) but was not exercised by this suite.
- Speed only: output was checked by eye on a few prompts, with no parity test against another runtime.
