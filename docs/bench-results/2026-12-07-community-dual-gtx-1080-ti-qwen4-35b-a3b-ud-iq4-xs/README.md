# Community benchmark on 2x NVIDIA GeForce GTX 1080 Ti

Measured on 2026-12-07 by the local install's owner (GitHub handle withheld until submission). This is the community quick suite (`terminal/tools/strata_bench.py`), not a run of the standard protocol in [BENCHMARK_PROTOCOL.md](../../BENCHMARK_PROTOCOL.md): three runs per test, medians with ranges. Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: 2x NVIDIA GeForce GTX 1080 Ti, 11,264 MiB each (sm_61); the engine uses both with a layer split ("layer split of two cards"; CUDA1 runs layers 19-39). GPU 0 trains its link at PCIe Gen3 x2 (the slot/riser offers x2; the card and link support x16), GPU 1 at Gen3 x16; idle, both links downclock to Gen1. Approximate sustained link rates measured on this machine: ~1.7 GB/s (GPU 0) and ~13.1 GB/s (GPU 1).
- CPU: AMD Ryzen 9 5900X (12 cores, 24 threads); installed RAM: 62.7 GiB; storage: NVMe (TEAM TM8FPW001T).
- OS: Linux 6.12.118+deb13-amd64; GPU driver: 580.95.05; CUDA (driver supports up to): 13.0; the engine is a CUDA 12 build.
- Strata: project 0.1.75.2; the install's git checkout is at commit 209be8e6 (the bench tool recorded `null` because it could not read the commit itself); engine 0.1.75.1, the prebuilt `strata-q4-lite` component from the 0.2.28 release (CUDA 12 build listing sm_60/sm_61; not a source build).
- GPU detail sampled by the tool after the run, first card only: power_limit_w=280.00, power_draw_w=76.61, pcie=gen3 x2, pstate=P2, temp_c=59. The second card was not sampled separately.
- Background workloads: not recorded.

## Model and configuration

- Model and quantization: Qwen4-35B-A3B, Unsloth UD-IQ4_XS GGUF files: `trunk40-UD-IQ4_XS.gguf` (19,922,402,432 bytes, 19.9 GB / 18.6 GiB) and the PLE shard `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11,520,258,240 bytes, 11.5 GB / 10.7 GiB). The GGUF repository and revision were not recorded in the install logs; the filenames carry the Unsloth UD-IQ4_XS naming.
- Native-experts pack built with `terminal/tools/iq_pack.py` (pack manifest `.strata-prepared.json`; `conversions.json` lists every tensor with its source type and per-tensor source SHA-256; dense tensors were dequantized to BF16 for this build). Expert routing profile `expert-profile-40x256.bin` (81,944 bytes). MTP sidecar `mtp-rt/` (924,746,682 bytes). Whole-file SHA-256 values were not recorded.
- Vision: `mmproj-BF16.gguf` (902,822,144 bytes), CPU reader (`--vision`).
- Context: 204,800 tokens; parallel slots: 1; KV: `int8`, 32,768 cells KV-resident, the rest streamed from pinned RAM.
- Expert cache: `--expert-cache auto` -> 4,864 primary slots (7,904 MiB; both cards together 8,638 of 10,240 profiled slots, 84% resident); layer split auto -> CUDA1 runs layers 19-39 (3,774 slots). CPU pool: 11 workers; PCIe share 0.10.
- Prefill: `--prefill auto` (8,192-token chunk cap) with `--prefill-pipe 1536`; `--vram-reserve-mib 512`.
- MTP: `--mtp <sidecar> --spec 2 --spec-min-p 0.5` (~84% draft acceptance). `--spec 2` is the draft depth; the engine reports the verify window as 4 tokens (`/v1/status` `engine_info.spec: 4`, `mtp_max: 2`). Drafting is MTP only (no DFlash2).
- Conversation cache: 9,984 MiB (sized by the server; the config file does not set it).
- Calibration: `--prefill-pipe 1536` is the only setting kept from `terminal/tools/calibrate.py` (its other candidates were below the 3% keep threshold). No experimental speed projection was enabled. Sampling for the suite: temperature 0, thinking off.

```text
--pack <pack dir built by iq_pack> --native trunk40-UD-IQ4_XS.gguf --native-dense-gguf trunk40-UD-IQ4_XS.gguf
--ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
--expert-profile expert-profile-40x256.bin --expert-cache auto
--prefill auto --prefill-pipe 1536 --vram-reserve-mib 512 --kv int8 --vision
--max-context 204800 --kv-resident 32768
--layer-split auto --conversation-cache-mib 9984
--mtp <mtp-rt dir> --spec 2 --spec-min-p 0.5
```

## Method

Run by `terminal/tools/strata_bench.py --url http://127.0.0.1:8090` against an already running server (`started_server: false`), so model loading is not timed. The engine had been restarted at 21:24:21 local time (EST, UTC-5; 02:24:21 UTC on 2026-12-08) immediately before the suite; the engine log shows its first requests after that start are this suite's own warm-up and calibration calls, so no other traffic preceded it. Times in the engine log are local time. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency: not run

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | 122.5 (110.5-129.4) | 77.1 (72.9-86.0) | 0.50 (0.44-0.57) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 841.0 (836.5-842.0) | 68.4 (66.6-77.4) | 4.80 (4.80-4.83) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1099.7 (1097.3-1101.5) | 69.4 (66.7-69.7) | 14.63 (14.61-14.67) |
| agent session, follow-up turns | 15630 (15584-15634) at the last turn | 71.4% cached | up to 64 | 15 | 651.2 (579.1-749.5) | 75.6 (70.2-80.6) | 4.52 (2.53-6.91) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token. The prompt and decode columns not printed by the tool's summary were computed from the same `results.json` requests with the same median/range method.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.4 % (71.3-71.4); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 1.46 s (1.33-1.46). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 415.4 | 1.335 | 79.2 |
| 1 | 5723 | 594 | 5129 | 745.3 | 6.91 | 73.8 |
| 2 | 7256 | 5786 | 1470 | 579.1 | 2.562 | 76.3 |
| 3 | 10541 | 7310 | 3231 | 666.1 | 4.877 | 70.2 |
| 4 | 12661 | 10593 | 2068 | 603.5 | 3.454 | 72.3 |
| 5 | 15630 | 12704 | 2926 | 649.1 | 4.534 | 74.0 |

Per-request data: `results.json`. `engine-log-excerpt.txt` holds the start-up lines of the 21:24:21 restart, including the engine command line. The suite did not start the server (`started_server: false`), so the tool captured no log itself and this excerpt was extracted by hand.

## Additional measurements (supplementary, not part of the suite)

Same machine and engine 0.1.75.1. These are tuning A/Bs run while setting the install up, using a deterministic 1000-token completion (temperature 0, seed 1234, 63-token prompt) and a copy-heavy 1,480-token repeat-code request, parsed from the engine's own timing lines. The key lines are quoted in [ab-measurements.md](ab-measurements.md).

| Test | Result |
| --- | --- |
| Deterministic 1000-token decode, 4 runs | 76.6 tok/s mean (75.7-77.1) on the final config; 78.1 (77.2-78.7) earlier with the same MTP settings (that session used `--prefill 4096` and a different conversation-cache size; decode is unaffected by prefill size) - about 2-3% session-to-session drift |
| MTP spec 3 vs spec 2 (verify window 5 vs 4) | 73.7 tok/s mean (70.2-79.3, 6 runs) for `--spec 3` vs 78.1 (77.2-78.7, 4 runs) for `--spec 2`; acceptance 73.0% vs 83.7% |
| Prefill-pipe A/B, same 8,756-token code prompt | 941.7 tok/s with `--prefill-pipe 1536` vs 794.0 without (+18.6%, ~1.7 s saved per turn read); decode unchanged |
| Cold 77,674-token prompt | 1,370.8 tok/s prefill |
| Real agent workload: the Claude Code coding session this report's author ran on the machine | 294 requests, 288,684 generated tokens, 3,871 s of decode: 74.6 tok/s weighted, MTP acceptance 84.3%, prompt reuse 95.6%, prefill 764 tok/s. By prompt size: 0-20k 79.1, 20-60k 76.2, 60-100k 76.7, 100k+ 72.3 tok/s. Counted from engine log lines since a marker with a small script; reproducible from the log |
| Copy-heavy repeat-code request | 126.5 tok/s decode (suffix drafts 1007/1011 accepted) |
| Engine 0.1.76 + Qwen4 DFlash2 drafter (0.35 conf, window 6) | 77.8 tok/s vs 74.25 for MTP on the same 0.1.76 engine (+4.8%), but still inside the 0.1.75.1 MTP range on this machine (75.8-78.1): parity overall, so the engine was pinned back to 0.1.75.1 |
| INT8 Q8_0 dense on the sm_61 dp4a path (`STRATA_Q8_PACKED=1 STRATA_Q8_SM60=1`) | 76.1 vs 76.6 tok/s - no gain; +1.3 GiB VRAM cost shrank the expert cache 4864 -> 4608 slots; reverted |
| `--lookup-chain 2` | 77.8 free-form (parity), but copy-heavy 121.7 vs 126.5 tok/s (-3.8%) - rejected |
| `--mtp-q4 proj`, `--mtp-hnorm stream` | +0.6% and +0.4% - within noise; not kept |

Notes: decode figures are engine timings over whole requests including MTP verify rounds (window 4). In steady state the expert cache hit rate is 97.5-99.5% with 0.0-0.7% of routed experts fetched over PCIe (right after a load the hit rate is lower, e.g. 78.7% in the first minutes), so the CPU expert share and the RAM tier cost almost nothing here. The MTP drafter runs on CUDA1. The conversation cache persists across requests and is wiped by a server restart.

## Correctness and limitations

This is a speed report from the community quick suite, not a standard-protocol run ([BENCHMARK_PROTOCOL.md](../../BENCHMARK_PROTOCOL.md)); the protocol's sanity and recall checks were not run. The tuning A/Bs come from real coding workloads, but they measure speed, not answer quality. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi` and the OS; background load is not recorded; the second GPU's power and PCIe state were not sampled. Total time of the suite: 165 s.
