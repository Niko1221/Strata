# Community benchmark on AMD Radeon RX 6800 XT (gfx1030)

Measured on 2026-12-29 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6800 XT (Navi 21, gfx1030), 16 GiB VRAM (the runner could not read the board name; identified from the machine)
- CPU: AMD Ryzen 7 9700X 8-Core Processor (8 cores, 16 threads, AVX-512); installed RAM: 60.4 GiB; storage: NVMe SSDs plus SATA HDDs (model pack loaded from NVMe)
- OS: NixOS, Linux 7.3.8-zen1; ROCm 7.2.4 (Nix clr package); the desktop compositor shares the GPU (about 0.5 GiB in use)
- Strata: project/engine 0.1.97, source build of v0.2.45 (`233fe3b3d`) for HIP/gfx1030 with `STRATA_GEOMETRY=q4_lite`, packaged with Nix; one local server patch (an optional `--engine-launcher` prefix for profilers, unused in this run) is applied
- Background workloads: desktop session only; no other inference clients

## Model and configuration

- Model and quantization: Qwen4-35B-A3B Balanced native `.strata` pack (`qwen4exp_q4_lite`), PLE sidecar, MTP sidecar, learned expert profile accumulated by daily use (10,240 ranked experts)
- Context: 131072 tokens; parallel slots: 1
- Settings (custom track, the machine's tuned daily configuration): `--prefill 8192`, `--kv k8v4`, `--conversation-cache-mib 8192`, `--vram-reserve-mib 4096`, `--expert-cache auto` (4,281 slots, 32,768 KV cells resident after in-place Q8 packing, `STRATA_Q8_INPLACE=1`), MTP speculative depth 3 (derived), `STRATA_PREFILL_CPU_SHARE=auto`; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 7 | not measured | 73.7 (52.3-87.9) | 0.43 (0.39-29.87) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1594.0 (1510.8-1598.0) | not measured | 2.55 (2.54-2.69) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1699.5 (1698.4-1706.9) | not measured | 9.48 (9.44-9.49) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1708.3 (1707.5-1720.2) | not measured | 18.80 (18.67-18.81) |
| agent session, follow-up turns | 15948 (15944-15962) at the last turn | see below | up to 64 | 3 | see below | 80.9 (69.8-94.1) | 2.11 (1.41-3.53) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.5 % (69.5-69.5); earlier-turn tokens read again per session: 562 (562-574) (earlier turns that the cache did not hold; the 15174 (15174-15174) new tokens of the files are read once); first turn (nothing cached) first token: 0.92 s (0.90-0.95). Corpus: `repo_docs` (a64952dc5d2b) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 587.0 | 0.954 | 85.7 |
| 1 | 5519 | 0 | 5519 | 1582.1 | 3.527 | 80.9 |
| 2 | 7039 | 5569 | 1470 | 669.5 | 2.219 | 69.8 |
| 3 | 10320 | 7089 | 3231 | 1461.3 | 2.239 | 91.2 |
| 4 | 12754 | 10371 | 2383 | 1165.2 | 2.071 | 78.9 |
| 5 | 15944 | 12799 | 3145 | 1417.4 | 2.251 | 73.7 |

### Skipped and failed

- failed chat: {'type': 'server_error', 'message': "verify: the adaptive tier's copies for layer 1 never landed; its GPU waits were released and the GPU finished (#267) (the copy stream itself is not drained: reached 0 of 1, STRATA_VERIFY_TRACE=1 prints where the stream stopped)"}
- failed chat: {'type': 'server_error', 'message': 'the engine said nothing for 301 s during the request; the server ended the engine; the next request restarts it'}

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 510 s.
