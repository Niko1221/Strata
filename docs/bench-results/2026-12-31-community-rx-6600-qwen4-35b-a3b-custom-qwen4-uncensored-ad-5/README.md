# Community benchmark on AMD Radeon RX 6600

Measured on 2026-12-31 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6600, 8 GiB VRAM
- CPU: 11th Gen Intel(R) Core(TM) i5-11400F @ 2.60GHz (6 cores, 12 threads); installed RAM: 31.9 GiB; storage: EX278215RUS SSD/RAID; Hitachi HTS547564A9E384 HDD/RAID; Hitachi HTS545032A7E380 HDD/RAID; NVMe ARDOR GAMING m.2 NVME 256Gb AL1282 SSD/RAID
- OS: Windows 11 (10.0.28000); GPU driver: 32.0.21045.29003; CUDA (driver supports up to): not read
- Strata: project 0.1.59.1, commit not a git checkout; engine 0.1.94
- Background workloads: an opencode agent conversation runs on the same Strata server during the suite (it shares the GPU); GPU power limit/draw not read (no rocm-smi on this install)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-custom-qwen4-uncensored-ad
- Context: 98304 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0
- Key args: `--prefill 4096 --kv int8 --spec 2 --max-context 98304 --kv-resident 8192 --expert-cache auto --adapt-every 16 --ple-io direct --host-core last`
- Env: `STRATA_SH_STREAM=1` (the shared-expert fork on its own HIP stream, with KV streaming on — the #3895 combination). The server printed its start warning; the first request (a ~7.5K-token warm-up) answered without a launch failure, and the whole suite ran to completion. This run is the A/B half of the #3895 data point: without the variable, the same machine and config give 446.2 tok/s at 4K and 509.0 at 16K (report `...-4`), with it 298.2 and 324.7 (−33 % / −36 %); chat decode is unchanged (29.1 vs 29.7). One agent session also showed two turns with zero cache reuse and first tokens of 299 s and 312 s.
- Runtime: expert cache auto-sized to 1253 slots / 2.33 GiB VRAM; 12.00 GiB of experts in pinned RAM (resident RAM mode); KV streaming keeps 8192 of 98304 cells per QSA layer in VRAM, K/V in 0.97 GiB pinned RAM; rocBLAS tuning table enabled for gfx1032

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 29.1 (24.3-29.8) | 4.16 (3.69-5.42) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 298.2 (296.4-299.2) | not measured | 13.56 (13.52-13.65) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 324.7 (321.8-328.5) | not measured | 49.54 (48.97-50.01) |
| agent session, follow-up turns | 13801 (13799-13807) at the last turn | see below | up to 64 | 3 | see below | 32.1 (25.9-35.2) | 12.54 (7.22-311.79) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.9 % (27.0-69.9); earlier-turn tokens read again per session: 5 (5-18530) (earlier turns that the cache did not hold; the 12981 (12980-12982) new tokens of the files are read once); first turn (nothing cached) first token: 5.48 s (5.46-6.14).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 90.1 | 6.144 | 20.7 |
| 1 | 4010 | 568 | 3442 | 272.6 | 12.721 | 26.5 |
| 2 | 5541 | 4073 | 1468 | 204.3 | 7.266 | 25.9 |
| 3 | 8785 | 5604 | 3181 | 253.9 | 12.622 | 30.5 |
| 4 | 11036 | 8848 | 2188 | 213.5 | 10.367 | 33.7 |
| 5 | 13799 | 11092 | 2707 | 233.9 | 11.675 | 32.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 2006 s.
