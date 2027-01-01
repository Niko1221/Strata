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
- Runtime: expert cache auto-sized to 1255 slots / 2.34 GiB VRAM; 12.00 GiB of experts in pinned RAM (resident RAM mode, no file reads after warm-up); KV streaming keeps 8192 of 98304 cells per QSA layer in VRAM, K/V in 0.97 GiB pinned RAM; rocBLAS tuning table enabled for gfx1032

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 29.7 (26.1-30.7) | 3.93 (3.38-4.89) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 446.2 (443.3-451.6) | not measured | 9.09 (9.00-9.14) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 509.0 (506.7-511.9) | not measured | 31.65 (31.49-31.79) |
| agent session, follow-up turns | 13785 (13776-13807) at the last turn | see below | up to 64 | 3 | see below | 32.9 (24.3-37.3) | 8.82 (5.26-9.08) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.9 % (69.9-69.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 12979 (12978-12982) new tokens of the files are read once); first turn (nothing cached) first token: 4.90 s (4.86-4.92).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 114.2 | 4.862 | 25.5 |
| 1 | 4013 | 571 | 3442 | 395.2 | 8.939 | 24.4 |
| 2 | 5539 | 4072 | 1467 | 274.3 | 5.473 | 24.3 |
| 3 | 8777 | 5597 | 3180 | 355.5 | 9.079 | 29.2 |
| 4 | 11017 | 8830 | 2187 | 285.4 | 7.799 | 33.5 |
| 5 | 13776 | 11069 | 2707 | 307.3 | 8.917 | 36.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 412 s.
