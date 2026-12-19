# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2026-12-09 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: 12th Gen Intel(R) Core(TM) i5-12400F (6 cores, 12 threads); installed RAM: 63.8 GiB; storage: CT1000MX500SSD1 SSD/SATA; CT500BX500SSD1 SSD/SATA; GIGABYTE GP-GSM2NE3512GNTD SSD/NVMe; E15-1TB-PHISON-SSD-B47R SSD/NVMe
- OS: Windows 11 (10.0.26200); GPU driver: 610.62; CUDA (driver supports up to): 13.3
- Strata: the v0.2.29 release as installed by `strata update` (q4_lite engine 0.1.77, Control 0.1.78; the runner records no commit). Served by `strata serve --config <run config>` with `"exe": "component:strata-q4-lite"`, so the release's own engine binary; `tools/strata_bench.py` from `main` at `3c18849d1`
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=131.49, pcie=gen4 x8, pstate=P1, temp_c=67
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b, Unsloth Dynamic UD-Q4_K_M (source repo `unsloth/Qwen4-35B-A3B-GGUF` on Hugging Face), split with `qwen4_split_gguf.py` and packed with `iq_pack.py --compat-bf16`; `--ple-gguf` points at shard 2; uniform expert profile (`make_profile.py --no-base --n-layer 40 --n-expert 256`); MTP sidecar: the 2026-12-07 update of `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` ("Update MTP weights (1207)"), converted with `mtp_qwen4_rt.py`
- Context: 262144 tokens; parallel slots: 1
- Settings: run-config engine flags `--expert-cache auto --prefill auto --max-context 262144 --kv int8 --kv-resident 32768 --vram-reserve-mib 700`, MTP through the run config's `qwen4_mtp` keys (mode on, spec 4); the command line Control builds from it adds `--conversation-cache-min-free-mib 8192 --mtp <rt> --spec 4 --spec-min-p 0.5` (full command line in the first line of `engine-log-excerpt.txt`); thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 110.3 (96.4-129.8) | 0.28 (0.25-0.30) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2635.5 (2616.8-2641.8) | not measured | 1.54 (1.54-1.56) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3671.2 (3645.9-3717.1) | not measured | 4.40 (4.35-4.43) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3686.4 (3668.0-3694.9) | not measured | 8.73 (8.71-8.77) |
| agent session, follow-up turns | 9013 (9013-9015) at the last turn | see below | up to 64 | 3 | see below | 176.2 (117.9-186.8) | 0.85 (0.70-0.90) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.69 s (0.67-0.72). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 849.3 | 0.665 | 106.5 |
| 1 | 2197 | 557 | 1640 | 2358.7 | 0.717 | 117.9 |
| 2 | 3901 | 2260 | 1641 | 2018.9 | 0.833 | 136.3 |
| 3 | 5605 | 3964 | 1641 | 1924.7 | 0.872 | 138.3 |
| 4 | 7309 | 5668 | 1641 | 1961.3 | 0.856 | 176.2 |
| 5 | 9013 | 7372 | 1641 | 1908.6 | 0.881 | 180.5 |

Per-request data: `results.json`. Engine log lines from the start of the session that served this run: `engine-log-excerpt.txt` (the server was started before the runner; local paths shortened to `<data>` and `<home>`).

## Memory on a 16 GB card

From `engine-log-excerpt.txt`: `--expert-cache auto` keeps 4,288 of the 10,240 expert pairs (7.86 GiB) in VRAM. KV streaming keeps 32,768 of 262,144 cells per QSA layer in VRAM, with the K/V in 2.58 GiB of pinned RAM. The MTP drafter accepted 1,309 of 1,904 drafted tokens (68.8 %) over the session's 40 requests. The 131,072-token run on the same machine is in the [parent folder](../README.md).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 82 s.
