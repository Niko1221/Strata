# Community benchmark on NVIDIA GeForce RTX 5060 Ti

Measured on 2026-12-09 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: 12th Gen Intel(R) Core(TM) i5-12400F (6 cores, 12 threads); installed RAM: 63.8 GiB; storage: CT1000MX500SSD1 SSD/SATA; CT500BX500SSD1 SSD/SATA; GIGABYTE GP-GSM2NE3512GNTD SSD/NVMe; E15-1TB-PHISON-SSD-B47R SSD/NVMe
- OS: Windows 11 (10.0.26200); GPU driver: 610.62; CUDA (driver supports up to): 13.3
- Strata: the v0.2.29 release as installed by `strata update` (q4_lite engine 0.1.77, Control 0.1.78; the runner records no commit). Served by `strata serve --config <run config>` with `"exe": "component:strata-q4-lite"`, so the release's own engine binary; `tools/strata_bench.py` from `main` at `3c18849d1`
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=134.08, pcie=gen4 x8, pstate=P1, temp_c=67
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b, Unsloth Dynamic UD-Q4_K_M (source repo `unsloth/Qwen4-35B-A3B-GGUF` on Hugging Face), split with `qwen4_split_gguf.py` and packed with `iq_pack.py --compat-bf16`; `--ple-gguf` points at shard 2; uniform expert profile (`make_profile.py --no-base --n-layer 40 --n-expert 256`); MTP sidecar: the 2026-12-07 update of `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` ("Update MTP weights (1207)"), converted with `mtp_qwen4_rt.py`
- Context: 131072 tokens; parallel slots: 1
- Settings: run-config engine flags `--expert-cache auto --prefill auto --max-context 131072 --kv int8 --kv-resident 32768 --vram-reserve-mib 700`, MTP through the run config's `qwen4_mtp` keys (mode on, spec 4); the command line Control builds from it adds `--conversation-cache-min-free-mib 8192 --mtp <rt> --spec 4 --spec-min-p 0.5` (full command line in the first line of `engine-log-excerpt.txt`); thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 107.5 (93.8-150.0) | 0.27 (0.25-0.31) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2702.3 (2682.5-2774.5) | not measured | 1.50 (1.48-1.52) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3682.4 (3658.2-3741.5) | not measured | 4.39 (4.32-4.41) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 3727.6 (3705.9-3774.0) | not measured | 8.63 (8.53-8.68) |
| agent session, follow-up turns | 9015 (9013-9016) at the last turn | see below | up to 64 | 3 | see below | 153.7 (114.0-191.4) | 0.82 (0.67-0.86) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.68 s (0.64-0.68). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 874.6 | 0.641 | 129.6 |
| 1 | 2199 | 559 | 1640 | 2430.3 | 0.695 | 130.4 |
| 2 | 3903 | 2262 | 1641 | 2087.0 | 0.809 | 153.7 |
| 3 | 5607 | 3966 | 1641 | 2035.2 | 0.823 | 147.0 |
| 4 | 7311 | 5670 | 1641 | 2007.6 | 0.836 | 140.2 |
| 5 | 9015 | 7374 | 1641 | 1981.9 | 0.847 | 182.6 |

Per-request data: `results.json`. Engine log lines from the start of the session that served this run: `engine-log-excerpt.txt` (the server was started before the runner; local paths shortened to `<data>` and `<home>`).

## Memory on a 16 GB card

From `engine-log-excerpt.txt`: `--expert-cache auto` keeps 4,392 of the 10,240 expert pairs (8.05 GiB) in VRAM; the rest run in the CPU pool or are read over PCIe (probe: 13.5 GB/s host to device on this gen4 x8 link). KV streaming keeps 32,768 of 131,072 cells per QSA layer in VRAM, with the K/V in 1.29 GiB of pinned RAM. The MTP drafter accepted 1,285 of 1,946 drafted tokens (66.0 %) over the session's 40 requests (sum of the engine's `drafts accepted` lines).

## Second run at a 262,144-token context

Same release, model and flags except `--max-context 262144`: [ctx-262144/README.md](ctx-262144/README.md). The expert cache drops to 4,288 slots (7.86 GiB) and the K/V in pinned RAM grows to 2.58 GiB. Short chat decode 110.3 tok/s, 4K/16K/32K prompts 2,635.5/3,671.2/3,686.4 tok/s, agent session decode 176.2 tok/s with the same 70.7 % cache hit.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 83 s.
