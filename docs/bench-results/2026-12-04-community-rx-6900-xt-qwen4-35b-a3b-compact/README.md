# Community benchmark on AMD Radeon RX 6900 XT

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6900 XT, 16 GiB VRAM
- CPU: Intel(R) Core(TM) i9-14900K (24 cores, 32 threads); installed RAM: 125.5 GiB; storage: nvme2n1 Samsung SSD 980 PRO 1TB nvme; nvme0n1 WD_BLACK SN850X 2000GB  nvme; nvme1n1 ADATA LEGEND 710        nvme
- OS: Linux 7.3.5-arch1-1; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.74, commit not a git checkout; engine strata-q4-lite-serve-0
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-compact-Q8_0
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 131072 --kv int8
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 73.8 (63.0-75.5) | 0.12 (0.11-0.13) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 593.1 (525.9-594.1) | not measured | 6.78 (6.77-7.65) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 577.1 (576.3-578.5) | not measured | 27.84 (27.77-27.88) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 567.5 (567.4-567.8) | not measured | 56.50 (56.49-56.52) |
| agent session, follow-up turns | 15600 (15599-15600) at the last turn | see below | up to 64 | 3 | see below | 69.7 (64.0-72.3) | 5.40 (2.64-9.57) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (0-5) (earlier turns that the cache did not hold; the 14819 (0-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.93 s (0.91-3.57). Corpus: `repo_docs` (bd4a903bb128) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 594.1 | 0.929 | 67.3 |

### Skipped and failed

- failed agent: {'type': 'server_error', 'message': 'the engine stopped unexpectedly (killed by signal 13 (SIGPIPE, Broken pipe)): rptr=1443537, wptr=1444411 | :0:rocdevice.cpp            :3576: 1049248981845 us:  Memory Fault Error [host: <host>, GPU index: 0, faulting addr: 0x7f7c3b7d6000, kernel: strata::q4lite::g

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 367 s.

## Notes (added by hand)

- **Install:** Strata 0.2.26 Linux Terminal from a repository clone (`./setup.sh --update`, then
  `./setup.sh --family qwen4-35b-a3b --model Compact --backend hip --yes --no-start`). The setup picked the
  Compact `.strata` build and the PLE table as Q8_0 (the RAM holds it), MTP `auto`, 131,072-token context, `--kv int8`.
  Engine: the ready-made `strata-q4-lite` 0.1.74 `linux-x86_64-hip-rx6000` package (not a source build), so the
  release's "built, not tested on a real RX 6000 card" for this package now has one run on gfx1030.
- **System:** ROCm 10.1 from the distribution (Arch), RX 6900 XT on PCIe 4.0 x16, DDR4. All 10,240 experts fit in
  VRAM (engine start line: `experts: 10240 in VRAM (8.00 GiB), 0 in pinned host memory`); about 15.7 GB of the
  card in use while the model is loaded. Pictures are off for this build (setup: "not in the engine for this build yet").
- **Background:** desktop idle, a few small Docker containers running; no other GPU program.
- **The failed request** (agent session 1, turn 1: a ~5.7K-token prompt continuing a cached 565-token prefix)
  is a GPU memory fault inside `strata::q4lite::gpu::(anonymous namespace)::k_route(...)`
  (`rocdevice.cpp:3576 Memory Fault Error ... faulting addr: 0x7f7c3b7d6000`), not a RAM shortage: 125 GiB RAM,
  about 26 GiB used by the model. The server restarted the engine by itself; sessions 2 and 3 ran the same six turns
  without a fault. It happened once in this run; I have not tried to reproduce it.
- **A quick correctness check** (separate from the suite, same install, greedy, thinking on, through
  `/v1/chat/completions`): "How many positive integers n <= 1000 make n^2 + 1 divisible by 5?" -> 400 (correct,
  1,293 reasoning tokens) and "remainder of 2^2026 divided by 1000" -> 864 (correct, 602 reasoning tokens);
  decode 72-73 tok/s on both.
- **Prompt reading** is ~570-590 tok/s at 4K-32K: RDNA2 has no matrix cores, so this is the plain-kernel path.
