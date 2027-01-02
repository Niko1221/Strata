# Community benchmark on NVIDIA GeForce RTX 2080 Ti

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2080 Ti, 11 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz (8 cores, 16 threads); installed RAM: 110.0 GiB; storage: ram0; ram1; ram2; ram3; ram4; ram5; ram6; ram7; ram8; ram9; ram10; ram11; ram12; ram13; ram14; ram15; sda   Virtual Disk; sdb   Virtual Disk; sdc   Virtual Disk; sdd   Virtual Disk
- OS: Linux 6.18.58.1-microsoft-standard-WSL2; GPU driver: 610.88; CUDA (driver supports up to): 13.3
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=250.00, power_draw_w=216.45, pcie=gen3 x16, pstate=P2, temp_c=76
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-q4km
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 90.4 (75.7-92.9) | 0.43 (0.39-0.50) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1634.7 (1517.6-1660.7) | not measured | 2.48 (2.44-2.67) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1739.2 (1585.5-1765.7) | not measured | 9.27 (9.14-10.16) |
| agent session, follow-up turns | 14931 (14905-14946) at the last turn | see below | up to 64 | 3 | see below | 98.8 (85.7-108.3) | 2.34 (1.58-4.06) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14132 (14130-14132) new tokens of the files are read once); first turn (nothing cached) first token: 1.35 s (1.03-1.41). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 541.2 | 1.028 | 86.5 |
| 1 | 4999 | 559 | 4440 | 1261.6 | 3.544 | 99.9 |
| 2 | 6533 | 5062 | 1471 | 912.9 | 1.638 | 93.0 |
| 3 | 9822 | 6591 | 3231 | 1370.6 | 2.39 | 85.7 |
| 4 | 11954 | 9885 | 2069 | 1045.1 | 2.003 | 102.7 |
| 5 | 14931 | 12005 | 2926 | 1264.5 | 2.34 | 94.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 105 s.
## Notes from the submitter

- Engine built from PR #7774 (head `22a9714c9`, v0.2.25 + 14 commits) on WSL2 Ubuntu 24.04 with the CUDA 13.0 toolkit for **sm_75**:

  ```sh
  cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_GEOMETRY=q4_lite
  ```

  The server is the PR's `terminal/serve/server.py` (Python of a 0.1.72 install, `PYTHONPATH=terminal`). Turing paths were exercised as written: the hyper-connection read ran staged (`strata hc: CUDA0 ... checked bit for bit against the plain read on this card`), the QSA prompt kernels took the no-`cp.async` route, the prefill warmed for 16.7 s on first start.
- Model: **ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M** (single 36,007,915,136 B file, revision of 2026-12-04). Prepared with the recipe in `docs/QWEN4_35B.md` (`qwen4_split_gguf.py` → `trunk40.gguf`, 1021 tensors, 320 splits; the file has `block_count` 40, so nothing was cut), `iq_pack.py --compat-bf16` → `pack-trunk40` (901 tensors, 252 served natively, 0.75 GiB arena), `make_profile.py --no-base --n-expert 256` with the tool's `N_LAYER` changed **48 → 40** (40 × 256 = 10,240 pairs), and `mtp_qwen4_rt.py` on Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` → `mtp-rt` (1.99 GiB of VRAM).
- Engine arguments (run config; `STRATA_NO_ARENA_THP=1`, `--gpu 1` = the 2080 Ti as nvidia-smi numbers it):

  ```text
  strata --serve --pack pack-trunk40 --native trunk40.gguf --native-dense-gguf trunk40.gguf
         --ple-gguf Qwen4-35B-A3B-Q4_K_M.gguf --expert-profile expert-profile-40x256.bin
         --expert-cache auto --prefill 4096 --max-context 32768 --kv fp16
         --spec 2 --vram-reserve-mib 512 --mtp mtp-rt
  ```

- Placement on 11 GiB: **2,299 of 10,240 experts in VRAM** (4.08 GiB cache; the MTP drafter takes 1.99 GiB). Decode expert-cache hit rate from the engine log: **80.5 % / 86.8 % / 87.5 %** over the three agent runs; 0.0-0.4 % of routed experts were read over PCIe. The PLE table (13.1 GiB, 160,003,584 rows) was locked in RAM by the residency policy; the expert arena is 18.16 GiB of RAM. PCIe link: gen3 x16, 11.9 GB/s host→device measured at start.
- `--spec 4` on this card, same suite: chat decode **77.0 tok/s** (60.6-92.5), agent 83.4 — spec 2 is the better arm here, as in the RTX 3090 report.
- Same card, same day, for reference (a different runtime and script): llama.cpp master with the same Q4_K_M GGUF, `-dev CUDA0 --n-cpu-moe 26 --cpu-moe` style expert placement, 32K context, no MTP: **26.4 tok/s** decode (200 tokens, short prompt), 322 tok/s prompt at 10.9K, 23.8 tok/s decode at that depth. The engine above does 90.4 / 1,635-1,739 without an MTP-free arm to compare, so the gap mixes engine, cache and drafting.
- Not run: vision (`mmproj` downloaded but not attached), DFlash2, 1M context (32K here — 11 GiB holds the K/V plus only 2,299 experts), concurrency/parallel slots, output parity against llama.cpp or Transformers. Answers to two short Turkish prompts were checked by hand (a probability question: correct, 5/14).
- The machine ran one warm-up chat and the suite back to back; GPU power limit 250 W, draw 216 W at the end, temp 76 °C. Nothing else was using the GPU (a separate Strata server was stopped for the run).
