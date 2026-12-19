# Community benchmark on NVIDIA GeForce RTX 5070 Laptop GPU

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB VRAM
- CPU: Intel(R) Core(TM) i9-14900HX (24 cores, 32 threads); installed RAM: 31.6 GiB; storage: RPEYJ1T24MML1AWX SSD/NVMe
- OS: Windows 11 (10.0.26300); GPU driver: 592.27; CUDA (driver supports up to): 13.1
- Strata: project ?, commit not a git checkout; engine 0.1.75.1
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=54.39, pcie=gen5 x8, pstate=P4, temp_c=73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq4_xs
- Context: 65536 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 23.5 (17.9-25.1) | 1.79 (1.48-2.20) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1239.9 (1119.0-1291.6) | not measured | 3.29 (3.17-3.65) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1478.8 (1461.6-1503.1) | not measured | 10.91 (10.73-11.07) |
| agent session, follow-up turns | 9015 (9013-9032) at the last turn | see below | up to 64 | 3 | see below | 29.6 (15.3-31.9) | 3.05 (2.68-3.22) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 2.78 s (2.63-2.78). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 212.2 | 2.627 | 19.3 |
| 1 | 2216 | 576 | 1640 | 602.3 | 2.759 | 23.8 |
| 2 | 3920 | 2279 | 1641 | 565.6 | 2.943 | 29.1 |
| 3 | 5624 | 3983 | 1641 | 536.0 | 3.115 | 25.4 |
| 4 | 7328 | 5687 | 1641 | 515.6 | 3.218 | 31.7 |
| 5 | 9032 | 7391 | 1641 | 539.4 | 3.083 | 30.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 210 s.

## Notes from the submitter

Everything above this section is the unchanged output of `tools/strata_bench.py`. This section adds what the tool
cannot know. Values come from the engine log (`engine-log.txt`, redacted with the tool's own redactor) and from a
memory sampler that ran beside the suite (`memory-samples.csv`, written by `memsample.ps1`).

### Machine state

- Laptop: 16" gaming laptop, RTX 5070 Laptop GPU 8 GiB (PCIe gen5 x8), Core i9-14900HX, 31.6 GiB RAM, one NVMe SSD.
- Power: on AC. Windows power plan "High performance". The vendor performance mode was not recorded.
  `nvidia-smi` reports no power limit for this GPU (`[N/A]`); highest power draw during the suite was 70.5 W,
  highest temperature 80 C, highest SM clock 2805 MHz.
- Background load: **not a clean machine, on purpose.** Two Chromium-based web browsers and a terminal-based
  coding assistant stayed open, as in daily use. No other program used the GPU (0 MiB in use before the start).
  About 16 GiB of RAM was available before Strata started.

### Strata version and install

- Strata 0.2.28 (Terminal 0.1.75.2, from the official `install.ps1`), engine 0.1.75.1
  `windows-x86_64-cuda-cuda13`, downloaded by `strata launch`. Release binaries, no source build, no changed
  build options. The tool's "project ?" line is because this is an installed Terminal, not a git checkout.
- Launch command (the model files already on disk, used in place):

  ```text
  strata launch --model-path <home>\...\Qwen4-35B-A3B-GGUF\UD-IQ4_XS --model ud-iq4_xs --family qwen4-35b-a3b
                --context 64k --vision off --tune skip --access local --port 8090 --yes --no-tui
  ```

  Strata prepared the trunk view and the pack itself ("Preparing the model data for the engine (one time)").
  The resulting engine arguments are in `strata-launch-config.json` and on the first line of the engine log.
- Model: `unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ4_XS, files `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and
  `-00002-of-00002.gguf`. Repository revision: not recorded.
- Setup note, unrelated to speed: this PC had an older Strata setup whose `%LOCALAPPDATA%\Strata` and
  `%APPDATA%\Strata` are directory junctions to a drive that is not connected. `strata launch` stopped with
  `FileExistsError` on each of them (exit code 6), also with `STRATA_DATA_DIR` / `STRATA_HOME` set. For this run the
  two variables `LOCALAPPDATA` and `APPDATA` were pointed at a fresh folder for the Strata processes only.

### What the engine chose on 8 GiB VRAM and 32 GiB RAM (from the engine log)

- **Expert arena did not fit:** "the expert arena needs 16.25 GiB of RAM and 14.03 GiB is available". The engine
  fell back to the file tier (experts read from the GGUF in place) plus a 6.28 GiB page-locked RAM copy of the
  3,957 highest-ranked experts the GPU does not hold.
- **VRAM expert cache:** 1,861 of 10,240 expert slots (18.2 %), 2.95 GiB, pre-filled from the profile; adaptive.
- **Decode expert-cache hit rate** (the engine's per-request line, 38 requests including warm-up): median 77.6 %,
  range 17.6-91.0 %, pooled 76.2 %. It starts low and rises as the adaptive cache swaps experts in.
- Over the session the engine reports `files 132282 blobs 443921.3 MB read` from the SSD.
- KV: `--kv int8`, 16,384 of 65,536 cells per QSA layer in VRAM, the rest in 0.64 GiB of pinned RAM.
- Drafting: no MTP sidecar (the launch help says it is not loaded on a card of 12 GB or less); `--spec 2`
  lookup drafts, 622 of 684 accepted over the run.
- The engine warned that 529 MiB of VRAM was free at the first request ("below 1024 MiB Windows can move GPU memory
  to system RAM"). Decode did not collapse in this run.
- Prompt path: "944 of 944 lendable slots (100%) will read their experts from the pack during a long prompt" (not
  enough RAM for them).

### Memory during the suite (sampler every ~3 s, 78 samples, after loading)

| | Peak / lowest |
| --- | ---: |
| `strata.exe` working set | 10.71 GiB peak |
| `strata.exe` private bytes | 20.42 GiB peak |
| System committed memory | 44.83 GiB peak (limit 49.6 GiB, RAM + page file) |
| System available RAM | 3.92 GiB lowest |
| GPU memory used (`nvidia-smi`) | 6,598 MiB |

Committed memory went above the installed RAM, so the page file backed part of it. Paging activity itself was not
measured. No out-of-memory failure occurred.

### Same-day comparison with a patched llama.cpp (not Strata)

On the same laptop, same day, same background load and the same `strata_bench.py` suite, we also ran our own
llama.cpp fork (b13004, commit `71e3b4f`, plus an unpublished hybrid-MoE patch: experts in a VRAM slot cache, misses
computed by 8 CPU threads, a capped RAM expert cache). This is **not a Strata result.** It is here only as a
reference point for the same machine. Data, the exact command and the wrapper used are in
[`llama-cpp-fork-comparison/`](llama-cpp-fork-comparison/README.md).

| Median (range) | Strata 0.2.28 | llama.cpp fork, 2 GiB RAM cache | llama.cpp fork, 6.28 GiB RAM cache |
| --- | --- | --- | --- |
| chat decode tok/s | 23.5 (17.9-25.1) | 38.15 (31.43-47.21) | 35.05 (28.43-38.47) |
| chat first token s | 1.79 (1.48-2.20) | 1.09 (0.95-1.50) | 1.65 (1.22-1.93) |
| 4K prompt tok/s | 1239.9 (1119.0-1291.6) | 855.75 (672.52-880.82) | 686.72 (539.85-829.46) |
| 16K prompt tok/s | 1478.8 (1461.6-1503.1) | 971.65 (904.92-977.34) | 851.66 (844.27-950.85) |
| 16K first token s | 10.91 (10.73-11.07) | 16.19 (16.11-17.39) | 18.46 (16.55-18.64) |
| agent decode tok/s | 29.6 (15.3-31.9) | 40.40 (34.59-45.98) | 35.24 (26.25-49.89) |
| agent turn first token s | 3.05 (2.68-3.22) | 3.60 (2.54-4.69) | 9.18 (4.18-9.78) |
| agent cache hit % | 70.7 | 70.74 (recomputed, see below) | 70.73-70.74 (recomputed) |
| lowest available RAM | 3.92 GiB | 11.16 GiB | 6.82 GiB |
| peak committed memory | 44.83 GiB | 36.28 GiB | 42.00 GiB |

The settings differ, so this is not a like-for-like engine comparison: the fork uses the model's MTP layer for
drafting (925 of 1,072 drafts accepted), a q8_0 KV cache with all 64K cells in VRAM, and 1,360 VRAM expert slots
(13.3 %). The chat templates differ, so the fork's "4K" and "16K" prompts are 3,950 and 15,727 tokens against
Strata's 4,020 and 16,058. On this laptop the fork decoded faster and Strata read prompts faster. On this machine, laptop runs vary
by roughly +-10 % from run to run (thermals, background activity), and each configuration was run once.

## Limitations (submitter)

- One laptop, one session per configuration, daily-use background load, laptop thermals. Not a clean-machine result.
- Speed only: no correctness check was run (no needle test, no KL check).
- `--long` (32K prompt) and `--clients` were not run.
- The model repository revision and the vendor performance mode were not recorded.
