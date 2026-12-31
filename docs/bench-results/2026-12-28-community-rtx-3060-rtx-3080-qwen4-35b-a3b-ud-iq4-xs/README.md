# Community benchmark on RTX 3060 12 GB + RTX 3080 10 GB (3080 on a PCIe x1 link)

Measured on 2026-12-28 with `tools/strata_bench.py --long` (suite 1, 3 runs per test, medians with ranges). One
abliterated Qwen4-35B-A3B at UD-IQ4_XS, layer split across two unequal Ampere cards, both power-limited. Speeds are the
engine's own timings; first-token times are measured by the client over HTTP. Main limitation: speed only, one
configuration, no baseline and no correctness check. This is not a `strata bench run` standard result.

The engine log shows layers 0-26 on the RTX 3060 and 27-39 on the RTX 3080.

## Hardware and software

- GPU 0: NVIDIA GeForce RTX 3060 12 GB (sm_86), PCIe gen4 x16, 119 W power limit (70 %)
- GPU 1: NVIDIA GeForce RTX 3080 10 GB (sm_86), PCIe x1 link (1.6 GB/s in the engine's probe, against 23.9 GB/s for
  GPU 0), 192 W power limit (60 %)
- CPU: Intel Core i7-14700K (20 cores, 28 threads); installed RAM: 31.8 GiB
- Storage: model and pack on a Kingston SNV3S500G NVMe SSD
- OS: Windows 11 (10.0.26300); GPU driver: 610.88; CUDA (driver supports up to): 13.3
- Strata: official release binaries, terminal 0.1.96 (commit `464a7bde8c67caf98a65a971fa8bc9856720941c`),
  `strata-q4-lite` engine 0.1.94 (`windows-x86_64-cuda-cuda13`)
- Highest values seen in `nvidia-smi` samples a few seconds apart, model loading included: RTX 3060 117 W and 71 C,
  RTX 3080 169 W and 65 C
- Background workloads: a desktop session with other programs open; not recorded in detail

## Model and configuration

- Repository: [huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF),
  folder `unsloth/UD-IQ4_XS`. The SHA-256 values below match revision `cd4a6a66a2fa23be677e1fca1a415361aa894ecb`.
  This is a modified (abliterated) derivative, not the original Qwen4-35B-A3B weights.
  - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`: `4870d37aadc34474bbe00b3013c33a3b43cb5cfb61201227da5ba8a64060a0df`
  - `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`: `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- Pack: prepared from those files by `strata launch --model-path`; vision encoder loaded on the CPU, no images sent
- Context 131,072 tokens, 1 slot; `--kv int8`, 16,384 cells resident in VRAM; prefill 4096
- Layer split `auto` (chose K=27); 7,718 of 10,240 experts in VRAM (4,662 on GPU 0, 3,056 on GPU 1)
- MTP on, `--spec 3 --spec-min-p 0.5`; thinking off for the suite; temperature 0
- Host memory was tight: there was not enough free RAM for the full expert arena, so 5.96 GiB of experts were held in
  RAM and the rest read from the SSD. The conversation cache for parked conversations was off for the same reason.

Engine command, from the log, with local folders replaced by placeholders:

```text
strata.exe --serve --pack <strata-data>\packs\qwen4-35b-a3b-custom-qwen4-abliterated
  --native <prepared>\trunk40-UD-IQ4_XS.gguf --native-dense-gguf <prepared>\trunk40-UD-IQ4_XS.gguf
  --ple-gguf <models>\Huihui-Qwen4-35B-A3B-abliterated\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
  --expert-profile <prepared>\expert-profile-40x256.bin --expert-cache auto --prefill 4096
  --vram-reserve-mib 960 --kv int8 --max-context 131072 --kv-resident 16384 --vision --layer-split auto
  --conversation-cache-min-free-mib 7168 --mtp <prepared>\mtp-rt --spec 3 --spec-min-p 0.5
```

## Method

`python tools/strata_bench.py --config <run configuration> --long`, which starts the server, waits for the model and
stops it afterwards; model loading is not timed. One warm-up chat and a 1K prompt are discarded
first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K / 32K prompts: generated word lists, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1,500 words and continue from the
  model's own earlier answers, up to 64 new tokens per turn, 3 sessions

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 124.8 (102.4-167.7) | 0.27 (0.24-0.33) |
| 4K prompt, fresh | 4020 | 0 | 24 cap | 3 | 1008.3 (964.4-1033.1) | not measured | 4.03 (3.91-4.19) |
| 16K prompt, fresh | 16058 | 0 | 24 cap | 3 | 1734.4 (1387.9-1749.9) | not measured | 9.31 (9.20-11.61) |
| 32K prompt, fresh | 32049 | 0 | 24 cap | 3 | 1941.5 (1934.2-1945.7) | not measured | 16.57 (16.52-16.66) |
| agent session, follow-up turns | 9030 (9015-9049) at the last turn | see below | up to 64 | 3 | see below | 178.1 (111.7-228.2) | 2.66 (2.58-2.74) |

Agent session: 70.8 % of the follow-up turns' prompt tokens were reused, 5 earlier tokens were read again per session,
and the first turn (nothing cached) took 1.29 s (1.27-1.42) to its first token. No request failed or was
skipped. The third 16K run was slower than the other two (1,387.9 tok/s); the cause is not known.

An earlier run of the same suite on 2026-12-26, with vision off and more free RAM (7.14 GiB of experts held in RAM), gave
medians of 133.5 tok/s for short-chat decode, 997.3 / 1807.4 / 2082.8 tok/s for the 4K / 16K / 32K prompts and
181.2 tok/s for agent-session decode. Its data is in [`results-2026-12-26.json`](results-2026-12-26.json); the tool
listed only the RTX 3060 there because it was pointed at a running server, but both cards were in use.

Per-request data: [`results.json`](results.json) (the tool's output with line breaks changed and local folders replaced
by placeholders). Engine start-up lines: [`engine-log-excerpt.txt`](engine-log-excerpt.txt) (same replacement).

## Correctness and limitations

- Answer quality and long-context recall were not measured.
- The x1 link of the RTX 3080 is a property of this machine. Its effect was not isolated: there is no run with a wider
  link or with one card alone in this report.
- The agent session's replies are the model's own and partly repetitive, which favours drafting. Its decode rate should
  not be read as a general one.
