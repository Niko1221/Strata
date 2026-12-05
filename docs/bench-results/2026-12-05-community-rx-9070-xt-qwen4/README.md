# Community benchmark: AMD Radeon RX 9070 XT, Qwen4-35B-A3B UD-IQ4_XS (Windows, HIP)

Measured on 2026-12-05. Speed numbers are the engine's own `timings`; first-token times are the client's.
The standard-suite run is in [STANDARD-RUN.md](STANDARD-RUN.md) / [results.json](results.json). It is marked
**nonconforming** only because it was run with `--skip-model-hash` (the Unsloth GGUF files were not hashed).

## Hardware and software

- GPU: AMD Radeon RX 9070 XT 16 GB (gfx1201), driver 32.0.32029.2010. The Windows desktop compositor (dwm.exe)
  held about 3.9 GB of VRAM during the run; the engine reported about 2 GB free with everything loaded.
- CPU: Intel Core i5-12600K; RAM: 40 GB DDR (39.7 GiB visible); PCIe host->device probe 35.8 GB/s.
- OS: Windows 11 (build 26300).
- Strata 0.2.26 terminal, engine `strata-q4-lite` 0.1.74 prebuilt `windows-x86_64-hip-rx9070`.

## Model and configuration

- Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (2 shards) prepared with
  `strata install --family qwen4-35b-a3b --model UD-IQ4_XS --gguf-dir <dir> --mtp off --effort off --vision no --context 65536`.
  The PLE shard is byte-identical across Unsloth quants; it was linked under the `UD-Q4_K_XL-00002-of-00002` name that setup looks for.
- Run config as written by setup: native IQ pack, `--expert-cache auto --prefill 4096 --kv int8 --spec 2 --max-context 65536 --kv-resident 32768`.
- **Environment: `STRATA_HC_SPLIT=0`** was set for the measured run. It is not shown to fix the startup hang
  reported in #7967, which is intermittent. Four engine starts with this setup:
  - Without the switch, 1 of 1 start hung after `captured the 1-token window`. It used no CPU for over 15 minutes.
  - With the switch, 1 of 3 starts came up (`window warm-up: ms per width 1:27 2:31 3:54 4:40`) and served everything below.
  - One start failed with `verify: layer 1 never rang (graph finished)`, `begin capture failed` and
    `hipModuleUnload failed: unspecified launch failure`.
  - Its automatic restart hung at the same point as the first start.

  The `track_notes` in `results.json` were written at run time, before the later starts, and overstate the switch.
  #7967 reports `STRATA_VERIFY_ASYNC_LAUNCH=1` as a fix. It was not tested here.
- Thinking on for the standard suite (its protocol); thinking off for the matched-length runs below.

## Results

### Standard suite (`strata bench run --suite standard-v1`)

| Case | Prompt tok/s | Decode tok/s | TTFT s |
| --- | --- | --- | --- |
| short | n/a | 63.6 (47.1-74.3) n=3 | 0.69 (0.56-0.70) n=3 |
| prompt-4k | 1152.8 (1127.7-1158.5) n=3 | 69.8 (49.2-73.1) n=3 | 3.66 (3.53-4.27) n=3 |
| prompt-16k | 1053.2 (1050.6-1059.7) n=3 | 61.2 (55.7-69.9) n=3 | 15.56 (15.47-15.61) n=3 |

Sanity checks 9 of 12 (instruction 2/4, retrieval 3/4, tool calls 4/4); the three misses were non-JSON answers to strict-JSON prompts.

### Matched-length prompts vs llama.cpp on the same machine

The same code-file prompt was cut to each length, with 400 new tokens and thinking off. One fresh run per length is shown, because Strata reuses the cached prompt on a repeat even with `cache_prompt: false`.
llama.cpp b12977 (Vulkan) used the same GGUF with its best setting found here:
`--n-cpu-moe 32 -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off`.

| Prompt tokens | Strata prompt / decode tok/s | llama.cpp prompt / decode tok/s |
| ---: | --- | --- |
| 1,635 | 721 / 61.8 | 704 / 23.9 |
| 10,046 | 989 / 51.8 | 857 / 23.5 |
| 30,025 | 997 / 48.6 | 868 / 22.6 |

With MTP (`--spec-type draft-mtp --spec-draft-n-max 2`), llama.cpp reached 27.9 tok/s decode.

### Agentic coding (5 local tasks x 2, OpenCode client)

These are a private harness's own tasks (code review, bug fix, test generation, repo exploration, and a harder fix), so the scores are only comparable within this table.

| Backend (Qwen4 IQ4_XS unless noted) | Mean score | Wall time for 10 tasks |
| --- | ---: | ---: |
| Strata | 0.87 | 8 min |
| llama.cpp | 0.80 | 30 min |
| llama.cpp, UD-IQ3_XXS | 0.87 | 12 min |

On both backends, Qwen4 sometimes keeps calling tools after it already has the answer until the 80-step cap is reached: 2 of 10 tasks on Strata and 3 of 10 on llama.cpp.

## Notes

- `strata launch --family qwen4-35b-a3b --model ud-iq4_xs` did not reuse the `--gguf-dir` install. It started downloading
  32.9 GB again, so the server was started from the run config instead: `serve/server.py --engine strata --config <run config>`.
- MTP was left off (reported broken on AMD in #7852).
- Not measured: UD-IQ3_XXS on Strata, contexts above 64K, concurrency.
