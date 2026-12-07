# Same-machine reference: patched llama.cpp (not Strata)

These runs are **not Strata results.** They measure a patched llama.cpp server on the same laptop, on the same day
(2026-12-07, right after the Strata run in the parent folder), with the same background load and the same
`tools/strata_bench.py` suite. They exist only as a reference point for the parent report.

## What ran

- llama.cpp b13004 (commit `71e3b4f`) plus our hybrid-MoE patch, built locally with MSVC and CUDA 13.0 for sm_120.
  The patch is not published at the time of this report. It adds a `CUDA0_HYB` buffer type for the experts: a VRAM
  slot cache holds the hot experts and computes them on the GPU, and 8 CPU threads compute the misses from a capped
  RAM expert cache filled from the GGUF. The slot cache is pre-filled from expert usage counts measured with
  llama.cpp's route-stats tool.
- Same GGUF files as the Strata run (Unsloth UD-IQ4_XS, 2 shards), 64K context.
- Command (the `GGML_HYB_HOST_WS_MIB` RAM budget is the only difference between the two runs):

  ```text
  GGML_HYB_HOST_WS_MIB=2048 (run 1) or 6430 (run 2, about the 6.28 GiB Strata chose)  GGML_CUDA_GRAPH_CHUNK_SIZE=64
  llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on -c 65536 -ctk q8_0 -ctv q8_0
               -np 1 --jinja --cache-ram 0 --host 127.0.0.1 --port 8080 -ot exps=CUDA0_HYB -t 4 -C 0xFFFF0000
               -b 2048 -ub 1024 -bs --spec-type draft-mtp --spec-draft-n-max 1
  ```

- VRAM expert cache: 1,360 slots (2,280 MiB) in both runs. MTP drafts: 925 of 1,072 accepted in run 1.

## How it was measured

`strata_bench.py` refuses a server whose `/health` does not say `service: strata`. `bench_other_server.py` replaces
that one check and calls the tool's `main()` unchanged, so the prompts, runs and timing fields are the tool's.
Speeds are llama.cpp's own `timings` (`prompt_per_second`, `predicted_per_second`). We checked that thinking was off
(the request sends `chat_template_kwargs.enable_thinking=false`; a test request returned no `reasoning_content`).

```text
python bench_other_server.py <strata>/tools --url http://127.0.0.1:8080 --out DIR
```

The tool-written README of these runs is not included, because it describes the server as Strata.

## Files

- `results-ram2048.json`, `results-ram6430.json`: the tool's raw results (every request).
- `memory-samples-ram2048.csv`, `memory-samples-ram6430.csv`: the same sampler as the parent folder, for
  `llama-server.exe`.

## Known differences in the data

- **Agent cache hit %:** llama-server does not return `usage.prompt_tokens`, so the tool's summary prints a
  meaningless 1,983,200 %. The per-turn `reused_tokens` and `read_tokens` are correct. Recomputed as
  reused / (reused + read) over the follow-up turns: 70.74, 70.74, 70.74 % (run 1) and 70.73, 70.74, 70.74 % (run 2).
  The same formula gives 70.83, 70.73, 70.74 % for the Strata run.
- **Fresh prompts:** the two servers apply their own chat templates, so the same request has a different length.
  llama.cpp: 3,950 tokens at "4K" and 15,727 at "16K", of which it reuses the 13-token template prefix that comes
  before the tool's unique tag and reads 3,937 / 15,714. Strata: 4,020 / 16,058, 0 reused.
- Each configuration ran once (3 runs per test inside the suite). Run 2 is slower than run 1 on every test. The
  larger RAM cache did not help on this machine.
