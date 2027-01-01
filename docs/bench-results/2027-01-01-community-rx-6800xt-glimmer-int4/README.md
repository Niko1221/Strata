# Community benchmark: Radeon RX 6800 XT, Muse Glimmer 1.5 30B

Measured 2027-01-01 by scryingorb. This is a **non-standard direct-engine token-ID community benchmark** with three separate engine launches, not a `strata bench run` standard-v1 result or a quality comparison. It confirms that the published RX 6000 HIP engine can load the official INT4 model and repeatedly complete bounded jobs with 64K configured capacity.

## Hardware and software

- AMD Radeon RX 6800 XT 16 GiB, RDNA2 / gfx1030; Intel Core i5-13600K; 32 GB installed DDR4; Ubuntu 24.04.5 LTS, kernel 7.0.0-31-generic. Persistent USB live system (no internal SSD). PCIe link and power limit not measured.
- Strata release v0.2.47, portable `strata-glimmer` engine 0.1.99, Linux x86_64 HIP RX6000 package; BUILD.json build ID `03bfd7fa6b43+rocm7.14.1-x86_64`. Release artifact SHA-256 `b3ce326781032b42c4d7a99081afe95cdf8a93cb2dba30b75b2f2dfcc7a1c8e7`.
- Headless node; its existing inference process was stopped for each measurement and restored afterward. Normal monitoring and automation services remained enabled; no concurrent GPU inference observed. No clock/power modifications.

## Model and settings

- [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), current repository revision `916bf4e6737f6e99751310a7d4c569f21da516aa` at reporting time. Exact existing file `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15,686,273,440 bytes), SHA-256 verified `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`. Download originally used main; current revision's LFS hash matches the measured file.
- One GPU, 65,536 configured context, KV auto (engine selected global q8_0, sliding-window fp16; SWA ring 4096, no spill), parallel 1, prefill chunk 1024. Drafting and suffix speculation off; temp 0, no image projector. RDNA2 tiled INT8 prompt projections enabled by engine default. No explicit experimental environment overrides.
- Exact launch command, substituting the model path and a fresh results directory per run:

```sh
strata-glimmer --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --ctx 65536 --parallel 1 --kv auto --suffix 0 --prefill-chunk 1024 \
  --jobs jobs.jsonl --jobs-out results --max-tokens 128 --temp 0 --profile
```

## Method and results

Three separate engine launches, one measured job at each prompt length per launch, in order 256, 1024, 4096. The token IDs were prepared with the matching tokenizer from repeated synthetic prose; [jobs.jsonl](jobs.jsonl) contains the exact inputs, verified byte-identical across all three launches (SHA-256 `1ce2ea964ac8736ea47dcc9038c96c20e44a72a627d892b9259aff288d5134dd`). Each requested 128 greedy output tokens; no additional warm-up. Prompt prefix reuse was not independently measured; the direct jobs runner reported the per-job timings below. Load time excluded from each per-job rate; whole engine process elapsed 70.15, 70.16 and 71.15 s.

| Actual prompt tokens | Generated tokens/run | Runs | Prefill tok/s median (min–max) | Decode tok/s median (min–max) |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 128 | 3 | 61.2229 (60.8858–61.5055) | 28.1729 (28.1592–28.1840) |
| 1024 | 128 | 3 | 118.8820 (117.7570–119.3780) | 26.8275 (26.8152–26.8485) |
| 4096 | 128 | 3 | 113.3310 (112.6290–113.8180) | 25.1530 (25.1434–25.1630) |

[results.json](results.json) preserves each unedited job's numeric output and generated token IDs, process-level temperature and memory summaries, and selected engine timing lines. Units: tok/s, seconds, °C and GiB. Peak observed entire-device VRAM use 15.4203 GiB; minimum host MemAvailable 27.6285 GiB; sampled once per second. Across the three runs, highest GPU edge 68°C, junction 88°C, VRAM temperature 70°C, CPU 71°C. No thermal cutoff, OOM, NaN or failed job; all three engine exits 0. TTFT, per-request wall latency, wall power and per-process RSS not measured.

## Correctness and limitations

9/9 jobs completed (each 128 output IDs, no numerical errors flagged). No answer correctness evaluation, tool-call test or long-context needle retrieval was performed. Only 4,096 prompt tokens were actually read in the largest job; the configured 64K window is not evidence of full-window quality. These are three observations per prompt length, not a ranking, model-quality claim or a matched comparison to llama.cpp or other GPUs. The original inference service was restored and verified ready after each launch.

AI assistance: the assistant prepared the isolated benchmark, performed the initial run on the contributor's hardware, and helped aggregate and draft the report. The contributor personally executed the follow-up repeat command from PowerShell and reviewed the resulting measurements with the assistant before approving this report. No engine code changed.
