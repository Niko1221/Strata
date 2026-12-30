# Glimmer on a GeForce RTX 4070 Ti and RTX 2080 Ti

Custom community benchmark, 2026-12-23. The contributor ran the synthetic benchmark locally with assistance from OpenAI Codex. See [the 32k mixed GPU measurements](MIXED.md) for two manual ABBA sequences. One synthetic warehouse log and six follow-ups. This measures prefix reuse in a single session. The questions are deliberately short and responses include reasoning.

## Hardware and software

Intel Core i7-13700K, 62 GiB visible RAM, Debian 13, driver 615.71.09, CUDA 13.1. GPU 0 was a 12 GiB RTX 4070 Ti at PCIe 4.0 x16 with a 285 W limit. GPU 1 was a 22 GiB RTX 2080 Ti at PCIe 3.0 x4 with a 260 W limit. Storage used NTFS, drive throughput unmeasured. No other CUDA compute clients were detected at launch. During a separate automated run one snapshot showed 9,823 and 14,548 MiB used respectively, including other system allocations. Peak memory was not measured.

## Model and configuration

Unmodified Strata 715c2c3b1d19d4b87b1a930e20a3286d25765d11 (v0.2.40), matching Python server and local source build. AtomicChat Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf with dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf and mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf. Weight revisions unavailable. No images were sent. Elastic Q8_0 global KV, FP16 sliding window, 2048 prefill chunk, one slot, GPU selector, native suffix enabled. No calibration or speed projection.

```sh
cmake -G Ninja -S engine/src/glimmer -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES='75;89' -DSTRATA_BUILD_TESTS=ON
cmake --build build -j5
```

The server launched the engine with these arguments.

```sh
build/strata-glimmer --serve --model "$MODEL" --gpus 2 --ctx 458752 --parallel 1 --kv q8_0 --elastic 1 --mmproj "$MMPROJ" --vision-mode gpu --draft "$DRAFT" --split-layer 16 --draft-k 8 --host-selector 0
```

## Method

Start the local Strata API on 127.0.0.1:19873. Warm up once with "What is 23 plus 48? Output the integer only." at temperature zero, low reasoning and a 96 token cap. Run `python3 agent.py replay.jsonl` with Python 3.13 and requests. The [script](agent.py) uses seed 214, fits the prompt via /tokenize and inserts seals at 5%, 50% and 95% by line number. Each turn carries the actual prior messages forward. Temperature zero, low reasoning, 156 tokens maximum. No private messages or tools. Timing excludes loading, warm-up and prompt sizing. The client timeout was 2,700 seconds.

## Results

Each entry is a median with the range in parentheses. Prompt and decode rates use the reported phase timings. Client seconds include the whole non-streaming HTTP request. TTFT was not measured. See [all seven requests](results.jsonl) for phase times in milliseconds and actual token counts.

| Turn | Prompt tokens | Reused | Fresh | Generated | Prompt tok/s | Decode tok/s | Seconds | Exact answers |
|---|---|---|---|---|---|---|---|---|
| Initial | 132670 | 138 | 132532 | 64 | 88.8 | 10.8 | 1498.85 | 1/1 |
| Follow-ups | 133039 (132778 to 133294) | 132994 (132733 to 133249) | 45 | 58 (58 to 64) | 47.5 (47.3 to 47.7) | 10.25 (7 to 14.2) | 6.7915 (5.223 to 9.491) | 6/6 |

## Correctness and limitations

Answers were compared with the requested seal after trimming outer whitespace. Later turns can reuse answers already mentioned. This is a cache workload with three distinct seals and one long input with repeated lookups. The warm-up can leave a shared template prefix. No concurrency, full-window fill, tool execution or cross-session restore was measured.

OpenAI Codex helped design, run and document the benchmark.
