# M2 Max 32 GiB: Compact prefill with the opt-in simdgroup kernels

Measured on December 19, 2026 by [hayashikentaro](https://github.com/hayashikentaro). This compares two configurations of the same official Metal engine on a Mac Studio. The three environment switches used in the second configuration enable the existing simdgroup prompt kernels with high/low activation components and retain the existing decode path.

This is a community A/B measurement using a custom workload, recorded under the [community measurement guide](../../COMMUNITY_BENCHMARKS.md). The [standard protocol](../../BENCHMARK_PROTOCOL.md) is still a draft. This report uses the custom-workload option of the community guide.

## Hardware and software

- Mac Studio, Apple M2 Max, 32 GiB unified memory, internal SSD.
- macOS 27.3 (26C62). Metal, Apple driver supplied by macOS.
- Official release v0.2.34, engine 0.1.84, q4_lite geometry, release package build ID `9ea17bd06309+metal`. Both configurations use the same unmodified binary. The base source tag points to `eb6613fa60b2cf8ce565bd240950988ff67baf22`.
- Existing Terminal Control/API version 0.1.80.
- GUI logged out, one inference request at a time. Other background services and system power limits were not measured. No active additional model server was running.

## Model and configuration

The existing Qwen4-35B-A3B Compact .strata model, PLE Q4 and MTP draft layer were shared by both configurations. Vision disabled. These files were downloaded and converted using the Strata Terminal on December 15, 2026. Recorded download SHA-256 values:

| File | SHA-256 |
| --- | --- |
| Qwen4-35B-A3B-Compact.strata | `8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7` |
| Qwen4-35B-A3B-PLE-Q4.gguf | `2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60` |
| Qwen4-35B-A3B-MTP.strata | `33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248` |

The model is resident (Metal SSD streaming disabled), context 32,768, Metal's native KV layout, expert cache 64, prefill auto (2048-token chunks), MTP spec 2, the existing neutral expert profile, and the same existing draft runtime. Adaptive draft costs are enabled and the existing cost file is retained for both configurations.

To try the second configuration, add these three keys to the existing run configuration's `env` object:

```json
{
  "Q4M_PF_SG": "1",
  "Q4M_PF_HL": "1",
  "Q4M_DECODE_TILED": "0"
}
```

The baseline omits these keys. For both configurations, `STRATA_METAL_STREAM=0`, `STRATA_HC_Q8=0`, and `STRATA_PREFILL_CPU_SHARE=0`. The broad `STRATA_Q4_ARCH` and `STRATA_KQP_METAL` switches are unset. See [configurations.json](configurations.json) for the sanitized actual server configurations, with machine-specific paths replaced by `<HOME>`. The engine's startup arguments and timings are in [engine-log-excerpt.txt](engine-log-excerpt.txt).

## Method

Run sequentially against each configuration, after model load:

```bash
python3 bench.py baseline 3 50 8900 > baseline.jsonl
python3 quality.py > baseline-quality.jsonl
# Restart the server with the three environment keys above.
python3 bench.py simdgroup 3 50 8900 > simdgroup.jsonl
python3 quality.py > simdgroup-quality.jsonl
```

[bench.py](bench.py) is the custom client used for the measurements. It warms up with two distinct prompts, then sends three fresh short prompts and three longer synthetic prompts, with temperature 0, thinking off and an output cap of 512 tokens. The longer prompts contain repeated English words and a Japanese generation instruction. Each request carries a distinct initial tag. Actual prompt token counts and cached-token counts are recorded by the server. The requests are sequential and not interleaved across configurations.

Client TTFT is the monotonic time from sending the request to receiving the first non-empty answer-text delta. Client decode throughput is (completion tokens minus one) divided by elapsed time after that first delta. The engine's own prefill and decode timings are logged separately. Model load is excluded. The benchmark measures speed on synthetic prompts. [quality.py](quality.py) separately sends Japanese, Python, arithmetic and synthetic tool-call requests, with High thinking on two of the requests.

## Results

Medians and ranges from three requests per workload and configuration. All requests below had zero reused prompt tokens.

| Configuration | Actual prompt tokens | Generated tokens (range) | Runs | Engine prefill tok/s, median (range) | Engine decode tok/s, median (range) | Client TTFT seconds, median (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 88 | 458–512 | 3 | 124.0 (118.8–130.0) | 54.8 (54.5–55.8) | 0.73 (0.70–0.76) |
| Simdgroup hi/lo | 88 | 336–512 | 3 | 128.3 (99.7–145.0) | 55.6 (54.7–55.8) | 0.71 (0.63–0.90) |
| Baseline | 8,940 | 512 | 3 | 274.3 (274.2–274.7) | 53.1 (53.0–54.0) | 32.62 (32.57–32.63) |
| Simdgroup hi/lo | 8,940 | 512 | 3 | 465.3 (464.9–465.9) | 53.4 (51.9–53.7) | 19.24 (19.22–19.26) |

On the 8,940-token workload, prefill throughput increased about 70% and time to first token decreased about 41%. Decode throughput was similar. All 12 timed requests completed. See the individual results and output text in [baseline.jsonl](baseline.jsonl) and [simdgroup.jsonl](simdgroup.jsonl).

The engine reported 4,583 MiB free VRAM after loading in both configurations. The auto-sized conversation cache was 1,792 MiB in the baseline and 6,400 MiB in the second configuration, reflecting different available RAM at startup. All benchmark requests reported zero reused tokens. The baseline started without a matching draft cost table and the second configuration started with 13 recorded requests. This is a sequential A/B, so adaptive costs and system memory state are possible confounders. System swap usage is recorded per request in the JSONL files; peak process memory and swapout counters were not recorded in this specific A/B.

## Correctness and limits

The results of the five API checks are included in [baseline-quality.jsonl](baseline-quality.jsonl) and [simdgroup-quality.jsonl](simdgroup-quality.jsonl). All completed. Both configurations produced the integer-square Python function, the requested synthetic weather function call with Tokyo as its argument, and correct arithmetic (3 and 6 apples remaining). Both produced a Japanese-only answer to the High-thinking short Japanese question. Both also inserted the English word "gradually" in the thinking-off short Japanese answer. In the six timed benchmark responses per configuration, a simple ASCII word scan found words of three or more letters in one baseline output and three simdgroup outputs. The generated text is included for inspection. Output text and length can differ across configurations.

This report covers one M2 Max and one Compact model, 32K context, single-request operation, existing release binary and synthetic prompts. The numerical paths with high/low FP16 activations can round differently. Comprehensive quality, bit-exact parity, other model tiers, other Macs, concurrency and other backends remain untested in this independent A/B. The settings are an opt-in recipe for users who wish to test this configuration locally. Related discussion: [#9260](https://github.com/Niko1221/Strata/pull/9260#issuecomment-7849313001) and [#8199](https://github.com/Niko1221/Strata/pull/8199#issuecomment-7849313543). This measurement uses the official binary throughout.
