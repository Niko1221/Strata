# Community benchmark: Radeon RX 7800 XT

## Four million generated tokens under real-world agent workloads

Measured on December 27-28, 2026, by Fort-fog.

This observational report documents sustained local inference during
autonomous software development, including coding, terminal operations,
compilation, testing and visual inspection.

It is not a standardized synthetic benchmark.

## Hardware and software

| Component | Configuration |
| --- | --- |
| GPU | AMD Radeon RX 7800 XT, 16 GB |
| Architecture | RDNA3 / gfx1101 |
| CPU | AMD Ryzen 7 5700X |
| RAM | 64 GiB installed, approximately 63 GiB usable |
| OS | Ubuntu 24.04 |
| ROCm | 7.2.4 |
| Backend | HIP |
| PCIe | Gen4 x16, observed |
| Engine | Strata 0.1.76 |
| Control | 0.1.69 |
| Swap | Disabled |

## Model and configuration

| Parameter | Value |
| --- | --- |
| Model | Qwen4-35B-A3B-UD-IQ3_XXS |
| Architecture | qwen4exp_q4_lite |
| PLE | Q8_0 |
| PLE IO | mmap |
| Context limit | 131072 tokens |
| KV cache | FP16 |
| Expert cache | auto |
| Prefill | auto |
| VRAM reserve | 1536 MiB |
| MTP | Enabled |
| Configured spec | 4 |
| Control MTP spec | 3 |
| Spec minimum probability | 0.5 |
| Reasoning effort | High |
| Thinking | On |
| Drafting setting | Off |
| Vision | BF16 projector, CPU, 8 threads |
| Vision output cap | 1024 tokens |
| Parallel requests | 1 |

The model uses a prepared native trunk, a separate Q8_0 PLE,
an expert profile and a separate MTP runtime.

Model repository revisions and model file checksums were not
recorded for this measurement snapshot.

## Results

| Metric | Total | Session 1 | Session 2 |
| --- | ---: | ---: | ---: |
| Recorded requests | 4808 | 2607 | 2201 |
| Generated tokens | 4073402 | 2510027 | 1563375 |
| Successful output tokens | 4070043 | 2506668 | 1563375 |
| Normal completions | 4803 | 2602 | 2201 |
| Client disconnections | 4 | 4 | 0 |
| Errors | 1 | 1 | 0 |
| Weighted decode tok/s | 86.287 | 85.165 | 88.148 |
| Median decode tok/s | 88.5 | 86.7 | 90.7 |
| Minimum decode tok/s | 37.3 | 37.3 | 55.2 |
| Maximum decode tok/s | 127.9 | 127.9 | 124.5 |
| Successful requests >=100 tok/s | 696 | 303 | 393 |
| Cumulative request seconds | 53509 | 33045 | 20464 |

The overall normal completion rate was 99.896%.

The second engine session recorded 2201 normal completions
without a recorded error or client disconnection.

The operator reported 26 agent-side context rotations.

## Long generation

The longest recorded successful request generated 54628 tokens
at a reported decode rate of 105.6 tok/s.

Its reported request duration was 518 seconds.

## Memory and cache observations

| Metric | Observed value |
| --- | --- |
| GPU-cached experts | 4172 |
| GPU expert cache | 5.38 GiB |
| Loaded expert weights in RAM | 13.20 GiB |
| Free VRAM after loading | 1734 MiB |
| Conversation cache, session 1 | 11520 MiB |
| Conversation cache, session 2 | 11008 MiB |
| Observed inference VRAM | Approximately 14.4 GB |
| Observed system RAM usage | Approximately 38.1 GiB |
| Observed prefill peak | 1655 tok/s |

Memory values are startup or monitor snapshots, not measured
maximums across the entire workload.

## Method

Results were extracted from a fixed 53783-line console snapshot.

The workload consisted of ordinary agent requests rather than
fixed prompts or repeated synthetic tasks.

Successful throughput statistics exclude disconnected and
failed requests.

Weighted decode throughput is calculated as:

    sum(output_tokens) / sum(output_tokens / reported_decode_tps)

This estimates cumulative decode time using the engine-reported
rates rather than dividing output tokens by total request latency.

Cumulative request duration is not continuous engine uptime.
Idle periods between requests are excluded.

The two sessions used different conversation-cache allocations.
They are observational results, not a controlled A/B comparison.

The only recorded error coincided with an intentional Ctrl+C
shutdown while a request was active.

## Data

- [Per-request measurements](requests.csv)
- [Aggregate statistics](summary.json)

The CSV contains request indices, session identifiers, generated
token counts, reported durations, decode rates, completion
statuses and expert-cache statistics.

Rates are expressed in tokens per second, durations in seconds
and cache statistics in percent.

Only numerical measurements and completion categories are
published. Private prompts, responses, source code, tool
arguments and original console contents are excluded.

## Correctness and limitations

Actual prompt lengths, per-request reused token counts,
TTFT, peak memory, power limits and standardized correctness
scores were not measured for this report.

Vision and terminal operations were exercised in normal use,
but no controlled correctness score is claimed.

The reported context rotations are operator observations,
not inferred from engine context-size changes.

These measurements characterize this particular hardware,
configuration and workload. They do not establish model
quality or universal performance guarantees.

## Acknowledgements

Thank you to the Strata developers and contributors for
making sustained local AI workloads practical on consumer
AMD hardware.

Peace throughout the world.

— Fort-fog
