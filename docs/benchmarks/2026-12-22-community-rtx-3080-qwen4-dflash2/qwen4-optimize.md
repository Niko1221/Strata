# Qwen4 decode speed on an RTX 3080 20 GiB

On December 22, 2026, a local CUDA build of Strata decoded **377.34 tokens/s for code**
and **248.37 tokens/s for general questions** with Qwen4-35B-A3B GSQ-RCO Q4_K_S and
DFlash2. All prompts were short (38–55 tokens). The 32,768-token context setting
was the capacity of the server.

## Results from December 22

Rates are in tokens/s. Each row pools five rounds. The median and range describe
individual requests. Prefill counts only freshly read input tokens.

| Workload | Requests | Output tokens | Prefill | Decode | Median decode | Decode range | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 20 | 40,960 | 317.12 | 377.34 | 378.39 | 342.18–411.07 | 76.11% |
| General | 15 | 7,680 | 273.93 | 248.37 | 219.25 | 198.36–383.72 | 59.84% |
| Combined | 35 | 48,640 | 300.54 | 348.75 | 369.57 | 198.36–411.07 | 73.51% |

Code accounted for 84.2% of the output. Use the general row for a workload closer to
short questions. The math prompt reached 355.65–383.72 tokens/s, while the database
and system design prompts stayed between 198.36 and 223.21. The fastest and slowest
code requests both came from the C++ task. Across five rounds the pooled code rate
ranged from 370.77 to 393.78 tokens/s.

The server reused 346 of 1,675 input tokens. Dividing all output tokens by the sum
of the client request times gives **337.78 tokens/s** including prefill and HTTP
overhead. Median request latency was 5.54 s for code and 2.39 s for general questions.

## Repeat measurements on December 23

Pass A repeated the five rounds with the same binary and engine arguments.
All 35 requests reached their output cap in each completed pass.

| Workload | Prefill (tokens/s) | Decode (tokens/s) | Median decode | Decode range | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 321.84 | 382.72 | 379.47 | 350.15–407.17 | 75.38% |
| General | 282.66 | 262.50 | 231.82 | 219.14–395.89 | 61.30% |
| Combined | 306.95 | 356.91 | 373.85 | 219.14–407.17 | 73.15% |

The automatic expert cache held 8,688 slots (13.38 GiB) on December 22 and
8,865 slots (13.65 GiB) on December 23. Both passes reused 346 prompt tokens
across eight requests. The difference between days cannot be attributed to a
specific optimization.

**Pass B failed.** On the same server, the warm-up completed and the first Python
request stopped after 108 tokens. The client received HTTP 503. The engine reported
a launch failure at layer 38. The kernel logged NVIDIA Xid 79 (GPU fell off the bus)
and Xid 154 (reboot required). The cause is unknown. The partial request is in the
[log](engine.txt) and excluded from throughput. The remaining 34 requests did not run.

## Hardware and configuration

- One NVIDIA GeForce RTX 3080 with 20 GiB of VRAM, PCIe 3.0 x16 and a 280 W power limit.
  The desktop shared the GPU. Background load was uncontrolled.
- Intel Xeon E5-2673 v3, 125.7 GiB of usable RAM and NVMe storage. The engine used
  11 expert workers plus the host thread. The BF16 ngram table was in unlocked RAM.
- Ubuntu 24.04.5 LTS, NVIDIA driver 580.196.11 and CUDA 13.0. Strata 0.2.38,
  engine 0.1.90 source tree at `dcdffb052c29d7268b7ada8e3e761ba32f438170`
  with local, uncommitted changes to expert dispatch and verification.
- INT8 KV cache, 4,096 initial KV slots and a 4,096-token prefill chunk.
  DFlash2 used windows of up to eight tokens, a confidence threshold of 0.35
  and the block input tap. MTP, thinking, vision and PCIe calibration were off.

## How to read the numbers

For each workload, divide total generated tokens by total engine decode seconds.
For prefill, divide the sum of input tokens minus reused tokens by total prompt
seconds. Draft acceptance is the fraction of offered draft tokens the engine accepted.
The [request data](requests.csv) and [engine log excerpts](engine.txt) retain slow
requests and cache reuse. See the [method and build details](README.md) for the
prompts, run order, configuration and file hashes.

CUDA reported a 320-bit bus and a maximum memory clock of 9,501 MHz. Double data
rate gives a theoretical 760 GB/s, or about 1.85 GB per output token at the
411.07 tokens/s peak. This is a bandwidth budget estimate. Speculative verification
can share weight reads across tokens, and the CPU also handles expert misses.
Actual memory traffic was unmeasured.

This community test covers a single local build and one client. It cannot establish
a speedup over a release or isolate the effect of an individual setting. It did
not measure long prompts, concurrent clients, time to first token, peak memory,
answer quality or greedy/speculative parity.
