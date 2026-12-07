# RX 6800 XT — Qwen4-35B-A3B agent tuning comparison

Measured 2026-12-07. Experimental, agent-only comparison of `spec_min_p` values using a locally patched benchmark harness. These results are not a standard Strata benchmark submission.

## Hardware and software

- GPU: AMD Radeon RX 6800 XT, 16 GiB VRAM
- CPU: Intel Xeon W-2133, 6 cores / 12 threads
- RAM: 62.5 GiB
- OS: Fedora 45, kernel 7.3.6-300.fc45
- Engine: 0.1.75.1, ROCm RX 6000 build
- Model: Qwen4-35B-A3B UD-IQ4_XS
- Context: 262144 tokens; KV cache: INT8
- MTP maximum depth: 3
- PCIe fraction: 0.29
- Thinking: off

## Method

Three agent sessions per configuration. The benchmark used a locally patched copy of `strata_bench.py` to expose `spec_min_p` and `pcie_frac` request parameters. The two configurations differed only in `spec_min_p`.

The agent workload used a system prompt, four tools, and five follow-up turns. Each turn added approximately 1,500 words of project-file content and continued the model's prior conversation. Each turn allowed up to 64 generated tokens. Results below describe follow-up-turn decode performance, not general chat or prefill performance.

## Results

| Setting | Agent follow-up decode tok/s median (range) | Follow-up TTFT median (range) | Cache hit |
| --- | ---: | ---: | ---: |
| `spec_min_p=0.50` | 154.1 (83.8–156.3) | 2.15 s (1.87–2.19) | 70.7% |
| `spec_min_p=0.70` | 145.7 (76.9–151.3) | 2.13 s (1.87–2.18) | 70.8% |

In these runs, `spec_min_p=0.50` produced approximately 5.8% higher median follow-up decode throughput. Cache hit rate and TTFT were similar. This is a result from this workload and hardware, not evidence that the setting is universally optimal.

Raw per-run data:
- [spec_min_p=0.50](spec-min-p-0.5-results.json)
- [spec_min_p=0.70](spec-min-p-0.7-results.json)

## Limitations

- Agent-only comparison; not the full standard benchmark suite.
- The benchmark harness was locally modified and is not included in this report.
- No correctness evaluation was performed.
- GPU driver details, background workload, and power draw were not recorded.
- Only three sessions were measured per setting; results may vary with workload and system state.
