# Strata standard benchmark: NVIDIA GeForce RTX 3060

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261206T233003Z-f27198bd`, started 2026-12-06T23:30:03Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Operator-verified physical hardware and GPU limits

| Component | Configuration |
| --- | --- |
| Physical host | HPE ProLiant DL380 Gen9, Proxmox/KVM |
| Physical processors | 2 × Intel Xeon E5-2660 v4 @ 2.00 GHz; 28 physical cores / 56 hardware threads total |
| Host RAM | 128 GiB nominal; 135,015,075,840 bytes usable by the hypervisor |
| Guest CPU | 52 vCPUs, presented as 2 sockets × 26 virtual cores, one thread per virtual core; these are not 52 physical cores |
| Guest RAM | 112 GiB allocated; 118,173,175,808 bytes visible to Linux |
| GPU | NVIDIA GeForce RTX 3060 12 GB, PCI passthrough, PCIe 3.0 ×8 |
| GPU power limit | **101 W**, compared with a reported default of 170 W (maximum 187 W) |
| GPU graphics-clock lock | **210–1500 MHz**, set with `nvidia-smi -lgc 210,1500` |
| GPU memory-clock lock | No explicit memory-clock lock in the inspected service |
| Model storage | 480 GB physical SATA SSD; model files on a 180 GiB virtual disk backed by thin LVM |

The power/clock service was active from 2026-12-06 19:30:32 UTC, before this run, and its configuration was inspected after the run. Its relevant commands are `nvidia-smi -pm 1`, `nvidia-smi -pl 101`, and `nvidia-smi -lgc 210,1500`. These are **configured limits**, not measured sustained clocks or average power. Actual clocks, average/peak GPU power and benchmark peak temperature were **not measured**. The GPU can run below 1500 MHz. No idle clock reading is presented as an inference clock.

The runner sees a QEMU disk and labels it HDD; the underlying medium is the SATA SSD above. It also sees the virtual CPU topology. The raw automatically detected hardware fields in `results.json` are preserved, with these clarifications under `extensions.operator_hardware`. The engine startup probe measured 5.8 GB/s host-to-device transfer; this is a startup probe, not a separate comprehensive PCIe benchmark.

## Effective configuration and evidence

The [sanitized engine log](engine-log-excerpt.txt) includes the effective command line and all benchmark request timing lines from this engine session. The engine used `--max-context 65536 --kv int8 --ple-io ram --kv-resident 32768 --expert-cache auto --prefill auto --draft dflash2 --draft-fallback none --spec 6 --draft-conf 0.8 --conversation-cache-mib 28160`, with vision enabled and the Unsloth UD-IQ4_XS native pack. No MTP model was loaded. The log records 32 pool workers plus the host participant and 1,906 expert-cache slots. Auto-selected engine behavior and warnings are retained in the log; no tuning was changed after the measurement.

`config.json` is the runner's original API-observed configuration. Its null engine-options field is not evidence of default launch flags: use the effective command in the engine log. [SHA256SUMS](SHA256SUMS) covers the final public artifacts. Private host names, home directories and addresses were removed from the published log; no model weights or packs are included.

This is **draft pilot data on a custom configuration**, not an approved or independently replicated standard score. Required warmup, all nine performance requests and all twelve sanity checks ran; optional concurrency was not requested. Six performance responses and the warmup reached their output caps. All twelve sanity checks passed. The server records one pre-run request; the engine was restarted before preparation, but this is not a claim of a pristine zero-request state or cold-cache inference. Model/source/tokenizer revision and other unavailable fields remain null with the runner's missing-value explanations. Hashing and model loading are outside the 464.941-second required-suite duration; observed model load was 198.07 seconds.

The report was prepared with AI assistance from actual local runner outputs and operator hardware inspection. All request records and measured performance values are unchanged.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060 (12.0 GiB dedicated)
- CPU: Intel(R) Xeon(R) CPU E5-2660 v4 @ 2.00GHz; RAM: 110.1 GiB
- Storage of the model files: hdd QEMU HARDDISK (unknown)
- OS: Ubuntu 24.04.5 LTS 6.8.0-151-generic; drivers: gpu-driver 595.99.02; runtime: cuda 13.2
- Strata commit: `b28ca95e3e6847f2d5e317994f253b66716deeaa`; engine 0.1.69; release build
- Background work: Proxmox hypervisor and ordinary monitoring/web front ends running; no other generation intentionally started.

## Model and configuration

- Model: qwen3.8-flash-next-unsloth-ud-iq4_xs; quantization UD-IQ4_XS; revision not measured; source revision not measured
- Files: `Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf` `5ce89370720f8bf9...`; `Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf` `577a38a2392b40ca...`; `Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf` `d4634e6d84f0ebb0...`
- Track: **custom** (Installed Strata release; Unsloth UD-IQ4_XS; 64K context; 101W GPU power limit; Proxmox VM with 112 GiB allocated; PCIe 3.0 x8 host slot. Fresh engine.)
- Context 65536 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 7 min 44 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 30.3 (29.6-31.9) n=3 | 1.93 (1.35-2.11) n=3 | 6.09 (3.94-7.99) n=3 | 13.6 (13.0-18.1) n=3 | 0/3 |
| prompt-4k | 467.1 (316.1-485.7) n=3 | 26.5 (26.2-29.7) n=3 | 8.83 (8.50-13.02) n=3 | 20.63 (20.63-20.63) n=1 | 28.1 (25.7-32.5) n=3 | 3/3 |
| prompt-16k | 430.3 (418.9-432.7) n=3 | 29.0 (28.2-30.3) n=3 | 38.16 (37.96-39.21) n=3 | 52.57 (49.32-55.82) n=2 | 56.0 (55.0-56.8) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 3 | 6 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **12 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | pass | the expected JSON value |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | pass | the expected JSON value |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered 1 request(s) before this run.
