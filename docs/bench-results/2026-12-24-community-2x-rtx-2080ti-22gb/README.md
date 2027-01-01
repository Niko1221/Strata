# Community benchmark on NVIDIA GeForce RTX 2080 Ti (2x, 22 GiB each, memory-modified)

Measured on 2026-12-23 by an internal automation rig. Production configuration only.

## Hardware and software

- GPU and VRAM: 2x NVIDIA GeForce RTX 2080 Ti with 22528 MiB each (44 GiB total; these are 22 GB memory-modified cards — the stock 2080 Ti is 11 GB); selected GPUs: 0,1
- CPU: AMD Ryzen 7 5700G with Radeon Graphics (8 cores, 16 threads); installed RAM: 90 GiB DDR4; storage: model weights on a local mount
- PCIe link: GPU0 Gen1 x16 at idle / Gen3 x16 under load, GPU1 Gen1 x4 at idle (chipset lane) — read under inference load
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-155-generic; driver: 580.196.07; CUDA 13
- Strata: desktop feed 0.2.39/0.2.41; control 0.1.91/0.1.93; q4-lite engine 0.1.89 (release binary)
- Background workloads: none during benchmark windows

## Model and configuration

- Model and quantization: Qwen4-35B-A3B, Unsloth UD-IQ4_XS, DFlash2 drafting (Qwen4-specific drafter), KV int8, context 262144, vision CPU. Launch: systemd unit with profile JSON `strata-qwen4-35b-a3b-ud-iq4_xs-dflash2.json`
- Expert placement: full residency reported by the engine for this pack on 44 GiB

## Method

Internal bench client (HTTP against the running server): three fresh runs per prompt length (1K / 4K / 16K), thinking off, output cap 128, conversation-cache hits checked 0 %, unique word-list prompts. Speeds are the engine's own timings; medians over 3 clean runs. Two sessions (2026-12-23 0.1.91 engine, and 0.1.90 engine run2 same day) — both attached.

## Results

Session 1 (q4-lite 0.1.91):

| Configuration | Actual prompt tokens | Runs | Prompt tok/s median | Decode tok/s median |
| --- | ---: | ---: | --- | --- |
| 1K prompt, fresh | ~1000 | 3 | 1460 | 156 |
| 4K prompt, fresh | ~4100 | 3 | 2013 | 145 |
| 16K prompt, fresh | 16384 | 3 | 3253 | 139 |

Session 2 (q4-lite 0.1.90, same settings, same day):

| Configuration | Prompt tok/s | Decode tok/s |
| --- | --- | --- |
| 1K | 1592 | 153 |
| 4K | 2054 | 143 |
| 16K | 3253 | 142 |

DFlash2 draft acceptance 61–68 % (from earlier internal records at this configuration).

## Correctness and limitations

- Quality probes (three factual questions) passed internally before benchmarking; not attached
- No needle/recall test, no TTFT measurement, no agent-session arm
- The GPUs are 22 GiB memory-modified 2080 Ti cards (aftermarket VRAM expansion); bandwidth is stock (616 GB/s). Anyone comparing with stock 11 GB cards should note the expert residency differs
- Custom internal bench client, not the standard protocol; per-request JSON attached
