# Elastic MTP Drafter KV Cache in `strata-q4-lite`

This guide describes how `strata-q4-lite` wires the MTP drafter's attention KV cache into the shared `KvElastic` virtual memory pool so long-context starts (`128K`–`256K`) map only initial cells upfront and grow on demand during speculative decoding.

## Quick start

Elastic MTP KV is active automatically whenever elastic VRAM mode is enabled (the default on discrete CUDA and ROCm 6+ HIP cards with virtual memory support):

```sh
strata-q4-lite \
  --model Qwen4-35B-A3B-Compact.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf \
  --mtp Qwen4-35B-A3B-MTP.strata \
  --spec 2 --max-ctx 131072 --kv-init-cells 8192
```

To force the previous static `cudaMalloc` allocation for A/B testing or troubleshooting, set `STRATA_Q4_NO_ELASTIC_MTP=1`.

## Options and rollback switch

| Setting | Default | Effect |
| --- | --- | --- |
| `--kv-init-cells N` | `8192` (`1024` under `--parallel > 1`) | Initial KV cells mapped at startup for both the target engine and the MTP drafter (`min(max_ctx, max(256, kv_init_cells))`); under `--parallel > 1`, defaults to `1024` unless set explicitly. |
| `STRATA_Q4_NO_ELASTIC_MTP=1` | off | Rollback switch that disables elastic MTP KV and reverts `Q4Mtp::init` and `q4_mtp_plan` to full-context static allocation. |

- **Graph-safe virtual addresses:** `Q4Mtp::init` binds fixed VMM virtual base pointers via `attn_state_assign_ext` and shares `eo.kv_elastic->source()` (`ChunkPool`), so captured speculative CUDA graphs (`gstep`, `gref`) stay valid across live `kv_el.ensure(...)` expansions.
- **Reserve accounting:** `q4_mtp_plan` sizes upfront KV to `kv_init_cells` while keeping the static `max_ctx`-proportional attention buffers (`385 B/tok`) in the arena reserve, and `eopt.kv_reserve_bytes` reserves the remaining 1-layer elastic growth delta inside `el_experts`.
- **Reset and teardown:** `Q4Mtp::reset()` synchronizes the MTP stream before calling `kv_el.shrink_to_initial()` (on ROCm HIP, `#7884` keeps grown KV chunks mapped for reuse by default unless `STRATA_Q4_ELASTIC_KEEP=0` is set), and `Q4Mtp::destroy()` as well as partial `init` failures release mapped VMM pools cleanly.

## Measurements

> **Measured on:** NVIDIA RTX 5060 Ti 16 GiB (`sm_120a`), Linux x86_64, CUDA 13.5, `Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-MTP.strata`, Strata `0.2.28`, `--kv fp16 --spec 2 --temp 0 --seed 42 --vram-reserve 1800 --max-tokens 256`.

| Context & Mode | Static MTP KV Upfront | Elastic MTP KV Upfront | Decode Speed & Parity |
| --- | :---: | :---: | --- |
| `128K --spec 2` (`--kv-init-cells 8192`) | `433 MiB` | `193 MiB` (`-240 MiB`) | `126.28 tok/s` (`1 / 1 IDENTICAL`) |
| `128K` live growth (`--kv-init-cells 256 --gen 320`) | `433 MiB` | `4 / 256 MiB` -> grows live in-graph | `124.89 tok/s` (`1 / 1 IDENTICAL`) |
| `256K --spec 2` (`--kv-init-cells 8192`) | `737 MiB` | `241 MiB` (`-496 MiB`) | `109.71 tok/s` (`1 / 1 IDENTICAL`) |

Note: raw `strata-q4-lite` defaults to `--kv fp16` (`2048 B/cell`), whereas `strata launch` passes `--kv int8` (`1056 B/cell`), which roughly halves both the MTP KV footprint and the upfront savings.

## Limits

- Only active when the target engine runs in elastic VMM mode (`eo.kv_elastic != nullptr`); static-KV runs, unified-memory/integrated GPUs under auto mode, and drivers without CUDA or ROCm 6+ HIP VMM support fall back transparently to static allocation.
