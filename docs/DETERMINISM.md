# Determinism and Equal-Text Promises

Strata separates **speed-first defaults** from **strict repeatability**, so users know exactly when two greedy (`temperature=0`) runs are guaranteed to match token for token and when floating-point rounding order can shift near-tied logits.

## The Three Promises

1. **Same single-chat settings, no drafts, all experts resident on the card:**
   Two starts of the same engine, model file, context, and K/V format with drafting off (`--spec 2 --suffix-draft 0 --lookup-max-t 0`) produce **identical greedy text** across fresh starts and across prefix-cache hits. If they ever diverge, that is a release-blocking bug.
2. **Speculative drafting (`MTP`, `DFlash2`, or prompt lookup):**
   Speculative verification always accepts only tokens that match the verifier's own greedy pick for the exact verification window — **never** an unverified draft token. However, verifying multiple rows in one matrix multiply (`T > 1`) can change floating-point reduction order relative to single-row (`T = 1`) execution on GPU architectures whose batched GEMM kernels accumulate in a different order than their vector kernels. Whether drafts produce **text-identical** greedy output depends on the GPU architecture and drafter (see the honest per-card table below).
3. **Repeatable mode (`--deterministic` or `STRATA_REPEATABLE=1`), including spilled cards:**
   When `--deterministic` (or `STRATA_REPEATABLE=1`) is enabled, Strata enforces one unified repeatable configuration:
   - **64 GPU overflow staging slots** per layer (up from 16, preventing missed experts in a window from silently spilling onto the CPU FP32 path, `#9547`).
   - **Verify windows capped at `<= 8` rows** (`--spec <= 8`, `--lookup-max-t <= 8`) so worst-case missed experts stay inside the 64 GPU overflow slots.
   - **All missed experts computed on the GPU** (`--pcie-frac 1` unless explicitly overridden).
   - **No wall-clock adaptive swaps or residency drift** (`--adapt-swaps 0`, `--adapt-every 0`, `--adapt-async 0`, `STRATA_ADAPT_OVERLAP=0`, `STRATA_ADAPT_FETCH=0`, `STRATA_FS_SLOTS=0`, `STRATA_Q4S_TIER_PCIE=1`) and fixed speculation cost table (`STRATA_SPEC_FIXED=1`).
   - **No CPU prefill split** (`STRATA_PREFILL_CPU_SHARE=0`, overriding `auto` from setup) and **no residency-dependent prefill grouping** (`STRATA_PREFILL_GROUP_GATHER=0`).
   - **Per-request verification counter:** every request logs `cpu_experts=<N>` on stderr and in its `DONE` telemetry line so you can verify `0` CPU expert fallbacks occurred.

   With `--deterministic` (or `STRATA_REPEATABLE=1`), a single chat repeats identically across fresh starts, cache hits, reverse prompt orderings, and spilled expert caches (`cpu_experts=0`). Parallel chats (`--batch N`) can still differ whenever arrival timing changes which chats share a batch window.

## Honest Per-Card Lossless-Drafting Promise Table (Qwen4-35B-A3B)

Status is populated by the 12-prompt equal-text suite (`tools/release_grid/equal_text_suite.py`) with all experts resident on the card (`temperature=0`, 384 tokens, 5-start matrix).

| Card / Class | Architecture | No-Draft Equal Text (2x Start) | Prefix-Cache Hit Equal Text | MTP Drafts Text-Identical | DFlash2 Drafts Text-Identical | Notes |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **RTX 5090 (32 GB)** | NVIDIA `sm_120` (Blackwell) | Yes | Yes | **Yes** (454/454) | Verify per release | Bit-exact verify across `T=1..8` on MTP |
| **RTX 4090 / 40xx (16–24 GB)** | NVIDIA `sm_89` (Ada) | Yes | Yes | **No** (from `T >= 3`) | **No** (from `T >= 3`) | Batched GEMM rounding differs at `T >= 3`; coherent, quality-gated |
| **RTX 3090 / A4000 / 30xx** | NVIDIA `sm_86` (Ampere) | Yes | Yes | **Yes** with `--deterministic` (`12/12` on `A4000`); **No** default (`T > 1`) | **No** (`T > 1` rounding) | `P0 == P1 == P2` bit-exact (`12/12`, `cpu_experts=0`) on `RTX A4000` (resident & spilled 69.3%); default speed mode can shift at near ties |
| **RTX 4070 / 3060 / 12–16 GB (spilled)** | NVIDIA (spilled) | Yes (with `--deterministic`) | Yes (with `--deterministic`) | **No** (without `--deterministic`) | **No** (without `--deterministic`) | `--deterministic` disables adaptive swaps + CPU expert spill (`cpu_experts=0`) for strict cross-order repeatability |
| **Radeon RX 6700 XT / RDNA2** | AMD `gfx103x` | Yes | Yes | **Yes** (12/12) | **No** (RX 6800 XT `#11328`) | RDNA2 scalar/SIMT verify matches across window widths; DFlash2 tracked in `#11328` |
| **Radeon RX 7900 XT/XTX / RDNA3** | AMD `gfx110x` | Yes | Yes | Verify per release | Verify per release | Spilled experts drift without `--deterministic` |
| **Strix Halo (UMA)** | AMD `gfx1151` | Yes | Yes | **No** (from `T >= 6`) | **No** (from `T >= 6`) | WMMA tile rounding shifts at `T >= 6` |
| **Radeon AI PRO R9700 / RX 9070** | AMD `gfx1201` (RDNA4) | Yes | Yes | Verify per release | Verify per release | Tested via `equal_text_suite.py` each release |
| **Intel Arc Pro B70** | Intel `Xe2` (SYCL) | Yes | Yes | **Yes** | **No** | MTP matches; DFlash2 window width shifts at near ties |
| **Apple Silicon (M1–M5)** | Metal | Yes | Yes | Verify per release | Verify per release | Tested via `equal_text_suite.py` each release |

## Reproducing & Testing Locally

Run the standalone 12-prompt equal-text suite against any running Strata server:

```bash
# Part A: resident model, 12 prompts (including rewrite prompt) + cache-hit repeat
python3 tools/release_grid/equal_text_suite.py --url http://127.0.0.1:18500 --label nodraft_run1 --out run1.json
python3 tools/release_grid/equal_text_suite.py --url http://127.0.0.1:18500 --label mtp_run --repeat-cached --out mtp.json
python3 tools/release_grid/equal_text_suite.py --compare run1.json mtp.json

# Prefix-cache bisect protocol (#11593: P, P, Q, P with cached_tokens == 0 verification)
python3 tools/release_grid/equal_text_suite.py --url http://127.0.0.1:18500 --bisect-11593
```

See also [BATCHING.md](BATCHING.md#exactness) for batch-slot exactness details.
