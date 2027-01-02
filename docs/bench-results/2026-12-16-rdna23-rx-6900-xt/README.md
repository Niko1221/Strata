# `STRATA_RDNA23=1` on two RX 6900 XT (gfx1030), 2026-12-16

What `STRATA_RDNA23=1` does on the RX 6900 XT once the card guard takes it. One binary, one config, only the environment variable
changes.

- **Hardware:** 2x RX 6900 XT (Navi 21, gfx1030, 80 CUs, 16 GB; HIP reports `multiProcessorCount` 40), each PCIe 4.0 x8; Ryzen 5 5600X
  (Zen 3, AVX2, no AVX-512); 128 GB DDR4-3200; Ubuntu 26.04, kernel 7.0.0-48, ROCm 10.0.
- **Engine:** main `51c71e19b` + this PR, `-DSTRATA_GEOMETRY=q4_lite`, HIP, `gfx1030`. Environment besides the arm: `STRATA_ROCBLAS_TUNING`,
  `STRATA_HIP_DYNAMIC_QUEUES=1`, `STRATA_IO_THREADS=128`. The RDNA2 perf preset (default on gfx1030) is on in every arm.
- **Model:** Qwen4-35B-A3B, Unsloth UD-IQ4_XS (IQ4_XS gate/up, Q4_K down), MTP head, two cards with a layer split 20 / 20, every expert resident,
  `--kv int8 --spec 3 --prefill 16384 --prefill-pipe 1600 --pipeline-windows 2`, one slot.
- **Load:** one warm-up, then per launch 4K / 8K / 16K / 32K prompt reads twice (fresh nonce, no cache hit, temperature 0), three 512-token
  decodes, two fixed prompts decoded greedily for 128 tokens. A cold launch per arm, in the order default, rdna23 x5, then rdna23_exact x2.

## Prompt read (tok/s, median; default and rdna23 n = 10, exact n = 4)

| prompt | default | `STRATA_RDNA23=1` | change (10 pairs, min to max) | `+ STRATA_RDNA23_EXACT=1` |
|---|--:|--:|--:|--:|
| 4K | 1,198 | 2,441 | **+103.9%** (+103.1 to +105.3) | 1,136 (-5.1%) |
| 8K | 1,544 | 2,685 | **+74.0%** (+73.4 to +75.3) | 1,458 (-5.5%) |
| 16K | 1,770 | 2,709 | **+53.0%** (+52.5 to +54.0) | 1,659 (-6.2%) |
| 32K | 2,051 | 3,079 | **+50.2%** (+49.6 to +50.5) | 1,910 (-6.9%) |

The engine's own line says where it comes from: default and exact print `prompt kernels: every chunk runs 40 of 40 layers on the FP16
path`, rdna23 prints `... on the int8 kernels`. On this file the default path keeps every expert on FP16 (Q4_K down is not an int8 down type
there), and RDNA23's q4 opt opens the int8 expert kernels. So the gain is the lossy part; EXACT turns it off and what remains is slower than
the default on this two-card layer split.

## Decode (tok/s, 512 tokens, median)

| prompt | default (n = 5) | rdna23 (n = 5) | exact (n = 2) |
|---|--:|--:|--:|
| Python LRU cache | 185.6 | 197.1 (+6.2%) | 180.4 |
| Chinese essay | 127.3 | 128.5 (+0.9%) | 136.5 |
| MoE routing, English | 165.3 | 171.8 (+3.9%) | 166.2 |

## Quality

Teacher-forced NLL of the original text (8 chats, 4,042 scored tokens, `STRATA_LOGPOS`), same binary:

| arm | NLL | against default | tokens better / worse |
|---|--:|--:|--:|
| default | 4.3580 | | |
| rdna23 | 4.3733 | +0.0153 (standard error 0.0190) | 1,936 / 2,089 |
| rdna23_exact | 4.3714 | +0.0134 (standard error 0.0191) | 1,881 / 2,144 |

Neither is told apart from the default at this size. A 12-question sanity set under rdna23: 11 of 12; the miss wraps a correct JSON answer in
a code fence.

Greedy texts: each arm repeats its own text on every launch. rdna23 differs from default on all five fixed prompts (expected). **exact
matches default on one of five** (the 8K one), so on this setup EXACT is not "the same greedy answers" as the default path.

## Stability and what the guard printed

12 launches, 0 stalls, 0 memory faults, no `refused` line. Under rdna23 the log shows `STRATA_MMQ_TIER_SORT=1`, the page-cache give-back and
no PCIe probe, plus one warning: `STRATA_HC_REQ8 does not support a layer split yet - the BF16 projections are used`.

## Not measured

One card; the `strata-q4-lite` binary (its own guard in `q4_rdna23.cu` is unchanged); Windows (the 80-CU count is in the guard from the
card's specification, not from a Windows run); a host with AVX-512; any model but Qwen4-35B-A3B UD-IQ4_XS.

`runs.csv` has every request.
