# Inkling-2-Mini: the K/V cache type (`--kv`)

The conversation memory (the K/V cache) of Inkling-2-Mini is stored as FP16, FP8 (half the bytes) or, on request, int8 / 4-bit. `--kv auto` (the default) decides by backend; one rule
(`engine/include/strata/core/ink_kv_rule.hpp`, unit-tested in `engine/tests/core/ink_kv_rule_test.cpp`) is called by every backend, and every backend prints one start-up line with the choice and the reason.

| Backend | `--kv auto` (0.2.24) | Why |
|---|---|---|
| CUDA (NVIDIA) | **FP8** on every card and slot count | KL 0.005 against FP16, top-1 95 to 98%, same needle results and quality suites; half the bytes (a 16 GB card keeps more of the cache in VRAM: 32K decode x2.5 on an A4000, 64 slots +24 to +27% on a 5070 / 5060 Ti); at most 1 to 3% slower on cards without native FP8 (RTX A6000) |
| HIP (AMD) | FP16; FP8 from 16 slots on a card of 36 GiB or less (the 0.2.23 rule, unchanged) | FP8 is slower on the Radeon AI PRO R9700: decode -7% at 4K and -17% at 32K, prefill -8% at 32K |
| Metal (Mac) | FP16 (the opt-in M5 Max fast set keeps the FP8 it picks) | FP8 on an M5 Max halves the K/V but costs 10 to 12% decode at 4K to 16K |
| SYCL (Intel) | see the A750 line of `phaseA-tests/rel0224/ink-kv/RESULTS.md` | |

| `--kv` | What is stored | Where it exists |
|---|---|---|
| `auto` | per the table above | all |
| `fp8` | E4M3, one scale per position and head, half the bytes of FP16 | CUDA, HIP, SYCL, Metal (#6983) |
| `fp16` | the lossless cache | all |
| `k8v8` | int8 K and int8 V, per-64 scales; the bytes of FP8 | CUDA, CPU (HIP, SYCL and Metal refuse it; the launcher turns it into `fp8`) |
| `k8v4` | int8 K and 4-bit V | CUDA, CPU; opt-in only: its KL is ten times FP8's |

An explicit `--kv` always wins. `k8v8` and `k8v4` are never chosen by `auto`.

## The start-up line

```
[kv] cuda: K/V cache fp8 (auto: default)
[kv] cuda: K/V cache fp16 (--kv given)
[kv] hip: K/V cache fp16 (auto: AMD default: FP16 (FP8 from 16 slots on a card of 36 GiB or less; --kv fp8 asks for it))
[kv] hip: K/V cache fp8 (auto: --parallel 32 >= 16)
[kv] metal: K/V cache fp16 (auto: Mac default)
```

The launcher writes no `--kv` unless you ask for one (`strata launch --kv fp16` or `--kv fp8`), so the engine's rule decides. The memory plan
(`strata_control/inkling_fit.py`, `auto_fp8_kv`) sizes the cache the same way: FP8 (16 KiB a token over the 8 global visits) on CUDA, FP16 (32 KiB) on Metal and SYCL,
the 0.2.23 rule on HIP.

## Long contexts on a card with little room (0.2.24, #6770)

With one request slot on one NVIDIA card, the K/V of the 8 global layers (and the drafter's context) is an address range for the whole context, and the video memory behind it is
mapped as the context grows: nothing is copied. Before, a growth step made a new, larger buffer, copied and freed the old one, so the card needed one old buffer extra and a long
request stopped 1.2 to 1.8 GB short of the context that had been planned ("VRAM exhausted growing elastic global KV cache", 503). Now:

- growth reaches the planned context with every free byte (256 MiB stay free); the log says `Elastic global KV grown (virtual memory, no copy)`;
- once the drafter has taken its memory, the start sets the context to what the card really holds (`max_ctx A -> B`), never above what you asked for with `--max-context`, so a
  default start does not plan more than fits (and an over-careful plan is raised to what fits);
- `--kv-prealloc` (or `STRATA_INK_KV_PREALLOC=1`) maps the whole context the card holds at start-up (at most `--max-context`): nothing grows while a request runs, and the start
  refuses, with a message, if the mapping fails;
- if the card has less room later (another program took video memory) and `--kv-offload` is `auto`, the rest of the context goes to host RAM; with `--kv-offload off` that one
  request ends with a message that says how much is free and what to do, and the engine stays up;
- several slots, layer split and cards without virtual memory keep the earlier growth; `STRATA_INK_KV_VMM=0` takes it back on any card.

## Settings

`STRATA_HIP_KV_FP8_SMALL=1` (0.2.23) still gives a discrete AMD card of 13 GiB or less the FP8 cache; see [SETTINGS.md](SETTINGS.md).

The measurements are in `phaseA-tests/rel0224/ink-kv/RESULTS.md`: teacher-forced KL against the FP16 cache on 4K, 32K and 128K documents, needles at 32K and 128K, the
FASTQ subset on SQ-20 v2 and speed per card.
