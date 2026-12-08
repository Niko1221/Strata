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

## The elastic expert pool (0.2.25)

On an NVIDIA card with virtual memory, one slot, the experts live in one virtual address range (`d_sec4`, or the hybrid engine's slot pool) packed in the pack's own order,
the 3x-looped core layers first, the 1x layers last. The global K/V does not reserve its full size up front and does not go to host RAM when the card is short: it grows through
its own virtual memory, and when the card has less than the K/V needs (256 MiB stay free), whole 2 MiB chunks of the coldest experts go to the K/V. An expert that leaves is copied to a
pinned host arena first and then computed by the card itself after a copy-in (the exact lane: the same bits as when it was on the card), staged inside the decode graph; with
`STRATA_INK_EXACT=0` the CPU computes it and the answer can differ in rounding. When the conversation ends the K/V goes back to its start size and the experts return.
Measured against 0.2.24 behaviour (K/V on host RAM), decode tokens per second, drafter off, SQ-10, FP8 K/V: RTX 4060 Ti 16 GB 200K deep 8.3 -> 27.0; RTX 5070 12 GB 128K deep 8.1 -> 42.7,
262K deep 4.1 -> 27.8; short contexts are unchanged. Hybrid loads (the pack does not fit) 4.5 -> 20.5 at 128K, but their prompt processing is not bit-identical to the old placement
(it never was between placements: the batched cold-expert path depends on which experts are cold). Teacher-forced KL at 128K against the all-resident run: 0.0032 for the old placement, 0.0032 for the elastic one (0.0002 between the two).

A live guard (`STRATA_INK_VRAM_GUARD=0` turns it off) watches the card's free memory (on Windows also the other programs' memory through the adapter counters): when another program takes
memory the pool gives experts back to the OS (shed), and when it is given back the experts return. `STRATA_INK_ELASTIC_EXPERTS=0` goes back to one allocation and the old K/V
placement; `STRATA_INK_ELASTIC_MIN_EXP_MIB` (default 1536) is the floor of experts that stay on the card; `STRATA_INK_VRAM_LOW_MIB` / `_HIGH_MIB` (192 / 512) are the guard's watermarks.
RTX 50 16 GB COMPACT, several slots, layer split, AMD and Intel keep their earlier behaviour (see the notes for what is covered).

## The default context is 128K (0.2.25)

A start that names no context gets 128K (131072 tokens) on every machine, 8 GB cards included: where the K/V of 128K does not fit the card it goes to host RAM (2.15 GB at 128K
in FP8, 4.3 GB in FP16), as on a 12 GB card. There is no smaller default for any kind of machine; you change the context in the app (the context choice of the model) or in the TUI
(`strata launch --context 64k`, the Context step), and a context you named or saved in a preset is never changed.

The default steps down only when the load would truly fail at 128K: the K/V of one slot has nowhere to go (not in the card, not in RAM), for example an 8 GB card with 6 GB of RAM.
The line says so (`Context set to 32K because 128K cannot be loaded in this machine's memory ...`). Where 128K loads but part of the model streams from the SSD (a 16 GB Mac) it stays 128K
and the line says what is slow and which size fits. A named or saved context is refused only when the engine could not start it at all, with the number that would fit; one that
loads, slowly, is accepted with the same honest line. Nothing that ran in 0.2.24 is refused.

What 128K costs against 32K: on an Arc A750 8 GB (SQ-10) the K/V takes 4,256 MiB of the card (1,184 MiB at 32K), 70 of 3,072 experts stay on the card (1,180 at 32K), decode is 5% lower
and prompt reading 32% lower; on an RTX 5070 12 GB the K/V is 2,112 MiB of host RAM (528 MiB at 32K) with the same experts on the card.
Each slot reserves the K/V of the whole context, so the number of slots "fit to your card" gives is lower at 128K (a 24 GB card: 1 where 32K gave 2).

## The cold-expert lane (0.2.25)

On a card that cannot hold every expert, the experts that are not on the card are computed either on the CPU where they are, or copied into the card and computed by its kernels (the
exact lane: the same bits as an all-resident run). The start times a short run of decode steps with each lane and keeps the faster one; `STRATA_INK_EXACT=1` or `0` forces a lane.
The probe is noisy, and the old rule kept the CPU lane unless the copy-in lane was 10% faster: on an RTX 5070 12 GB that measured 9.1 against 8.7 ms/token it kept the slower lane
(decode 65-68 tok/s, 34 on a 4K document, against 73 and 56 with the copy-in lane). Now the probe runs three times, alternating the lanes, takes the median of each, and keeps
the exact lane unless the CPU lane is clearly (10%) faster; a tie goes to the exact lane. `STRATA_INK_LANE_PROBE_OLD=1` brings the old rule back.

0.2.26 changed three things after a rented RTX 3070 8 GB (SQ-20, container CPU quota of 15.36 CPUs on 32 visible CPUs) showed the 0.2.25 rule on the edge: the CPU lane read 67 to 72 ms
against 79 ms for the copy-in lane (ratio 0.87 to 0.91 against the 0.9 line), one start in eight crossed it and decoded 11.7 tok/s instead of 16, and the 16 spinning worker threads of the
CPU lane were more than the container's quota allowed. (1) The CPU lane's worker pool stays below the container's CPU quota (one CPU is left for the main thread; a PC without a quota changes
nothing; `STRATA_INK_THREADS` still wins): the same card reads 57 to 63 ms and decodes 18.3 tok/s instead of 16. (2) The rule compares the best of three rounds of each lane (a noisy start only
makes readings slower) and gives three more rounds to a noisy lane. (3) The CPU lane is kept when its time is below 0.95 of the copy-in lane's (0.9 before): the quiet RTX 5070 reads 1.03 to 1.10
and keeps the copy-in lane, the 3070 reads 0.87 to 0.89 and keeps the CPU lane, each with 6 to 10% of room. The engine log now has a second line with all the rounds.

## Settings

`STRATA_HIP_KV_FP8_SMALL=1` (0.2.23) still gives a discrete AMD card of 13 GiB or less the FP8 cache; see [SETTINGS.md](SETTINGS.md).

The measurements are in `phaseA-tests/rel0224/ink-kv/RESULTS.md`: teacher-forced KL against the FP16 cache on 4K, 32K and 128K documents, needles at 32K and 128K, the
FASTQ subset on SQ-20 v2 and speed per card.
