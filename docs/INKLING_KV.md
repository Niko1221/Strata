# Inkling-2-Mini: the K/V cache type (`--kv`)

Since 0.2.24 the conversation memory (the K/V cache) of Inkling-2-Mini is stored as **FP8** by default, on every card and at every `--parallel`.
Before, it was FP16 below 16 slots and FP8 only when many slots ran or a small card needed it; each backend had its own rule. Now one rule
(`engine/include/strata/core/ink_kv_rule.hpp`, unit-tested in `engine/tests/core/ink_kv_rule_test.cpp`) is called by every backend.

| `--kv` | What is stored | Where it exists |
|---|---|---|
| `auto` (default) | FP8 where the backend can store it, FP16 where it cannot | all |
| `fp8` | E4M3, one scale per position and head, half the bytes of FP16 | CUDA, HIP, SYCL; Metal (the M5 Max fast set picks it by itself, `--kv fp8` gives it on any Metal GPU) |
| `fp16` | the lossless cache | all |
| `k8v8` | int8 K and int8 V, per-64 scales; the same bytes as FP8 | CUDA, CPU (HIP, SYCL and Metal refuse it; the launcher turns it into `fp8`) |
| `k8v4` | int8 K and 4-bit V | CUDA, CPU (opt-in only: its KL is ten times FP8's) |

An explicit `--kv` always wins. `k8v8` and `k8v4` are never chosen by `auto`.

Where `auto` is FP16 the start-up line says why. Metal keeps FP16 by default outside the M5 Max fast set: there FP8 halves the K/V but costs about 10 to 12% decode at 4K to 16K
context on an M5 Max (unified memory: the saving matters only when memory is tight), so it is a choice (`--kv fp8`), not the default. SYCL also keeps FP16 by default
until the Arc A750 / B70 numbers are in; `--kv fp8` is available there.

## The start-up line

The engine prints one line when it picks the type:

```
[kv] cuda: K/V cache fp8 (auto: default)
[kv] cuda: K/V cache fp16 (--kv given)
[kv] metal: K/V cache fp16 (auto: Metal keeps FP16 K/V by default outside the M5 Max fast set (--kv fp8 halves it, decode -10 to -12% at 4K-16K))
```

The launcher writes no `--kv` unless you ask for one (`strata launch --kv fp16` for the lossless cache), so the engine's rule decides. The memory plan
(`strata_control/inkling_fit.py`, `auto_fp8_kv`) sizes the cache the same way: FP8 (16 KiB a token over the 8 global visits) except on SYCL and Metal (FP16, 32 KiB).

## What it costs and what it saves

The measurements are in `phaseA-tests/rel0224/ink-kv/RESULTS.md`: teacher-forced KL against the FP16 cache on 4K, 32K and 128K documents (CUDA, HIP, SYCL),
needles at 32K and 128K, the quality suites (FASTQ subset on SQ-20 v2) and speed per card. In short: KL 0.005 and top-1 95-98% against FP16 on every card
measured; the needle misses are the same with FP16; the cache is half the size, so a 16 GB card keeps more of it in VRAM.

## Retired setting

`STRATA_HIP_KV_FP8_SMALL` (0.2.23: gave the 8 / 10 / 12 GB HIP cards the FP8 cache) is retired: FP8 is the default on every HIP card now.
