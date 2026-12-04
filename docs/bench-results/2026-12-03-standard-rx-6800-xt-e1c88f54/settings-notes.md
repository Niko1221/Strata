# Settings behind these numbers

`strata bench run` copies the effective engine arguments and the sampling into `config.json`, but not
the run config's `env` block. On this card that block is most of the prompt speed, so it is recorded
here. The lever values below were measured outside the protocol with `bench-prefill/` on 2026-10-23
(engine 0.1.48.1, custom arms); they are not a second protocol result.

## Run config (`terminal/strata-iq3_s.json`)

Same shape as the UD-IQ3_XXS serving profile, so the two quants are compared under one configuration:

- `--pack /home/anonymous/projects/Strata-data/packs/iq3_s` (1079 tensors, 302 served natively from
  the GGUF shards), `--native …/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
- `--expert-profile <strata>/data/expert-profile.bin`, `--mtp <data>/mtp/rt`
- `--prefill auto:16384`
- `--vram-reserve-mib 250`
- `--conversation-cache-mib 3072 --conversation-cache-slots 2`
- `--kv int8 --kv-resident 32768 --max-context 262144`
- `--spec 4 --spec-min-p 0.5`
- `--vision` (vision encoder not exercised by the standard suite)

## Environment

```json
"env": {
  "STRATA_ROCBLAS_TUNING": "<repo>/terminal/tools/hip",
  "STRATA_HIP_PROMPT_F16": "1",
  "STRATA_GDN_HEAD": "1",
  "STRATA_GDN_PP": "2",
  "STRATA_GDN_CONVL2": "1",
  "STRATA_GDN_NOY": "1",
  "STRATA_RESIDENT_PIN": "0",
  "HSA_USERPTR_FOR_PAGED_MEM": "0",
  "STRATA_ARENA_RAM_FALLBACK": "0",
  "STRATA_ARENA_RAM_WAIT_S": "0",
  "AMD_LOG_LEVEL": "0"
}
```

## The tuning table is chosen by the engine's rocBLAS

`STRATA_ROCBLAS_TUNING` points at a directory holding one table per rocBLAS version; the engine picks
the matching file. On this box:

- engine 0.1.72 (release, bundles rocBLAS 5.4.0) → `gfx1030-rocblas-5.4.0.ad84daa81c.txt`; the log
  says `rocBLAS tuning enabled (112 rows, 79 with a solution, gfx1030, rocBLAS 5.4.0.ad84daa81c)`
- engine 0.1.68 (local build, ROCm 7.2.4 / rocBLAS `5.2.0.dabb6df2b9`): the shipped table is for
  `5.2.0.dabb6df2b98-dirty`, so the guard logs `rocBLAS version mismatch ... default kernels run` and
  the 0.1.68 prompt numbers are **without** a tuning table

Both runs also log `STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out`.

Measured levers on gfx1030 (Swift IQ3_XXS, A-B-A with control arms):

| lever | measurement |
| --- | --- |
| `STRATA_HIP_PROMPT_F16=1` | 468.6 -> 834.3 tok/s at 4,011 prompt tokens (+78%); 490.1 -> 1,044.3 at 64,857 (+113%); quant-independent; four greedy answers byte-identical |
| four `STRATA_GDN_*` | +0 to +0.5% alone, **+1 to +2.7% on top of F16**, bit-exact on gfx1030 |
| `STRATA_ROCBLAS_TUNING` (ROCm 7.2.4 / rocBLAS 5.2.0) | 403 -> 463 tok/s at 817 tokens (+14.9%), +14.6% at 4,011, +2.5% at 64,857 |
| all together | the same 12,050-token request **488 -> 1,157 tok/s** |

## Two traps worth passing on

- The first arm of a sweep is cold (an 817-token prompt measured 2,983 ms as a first arm vs 1,862 ms
  later, ~40%).
- An under-reserved card looks like a 2x regression: read the `WARNING: only N MiB of VRAM free`
  line (see issue #2065), it is not a slow kernel.
