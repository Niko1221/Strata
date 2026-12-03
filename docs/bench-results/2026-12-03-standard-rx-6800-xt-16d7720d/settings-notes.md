# Settings behind these numbers

`strata bench run` copies the effective engine arguments and the sampling into `config.json`, but not
the run config's `env` block. On this card that block is most of the prompt speed, so it is recorded
here. These levers were measured **outside** the protocol with `bench-prefill/` on 2026-10-23 (engine
0.1.48.1, custom arms); the numbers below are that measurement, not a second protocol result.

## Run config (`terminal/strata-unsloth-ud-iq3_xxs.json`)

Engine arguments that matter:

- `--pack` / `--native` / `--expert-profile`: prepared UD-IQ3_XXS pack, expert profile, MTP draft vocab
- `--prefill auto:16384`
- `--vram-reserve-mib 250`
- `--conversation-cache-mib 3072 --conversation-cache-slots 2`
- `--kv int8 --kv-resident 32768 --max-context 262144`
- `--spec 4 --spec-min-p 0.5 --mtp rt`
- `--vision` (vision encoder on CPU)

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

What each lever was worth on this box (Swift IQ3_XXS unless stated; A-B-A with control arms):

| lever | measurement |
| --- | --- |
| `STRATA_HIP_PROMPT_F16=1` | 468.6 -> 834.3 tok/s at 4,011 prompt tokens (+78%); 490.1 -> 1,044.3 at 64,857 (+113%); IQ2_XS +79%/+114% (quant-independent, acts on activations); four greedy answers byte-identical; `STRATA_DBG_NAN=1` clean |
| four `STRATA_GDN_*` | +0 to +0.5% alone, **+1 to +2.7% on top of F16**, bit-exact on gfx1030 (`hip_gdn_rec_head`: `FAILURES: 0`) |
| `STRATA_ROCBLAS_TUNING` (ROCm 7.2.4 / rocBLAS 5.2.0) | 403 -> 463 tok/s at 817 tokens (+14.9%), +14.6% at 4,011, +2.5% at 64,857; table-off repeat within 0.7%; on ROCm 10's rocBLAS 5.6 the win is short-prompt only, on 5.2 it is every bucket |
| all together | the same 12,050-token request **488 -> 1,157 tok/s**; a plain launch reads ~400-490 tok/s on 4K-64K prompts |

The tuner writes `<arch>-rocblas-<version>.txt`; the switch takes the DIRECTORY, and the table is
version-guarded (140 rows / 124 solutions here, gfx1030, rocBLAS 5.2.0.dabb6df2b9). The run folder's
own `engine.log` shows what the guarded loader did:

```
strata: AMD community tuning ... community rocBLAS tables for gfx1030 are loaded when the running rocBLAS is exactly 5.4.0.ad84daa81c or 5.2.0.dabb6df2b98-dirty ...
prefill gemm: rocBLAS version mismatch: file=5.2.0.dabb6df2b98-dirty runtime=5.2.0.dabb6df2b9 (...); rocBLAS's default kernels run
strata prefill: HIP device 0 gfx1030 - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out
```

The 0.1.68 local build runs rocBLAS `5.2.0.dabb6df2b9`, not the `5.2.0.dabb6df2b98-dirty` build the
shipped 5.2.0 table was tuned on, so the guard refuses the table and the prompt GEMMs use rocBLAS's
default kernels. The 0.1.72 release bundles rocBLAS 5.4.0, which matches its table exactly, so the
engine comparison below includes that table difference, not the engine version alone.

## Two traps worth passing on

- The first arm of a sweep is cold (an 817-token prompt measured 2,983 ms as a first arm vs 1,862 ms
  later, ~40%).
- An under-reserved card looks like a 2x regression: read the `WARNING: only N MiB of VRAM free`
  line (see issue #2065), it is not a slow kernel.
