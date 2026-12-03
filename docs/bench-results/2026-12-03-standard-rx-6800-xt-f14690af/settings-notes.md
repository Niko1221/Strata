# Settings behind these numbers

`strata bench run` copies the effective engine arguments and the sampling into `config.json`, but not
the run config's `env` block. On this card that block is most of the prompt speed, so it is recorded
here. The lever values below were measured outside the protocol with `bench-prefill/` on 2026-10-23
(engine 0.1.48.1, custom arms); they are not a second protocol result.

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

## Engine 0.1.72 and the tuning table

Engine 0.1.72 (release `hip-rx6000`) bundles **rocBLAS 5.4.0**, so the version guard selects
`gfx1030-rocblas-5.4.0.ad84daa81c.txt` from the directory above. The 0.1.68 local build cannot use
its 5.2.0 table (see below). The engine log states it:

```
prefill gemm: rocBLAS tuning enabled (112 rows, 79 with a solution, gfx1030, rocBLAS 5.4.0.ad84daa81c)
strata prefill: HIP device 0 gfx1030 - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out
```

The 0.1.68 local build runs rocBLAS `5.2.0.dabb6df2b9`; the shipped table is for `5.2.0.dabb6df2b98-dirty`,
so its guarded loader logs `rocBLAS version mismatch ... default kernels run` and every 0.1.68
prompt number in this report is **without** a tuning table. The 0.1.72/0.1.68 difference below is
therefore engine **plus** table, not engine alone.

Measured levers on gfx1030, from the 2026-10-23 arms (Swift IQ3_XXS; A-B-A with control arms):

| lever | measurement |
| --- | --- |
| `STRATA_HIP_PROMPT_F16=1` | 468.6 -> 834.3 tok/s at 4,011 prompt tokens (+78%); 490.1 -> 1,044.3 at 64,857 (+113%); quant-independent; four greedy answers byte-identical |
| four `STRATA_GDN_*` | +0 to +0.5% alone, **+1 to +2.7% on top of F16**, bit-exact on gfx1030 |
| `STRATA_ROCBLAS_TUNING` (ROCm 7.2.4 / rocBLAS 5.2.0) | 403 -> 463 tok/s at 817 tokens (+14.9%), +14.6% at 4,011, +2.5% at 64,857 |
| all together | the same 12,050-token request **488 -> 1,157 tok/s** |

On this run the combined engine-and-table effect is the larger one: the same config and model on engine 0.1.68
measured 832.9 tok/s at 4K and 1143.1 at 16K; 0.1.72 measured 972.5 and 1165.9, with TTFT 4.25 s and
14.10 s against 4.95 s and 14.39 s.

## Two traps worth passing on

- The first arm of a sweep is cold (an 817-token prompt measured 2,983 ms as a first arm vs 1,862 ms
  later, ~40%).
- An under-reserved card looks like a 2x regression: read the `WARNING: only N MiB of VRAM free`
  line (see issue #2065), it is not a slow kernel.
