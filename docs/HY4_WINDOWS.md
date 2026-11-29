# Hy4-Flash on Windows (SYCL)

How to build and run `strata-hy4` — the Hy4-Flash shape engine — on Windows with icx. It builds, it serves, and it
is **slow on a 64 GB PC**: this page says what was measured and what was not.

The Linux build is `engine/src/hy4flash/sycl/build_hy4_sycl.sh`. This is the Windows form of it, with no source
changes to the engine.

## Build

```bat
engine\src\hy4flash\sycl\build_hy4_sycl_windows.bat bmg
```

That runs one `icx` invocation over the host and SYCL sources and the vendored zstd decoder, and writes
`build-hy4-win\strata-hy4-sycl.exe`. Three Windows specifics:

- **`/DNOMINMAX`** is required. Windows' `min`/`max` macros otherwise expand inside `sycl::max`/`std::max` in the
  kernels and the build stops at "expected unqualified-id".
- **`/arch:AVX2`** for the CPU expert pool's fast kernels. Without it the pool reports `isa=scalar`.
- No oneMKL: the script uses the engine's non-MKL path, and the vendored `third_party/zstd-dec` instead of libzstd.

Built here: `strata-hy4 0.1.67`, 18.7 MB, 0 errors (oneAPI 2026.2, MSVC 14.44, Windows 11 26H2).

## Run

Files (the line after each is what the build expects):

- `Hy4-Flash-SQ-64.strata` (62.03 GB) — the model, `--native`
- `Hy4-Flash-Engram-Q8.strata` (67.58 GB) — the Engram shard, `--engram`
- `Hy4-Flash-Vision.strata` (0.93 GB) — pictures, not tested here
- tokenizer: `strata-hy4-sycl --export-tokenizer <SQ.strata> <dir>` writes `tokenizer.hf.json` and
  `chat_template.jinja`, which the Terminal server converts for its own tokenizer

The engine speaks the same line protocol as the other shape engines, so the Terminal server drives it with a run
config of `"arch": "hy4flash"`:

```json
{
  "exe": ".../build-hy4-win/strata-hy4-sycl.exe",
  "args": ["--native", "Hy4-Flash-SQ-64.strata", "--engram", "Hy4-Flash-Engram-Q8.strata",
           "--max-context", "8192", "--ram-experts-gb", "28"],
  "arch": "hy4flash", "model_name": "hy4-flash-sq-64", "tokenizer": "<exported dir>"
}
```

## Measured

Arc Pro B70 32 GB, Core i9-9900, **63.8 GB RAM**, driver 32.0.101.8976, Windows 11 26H2, 8K context. SQ-64, the
smallest Hy4 build; `--ram-experts-gb` is the engine's own flag.

| experts in RAM | placement | decode |
|---|---|---|
| default (35.42 GB) | 6,268 VRAM (21.67 GiB) + 14,724 RAM, 0 cold | 0.6-1.1 tok/s — the process commits ~70 GB and pages |
| `--ram-experts-gb 28` | 11,404 RAM (28.00 GB) + 3,320 cold SSD (7.42 GB) | 1.6 tok/s |
| `--ram-experts-gb 28` + `/arch:AVX2` | same | **2.0 tok/s** |

Load takes 35-60 s. Answers are correct (e.g. `17 * 23` -> `391`, bat and ball -> `$0.05`, a sound Hypatia
paragraph). The model table's "64 GB RAM + 8 GB GPU" for SQ-64 is a floor with no headroom on Windows: give the
engine everything and it pages, cap it and part of the pool streams from the SSD.

For scale on the same card: the Strata engine's Coder IQ1_M decodes at about 73 tok/s and Qwen IQ3_S at about 18.
**Hy4 at 2 tok/s is not interactive.** SQ-96 and SQ-128 need more RAM than this PC has.

## Known issues and what was not tested

- `--info` on an **Engram** file crashes (`0xC0000409`, no output). `--info` on the model file works, and the engine
  serves the same Engram file normally, so this is the info path, not the reader.
- Not tested: pictures (Vision), the built-in DFlash 2 drafter, contexts above 8K, more than one slot, other cards
  (Alchemist, 24 GB Battlemage), and Linux (unchanged: the shell script and its CI job are not touched).
- Only one card was used; `--gpus` / multi-GPU was not exercised.
