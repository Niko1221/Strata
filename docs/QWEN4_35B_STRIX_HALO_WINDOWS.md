# Qwen4-35B-A3B on Strix Halo (Ryzen AI Max+ 395, gfx1151) on Windows: a validated setup

This page records a Qwen4-35B-A3B (Unsloth UD-Q4_K_XL) setup that was developed and
validated end to end on a single **AMD Ryzen AI Max+ 395** mini PC (AOOSTAR AI 395) running
Windows 11: prerequisites, build, model preparation, the exact runtime flags, memory
behaviour on a 128 GB UMA carve-out, the numbers to expect, and the pitfalls that cost real
debugging time. The measurements were taken with engine 0.1.73 (a source build of release
v0.2.25); the q4_lite engine and the Qwen4 tooling used below are part of main since v0.2.26,
so the page doubles as a worked example for the hand-built GGUF path.

[STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) has the packaged-install path and the
Qwen3.8-Flash-Next numbers; this page adds the Qwen4 model preparation and MTP-specific
measurements.

## Hardware and OS

| | |
|---|---|
| SoC | AMD Ryzen AI Max+ 395 (Strix Halo), 16C/32T Zen 5 |
| iGPU | Radeon 8060S, 40 CU RDNA 3.5, target `gfx1151` (run `--serve` log line: `gfx1151 (Strix Halo)`) |
| Memory | 128 GB LPDDR5X unified; BIOS UMA carve-out **96 GB GPU / 32 GB system** |
| OS | Windows 11 |

The 96 GB carve-out is what lets the whole model live in "VRAM": all 10,240 experts of
Qwen4-35B-A3B (19.92 GiB) plus weights, the output head, the MTP drafters and two 256K int8
K/V caches come to roughly 27 GiB, leaving ~68.7 GiB of the frame buffer free after load.

Set the UMA frame buffer to 96 GB in BIOS first (on the AOOSTAR the setting lives under the
AMD CBS / GPU configuration menus). Nothing below works with a small carve-out.

## Toolchain

- ROCm/HIP **10.3.0a20261203** (Windows nightly build), driven from a Python venv
  (`tools/strata-rocm-venv` in this setup).
- CMake + Ninja. The Windows SDK's `bin\x64` must be on `PATH` for the link step
  (e.g. `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64`).
- Configure the engine for this GPU:

  ```sh
  # this tree's build directory is build-hip-win
  cmake -S engine -B build-hip-win -G Ninja \
    -DSTRATA_GEOMETRY=q4_lite \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151
  ninja -C build-hip-win strata.exe
  ```

The engine measured here reports 0.1.73 (release v0.2.25). Release v0.2.26 and later ship
the q4_lite engine and the Qwen4 tooling directly.

## Model preparation (Qwen4-35B-A3B UD-Q4_K_XL)

The q4_lite geometry reads decomposed tensors and exactly 40 trunk layers, while the Unsloth
GGUF keeps four fused tensors and the MTP block (`blk.40`) inside the file. The working
pipeline on this machine:

1. **Split** the header shard with `terminal/tools/qwen4_split_gguf.py`. It rewrites shard 1
   (all 40 layers), splits `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject` and
   `hc_ffn_down_inject` along ne1, drops `blk.40`, and sets `block_count` 41 -> 40 so the
   engine's `read_geometry` yields the q4_lite layer count. Shard 2 (the PLE table) is
   copied unchanged.
2. **Pack** the rewritten GGUF with the terminal's intake / `iq_pack.py --compat-bf16`
   (`--compat-bf16` converts the hyper-connection and SSM pieces the engine reads as BF16).
3. **Expert profile** with `make_profile.py --no-base --n-layer 40 --n-expert 256`.
   `--n-layer 40` is the q4_lite trunk depth (the default is the 48-layer Flash-Next geometry).
   40 x 256 = 10,240 ranked slots, which is exactly the expert cache — the whole cache is
   filled and nothing is ever evicted.
4. **MTP drafter runtime** with `terminal/tools/qwen4_mtp_rt.py`, which reads `blk.40` from
   the *original* (un-rewritten) shard 1 and writes the drafter's `dense.bin` / `experts.bin`.

## Serving flags (validated)

```sh
strata.exe --serve --pack <pack dir> --native <shard1> --ple-gguf <shard2> \
  --expert-profile <profile.bin> --mtp <rt dir> --mtp-hnorm stream \
  --expert-cache 10240 --mmap-experts --prefill auto \
  --spec 3 --spec-min-p 0.0 --max-context 262144 \
  --batch 2 --batch-mtp --conversation-cache-mib 4096 \
  --kv int8 --vram-reserve-mib 256
```

Environment:

```sh
STRATA_UMA_REGISTER=1      # mandatory with a 96 GB carve-out on Windows
STRATA_IGPU_PROMPT_SET=1   # gfx1151 matrix-core prompt set (much faster prefill)
STRATA_STAGE_PIN=0
STRATA_MTP_FULL_HEAD=1     # draft against the full 248,320-token head (higher acceptance)
```

Why each of these matters **on the 395 specifically**:

- **`STRATA_UMA_REGISTER=1` is not optional.** With a 96 GB frame-buffer carve-out the
  default allocation path is blocked by the Windows commit limit, and the engine dies at
  startup. UMA registration is how every expert stays resident on this machine.
- **gfx1151 arch defaults** switch on the "exact speed" kernels, the matrix-core prompt set,
  the 2-slot parallel-request path, `STRATA_HC_Q8=1` (8-bit hyper-connection weights), and
  **`STRATA_HIP_FAST_DEC=1`** — which is exactly why the MTP drafter's BF16
  hyper-connection reads go through `rdna_gr.cu` on this hardware, and why the
  hyper-connection geometry bug showed up here first. (`rdna_gr.cu` now derives `N`, `HC`
  and `LR` from `kCompiledGeometry`, so the bug is fixed in main; with the hardcoded
  Flash-Next dimensions it produced dead drafts, ~4% acceptance, on this machine.)
  (`STRATA_GFX1151_DEFAULTS=0` turns the whole default set off; a single
  switch can be overridden as `NAME=0` / `NAME=1`.)
- **256K is the trained context.** 1M needs `--rope-scaling yarn --rope-scale 4`; the engine
  warns that positions past 262,144 are out of distribution, and YaRN costs quality. 256K
  was the deliberate ceiling here.
- **`--batch 2 --batch-mtp`** runs two concurrent sequences, each with its own MTP drafter:
  two slot sessions of 3.03 GiB plus drafters of 307 MiB, all from the same 96 GB pool.
- **`--kv int8`** keeps two 256K contexts inside the budget (~1056 bytes per cell); fp16 KV
  roughly doubles it.

## Memory behaviour on 128 GB UMA

- After load — all 10,240 experts resident, two slot sessions, two drafters — the engine
  reports **~68.7 GiB of VRAM free** of the 96 GiB carve-out.
- Windows commit limit was observed at 95.6 GiB with ~46.5 GiB headroom; the page files can
  grow another 64 GiB if needed.
- **Pinned-memory pitfall:** a second GPU server (for example another Strata instance
  serving a different model) holds the Windows pinned-memory quota, and the next start fails
  with `mapped staging allocation failed [pinned-memory-exhausted]`. Stop other inference
  servers first.
- There is no benefit in "filling" the remaining VRAM: the expert cache is already
  exhaustive (10,240 of 10,240 slots, no eviction). The left-over ~68 GiB is headroom for
  more concurrent slots or larger caches, not something the model needs.

## Measured on this machine

| metric | result |
|---|---|
| single-request decode (400 tokens, steady state) | **75.8 tok/s** (53.4 without MTP) |
| draft acceptance, `--spec 3` | 64.7% (80.4% with `--spec 2`) |
| two concurrent requests | 45.2 tok/s each, **90.3 tok/s** aggregate |
| 57,491-token prompt | prefill 1064.7 tok/s; needle recall exact |
| 102,891-token prompt (16K prefix reused) | prefill 1024.8 tok/s; needle recall exact |

## Notes for other hardware

`rdna_gr.cu` derives `N`, `HC` and `LR` from `kCompiledGeometry`, so it is correct on any
build. The symptom (dead MTP drafts, ~4% acceptance) only appears where the BF16
hyper-connection read goes through the RDNA kernel: gfx11/gfx12 GPUs with
`STRATA_HIP_FAST_DEC=1` (the default on gfx1151 Windows). On builds that never enable that
path the geometry derivation is a no-op.
