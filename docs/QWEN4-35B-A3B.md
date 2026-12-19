# Qwen4-35B-A3B: the qwen4exp shape, and what this build needs

Qwen4-35B-A3B (Qwen, 2026) runs on the `qwen4exp` engine path, the same one as Qwen3.8-Flash-Next. It is not a
new architecture in this code: it is the 35B-A3B trunk of the Qwen3.6 class wearing Flash-Next's three additions
(hyper-connections, QSA, the PLE n-gram table) and carrying its MTP block inside the same file. What differs from
the shape the default build compiles for is **the numbers**, not the ops, so the port is a geometry header and the
metadata that names the trunk, not a kernel.

```
-DSTRATA_GEOMETRY=qwen4_35b_a3b
```

## The shape

`include/strata/core/geometries/qwen4_35b_a3b.hpp` is `q4_lite` field for field plus `n_mtp_layers = 1`. The
values come from the published `config.json` (`text_config`), and every one of them passes
`geometry_checks.hpp` as printed there.

| field | value | source |
| --- | ---: | --- |
| `n_embd` | 2048 | `embedding_length` |
| `n_layers` (trunk) | 40 | `block_count` 41 − `nextn_predict_layers` 1 |
| `n_mtp_layers` | 1 | the in-file MTP block, `blk.40` |
| `n_head` / `n_head_kv` | 16 / 2 | `attention.head_count` / `head_count_kv` |
| `head_dim` / `n_rot` | 256 / 64 | `key_length` / `partial_rotary_factor` 0.25 |
| `ssm_k_heads` / `ssm_v_heads` | 16 / 32 | `ssm.group_count` / `ssm.time_step_rank` |
| `ssm_state_size` / `ssm_d_conv` | 128 / 4 | `ssm.state_size` / `conv_kernel` |
| `ssm_inner` (value dim) | 4096 | 128 × 32 |
| `ssm_conv_channels` | 8192 | 2 × 128 × 16 + 128 × 32 |
| `qsa_interval` | 4 | `full_attention_interval` |
| `idx_q_heads` / `idx_key_dim` | 4 / 128 | `indexer_n_heads` / `indexer_head_dim` |
| `idx_block` / `idx_top_k` | 4 / 2048 | `indexer_compress_ratio` / `indexer_budget` |
| `hc` / `hc_lr` | 4 / 256 | `hc_count` / `hc_lowrank` |
| `n_expert` / `n_expert_used` | 256 / 8 | `num_experts` / `num_experts_per_tok` |
| `n_ff` / `n_ff_shexp` | 512 / 512 | `moe_intermediate_size` / `shared_expert_intermediate_size` |
| `n_vocab` | 248320 | `vocab_size` (padded) |

Two numbers that surprise people:

- **`block_count` is 41, not 40.** The converter counts the MTP block (`llama.cpp`'s `nextn_predict_layers`
  convention: `block_count = trunk + nextn`). The engine keeps the trunk in `n_layers` and the block in
  `n_mtp_layers`, and `attention.compress_ratios` therefore has 41 entries with the last one non-zero. The reader
  learned this for `qwen4exp` while this port was being tested; what is missing without it is the pin below, so a
  build compiled for the same trunk without an MTP block cannot accept the file silently.
- **`idx_block` is already 4.** Flash-Next's QSA pools 4 cells per key, not 64. `geometry.hpp` says so
  (`idx_block = 4 ///< one pooled key per 4 cells`) and `geometry_checks.hpp` pins it. Qwen4's
  `indexer_compress_ratio` is also 4, so the sparse-attention kernels are used unchanged.

## What already works, unchanged

- **GDN**: 30 linear layers, `A_log` / `dt_bias` / `conv1d` / `in_proj_*` / `out_proj`, 16 key heads × 32 value
  heads, conv 4. The same kernels as Qwen3.6.
- **QSA**: 10 full-attention layers, 16:2 heads × 256, partial rotary 64, indexer 4 × 128 with a 4-cell pool and
  a 2048-cell budget. Same kernels as Flash-Next.
- **Hyper-connections**: `hc_attn_*` / `hc_ffn_*` on every layer, `output_hc_*` at the head, 4 streams with a
  256-wide low rank. Same kernels as Flash-Next.
- **MoE**: 256 routed top-8 with a 512-wide shared expert and its scalar gate. Same kernels; the expert count and
  top-k were already run-time values.
- **PLE / engram**: one table at layer 2 (0-based `blk.1`), 10M entries × 2048, 128 shards. Flash-Next already
  reads a 51B table from the SSD with `--ple-io direct|ram|mmap`; Qwen4's is smaller (IQ4_NL 11.5 GB, Q8_0 21.8 GB,
  BF16 41 GB) and the same path reads it.
- **Vision**: 27-layer ViT, hidden 1152, patch 16, 2×2 merge, output 2048, mrope 11/11/10 — the Qwen3.6 vision
  tower's exact numbers, so `strata-vision` reads the `mmproj-*.gguf` with the existing helper.

## What this change adds

1. `geometries/qwen4_35b_a3b.hpp` — the compiled shape above. It is `q4_lite` plus `n_mtp_layers = 1`; the
   reader's MTP handling landed upstream while this was being tested, so the header is what selects it.
2. `artifact/gguf_reader.hpp::geometry_unsupported` — pins `nextn_predict_layers`. Without it a `q4_lite` build
   (same 40x2048 shape, no in-file MTP) accepts a Qwen4 file and then runs it without the block.
3. `tools/gguf_qwen4_preflight.py` — reads a GGUF header only (mmap) and checks the geometry, the layer split and
   the tensor names before a 20–30 GB download is trusted.
4. `tools/merged_split.py` and the `iq_pack.py` hook — split llama.cpp's merged weights back into the tensors the
   engine reads (`hc_*_down_inject`, `ssm_beta_alpha`, `attn_qkv_gate`).
5. `NativeDense` — the `attn_qkv_gate` alias: both halves of llama.cpp's merged weight are served from one payload by
   row offset. Without it a native pack cannot run at all, because the verify window reads `attn_qkv` natively.
6. `iq_pack.py` — the in-file MTP head is left out of `native_experts.txt` (the engine's table is indexed by trunk
   layer), and `nextn.hc_head_down/up` go into the pack like the trunk's hyper-connection projections.
7. `terminal/tools/mtp_from_model.py` — builds the MTP runtime from the model file's own `blk.40` head, which is what
   makes `--mtp` usable here at all (+53% on the measured prompt, identical text).
8. `terminal/tools/qwen4_intake.py` — the same pin in its port, so `test_qwen4_intake.py`'s drift check stays true.


## Merged tensors: three split as they are, one only when dequantized

llama.cpp's converter writes four matmuls **merged**, because both halves read the same input
(`conversion/qwen4exp.py`, `_SHARED_INPUT_MERGES`), and its C++ loader accepts merged or split:

| merged weight | halves the engine reads | source type |
| --- | --- | --- |
| `hc_attn_down_inject` | `hc_attn_down` + `hc_attn_inject` | BF16 |
| `hc_ffn_down_inject` | `hc_ffn_down` + `hc_ffn_inject` | BF16 |
| `ssm_beta_alpha_cat` | `ssm_beta` + `ssm_alpha` | BF16 |
| `attn_qkv_gate` | `attn_qkv` + `attn_gate` | quantized |

The merge is a concatenation along `ne1`, the non-contiguous axis, so each half is a **contiguous byte range** of the
parent: `raw[k0*row : k1*row]`, and a row is a whole number of ggml blocks because `ne0` is 2048 or 8192. That holds
for floats and for quantized blocks alike, so the split is a slice, never a dequantize-and-repack.

`tools/merged_split.py` (with `test_merged_split.py`) holds that arithmetic, and `tools/iq_pack.py` applies it before
the per-tensor form checks, so all four are written into the pack under the names the engine asks for. The first
three are BF16 in the source; `attn_qkv_gate` is quantized, so the pack tool splits it only when `--compat-bf16`
lets it dequantize both halves (about 1.5 GB of BF16 across the 30 GDN layers) and otherwise refuses the file rather
than writing a pack the engine would reject. The **fast** path is a native alias: `NativeDense` learns that
`blk.N.attn_qkv_gate` serves `blk.N.attn_qkv` (rows `0 .. conv_channels`) and `blk.N.attn_gate` (rows
`conv_channels .. 2*conv_channels`), each with `native_data` offset by `k0 * row_bytes` and its own `ne1`. The index
already carries `ne1`; the alias is the missing name-to-offset map. Until it exists, a Qwen4 pack is a
`--compat-bf16` pack.


## Running it

```sh
# 1. check the file before anything else (seconds, header only)
python tools/gguf_qwen4_preflight.py UD-IQ4_XS/*-00001-of-00002.gguf \
    --engram engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

# 2. build the engine for this shape - NVIDIA (CUDA) or AMD (HIP); the geometry is compile-time either way
cmake -B build -G Ninja -DSTRATA_GEOMETRY=qwen4_35b_a3b -DSTRATA_ENABLE_CUDA=ON
# AMD: the CUDA and HIP targets share one kernel source, so the same shape builds for both
cmake -B build-hip -G Ninja -DSTRATA_GEOMETRY=qwen4_35b_a3b \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip -j

# 3. the pack.  Until NativeDense can address half of attn_qkv_gate, a Qwen4 pack is a --compat-bf16 one (BF16 for
#    the 30 GDN qkv/gate pairs, about 1.5 GB); --experts-bin only if you want --mmap-experts.
python terminal/tools/iq_pack.py --gguf <shard 1>-00001-of-00002.gguf --out packs/qwen4-35b --compat-bf16

# 4. run
strata --geometry          # must print qwen4_35b_a3b
strata --families          # qwen4exp is in the list

# 5. serve.  The flag set is the AMD_HIP.md example's; --mtp is left out until the in-file block passes the gates.
strata --serve --pack packs/qwen4-35b \
    --native  <shard 1>-00001-of-00002.gguf \
    --ple-gguf <shard 2>-00002-of-00002.gguf \
    --max-context 32768 --kv int8 --pool-workers 15 --expert-cache auto
```

`CMAKE_HIP_ARCHITECTURES` defaults to `gfx1100`. The maintainer-tested cards are `gfx1100` (RX 7900 XT / XTX)
and `gfx1201` (RX 9070 / 9070 XT, Radeon AI PRO R9700); `gfx1200`, `gfx1101`, `gfx1102` are owner-validated;
`gfx1030` / `gfx1031` (RX 6800 / 6900, 6700 XT) have a package that has not been run on a real card. A ready-made
Strata package is built for Flash-Next's shape, so this geometry needs the build above even on a card that has one.

### Windows + RDNA1 (RX 5700 XT, gfx1010)

The gfx1010 recipe in `OLDER_GPUS.md` is a **Linux** one: it builds against ROCm 7.14's `gfx101X-dgpu` wheels.
`terminal/setup.py`'s ROCm index list starts at `gfx103X-all`, so `setup.py --backend hip` has nothing to install on
Windows for this card, and no ready-made Windows package carries gfx1010 code.

There is **no CPU-only engine to fall back on**: `add_executable(strata ...)` lives in `cmake/strata_gpu_engine.cmake`
and is only reached with a GPU backend on; `cmake --preset cpu-check` builds the CPU kernels and the tests that need no
GPU, not a runnable model engine. Vulkan inside Strata's text engine does not exist either (#1214 closed the general
backend as out of scope; #6319 targets the Intel Arc B390 only). So on this combination the two ways to run Qwen4 are:

- **llama.cpp's Vulkan backend**, which does support RDNA1, for anything today; and
- **Linux + ROCm 7.14** (`gfx101X-dgpu` wheels) with `-DCMAKE_HIP_ARCHITECTURES=gfx1010` for Strata itself,
  `ROCR_VISIBLE_DEVICES=0` when the PC also has an AMD iGPU.

An 8 GB card cannot hold a 35B model, so either way the experts stream from RAM/SSD; see the quant ladder below.



`--geometry` is the guard: a binary built for `flash_next` refuses this file with
`qwen4exp.embedding_length = 2048, the kernels are compiled for 2560`, which is the intended failure and not a bug.

## Testing on a rented GPU

Three of the five steps need no GPU at all, so rent only for the last one:

| step | needs a GPU? |
| --- | --- |
| build the engine | **no** - `cuda-compile` is a compile-only preset ("No GPU is needed to compile") |
| `strata --geometry` / `--families` | **no** - both are answered before any device is opened |
| `iq_pack.py --compat-bf16` | **no** - pure Python, it reads the GGUF and writes the pack |
| `--serve` and the parity gates | yes |

Local compile, on Windows or Linux, needs only MSVC/clang plus the CUDA toolkit:

```sh
cmake -S engine -B build-cuda -G Ninja \
    -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DSTRATA_GEOMETRY=qwen4_35b_a3b -DSTRATA_BUILD_TESTS=OFF
cmake --build build-cuda -j
./build-cuda/strata --geometry        # qwen4_35b_a3b, and no driver is touched
```

When you do rent, match the target rather than the datacentre:

- **24 GB is the right card** (RTX 3090 / 4090). An A100 or H100 costs 3–6x and tests a scenario none of these
  users have. `CMAKE_CUDA_ARCHITECTURES`: 3090 = `86`, 4090 = `89`, A100 = `80`, 5090 = `120`.
- **System RAM matters more than VRAM here.** The experts live in RAM; a 1x4090 instance with 22 GB of RAM cannot
  hold `UD-IQ2_XS`'s 13 GB beside the engram. Take 64 GB when offered, 32 GB is the floor with IQ2_XS.
- **80 GB of disk** for a 36 GB download, the pack and the engram.
- China: AutoDL lists RTX 3090 at about ¥1.7/h and 4090 at about ¥2.2/h, billed by the second; `source
  /etc/network_turbo` before the download. The model is mirrored on ModelScope as `unsloth/Qwen4-35B-A3B-GGUF`,
  which is much faster than huggingface.co from there. Elsewhere, Vast.ai / RunPod 4090s start around $0.5/h.
- Budget: two hours of 4090 is about ¥5–10; the download dominates the wall clock, not the gates.

What a rented CUDA card proves: the geometry, the MTP block arithmetic, the merged-weight split, the PLE path and
the output parity. What it does **not** prove: anything about gfx1010 - RDNA1 only exists on your own desk, under
Linux and ROCm 7.14.

## The attn_qkv_gate alias, and what it measured

Verified on a rented RTX 4080 SUPER (sm_89, 32 GB) with `UD-IQ3_XXS`. The blocker below was the last one; the alias
is implemented in `NativeDense` and the engine now runs the model:

```
prompt: 'The capital of France is' -> 5 tokens
answer: ' Paris. The capital of France is not Lyon. Therefore, the capital of France is not Lyon.'
decode 24 tokens in 215.7 ms -> 111.26 tok/s

prompt: 'def fibonacci(n):' -> 4 tokens
answer: '    if n <= 1:\n        return n\n    else:\n        return fibonacci(n-1)'
decode 24 tokens in 213.9 ms -> 112.21 tok/s
```

That is `--spec 2`, 4K context, int8 KV, expert cache auto (10240 slots, 13.2 GiB), a 40x256 default profile, 16
CPU workers. Before the alias the run stopped at the verify window:

```
strata generate: verify: blk.0.attn_qkv.weight is not served natively (run with --native)
```

A native (IQ) pack must run with `--spec 2`, `--spec` needs the token graph, the token graph needs the verify window,
and that window reads `attn_qkv` / `attn_gate` **natively**. llama.cpp merges the two into `blk.N.attn_qkv_gate`, so
the engine had no name to bind. The fix:

- `NativeDense::served_names` maps `blk.N.attn_qkv_gate` to the two child names.
- `NativeDense::load` copies the one payload and binds both refs to it: the qkv half at row 0, the gate half at
  `rows_qkv * row_bytes`. One owner in `weights_`, two `WeightRef`s (`Pending::ref2`).
- `weight_bytes_for` prices the parent once.
- `iq_pack` writes two shape-only native rows instead of the BF16 halves, which also took the pack's arena from
  2.19 GiB down to 0.78 GiB.

The split widths come from the pinned GDN constants (`2 * 128 * 16` for the qkv/conv part), not from metadata.

**MTP is built from the model file and it works.** The in-file `blk.40` head is not in the `mtp_fetch.py` sources,
so `terminal/tools/mtp_from_model.py` maps the GGUF tensors straight to the runtime names `mtp.cpp` looks up and
writes `dense.bin/dense.txt/experts.bin/experts.txt` (Q2_0 experts, the layout `mtp_pack.py` uses). On the 4080 SUPER,
same prompt, same output text:

| arm | decode |
| --- | ---: |
| lookup drafting (`--spec 2`) | 121.49 tok/s |
| **+ MTP** | **186.28 tok/s** (+53%) |

The draft accepted 30 of 35 rounds (0.857) and the two answers are byte-identical, which is what verified drafting
means: a wrong draft costs speed, never quality. Build it with

```sh
python terminal/tools/mtp_from_model.py <shard 1> mtp-rt
# then add --mtp mtp-rt to the run (288 MiB of VRAM for the 256 Q2_0 experts + 65 MiB dense)
```

One convention this file takes from the model rather than from `mtp_rt.py`: the norm weights are used as stored.
`mtp_rt.py` adds `+ 1.0` to every F32 tensor because its source (the Flash-Next MTP) is zero-centred; Qwen4's
converter does not do that for these tensors, so adding it here would shift every draft. The 0.857 acceptance says
the choice is right for this file.

**Long context is measured too.** A needle-in-a-haystack prompt with the fact at 45% depth:

| context | prefill | decode | needle |
| --- | ---: | ---: | --- |
| 32K | 7894 tok/s (4.2 s) | 121.7 tok/s | found |
| 128K | 7216 tok/s (18.2 s) | 130.7 tok/s | found |
| 128K + MTP | 6708 tok/s (19.5 s) | 150.2 tok/s | found |

The 1M window is still untested; 128K is the longest this 32 GB card was taken to.


## Hardware, in practice

Weights with the engram on disk (Unsloth's table), which is what has to fit beside the KV cache.  The accuracy column
is Unsloth's 4-benchmark mean (GSM8K, MATH-500, CRUXEval-O, MMLU-Pro), BF16 = 95.3%:

| quant | weights | engram | accuracy | realistic box |
| --- | ---: | ---: | ---: | --- |
| UD-IQ1_S | 9.8 GB | 11.5 GB | 89.6% | 8 GB card + 16–24 GB RAM; last resort |
| UD-IQ2_XS | 13.0 GB | 11.5 GB | 93.8% | 8–12 GB card + 24 GB RAM; the floor worth using |
| UD-IQ3_XXS | 17.2 GB | 11.5 GB | 94.8% | 16 GB card + 32 GB RAM |
| UD-IQ4_XS | 20.5 GB | 11.5 GB | 95.2% | 24 GB card + 32 GB RAM |
| UD-Q4_K_XL | 24.7 GB | 11.5 GB | 95.0% | 24 GB card + 32–48 GB RAM |
| UD-Q8_K_XL | 40.5 GB | 21.8 GB | 94.8% | 48 GB card + 64 GB RAM |

**On an 8 GB card none of them fits in VRAM.** The dense weights and as many experts as the card holds go to the GPU,
the rest stream from RAM or the SSD, and the engram stays on the CPU side (`-ot per_layer_token_embd=CPU` in
llama.cpp; `--ple-io direct` in Strata). Start at `UD-IQ2_XS`: `UD-IQ1_S` is 4–6 points down and degrades long-context
variable tracking, so it is the choice only when RAM or the SSD is the hard limit.

One caveat the quant names hide, found on the real file: Unsloth's `UD-IQ2_XS` writes its `ffn_down_exps` as
**IQ2_S**, and this engine's down-projection kernels do not include that type (`STRATA_D_FMTS` has IQ3_S, IQ4_XS,
IQ4_NL, Q2_0 and the K-quants, not IQ2_S). `UD-IQ3_XXS` is the first rung whose three expert tensors are all
covered (IQ3_XXS gate/up, IQ3_S down), so it is the practical floor for a GPU run, not IQ2_XS.



KV is the other half. Ten attention layers × 2 KV heads × 256 is 10 KB/token at int8, so 128K ≈ 1.3 GB and
256K ≈ 2.6 GB; the native 1M window is a 10 GB KV and belongs on a datacenter card. On a 12–16 GB card the honest
context is 128K–256K, with `--kv-streaming` from 64K.

## Verification before anyone calls it ported

1. `--geometry` and a `--families` check on the built binary.
2. The geometry guard accepts the file and names the first differing key if not.
3. Layer 0 GDN: compare one token's hidden state against llama.cpp's `qwen4exp` graph, or the text of a 10-prompt
   greedy gate against `llama.cpp -fa 1` — the same gate `tools/qwen35/q36_cmp_gate.py` uses.
4. The PLE block: a prompt with a repeated phrase that hashes to the same n-gram, checked with the table on RAM and
   on the SSD (`--ple-io ram` vs `direct`); the text must be identical.
5. MTP on and off (`--mtp 0/2`): tokens per second and the acceptance rate (llama.cpp reports ≈0.68 at depth 2).
6. Vision: one 640×400 and one 800×450 picture against llama.cpp's `mtmd`, logits step by step, as `QWEN36.md`
   describes for Qwen3.6.
