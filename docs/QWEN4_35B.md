# Qwen4-35B-A3B-Uncensored (MouseWurX)

[MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF)
is a refusal-ablated Qwen4-35B-A3B in GGUF form. Strata lists it as a model of
the **`q4_lite` shape** (`--family qwen4exp_q4_lite`), not as Qwen3.8-Flash-Next.
The two are both `qwen4exp` files but have different geometry; the engine is
compiled for one shape at a time.

## The file, measured

Read from the header of `Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf` at commit
`2adc2540c2be23aa2180bfea407ff71f4e19e829` (2026-12-04), without downloading
the weights:

| Key | Value |
| --- | --- |
| `general.architecture` | `qwen4exp` |
| `qwen4exp.block_count` | 41 |
| `qwen4exp.nextn_predict_layers` | 1 |
| `qwen4exp.embedding_length` | 2048 |
| `qwen4exp.attention.head_count` / `head_count_kv` | 16 / 2 |
| `qwen4exp.expert_count` / `expert_used_count` | 256 / 8 |
| `qwen4exp.expert_feed_forward_length` | 512 |
| `qwen4exp.hyper_connection.count` / `low_rank` | 4 / 256 |
| `qwen4exp.ssm.time_step_rank` | 32 |
| `qwen4exp.full_attention_interval` | 4 |

That is 40 trunk layers plus one in-file MTP block. The Strata reader subtracts
the draft block from `block_count`; the kernels run the 40-layer trunk and do
not use the MTP block, so drafting is Off for this family. The n-gram
(`per_layer_token_embd`) table and the MTP head are inside each GGUF; the
repository carries no vision projector, so pictures are off.

## Sizes

| `--model` | Download | Planning RAM |
| --- | ---: | ---: |
| `Q3_K_M` | 28.9 GB | 29 GB |
| `Q4_K_M` (recommended) | 36.1 GB | 36 GB |
| `IQ4_XS` | 31.0 GB | 31 GB |
| `Q5_K_M` | 41.0 GB | 41 GB |
| `Q6_K` | 51.3 GB | 52 GB |
| `Q8_0` | 60.0 GB | 61 GB |
| `BF16` | 112.8 GB | 114 GB |

Every file is pinned to the commit above by exact byte size and SHA-256, and
downloads go through the same checked path as the built-in models.

## Selecting and starting it

```sh
strata launch --family qwen4exp_q4_lite --model Q4_K_M --plan
strata launch --family qwen4exp_q4_lite --model Q4_K_M --data-dir H:\Strata --yes --no-tui
```

A model of a shape other than Flash-Next runs on its **own engine component**:
the run config names `component:strata-q4-lite`, installed beside the Strata
engine under `components/shapes/q4_lite/engine/`. `strata launch` and setup fetch
that component from the signed update feed when the model is chosen; starting a
model never downloads an engine. A source build uses
`-DSTRATA_GEOMETRY=q4_lite` (`engine/cmake/strata_geometry.cmake`).

## Building the engine component yourself

When the update feed carries no package for your card, build one:

```sh
cmake -S engine -B build-q4lite -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build-q4lite --target strata
python tools/packaging/package_engine.py --shape q4_lite --backend cuda --arch sm_86 \
       --variant cuda13 --src <folder with strata.exe and its DLLs> \
       --out %LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine
```

The result is an unsigned package, which Strata accepts for a locally built
engine (the hy4 and inkling2 shape engines on this PC work the same way). See
`_docs/2026-12-04_qwen4-35b-gguf-support_OpenCode.md` for what was actually built
and measured here.