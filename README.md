# Hakua / Strata

![Strata Hakua / はくあ v0.13.6 · Muse-Glimmer 30B MoE-4 · CUDA 13.5 · Multi-GPU](docs/assets/strata_hakua_v0_13_2_banner.png)

> The Windows build `Strata-0.13.6a-windows-x64-setup.exe` is an unpublished test candidate.

**Release:** [v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b) (Control pack + desktop prepare; Host stays 0.13.6a) · [v0.13.6a](https://github.com/zapabob/Strata/releases/tag/v0.13.6a) · merge status: [`_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md`](_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md)

### What's New in v0.13.6b (DSV41 split Engram pack + Hakua memory epistemic guard)

- **Hakua DSV41 splitter → Strata pack**: `tools/hakua/dsv41_split_gguf.py` writes `dsv41-trunk.gguf` plus `dsv41-engram-main.gguf` / `dsv41-engram.gguf`. `tools/dsv41/pack_gguf.py` reads `strata.split_role=engram`, merges `--engram` + `--engram-extra`, and `install_dsv41` passes `--split-count` for trunk+meta+external Engram layouts ([release notes](_docs/RELEASE_NOTES_v0.13.6b.md)).
- **Desktop prepare without full `setup.py`**: MCP `strata_install` fallback families include `deepseek41`, `glimmer`, and `universal` so IQ2_XXS-1214 split folders and custom GGUFs reach `install_plan`.
- **Hakua local memory (opt-in)**: recalled rows skip contested beliefs; new summaries that contradict active memories are not stored; the model is instructed to abstain when recall is weak ([`terminal/serve/MEMORY_HARNESS.md`](terminal/serve/MEMORY_HARNESS.md)).

### What's New in v0.13.6 (Universal GGUF Runner Oracle Parity + Unified Engine Rebuild)
- **Pure-Native Universal GGUF Runner (C11 multi-ISA + C++20 + CUDA 13.5)**: Dense/MoE Transformers, QSA, Mamba-2 and **GDN (Gated DeltaNet) hybrid layers**, all 27 GGUF quantization formats (GSQ-RCO mixed I/K-quants, MXFP4, NVFP4, TQ1_0/TQ2_0) with **zero llama.cpp dependencies**. Runtime ISA dispatch across AVX-512 / AVX2+FMA+F16C / scalar, plus `--dump-logits` / `--dump-hidden` oracle tooling.
- **llama.cpp v1.2.0 Logit-Oracle Parity Achieved**: Qwen3.5-2B hybrid (18 GDN + 6 gated-attention layers, Q8_0) reaches **corr 0.9998 with argmax-identical logits** ("The capital of France is" → " Paris"), Pythia-70m gptneox/Q2_K reaches **corr 1.00000**, and AVX2-vs-scalar ISA parity holds at top-100 Jaccard 1.000 on the same binary.
- **post_attention_norm Layer-Flow Fix**: the post-attention norm now normalizes the residual sum (the FFN input), matching llama.cpp / Strata-q36 semantics — previously it wrapped the mixer delta, which broke every post-norm architecture (qwen35 family) while post-norm-free ones passed.
- **Unified 11-Family Engine Rebuilt From Source**: `strata --families` reports `qwen4exp qwen35moe qwen35 nemochonk muse-glimmer deepseek41 ncx ling32 hy4 inkling2 ergo` — DeepSeek-V4.1 (dsv41) returns to the unified CUDA 13.5 build (`86;120a`) alongside the universal runner and the Muse-Glimmer engines.
- **Measured Muse-Glimmer Top-2 Physics**: Roofline planner auto-rebalances the dual-GPU layer split (19/33 → 26/26 for 760+448 GB/s), reaching **45.5 tok/s decode** with the quality-guarded Top-2 router — beyond the dense 4/4 bandwidth ceiling of ~37 tok/s.


## Local features

- Open **Muse MoE / DeepSeek V4.1** in Models. Choose **MoE-4** or **DeepSeek V4.1 Flash · 1214**. The app shows which GPUs will run the model and checks the DeepSeek pack before loading.
- Supported Qwen3.8 Dense models use the native CUDA engine for PQ2_0 and PTQ1_0 weights and for Spin8 or F16-K/Turbo-V caches. The native Windows build runs without an external llama-server.
- Keep using saved skills and [Hakua Memory 0.5.1](https://github.com/zapabob/hakua-memory/releases/tag/v0.5.1) (contradiction guard on the local harness in v0.13.6b). [RustXNG 1.2.0](https://github.com/RustXNG/RustXNG/releases/tag/v1.2.0) starts locally on demand. Web searches send queries to the selected search providers.
- The **Advanced** engine panel (`adv.rope`, `adv.tensorSplit`, `adv.grammar`, …) matches upstream Strata catalog entries; Hakua adds Muse/DSV4.1 model placement and multi-GPU role UI on top.
- Speech supports [speech.cpp 0.20.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.20.0) and [Irodori CPU for Windows 0.2.0](https://github.com/zapabob/irodori-CPU-windows/releases/tag/v0.2.0). Select a v5 PDD GGUF in the voice settings. The older 866M MF v4.1 model pauses read-aloud. In-app read-aloud serves **Ogg Opus** when `ffmpeg` is on PATH (else WAVE); set `STRATA_TTS_WAV=1` to keep WAVE. CLI: `strata tts --engine irodori --status`.

## Windows and Ubuntu with CUDA

Hakua combines the [Strata v0.2.40 Qwen4 changes](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) with local chat, model placement and GPU role selection. The desktop app, Terminal, Control and native engine share one release number. Start with the [Windows guide](docs/HAKUA_INSTALL.md), [model list](docs/MODELS.md) or [multi-GPU guide](docs/MULTI_GPU.md).

Run `strata.exe --families` on Windows or `./strata --families` on Ubuntu. Pass one of the reported names to `--family`. NemoChonk uses `nemochonk` for GGUF files and `ncx` for its .strata packs. Qwen4 Lite requires a build that reports `q4_lite` for `--geometry`. The Windows distribution does not include model weights.

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc, and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0, BF16 |
| **Meta** | INT4-Q4\_K (14.61 GiB) |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (1.91 GiB).

### Converting Muse-Glimmer to MoE-4 / CMoE Top-2 + DSV4.1 Engram & QSA Indexer

You can convert a dense Muse-Glimmer 1.5 30B GGUF into a 4-expert MoE-4 or standalone baked Top-2 CMoE GGUF and wire both the **QSA Sparse Attention Indexer** (`muse.qsa`) and the **DSV4.1-1214 mHC-Q8 Engram Corrector** (`Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf`):

1. **Dense → MoE-4 split**:
   ```powershell
   py -3 tools/hakua/muse_moe4_split.py --input Muse-Glimmer-1.5-30B-Q4_K.gguf --output Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf
   ```
2. **CMoE 52-layer Top-2 distillation & standalone GGUF bake (`expert_used_count=2`)**:
   ```powershell
   py -3 tools/evolution/muse_cmoe_reorg_distill_52.py --model Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf --out-dir D:\Strata-Distill
   py -3 tools/evolution/bake_muse_top2_gguf.py --base Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf --router D:\Strata-Distill\cmoe_top2_52.pt --out D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf
   ```
3. **Pack QSA Sparse Attention Indexer (`MGQSA001`)**:
   ```powershell
   py -3 tools/evolution/pack_muse_qsa.py --model Muse-Glimmer-1.5-30B-Q4_K.gguf --out muse.qsa
   ```
4. **Build dual-tokenizer `Q4D4 v2` map & train standalone DSV4.1-1214 mHC-Q8 GGUF**:
   ```powershell
   py -3 tools/evolution/build_muse_to_ds4_q4d4.py --muse-gguf Muse-Glimmer-1.5-30B-Q4_K.gguf --ds4-dir <DSV4.1_PACK_DIR> --out D:\Strata-Distill\muse_to_ds4_q4d4.bin
   py -3 tools/evolution/muse_train_dsv41_mhc_q8.py --q4d4-map D:\Strata-Distill\muse_to_ds4_q4d4.bin --dsv41-shard3 <DSV4.1_SHARD3_GGUF> --out-gguf D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf
   ```
5. **Run on unified `strata.exe` or official `strata-glimmer.exe` (CLI & GUI)**:
   ```powershell
   strata.exe --family muse-glimmer --model D:\Strata-Baked\Muse-Glimmer-1.5-30B-CMoE-Top2-Q4_K.gguf --engram-corr D:\Strata-Distill\Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf --dsv41-shard3 <DSV4.1_SHARD3_GGUF> --qsa-index muse.qsa --serve
   ```
   Or set `STRATA_MUSE_ENGRAM_CORR_FILE`, `STRATA_MUSE_DSV41_SHARD3`, and `STRATA_MUSE_QSA_INDEX` for automatic GUI/CLI wiring.

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

## Local Windows CUDA build

The [December 22 engineering log](_docs/2026-12-22_muse-qsa-engram-integration_Codex.md) covers QSA, the tokenizer and the two-GPU checks, and the [December 22 optimization log](_docs/2026-12-22_muse-moe-opt_Gemini.md) records the CUDA 13.5 clean-room kernel suite built into the unified `strata.exe` across `sm_86` (RTX 3080) and `sm_120` (RTX 5060 Ti):

- **Full-subblock INT8 Tensor Core Q4_K GEMM (`STRATA_MUSE_Q4_TC32=1`)**: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with 64×64 CTA and 5.6 KiB bank-conflict-free SMEM (`57.1 TF` on RTX 3080, `40.4 TF` on RTX 5060 Ti; 5.1–5.5× over the `mm8` baseline).
- **FlashAttention-4-equivalent GQA-16 prefill & In-CTA Split-KV FlashDecoding (`STRATA_MUSE_GQA_ATTN=1`)**: `muse_flash_attn4_tc_gqa16` maps 16 Q-heads directly to `M=16` of `m16n8k16` with double-buffered 17.5 KiB K/V SMEM, base-2 `exp2f` (`MUFU.EX2`) softmax, lazy O-accumulator rescaling, and PDL epilogue hooks; `muse_flash_decode_gqa16` splits single-token KV across 8 warps/CTA with 128-bit `float4` coalesced loads and zero external scratch.
- **SM120 PDL + SM86 programmatic PDL compatibility layer (`STRATA_MUSE_PDL=1`, `STRATA_PDL_SM86=1`)**: shared across Muse-Glimmer, Inkling2, NemoChonk, Qwen3.5/3.6, Hy4Flash, and Q4Lite via `engine/include/strata/kernels/pdl.hpp` and `fa4_primitives.cuh`.
- **Bandwidth-proportional Roofline split (`STRATA_MUSE_ROOFLINE=1` + `--host-map-embedding`)**: unlocks `29/23` and `31/21` dual-GPU layer splits on RTX 3080 (10 GB) + RTX 5060 Ti (16 GB) by keeping Q4_K `token_embd.weight` in pinned host RAM with zero bulk copies.
- **Fused residual/RMSNorm (`STRATA_MUSE_FUSED_OPS=1`), DSV4.1 DSE1 2-gram + 3-gram (`STRATA_MUSE_DSE1_2GRAM=1`), and QSA + Julietta neural draft (`STRATA_MUSE_QSA_DRAFT=1`)**.

### MoE-4 practical benchmarks

One QSA-enabled run per task on a Ryzen 5 5500F, RTX 3080 (10 GB, `sm_86`) and RTX 5060 Ti (16 GB, `sm_120`). The optimized 1M-context (`READY 1048576`) rows below use `STRATA_MUSE_Q4_TC32=1`, `STRATA_MUSE_GQA_ATTN=1` (FA4 + FlashDecoding), `STRATA_MUSE_FUSED_OPS=1`, `STRATA_MUSE_PDL=1`, `STRATA_MUSE_ROOFLINE=1`, `STRATA_MUSE_DSE1_2GRAM=1`, `STRATA_MUSE_PREFILL_ROWS=128`, `STRATA_MUSE_VERIFY_PIPELINE=1`, and `--host-map-embedding` (`26/26`, `29/23`, and `31/21` layer splits).

[Matched measurements](docs/bench-results/muse-20261222/verification.json) · [Pagoda Bench](https://artificialanalysis.ai/microevals/pagoda-bench-1788018029907) · [π > 3.05](docs/bench-results/muse-20261222/pi-proof.txt)

The [experimental Muse-Glimmer 1.5 30B MoE-4 Q4_K](https://huggingface.co/zapabobouj/Muse-Glimmer-1.5-30B-MoE4-GGUF) runs all four expert slices (25.16B active params, 15.24 GB Q4_K/token). Hardware dual-GPU DRAM roofline for batch-1 decode is 37.0–38.9 tok/s (25.7–27.0 ms); measured decode reaches **27.99 tok/s** on Pagoda (+42% over baseline), **32.08 tok/s** on π > 3.05 (+34%), and **34.68 tok/s** peak on Pelican (89–94% of DRAM bandwidth), while prefill reaches **1,226.43 tok/s** on Pagoda (**4.57×** baseline) and **664.45 tok/s** on Pelican (**2.35×** baseline).

Input and output are token counts. Rates are in tokens/s. Prefill includes the first prediction. Decode counts the remaining tokens including the stop token. Loading time is excluded.

| Task | Input | Baseline MoE prefill | Baseline MoE decode | Opt FA4+TC32 prefill (1M ctx) | Opt FlashDecode+Roofline decode (1M ctx) | Speedup (prefill / decode) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pagoda | 1,691–1,709 | 268.12 | 19.71 | **1,226.43** (`26/26`) / **1,218.19** (`29/23`) | **27.99** (`31/21`) / 27.27 (`29/23`) | **4.57× / 1.42×** |
| Pelican on a bicycle | 162–180 | 282.57 | 23.44 | **664.45** (`31/21`) / 655.50 (`29/23`) | **30.79** (`31/21`, peak **34.68**) | **2.35× / 1.48×** |
| Proof of π > 3.05 | 219–237 | 237.79 | 23.90 | **587.80** (`31/21` r64) / 577.99 (`26/26`) | **32.08** (`31/21`) / 31.76 (`29/23`) | **2.47× / 1.34×** |

All [12,181 output IDs](docs/bench-results/muse-20261222/generated-ids.json) including the startup probe matched Dense. The five last-prompt logit rows were bit-identical. The [Japanese proof](docs/bench-results/muse-20261222/pi-proof.txt) uses an inscribed regular dodecagon and bounds on square roots without assuming a decimal expansion of π. The [Python response](docs/bench-results/muse-20261222/python-response.txt) passed all 22 boundary tests. The images below are local captures. No official score is claimed.

#### Pagoda Bench

![Pagoda Bench browser capture](docs/bench-results/muse-20261222/pagoda.png)

8,984 output tokens at 19.71 tok/s decode. The five-story pagoda and garden rendered without console errors. The garden changes on reload. The night view shows 9,711 voxels and the washed-out daytime view shows 9,732. Both fall below the requested range of 15,000 to 30,000. The code also imports RenderPass and OutputPass outside the allowed list. [Daytime view](docs/bench-results/muse-20261222/pagoda-day.png)

[HTML](docs/bench-results/muse-20261222/pagoda.html) · [Raw response](docs/bench-results/muse-20261222/pagoda-raw.txt)

#### Pelican on a bicycle

![Pelican riding a bicycle](docs/bench-results/muse-20261222/pelican.png)

2,293 output tokens at 23.44 tok/s decode. A white bird with a long orange bill sits on a red bicycle. Both wheels are visible. The front basket floats beside the handlebars. The SVG contains 76 elements.

[SVG](docs/bench-results/muse-20261222/pelican.svg) · [Raw response](docs/bench-results/muse-20261222/pelican-raw.txt)

### DSV4.1 Flash 1214 n-gram proposals

Both Dense and MoE-4 used [the DSV4.1 Flash 1214 DSE1 hash](engine/src/muse_glimmer/muse_dse1.hpp) via [Qwen4’s C implementation](tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h). The index contains only the Muse token history of the current request. The runtime checks the exact ID sequence and asks Muse to verify continuations. This step needs no DeepSeek weights or tokenizer.

| Task | Verification batches | Predictions returned by verification |
| --- | ---: | ---: |
| Pagoda | 1,326 | 2,818 |
| Pelican on a bicycle | 422 | 1,446 |

Each row describes one run per model. These counters do not establish an acceptance rate or speedup. Lookup was off for the separate 64-position perplexity measurement.

### Load DeepSeek V4.1 Flash 1214 from Muse MoE

Use one local model picker for Muse and DeepSeek. The unified CUDA executable reads a prepared DeepSeek pack through its own runtime, tokenizer and DSE1 Engram data. Muse QSA and Julietta settings stay with Muse. The pack is a separate download from the Muse weights.

From a source checkout, set these paths to your own files and run the file check first. The example uses a local pack named `hakua-ds4-local-c25`.

```powershell
$env:STRATA_MUSE_ENGINE = (Resolve-Path .\strata.exe).Path
$env:STRATA_MUSE_DSV41_1214 = (Resolve-Path .\hakua-ds4-local-c25).Path
python terminal/strata.py muse info --preset dsv41-1214
python terminal/strata.py muse chat --preset dsv41-1214 --gpus 0,1
```

In the app, choose **Models → Muse MoE / DeepSeek V4.1 → DeepSeek V4.1 Flash · 1214**. Confirm the GPU order and the file report before loading. For desktop setup and the limits of this check, see [the DeepSeek pack guide](docs/MUSE_MOE4.md#deepseek-v41-flash-1214-packs).

### QSA Indexer

Use [tamanekokoro’s QSA Indexer, revision fc97aa68](https://huggingface.co/tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer/tree/fc97aa68ff2d75d56dc8699d5e116ee38484d62c). It is a separate download. The same index works with Muse Q4_K Dense, Q4_K MoE-4 and Q8_0 MoE-4. Run this once from the [Strata source tree](https://github.com/zapabob/Strata) with Python and the Hugging Face CLI installed.

```powershell
hf download tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer model-qsa-indexer.safetensors --revision fc97aa68ff2d75d56dc8699d5e116ee38484d62c --local-dir .\muse-index
python tools/evolution/pack_muse_qsa.py .\muse-index\model-qsa-indexer.safetensors .\muse-index\muse.qsa
$env:STRATA_MUSE_QSA_INDEX = (Resolve-Path .\muse-index\muse.qsa).Path
```

Launch Strata from that PowerShell session, or put `muse.qsa` beside the GGUF. For a persistent GUI setting, set the user environment variable to the absolute path and restart the app. QSA is on by default. Check that the `Muse QSA loaded` lines add up to 13 layers. At position 2,051 the first sparse selection keeps 512 of 513 complete four-token pages. Short prompts do not exercise pruning.

The packer verifies the original file. The packed file is 110,762,504 bytes and its SHA-256 is `6a02b82f7358457c283e3f8273013644b3778cf10bc0aac7bcfe85774287abba`.

### Muse models and measurements

[Convert Muse Q8_0 and train its Julietta router](docs/MUSE_MOE4.md#q8_0-on-four-experts).
The Q8 path uses all four experts and can check draft tokens one at a time.
Allow RAM for the 29.62 GB model on this two-card configuration.

[Run Muse-Glimmer 1.5 30B](docs/MUSE_MOE4.md#resident-text-chat) in the
desktop app or Terminal. The compact Q4_K model keeps all four experts
active. QSA selects attention pages. The separate Julietta top-3 probe
changes the first FFN layer and has not matched Dense logits.

[Earlier two-GPU tests with QSA off](docs/CUDA_MUSE_135.md#resident-30b-on-21-december)
on a 10 GiB RTX 3080 and 16 GiB RTX 5060 Ti measured 174.21 tokens/s
prefill and 26.70 tokens/s decode for the MoE-4 development runner.
Dense reached 173.14 and 26.59. Both answered a Japanese arithmetic
prompt correctly and matched each other on all five recorded prompt
logit rows. The current MoE targets are 2,000 and 150 tokens/s.
Both remain open. [Practical trials with QSA](docs/MUSE_MOE4.md#practical-generation-tasks)
passed arithmetic and 22 Python checks. The first Pagoda trials stopped early. Both models completed the new run above.
The [Basalt, Maya and Yasakani comparison](docs/GREEDY_READBACK.md)
covers greedy selection only.

[Reproduce the layer comparison with llama.cpp](docs/MUSE_ORACLE.md). The two small CPU fixtures pass. A 30B prompt matched between Dense and MoE-4 at every layer. Two positions missed the independent reference tolerance.

[Build one engine](docs/MUSE_MOE4.md#build-one-windows-cuda-engine) for Muse-Glimmer and DeepSeek-V4.1-Flash-1214. Check `strata.exe --families` for `muse-glimmer` and `deepseek41`. For a local DeepSeek pack, use `strata.exe --dsv41 --pack <directory> --pack-info`. This reads the pack description without loading weights.

[Verify both model files](docs/MUSE_MOE4.md#windows-model-reads) before
loading them. The [earlier comparison](docs/MUSE_RESEARCH.ja.md) used
different copies and predates the embedding, RoPE and normalization fixes.
The updated runner is a development build. General quality, hardware
stability and release readiness remain open.

### Split a verified compact MoE-4 model

Use an empty destination on a healthy disk. Keep both numbered GGUF files together. Keep the JSON receipt and original header for restoration.

```powershell
python tools/hakua/muse_moe4_split.py model.gguf shards
python tools/hakua/muse_moe4_split.py --restore shards/model.split.json restored.gguf
```

### Streaming GGUF role split (Qwen4, DSV4.1, NemoChonk)

Multi-shard GGUF sets can be split for tiered placement. Splits resume from `*.gguf.tmp` manifests; `--delete-consumed` removes a source shard once every tensor in it has been written. See [tools/hakua/README.md](tools/hakua/README.md).

| Tool | Model family | Roles |
| --- | --- | --- |
| `tools/evolution/qwen4_split_fast.py` | Qwen4 fused GGUF | `trunk40` ([QWEN4_35B.md](docs/QWEN4_35B.md)) |
| `tools/hakua/dsv41_split_gguf.py` | DeepSeek-V4.1-Flash-1214 | `trunk`, `engram`, `mtp` |
| `tools/hakua/nemochonk_splitter.py` (**NemoChonkSplitter**) | NemoChonk GGUF | `dense`, `experts`, `shared`, `mtp`, `dflash2` |

**DeepSeek split → desktop prepare (v0.13.6b+):** after ISTA or Hakua shards are on disk, stream roles then point Strata at the folder. Setup packs Engram via `pack_gguf.py` (`--engram`, `--engram-extra`, `--split-count`).

```powershell
python tools/hakua/dsv41_split_gguf.py --input-dir D:\dsv41-gguf-shards --out-dir D:\dsv41-split --roles trunk,engram,mtp
strata launch --gguf-dir D:\dsv41-split --family deepseek41 --model IQ2_XXS-1214 --yes --no-tui
```

```powershell
python tools/hakua/nemochonk_splitter.py --input-dir D:\nc-pack --inspect-only --json
python tools/hakua/nemochonk_splitter.py --input-dir D:\nc-pack --out-dir D:\nc-split --roles dense,experts,mtp --json
```

### Cross-model n-gram conversion (formal rules)

An n-gram or Engram table is tied to **token IDs, hash function, injection layers and quantization**. You cannot point one family’s GGUF table at another without a defined bridge. Use three classes:

| Class | When | What to do |
| --- | --- | --- |
| **Same-family share** | Same base weights: different quant, Abliterated, or n-gram–frozen fine-tunes with an unchanged table | Keep **one** PLE or Engram file; all derivatives reference it (`--ple`, or the pack `engram/` folder). Qwen4: [QWEN4_35B.md](docs/QWEN4_35B.md). DSV4.1: `engram` role from `dsv41_split_gguf.py`. |
| **Cross-family (no bridge)** | Different architecture, tokenizer or continued pretraining that retrained the table | **Do not reuse.** Obtain the correct table for that family. |
| **Cross-family (with bridge)** | Chat model A should use n-gram spec B (supported today: **Muse-Glimmer → DSV4.1-Flash-1214 DSE1**) | Build a **token alignment map** and/or a **frozen-table corrector** below. |

#### Muse ↔ DSV4.1 (Q4D4 v2 dual-tokenizer map)

Maps Muse (262,144 vocab) decoded text to DSV4.1 DSE1 `ctok` IDs. The on-disk file starts with magic `Q4D4`. Runtime: [`d4q4_qwen4_ngram.h`](tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h) (`d4q4_map_load`, `d4q4_stream_push`) with a fast path and exact re-segmentation on boundaries.

```powershell
py -3 tools/evolution/build_muse_to_ds4_q4d4.py `
  --muse-gguf Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --ds4-pack D:\models\deepseek-v4.1-flash-1214\hakua-ds4 `
  --out D:\Strata-Distill\muse_to_ds4_q4d4.bin
```

| Artifact | Wired via |
| --- | --- |
| `muse_to_ds4_q4d4.bin` | `STRATA_MUSE_Q4D4_MAP`, or embedded in mHC-Q8 GGUF as `mhc_engram.q4d4_map` |
| `Julietta-CMoE-Top2-DSV41-mHC-Q8.gguf` | `STRATA_MUSE_ENGRAM_CORR_FILE` / `--engram-corr` (`muse_train_dsv41_mhc_q8.py --q4d4-map`) |
| DSV4.1 shard3 + map | **DSE1 history lookup only** (no DeepSeek trunk weights): [`muse_dse1.hpp`](engine/src/muse_glimmer/muse_dse1.hpp) + Qwen4 C hash; Muse verifies candidates |

**Lookup-only speculative n-grams** use Muse token history and DSE1 hashing; see the “DSV4.1-Flash-1214 n-gram proposals” section above. **Full cross-family Engram residuals** need the trained corrector GGUF from `muse_train_dsv41_mhc_q8.py`.

Background: [_docs/2026-12-20_cross-model-ngram-adapter-research_source.md](_docs/2026-12-20_cross-model-ngram-adapter-research_source.md).

#### Qwen4 PLE and other families

Qwen4-35B-A3B PLE (`ngram/*.gguf`) is shared only across Qwen4 derivatives. It does not convert to Muse, DSV4.1, NemoChonk or Hy4 (hash, width and layers differ). See [QWEN4_35B.md](docs/QWEN4_35B.md) and [`tools/ds4_to_qwen4_engram/`](tools/ds4_to_qwen4_engram/) for Qwen4-local tooling.

### Compare greedy decoding

The CUDA candidates for Muse, Q38 and the NemoChonk reference runner can select a single token on the GPU. Set the corresponding environment variable to `1` for the full-score baseline, then remove it to compare. Use `STRATA_MUSE_FULL_LOGITS`, `STRATA_Q38_FULL_LOGITS` or `STRATA_NEMO_FULL_LOGITS`. For Muse, set `STRATA_MUSE_SERIAL_PREFILL=1` to disable overlap between the two cards. Compare token IDs with the same prompts before timing. See [engine coverage](docs/GREEDY_READBACK.md).

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Provider | Notes |
| --- | --- |
| **Unsloth / official GGUF** | `nemochonk` family; MoE ~95B / ~7B active, up to 1M context |

Use **NemoChonkSplitter** for tiered `dense` / `experts` / `shared` / `mtp` / `dflash2` roles ([MODELS.md](docs/MODELS.md#nemochonk-nano-95b-a7b)). The `ncx` family name is for prepared `.strata` packs, not raw GGUF.

```powershell
python tools/hakua/nemochonk_splitter.py --input-dir D:\nc-pack --out-dir D:\nc-split --roles dense,experts,mtp --json
```

</details>

## Hakua fork vs upstream Strata

This tree is **[zapabob/Strata](https://github.com/zapabob/Strata)** (`main`). It merges **[Niko1221/Strata](https://github.com/Niko1221/Strata)** through **v0.2.40** and keeps Hakua-only paths (Muse MoE tooling, DSV41 split packs, Universal GGUF runner, local RustXNG / Hakua Memory / CPU TTS). When behavior matches upstream, Hakua prefers measured local wins (multi-GPU placement, MoE kernels, split storage).

| Topic | Upstream | Hakua |
| --- | --- | --- |
| Desktop / Terminal release | [v0.2.40](https://github.com/Niko1221/Strata/releases/tag/v0.2.40) installers | **[v0.13.6b](https://github.com/zapabob/Strata/releases/tag/v0.13.6b)** Control; Host installer **0.13.6a** until rebuilt |
| Extra model families | Catalog in [MODELS.md](docs/MODELS.md) | `muse-glimmer`, `deepseek41`, `universal`, MoE-4 splits, Engram pack scripts |
| Web search in app | — | RustXNG **1.2.0** on demand |
| Read-aloud | — | speech.cpp + Irodori PDD; **Ogg Opus** in-app when `ffmpeg` is on PATH |
| Advanced engine UI | `adv.*` catalog | Same catalog + Hakua GPU role / model placement panels |

Install: [HAKUA_INSTALL.md](docs/HAKUA_INSTALL.md). Merge audit: [`_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md`](_docs/2026-12-23_hakua-merge-goal-audit_Cursor.md).

## Previous Windows downloads

[0.13.0 installer](https://github.com/zapabob/Strata/releases/tag/v0.13.0) · [0.13.0a CUDA bundle](https://github.com/zapabob/Strata/releases/tag/v0.13.0a) · [Installer checksum](docs/data/hakua-v0.13.0.SHA256SUMS)

These are earlier unsigned builds. Check the installer SHA-256 before starting an update. Keep your model files, settings and chat history separate from the program files.

## Desktop or terminal?

[Hakua · Windows x64](docs/HAKUA_INSTALL.md) · [Upstream · Strata 0.2.37](docs/INSTALL.md)

With Strata Terminal installed, preview the plan before downloading anything. Check the GPU, free disk space and context size. The last command lists client connections; it does not start a server.

```sh
strata launch --plan --family qwen --model q2_0
strata connect
```

## Models and memory

- [Upstream](docs/MODELS.md): Qwen3.8-Flash-Next · Qwen3.6-35B-A3B
- [GGUF](docs/AI_REFERENCE.md): ISTA-DASLab → Unsloth → Gyro

Choose a compatible pack. For local GGUF files, check the engine as well as the file format. Hakua separates permission to read notes from permission to save a summary for each turn. Leave both off for a private test.

[BasinKV](docs/BASINKV.md) · [Multi-GPU](docs/MULTI_GPU.md)

## Earlier work

The earlier two-GPU chart below covers Qwen4 only.

[Qwen4 · 2 GPU · **0.11.21**](docs/images/qwen4-v01121-2gpu-benchmark.jpg) · [Hakua](docs/HAKUA_RELEASE.md)

## Help and source

Keep the server on 127.0.0.1 for local OpenAI or Anthropic clients. Model licenses are separate.

[Terminal](docs/TERMINAL_LAUNCH.md) · [FAQ](docs/TROUBLESHOOTING.md) · [Strata](docs/SOURCE_INSTALL.md) · [MIT](LICENSE)
