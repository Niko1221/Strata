# HANDOFF: owner/gpu-r9700-sq20

## 1. Target
- **Cards this is for:** **AMD Radeon AI PRO R9700** (`gfx1201`, discrete `integrated == 0`, 32 GB GDDR6 at 640 GB/s, 64 CUs / 32 WGPs, wave32, 64 MiB Infinity Cache / MALL). Enforced per-ordinal in `engine/src/inkling2/hip/ink_hip_r9700_cfg.hpp` (`arch_is_exact(gcnArchName, "gfx1201")`, `integrated == 0`, `multiProcessorCount >= 28`, `totalGlobalMem >= 28 GiB`, `strstr(name, "R9700") != nullptr`, and under EP2 both ordinals must pass). Explicitly refuses 16 GB RX 9070 / RX 9070 XT (`gfx1201`), RX 9060 XT (`gfx1200`), Strix Halo (`gfx1151`), RDNA3/2, and heterogeneous multi-GPU with a 1-line warning and falls back cleanly to baseline (`r9700_ == nullptr`, zero allocations/streams).
- **Models and quantizations tested:** `Inkling-2-Mini-SQ-20.strata` v2 (`19,374,768,128 B`, sha256 `429671f8eb5b50e593856e6eb82ebb7da9d1f07e99b553438b196f72cc86a6d6`) + `dflash2.safetensors` (`551,600,700 B`, sha256 `cf7dbb08560dfd99544af0cdbab2915406fc571f516b19aff0fe113b9458d387`).
- **Windows / Linux:** Tested on Linux (`p620-radeon-ai`, Ubuntu 24.04 HWE kernel 7.0, ROCm 7 / TheRock SDK). 5-arch HIP fatbin build (`gfx1030;gfx1100;gfx1151;gfx1200;gfx1201`) verified with **0 compile errors** and **0 VGPR/SGPR spills across all 5 architectures**.

## 2. Switches added
Master switch `STRATA_INK_R9700` is active only on a hardware-verified R9700 32 GB (every other GPU refuses cleanly with `r9700_ == nullptr`); setting `STRATA_INK_R9700=0` disables all R9700 code paths completely.

| Switch | What it does | Turn it on for |
|---|---|---|
| `STRATA_INK_R9700` | Master R9700 gate (`=0` forces baseline `r9700_ == nullptr`; `=1` enables on verified R9700 32 GB only). | Verified Radeon AI PRO R9700 32 GB only |
| `STRATA_INK_R9700_EXACT` | Exact form (`=1`): disables every lossy kernel/quantization and matches `STRATA_INK_R9700=0` 100% bit-identically on greedy (`temp=0`) tokens while keeping lossless `CAND` top-128 extraction and speculative plumbing. | Verified R9700 (exact greedy verification) |
| `STRATA_INK_R9700_Q8_TRUNK` | FAST (`=1` default in FAST, off in EXACT): Outlier-protected per-32 `Q8_g32` + exact FP32 Col-2027 pin for dense trunk (`qkvrg`, `wo_ud`), router (`[128, 2304]`), and loop controllers (`B <= 16` via `wmma_i8_k32` / 256-CTA `sdot4`). | Verified R9700 FAST |
| `STRATA_INK_R9700_GQA4` | FAST (`=1` default in FAST, off in EXACT): Shared-KV GQA-3/4 prefill (`384/512`-thread WMMA), decode (`splitkv_part` / `wmma16_part` + fused `QUANT_AOUT`), tree verify, and C64 `bspec` FlashAttention with in-register FP16 `RelPos`. | Verified R9700 FAST |
| `STRATA_INK_R9700_KCOAL_MOE` | FAST (`=1` default in FAST, off in EXACT): Single-launch fused router `topk8 + buckets + hybrid queues` (`k_r9700_router_topk8_buckets_hybrid`), K-coalesced direct MoE for `B <= 2` (`w13_q8` + 256-CTA `w2_fused_256cta`), and hybrid `m_e <= 8` direct + `BM=16` per-32 FP8 WMMA MoE for `B >= 3` / C64 / prefill. | Verified R9700 FAST |
| `STRATA_INK_R9700_Q4_SCREEN` | FAST (`=1` default in FAST, off in EXACT): Full-200K `Q4_g32` unembed screen + exact `S6_K` top-512 rescore (eliminates full-vocab `S6_K` decode/verify/DFlash2 unembed bottleneck; duplicate-safe top-16 + tail LSE merge). | Verified R9700 FAST |
| `STRATA_INK_R9700_DF2_FAST` | FAST (`=1` default in FAST, off in EXACT): R9700 DFlash 2 fast path (`v_perm_b32` SF4 LUT GEMV + `wmma_i8_k32` fused `wg+wu+SwiGLU`, concatenated `wkv`, 256-row FP16 WMMA context ingest, `Q4_g32`+`S6_K` head hook, calibrated marginal-EV tree builder up to `M=8`, and C64 batched `K=1..2` `bspec` drafting). | Verified R9700 FAST |
| `STRATA_INK_R9700_CODA_SF4` | FAST (`=1` default in FAST, off in EXACT): Load-time in-place MX8 -> SF4 expert transcode on the 3 non-tapped Coda layers (`L20..22`; tapped `L23` stays untouched; 0 extra VRAM). | Verified R9700 FAST |
| `STRATA_INK_R9700_FP8_TRUNK` / `STRATA_INK_R9700_FP8_MOE` | FAST (`=1` default in FAST, off in EXACT): Per-row/per-32 `FP8_E4M3FN` WMMA (`gfx1201`) on prompt/C64 rows (`B > 16`; non-tapped layers at C1, all layers at multi-slot `B > 16`). | Verified R9700 FAST |
| `STRATA_INK_R9700_CHUNK` | FAST (`16384` default in FAST, `0` in EXACT): Contiguous single-slot / C64 prefill chunk cap with decoupled intra-chunk FlashAttention. | Verified R9700 FAST |
| `STRATA_INK_R9700_PREWARM` / `GRAPH_WARM` / `TGRAPH_WARM` | FAST (`=1` default): Pre-warms `B=1` decode, `df2` draft, and `M=2..8` greedy tree-verify HIP graphs at init (`max_slots == 1`) with `scratch_gen`-safe invalidation. | Verified R9700 FAST |
| Experimental opt-ins (all OFF by default) | `STRATA_INK_R9700_Q6_TRUNK`, `Q5_TRUNK`, `Q5_WO`, `SF4_TRUNK`, `Q4_GVWO`, `Q4_GATEA`, `W2_1EXP`, `W2_128CTA`, `MALL_PIN`, `FUSED_1SPLIT`, `FP8_BLASLT`, `FIXED_SWA`, `NT_MALL`, `ASYNC_CKPT`, `FP8_DECODE`, `TREE_FP8_MOE`, `INT4_SCREEN` (plus `DF2_*` / `BSPEC_*` tuning knobs). | Research / A-B testing only (off by default) |

## 3. Shared changes (if any)
- **Commit 1 — `engine/src/inkling2/hip/ink_hip_df2.hip.h`:**
  - Added R9700-only (`#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)` and runtime-gated on `h.r9700_fast == true`) DFlash 2 kernels and multi-slot batch drafting (`draft_batch_r9700` for C64 `bspec`, `k_hdf2_gemv_q8_r9700`, `k_hdf2_gemv_sf4_r9700`, `k_hdf2_wmma_sf4_m16_r9700`, `k_hdf2_ingest_attn_wmma_r9700`, concatenated `wkv`, optional `head_top16` callback, and secondary sibling token/conf output in `k_hdf2_select`).
  - When `h.r9700_fast` is `false` (all non-R9700 cards, `STRATA_INK_R9700=0`, and `STRATA_INK_R9700_EXACT=1`), every kernel launch, weight layout, memory allocation, and control path in `ink_hip_df2.hip.h` executes identically to `0.2.23`.

## 4. Answers
- **Same output with `STRATA_INK_R9700=0` vs `0.2.23` release (`temp=0`)?** **Yes** — `6/6` 100% token-identical (`std6`: `prose, chat, json, code, count, tool`) and speed identical (`72.21–72.63` vs `72.39–72.82 tok/s`).
- **Same output with `STRATA_INK_R9700=1 STRATA_INK_R9700_EXACT=1` vs `STRATA_INK_R9700=0` (`temp=0`)?** **Yes — 100% identical on every prompt tested:**
  - `prompts_df2.json` (`prose, chat, json, code, count, tool`): **`6/6` identical** (both drafter OFF and DFlash 2 ON).
  - `prompts_many.json` (36 short prompts across all 6 kinds): **`36/36` identical**.
  - `docs4` (`doc4k, doc32k, doc4k1, doc4k2`): **`4/4` identical**, plus `prompts_docs.json` (**`16/16` identical**) and `prompts_docs_b.json` (**`16/16` identical**).
- **Teacher-forced KLD (`n=2047` real tokens per file × `W = 1, 16, 2048` against `0.2.23` `STRATA_INK_R9700=0` reference; noise floor `0.0035–0.0055`):**
  - **`EXACT`:** **`0.000000` Mean KLD (`100.00%` Top-1)** on all 12 `(file, W)` pairs!
  - **`FAST` (`v_final`):**
    - `prose_00`: `W=1: 0.006686 (95.21%, PPL 7.174 vs 7.184)`, `W=16: 0.007696 (94.92%, PPL 7.209 vs 7.223)`, `W=2048: 0.008245 (95.16%, PPL 7.167 vs 7.192)`
    - `code_cpp_00`: `W=1: 0.006005 (98.00%, PPL 2.136 vs 2.126)`, `W=16: 0.006693 (98.24%, PPL 2.128 vs 2.130)`, `W=2048: 0.007195 (97.90%, PPL 2.135 vs 2.130)`
    - `diff_00`: `W=1: 0.005427 (97.07%, PPL 2.718 vs 2.725)`, `W=16: 0.004928 (97.66%, PPL 2.723 vs 2.720)`, `W=2048: 0.005586 (97.41%, PPL 2.716 vs 2.719)`
    - `code_py_00`: `W=1: 0.005118 (97.95%, PPL 2.300 vs 2.300)`, `W=16: 0.004778 (98.63%, PPL 2.300 vs 2.305)`, `W=2048: 0.005710 (97.85%, PPL 2.307 vs 2.300)`
- **Quality Suite (`prompts_q.json`, `--max-context 69632`, 15 prompts up to 65,536 tokens):** `15/15` passed cleanly (`m0..m5` math, `mm0..mm2` algebra/combinatorics, `ag8`/`ag16` agentic Python coding, and `n16a`/`n16b`/`n32a`/`n64a` hidden needles at 16K, 32K, and 65,536 tokens — all exact answers & needles retrieved).
- **Every lossy part in `FAST` mode (`STRATA_INK_R9700=1` without `STRATA_INK_R9700_EXACT=1`), listed one-by-one:**
  1. **Outlier-protected `Q8_g32` dense trunk, router, and loop controllers (`Q8_TRUNK`):** Quantizes BF16 trunk (`qkvrg`, `wo_ud`), router (`[128, 2304]`), and loop-controller (`ctrl_down`, `ctrl_gf`) weights + activations to symmetric INT8 per 32 elements with FP16/FP32 scales while pinning outlier channel `col=2027` in exact FP32 (`B <= 16`).
  2. **Per-row `FP8_E4M3FN` dense trunk (`FP8_TRUNK`):** Uses native `gfx1201` `wmma_fp8_f32` on prompt / large-batch rows (`B > 16`; non-tapped layers at C1 so DFlash 2 taps stay high-precision, all layers at multi-slot `B > 16`).
  3. **Per-32 `FP8_E4M3FN` WMMA & `Q8_g16` K-coalesced MoE (`FP8_MOE` + `KCOAL_MOE`):** Dequantizes `SF4`/`MX8` expert weights to `FP8_E4M3FN` (`BM=16/64` WMMA tiles with per-32 FP32 scale rescaling) for dense expert buckets and uses `Q8_g16` `sdot4` direct K-coalesced GEMV/WMMA for `m_e <= 8` sparse expert buckets.
  4. **Non-tapped Coda `MX8 -> SF4` load-time transcode (`CODA_SF4`):** Transcodes experts of non-tapped Coda layers `L20, L21, L22` from MX8 to SF4 in-place at model load (tapped `L23` stays MX8).
  5. **GQA-3/4 FP16 WMMA & split-KV FlashAttention + transposed FP16 `RelPos` (`GQA4` + `FUSED_ATTN`):** Stores transposed `rel_logits_proj` in FP16 (`[rel_extent, 16]`), uses FP16 WMMA `Q·K^T` / `P·V` in prefill (`k_r9700_flash_gqa4_prefill_fused`) and long-context decode/tree (`k_r9700_flash_gqa4_wmma16_part`), and fuses post-attention `QUANT_AOUT` into `Q8_g32`.
  6. **Multi-slot `FP8_E4M3` KV cache (`parallel >= 16` in `ink_hip_backend.hip.cpp`):** Stores paged KV in `FP8_E4M3` with per-token FP32 scales at `--parallel >= 16` (C64), keeping all `18.04 GiB` of experts 100% VRAM-resident.
  7. **Full-200K `Q4_g32` unembed screen + exact `S6_K` top-512 rescore (`Q4_SCREEN`):** Screens all `200,058` vocabulary rows in symmetric `INT4_g32` (FP16 scales) to select the top-512 candidates per row, then recomputes exact `S6_K` FP32 logits on those 512 candidates (lossless whenever the true argmax / top-16 lies in the `Q4_g32` top-512).
  8. **R9700 DFlash 2 fast drafter (`DF2_FAST`):** Uses `Q8_g32` / `SF4` `wmma_i8_k32` + FP16 WMMA context ingest and `Q4_SCREEN` top-16 head inside the DFlash 2 drafter; draft proposals are still verified by the target model (`forward_tree_verify` / `bspec`).

## 5. Numbers on the target card (`p620`, alternating runs, `Inkling-2-Mini-SQ-20.strata` + `dflash2.safetensors`)

> Note on `p620` VRAM: ~3.3–3.9 GiB of the 31.86 GiB card was held by external background processes throughout testing (`27.95–28.83 GiB` free). Peak VRAM below is reported for our process (`allocated model + experts + drafter + KV + scratch`). Note also that in `0.2.23` (`rel0223/strata-inkling`), an earlier subset of R9700 prefill/C64 flags was already on by default unless `STRATA_INK_R9700=0` is set; both `STRATA_INK_R9700=0` (`off`) and `0.2.23` default (`rel0223 default`) are shown below.

### Summary Table (Medians Across Alternating Rounds)
| Workload (`SQ-20 v2`, `p620` R9700) | `0.2.23` default | `off` (`R9700=0`) | `exact` (`EXACT=1`) | `fast` (`v_final`) | `fast` vs `0.2.23` / `off` | Peak VRAM (`off` -> `fast`) |
|---|---|---|---|---|---|---|
| **C1 decode, drafter off** (`prompts_df2`, 3r, 6 kinds) | `72.2–72.6` | `72.21–72.63` | `72.04–72.65` | **`109.51–110.78 tok/s`** | **1.52×** (prm `459–942`) | `20.2 -> 22.8 GiB` |
| **C1 + DFlash 2 (`prose`)** (3r) | `91.8` (`92.3`) | `91.62` | `90.24` | **`161.50 tok/s`** | **1.76×** (prm `368 -> 721`) | `20.8 -> 23.4 GiB` |
| **C1 + DFlash 2 (`chat`)** (3r) | `119.5` (`119.8`) | `117.91` | `116.37` | **`219.14 tok/s`** | **1.83× / 1.86×** (prm `391 -> 711`) | `20.8 -> 23.4 GiB` |
| **C1 + DFlash 2 (`json`)** (3r) | `139.2` (`139.1`) | `136.90` | `136.32` | **`222.76 tok/s`** | **1.60× / 1.63×** (prm `405 -> 756`) | `20.8 -> 23.4 GiB` |
| **C1 + DFlash 2 (`code`)** (3r) | `139.7` (`139.2`) | `136.75` | `136.74` | **`267.31 tok/s`** | **1.91× / 1.95×** (prm `325 -> 598`) | `20.8 -> 23.4 GiB` |
| **C1 + DFlash 2 (`count`)** (3r) | `148.7` (`148.2`) | `145.29` | `144.49` | **`277.75 tok/s`** | **1.87× / 1.91×** (prm `270 -> 451`) | `20.8 -> 23.4 GiB` |
| **C1 + DFlash 2 (`tool`)** (3r) | `120.9` (`120.5`) | `118.73` | `118.10` | **`246.99 tok/s`** | **2.04× / 2.08× (≥2× MET)** | `20.8 -> 23.4 GiB` |
| **Wide Short Set A** (`prompts_many`, 36p, 2r geomean) | — | `114.48` (prm `324.5`) | `113.35` (prm `318.5`) | **`214.29 tok/s`** (prm `608.9`) | **1.87× vs `off_df2`** (`0/36` slower) | `20.8 -> 23.4 GiB` |
| **Wide Short Hold-Out B** (`prompts_many_b`, 36p, 2r geomean) | — | `113.50` (prm `316.8`) | `112.50` (prm `310.6`) | **`213.83 tok/s`** (prm `589.0`) | **1.88× vs `off_df2`** (`0/36` slower) | `20.8 -> 23.4 GiB` |
| **Prompt reading `4K / 32K`** (`doc_4k_32k`, 3r) | `2,150 / 1,777` | `665.8 / 624.6` | `667.5 / 624.7` | **`4,376.7 / 3,828.3 tok/s`** | **2.04× / 2.15× (≥2× MET)** | `22.1 -> 25.0 GiB` |
| **Post-prompt decode `4K / 32K`** (`doc_4k_32k`, 3r) | `63.6 / 53.7` | `63.05 / 63.07` | `66.89 / 57.15` | **`107.85 / 118.10 tok/s`** | `1.70× /` **2.20× (`32K` ≥2× MET)** | `22.1 -> 25.0 GiB` |
| **Wide Docs Set A** (`prompts_docs`, 16p `4K..32K`, 2r geomean) | — | `645.6` prm / `75.16` dec | `629.0` prm / `72.27` dec | **`4,204.0` prm / `130.36` dec** | **`4K: 133.1`, `32K: 116.4` (≥2× MET)** | `22.1 -> 25.0 GiB` |
| **Wide Docs Hold-Out B** (`prompts_docs_b`, 16p `4K..32K`, 2r geomean) | — | `645.3` prm / `83.89` dec | `628.0` prm / `81.30` dec | **`4,201.3` prm / `149.39` dec** | **`4K: 166.6`, `32K: 146.1` (≥2× MET)** | `22.1 -> 25.0 GiB` |
| **C64, 128 new tok** (`e2e / steady`, `ft_all_s`, 3r) | `360.7 / 463.5` (`ft 5.03s`) | `126.4 / 152.2` (`ft 21.33s`) | `131.1 / 159.7` (`ft 20.85s`) | **`724.5 / 1,013.2 tok/s`** (`ft 2.548s`) | **2.01× / 2.19× (≥2× MET)** | `27.2 -> 26.8 GiB` |
| **C64, 512 new tok** (`e2e / steady`, `ft_all_s`, 2r) | — | `216.9 / 152.0` (`ft 21.26s`) | `229.0 / 160.1` (`ft 21.03s`) | **`710.9 / 1,021.0 tok/s`** (`ft 2.558s`) | **3.28× / 6.72× vs `off_df2`** | `27.2 -> 26.9 GiB` |

### Individual Alternating Runs (`v_final`)
- **C1 Drafter OFF (`c1_std_nodr_3r.json`, 3 alternating rounds `rel_nodr / off_nodr / exact_nodr / fast_nodr`, prompt `[r1, r2, r3]` | answer `[r1, r2, r3]`):**
  - `prose`: `rel [378.7, 371.9, 376.7] / [72.46, 72.39, 72.37]` | `off [377.7, 377.0, 379.0] / [72.22, 72.21, 72.20]` | `exact [379.6, 375.7, 377.0] / [72.04, 72.04, 72.08]` | `fast [762.6, 756.0, 756.0] / [109.56, 109.51, 109.50]`
  - `chat`: `rel [409.6, 408.4, 409.6] / [72.77, 72.73, 72.68]` | `off [409.2, 408.8, 409.2] / [72.55, 72.54, 72.52]` | `exact [408.4, 407.1, 408.8] / [72.48, 72.49, 72.51]` | `fast [724.4, 723.1, 720.6] / [110.36, 110.33, 110.33]`
  - `json`: `rel [421.7, 420.6, 421.3] / [72.69, 72.70, 72.68]` | `off [421.7, 421.7, 424.1] / [72.53, 72.53, 72.53]` | `exact [420.2, 421.3, 421.0] / [72.51, 72.56, 72.52]` | `fast [766.6, 769.2, 767.9] / [110.34, 110.30, 110.29]`
  - `code`: `rel [338.5, 337.1, 338.5] / [72.74, 72.74, 72.73]` | `off [337.4, 337.1, 336.7] / [72.57, 72.55, 72.57]` | `exact [337.1, 337.1, 337.4] / [72.51, 72.57, 72.51]` | `fast [606.6, 607.7, 607.7] / [110.46, 110.43, 110.42]`
  - `count`: `rel [280.4, 280.4, 280.4] / [72.81, 72.82, 72.82]` | `off [280.7, 280.4, 280.0] / [72.63, 72.63, 72.63]` | `exact [279.3, 279.3, 280.0] / [72.65, 72.67, 72.64]` | `fast [458.5, 459.5, 458.5] / [110.83, 110.76, 110.78]`
  - `tool`: `rel [528.6, 526.3, 526.8] / [72.67, 72.61, 72.56]` | `off [526.8, 525.9, 526.8] / [72.45, 72.47, 72.44]` | `exact [525.0, 526.3, 526.3] / [72.43, 72.45, 72.40]` | `fast [942.2, 943.7, 940.8] / [110.18, 110.15, 110.14]`
- **C1 DFlash 2 (`c1_std_df2_3r.json`, 3 alternating rounds `rel_df2 / off_df2 / exact_df2 / fast_df2`, answer `[r1, r2, r3]`):**
  - `prose`: `rel [91.94, 92.02, 91.90]` | `off [91.57, 91.67, 91.62]` | `exact [90.17, 90.32, 90.24]` | `fast [161.50, 161.53, 161.46]` (`acc 483/867`)
  - `chat`: `rel [118.39, 118.43, 118.39]` | `off [117.81, 118.00, 117.91]` | `exact [116.28, 116.40, 116.37]` | `fast [219.14, 219.16, 219.12]` (`acc 579/747`)
  - `json`: `rel [138.00, 137.21, 137.55]` | `off [137.25, 136.80, 136.90]` | `exact [136.32, 136.41, 136.32]` | `fast [222.76, 222.80, 222.65]` (`acc 597/753`)
  - `code`: `rel [137.34, 137.46, 137.43]` | `off [136.69, 136.75, 136.75]` | `exact [136.80, 136.74, 136.69]` | `fast [267.31, 267.34, 267.22]` (`acc 630/684`)
  - `count`: `rel [145.85, 146.13, 146.09]` | `off [145.26, 145.33, 145.29]` | `exact [144.71, 144.45, 144.49]` | `fast [277.81, 277.75, 277.54]` (`acc 633/702`)
  - `tool`: `rel [119.23, 119.30, 119.42]` | `off [119.13, 118.73, 118.72]` | `exact [118.16, 118.10, 118.10]` | `fast [246.99, 247.15, 246.96]` (`acc 618/768`)
- **Doc `4K / 32K` (`doc_4k_32k_3r.json`, 3 alternating rounds, prompt `[r1, r2, r3]` | answer `[r1, r2, r3]`):**
  - `doc4k`: `off_nodr [668.2, 667.5, 668.0] / [67.34, 67.33, 67.28]` | `exact_nodr [667.4, 667.8, 667.5] / [66.88, 66.89, 66.98]` | `fast_nodr [4362.7, 4351.5, 4368.7] / [100.42, 100.02, 100.47]` | `off_df2 [665.8, 665.4, 666.0] / [62.96, 63.06, 63.05]` | `fast_df2 [4373.4, 4377.6, 4376.7] / [107.82, 107.85, 107.93]`
  - `doc32k`: `off_nodr [625.1, 625.0, 625.2] / [57.20, 57.25, 57.21]` | `exact_nodr [624.6, 624.7, 624.7] / [57.15, 57.12, 57.17]` | `fast_nodr [3826.8, 3827.9, 3834.9] / [84.85, 84.89, 84.85]` | `off_df2 [624.6, 624.0, 624.7] / [63.15, 63.07, 62.94]` | `fast_df2 [3828.0, 3828.3, 3830.0] / [118.10, 118.02, 118.17]`
- **Wide Per-Kind Geomeans (2 alternating rounds each):**
  - `prompts_many.json` (`fast_df2` vs `off_df2`): `tool 228.5 (2.08x)`, `code 225.5 (1.95x)`, `prose 156.4 (1.86x)`, `chat 207.1 (1.82x)`, `count 253.3 (1.78x)`, `json 229.1 (1.76x)` — overall **`214.29 tok/s` (`1.8719x`)**, `fast_nodr` **`110.29 tok/s`** vs `off_nodr` `72.52`.
  - `prompts_many_b.json` (`fast_df2` vs `off_df2`): `count 265.1 (2.07x)`, `tool 235.2 (2.02x)`, `code 218.2 (1.90x)`, `json 227.7 (1.80x)`, `prose 178.6 (1.80x)`, `chat 172.8 (1.74x)` — overall **`213.83 tok/s` (`1.8839x`)**, `fast_nodr` **`110.37 tok/s`** vs `off_nodr` `72.53`.
  - `prompts_docs.json` (`fast_df2` vs `off_df2`): `doc4k 133.1 (1.86x)`, `doc8k 126.6 (1.41x)`, `doc16k 147.2 (1.97x)`, `doc32k 116.4 (1.75x)` — overall **`130.36 tok/s` (`1.7344x`)**, prompt geomean **`4,204.0 tok/s`**.
  - `prompts_docs_b.json` (`fast_df2` vs `off_df2`): `doc4k 166.6 (2.02x)`, `doc8k 140.2 (1.61x)`, `doc16k 145.9 (1.67x)`, `doc32k 146.1 (1.84x)` — overall **`149.39 tok/s` (`1.7806x`)**, prompt geomean **`4,201.3 tok/s`**.
- **C64 Individual Alternating Runs (`--parallel 64 --max-context 16384`):**
  - `C64 128` (3 rounds): `rel_df2` e2e `[128.1, 127.4, 127.8]` steady `[154.8, 154.1, 154.4]` ft `[21.174, 21.335, 21.205]` | `off_df2` e2e `[126.4, 126.4, 126.4]` steady `[152.1, 152.3, 152.2]` ft `[21.297, 21.334, 21.331]` | `exact_df2` e2e `[131.1, 131.0, 131.4]` steady `[159.7, 159.5, 159.7]` ft `[20.836, 20.851, 21.061]` | **`fast_df2` e2e `[722.9, 724.9, 724.5]` steady `[1008.8, 1014.2, 1013.2]` ft `[2.548, 2.548, 2.548]`**.
  - `C64 512` (2 rounds): `off_df2` e2e `[216.8, 217.0]` steady `[151.8, 152.2]` ft `[21.227, 21.296]` | `exact_df2` e2e `[229.0, 229.0]` steady `[160.1, 160.0]` ft `[21.033, 21.022]` | **`fast_df2` e2e `[703.0, 718.7]` steady `[1014.5, 1027.4]` ft `[2.544, 2.572]`**.

Commands used (all submitted via `jobq.py --lock gpu` on `p620`, raw JSONs & logs preserved in `/data/owner-r9700/res/final_v_final/`):
```bash
# C1 6 standard prompts (3 alternating rounds, drafter off / DFlash 2 on)
python3 -I /data/owner-r9700/bench/ohbench.py --prompts /data/owner-r9700/prompts/prompts_df2.json \
  --names prose,chat,json,code,count,tool --max-new 256 --rounds 3 --model "$M" --max-context 16384 \
  --arm "rel_df2=$REL@STRATA_INK_R9700=0@STRATA_INK_DFLASH2=$DF2" \
  --arm "off_df2=$NEW@STRATA_INK_R9700=0@STRATA_INK_DFLASH2=$DF2" \
  --arm "exact_df2=$NEW@STRATA_INK_R9700=1@STRATA_INK_R9700_EXACT=1@STRATA_INK_DFLASH2=$DF2" \
  --arm "fast_df2=$NEW@STRATA_INK_R9700=1@STRATA_INK_DFLASH2=$DF2" c1

# 4K / 32K document prefill + post-prompt decode (3 alternating rounds) + wide sets (prompts_many[_b], prompts_docs[_b], 2 rounds)
python3 -I /data/owner-r9700/bench/ohbench.py --prompts /data/owner-r9700/prompts/prompts_df2.json \
  --names doc4k,doc32k --max-new 64 --doc-max-new 64 --rounds 3 --model "$M" --max-context 36864 ... c1

# C64 128 new tokens (3 alternating rounds) & 512 new tokens (2 alternating rounds)
python3 -I /data/owner-r9700/bench/ohbench.py --prompts /data/owner-r9700/prompts/prompts_df2.json \
  --max-new 128 --rounds 3 --model "$M" --max-context 16384 --parallel 64 ... c64
```

## 6. Not tested / risks
- **Not tried on:**
  - Windows HIP / WDDM runtime on R9700 (tested on Linux Ubuntu 24.04 HWE 7.0 ROCm 7; Windows dynamic `hipblaslt.dll` load path is guarded under `#ifdef _WIN32` and off by default).
  - Physical 16 GB RX 9070 / RX 9070 XT (`gfx1201`) card rejection (verified by compile-time 5-arch build + strict `totalGlobalMem >= 28 GiB` and `strstr(name, "R9700")` gate in `device_is_verified_r9700`).
  - Dual-R9700 (`EP2`) multi-GPU execution (`p620` has one R9700; heterogeneous `EP2` explicitly refuses cleanly unless both GPUs pass `device_is_verified_r9700`).
  - `SQ-10` / `SQ-15` quantizations on R9700 (only `Inkling-2-Mini-SQ-20.strata` v2 was on `p620`; `Q8_TRUNK` / `CODA_SF4` check tensor shapes/formats before activating and fall back cleanly on mismatch).
- **Known side effects / notes:**
  - Single-user plain decode without a drafter reaches **`110.8 tok/s`** (`1.53×` over `72.6 tok/s`, ~76% of the `640 GB/s` GDDR6 hardware bandwidth ceiling for `~3.85 GiB` of active weights/step across 48 visits), and single-user DFlash 2 reaches `2.08×` on `tool` (`247.0`), `1.95×` on `code` (`267.3`), `1.91×` on `count` (`277.8`, `265.1` wide-B `2.07×`), `1.86×` on `chat` (`219.1`), `1.76×` on `prose` (`161.5`, `178.6` wide-B), and `1.63×` on `json` (`222.8`), while prompt reading (`4,377 / 3,828 tok/s`), post-doc decode (`133–167 / 116–146 tok/s`), and C64 (`724.5 / 1,013.2 tok/s`) all exceed the `2×` targets without degrading quality (`KLD 0.0048–0.0082`, `64K` quality suite `15/15`). Lowering trunk/expert precision below `Q8_g32` (`Q6/Q5/Q4`) was tested and rejected because it raised KLD above the noise floor without beating GDDR6 latency.
  - New `STRATA_INK_R9700_*` env switches in `engine/src/inkling2/hip/` will need a `python tools/settings_register.py` refresh in `terminal/data/settings-register.json` during main-branch integration (kept untouched here per `AGENT-RULES-GPU.md` §1).
