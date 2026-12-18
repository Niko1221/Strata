# Related Work, Novelty Gap & Controlled Ablation Report

**Target Transfer:** DeepSeek-V4.1-Flash-1214 (`DS41214`, 194.56 GiB Q8_0 Engram, L1 + L14, 384M rows/layer, 99,092 compressed vocab, 6144-d/layer) $\to$ Qwen4-35B-A3B (`IQ4_NL` + BF16 native Layer-1 PLE `blk.1.ple_value.weight` / `blk.1.ple_key.weight`, 248k vocab, 2048-d).

---

## 1. Related Work Positioning (2026)

### 1.1 Direct Prior Work
1. **Li et al. (2026-08), *Cross-Model Memory Transfer via Target-Side Reader Adaptation* (`arXiv:2608.17050v1`)**
   - **What it establishes:** Freezes a source-trained Engram table and trains a lightweight target-side reader across heterogeneous model families and tokenizers (Pythia-160M/410M, TinyLlama-1.1B, Qwen3.5-0.8B/2B/4B/9B, Phi-4-mini, LLaMA-2-7B, Mistral-7B-v0.3). Uses a dual-layer, 4-branch reader (`{2, 10}-R4`) to reach 38.5–38.8 average QA accuracy (+19.9% over 32.1 base) and character-span canonicalization for Chinese/Japanese (+2.25% / +1.02% PPL reduction).
   - **Key limitations vs. our setting:**
     - Trains small **33.5M-parameter** Engram tables (`M=65,536`, `d_mem=512`) from scratch using a custom word-boundary / character-span hash during Phase-1 source training. It **cannot** directly reuse already-pretrained 200 GB frontier Engram tables (such as DeepSeek-V4.1) whose rows are indexed by native compressed-vocab token-ID multiplicative XOR hashing.
     - Phase-2 reader adaptation requires **full target-backbone forward/backward passes** over 10–30M tokens (e.g., 3.87 h / 15.8 GPU-hours on LUMI MI250X for 7B).
     - Evaluated only up to 9B targets; no frontier quantized table serving or consumer single-GPU/NVMe C++20 runtime.

2. **Huang & Liu (2026-11), *Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines (SlackTier)* (`arXiv:2611.13413v1`)**
   - **What it establishes:** Analyzes both DeepSeek-V4.1-Flash (203 GB Engram, L1 & L14, 384M rows/layer) and Qwen3.8-Flash-Next (`Qwen4Exp`, 320M rows PLE at Layer 1) on 4×H200 with SGLang + NVMe/RDMA. Shows a **30× prefetch-window asymmetry** between Layer 1 (`0.3 ms`, stalls on uncached NVMe) and Layer 14 (`9.3 ms`, fits uncached NVMe with zero decode overhead).
   - **Key synergy with our work:** Our Layer Ablation (Ablation A) reveals that **DS4 L14-only retains 96.0% of L1+L14's `cos_ple_val`**, enabling cross-model transfer to cut table footprint in half (194.56 GiB $\to$ ~97.3 GiB) while aligning with SlackTier's long-window NVMe tiering.

3. **Cheng et al. (2026-01), *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)* (`arXiv:2601.07372`)**
   - Foundational architecture introducing deterministic multi-head hashed n-gram lookup tables (`O(1)` retrieval) injected via context-aware RMSNorm/sigmoid gating.

### 1.2 Publishable Novelty Gap
- **Pretrained-Native Frontier Reuse:** Zero-retraining reuse of an existing 194.56 GiB Q8_0 DeepSeek-V4.1 Engram artifact via character-offset right-edge dual-tokenizer alignment, preserving DS4.1's native compressed-vocab hash.
- **Backbone-Free PLE Subspace Distillation:** Eliminates target-backbone forward/backward passes entirely by distilling directly into Qwen4-35B-A3B's native BF16 Layer-1 PLE teacher subspace (`blk.1.ple_value.weight`, `blk.1.ple_key.weight`) in **110.7 s** on a single RTX 3080 10 GB.
- **Anisotropy / Train-Mean & Permuted-Key Diagnostics:** Exposes severe anisotropy in native `ple_key` space (`Train-Mean` alone reaches `cos_ple_key = 0.8646`) and verifies genuine cross-model addressing signal via `permuted_keys` collapse.
- **Allocation-Free C++20 + Single-GPU VRAM/NVMe Tiering:** Zero-allocation C++20 `Scratch` (`21,504` floats, bit-level parity with PyTorch) paired with NVMe SSD + GPU VRAM resident row caching for consumer workstations.

---

## 2. Controlled Ablation Results (`out_real/ablation_report.json`)

Evaluated on RTX 3080 (`cuda:1`, BF16 AMP) using the full 2,005-token validation split (`real_distill_cache_20k.npz`, 18,038 train / 2,005 val).

### Ablation A: Layer Contribution & Addressing Integrity (20 epochs, batch=512)

| Condition | `ple_subspace_softmax_kl_val` ↓ | `mse_ple_val` ↓ | `cos_ple_val` ↑ | `cos_ple_key` ↑ | `cos_emb` ↑ | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`both` (L1 + L14)** | **0.029763** | 0.055091 | **0.5306** | **0.8941** | **0.3432** | 26.8s |
| **`l1_only`** | 0.029732 | **0.055012** | 0.5129 | 0.8926 | 0.3284 | 38.1s |
| **`l14_only`** | 0.030893 | 0.056313 | 0.5095 | 0.8918 | 0.3247 | 30.8s |
| **`permuted_keys` (control)** | 0.055743 | 0.090711 | 0.3502 | 0.8404 | 0.1571 | 22.0s |
| `train_mean_baseline` (ref.) | 0.052544 | 0.078511 | 0.4048 | 0.8646 | 0.2555 | — |

### Ablation B: Data-Scaling Curve (20 epochs, fixed 2,005 val)

| `n_train` Tokens | `ple_subspace_softmax_kl_val` ↓ | `mse_ple_val` ↓ | `cos_ple_val` ↑ | `cos_emb` ↑ | Train Time |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2,000 | 0.072343 | 0.136008 | 0.2890 | 0.1111 | 2.3s |
| 5,000 | 0.045560 | 0.084919 | 0.3762 | 0.1798 | 5.6s |
| 10,000 | 0.036177 | 0.066758 | 0.4531 | 0.2543 | 9.3s |
| 18,038 | **0.029763** | **0.055091** | **0.5306** | **0.3432** | 26.8s |

### Ablation C: Heterogeneous Tokenizer Boundary & Script Breakdown (30-epoch `.d4q4`)

| Validation Bucket | Tokens (Share) | `ple_subspace_softmax_kl_val` ↓ | `mse_ple_val` ↓ | `cos_ple_val` ↑ | `cos_emb` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact Span Match** | 1,499 (74.76%) | **0.024324** | **0.044804** | **0.5552** | **0.3855** |
| **Split Boundary Mismatch** | 506 (25.24%) | 0.037902 (+55.8%) | 0.069411 (+54.9%) | 0.5458 | 0.3779 |
| **ASCII / Code** | 1,755 (87.53%) | 0.027989 | 0.050893 | **0.5851** | **0.4149** |
| **CJK (Japanese, etc.)** | 250 (12.47%) | 0.026076 | 0.051864 | 0.3265 | 0.1636 |
