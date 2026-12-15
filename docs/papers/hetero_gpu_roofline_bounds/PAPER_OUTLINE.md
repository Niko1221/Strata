# Physical Performance Bounds for Heterogeneous GPU LLM Inference: A Formally Verified Communication-Aware Roofline Model

**Working Title (3rd Paper in the Hakua / Strata Series)**
1. *PhotonMHC* — Geometric structure of residual streams & Light-Cone sparse attention
2. *Minimum-Reset Certificates* — Algorithmic limits of state restoration & anti-divergence guards
3. ***Physical Performance Bounds for Heterogeneous GPU LLM Inference: A Formally Verified Communication-Aware Roofline Model*** *(this paper)* — Physical resource bounds, Lean 4 formalization, Minimum-Reset rollback coupling ($T_{\mathrm{reset}}(k)$), and Nsight Roofline saturation on mixed-generation consumer GPUs

---

## Abstract (Draft)
Consumer-grade LLM serving increasingly relies on heterogeneous multi-GPU rigs (e.g., Blackwell RTX 5060 Ti 16 GB paired with Ampere RTX 3080 10 GB over PCIe WDDM without hardware NVLink/P2P). Naive bandwidth aggregation ($B_1 + B_2$) dramatically overstates achievable single-sequence decode throughput under sequential layer splitting, while ignoring two first-class terms in modern sparse MoE + Per-Layer Embedding (PLE) architectures (e.g., Qwen4-35B-A3B): non-overlapped host-staged inter-GPU hand-off ($T_{\mathrm{comm}}$) and storage/OS-cache PLE row I/O ($T_{\mathrm{PLE}}$). We derive an extended sequential heterogeneous Roofline lower bound $T_{\min}(\text{window}) \ge \sum_{i} \max(F_i/P_i, M_i/B_i) + T_{\mathrm{comm}} + T_{\mathrm{PLE}}$, prove its core properties (strict sub-additivity vs. naive bandwidth summation, $\eta_{\mathrm{roof}} \le 1$, and speculative-decoding work-amortization monotonicity) in **Lean 4** (`HeteroRoofline.lean`, zero `sorry`), and validate the bound empirically on **Strata Hakua v0.12.2** across 1K–131K filled contexts with NVIDIA Nsight Systems (`nsys`) and Nsight Compute (`ncu`).

---

## Section Plan

### 1. Introduction: Physical Upper Bound vs. Practical Saturation
- Why "physical theoretical upper bound" must be separated from "empirical saturation under a given implementation and hardware topology".
- Reference baseline: Strata Hakua v0.12.2 on RTX 5060 Ti 16 GB (`448 GB/s`, `sm_120`) + RTX 3080 10 GB (`760 GB/s`, `sm_86`), Qwen4-35B-A3B `Q4_K_M` (`--max-context 131072`): **~3,200 tok/s prefill**, **~150 tok/s decode** (and `133.44 -> 267.45 tok/s` with `--suffix-draft 3` on `IQ3_S`).
- Distinction between *configured context* (`131,072`) and *filled prompt depth* (`1K, 8K, 32K, 64K, 128K`).

### 2. Extended Heterogeneous Roofline Model
- Formal model of sequential $K$-GPU layer split:
  $$T_{\min}(\text{window}) = \sum_{i=1}^{K} \max\!\left(\frac{F_i}{P_i}, \frac{M_i}{B_i}\right) + T_{\mathrm{comm}} + T_{\mathrm{PLE}}$$
  $$R_{\mathrm{upper}} = \frac{\mathbb{E}[\alpha]}{T_{\min}(\text{window})}, \qquad \eta_{\mathrm{roof}} = \frac{R_{\mathrm{observed}}}{R_{\mathrm{upper}}} \le 1$$
- Why sequential layer splitting is **strictly slower** than naive bandwidth summation ($M_1/B_1 + M_2/B_2 > (M_1+M_2)/(B_1+B_2)$ for all $M_i, B_i > 0$).
- Algorithmic work reduction (QSA Light-Cone pruning, Dantzig fractional-knapsack expert placement, suffix/DFlash2/MTP speculative decoding) lowers $M_{\mathrm{eff}} = M / \mathbb{E}[\alpha]$ rather than violating hardware bandwidth limits.

### 3. Machine-Checked Formalization in Lean 4 (`HeteroRoofline.lean`)
- Zero-axiom, zero-`sorry` formalization over exact positive/non-negative rationals (`PosRat` / `NNRat`):
  - `hetero_stage_lower_bound`
  - `hetero_seq_roofline_lower_bound`
  - `roofline_efficiency_le_one`
  - `speculative_throughput_monotone`
  - `seq_split_strictly_slower_than_naive_sum`

### 4. Empirical Methodology & Measurement Protocol
- Reproducible script: `tools/roofline_hetero_bench.py` (`--mode model`, `--mode ladder`, `--mode nsight-cmd`).
- Hardware telemetry matrix:
  - **Nsight Compute (`ncu --set roofline`)**: DRAM sustained bandwidth saturation (`dram__throughput.avg.pct_of_peak_sustained_elapsed`), Tensor Core active cycles (`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`), PCIe read/write bytes.
  - **Nsight Systems (`nsys profile --trace=cuda,nvtx,osrt`)**: CUDA kernel launch gaps, non-overlapped WDDM Pseudo-P2P hand-off (`0.069 ms` measured for 32 KiB), and `--ple-io direct` SSD/OS-cache wait.
  - **Filled-Context Ladder**: 1K / 8K / 32K / 64K / 128K real prompt tokens, separating prefill tok/s, decode tok/s, KV read growth, and $\eta_{\mathrm{roof}}(L)$.

### 5. Results & Discussion
- Analytical vs. observed $\eta_{\mathrm{roof}}$ across `Q4_K_M` (`150 tok/s`), `IQ3_S` base (`133.44 tok/s`), and `IQ3_S` suffix-draft (`267.45 tok/s`).
- Bottleneck attribution: why DRAM bandwidth on GPU 0 (RTX 5060 Ti, `448 GB/s`) + PLE I/O dominate while WDDM Pseudo-P2P (`69 µs`) is `< 1.1%` of decode latency.
- Optimal layer-split point $K^*$ via Dantzig fractional-knapsack placement (`engine/src/mgpu/placement.cpp`).

### 6. Threats to Validity & Future Work
- WDDM display reserve overhead (`--vram-reserve-mib 1536`), thermal/boost clock drift, and cache-parity rounding.
- Extending the formalization to pipelined micro-batching (concurrent multi-sequence serving) where inter-GPU parallelism can approach $B_1 + B_2$.
