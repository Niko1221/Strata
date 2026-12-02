# Qwen3.8-Flash-Next Looped CUDA Engine & RH-ShinkaEvolve Optimization

Opt-in CUDA implementation of **Looped `Qwen3.8-Flash-Next` (`--loop-adapter`)** ported from [`Tamanekokko/Strata-AMD-Maxxing`](https://github.com/Tamanekokko/Strata-AMD-Maxxing) (`6ae861e`, originally [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata), MIT), extended with:

1. **SM-aware vectorized & shared-memory CUDA kernels** (`engine/src/kernels/cuda/loop_adapter.cu`)
2. **Riemann Hypothesis (RH)-conditional mathematical & SakanaAI ShinkaEvolve real-GPU optimizer** (`engine/include/strata/math/qwen38_loop_rh.hpp`, `tools/evolution/qwen38_loop_rh_evolve.py`)
3. **One-click GUI download & serving controls** (`app/host/server/loop-adapter.mjs`, `app/host/src/components/NativeSettings.tsx`) for [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (268 MB, pinned commit `6dd1db3e9e66ae80e29cfc816f604cc0960e0cec`, SHA-256 `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602`).

When `--loop-adapter` is omitted (default), Strata executes the stock 48-layer forward path with zero overhead.

## Mathematical & Algorithmic Foundation (RH + SakanaAI ShinkaEvolve)

Taking the Riemann Hypothesis ($\text{Re}(\rho_k) = \frac{1}{2}$ for all non-trivial zeros of $\zeta(s)$) as axiomatic:

- **Littlewood (1912) Liouville Sign Cancellation**: $\lambda(n) = (-1)^{\Omega(n)}$ satisfies $|\sum_{n \le x} \lambda(n)| = O(x^{1/2 + \varepsilon}) \iff \text{RH}$. Drives deterministic quasi-orthogonal discrete mutation directions across multi-island search without PRNG drift.
- **Odlyzko Zeta-Zero Spectral Phase** (first 16 non-trivial zeros $\gamma_k$): $\Phi_{\text{RH}}(g) = \frac{1}{Z_{16}} \sum_{k=1}^{16} \frac{\cos(\gamma_k \ln(g+2))}{\sqrt{\frac{1}{4}+\gamma_k^2}}$ modulates exploration temperature and prevents island lock-in.
- **von Koch (1901) Critical-Line Hysteresis Floor**: $\varepsilon_{\text{RH}}(a, b, t) = c_{\text{vk}} \sqrt{a+b} / \ln(t + e)$ ($c_{\text{vk}} = 0.1893$) filters micro-jitter on real-GPU latency measurements before accepting a candidate.
- **RH-UCB Multi-Island Bandit ($\sigma = 1/2$)**: Balances exploration/exploitation across 3 islands under a strict hard FP32 parity gate (`max_abs <= 1e-4`, `min_cosine >= 0.999999`).

## Real-GPU Measured Results (`alesha-pro/Looped-Qwen3.8-Flash-Next`, Full 16-Layer Extra Pass)

Measured directly on the real 268 MB `ckpt_final.safetensors` (`core=[16, 32)`, 1× `HCWorkspaceEntry`, 16× `HCCrossPassMixer`, all core LoRA hooks, 12× `GDN a/b epilogue`, 1× `LoopCD-Hidden`), median of 7 trials, Driver `621.40` / CUDA `13.5`:

| GPU | SM | Stock Baseline (`nt=1` / `nt=4` / Weighted) | RH-ShinkaEvolve Optimal Genome | Evolved (`nt=1` / `nt=4` / Weighted) | Decode Speedup (`nt=1`) | Weighted Speedup | Parity |
| --- | :---: | ---: | --- | ---: | ---: | ---: | :---: |
| **RTX 5060 Ti 16 GB** | `12.0` | `5,030.22` / `5,276.40` / `6,087.08 µs` | `vec=1,smem=1,tile_r=1,bs_a=256,bs_b=128,blas=8` | **`4,101.00`** / **`4,435.20`** / **`5,153.49 µs`** | **1.23×** (`-929 µs`) | **1.18×** | **PASS** |
| **RTX 3080 10 GB** | `8.6` | `5,370.97` / `5,214.42` / `5,998.26 µs` | `vec=4,smem=1,tile_r=2,bs_a=256,bs_b=512,blas=8` | **`4,088.26`** / **`4,354.78`** / **`4,806.12 µs`** | **1.31×** (`-1,283 µs`) | **1.25×** | **PASS** |

Full verified receipt: [`_docs/2026-12-03_qwen38-loop-rh-evolve-receipt.json`](../_docs/2026-12-03_qwen38-loop-rh-evolve-receipt.json).

## Using from the Desktop GUI

1. Open **Models** and select a **Qwen3.8-Flash-Next** model (`IQ3_S`, `UD-IQ4_XS`, etc.), then expand **Native engine settings**.
2. Click **Download adapter (268 MB)** in the **Looped Qwen3.8-Flash-Next Adapter (alesha-pro)** section (`POST /api/native/loop-adapter/download`, SHA-256 verified automatically into `%LOCALAPPDATA%\Strata\adapters\looped-qwen38-flash-next\`).
3. Under **Serving**, set **Looped Qwen3.8-Flash-Next passes** to **2 passes (64L · recommended)** (or `3..8`) and **Looped CUDA kernel schedule** to **RH-ShinkaEvolve**, click **Save settings**, and reload the model.

## Limits

- `--batch > 0` batched serving is not supported with `--loop-adapter` yet.
- Benchmarks above measure the full 16-layer recurrent adapter pass on real `ckpt_final.safetensors` weights; end-to-end 125B `Qwen3.8-Flash-Next` full-model generation tok/s depends additionally on base GGUF quantization and RAM expert offloading.
