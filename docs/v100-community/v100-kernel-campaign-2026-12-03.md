# Dual V100 × Qwen3.8-Flash-Next: a kernel-level optimisation campaign with full falsification records

> 2026-12-03 · Dual Tesla V100-PCIE-32GB (sm_70) · sFNX engine · 104 GB Q4_K_XL model, 512 experts / TOPK 5, MTP speculative decoding
>
> Everything below was measured on the production configuration, numbers carry their measurement basis, and the
> dead ends are documented with the same rigour as the wins. Reproduce anything with the scripts in `scripts/`.

## TL;DR

| Result | Number | Status |
|---|---|---|
| Conversation-cache reuse of long system prompts | TTFT **4074 ms → 262 ms (15.5×)** | shipped (business-side: keep the system prompt stable & >1024 tokens) |
| Arena refill via per-expert DMA instead of a gather kernel | removes **2 × 1.64 s** GPU stalls (0.2 → ~10 GB/s) | merged, bit-exact |
| Pruned draft vocabulary (40525 of 104k tokens) | Chinese decode **-17 % to -25 %** | rejected |
| Smaller prefill chunks (PF_ROWS 8192 → 2048) | prefill **-17 %**, fairness unchanged | rejected |
| BYIELD yield-parameter tuning (8/1.0 → 2/0.2) | no effect on decode starvation | rejected |
| Upstream Strata sm_70 switch set (21 flags) on this engine's sibling | decode +2~15 % but prefill -15× and greedy outputs diverge | rejected |
| FP32 router → FP16/TF32 | V100 has no TF32; VRAM budget rejects an f16 copy | closed (roofline) |
| Element-wise fusion of the HC-read chain | pre-fused by design; 54 % of peak DRAM BW | closed (roofline) |
| GDN prefill-recurrence fusion | serial recurrence, 5 % of peak BW | closed (roofline) |
| MoE MMA utilisation | 350 MB expert weights per token → 58 % of aggregate VRAM BW | closed (roofline) |

## Measurement setup

- 2 × V100-PCIE-32GB, driver 580, CUDA 12.9 toolkit, engine split across both cards (layer split).
- Prompt-side: 4 × 29k-token prompts concurrently → ~3000 tok/s aggregate prefill (GPU 100 %, the wall).
- Decode: single stream ~115 tok/s (MTP drafts accepted ≈ 50 %), 4 concurrent ≈ 40-49 tok/s each.
- Profiling: Nsight Systems full-engine trace (43 GB/min of trace at these rates), kernel table via `cuda_gpu_kern_sum`;
  Nsight Compute for single kernels only — see "Lessons" for why full-engine ncu is dangerous.
- A/B protocol: isolation instance on a spare port, production stopped, `trap` restores production and smoke-tests it;
  greedy parity = sha256 of the full reply (reasoning + content) at temperature 0, three fixed prompts (zh/en/mixed).

## The profile that changed the plan

First full kernel-level profile of this engine. GPU-time leaders:

| % of GPU | kernel | instances | avg | what it is |
|---|---|---|---|---|
| 18.4 % | `k_moe_mma<12>` | 2770 | 4.99 ms (max 42 ms) | MoE expert GEMM (WMMA, prefill chunks) |
| 13.7 % | `k_pf_attn` | 2888 | 3.57 ms | prefill attention |
| 10.3 % | cutlass `s884gemm_f16` | 4142 | 1.87 ms | FP16 GEMMs |
| 8.0 % | `k_gdn_ch_rec` | 2170 | 2.79 ms | GDN prefill recurrence |
| 4.4 % | `k_cache_copy` | **2** | **1.64 s** | expert arena refill — a gather kernel reading host memory over PCIe at ~0.2 GB/s |
| 3.7 % | `volta_sgemm` (FP32!) | 1598 | 1.64 ms | the router, deliberately FP32 |

## The win: arena refill via DMA (bit-exact, merged)

`Engine::arena_fill` refills expert slots from their host copies after the K/V pool lends slots back. The old
gather kernel reads pinned host memory from inside the kernel (~0.2 GB/s of PCIe). Replacing it with one
`cudaMemcpyAsync` per expert (DMA engines, ~10 GB/s, same stream so ordering is kept) removes the stall:

```c
ck(cudaMemcpyAsync(at, w.ec_host_gu[i], ec.dn_off[p], cudaMemcpyHostToDevice, st), "arena: dma gu");
ck(cudaMemcpyAsync(at + ec.dn_off[p], w.ec_host_dn[i], ec.slot_bytes[p] - ec.dn_off[p],
                   cudaMemcpyHostToDevice, st), "arena: dma dn");
```

Gate results: greedy parity PASS on all three prompts (sha256 identical, token counts identical);
long4/decode4/mixed walls within noise; no regression. Note the author's comment in the old code: a
per-expert-copy loop was tried before and rejected because each call serialised the cards — the DMA path
is the third option that keeps both properties (one stream, no kernel PCIe reads).

## The business-side win: system-prompt cache reuse

The engine parks a conversation's first system/developer message as a *shared* root session once it exceeds
1024 tokens (`ROOT_MIN=1024` in `session.cpp`). Every later conversation then reuses the prefix:

| case | cached tokens | prefill |
|---|---|---|
| long system prompt, first hit | 0 | 4073.6 ms |
| different user question, same system | 1536 | **262.4 ms** |
| another session again | 1536 | 267.3 ms |
| short system prompt (392 tok) | 0 (below park threshold) | 1781 ms |

Rules for callers: keep the system prompt byte-stable (no timestamps/counters), longer than 1024 tokens,
fixed message order. Cache budget used: 1.35 GB of 16 GB, zero evictions.

## Falsified paths (each with its numbers)

- **Pruned draft vocabulary** (`draft_vocab_en.bin`, 40525 tokens instead of 104k): English decode +1~10 %,
  Chinese decode **-17 % to -25 %** — the English-only draft never proposes Chinese tokens, so speculation
  collapses. Fine for pure-English workloads, wrong for bilingual ones.
- **Prefill chunk size** (8192 → 2048): more chunk boundaries → more decode interleaves, but each interleave
  steals prefill kernel-stream time: prefill **3097 → 2576 tok/s**, fairness unchanged. Keep 8192.
- **BYIELD parameters** (8/1.0 → 2/0.2): BYIELD only rotates *prompt-read control*, it never gives the GPU to
  waiting decoders. Walls identical, decode starvation identical.
- **Upstream sm_70 switch set** (21 bit-exact flags measured on the upstream engine): ported into the sibling
  upstream build and A/B'd with the same model — decode +2~15 %, but greedy outputs diverge on our quant/KV
  stack (the "bit-exact" claim does not transfer), and the upstream engine's prefill is 15× slower than ours
  on the same hardware. Kernel techniques are worth porting one by one with parity gates; the switch set is not.
- **FP32 router → FP16/TF32**: V100 has no TF32 (Ampere feature). An f16 router copy needs ~126 MB against
  ~222 MiB of free VRAM, and per-call conversion eats most of the 3.7 %. The FP32 router is an intentional
  precision choice.
- **Element-wise fusion of the HC-read chain**: `k_hcb_prep` already fuses norm + inject + f16 staging
  (54 % of peak DRAM bandwidth); the next kernel in the chain is separated from it by two GEMMs (real data
  dependency); the q8→f16 weight staging could be cached but needs 314 MB of VRAM that does not exist.
- **GDN prefill recurrence fusion**: `k_gdn_ch_rec` runs at 5 % of peak DRAM bandwidth — it is bound by the
  serial sub-chunk recurrence (inherent to linear attention), not by memory. Fusing the prep kernel in
  recovers at most 1.6 % while touching the most delicate kernel in the engine (thread-tile static_asserts).

## Roofline that closed targets 2-5

Constants: N=2560, HC=4, D=10240, 48 layers, 512 experts, TOPK=5, expert slot 1.46 MiB.
Expert weight traffic = 1.46 MiB × 5 × 48 = **350 MB per token**; at 3000 tok/s that demands
**1051 GB/s** = 58 % of the two cards' aggregate HBM bandwidth. The MoE path is near the memory roofline —
kernel-level gains are capped; the remaining lever is *not reading the same weights twice* (cache reuse).

## Lessons (the expensive ones)

1. **Never run full-engine ncu injection.** 79 GB host-memory peak, every core pegged; one attempt froze the
   machine to the point of a reboot. Use a standalone micro-benchmark linked against the engine's static
   libraries, or nsys (which behaved fine) plus roofline arithmetic.
2. The front's `STRATA_ENGINE_READY_S` watchdog (900 s default) kills engines that load slowly under any
   injected profiler. Raise it or bypass the front.
3. `systemd` stops kill Nsight Systems' collection agent → the report never lands. Run nsys from a plain
   script and stop it with SIGINT; wait for the "Generated:" line, and for a non-empty report file.
4. glibc ≥ 2.42 declares `rsqrt/rsqrtf/sinpi/sinpif/cospi/cospif` `noexcept(true)` and CUDA 12.9's
   `crt/math_functions.h` does not — every C++ TU fails to compile. Patch (see `patches/`), or move to CUDA 13
   which fixed the headers but removed sm_70 entirely.
5. Always keep a restore sentinel around long windows: a script that polls SSH, kills leftovers, restarts the
   production service and smoke-tests it. It paid for itself the same day.

## Repository layout

- `docs/` — this campaign document and the methodology
- `patches/glibc242-cuda129-math-functions.patch` — the glibc 2.42 × CUDA 12.9 compatibility patch. The sFNX arena-DMA patch lives in the sfnx-v100 repository.
- `scripts/` — isolation-window template, parity gate, bench harness, restore sentinel (paths genericised)
