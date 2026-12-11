# Strata Vulkan backend — gap analysis & port plan

Lane w9D, priority #9693. Goal: Strata engine on Linux Vulkan, first target
Apple Silicon (Honeykrisp/asahi + `VK_KHR_cooperative_matrix` + host-visible
UMA memory), then any conforming Linux GPU. Head audited: `209be8e6` (v0.2.28).

## 1. Backend boundary (measured)

Two-level boundary, per engine/src model dir:

- **Model ABI**: `engine/src/inkling2/ink_backend.h` — class `InkBackend`, ~30
  virtuals: `init`, slot lifecycle (`alloc/free/reset/snapshot/rollback`),
  `forward_batch`, drafter hooks (`dspark_spec_step_*`), image encode, park/
  checkpoint. A Vulkan backend is a new `InkBackend` impl; the serve loop,
  session cache and spec-decode orchestration above it are backend-neutral.
  Same shape exists for hy4flash (`hy4flash/`) and ling32.
- **Runtime face**: `engine/metal/src/mtl_rt.h` (~305 lines) — `mtl::Context`:
  `compile()` (runtime source→library), `pipeline()`, `alloc/wrap/wrap_ranges/
  zc_map` (UMA zero-copy incl. >maxBufferLength chunked wrap),
  `run/run_graph/run_graph_flat/run_icb` dispatch tapes,
  `run_graph_seg` (host cuts for SSD expert streaming), `set_seg_fill`
  (GPU-clock filler), `lock_safe_math` (determinism pin).
  `src/gpu/runtime.cpp` (643 lines) is the `strata_gpu_metal` facade.

So `engine/vulkan/` = (a) `vk_rt.{h,cpp}` presenting the same Context API over
Vulkan, (b) `.comp` GLSL ports of the needed `.metal` kernels, (c) a
`gen_stubs.py` equivalent for unported ops, (d) `src/<model>/vulkan/`
runners mirroring the `metal/` ones.

## 2. Shader inventory (counted)

86 `.metal` files, ~35,292 lines MSL, **240 kernel entry points**:

| group | files | entry pts | covers |
|---|---|---|---|
| `engine/metal/kernels/` | 32 | 147 | shared ops: gemv/gemm, q4*/q6/iq, moe route/topk/combine, qsa & gdn attention, gr, rmsnorm/rope/swiglu/conv, sampling, kv |
| `engine/metal/src/engine/msl/` | 5 | 43 | dflash2 / loop / mtp / ple decode-loop kernels |
| `engine/metal/src/hy4flash_gguf/msl/` | 20 | 50 | hy4_flash_* family incl. vision |
| `engine/src/inkling2/metal/` | 7 | — | inkling ops, dflash2, mpp, vision, iq_grids, codecs, dspark |
| `engine/src/hy4flash/metal/` | 16 | — | hy4 flash model kernels |
| `engine/src/ling32/metal/` | 6 | — | ling32 + vision |

Unported ops are stubbed at link time by `metal/tools/gen_stubs.py` (parses
failed-link log + clang AST; stubs call `metal_engine::missing(name)`). The
Vulkan port gets the same courtesy — a green build never requires all 240.

## 3. Op list the two target models exercise

**Inkling-2-Mini-4bit** (first port target — lab's resident model; the SYCL
tree `src/inkling2/sycl/` is the closest existing Linux-GPU port to mirror):
decode path = embedding gather → per-layer { rmsnorm, rope, gdn/shortconv or
swa attention + kv append, moe route+topk (128 experts), quantized gemv
(switch_mlp gate/up/down, Q4 affine gs64), combine } → final norm → logits →
sampling (argmax/greedy + penalty kernels). Prefill path = same ops in
matmul form (gemm tiles) + prompt checkpoint. Drafter = DFlash-2 kernels.

**Qwen3.6-35B-A3B** (`src/qwen35/`, CAPABILITIES: runs on CUDA/HIP/SYCL,
**untested/absent on Apple Metal**): dense_mm + moe_mm quantized matmuls,
mla/router attention, sampling — mostly covered by the shared `kernels/` set.

## 4. Metal-only facilities to replace

| Metal | Vulkan plan |
|---|---|
| `compile()` runtime MSL | shaderc/glslang `.comp`→SPIR-V at runtime (dev) + precompiled `.spv` embed (release); same `Constants` specialization → `VkSpecializationInfo` |
| `wrap()/zc_map()` no-copy host pages | host-visible+host-coherent `VkDeviceMemory` on imported/pinned pages; asahi exposes host-visible device-local → true zero-copy weights. Chunked `wrap_ranges` → bind sparse ranges or per-range buffers |
| `maxBufferLength` | `maxStorageBufferRange` — same chunking trick applies |
| threadgroup / simdgroup / `simd_shuffle` | workgroup / subgroup / `subgroupShuffle*` (`VK_KHR_shader_subgroup*`); Metal simdgroup=32 == Apple GPU subgroup size |
| `metal::numeric_limits`, `fast_math` pragma | GLSL `precision` + compile flags; `lock_safe_math` → forbid fast-math env + fixed reduction order, same contract |
| ICB `run_icb` | `VK_EXT_device_generated_commands` where present, else record-once secondary command buffer replay |
| `run_graph` concurrent encoder + selective barriers | one `VkCommandBuffer`, `vkCmdPipelineBarrier` only on `Dispatch::barrier` entries — direct map |
| `run_graph_seg` shared-event host cuts | `VkEvent`/`VkSemaphore` + timeline wait from host between `vkCmdDispatch` spans; or split submits (asahi: submits are cheap) |
| `set_seg_fill` clock filler | same trick: background queue submitting tiny ALU-only dispatches; or skip — Mesa clock governor behavior TBD on asahi |
| MPP `mpp_mm*` prefill kernels (macOS 26) | `VK_KHR_cooperative_matrix` GEMM (fp16 accumulate) — the piece Apple-Linux Vulkan actually offers; on GPUs without coopmat, tiled SSBO GEMM |
| residency set | Vulkan memory priorities / pageable-device-memory ext; likely no-op on UMA |

## 5. Staged port plan

- **Phase 1 (this)**: `vk::Context` scaffold — instance/device/queue,
  host-visible buffer alloc + zero-copy wrap, shaderc runtime compile,
  `pipeline` (descriptor-set + spec-const layout), `run/run_graph` tape
  executor with the omarchy-mlx batch-work discipline (per-dispatch flush,
  `batch_work_would_exceed`-style bound), `now_s/read_file`. Skeleton
  `InkBackend` (`ink_vk_backend.cpp`) that loads but stubs forwards.
- **Phase 2**: decode-critical kernel set for Inkling-2-Mini (~40 of the 147
  `kernels/` entry points + `ink_metal_ops.metal` ports): gather/rmsnorm/rope/
  swiglu/shortconv/kv-append/moe-route/topk/combine/q4-gemv/argmax. First
  tokens target: single slot, greedy, no drafter.
- **Phase 3**: prefill GEMM path via `VK_KHR_cooperative_matrix` (the mpp_mm
  equivalent), prompt checkpointing, `forward_batch` full impl, slot rollback.
- **Phase 4**: DFlash-2 drafter (43 msl entry pts), vision, then hy4-flash /
  ling32 models by demand.
- **Phase 5**: parity + perf: bit-exact logits vs CPU ref on fixed prompt set;
  tok/s on M1 Max Linux vs Metal-macOS same model; receipts in
  `receipts/` per lab convention.

## 6. Proven patterns being reused

- **omarchy-mlx omarchy backend** (`overlay/mlx/backend/omarchy/`):
  `encoder.cpp` dispatch batching + work-budget flush,
  `compute.cpp` host-side tape, `shaders/*.comp` qmm_vec/gather GLSL ports —
  already validated on this exact hardware (asahi + B60).
- **Splash** (wFM lane): Vulkan dispatch patterns on the same asahi stack.
- **SYCL tree**: `engine/sycl/` + `src/inkling2/sycl/` show exactly which
  runner functions a non-Apple port must provide (644-line backend adapter +
  2958-line runner for inkling2).

## 7. Risks / open questions

- `VK_KHR_cooperative_matrix` support on Honeykrisp/asahi: needs runtime
  check (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`); if absent,
  prefill GEMM falls back to tiled compute (MPP path skipped, ~10x slower
  prompt reads — same position macOS 15 is in).
- `zc_map` semantics on asahi: imported host memory alignment/offset rules
  (`minImportedHostPointerAlignment`) may force page staging for mmap'd
  safetensors — acceptable: wrap() on page-aligned spans already assumes this.
- Subgroup size on Apple GPUs is 32 (matches Metal simdgroup); kernels that
  hardcode `[[threads_per_simdgroup]]`=32 translate 1:1.
- No fused barrier semantics difference: Metal `concurrent` encoder ==
  Vulkan selective `vkCmdPipelineBarrier`; verified pattern in omarchy-mlx.

## Phase 2 status (2026-12-06, w9D)

**DONE.** 44/44 decode `.comp` files compile (`glslangValidator -V100`, vk1.1 target) on both hosts; all committed on `w9d-vulkan-scaffold`.

- ops family: 25 ported (embed/norm/ctrl/sconv/kv/attn/router/argmax/add/copy)
- codecs family: 19 ported (linear bf16/q8row/f32/sk mv, unembed argmax + reduce, moe plan/gu_situ/dn/reduce8); gguf_decode_8 (FMT 20) deferred — SQ-15/SQ-10 assets ship SF4/MX8/S_K
- vk_rt: SPIR-V-reflected descriptor layouts, Arg bind-pinning + BArr arrayed bindings (sec4[4]), push constants, compile_cat prelude path, .spv fallback
- Verified on llvmpipe AND jw16 asahi (Apple M1 Max, honeykrisp): xprep, ink_copy_f32 byte-exact; ink_linear_bf16_mv1 worst-err 1.9e-6 (subgroups + 16-bit storage + bf16 decode all working)
- Note: coopmat reports 0 — local Vulkan headers lack the KHR name (NV-only); Phase 3 prefill needs header bump

**Phase 3 next**: InkBackend::forward_batch port (the 48-visit runner = ~300 dispatches/step over the 44 shaders), K/V + shortconv state buffers, single-slot greedy.
