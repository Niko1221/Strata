// src/kernels/cuda/pk_moe_q4.cuh - Clean-room MIT single-launch persistent MonoMoE for q4_lite (N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Replaces the two-launch barriered native_gu_fused_kernel<TG, 512> + native_down_lds_kernel<TD, 512> pair with ONE
// CUDA-Graph-safe persistent kernel (zero cooperative_groups, zero cudaMemset, zero empty g >= *n_groups CTAs):
//   - PK_LDS_NT = 8 (20 KiB SMEM <= 32 KiB, Down reuses GU's SMEM union): single weight read even for hot experts
//     with 5..8 tokens at T=8 (eliminates base LDS_NT=4 double weight reads!).
//   - Mathematically deadlock-free dynamic Phase-1 (g_pk_gu_cursor) + dynamic Phase-2 (g_pk_dn_cursor) work
//     distribution: NO CTA can enter Phase-2 spin-wait until ALL GU tasks have been claimed by running CTAs, so
//     deadlock is impossible under any SM count (>= 1) or concurrent stream (e.g. shared expert on sh_cs_).
//   - Per-expert acquire/release handoff (g_pk_gu_done[g] == 16): CTAs finishing GU immediately overlap Down on
//     already-completed experts (FIFO order: g=0 first in GU and first in Down) reading freshly produced hq straight
//     out of L2 cache (36 KB).
//   - Last exiting CTA (atom.global.acq_rel.gpu.add.u32 on g_pk_ctas_done == n_ctas - 1) resets all counters to 0 ->
//     zero cudaMemset between layers or CUDA Graph replays.
//   - Calls the exact Split<TG>/Split<TD> load/apply, warp_sum, __fmul_rn SwiGLU, and q8_1_quant/q8_1_ds math ->
//     0-ULP bit-exact (memcmp == 0) to native_gu_fused_kernel + native_down_lds_kernel.
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)

namespace {

constexpr int PK_MAX_GROUPS = 64;
constexpr int PK_LDS_NT = 8;
constexpr int PK_NT = 512;
constexpr int PK_WARPS = PK_NT / 32;   // 16
constexpr int PK_GU_TILES = 16;        // FF=512 / 32 = 16 tiles/expert
constexpr int PK_DN_TILES = 32;        // N=2048 / 64 = 32 tiles/expert

__device__ alignas(128) uint32_t g_pk_gu_cursor = 0u;
__device__ alignas(128) uint32_t g_pk_dn_cursor = 0u;
__device__ alignas(128) uint32_t g_pk_ctas_done = 0u;
__device__ alignas(128) uint32_t g_pk_gu_done[PK_MAX_GROUPS] = {};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t pk_atomic_inc_release(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.global.release.gpu.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t pk_atomic_inc_acq_rel(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t pk_ld_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void pk_nanosleep() {
    asm volatile("nanosleep.u32 64;\n" ::: "memory");
}
#endif

// Single-launch persistent GU+SwiGLU+Q8_1 -> per-expert release/acquire -> Down (0-ULP bit-exact to mode 8 NT=512).
template<int TG, int TD>
__global__ void __launch_bounds__(PK_NT, 1) pk_moe_q4_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const int32_t* __restrict__ ent_tok,
                                                             const block_q8_1* __restrict__ xq,
                                                             NativeExpertLayout L,
                                                             block_q8_1* __restrict__ hq,
                                                             float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Shared memory: 20,484 B <= 32 KiB (Down reuses sx_raw directly with 0 extra SMEM!).
    __shared__ alignas(16) int sx_raw[PK_LDS_NT * 64 * 9];   // 18,432 B (8 x 64 q8_1 blocks for N=2048; Down uses first 4,608 B)
    __shared__ float res[PK_LDS_NT][64];                     //  2,048 B (8 x 32 gate + 32 up)
    __shared__ uint32_t s_task;

    const int ng_raw = *n_groups;
    if (ng_raw <= 0) return;
    const int ng = ng_raw < PK_MAX_GROUPS ? ng_raw : PK_MAX_GROUPS;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ctas = (int) gridDim.x;

    // ------------------------------------------------------------------
    // Phase 1: Dynamic GU + SwiGLU + Q8_1 (16 tiles/expert, PK_LDS_NT=8)
    // Every CTA claims GU tasks until ALL total_gu tasks are claimed by running CTAs -> deadlock-free for any SM count!
    // ------------------------------------------------------------------
    using FG = Fmt<TG>;
    const int nb_g = 2048 / FG::qk;
    const int n_items_g = nb_g * FG::ipb;
    constexpr int xb = 64;     // 2048 / 32
    constexpr int hb = 16;     //  512 / 32
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);

    const uint32_t total_gu = (uint32_t) (ng * PK_GU_TILES);
    while (true) {
        if (tid == 0) s_task = atomicAdd(&g_pk_gu_cursor, 1u);
        __syncthreads();
        const uint32_t task = s_task;
        if (task >= total_gu) break;
        const int g = (int) (task >> 4);
        const int bx = (int) (task & 15u);
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 < e1) {
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            const int r0 = bx * 32;
            auto wrow = [&](int i) -> const uint8_t* {
                return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
            };
            for (int c0 = e0; c0 < e1; c0 += PK_LDS_NT) {
                const int cn = min(PK_LDS_NT, e1 - c0);
                __syncthreads();
                const int total_ints = cn * (xb * 9);
                for (int idx = tid; idx < total_ints; idx += PK_NT) {
                    const int j = idx / (xb * 9);
                    const int off_i = idx - j * (xb * 9);
                    const int* src = reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb);
                    sx_raw[idx] = src[off_i];
                }
                __syncthreads();

                if (cn <= 4) {
                    // 2 rows/warp/pass x 2 passes = 64 rows (identical register profile to native_gu_fused_kernel<TG, 512>)
                    for (int p = 0; p < 2; ++p) {
                        const int i0 = p * (2 * PK_WARPS) + warp;
                        const int i1 = i0 + PK_WARPS;
                        const uint8_t* w0 = wrow(i0);
                        const uint8_t* w1 = wrow(i1);
                        auto pass2 = [&](auto ntc) {
                            constexpr int NTC = decltype(ntc)::value;
                            float s0[NTC], s1[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                            for (int k = lane; k < n_items_g; k += 32) {
                                const int kbx = k / FG::ipb, iqs = FG::step * (k % FG::ipb);
                                const auto rw0 = Split<TG>::template load<false>(w0, kbx, iqs, nullptr);
                                const auto rw1 = Split<TG>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sx + (size_t) j * xb + kbx * (FG::qk / 32);
                                    s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                    s1[j] += Split<TG>::apply(rw1, xk, iqs);
                                }
                            }
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const float a = warp_sum(s0[j]);
                                const float b = warp_sum(s1[j]);
                                if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                            }
                        };
                        switch (cn) {
                            case 1: pass2(std::integral_constant<int, 1>{}); break;
                            case 2: pass2(std::integral_constant<int, 2>{}); break;
                            case 3: pass2(std::integral_constant<int, 3>{}); break;
                            default: pass2(std::integral_constant<int, 4>{}); break;
                        }
                    }
                } else {
                    // Hot expert (cn = 5..8): 1 row/warp/pass x 4 passes -> single weight read across ALL cn tokens with <=8 accs!
                    for (int p = 0; p < 4; ++p) {
                        const int i0 = p * PK_WARPS + warp;
                        const uint8_t* w0 = wrow(i0);
                        float s[PK_LDS_NT];
#pragma unroll
                        for (int j = 0; j < PK_LDS_NT; ++j) s[j] = 0.0f;
                        for (int k = lane; k < n_items_g; k += 32) {
                            const int kbx = k / FG::ipb, iqs = FG::step * (k % FG::ipb);
                            const auto rw0 = Split<TG>::template load<false>(w0, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < PK_LDS_NT; ++j) {
                                if (j < cn) {
                                    const block_q8_1* xk = sx + (size_t) j * xb + kbx * (FG::qk / 32);
                                    s[j] += Split<TG>::apply(rw0, xk, iqs);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < PK_LDS_NT; ++j) {
                            if (j < cn) {
                                const float a = warp_sum(s[j]);
                                if (lane == 0) res[j][i0] = a;
                            }
                        }
                    }
                }
                __syncthreads();
                if (warp < cn) {
                    const float gg = res[warp][lane];
                    const float uu = res[warp][32 + lane];
                    const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(amax / 127.0f);
                    const int8_t q = q8_1_quant(xi, d, amax);
                    block_q8_1* y = hq + (size_t) (c0 + warp) * hb + bx;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
        }
        __syncthreads();
        if (tid == 0) (void) pk_atomic_inc_release(&g_pk_gu_done[g]);
    }

    // ------------------------------------------------------------------
    // Phase 2: Dynamic Down (32 tiles/expert, PK_LDS_NT=8, per-expert acquire, FIFO g=0..ng-1)
    // ------------------------------------------------------------------
    using FD = Fmt<TD>;
    const int nb_d = 512 / FD::qk;
    const int n_items_d = nb_d * FD::ipb;
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sx_raw);

    const uint32_t total_dn = (uint32_t) (ng * PK_DN_TILES);
    while (true) {
        if (tid == 0) s_task = atomicAdd(&g_pk_dn_cursor, 1u);
        __syncthreads();
        const uint32_t task = s_task;
        if (task >= total_dn) break;
        const int g = (int) (task >> 5);
        const int bx = (int) (task & 31u);
        if (tid == 0) {
            while (pk_ld_acquire(&g_pk_gu_done[g]) < (uint32_t) PK_GU_TILES) pk_nanosleep();
        }
        __syncthreads();

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 < e1) {
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            for (int c0 = e0; c0 < e1; c0 += PK_LDS_NT) {
                const int cn = min(PK_LDS_NT, e1 - c0);
                __syncthreads();
                {
                    const int* src = reinterpret_cast<const int*>(hq + (size_t) c0 * hb);
                    const int total_ints = cn * (hb * 9);
                    for (int i = tid; i < total_ints; i += PK_NT) sx_raw[i] = src[i];
                }
                __syncthreads();

                if (cn <= 4) {
                    for (int p = 0; p < 2; ++p) {
                        const int r0 = bx * 64 + p * (2 * PK_WARPS) + warp;
                        const int r1 = r0 + PK_WARPS;
                        const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                        const uint8_t* w1 = blob + L.down_off + (size_t) r1 * L.d_row;
                        auto pass2 = [&](auto ntc) {
                            constexpr int NTC = decltype(ntc)::value;
                            float s0[NTC], s1[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                            for (int k = lane; k < n_items_d; k += 32) {
                                const int kbx = k / FD::ipb, iqs = FD::step * (k % FD::ipb);
                                const auto rw0 = Split<TD>::template load<false>(w0, kbx, iqs, nullptr);
                                const auto rw1 = Split<TD>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sh + (size_t) j * hb + kbx * (FD::qk / 32);
                                    s0[j] += Split<TD>::apply(rw0, xk, iqs);
                                    s1[j] += Split<TD>::apply(rw1, xk, iqs);
                                }
                            }
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const float a = warp_sum(s0[j]);
                                const float b = warp_sum(s1[j]);
                                if (lane == 0) {
                                    const size_t dst = (size_t) ent_dst[c0 + j] * 2048;
                                    out[dst + r0] = a;
                                    out[dst + r1] = b;
                                }
                            }
                        };
                        switch (cn) {
                            case 1: pass2(std::integral_constant<int, 1>{}); break;
                            case 2: pass2(std::integral_constant<int, 2>{}); break;
                            case 3: pass2(std::integral_constant<int, 3>{}); break;
                            default: pass2(std::integral_constant<int, 4>{}); break;
                        }
                    }
                } else {
                    for (int p = 0; p < 4; ++p) {
                        const int r0 = bx * 64 + p * PK_WARPS + warp;
                        const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                        float s[PK_LDS_NT];
#pragma unroll
                        for (int j = 0; j < PK_LDS_NT; ++j) s[j] = 0.0f;
                        for (int k = lane; k < n_items_d; k += 32) {
                            const int kbx = k / FD::ipb, iqs = FD::step * (k % FD::ipb);
                            const auto rw0 = Split<TD>::template load<false>(w0, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < PK_LDS_NT; ++j) {
                                if (j < cn) {
                                    const block_q8_1* xk = sh + (size_t) j * hb + kbx * (FD::qk / 32);
                                    s[j] += Split<TD>::apply(rw0, xk, iqs);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < PK_LDS_NT; ++j) {
                            if (j < cn) {
                                const float a = warp_sum(s[j]);
                                if (lane == 0) out[(size_t) ent_dst[c0 + j] * 2048 + r0] = a;
                            }
                        }
                    }
                }
            }
        }
    }
    // Last exiting CTA resets all counters with acq_rel semantics -> zero cudaMemset, zero races across graph replays!
    __syncthreads();
    if (tid == 0) {
        if (pk_atomic_inc_acq_rel(&g_pk_ctas_done) == (uint32_t) (n_ctas - 1)) {
            for (int g = 0; g < ng; ++g) g_pk_gu_done[g] = 0u;
            g_pk_gu_cursor = 0u;
            g_pk_dn_cursor = 0u;
            g_pk_ctas_done = 0u;
            __threadfence();
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok;
    (void) xq; (void) L; (void) hq; (void) out;
    __trap();   // guarded on host by binaryVersion >= 80
#endif
}

inline int pk_moe_q4_enabled() {
    const char* v = std::getenv("STRATA_PK_MOE");
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    static int per_dev[64] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        major == 12 && minor == 0;   // RTX 5090 / desktop sm_120 only (Spark sm_121 excluded)
        (void) cudaGetLastError();
        per_dev[dev] = ok ? 2 : 1;
    }
    return per_dev[dev] == 2 ? 1 : 0;
}

template<int TG, int TD>
inline bool pk_moe_q4_launch_pair(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                                  const unsigned long long* grp_ptr, const int32_t* grp_start,
                                  const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                  const block_q8_1* X, block_q8_1* hq, float* out) {
    static int cached_ctas[64] = {};   // 0 unknown, -1 unsupported, >0 max simultaneously resident CTAs
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int res_ctas = cached_ctas[dev];
    if (res_ctas == 0) {
        int sms = 0, max_b = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 &&
                        cudaFuncGetAttributes(&fa, pk_moe_q4_kernel<TG, TD>) == cudaSuccess &&
                        fa.binaryVersion >= 80 &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b, pk_moe_q4_kernel<TG, TD>, PK_NT, 0) == cudaSuccess &&
                        max_b >= 1;
        (void) cudaGetLastError();
        if (ok) {
            const int cap_b = max_b > 2 ? 2 : max_b;
            res_ctas = sms * cap_b;
        } else {
            res_ctas = -1;
        }
        cached_ctas[dev] = res_ctas;
    }
    if (res_ctas <= 0) return false;
    const int max_needed = (int) (cap_groups * PK_DN_TILES);
    const int n_ctas = res_ctas < max_needed ? res_ctas : max_needed;
    if (n_ctas <= 0) return false;
    pk_moe_q4_kernel<TG, TD><<<dim3((unsigned) n_ctas), dim3(PK_NT), 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, L, hq, out);
    return true;
}

inline bool pk_moe_q4_try_launch(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                                 const unsigned long long* grp_ptr, const int32_t* grp_start,
                                 const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                 const block_q8_1* X, block_q8_1* hq, float* out) {
    if (pk_moe_q4_enabled() <= 0) return false;
    if (L.n_embd != 2048 || L.n_ff != 512 || cap_groups <= 0 || cap_groups > PK_MAX_GROUPS) return false;
    if (L.had_block != 0 || L.tail_off != 0 || nib_layout(L)) return false;
    // Covers 100% of UD-Q4_K_XL (and UD-Q6_K_XL) layers on Qwen4-35B-A3B
    if (L.gu_type == 12 && L.d_type == 13) return pk_moe_q4_launch_pair<12, 13>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, hq, out);
    if (L.gu_type == 13 && L.d_type == 14) return pk_moe_q4_launch_pair<13, 14>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, hq, out);
    if (L.gu_type == 12 && L.d_type == 14) return pk_moe_q4_launch_pair<12, 14>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, hq, out);
    if (L.gu_type == 13 && L.d_type == 13) return pk_moe_q4_launch_pair<13, 13>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, hq, out);
    if (L.gu_type == 12 && L.d_type == 12) return pk_moe_q4_launch_pair<12, 12>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, hq, out);
#ifdef STRATA_Q6K_EXPERTS
    if (L.gu_type == 14 && L.d_type == 14) return pk_moe_q4_launch_pair<14, 14>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, hq, out);
#endif
    return false;
}

}  // namespace

#endif
