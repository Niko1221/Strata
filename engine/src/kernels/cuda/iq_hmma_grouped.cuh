// iq_hmma_grouped.cuh - Volta HMMA grouped expert product with producer / consumer warps (STRATA_PF_HMMA=1).
//
// Included by iq_kernels.cu inside strata::kernels' anonymous namespace, in the Volta section next to
// gemm_iq_f16_grouped_kernel; it uses that file's grid tables (iq3xxs_grid, iq3s_grid, kvalues_iq4nl) and
// get_int_from_table_16.  Same job as gemm_iq_f16_grouped (Y[row] = X[row] . W[e]^T for the rows of expert e, FP16
// activations, FP32 sums), different schedule: one block = up to 192 routed rows of one expert x 128 weight rows.
// 4 producer warps load the GGUF bytes and decode 32-value units to FP16 (w = scale * code, the code an exact int8
// from the codebook), and convert nothing else; 8 consumer warps run wmma 16x16x16.  The two halves hand a two-stage
// shared-memory ring to each other with named barriers (FULL 1/2, EMPTY 3/4), so decode and MMA overlap, and a weight
// row is decoded once per 192 token rows.  K is a runtime value (a multiple of 256), so the same kernel is the gate/up
// product (K = n_embd, n_out = 2 n_ff) and the down product (K = n_ff, n_out = n_embd).
namespace hmma {

constexpr int BN = 128, KS = 64, MCAP = 192, NPW = 4;     // weight rows per block, K per stage, token rows, producer warps
constexpr int NT = 256 + 32 * NPW, PT = 32 * NPW;         // threads per block, producer threads
constexpr int AP = 72, WP = 72;                           // smem leading dims (halves): 64 + 8 pad
constexpr int SMEM_STAGES = 2 * (MCAP * AP + BN * WP) * 2;   // two stages of (192 x 72 + 128 x 72) halves
constexpr int H_IQ3_XXS = 18, H_IQ3_S = 21, H_IQ4_XS = 23;   // ggml type ids

__host__ __device__ constexpr bool covers(int t) { return t == H_IQ3_XXS || t == H_IQ3_S || t == H_IQ4_XS; }
__host__ __device__ constexpr int block_bytes(int t) { return t == H_IQ3_XXS ? 98 : t == H_IQ3_S ? 110 : 136; }
__host__ __device__ constexpr int grid_words(int t) { return t == H_IQ3_XXS ? 256 : t == H_IQ3_S ? 512 : 0; }
static_assert(grid_words(H_IQ3_S) * 4 + SMEM_STAGES <= 96 * 1024, "codebook + both stages fit the 96 KB Volta opt-in");

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}

// Raw bytes of sub-block `ib` (0..7) of the 256-value super-block at `bp`.
template <int T> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[6]) {
    if constexpr (T == H_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == H_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else {   // IQ4_XS: d, scales_h, scales_l[4], qs[128]; sub-block ib: 6-bit scale, 16 bytes of nibbles
        const uint32_t sh = ld16(bp + 2), sl = bp[4 + (ib >> 1)];
        const uint32_t ls = ((sl >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        w[0] = ld16(bp) | (ls << 16);
        w[1] = ld32(bp + 8 + 16 * ib); w[2] = ld32(bp + 12 + 16 * ib); w[3] = ld32(bp + 16 + 16 * ib); w[4] = ld32(bp + 20 + 16 * ib);
    }
}
// The sub-block as 32 int8 codes (q[0..7], natural order, 4 per word) and its scale: w = s * code.
template <int T>
__device__ __forceinline__ void convert(const uint32_t (&w)[6], const uint32_t* grid, uint32_t (&q)[8], float& s) {
    if constexpr (T == H_IQ3_XXS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8(grid[i0], grid[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == H_IQ3_S) {
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8(grid[i0 | ((qh << (8 - 2 * l)) & 256)], grid[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        s = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else {   // IQ4_XS: value j (0..15) is the low nibble of byte j, value 16 + j its high nibble
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = get_int_from_table_16((int) w[1 + i], kvalues_iq4nl);
            q[i] = (uint32_t) v.x;       // values 4i .. 4i+3
            q[4 + i] = (uint32_t) v.y;   // values 16 + 4i .. 16 + 4i+3
        }
        s = half_at(w[0]) * (float) ((int) (w[0] >> 16) - 32);
    }
}
template <int T> __device__ __forceinline__ void grid_to_smem(uint32_t* dst, int tid, int nthreads) {
    if constexpr (T == H_IQ3_XXS) { for (int i = tid; i < 256; i += nthreads) dst[i] = iq3xxs_grid[i]; }
    else if constexpr (T == H_IQ3_S) { for (int i = tid; i < 512; i += nthreads) dst[i] = iq3s_grid[i]; }
}

__device__ __forceinline__ __half2 h2_from_u32(uint32_t u) { __half2 h; __builtin_memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t u32_from_h2(__half2 h) { uint32_t u; __builtin_memcpy(&u, &h, 4); return u; }
// two biased bytes (code ^ 0x80 each, picked by `sel`) -> two halves of (code * sc): the bytes ride in the mantissa of
// 1024.0h and the 1152 offset leaves the signed code exactly
__device__ __forceinline__ uint32_t cvt2(uint32_t v, int sel, __half2 sc) {
    const __half2 c1152 = h2_from_u32(0x64806480u);
    return u32_from_h2(__hmul2(__hsub2(h2_from_u32(__byte_perm(v, 0x64646464u, sel)), c1152), sc));
}
// the same product with ONE rounding: the exact int8 code times the FP32 scale, rounded to FP16 once, as the FP16 path
// (dq_dispatch, then the cast) does; cvt2 above rounds the scale to FP16 first and then the product, up to ~1 ulp apart
__device__ __forceinline__ uint32_t cvt2x(uint32_t v, int sel, float sc) {
    const __half2 c1152 = h2_from_u32(0x64806480u);
    const float2 f = __half22float2(__hsub2(h2_from_u32(__byte_perm(v, 0x64646464u, sel)), c1152));
    return u32_from_h2(__float22half2_rn(make_float2(f.x * sc, f.y * sc)));
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// Expert z = blockIdx.z owns rows [bounds[z], bounds[z+1]) of X and Y; blockIdx.y takes 192 of them, blockIdx.x 128
// weight rows.  Whole blocks leave when their row range is empty.
template <int T>
__global__ void __launch_bounds__(NT, 1)
hmma_grouped_kernel(const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes, int K,
                    const __half* __restrict__ X, int ldx, const int32_t* __restrict__ bounds, float* __restrict__ Y, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int BS = block_bytes(T), GW = grid_words(T);
    constexpr int MF = MCAP / 32;   // m fragments per consumer warp (2 warp rows x 6 = 12 sixteen-row fragments)
    constexpr int ASZ = MCAP * AP, WSZ = BN * WP, SSZ = ASZ + WSZ;
    const int NK = K / KS;
    extern __shared__ __align__(16) unsigned char smem[];
    const int z = blockIdx.z;
    const int lo = bounds[z], hi = bounds[z + 1];
    const int row0 = lo + (int) blockIdx.y * MCAP;
    if (row0 >= hi) return;
    const int local = (hi - row0 < MCAP) ? (hi - row0) : MCAP;
    const uint8_t* const wb = W + (size_t) z * expert_bytes;
    const int out_base = (int) blockIdx.x * BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if constexpr (GW > 0) {
        grid_to_smem<T>(reinterpret_cast<uint32_t*>(smem), tid, NT);
        __syncthreads();
    }
    const uint32_t* const grid = reinterpret_cast<const uint32_t*>(smem);
    __half* bufs = reinterpret_cast<__half*>(smem + GW * 4);

    if (warp >= 8) {   // ---------------- producers: load + decode weights, copy activations into the stage
        const int pt = tid - 256;
        constexpr int WU = 256 / PT;                  // weight units (32 values) per producer thread: 2
        constexpr int AT = (MCAP * 4) / PT;           // activation tasks (16 halves) per producer thread: 6
        static_assert(WU * PT == 256 && AT * PT == MCAP * 4, "the producer tasks divide evenly");
        uint32_t wr[WU][6];
        uint4 ar[AT][2];
        auto load = [&](int k0) {   // raw bytes into registers, one stage ahead
#pragma unroll
            for (int u = 0; u < WU; ++u) {
                const int unit = pt + u * PT, row = unit >> 1, dj = unit & 1;
                load_unit<T>(wb + (size_t) (out_base + row) * row_bytes + (size_t) (k0 >> 8) * BS, ((k0 & 255) >> 5) + dj, wr[u]);
            }
#pragma unroll
            for (int j = 0; j < AT; ++j) {
                const int task = pt + j * PT, m = task >> 2, seg = task & 3;
                if (m < local) {
                    const uint4* src = reinterpret_cast<const uint4*>(X + (size_t) (row0 + m) * ldx + k0 + seg * 16);
                    ar[j][0] = src[0];
                    ar[j][1] = src[1];
                }
            }
        };
        auto store = [&](int s) {   // decode into stage s
            __half* a_s = bufs + s * SSZ;
            __half* w_s = a_s + ASZ;
#pragma unroll
            for (int u = 0; u < WU; ++u) {
                const int unit = pt + u * PT, row = unit >> 1, dj = unit & 1;
                uint32_t q[8];
                float sc;
                convert<T>(wr[u], grid, q, sc);
                (void) 0;
                uint4* o = reinterpret_cast<uint4*>(w_s + (size_t) row * WP + dj * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v0 = q[2 * i] ^ 0x80808080u, v1 = q[2 * i + 1] ^ 0x80808080u;
                    o[i] = make_uint4(cvt2x(v0, 0x4140, sc), cvt2x(v0, 0x4342, sc), cvt2x(v1, 0x4140, sc), cvt2x(v1, 0x4342, sc));
                }
            }
#pragma unroll
            for (int j = 0; j < AT; ++j) {
                const int task = pt + j * PT, m = task >> 2, seg = task & 3;
                if (m < local) {
                    uint4* o = reinterpret_cast<uint4*>(a_s + (size_t) m * AP + seg * 16);
                    o[0] = ar[j][0];
                    o[1] = ar[j][1];
                }
            }
        };
        load(0);
        for (int k = 0; k < NK; ++k) {
            const int b = k & 1;
            if (k >= 2) bar_sync(3 + b, NT);   // EMPTY(b): the consumers finished the MMA that read stage b
            store(b);
            bar_arrive(1 + b, NT);             // FULL(b)
            if (k + 1 < NK) load((k + 1) * KS);
        }
        return;
    }
    // ---------------- consumers: 8 warps = 2 row-halves x 4 column-quarters; a row-half owns every second 16-row fragment
    const int rh = warp >> 2, cq = warp & 3, n_base = cq * 32;
    const int nfr = (local + 15) >> 4;                       // 16-row fragments holding rows
    const int nact = min(MF, (nfr - rh + 1) >> 1);           // this warp's active fragments
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MF][2];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int c = 0; c < 2; ++c) wmma::fill_fragment(acc[i][c], 0.0f);
    auto mma_n = [&](const __half* a_s, const __half* w_s, auto na_c) {
        constexpr int NA = decltype(na_c)::value;
#pragma unroll
        for (int k16 = 0; k16 < KS / 16; ++k16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) wmma::load_matrix_sync(bf[c], w_s + (size_t) (n_base + 16 * c) * WP + k16 * 16, WP);
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
                wmma::load_matrix_sync(af, a_s + (size_t) ((rh + 2 * i) * 16) * AP + k16 * 16, AP);
                wmma::mma_sync(acc[i][0], af, bf[0], acc[i][0]);
                wmma::mma_sync(acc[i][1], af, bf[1], acc[i][1]);
            }
        }
    };
    for (int k = 0; k < NK; ++k) {
        const int b = k & 1;
        bar_sync(1 + b, NT);   // FULL(b)
        const __half* a_s = bufs + b * SSZ;
        const __half* w_s = a_s + ASZ;
        switch (nact) {   // the fragment count is a compile-time constant per case
            case 6: mma_n(a_s, w_s, std::integral_constant<int, 6>{}); break;
            case 5: mma_n(a_s, w_s, std::integral_constant<int, 5>{}); break;
            case 4: mma_n(a_s, w_s, std::integral_constant<int, 4>{}); break;
            case 3: mma_n(a_s, w_s, std::integral_constant<int, 3>{}); break;
            case 2: mma_n(a_s, w_s, std::integral_constant<int, 2>{}); break;
            case 1: mma_n(a_s, w_s, std::integral_constant<int, 1>{}); break;
            default: break;
        }
        if (k + 2 < NK) bar_arrive(3 + b, NT);   // EMPTY(b)
    }
    bar_sync(5, 256);   // every consumer is past its MMA: the stage buffers become the epilogue staging
    float* stg = reinterpret_cast<float*>(bufs) + warp * 16 * 20;
#pragma unroll
    for (int i = 0; i < MF; ++i) {
        const int f = rh + 2 * i;
        if (f < nfr) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                wmma::store_matrix_sync(stg, acc[i][c], 20, wmma::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int idx = lane + 32 * h, r = idx >> 2, c4 = idx & 3, m = f * 16 + r;
                    if (m < local)
                        *reinterpret_cast<float4*>(Y + (size_t) (row0 + m) * ldy + out_base + n_base + 16 * c + 4 * c4) =
                            *reinterpret_cast<const float4*>(stg + r * 20 + 4 * c4);
                }
                __syncwarp();
            }
        }
    }
#endif
}

template <int T>
bool launch(const uint8_t* W, size_t expert_bytes, size_t row_bytes, int n_out, int K, const __half* X, int ldx,
            const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, cudaStream_t s) {
    constexpr int smem = grid_words(T) * 4 + SMEM_STAGES;
    static bool attr[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {   // the opt-in to more than 48 KB of dynamic shared memory belongs to the current device
        if (cudaFuncSetAttribute(hmma_grouped_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return false;
        attr[dev] = true;
    }
    const dim3 grid((unsigned) (n_out / BN), (unsigned) ((max_rows + MCAP - 1) / MCAP), (unsigned) n_experts);
    hmma_grouped_kernel<T><<<grid, NT, smem, s>>>(W, expert_bytes, row_bytes, K, X, ldx, bounds, Y, ldy);
    return cudaGetLastError() == cudaSuccess;
}

// Whether this product runs here (the caller falls back to the WMMA tiles when false) and, if so, runs it.
bool run(int ty, const void* W, size_t expert_bytes, size_t row_bytes, int n_out, int K, const void* X, int ldx,
         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, cudaStream_t s, bool* launched) {
    *launched = false;
    if (!covers(ty) || K % 256 != 0 || n_out % BN != 0 || ldx % 8 != 0 || ldy % 4 != 0) return true;
    if (((uintptr_t) X | (uintptr_t) Y) % 16 != 0 || (uintptr_t) W % 4 != 0) return true;
    if ((size_t) K / 256 * (size_t) block_bytes(ty) != row_bytes) return true;
    if ((long long) (max_rows + MCAP - 1) / MCAP > 65535 || n_experts > 65535) return true;
    *launched = true;
    switch (ty) {
        case H_IQ3_XXS: return launch<H_IQ3_XXS>((const uint8_t*) W, expert_bytes, row_bytes, n_out, K, (const __half*) X, ldx, bounds, n_experts, max_rows, Y, ldy, s);
        case H_IQ3_S: return launch<H_IQ3_S>((const uint8_t*) W, expert_bytes, row_bytes, n_out, K, (const __half*) X, ldx, bounds, n_experts, max_rows, Y, ldy, s);
        default: return launch<H_IQ4_XS>((const uint8_t*) W, expert_bytes, row_bytes, n_out, K, (const __half*) X, ldx, bounds, n_experts, max_rows, Y, ldy, s);
    }
}

}  // namespace hmma
