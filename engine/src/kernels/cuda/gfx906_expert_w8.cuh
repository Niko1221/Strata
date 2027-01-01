// src/kernels/cuda/gfx906_expert_w8.cuh - the prompt's expert groups as W8A8 products with one scale a row (gfx906, STRATA_GFX906_EXPERT_W8=1, opt-in).
// Included by iq_kernels.cu after i8_expert.cuh, inside the same anonymous namespace (its decoders and tile table are used here).
//
// i8b_kernel decodes an expert's blocks again for every tile of 128 entries and closes every 32 values with a scale and a float add:
// about 13 TOPS on full tiles.  Here each expert of a launch is decoded once, to int8 rows with one scale (w8_prep_kernel), the
// activations are int8 rows with one scale (w8_rows_kernel), and w8_tile_kernel sums int32 over all of K, as the dense products do
// (prefill/gfx906_gemm.hip.h).  A tile of 64 entries or fewer does half the arithmetic.
// Not bitwise: the block scales are rounded into the row's.
struct W8Buf {
    void* p = nullptr;
    size_t bytes = 0;
    bool grow(size_t want, cudaStream_t s) {
        if (bytes >= want) return true;
        cudaStreamSynchronize(s);   // a queued kernel may still use the old buffer
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
        if (cudaMalloc(&p, want) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
        bytes = want;
        return true;
    }
};
struct W8State {
    W8Buf x, w, h;               // activations of the chunk; the launch's weights; the launch's H
    const void* key = nullptr;   // the q8_1 image `x` was made with
    int64_t rows = 0;
};
W8State g_w8;
constexpr int W8_K = 2048, W8_FF = 512;   // Qwen4-35B-A3B
// bytes from one int8 row to the next (gfx906_prep.hip.h, row_stride): STRATA_GFX906_ROW_PAD=1 pads rows a multiple of 512 bytes wide by 256
int w8_ld(int K) {
    static const bool pad = [] { const char* v = std::getenv("STRATA_GFX906_ROW_PAD"); return v != nullptr && std::atoi(v) != 0; }();
    return pad ? K + 256 : K;
}
bool w8_swz() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GFX906_W8_SWZ"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
bool w8_branch() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GFX906_W8_BRANCH"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}

// rows of floats (HALF: of FP16) -> int8 with one scale a row; 8 values a thread
template <bool HALF>
__global__ void __launch_bounds__(HALF ? 64 : 256) w8_rows_kernel(const void* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ S, int ldq) {
    constexpr int BS = HALF ? 64 : 256, R = BS / 16, K = BS * 8;
    __shared__ float red[BS];
    const int tid = threadIdx.x;
    const size_t row = blockIdx.x;
    float v[8];
    if constexpr (HALF) {
        const uint4 u = ((const uint4*) X)[row * BS + tid];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto h = __builtin_bit_cast(_Float16 __attribute__((ext_vector_type(2))), w[i]);
            v[2 * i] = (float) h[0];
            v[2 * i + 1] = (float) h[1];
        }
    } else {
        const float4* p = (const float4*) X + row * (2 * BS) + tid * 2;
        const float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    red[tid] = amax;
    __syncthreads();
    if (tid < R) {
        for (int i = 1; i < 16; ++i) amax = fmaxf(amax, red[tid + i * R]);
        red[tid] = amax;
    }
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < R; ++i) amax = fmaxf(amax, red[i]);
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t o[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i >> 2] |= ((uint32_t) (uint8_t) __float2int_rn(v[i] * id)) << (8 * (i & 3));
    ((uint2*) (Q + row * ldq))[tid] = make_uint2(o[0], o[1]);
    if (tid == 0) S[row] = amax / 127.0f;
}

// one expert's gate/up or down rows -> int8 rows with one scale; a thread decodes one 32-value sub-block.  Gate/up rows are stored
// as the tiles read them: 64 gate features, then the same 64 up features.
template <int T, bool GU>
__global__ void __launch_bounds__(256) w8_prep_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ n_groups,
                                                      int8_t* __restrict__ Q, float* __restrict__ S, NativeExpertLayout L, int ldq) {
    constexpr int GW = (i8_grid_words(T) + 3) / 4 * 4, K = GU ? W8_K : W8_FF, N = GU ? 2 * W8_FF : W8_K;
    constexpr int SB = K / 32, RP = 256 / SB, IT = 8, R = GU ? 8 : 4;   // sub-blocks a row, rows a pass, passes a block; R * R = SB
    __shared__ __align__(16) uint32_t s_grid[GW];
    __shared__ __align__(16) uint32_t s_sg[512];
    __shared__ float red[256];
    const int g = blockIdx.x, tid = threadIdx.x;
    if (g >= *n_groups) return;
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    if constexpr (i8_grid_words(T) > 4) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += 256) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {   // as in i8b_kernel
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    __syncthreads();
    const int sb = tid % SB, base_t = tid - sb;
    int bi, ib;
    if constexpr (i8_block_vals(T) == 256) { bi = sb >> 3; ib = sb & 7; }
    else if constexpr (i8_block_vals(T) == 64) { bi = sb >> 1; ib = sb & 1; }
    else { bi = sb; ib = 0; }
    for (int it = 0; it < IT; ++it) {
        const int row = (blockIdx.y * IT + it) * RP + tid / SB;
        size_t off;
        if constexpr (GU) off = ((row & 64) ? L.up_off : (size_t) 0) + (size_t) ((row >> 7) * 64 + (row & 63)) * L.gu_row;
        else off = L.down_off + (size_t) row * L.d_row;
        uint32_t r[I8NR<T>], w[I8NW<T>], q[8];
        int m0, m1;
        float base, minv = 0.0f;
        i8_load_bp<T>(blob + off + (size_t) bi * i8_block_bytes(T), ib, r);
        i8_pack<T>(r, sb & 7, w);
        i8_convert<T>(w, s_grid, (const uint2*) s_sg, kv, q, m0, m1, base, sb & 7, &minv);
        const float f0 = base * (float) m0, f1 = i8_two_scales(T) ? base * (float) m1 : f0;
        float v[32], amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int c = (int) (q[i >> 2] << (24 - 8 * (i & 3))) >> 24;
            v[i] = (float) c * (i < 16 ? f0 : f1);
            if constexpr (i8_min_type(T)) v[i] += minv;
            amax = fmaxf(amax, fabsf(v[i]));
        }
        red[tid] = amax;
        __syncthreads();
        if (sb < R) {
#pragma unroll
            for (int i = 1; i < R; ++i) amax = fmaxf(amax, red[base_t + sb + i * R]);
            red[tid] = amax;
        }
        __syncthreads();
        amax = red[base_t];
#pragma unroll
        for (int i = 1; i < R; ++i) amax = fmaxf(amax, red[base_t + i]);
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        uint32_t o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t p = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) p |= ((uint32_t) (uint8_t) __float2int_rn(v[4 * k + i] * id)) << (8 * i);
            o[k] = p;
        }
        uint4* dst = (uint4*) (Q + ((size_t) g * N + row) * ldq + sb * 32);
        dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
        if (sb == 0) S[(size_t) g * N + row] = amax / 127.0f;
        __syncthreads();
    }
}

// 128 entries x 128 weight rows, 8 x 8 outputs a thread, K in steps of 64 through double-buffered LDS (exactly 32 KB: two blocks a
// CU).  GU: gate and up sums of the same 4 features and 8 entries are in one thread, which writes H = silu(gate) * up as FP16.
template <bool GU, bool SWZ = false, bool BR = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2)))
w8_tile_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, const int32_t* __restrict__ tile_off,
               const int32_t* __restrict__ ent_idx, const int8_t* __restrict__ Xq, const float* __restrict__ Sx,
               const int8_t* __restrict__ Wq, const float* __restrict__ Sw, __half* __restrict__ H, float* __restrict__ out, int ldq) {
    constexpr int K = GU ? W8_K : W8_FF, N = GU ? 2 * W8_FF : W8_K, NK = K / 64;
    __shared__ __align__(16) uint32_t sx[2][16 * 128];
    __shared__ __align__(16) uint32_t sw[2][16 * 128];
    const int ng = *n_groups, ny = N / 128;
    // SWZ: 1-D grid walked y-fastest (blocks resident together cover one tile's weight stripes, spreading the rows of `out` over memory channels)
    const int ti = SWZ ? (int) (blockIdx.x / ny) : (int) blockIdx.x;
    const int by = SWZ ? (int) (blockIdx.x % ny) : (int) blockIdx.y;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo, e_lo = grp_start[g] + (ti - tile_off[g]) * 128, nv = min(grp_start[g + 1] - e_lo, 128);
    const bool two = nv > 64;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    // loads: half a wave takes 32 consecutive rows, 16 bytes of each: conflict-free LDS stores
    const int mr = (tid >> 6) * 32 + (tid & 31), kc = (tid >> 5) & 1;
    const int er = e_lo + min(mr, nv - 1);
    const int8_t* xp = Xq + (size_t) (GU ? ent_idx[er] : er) * ldq + kc * 16;
    const int8_t* wp = Wq + ((size_t) g * N + by * 128 + mr) * ldq + kc * 16;
    uint4 rx[2], rw[2];
    auto load = [&](int kt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            rx[j] = *(const uint4*) (xp + kt * 64 + j * 32);
            rw[j] = *(const uint4*) (wp + kt * 64 + j * 32);
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t *px = sx[b] + (2 * j + kc) * 4 * 128 + mr, *pw = sw[b] + (2 * j + kc) * 4 * 128 + mr;
            px[0] = rx[j].x; px[128] = rx[j].y; px[256] = rx[j].z; px[384] = rx[j].w;
            pw[0] = rw[j].x; pw[128] = rw[j].y; pw[256] = rw[j].z; pw[384] = rw[j].w;
        }
    };
    int s[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) s[i][j] = 0;
    load(0);
    store(0);
    __syncthreads();
    int b = 0;
    if constexpr (BR) {   // the uniform `two` test hoisted out of the K loop (same bits)
        if (two) {
            for (int kt = 0; kt < NK; ++kt) {
                const bool more = kt + 1 < NK;
                if (more) load(kt + 1);
#pragma unroll 2
                for (int kp = 0; kp < 16; ++kp) {
                    const uint4 w0 = *(const uint4*) (sw[b] + kp * 128 + tx * 4), w1 = *(const uint4*) (sw[b] + kp * 128 + tx * 4 + 64);
                    const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const uint4 a0 = *(const uint4*) (sx[b] + kp * 128 + ty * 4);
                    const uint32_t a[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) s[i][j] = __builtin_amdgcn_sdot4((int) a[i], (int) w[j], s[i][j], false);
                    const uint4 a1 = *(const uint4*) (sx[b] + kp * 128 + ty * 4 + 64);
                    const uint32_t c[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) s[4 + i][j] = __builtin_amdgcn_sdot4((int) c[i], (int) w[j], s[4 + i][j], false);
                }
                if (more) store(b ^ 1);
                __syncthreads();
                b ^= 1;
            }
        } else {
            for (int kt = 0; kt < NK; ++kt) {
                const bool more = kt + 1 < NK;
                if (more) load(kt + 1);
#pragma unroll 2
                for (int kp = 0; kp < 16; ++kp) {
                    const uint4 w0 = *(const uint4*) (sw[b] + kp * 128 + tx * 4), w1 = *(const uint4*) (sw[b] + kp * 128 + tx * 4 + 64);
                    const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const uint4 a0 = *(const uint4*) (sx[b] + kp * 128 + ty * 4);
                    const uint32_t a[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) s[i][j] = __builtin_amdgcn_sdot4((int) a[i], (int) w[j], s[i][j], false);
                }
                if (more) store(b ^ 1);
                __syncthreads();
                b ^= 1;
            }
        }
    } else {
        for (int kt = 0; kt < NK; ++kt) {
            const bool more = kt + 1 < NK;
            if (more) load(kt + 1);
#pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const uint4 w0 = *(const uint4*) (sw[b] + kp * 128 + tx * 4), w1 = *(const uint4*) (sw[b] + kp * 128 + tx * 4 + 64);
                const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const uint4 a0 = *(const uint4*) (sx[b] + kp * 128 + ty * 4);
                const uint32_t a[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) s[i][j] = __builtin_amdgcn_sdot4((int) a[i], (int) w[j], s[i][j], false);
                if (two) {   // uniform
                    const uint4 a1 = *(const uint4*) (sx[b] + kp * 128 + ty * 4 + 64);
                    const uint32_t c[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) s[4 + i][j] = __builtin_amdgcn_sdot4((int) c[i], (int) w[j], s[4 + i][j], false);
                }
            }
            if (more) store(b ^ 1);
            __syncthreads();
            b ^= 1;
        }
    }
    const float* swg = Sw + (size_t) g * N + by * 128 + tx * 4;
    const float4 f0 = *(const float4*) swg, f1 = *(const float4*) (swg + 64);
    const float fw[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = ty * 4 + (i & 3) + (i >> 2) * 64;
        if (e >= nv) continue;
        const int id = ent_idx[e_lo + e];
        if constexpr (GU) {
            const float fx = Sx[id];
            __half h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float) s[i][j] * fx * fw[j], uv = (float) s[i][4 + j] * fx * fw[4 + j];
                h[j] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
            }
            *(uint2*) (H + (size_t) (e_lo + e) * W8_FF + by * 64 + tx * 4) = *(const uint2*) h;
        } else {
            const float fx = Sx[e_lo + e];
            float4* o = (float4*) (out + (size_t) id * W8_K + by * 128 + tx * 4);
            o[0] = make_float4((float) s[i][0] * fx * fw[0], (float) s[i][1] * fx * fw[1], (float) s[i][2] * fx * fw[2], (float) s[i][3] * fx * fw[3]);
            o[16] = make_float4((float) s[i][4] * fx * fw[4], (float) s[i][5] * fx * fw[5], (float) s[i][6] * fx * fw[6], (float) s[i][7] * fx * fw[7]);
        }
    }
}

int64_t w8_min_t() {   // 0: off
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_GFX906_EXPERT_W8");
        if (e == nullptr || std::atoi(e) == 0) return (int64_t) 0;
        const char* m = std::getenv("STRATA_GFX906_EXPERT_W8_MIN_T");
        return m ? std::max<int64_t>(1, std::atoll(m)) : (int64_t) 1024;
    }();
    return v;
}
// native_expert_i8_quantize's hook: the chunk's activations as int8 rows with one scale, beside the q8_1 image `y`
void w8_note_x(const float* x, int64_t rows, int64_t cols, const void* y, cudaStream_t s) {
    if (g_w8.key == y) g_w8.key = nullptr;
    if (w8_min_t() == 0 || rows < w8_min_t() || cols != W8_K || ((uintptr_t) x & 15) != 0) return;
    if (!g_w8.x.grow((size_t) rows * (w8_ld(W8_K) + 4), s)) return;
    w8_rows_kernel<false><<<(unsigned) rows, 256, 0, s>>>(x, (int8_t*) g_w8.x.p, (float*) ((int8_t*) g_w8.x.p + (size_t) rows * w8_ld(W8_K)), w8_ld(W8_K));
    g_w8.key = y;
    g_w8.rows = rows;
}
template <bool GU>
bool w8_prep(int t, const unsigned long long* gp, const int32_t* ng, int8_t* q, float* sc, const NativeExpertLayout& L, unsigned groups, cudaStream_t s) {
    const dim3 grid(groups, GU ? 32 : 16);   // 32 / 128 rows a block
#define W8_CASE(T) case T: w8_prep_kernel<T, GU><<<grid, 256, 0, s>>>(gp, ng, q, sc, L, w8_ld(GU ? W8_K : W8_FF)); return true;
    switch (t) {
        W8_CASE(16) W8_CASE(17) W8_CASE(18) W8_CASE(21) W8_CASE(22) W8_CASE(12)
        default: break;
    }
    if constexpr (GU) {
        switch (t) { W8_CASE(19) W8_CASE(23) W8_CASE(29) default: break; }
    }
#undef W8_CASE
    return false;
}
bool w8_type(int t, bool gu) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 12 || (gu && (t == 19 || t == 23 || t == 29)); }
// one launch of native_expert_i8 on these kernels; false: nothing was launched, the caller's kernels run
bool w8_run(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
            const int32_t* ent_tok, int64_t groups, int64_t entries, const void* x_q8_1, float* out, cudaStream_t s) {
    if (g_w8.key == nullptr || g_w8.key != x_q8_1 || L.n_embd != W8_K || L.n_ff != W8_FF || !w8_type(L.gu_type, true) || !w8_type(L.d_type, false) ||
        groups > 64 || ((uintptr_t) out & 15) != 0)
        return false;
    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t G = (size_t) groups, E = (size_t) entries;
    const int lk = w8_ld(W8_K), lf = w8_ld(W8_FF);
    const size_t W8_GU = (size_t) 2 * W8_FF * lk, W8_D = (size_t) W8_K * lf;
    const size_t w_d = G * W8_GU, w_sg = w_d + G * W8_D, w_sd = w_sg + G * 2 * W8_FF * 4;
    const size_t h_q = up(E * W8_FF * 2), h_s = h_q + up(E * lf), h_t = h_s + up(E * 4);
    // (weights: room for 24 experts at least, a launch has about 17)
    if (!g_w8.w.grow(std::max<size_t>(G, 24) * (W8_GU + W8_D + (2 * W8_FF + W8_K) * 4), s) || !g_w8.h.grow(h_t + (G + 1) * 4, s)) return false;
    int8_t *w = (int8_t*) g_w8.w.p, *h = (int8_t*) g_w8.h.p, *x = (int8_t*) g_w8.x.p;
    int32_t* tile_off = (int32_t*) (h + h_t);
    w8_prep<true>(L.gu_type, grp_ptr, n_groups, w, (float*) (w + w_sg), L, (unsigned) G, s);
    w8_prep<false>(L.d_type, grp_ptr, n_groups, w + w_d, (float*) (w + w_sd), L, (unsigned) G, s);
    i8_tiles_kernel<<<1, 256, 0, s>>>(grp_start, n_groups, 128, tile_off);
    const unsigned tiles = (unsigned) (E / 128 + G);   // an upper bound: the blocks past the last tile return at once
    const bool swz = w8_swz(), br = w8_branch();
    const dim3 g_gu = swz ? dim3(tiles * (2 * W8_FF / 128), 1) : dim3(tiles, 2 * W8_FF / 128);
    const dim3 g_dn = swz ? dim3(tiles * (W8_K / 128), 1) : dim3(tiles, W8_K / 128);
    if (swz) {
        if (br)
            w8_tile_kernel<true, true, true><<<g_gu, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_tok, x, (const float*) (x + (size_t) g_w8.rows * lk),
                                                                 w, (const float*) (w + w_sg), (__half*) h, nullptr, lk);
        else
            w8_tile_kernel<true, true, false><<<g_gu, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_tok, x, (const float*) (x + (size_t) g_w8.rows * lk),
                                                                   w, (const float*) (w + w_sg), (__half*) h, nullptr, lk);
    } else {
        if (br)
            w8_tile_kernel<true, false, true><<<g_gu, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_tok, x, (const float*) (x + (size_t) g_w8.rows * lk),
                                                                   w, (const float*) (w + w_sg), (__half*) h, nullptr, lk);
        else
            w8_tile_kernel<true, false, false><<<g_gu, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_tok, x, (const float*) (x + (size_t) g_w8.rows * lk),
                                                                    w, (const float*) (w + w_sg), (__half*) h, nullptr, lk);
    }
    w8_rows_kernel<true><<<(unsigned) E, 64, 0, s>>>(h, h + h_q, (float*) (h + h_s), lf);
    if (swz) {
        if (br)
            w8_tile_kernel<false, true, true><<<g_dn, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_dst, h + h_q, (const float*) (h + h_s), w + w_d,
                                                                   (const float*) (w + w_sd), nullptr, out, lf);
        else
            w8_tile_kernel<false, true, false><<<g_dn, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_dst, h + h_q, (const float*) (h + h_s), w + w_d,
                                                                    (const float*) (w + w_sd), nullptr, out, lf);
    } else {
        if (br)
            w8_tile_kernel<false, false, true><<<g_dn, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_dst, h + h_q, (const float*) (h + h_s), w + w_d,
                                                                    (const float*) (w + w_sd), nullptr, out, lf);
        else
            w8_tile_kernel<false, false, false><<<g_dn, 256, 0, s>>>(grp_start, n_groups, tile_off, ent_dst, h + h_q, (const float*) (h + h_s), w + w_d,
                                                                     (const float*) (w + w_sd), nullptr, out, lf);
    }
    check("gfx906 expert W8A8");
    return true;
}
// STRATA_GFX906_EXPERT_W8_CHECK=n (diagnostic): the first n launches run on both paths; the relative RMS difference of up to 64 output rows
int w8_check_left() { static int n = [] { const char* e = std::getenv("STRATA_GFX906_EXPERT_W8_CHECK"); return e ? std::atoi(e) : 0; }(); return n > 0 ? n-- : 0; }
std::vector<float> w8_sample(const int32_t* ent_dst, int64_t entries, const float* out, cudaStream_t s) {
    cudaStreamSynchronize(s);
    std::vector<int32_t> d((size_t) entries);
    cudaMemcpy(d.data(), ent_dst, d.size() * 4, cudaMemcpyDeviceToHost);
    const int64_t n = std::min<int64_t>(64, entries);
    std::vector<float> r((size_t) n * W8_K);
    for (int64_t i = 0; i < n; ++i) cudaMemcpy(r.data() + i * W8_K, out + (size_t) d[(size_t) (i * (entries - 1) / std::max<int64_t>(1, n - 1))] * W8_K, W8_K * 4, cudaMemcpyDeviceToHost);
    return r;
}
void w8_report(const NativeExpertLayout& L, int64_t groups, int64_t entries, const std::vector<float>& a, const std::vector<float>& b) {
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double d = (double) a[i] - b[i]; e2 += d * d; r2 += (double) b[i] * b[i]; }
    std::fprintf(stderr, "strata expert-w8 check: gate/up type %d, down type %d, %lld experts, %lld entries: relative RMS %.3e\n", L.gu_type, L.d_type,
                 (long long) groups, (long long) entries, std::sqrt(e2 / std::max(r2, 1e-30)));
}
