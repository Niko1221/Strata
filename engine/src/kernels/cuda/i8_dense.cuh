// src/kernels/cuda/i8_dense.cuh - STRATA_DENSE_I8: the prompt path's dense projections (Gemm::native, src/prefill/gemm_dense_i8.cu) as an int8 dot-product
// GEMM, for the RX 6000 / Radeon Pro V620 (gfx1030) only.  Included once by iq_kernels.cu right after i8_expert.cuh, INSIDE its anonymous namespace: it reuses that
// file's weight decoders (i8_offs / i8_load / i8_pack / i8_convert of i8_expert.cuh), the IQ4_NL table and i8_dot0 (the three-operand v_dot4_i32_i8).  The public entry
// points (include/strata/kernels/dense_i8.hpp) sit at the end, between a close and a reopen of the anonymous namespace.
//
// Y[t, n] = sum_k X[t, k] W[n, k], W one dense GGUF matrix (row-major, N rows of K values), X the chunk's FP16 activations, Y FP32 with row stride ldy.
//
// Activations: i8d_quant_f16_kernel turns X into the int8 image of the expert kernels (blocks of 32 values {float d; int8 q[32]}, 36 bytes; d_inv = 127 / amax,
// q = roundf(x d_inv), d = 1 / d_inv, an all-zero block d = 0): one FP32 scale per 32 values of a row, rounding to nearest, ties away from zero.  The image of
// a chunk lives in the Gemm's dequant scratch (unused on this route), written right before the product on the same stream: nothing is kept between calls.
//
// Weights: read in their GGUF layout (no copy, no VRAM), decoded per stage into int8 words in shared memory by i8_expert.cuh's decoders.  Q8_0 needs no decode:
// its 32 code bytes are copied and its FP16 d becomes the sub-block scale.  Formats: Q8_0 (8), IQ4_XS (23), IQ4_NL (20), Q5_K (13), Q5_1 (7), Q6_K (14).
//
// Tile (why not i8b_kernel as it is): a block owns 256 weight rows x 64 tokens and walks K in stages of 64 values (two 32-value sub-blocks).  A lane owns 8 rows
// (lane + 32 i) x 8 tokens (8 wave + j): per 32 values a wave reads 16 b128 weight words, 8 b64 scale pairs, 16 b128 activation words and 8 b64 activation
// scales from shared memory for 64 (row, token) dots of 8 dp4a each.  i8b_kernel's 4 x 16 lane tile reads 12 b128 + 32 b128 + 16 b32 for the same 64 dots, and
// its own notes say that loop is bound by shared-memory reads.  The integer scale of a sub-block is folded into its float scale at decode (exact: an FP16 d times
// an integer of at most 8 bits), so the dot loop has no 32-bit integer multiply (i8_kernel's IQ4_XS path issues v_mul_lo_u32, quarter rate, per dot).
// Per (row, token, 32 values): 8 v_dot4 + cvt + mul + fma (the minimum formats Q5_K / Q5_1 one fma more, Q6_K's two half scales 2 cvt + 2 mul + 2 fma).
//
// Shared memory (dwords): weights 2 x 256 x 20 | activations 2 x 64 x 20 | weight scales 2 x 2 x 256 float2 | activation scales 2 x 64 float4 = 61,440 bytes.
// Row strides of 20 dwords (5 x 4, odd multiple of 4: every 8 lanes of a b128 read hit 8 distinct 4-bank groups).
//
// Shapes: any N (rows past N decode as zeros and are not stored), any T (tokens past T are zero and not stored), K a multiple of 64 (of 256 for the 256-value
// formats), ldy >= N.  Rows are addressed with 32-bit byte offsets: a matrix under 4 GiB.
// The default when STRATA_DENSE_I8 is not set (the device must still be a gfx1030): off until the route is measured on the owner's cards.
constexpr bool kDenseI8Default = false;
constexpr int I8D_NR = 256;   // weight rows per block
constexpr int I8D_NE = 64;    // tokens per block
constexpr int I8D_KS = 64;    // values of K per stage
constexpr int I8D_LD = 20;    // dwords per shared row of a stage (16 + 4)
__host__ __device__ constexpr bool i8d_type(int t) { return t == 8 || t == 23 || t == 20 || t == 13 || t == 7 || t == 14; }
struct I8DSmem {
    static constexpr int SZ_W = I8D_NR * I8D_LD, SZ_A = I8D_NE * I8D_LD, SZ_S = 2 * I8D_NR * 2, SZ_D = I8D_NE * 4;
    static constexpr int o_w = 0, o_a = o_w + 2 * SZ_W, o_s = o_a + 2 * SZ_A, o_d = o_s + 2 * SZ_S, total = o_d + 2 * SZ_D;
    static constexpr size_t bytes = (size_t) total * 4;
};
// a 16-byte shared-memory word as a native vector, so the load stays one ds_read_b128 (read through uint4 - a struct - the loads were split into
// ds_read2_b32 pairs; dword reads by 32 lanes on a 20-dword row stride meet 4-way bank conflicts, the b128 form is conflict-free)
typedef uint32_t i8d_v4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ i8d_v4 i8d_lds16(const uint32_t* p) { return *reinterpret_cast<const i8d_v4*>(p); }
static_assert(I8DSmem::bytes <= 64 * 1024, "the dense int8 tile must fit gfx1030's 64 KB of LDS per workgroup");

// X (FP16, rows of stride ldx) -> the int8 image, one thread per 32-value block (64 bytes read as four 16-byte loads; X rows 16-byte aligned, K % 32 == 0).
__global__ void __launch_bounds__(256) i8d_quant_f16_kernel(const uint16_t* __restrict__ X, long long ldx, int nb_row, long long nblocks, uint8_t* __restrict__ Q) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    const long long r = i / nb_row, b = i - r * nb_row;
    const uint4* src = reinterpret_cast<const uint4*>(X + r * ldx + b * 32);
    uint32_t h[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 v = src[k];
        h[4 * k] = v.x; h[4 * k + 1] = v.y; h[4 * k + 2] = v.z; h[4 * k + 3] = v.w;
    }
    float x[32];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        x[2 * k] = i8_half(h[k]);
        x[2 * k + 1] = i8_half(h[k] >> 16);
        amax = fmaxf(amax, fmaxf(fabsf(x[2 * k]), fabsf(x[2 * k + 1])));
    }
    const float d_inv = 127.0f / amax;
    uint32_t* dst = reinterpret_cast<uint32_t*>(Q + i * 36);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) w |= (uint32_t) (uint8_t) i8_code(x[4 * k + j], d_inv, amax) << (8 * j);
        dst[1 + k] = w;
    }
    dst[0] = __float_as_uint(amax == 0.0f ? 0.0f : 1.0f / d_inv);
}

template <int T, int V = 0>
__global__ void __launch_bounds__(256)
i8d_kernel(const uint8_t* __restrict__ Wp, uint32_t row_bytes, const uint8_t* __restrict__ Ap, float* __restrict__ Y, int nt, int N, int K, long long ldy) {
    using SM = I8DSmem;
    extern __shared__ uint4 i8d_dyn[];
    uint32_t* const smem = (uint32_t*) i8d_dyn;
    uint32_t* const s_w = smem + SM::o_w;
    uint32_t* const s_a = smem + SM::o_a;
    float* const s_s = (float*) (smem + SM::o_s);   // [buf][sub-block 0/1][row] float2 {sA, sB}
    float* const s_d = (float*) (smem + SM::o_d);   // [buf][token] float4 {d_x blk 0, d_x sum blk 0, d_x blk 1, d_x sum blk 1}
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int e0 = blockIdx.x * I8D_NE, r0 = blockIdx.y * I8D_NR;
    const int ns = K / I8D_KS;
    I8P const blob = i8_uniform(I8_GPTR(Wp));
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    // decode: two passes per stage; pass p: tile row p * 128 + tid / 2, sub-block tid % 2 of the stage (two lanes read the two neighbouring sub-blocks of a row)
    bool rv[2];
    uint32_t roff[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int row = r0 + p * 128 + (tid >> 1);
        rv[p] = row < N;
        roff[p] = (uint32_t) (rv[p] ? row : 0) * row_bytes;
    }
    // activations: the first 128 threads, token ea = tid / 2, block ba = tid % 2 of the stage
    const bool a_thr = tid < 128;
    const int ea = (tid >> 1) & 63, ba = tid & 1;
    const bool av = a_thr && e0 + ea < nt;
    I8P const abase = I8_GPTR(Ap) + (size_t) (av ? e0 + ea : 0) * (size_t) ((K / 32) * 36) + (size_t) ba * 36;

    auto load_w = [&](int st, uint32_t (&r)[2][I8NR<T>]) {
#pragma unroll
        for (int p = 0; p < 2; ++p)
            if (rv[p]) {
                const int sb = 2 * st + (tid & 1);   // sub-block of the row; i8_load's 128-value stage sb / 4, its sub-block sb % 4
                i8_load<T>(blob, i8_offs<T>(roff[p], sb & 3), sb >> 2, r[p]);
            }
    };
    auto store_w = [&](int buf, int st, const uint32_t (&r)[2][I8NR<T>]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sb = 2 * st + (tid & 1), ib = sb & 7;
            uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float sA = 0.0f, sB = 0.0f;
            if (rv[p]) {
                uint32_t w[I8NW<T>];
                int m0, m1;
                float base, minv = 0.0f;
                i8_pack<T>(r[p], ib, w);
                i8_convert<T>(w, nullptr, nullptr, kv, q, m0, m1, base, ib, &minv);
                sA = base * (float) m0;
                sB = i8_two_scales(T) ? base * (float) m1 : minv;
            }
            const int lr = p * 128 + (tid >> 1);
            uint4* dst = (uint4*) (s_w + buf * SM::SZ_W + lr * I8D_LD + (tid & 1) * 8);
            dst[0] = make_uint4(q[0], q[1], q[2], q[3]);
            dst[1] = make_uint4(q[4], q[5], q[6], q[7]);
            ((float2*) (s_s + buf * SM::SZ_S))[(tid & 1) * I8D_NR + lr] = make_float2(sA, sB);
        }
    };
    auto load_a = [&](int st, uint32_t (&ar)[9]) {
        if (av) {
            I8P p = abase + (size_t) st * 72;
#pragma unroll
            for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
        }
    };
    auto store_a = [&](int buf, const uint32_t (&ar)[9]) {
        if (a_thr) {
            uint4* d = (uint4*) (s_a + buf * SM::SZ_A + ea * I8D_LD + ba * 8);
            d[0] = make_uint4(ar[1], ar[2], ar[3], ar[4]);
            d[1] = make_uint4(ar[5], ar[6], ar[7], ar[8]);
            const float dx = __uint_as_float(ar[0]);
            float sx = 0.0f;
            if constexpr (i8_min_type(T)) {   // d_x * the sum of the block's 32 codes (exact integer sum, one float multiply), for the minimum term
                int sum = ggml_cuda_dp4a((int) ar[1], 0x01010101, 0);
#pragma unroll
                for (int k = 2; k < 9; ++k) sum = ggml_cuda_dp4a((int) ar[k], 0x01010101, sum);
                sx = dx * (float) sum;
            }
            *(float2*) (s_d + buf * SM::SZ_D + ea * 4 + 2 * ba) = make_float2(dx, sx);
        }
    };

    float acc[8][8];   // [token j][row i]
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
    uint32_t wraw[2][I8NR<T>], ar[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) ar[k] = 0;   // a token past T stages zeros (d 0, codes 0): its terms are exact zeros
    load_w(0, wraw);
    load_a(0, ar);
    store_w(0, 0, wraw);
    store_a(0, ar);
    __syncthreads();
    const bool wave_on = e0 + 8 * wave < nt;   // uniform per wave: a wave whose 8 tokens are all past T only stages
    for (int st = 0; st < ns; ++st) {
        const int buf = st & 1;
        if (st + 1 < ns) { load_w(st + 1, wraw); load_a(st + 1, ar); }
        if (wave_on) {
            const uint32_t* const Wb = s_w + buf * SM::SZ_W;
            const uint32_t* const Ab = s_a + buf * SM::SZ_A;
            const float2* const Sb = (const float2*) (s_s + buf * SM::SZ_S);
            const float* const Db = s_d + buf * SM::SZ_D;
#pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                i8d_v4 wv[8][2];
                float2 sc[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = lane + 32 * i;
                    wv[i][0] = i8d_lds16(Wb + row * I8D_LD + blk * 8);
                    wv[i][1] = i8d_lds16(Wb + row * I8D_LD + blk * 8 + 4);
                    sc[i] = Sb[blk * I8D_NR + row];
                }
                // V & 1 (STRATA_DENSE_I8=3): the next token's activation words and scales are read before this token's products (one LDS latency
                // hidden per token instead of waited on)
                i8d_v4 na0, na1;
                float2 ndd;
                if constexpr (V & 1) {
                    const int e = 8 * wave;
                    na0 = i8d_lds16(Ab + e * I8D_LD + blk * 8);
                    na1 = i8d_lds16(Ab + e * I8D_LD + blk * 8 + 4);
                    ndd = *(const float2*) (Db + e * 4 + 2 * blk);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int e = 8 * wave + j;
                    i8d_v4 a0, a1;
                    float2 dd;
                    if constexpr (V & 1) {
                        a0 = na0; a1 = na1; dd = ndd;
                        if (j + 1 < 8) {
                            na0 = i8d_lds16(Ab + (e + 1) * I8D_LD + blk * 8);
                            na1 = i8d_lds16(Ab + (e + 1) * I8D_LD + blk * 8 + 4);
                            ndd = *(const float2*) (Db + (e + 1) * 4 + 2 * blk);
                        }
                    } else {
                        a0 = i8d_lds16(Ab + e * I8D_LD + blk * 8);
                        a1 = i8d_lds16(Ab + e * I8D_LD + blk * 8 + 4);
                        dd = *(const float2*) (Db + e * 4 + 2 * blk);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int s0 = i8_dot0((int) wv[i][0].x, (int) a0.x);
                        s0 = ggml_cuda_dp4a((int) wv[i][0].y, (int) a0.y, s0);
                        s0 = ggml_cuda_dp4a((int) wv[i][0].z, (int) a0.z, s0);
                        s0 = ggml_cuda_dp4a((int) wv[i][0].w, (int) a0.w, s0);
                        if constexpr (i8_two_scales(T)) {   // Q6_K: an int8 scale per 16 values
                            int s1 = i8_dot0((int) wv[i][1].x, (int) a1.x);
                            s1 = ggml_cuda_dp4a((int) wv[i][1].y, (int) a1.y, s1);
                            s1 = ggml_cuda_dp4a((int) wv[i][1].z, (int) a1.z, s1);
                            s1 = ggml_cuda_dp4a((int) wv[i][1].w, (int) a1.w, s1);
                            acc[j][i] = fmaf((float) s0, sc[i].x * dd.x, acc[j][i]);
                            acc[j][i] = fmaf((float) s1, sc[i].y * dd.x, acc[j][i]);
                        } else {
                            s0 = ggml_cuda_dp4a((int) wv[i][1].x, (int) a1.x, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].y, (int) a1.y, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].z, (int) a1.z, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].w, (int) a1.w, s0);
                            acc[j][i] = fmaf((float) s0, sc[i].x * dd.x, acc[j][i]);
                            if constexpr (i8_min_type(T)) acc[j][i] = fmaf(sc[i].y, dd.y, acc[j][i]);
                        }
                    }
                }
            }
        }
        if (st + 1 < ns) { store_w(buf ^ 1, st + 1, wraw); store_a(buf ^ 1, ar); }
        __syncthreads();
    }
    if (!wave_on) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = e0 + 8 * wave + j;
        if (e < nt) {
            float* o = Y + (size_t) e * (size_t) ldy + r0 + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (r0 + lane + 32 * i < N) o[32 * i] = acc[j][i];
        }
    }
}

int native_dense_i8_mode_cached();
template <int T>
void i8d_launch(const void* W, uint32_t row_bytes, const void* xq, float* Y, int nt, int N, int K, long long ldy, cudaStream_t s) {
    const dim3 grid((unsigned) ((nt + I8D_NE - 1) / I8D_NE), (unsigned) ((N + I8D_NR - 1) / I8D_NR));
    if (T != 13 && native_dense_i8_mode_cached() == 3)   // (Q5_K: 1.02 - 1.04 times kernel 1's time with the read-ahead, hip_dense_i8_bench: it keeps kernel 1)
        i8d_kernel<T, 1><<<grid, 256, I8DSmem::bytes, s>>>((const uint8_t*) W, row_bytes, (const uint8_t*) xq, Y, nt, N, K, ldy);
    else
        i8d_kernel<T, 0><<<grid, 256, I8DSmem::bytes, s>>>((const uint8_t*) W, row_bytes, (const uint8_t*) xq, Y, nt, N, K, ldy);
}

// per-device switch state (the test's override wins over the environment); the refusal and plan lines are printed once per device
std::atomic<int> g_i8d_force{-1};
std::atomic<int8_t> g_i8d_cached[64];   // 0 unknown, else the mode + 1 (1 off, 2 the first kernel, 3 the second)
std::mutex g_i8d_mu;

}  // namespace (reopened below)

// ------------------------------------------------------------------------------------------------ public entry points (include/strata/kernels/dense_i8.hpp)
bool native_dense_i8_device_ok() noexcept {
#if defined(__HIPCC__)
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return std::strncmp(p.gcnArchName, "gfx1030", 7) == 0 && (p.gcnArchName[7] == '\0' || p.gcnArchName[7] == ':');
#else
    return false;
#endif
}

void native_dense_i8_set_mode(int mode) noexcept {
    g_i8d_force.store(mode < 0 ? -1 : mode > 3 ? 3 : mode, std::memory_order_relaxed);
    for (auto& c : g_i8d_cached) c.store(0, std::memory_order_relaxed);
}

int native_dense_i8_mode() noexcept {
#if defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (const int8_t c = g_i8d_cached[dev].load(std::memory_order_relaxed)) return c - 1;
    const int force = g_i8d_force.load(std::memory_order_relaxed);
    const char* e = std::getenv("STRATA_DENSE_I8");
    const bool env = e != nullptr && e[0] != '\0';
    // 1: the first kernel (i8d_kernel); 2: the second (i8e_kernel, i8_dense2.cuh) for Q8_0 / IQ4_XS / IQ4_NL / Q5_K and the first for the rest
    // 3: the first kernel with the next token's activations read ahead (i8d_kernel<T, 1>, same bits)
    const int asked = force >= 0 ? force : env ? (e[0] == '1' ? 1 : e[0] == '2' ? 2 : e[0] == '3' ? 3 : 0) : (kDenseI8Default ? 1 : 0);
    const bool ok = native_dense_i8_device_ok();
    const int mode = ok ? asked : 0;
    if (asked && !ok && (force >= 0 || env))
        std::fprintf(stderr, "strata prefill: HIP device %d - STRATA_DENSE_I8=%d is for gfx1030 only: the dense projections stay on the FP16 path\n", dev, asked);
    g_i8d_cached[dev].store((int8_t) (mode + 1), std::memory_order_relaxed);
    return mode;
#else
    return 0;
#endif
}

bool native_dense_i8_on() noexcept { return native_dense_i8_mode() > 0; }
namespace {
int native_dense_i8_mode_cached() { return native_dense_i8_mode(); }
}  // namespace

int64_t native_dense_i8_min_t() noexcept {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_MIN_T");
        const long long n = e != nullptr && e[0] != '\0' ? std::atoll(e) : 64;
        return (int64_t) (n < 1 ? 1 : n);
    }();
    return v;
}

const char* native_dense_i8_refusal(int type, int64_t N, int64_t K) noexcept {
    if (!i8d_type(type)) return "format not covered";
    if (N <= 0 || K <= 0 || N > INT32_MAX || K > INT32_MAX) return "shape";
    if (K % I8D_KS != 0) return "K not a multiple of 64";
    if (K % i8_block_vals(type) != 0) return "K not a whole number of blocks";
    const uint64_t rb = (uint64_t) (K / i8_block_vals(type)) * (uint64_t) i8_block_bytes(type);
    if (rb * (uint64_t) N >= ((uint64_t) 1 << 32)) return "matrix of 4 GiB or more";
    return nullptr;
}

size_t native_dense_i8_x_row_bytes(int64_t K) noexcept { return (size_t) (K / 32) * 36; }

void native_dense_i8_quantize_f16(const uint16_t* X, int64_t ldx, int64_t T, int64_t K, void* xq, void* stream) {
    const long long nb = (long long) T * (K / 32);
    if (nb <= 0) return;
    i8d_quant_f16_kernel<<<(unsigned) ((nb + 255) / 256), 256, 0, (cudaStream_t) stream>>>(X, (long long) ldx, (int) (K / 32), nb, (uint8_t*) xq);
    check("native_dense_i8_quantize_f16");
}

void native_dense_i8(int type, const void* W, const void* xq, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    if (T <= 0) return;
    if (const char* why = native_dense_i8_refusal(type, N, K)) {
        std::fprintf(stderr, "native_dense_i8: type %d at %lld x %lld: %s\n", type, (long long) N, (long long) K, why);
        std::exit(1);
    }
    const uint32_t rb = (uint32_t) ((K / i8_block_vals(type)) * i8_block_bytes(type));
    cudaStream_t s = (cudaStream_t) stream;
    switch (type) {
        case 8: i8d_launch<8>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        case 23: i8d_launch<23>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        case 20: i8d_launch<20>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        case 13: i8d_launch<13>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        case 7: i8d_launch<7>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        default: i8d_launch<14>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
    }
    check("native_dense_i8");
}

namespace {
const char* i8d_type_name(int t) {
    return t == 8 ? "Q8_0" : t == 23 ? "IQ4_XS" : t == 20 ? "IQ4_NL" : t == 13 ? "Q5_K" : t == 7 ? "Q5_1" : t == 14 ? "Q6_K" : t == 12 ? "Q4_K" : t == 6 ? "Q5_0" :
           t == 30 ? "BF16" : t == 1 ? "F16" : t == 0 ? "F32" : nullptr;
}
}  // namespace

void native_dense_i8_plan(const NativeDenseI8Item* items, size_t n) {
    const int mode = native_dense_i8_mode();
    if (mode == 0) return;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    std::map<std::string, int> take, keep;   // "type" -> count; "type (reason)" -> count
    for (size_t i = 0; i < n; ++i) {
        const char* tn = i8d_type_name(items[i].type);
        const std::string name = tn ? tn : ("type " + std::to_string(items[i].type));
        if (const char* why = native_dense_i8_refusal(items[i].type, items[i].n, items[i].k)) ++keep[name + " (" + why + ")"];
        else if (mode == 2) ++take[name + (native_dense_i8_gen2_takes(items[i].type, items[i].n, items[i].k, nullptr) ? " [2nd kernel]" : " [1st kernel]")];
        else ++take[name];
    }
    std::string a, b;
    for (const auto& [k, v] : take) a += (a.empty() ? "" : ", ") + k + " x" + std::to_string(v);
    for (const auto& [k, v] : keep) b += (b.empty() ? "" : ", ") + k + " x" + std::to_string(v);
    std::lock_guard<std::mutex> lk(g_i8d_mu);
    std::fprintf(stderr, "strata prefill: HIP device %d gfx1030 - dense int8 route (STRATA_DENSE_I8=%d): int8: %s; FP16 path: %s; chunks under %lld tokens stay FP16\n",
                 dev, mode, a.empty() ? "none" : a.c_str(), b.empty() ? "none" : b.c_str(), (long long) native_dense_i8_min_t());
}

void native_dense_i8_note_fallback(int type, int64_t N, int64_t K, const char* why) {
    static std::set<std::tuple<int, int64_t, int64_t, std::string>> said;
    std::lock_guard<std::mutex> lk(g_i8d_mu);
    if (!said.emplace(type, N, K, why).second) return;
    const char* tn = i8d_type_name(type);
    std::fprintf(stderr, "strata prefill: dense int8 route: %s %lld x %lld stays on the FP16 path (%s)\n", tn ? tn : "?", (long long) N, (long long) K, why);
}

namespace {   // (iq_kernels.cu's anonymous namespace continues after the include)
