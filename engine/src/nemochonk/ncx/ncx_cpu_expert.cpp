// ncx_cpu_expert.cpp - thread pool, decode tables, scalar kernels and runtime ISA dispatch for the CPU expert path.
// See ncx_cpu_expert.hpp. The SIMD row kernels live in ncx_cpu_expert_avx2.cpp / ncx_cpu_expert_avx512.cpp, which
// are the only TUs compiled with AVX flags (selected at runtime).
#include "ncx_cpu_expert.hpp"

#include "ncx_cpu_expert_impl.hpp"
#include "ncx_cpu_expert_iq.hpp"
#include "ncx_cpu_expert_iq_r4.hpp"
#include "ncx_iq_codec.cuh"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NCX_CPU_PAUSE() _mm_pause()
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#else
#define NCX_CPU_PAUSE() std::this_thread::yield()
#endif

namespace ncx {
// sp-itl: bounded spin -> yield -> short sleeps (POSIX). The pool's waits (phase-1 -> phase-2 of a unit, the caller waiting for the last item) used to spin on
// _mm_pause forever: when other processes use the cores the thread that owns the awaited item can be descheduled while 15 spinners burn the cores
// (near-livelock seen on boxia). Uncontended waits last a few microseconds and never leave the first stage.
// On Windows (#11072), sleep_for(30 us) rounds up to the ~10-15.6 ms system clock tick and stalls CPU-expert decode nearly 2x: spin briefly, then yield without
// entering the OS timer sleep so ready workers run immediately without multi-millisecond stalls.
static inline void wait_backoff(unsigned& n) {
    ++n;
#if defined(_WIN32)
    if (n < 4096) NCX_CPU_PAUSE();
    else std::this_thread::yield();
#else
    if (n < 256) NCX_CPU_PAUSE();
    else if (n < 1024) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(30));
#endif
}
}  // namespace ncx

namespace ncx::cpux {

void Tables::build(const uint8_t* e8p) {
    std::memcpy(e8p_raw, e8p, sizeof(e8p_raw));
    for (int i = 0; i < 256; ++i) {
        for (int k = 0; k < 8; ++k) {
            e8p_mag[i][k] = (float)e8p[i * 8 + k];
            sign8[i][k] = ((i >> k) & 1) ? 0x80000000u : 0u;
            s3_hi[i][k] = ((i >> k) & 1) ? 4.0f : 0.0f;
        }
        for (int k = 0; k < 4; ++k) s3_lo[i][k] = (float)((i >> (2 * k)) & 3) - 3.5f;
        mx_one[i] = i == 255 ? 0.0f : std::ldexp(1.0f, i - 127);
        mx_half[i] = i == 255 ? 0.0f : std::ldexp(1.0f, i - 128);
    }
}

static const float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// weight t (0..255) of one 256-weight superblock (port of sb_dec in ncx_codec.cuh)
static inline float sb_dec(const Tables& T, int code, const uint8_t* sb, int t) {
    const float D = ld_half_le(sb);
    const float eff = D * ((float)sb[2 + (t >> 6)] * (1.0f / 255.0f));
    switch (code) {
        case DC_S8: return eff * (float)(int8_t)sb[6 + t];
        case DC_S6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case DC_S4: {
            const int q = (sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
            return eff * ((float)q - 7.5f);
        }
        case DC_S3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case DC_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = sb[6 + 2 * b], sg = sb[7 + 2 * b];
            const float mag = (float)T.e8p_raw[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

void rows_dot_scalar(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out) {
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        float acc = 0.f;
        if (code == DC_MX) {
            const uint8_t* w = base + (size_t)r * (size_t)(K >> 1);
            const uint8_t* s = base + (size_t)rows * (size_t)(K >> 1) + (size_t)r * (size_t)(K >> 5);
            for (int b = 0; b < (K >> 5); ++b) {
                float blk = 0.f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = w[b * 16 + j];
                    blk += kE2M1[byte & 15] * x[b * 32 + 2 * j] + kE2M1[byte >> 4] * x[b * 32 + 2 * j + 1];
                }
                acc += blk * T.mx_one[s[b]];
            }
        } else if (is_gguf_iq_code(code)) {
            const int sbb = iq_sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int s = 0; s < (K >> 8); ++s) {
                acc += iq_dot_sb_host(code, rowp + (size_t)s * (size_t)sbb, x + s * 256);
            }
        } else {
            const int sbb = sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int s = 0; s < (K >> 8); ++s) {
                const uint8_t* sb = rowp + (size_t)s * sbb;
                for (int t = 0; t < 256; ++t) acc += sb_dec(T, code, sb, t) * x[s * 256 + t];
            }
        }
        out[i] = acc;
    }
}

void w2_col_scalar(const Tables& T, const uint8_t* w2_col, int strip, int b0, int b1, const float* x, float* out128) {
    float acc[128] = {};
    const uint8_t* strip_base = w2_col + (size_t)strip * (128u * 2176u);
    for (int b = b0; b < b1; ++b) {
        int nz_k[32];
        float nz_x[32];
        int nnz = 0;
        const float* xb = x + 32 * b;
        for (int k = 0; k < 32; ++k) {
            if (xb[k] != 0.0f) { nz_k[nnz] = k; nz_x[nnz] = xb[k]; ++nnz; }
        }
        if (nnz == 0) continue;
        const uint8_t* grp = strip_base + (size_t)b * 2176u;
        const uint8_t* sc = grp + 2048u;
        float blk[128] = {};
        for (int i = 0; i < nnz; ++i) {
            const uint8_t* col = grp + (size_t)nz_k[i] * 64u;
            const float xv = nz_x[i];
            for (int r = 0; r < 32; ++r) {
                const uint8_t b_lo = col[r];
                const uint8_t b_hi = col[32 + r];
                blk[r] += kE2M1[b_lo & 15u] * xv;
                blk[32 + r] += kE2M1[b_lo >> 4] * xv;
                blk[64 + r] += kE2M1[b_hi & 15u] * xv;
                blk[96 + r] += kE2M1[b_hi >> 4] * xv;
            }
        }
        for (int r = 0; r < 128; ++r) acc[r] += blk[r] * T.mx_one[sc[r]];
    }
    std::memcpy(out128, acc, sizeof(acc));
}

// normalised 128-point Walsh-Hadamard transform in place (same butterfly order as fwht128_smem)
static inline void fwht128(float* s) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = s[j], b = s[j + len];
                s[j] = a + b;
                s[j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) s[i] *= 0.08838834764831845f;
}

void post128_scalar(float* h, int mode) {
    if (mode & 1)
        for (int i = 0; i < 128; ++i) {
            const float v = h[i];
            float r = 0.f;
            if (v > 0.f) r = 16.0f * std::tanh(v * (1.0f / 16.0f));
            h[i] = r * r;
        }
    if (mode & 2) fwht128(h);
}

}  // namespace ncx::cpux

namespace ncx {
using namespace ncx::cpux;

void repack_mxfp4_w2_colmajor(uint8_t* w2) {
    // Source: row-major [768, 4096] MXFP4 (1,572,864 B nibbles + 98,304 B E8M0 scales = 1,671,168 B).
    // Dest:   6 strips (128 rows) x 128 groups (32 cols) x (32 x 64B cols + 128B scales = 2,176 B) = 1,671,168 B.
    constexpr size_t TOTAL = 6u * 128u * 2176u;
    thread_local std::vector<uint8_t> tmp;
    if (tmp.size() < TOTAL) tmp.resize(TOTAL);
    const uint8_t* src_w = w2;
    const uint8_t* src_s = w2 + (size_t)768u * 2048u;
    uint8_t* dst = tmp.data();
    for (int rs = 0; rs < 6; ++rs) {
        const int r0 = rs * 128;
        uint8_t* strip_dst = dst + (size_t)rs * (128u * 2176u);
        for (int b = 0; b < 128; ++b) {
            uint8_t* grp = strip_dst + (size_t)b * 2176u;
            uint8_t* sc_dst = grp + 2048u;
            for (int r = 0; r < 128; ++r) sc_dst[r] = src_s[(size_t)(r0 + r) * 128u + (size_t)b];
            for (int k2 = 0; k2 < 16; ++k2) {
                uint8_t* col_even = grp + (size_t)(2 * k2) * 64u;
                uint8_t* col_odd = grp + (size_t)(2 * k2 + 1) * 64u;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t a0 = src_w[(size_t)(r0 + i) * 2048u + (size_t)(b * 16 + k2)];
                    const uint8_t a1 = src_w[(size_t)(r0 + 32 + i) * 2048u + (size_t)(b * 16 + k2)];
                    const uint8_t b0 = src_w[(size_t)(r0 + 64 + i) * 2048u + (size_t)(b * 16 + k2)];
                    const uint8_t b1 = src_w[(size_t)(r0 + 96 + i) * 2048u + (size_t)(b * 16 + k2)];
                    col_even[i] = (uint8_t)((a0 & 0x0Fu) | ((a1 & 0x0Fu) << 4));
                    col_odd[i] = (uint8_t)((a0 >> 4) | (a1 & 0xF0u));
                    col_even[32 + i] = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                    col_odd[32 + i] = (uint8_t)((b0 >> 4) | (b1 & 0xF0u));
                }
            }
        }
    }
    std::memcpy(w2, dst, TOTAL);
}

namespace {
constexpr int W1_ROWS = 4096, W1_COLS = 768, W2_ROWS = 768, W2_COLS = 4096;
constexpr int P1_BLK = 128;                // W1 rows per item (one FWHT block of h)
constexpr int P1_ITEMS = W1_ROWS / P1_BLK;  // 32
constexpr int P2_BLK = 16;                 // W2 rows per item
constexpr int P2_ITEMS = W2_ROWS / P2_BLK;  // 48

const uint8_t* w2_data(const NcxCpuExpertJob& job) {
    return job.w2_ptr ? job.w2_ptr : job.slab + job.w2off;
}

bool can_group(const NcxCpuExpertJob& a, const NcxCpuExpertJob& b) {
    // The unit shares both projections, W2 rotation, and immutable-W1 eligibility (#12461 + #11608).
    // W1 inputs are transformed per job.
    return a.slab == b.slab && a.c1 == b.c1 && a.c2 == b.c2 &&
           (a.flags & 2) == (b.flags & 2) &&
           (a.flags & NCX_CPUX_FLAG_IMMUTABLE_W1) == (b.flags & NCX_CPUX_FLAG_IMMUTABLE_W1) &&
           (a.flags & NCX_CPUX_FLAG_W2_COL) == (b.flags & NCX_CPUX_FLAG_W2_COL) &&
           w2_data(a) == w2_data(b);
}

bool cpu_has(const char* what) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    // MSVC and clang-cl: cpuid + xgetbv (no __builtin_cpu_supports runtime there)
    int r1[4], r7[4];
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    const bool osxsave = (r1[2] >> 27) & 1;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm = (xcr0 & 6) == 6, zmm = (xcr0 & 0xE6) == 0xE6;
    const bool avx2 = ymm && ((r7[1] >> 5) & 1) && ((r1[2] >> 12) & 1) && ((r1[2] >> 29) & 1);
    if (!std::strcmp(what, "avx1")) return ymm && ((r1[2] >> 28) & 1) && ((r1[2] >> 20) & 1) && ((r1[2] >> 9) & 1);
    if (!std::strcmp(what, "avx2")) return avx2;
    if (!std::strcmp(what, "avx512"))  // F, BW, VL, DQ + BMI2 (pext)
        return avx2 && zmm && ((r7[1] >> 16) & 1) && ((r7[1] >> 30) & 1) && ((r7[1] >> 31) & 1) && ((r7[1] >> 17) & 1) &&
               ((r7[1] >> 8) & 1);
    if (!std::strcmp(what, "avxvnni")) {
        if (!avx2) return false;
        int r0[4], r7_1[4]; __cpuid(r0, 0);
        if (r0[0] < 7 || r7[0] < 1) return false;
        __cpuidex(r7_1, 7, 1);
        return ((r7_1[0] >> 4) & 1) != 0;
    }
    if (!std::strcmp(what, "avx512vnni")) return cpu_has("avx512") && ((r7[2] >> 11) & 1) && ((r7[2] >> 1) & 1);
    return false;
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (!std::strcmp(what, "avx1"))
        return __builtin_cpu_supports("avx") && __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("ssse3");
    if (!std::strcmp(what, "avx2")) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avx512"))
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avxvnni")) {
        if (!cpu_has("avx2") || __get_cpuid_max(0, nullptr) < 7) return false;
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        if (eax < 1) return false;
        __cpuid_count(7, 1, eax, ebx, ecx, edx);
        return ((eax >> 4) & 1u) != 0;
    }
    if (!std::strcmp(what, "avx512vnni"))
        return cpu_has("avx512") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
    return false;
#else
    (void)what;
    return false;
#endif
}
}  // namespace

struct NcxCpuExpertPool::Impl {
    Tables T;
    RowsDotFn dot = rows_dot_scalar;
    const char* isa_name = "scalar";
    int nthreads = 1;
    int spin_us = 200;
    int items_per_thread = 4;  // row-split layout: target items per thread per phase (env NCX_CPU_ITEMS)
    std::vector<std::thread> workers;

    // unclaimed items of the open batch; CLOSED (negative) between batches (see work())
    static constexpr int64_t CLOSED = -((int64_t)1 << 40);
    alignas(64) std::atomic<int64_t> ctr{CLOSED};
    int total_items = 0;
    alignas(64) std::atomic<uint32_t> wake_gen{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<int> done{0};

    // batch (stable while its generation runs)
    const NcxCpuExpertJob* jobs = nullptr;
    int n = 0;
    std::vector<float> zh_buf;                     // [n][768] when a job has no zh
    std::vector<const float*> x1;                  // W1 input per job
    std::vector<float> a_buf;                      // [n][4096]
    std::unique_ptr<std::atomic<int>[]> p1_left;   // per job
    int p1_cap = 0;

    // int8 activation mode (S2_E8P / S3_K / MXFP4 kernels that take QAct)
    RowsDotQFn qdot = nullptr;
    bool use_q = false;
    bool allow_avxvnni = true;
    uint8_t s3perm[64] = {};     // S3_K activation order of the active int8 kernels
    struct QBuf {
        std::vector<int8_t> qn, qs, qm;
        std::vector<float> d, s;
        void resize(size_t n) { qn.resize(n); qs.resize(n); qm.resize(n); d.resize(n / 64); s.resize(n / 64); }
        QAct at(size_t off) const { return QAct{qn.data() + off, qs.data() + off, qm.data() + off, d.data() + off / 64, s.data() + off / 64}; }
        void quant(const float* x, int n, size_t off, const uint8_t* perm) {
            quant_act(x, n, perm, qn.data() + off, qs.data() + off, qm.data() + off, d.data() + off / 64, s.data() + off / 64);
        }
    };
    QBuf q1, q2;                 // q1: [n][768] W1 inputs, q2: [n][4096] W2 inputs
    std::vector<int> q1idx;      // job -> row of q1


    using RowsDotIqFn = void (*)(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out);
    using RowsDotIqMFn = void (*)(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs);
    using QuantQ8kFn = void (*)(const float* x, int nsb, Q8KBlk* out);
    using RowsDotIqQ8kFn = void (*)(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs);
    using RowsDotR4Fn = void (*)(uint8_t kind, const CpuR4Blk* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs);
    RowsDotIqFn iq_dot = nullptr;
    RowsDotIqMFn iq_dotm = nullptr;
    QuantQ8kFn iq_quant = nullptr;
    RowsDotIqQ8kFn iq_qdot = nullptr;
    RowsDotR4Fn iq_r4dot = nullptr;
    IqR4Cache iq_r4;
    bool has_iq = false;
    std::vector<Q8KBlk> iq_q1, iq_q2;            // hoisted Q8_K activations for GGUF IQ* batches
    std::vector<int> iq_q1idx;                   // job -> index in iq_q1 (-1 if computed lazily)
    std::vector<const CpuR4Blk*> u_w1_r4;        // [nu] cached W1 R4 pointer at submit() time (consistent across all b)
    std::vector<uint8_t> u_w1_kind;              // [nu] R4 kind
    std::unique_ptr<std::atomic<int>[]> iq_q2_ready;  // per unit (row-split mode): 1 once W2 Q8KBlk is ready
    // Units: jobs sharing the same expert weights and rotation are grouped, up to UMAX per unit, and run
    // through the multi-RHS kernels (weights decoded once). The int8 mode keeps one job per unit.
    static constexpr int UMAX = 8;
    RowsDotMFn dotm = rows_dot_m_scalar;
    W2ColFn w2col = w2_col_scalar;
    W2ColMFn w2colm = w2_col_m_scalar;
    Post128Fn post = post128_scalar;
    bool group = true;
    int nu = 0;
    std::vector<int> mem, ustart, ulen;          // job indices in unit order; per unit: start in mem, size
    std::vector<std::pair<const uint8_t*, int>> sortbuf;

    // item layout of the current batch: whole-unit items (many units) or row-split W1/W2 items (few units)
    struct P2Task { int u; int arg0; int arg1; uint8_t mode; };  // mode: 0=row_chunk(r0,nr), 1=col_strip(strip,0)
    bool whole = false, any_col = false;
    int m1 = 1, m2 = 1;          // FWHT blocks per W1 item, 16-row groups per W2 item
    int i1 = P1_ITEMS, i2 = P2_ITEMS;  // items per unit in phase 1 and 2
    std::vector<P2Task> p2_tasks;

    // W1 rows [b*128, (b+nb)*128) of unit u -> act -> FWHT -> a (and its int8 copy)
    void w1_blocks(int u, int b, int nb) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        // W1 inputs; a null x1 (whole-unit layout) means: H z is computed here, in the worker
        alignas(64) float zl[UMAX][W1_COLS];
        const float* xs[UMAX];
        for (int m = 0; m < M; ++m) {
            xs[m] = x1[(size_t)mj[m]];
            if (!xs[m]) {
                std::memcpy(zl[m], jobs[mj[m]].z, sizeof(float) * W1_COLS);
                for (int c = 0; c < W1_COLS; c += 128) post(zl[m] + c, 2);
                xs[m] = zl[m];
            }
        }
        const int pmode = 1 | ((j0.flags & 2) ? 2 : 0);
        const bool iq_hoist = (iq_qdot != nullptr && iq_quant != nullptr && j0.c1 >= DC_IQ1_S && j0.c1 <= DC_Q8_0);
        alignas(64) Q8KBlk q1_loc[UMAX][W1_COLS / 256];
        const Q8KBlk* q1p[UMAX];
        if (iq_hoist) {
            for (int m = 0; m < M; ++m) {
                const int qi = (!iq_q1idx.empty()) ? iq_q1idx[(size_t)mj[m]] : -1;
                if (qi >= 0) {
                    q1p[m] = iq_q1.data() + (size_t)qi * (W1_COLS / 256);
                } else {
                    iq_quant(xs[m], W1_COLS / 256, q1_loc[m]);
                    q1p[m] = q1_loc[m];
                }
            }
        }
        const CpuR4Blk* r4_blks = (iq_hoist && iq_r4dot != nullptr && !u_w1_r4.empty()) ? u_w1_r4[(size_t)u] : nullptr;
        uint8_t r4_kind = r4_blks ? u_w1_kind[(size_t)u] : 0;
        if (!r4_blks && iq_hoist && iq_r4dot != nullptr && iq_r4.enable_w1 && (j0.flags & NCX_CPUX_FLAG_IMMUTABLE_W1) && b == 0) {
            uint8_t ktmp = 0;
            const CpuR4Blk* built = iq_r4.get_or_build_w1(j0.c1, j0.slab, W1_ROWS, W1_COLS / 256, ktmp);
            if (whole && built) { r4_blks = built; r4_kind = ktmp; }
        }
        for (int bb = b; bb < b + nb; ++bb) {
            alignas(64) float h[UMAX][P1_BLK];
            if (iq_hoist) {
                float* outs[UMAX];
                for (int m = 0; m < M; ++m) outs[m] = h[m];
                if (r4_blks) {
                    iq_r4dot(r4_kind, r4_blks, W1_COLS / 256, bb * P1_BLK, P1_BLK, q1p, M, outs);
                } else {
                    iq_qdot(j0.c1, j0.slab, W1_COLS / 256, bb * P1_BLK, P1_BLK, q1p, M, outs);
                }
            } else if (M == 1) {
                const int j = mj[0];
                if (iq_dot && j0.c1 >= DC_IQ1_S && j0.c1 <= DC_Q8_0) iq_dot(j0.c1, j0.slab, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], h[0]);
                else if (use_q && !is_gguf_iq_code(j0.c1)) qdot(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], q1.at((size_t)q1idx[(size_t)j] * W1_COLS), h[0]);
                else dot(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], h[0]);
            } else {
                float* outs[UMAX];
                for (int m = 0; m < M; ++m) outs[m] = h[m];
                if (iq_dotm && j0.c1 >= DC_IQ1_S && j0.c1 <= DC_Q8_0) iq_dotm(j0.c1, j0.slab, W1_COLS, bb * P1_BLK, P1_BLK, xs, M, outs);
                else dotm(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs, M, outs);
            }
            for (int m = 0; m < M; ++m) {
                float* hm = h[m];
                post(hm, pmode);
                const size_t off = (size_t)mj[m] * W1_ROWS + (size_t)bb * P1_BLK;
                std::memcpy(a_buf.data() + off, hm, sizeof(float) * P1_BLK);
                if (use_q) q2.quant(hm, P1_BLK, off, s3perm);
            }
        }
    }
    void w2_col_strip(int u, int strip) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        const uint8_t* w2p = j0.w2_ptr ? j0.w2_ptr : (j0.slab + j0.w2off);
        const int r0 = strip * 128;
        if (M == 1) {
            const int j = mj[0];
            w2col(T, w2p, strip, 0, 128, a_buf.data() + (size_t)j * W1_ROWS, jobs[j].y + r0);
            return;
        }
        const float* xs[UMAX];
        float* outs[UMAX];
        for (int m = 0; m < M; ++m) {
            const int j = mj[m];
            xs[m] = a_buf.data() + (size_t)j * W1_ROWS;
            outs[m] = jobs[j].y + r0;
        }
        w2colm(T, w2p, strip, 0, 128, xs, M, outs);
    }

    void quant_iq_w2_unit(int u) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        for (int m = 0; m < M; ++m) {
            const int j = mj[m];
            iq_quant(a_buf.data() + (size_t)j * W1_ROWS, W2_COLS / 256, iq_q2.data() + (size_t)j * (W2_COLS / 256));
        }
    }
    void w2_rows(int u, int r0, int nr) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        if (!use_q && j0.c2 == DC_MX && (j0.flags & NCX_CPUX_FLAG_W2_COL)) {
            for (int s = r0 / 128; s < (r0 + nr) / 128; ++s) w2_col_strip(u, s);
            return;
        }
        const uint8_t* w2_base = w2_data(j0);
        if (has_iq && iq_qdot != nullptr && j0.c2 >= DC_IQ1_S && j0.c2 <= DC_Q8_0) {
            const Q8KBlk* q2p[UMAX];
            float* outs[UMAX];
            for (int m = 0; m < M; ++m) {
                q2p[m] = iq_q2.data() + (size_t)mj[m] * (W2_COLS / 256);
                outs[m] = jobs[mj[m]].y + r0;
            }
            iq_qdot(j0.c2, w2_base, W2_COLS / 256, r0, nr, q2p, M, outs);
            return;
        }
        if (M == 1) {
            const int j = mj[0];
            if (iq_dot && j0.c2 >= DC_IQ1_S && j0.c2 <= DC_Q8_0)
                iq_dot(j0.c2, w2_base, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS, j0.y + r0);
            else if (use_q && !is_gguf_iq_code(j0.c2))
                qdot(T, j0.c2, w2_base, W2_ROWS, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS,
                     q2.at((size_t)j * W1_ROWS), j0.y + r0);
            else
                dot(T, j0.c2, w2_base, W2_ROWS, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS, j0.y + r0);
            return;
        }
        const float* xs[UMAX];
        float* outs[UMAX];
        for (int m = 0; m < M; ++m) { xs[m] = a_buf.data() + (size_t)mj[m] * W1_ROWS; outs[m] = jobs[mj[m]].y + r0; }
        if (iq_dotm && j0.c2 >= DC_IQ1_S && j0.c2 <= DC_Q8_0) iq_dotm(j0.c2, w2_base, W2_COLS, r0, nr, xs, M, outs);
        else dotm(T, j0.c2, w2_base, W2_ROWS, W2_COLS, r0, nr, xs, M, outs);
    }

    void do_item(int it) {
        if (whole) {
            w1_blocks(it, 0, P1_ITEMS);
            if (has_iq && iq_quant != nullptr) {
                const NcxCpuExpertJob& j0 = jobs[mem[(size_t)ustart[(size_t)it]]];
                if (j0.c2 >= DC_IQ1_S && j0.c2 <= DC_Q8_0) quant_iq_w2_unit(it);
            }
            w2_rows(it, 0, W2_ROWS);
            return;
        }
        const int n1 = nu * i1;
        if (it < n1) {
            const int u = it / i1, b = it % i1;
            w1_blocks(u, b * m1, m1);
            if (p1_left[u].fetch_sub(1, std::memory_order_acq_rel) == 1 && has_iq && iq_quant != nullptr) {
                const NcxCpuExpertJob& j0 = jobs[mem[(size_t)ustart[(size_t)u]]];
                if (j0.c2 >= DC_IQ1_S && j0.c2 <= DC_Q8_0) quant_iq_w2_unit(u);
                iq_q2_ready[u].store(1, std::memory_order_release);
            }
        } else {
            const int k = it - n1;
            const P2Task* task = any_col ? &p2_tasks[(size_t)k] : nullptr;
            const int u = task ? task->u : k / i2;
            if (has_iq && iq_quant != nullptr) {
                for (unsigned w = 0; iq_q2_ready[u].load(std::memory_order_acquire) == 0;) wait_backoff(w);
            } else {
                for (unsigned w = 0; p1_left[u].load(std::memory_order_acquire) != 0;) wait_backoff(w);
            }
            if (!task) w2_rows(u, (k % i2) * P2_BLK * m2, P2_BLK * m2);
            else if (task->mode == 1) w2_col_strip(u, task->arg0);
            else w2_rows(u, task->arg0, task->arg1);
        }
    }

    // Claim and run items until none are left. The counter holds the number of unclaimed items of the open batch; it
    // is set (release) only after the batch fields are written and is CLOSED (negative) between batches. A worker
    // reads the batch fields only while it holds a claimed, unfinished item, so the caller cannot be rewriting them.
    void work() {
        for (;;) {
            const int64_t v = ctr.fetch_sub(1, std::memory_order_acq_rel);
            if (v <= 0) return;
            do_item(total_items - (int)v);  // claim order = item order (phase-1 items first)
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void worker_main() {
        uint32_t seen = wake_gen.load(std::memory_order_acquire);
        for (;;) {
            // spin, then sleep on wake_gen
            auto t0 = std::chrono::steady_clock::now();
            uint32_t g = seen;
            for (int it = 0;; ++it) {
                if (stop.load(std::memory_order_acquire)) return;
                g = wake_gen.load(std::memory_order_acquire);
                if (g != seen) break;
                if ((it & 63) == 63 &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) {
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    if (wake_gen.load(std::memory_order_seq_cst) == seen && !stop.load(std::memory_order_seq_cst))
                        wake_gen.wait(seen, std::memory_order_seq_cst);
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    t0 = std::chrono::steady_clock::now();
                    it = 0;
                }
                NCX_CPU_PAUSE();
            }
            seen = g;
            work();
        }
    }

    bool pending = false;  // a submitted batch not yet waited for
    void finish() {
        work();
        for (unsigned w = 0; done.load(std::memory_order_acquire) != total_items;) wait_backoff(w);
        ctr.store(CLOSED, std::memory_order_relaxed);
        pending = false;
    }
};

NcxCpuExpertPool::NcxCpuExpertPool(int threads, const uint8_t* e8p) : p_(new Impl) {
    Impl& I = *p_;
    I.T.build(e8p);
    I.nthreads = std::max(1, threads);
    if (const char* s = std::getenv("NCX_CPU_SPIN_US")) I.spin_us = std::max(0, std::atoi(s));
    if (const char* s = std::getenv("NCX_CPU_ITEMS")) I.items_per_thread = std::max(1, std::atoi(s));
    const char* force = std::getenv("NCX_CPU_ISA");
    if (!(force && force_isa(force))) {
        if (!force_isa("avx512") && !force_isa("avxvnni") && !force_isa("avx2") && !force_isa("avx1")) force_isa("scalar");
    }
    if (const char* s = std::getenv("NCX_CPU_INT8")) set_int8(std::atoi(s) != 0);
    if (const char* s = std::getenv("NCX_CPU_GROUP")) I.group = std::atoi(s) != 0;
#if defined(NCX_CPUX_HAVE_X86)
    {
        size_t total_ram_gib = 0;
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) total_ram_gib = static_cast<size_t>(ms.ullTotalPhys >> 30);
#else
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long psz = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && psz > 0) total_ram_gib = (static_cast<size_t>(pages) * static_cast<size_t>(psz)) >> 30;
#endif
        int w1_on = (total_ram_gib >= 64) ? 1 : 0;
        if (const char* s = std::getenv("NCX_IQ_W1_R4")) w1_on = std::atoi(s);
        if (w1_on != 0) {
            const bool sync_m = std::getenv("NCX_IQ_W1_R4_SYNC") && std::atoi(std::getenv("NCX_IQ_W1_R4_SYNC")) != 0;
            const int n_bld = std::getenv("NCX_IQ_BUILDERS") ? std::max(0, std::atoi(std::getenv("NCX_IQ_BUILDERS"))) : 1;
            size_t cap_gib = total_ram_gib >= 96 ? 24 : (total_ram_gib >= 64 ? 12 : 4);
            if (const char* s = std::getenv("NCX_IQ_CACHE_GIB")) cap_gib = static_cast<size_t>(std::max(0, std::atoi(s)));
            I.iq_r4.init(true, cap_gib << 30, sync_m, n_bld);
        }
    }
#endif
    for (int i = 1; i < I.nthreads; ++i) I.workers.emplace_back([&I] { I.worker_main(); });
}

NcxCpuExpertPool::~NcxCpuExpertPool() {
    Impl& I = *p_;
    if (I.pending) I.finish();
    if (I.iq_r4.w1_builds.load() > 0 && (std::getenv("NCX_IQ_W1_R4_STATS") || I.iq_r4.w1_hits.load() > 0)) {
        std::fprintf(stderr, "[ncx-iq-r4] W1_R4 builds=%llu hits=%llu cache=%.2f GiB\n",
                     (unsigned long long)I.iq_r4.w1_builds.load(), (unsigned long long)I.iq_r4.w1_hits.load(),
                     I.iq_r4.used_bytes.load() / 1073741824.0);
    }
    I.stop.store(true, std::memory_order_seq_cst);
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    I.wake_gen.notify_all();
    for (auto& t : I.workers) t.join();
}

int NcxCpuExpertPool::threads() const { return p_->nthreads; }
const char* NcxCpuExpertPool::isa() const { return p_->isa_name; }

bool NcxCpuExpertPool::force_isa(const char* name) {
    Impl& I = *p_;
    if (!std::strcmp(name, "scalar")) {
        I.dot = rows_dot_scalar; I.dotm = rows_dot_m_scalar; I.iq_dot = nullptr; I.iq_dotm = nullptr; I.iq_quant = nullptr; I.iq_qdot = nullptr; I.iq_r4dot = nullptr; I.post = post128_scalar; I.isa_name = "scalar";
    }
#if defined(NCX_CPUX_HAVE_X86)
    else if (!std::strcmp(name, "avx2") && cpu_has("avx2")) {
        I.dot = rows_dot_avx2; I.dotm = rows_dot_m_avx2; I.iq_dot = rows_dot_iq_avx2; I.iq_dotm = rows_dot_iq_m_avx2; I.iq_quant = quantize_q8k_avx2_buf; I.iq_qdot = rows_dot_iq_q8k_avx2; I.iq_r4dot = rows_dot_r4_q8k_avx2; I.post = post128_avx2; I.isa_name = "avx2"; I.allow_avxvnni = false;
    }
#if defined(NCX_CPUX_HAVE_AVXVNNI)
    else if (!std::strcmp(name, "avxvnni") && cpu_has("avxvnni")) {
        I.dot = rows_dot_avx2; I.dotm = rows_dot_m_avx2; I.iq_dot = rows_dot_iq_avxvnni; I.iq_dotm = rows_dot_iq_m_avxvnni; I.iq_quant = quantize_q8k_avx2_buf; I.iq_qdot = rows_dot_iq_q8k_avxvnni; I.iq_r4dot = rows_dot_r4_q8k_avxvnni; I.post = post128_avx2; I.isa_name = "avxvnni"; I.allow_avxvnni = true;
    }
#endif
    else if (!std::strcmp(name, "avx512") && cpu_has("avx512")) {
        I.dot = rows_dot_avx512; I.dotm = rows_dot_m_avx512; I.iq_dot = rows_dot_iq_avx512; I.iq_dotm = rows_dot_iq_m_avx512; I.iq_quant = nullptr; I.iq_qdot = nullptr; I.iq_r4dot = nullptr; I.post = post128_avx512; I.isa_name = "avx512";
    } else if ((!std::strcmp(name, "avx1") || !std::strcmp(name, "avx")) && cpu_has("avx1")) {
        I.dot = rows_dot_avx1; I.dotm = rows_dot_m_avx1; I.iq_dot = nullptr; I.iq_dotm = nullptr; I.iq_quant = nullptr; I.iq_qdot = nullptr; I.iq_r4dot = nullptr; I.post = post128_avx1; I.isa_name = "avx1";
    }
#endif
    else return false;
#if defined(NCX_CPUX_HAVE_X86)
    const bool simd_col = I.dot == rows_dot_avx2 || I.dot == rows_dot_avx512;
    I.w2col = simd_col ? w2_col_avx2 : w2_col_scalar;
    I.w2colm = simd_col ? w2_col_m_avx2 : w2_col_m_scalar;
#endif
    // The quantizer's permutation and dot kernel belong to the previous ISA.
    set_int8(false);
    return true;
}

bool NcxCpuExpertPool::set_int8(bool on) {
    Impl& I = *p_;
    I.use_q = false;
    I.qdot = nullptr;
#if defined(NCX_CPUX_HAVE_X86)
    if (on && I.dot == rows_dot_avx512 && cpu_has("avx512vnni")) {
        I.qdot = rows_dot_q_avx512vnni;
        for (int p = 0; p < 64; ++p) I.s3perm[p] = (uint8_t)s3_perm_elem(p);
        I.use_q = true;
    } else if (on && I.dot == rows_dot_avx2) {
#if defined(NCX_CPUX_HAVE_AVXVNNI)
        if (I.allow_avxvnni && cpu_has("avxvnni")) {
            I.qdot = rows_dot_q_avxvnni;
        } else
#endif
        {
            I.qdot = rows_dot_q_avx2;
        }
        for (int p = 0; p < 64; ++p) I.s3perm[p] = (uint8_t)s3_perm_elem_avx2(p);
        I.use_q = true;
    }
#endif
    (void)on;
    return I.use_q;
}
bool NcxCpuExpertPool::int8() const { return p_->use_q; }
void NcxCpuExpertPool::set_grouping(bool on) { p_->group = on; }
void NcxCpuExpertPool::set_w1_r4(bool on, bool sync_build) {
    Impl& I = *p_;
    if (I.pending) I.finish();
#if defined(NCX_CPUX_HAVE_X86)
    if (!on) {
        I.iq_r4.clear();
        I.iq_r4.enable_w1 = false;
    } else {
        const size_t cap = I.iq_r4.budget_bytes ? I.iq_r4.budget_bytes : (size_t{4} << 30);
        I.iq_r4.init(true, cap, sync_build, sync_build ? 0 : 1);
    }
#else
    (void)on; (void)sync_build;
#endif
}

void NcxCpuExpertPool::submit(const NcxCpuExpertJob* jobs, int n) {
    Impl& I = *p_;
    if (I.pending) I.finish();
    if (n <= 0) return;
    if (n > (1 << 20)) {  // keep item indices small; run the head synchronously
        run(jobs, 1 << 20);
        submit(jobs + (1 << 20), n - (1 << 20));
        return;
    }
    // Keep job order within a slab and split incompatible jobs into separate units.
    I.mem.clear();
    I.ustart.clear();
    I.ulen.clear();
    if (I.group && !I.use_q && n > 1) {
        I.sortbuf.resize((size_t)n);
        for (int j = 0; j < n; ++j) I.sortbuf[(size_t)j] = {jobs[j].slab, j};
        std::sort(I.sortbuf.begin(), I.sortbuf.end());
        for (int j = 0; j < n; ++j) {
            const int idx = I.sortbuf[(size_t)j].second;
            const bool same = j > 0 && I.ulen.back() < Impl::UMAX && can_group(jobs[I.mem.back()], jobs[idx]);
            if (!same) { I.ustart.push_back(j); I.ulen.push_back(0); }
            I.mem.push_back(idx);
            ++I.ulen.back();
        }
    } else {
        for (int j = 0; j < n; ++j) { I.mem.push_back(j); I.ustart.push_back(j); I.ulen.push_back(1); }
    }
    const int nu = (int)I.ulen.size();
    I.nu = nu;
    // Item layout. Many units: one item = one whole unit (long sequential slab streams, no phase wait). Few units:
    // row-split items, sized for ~4 items per thread in each phase.
    const int nt = I.nthreads;
    I.whole = (nt == 1) || (nu >= 2 * nt);
    I.any_col = false;
    I.m1 = 1;
    I.m2 = 1;
    if (!I.whole) {
        const int want = I.items_per_thread * nt;
        while (I.m1 < 8 && nu * (P1_ITEMS / (I.m1 * 2)) >= want) I.m1 *= 2;
        for (int c : {2, 3, 4, 6, 8, 12})
            if (nu * (P2_ITEMS / c) >= want) I.m2 = c;
        if (!I.use_q) {
            for (int u = 0; u < nu; ++u) {
                const NcxCpuExpertJob& j0 = jobs[I.mem[(size_t)I.ustart[(size_t)u]]];
                if (j0.c2 == DC_MX && (j0.flags & NCX_CPUX_FLAG_W2_COL)) { I.any_col = true; break; }
            }
        }
        if (I.any_col) {
            I.p2_tasks.clear();
            const int i2_row = P2_ITEMS / I.m2;
            for (int u = 0; u < nu; ++u) {
                const NcxCpuExpertJob& j0 = jobs[I.mem[(size_t)I.ustart[(size_t)u]]];
                if (j0.c2 == DC_MX && (j0.flags & NCX_CPUX_FLAG_W2_COL)) {
                    for (int s = 0; s < 6; ++s) I.p2_tasks.push_back({u, s, 0, 1});
                } else {
                    for (int b = 0; b < i2_row; ++b) I.p2_tasks.push_back({u, b * P2_BLK * I.m2, P2_BLK * I.m2, 0});
                }
            }
        }
    }
    I.i1 = P1_ITEMS / I.m1;
    I.i2 = P2_ITEMS / I.m2;
    const int total = I.whole ? nu : (I.any_col ? (nu * I.i1 + (int)I.p2_tasks.size()) : nu * (I.i1 + I.i2));
    I.jobs = jobs;
    I.n = n;
    I.x1.resize((size_t)n);
    I.a_buf.resize((size_t)n * W1_ROWS);
    if (I.p1_cap < nu) {
        I.p1_left.reset(new std::atomic<int>[(size_t)nu]);
        I.iq_q2_ready.reset(new std::atomic<int>[(size_t)nu]);
        I.p1_cap = nu;
    }
    for (int u = 0; u < nu; ++u) {
        I.p1_left[u].store(I.i1, std::memory_order_relaxed);
        I.iq_q2_ready[u].store(0, std::memory_order_relaxed);
    }
    I.has_iq = false;
    if (I.iq_quant != nullptr && I.iq_qdot != nullptr) {
        for (int j = 0; j < n; ++j)
            if ((jobs[j].c1 >= DC_IQ1_S && jobs[j].c1 <= DC_Q8_0) || (jobs[j].c2 >= DC_IQ1_S && jobs[j].c2 <= DC_Q8_0)) {
                I.has_iq = true;
                break;
            }
    }
    size_t need_zh = 0;
    for (int j = 0; j < n; ++j) if ((jobs[j].flags & 1) && !jobs[j].zh) ++need_zh;
    I.zh_buf.resize(need_zh * W1_COLS);
    size_t zi = 0;
    // whole-unit layout: H z is computed by the worker that runs the unit (keeps this serial setup short)
    const bool lazy_zh = I.whole && !I.use_q;
    for (int j = 0; j < n; ++j) {
        const NcxCpuExpertJob& jb = jobs[j];
        if (!(jb.flags & 1)) { I.x1[(size_t)j] = jb.z; continue; }
        if (jb.zh) { I.x1[(size_t)j] = jb.zh; continue; }
        if (lazy_zh) { I.x1[(size_t)j] = nullptr; continue; }
        // jobs sharing the same z (same token, adjacent in the list) share one transform
        const float* found = nullptr;
        for (int k = std::max(0, j - 16); k < j; ++k)
            if (jobs[k].z == jb.z && (jobs[k].flags & 1)) { found = I.x1[(size_t)k]; break; }
        if (found) { I.x1[(size_t)j] = found; continue; }
        float* d = I.zh_buf.data() + zi * W1_COLS;
        ++zi;
        std::memcpy(d, jb.z, W1_COLS * sizeof(float));
        for (int b = 0; b < W1_COLS; b += 128) I.post(d + b, 2);
        I.x1[(size_t)j] = d;
    }
    if (I.has_iq) {
        I.iq_q2.resize((size_t)n * (W2_COLS / 256));
        I.iq_q1idx.assign((size_t)n, -1);
        I.u_w1_r4.assign((size_t)nu, nullptr);
        I.u_w1_kind.assign((size_t)nu, 0);
        if (I.iq_r4dot != nullptr && I.iq_r4.enable_w1) {
            for (int u = 0; u < nu; ++u) {
                const NcxCpuExpertJob& j0 = jobs[I.mem[(size_t)I.ustart[(size_t)u]]];
                if (!(j0.flags & NCX_CPUX_FLAG_IMMUTABLE_W1)) continue;
                uint8_t k = 0;
                I.u_w1_r4[(size_t)u] = I.iq_r4.find_w1(j0.slab, j0.c1, k);
                I.u_w1_kind[(size_t)u] = k;
            }
        }
        if (!I.whole) {
            // Row-split decode mode: pre-quantize each distinct W1 input once (shared across all P1_ITEMS)
            I.iq_q1.resize((size_t)n * (W1_COLS / 256));
            int nq = 0;
            for (int j = 0; j < n; ++j) {
                if (!I.x1[(size_t)j]) continue;
                int found = -1;
                for (int k = std::max(0, j - 16); k < j; ++k)
                    if (I.x1[(size_t)k] == I.x1[(size_t)j] && I.iq_q1idx[(size_t)k] >= 0) { found = I.iq_q1idx[(size_t)k]; break; }
                if (found < 0) {
                    found = nq++;
                    I.iq_quant(I.x1[(size_t)j], W1_COLS / 256, I.iq_q1.data() + (size_t)found * (W1_COLS / 256));
                }
                I.iq_q1idx[(size_t)j] = found;
            }
        }
    } else {
        I.iq_q1idx.clear();
    }
    if (I.use_q) {
        // quantise each distinct W1 input once
        I.q1idx.resize((size_t)n);
        I.q1.resize((size_t)n * W1_COLS);
        I.q2.resize((size_t)n * W1_ROWS);
        int nq = 0;
        for (int j = 0; j < n; ++j) {
            int found = -1;
            for (int k = std::max(0, j - 16); k < j; ++k)
                if (I.x1[(size_t)k] == I.x1[(size_t)j]) { found = I.q1idx[(size_t)k]; break; }
            if (found < 0) {
                found = nq++;
                const size_t off = (size_t)found * W1_COLS;
                I.q1.quant(I.x1[(size_t)j], W1_COLS, off, I.s3perm);
            }
            I.q1idx[(size_t)j] = found;
        }
    }
    I.done.store(0, std::memory_order_relaxed);
    I.total_items = total;
    I.pending = true;
    I.ctr.store(total, std::memory_order_release);  // open
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    if (I.sleepers.load(std::memory_order_seq_cst) > 0) I.wake_gen.notify_all();
}

void NcxCpuExpertPool::wait() {
    if (p_->pending) p_->finish();
}

void NcxCpuExpertPool::run(const NcxCpuExpertJob* jobs, int n) {
    submit(jobs, n);
    wait();
}

}  // namespace ncx

#if defined(NCX_CPUX_HAVE_X86)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx,sse4.2,ssse3")
#elif defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx,sse4.2,ssse3"))), apply_to = function)
#endif
#include "ncx_cpu_expert_avx1.inc"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma clang attribute pop
#endif
#endif
