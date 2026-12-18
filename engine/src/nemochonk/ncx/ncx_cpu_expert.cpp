// ncx_cpu_expert.cpp - thread pool, decode tables, scalar kernels and runtime ISA dispatch for the CPU expert path.
// See ncx_cpu_expert.hpp. The SIMD row kernels live in ncx_cpu_expert_avx2.cpp / ncx_cpu_expert_avx512.cpp, which
// are the only TUs compiled with AVX flags (selected at runtime).
#include "ncx_cpu_expert.hpp"

#include "ncx_cpu_expert_impl.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NCX_CPU_PAUSE() _mm_pause()
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define NCX_CPU_PAUSE() std::this_thread::yield()
#endif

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
        mx_one[i] = std::ldexp(1.0f, i - 127);
        mx_half[i] = std::ldexp(1.0f, i - 128);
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

}  // namespace ncx::cpux

namespace ncx {
using namespace ncx::cpux;

namespace {
constexpr int W1_ROWS = 4096, W1_COLS = 768, W2_ROWS = 768, W2_COLS = 4096;
constexpr int P1_BLK = 128;                // W1 rows per item (one FWHT block of h)
constexpr int P1_ITEMS = W1_ROWS / P1_BLK;  // 32
constexpr int P2_BLK = 16;                 // W2 rows per item
constexpr int P2_ITEMS = W2_ROWS / P2_BLK;  // 48
constexpr float CLAMP = 16.0f;

bool cpu_has(const char* what) {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__)
    __builtin_cpu_init();
    if (!std::strcmp(what, "avx2")) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avx512"))
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    return false;
#elif defined(_M_X64)
    int r1[4], r7[4];
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    const bool osxsave = (r1[2] >> 27) & 1;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm = (xcr0 & 6) == 6, zmm = (xcr0 & 0xE6) == 0xE6;
    const bool avx2 = ymm && ((r7[1] >> 5) & 1) && ((r1[2] >> 12) & 1) && ((r1[2] >> 29) & 1);
    if (!std::strcmp(what, "avx2")) return avx2;
    if (!std::strcmp(what, "avx512"))
        return avx2 && zmm && ((r7[1] >> 16) & 1) && ((r7[1] >> 30) & 1) && ((r7[1] >> 31) & 1) && ((r7[1] >> 17) & 1);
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
    std::vector<std::thread> workers;

    // ticket = gen (24 bit) | total items (20 bit) | next item (20 bit); claimed with CAS so a late worker of an
    // older generation can never take an item of a newer one
    std::atomic<uint64_t> ticket{0};
    std::atomic<uint32_t> wake_gen{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    std::atomic<int> done{0};
    uint32_t gen = 0;

    // batch (stable while its generation runs)
    const NcxCpuExpertJob* jobs = nullptr;
    int n = 0;
    std::vector<float> zh_buf;                     // [n][768] when a job has no zh
    std::vector<const float*> x1;                  // W1 input per job
    std::vector<float> a_buf;                      // [n][4096]
    std::unique_ptr<std::atomic<int>[]> p1_left;   // per job
    int p1_cap = 0;

    static constexpr uint64_t MASK20 = 0xFFFFFull;

    void do_item(int it) {
        const int n1 = n * P1_ITEMS;
        if (it < n1) {
            const int j = it / P1_ITEMS, b = it % P1_ITEMS;
            const NcxCpuExpertJob& jb = jobs[j];
            alignas(64) float h[P1_BLK];
            dot(T, jb.c1, jb.slab, W1_ROWS, W1_COLS, b * P1_BLK, P1_BLK, x1[(size_t)j], h);
            for (int i = 0; i < P1_BLK; ++i) {
                const float v = h[i];
                float r = 0.f;
                if (v > 0.f) r = CLAMP * std::tanh(v * (1.0f / CLAMP));
                h[i] = r * r;
            }
            if (jb.flags & 2) fwht128(h);
            std::memcpy(a_buf.data() + (size_t)j * W1_ROWS + (size_t)b * P1_BLK, h, sizeof(h));
            p1_left[j].fetch_sub(1, std::memory_order_release);
        } else {
            const int i2 = it - n1;
            const int j = i2 / P2_ITEMS, b = i2 % P2_ITEMS;
            while (p1_left[j].load(std::memory_order_acquire) != 0) NCX_CPU_PAUSE();
            const NcxCpuExpertJob& jb = jobs[j];
            dot(T, jb.c2, jb.slab + jb.w2off, W2_ROWS, W2_COLS, b * P2_BLK, P2_BLK, a_buf.data() + (size_t)j * W1_ROWS,
                jb.y + (size_t)b * P2_BLK);
        }
    }

    // claim and run items of generation g until none are left
    void work(uint32_t g) {
        uint64_t t = ticket.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t)(t >> 40) != g) return;
            const uint64_t tot = (t >> 20) & MASK20, nx = t & MASK20;
            if (nx >= tot) return;
            if (ticket.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                do_item((int)nx);
                done.fetch_add(1, std::memory_order_acq_rel);
                t = ticket.load(std::memory_order_acquire);
            }
        }
    }

    void worker_main() {
        uint32_t seen = (uint32_t)(ticket.load(std::memory_order_acquire) >> 40);
        for (;;) {
            // spin, then sleep on wake_gen
            auto t0 = std::chrono::steady_clock::now();
            uint32_t g = seen;
            for (int it = 0;; ++it) {
                if (stop.load(std::memory_order_acquire)) return;
                g = (uint32_t)(ticket.load(std::memory_order_acquire) >> 40);
                if (g != seen) break;
                if ((it & 63) == 63 &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) {
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    const uint32_t wg = wake_gen.load(std::memory_order_seq_cst);
                    g = (uint32_t)(ticket.load(std::memory_order_seq_cst) >> 40);
                    if (g == seen && !stop.load(std::memory_order_seq_cst)) wake_gen.wait(wg, std::memory_order_seq_cst);
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    t0 = std::chrono::steady_clock::now();
                    it = 0;
                }
                NCX_CPU_PAUSE();
            }
            seen = g;
            work(g);
        }
    }
};

NcxCpuExpertPool::NcxCpuExpertPool(int threads, const uint8_t* e8p) : p_(new Impl) {
    Impl& I = *p_;
    I.T.build(e8p);
    I.nthreads = std::max(1, threads);
    if (const char* s = std::getenv("NCX_CPU_SPIN_US")) I.spin_us = std::max(0, std::atoi(s));
    const char* force = std::getenv("NCX_CPU_ISA");
    if (!(force && force_isa(force))) {
        if (!force_isa("avx512") && !force_isa("avx2")) force_isa("scalar");
    }
    for (int i = 1; i < I.nthreads; ++i) I.workers.emplace_back([&I] { I.worker_main(); });
}

NcxCpuExpertPool::~NcxCpuExpertPool() {
    Impl& I = *p_;
    I.stop.store(true, std::memory_order_seq_cst);
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    I.wake_gen.notify_all();
    for (auto& t : I.workers) t.join();
}

int NcxCpuExpertPool::threads() const { return p_->nthreads; }
const char* NcxCpuExpertPool::isa() const { return p_->isa_name; }

bool NcxCpuExpertPool::force_isa(const char* name) {
    Impl& I = *p_;
    if (!std::strcmp(name, "scalar")) { I.dot = rows_dot_scalar; I.isa_name = "scalar"; return true; }
#if defined(NCX_CPUX_HAVE_X86)
    if (!std::strcmp(name, "avx2") && cpu_has("avx2")) { I.dot = rows_dot_avx2; I.isa_name = "avx2"; return true; }
    if (!std::strcmp(name, "avx512") && cpu_has("avx512")) { I.dot = rows_dot_avx512; I.isa_name = "avx512"; return true; }
#endif
    return false;
}

void NcxCpuExpertPool::run(const NcxCpuExpertJob* jobs, int n) {
    if (n <= 0) return;
    Impl& I = *p_;
    const int total = n * (P1_ITEMS + P2_ITEMS);
    if (total > (int)Impl::MASK20) {  // split huge batches
        const int per = (int)(Impl::MASK20 / (P1_ITEMS + P2_ITEMS));
        for (int o = 0; o < n; o += per) run(jobs + o, std::min(per, n - o));
        return;
    }
    I.jobs = jobs;
    I.n = n;
    I.x1.resize((size_t)n);
    I.a_buf.resize((size_t)n * W1_ROWS);
    if (I.p1_cap < n) {
        I.p1_left.reset(new std::atomic<int>[(size_t)n]);
        I.p1_cap = n;
    }
    size_t need_zh = 0;
    for (int j = 0; j < n; ++j) if ((jobs[j].flags & 1) && !jobs[j].zh) ++need_zh;
    I.zh_buf.resize(need_zh * W1_COLS);
    size_t zi = 0;
    for (int j = 0; j < n; ++j) {
        const NcxCpuExpertJob& jb = jobs[j];
        I.p1_left[j].store(P1_ITEMS, std::memory_order_relaxed);
        if (!(jb.flags & 1)) { I.x1[(size_t)j] = jb.z; continue; }
        if (jb.zh) { I.x1[(size_t)j] = jb.zh; continue; }
        // jobs sharing the same z (same token, adjacent in the list) share one transform
        const float* found = nullptr;
        for (int k = std::max(0, j - 16); k < j; ++k)
            if (jobs[k].z == jb.z && (jobs[k].flags & 1)) { found = I.x1[(size_t)k]; break; }
        if (found) { I.x1[(size_t)j] = found; continue; }
        float* d = I.zh_buf.data() + zi * W1_COLS;
        ++zi;
        std::memcpy(d, jb.z, W1_COLS * sizeof(float));
        for (int b = 0; b < W1_COLS; b += 128) fwht128(d + b);
        I.x1[(size_t)j] = d;
    }
    I.done.store(0, std::memory_order_relaxed);
    I.gen = (I.gen + 1) & 0xFFFFFFu;
    const uint32_t g = I.gen;
    I.ticket.store(((uint64_t)g << 40) | ((uint64_t)total << 20), std::memory_order_release);
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    if (I.sleepers.load(std::memory_order_seq_cst) > 0) I.wake_gen.notify_all();
    I.work(g);
    while (I.done.load(std::memory_order_acquire) != total) NCX_CPU_PAUSE();
}

}  // namespace ncx
