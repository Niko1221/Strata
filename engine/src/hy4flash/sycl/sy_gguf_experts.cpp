// SPDX-License-Identifier: MIT
// sy_gguf_experts.cpp - Whole-PC 4-Tier Native GGUF MoE Expert Pool for Hy4.1-Flash on Intel Arc SYCL.
// Uses cleanroom strata::quant (AVX-512 VNNI / AVX2 / scalar) for CPU misses & Xe2 GRF128 ESIMD XMX DPAS
// (with portable SG32 Alchemist fallback) for hot VRAM experts and grouped prefill!

#include "sy_gguf_experts.hpp"
#include "sy_gguf_window.hpp"
#include "sy_gguf_tables.hpp"
#include "sy_gguf_portable.h"
#include "sy_xe2_esimd.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <fstream>
#include <mutex>
#include <new>
#ifdef HY4S_IQ_VNNI
#include <bit>
#include <latch>
#endif
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef HY4S_IQ_VNNI
#include <sycl/ext/oneapi/dot_product.hpp>
namespace hy4s {
namespace hybrid {
inline constexpr int max_jobs = 48;
struct In {
    uint32_t q[6][438];
    int row[max_jobs];
    const uint8_t* w[max_jobs];
};
struct Mid {
    const uint8_t* w[max_jobs]{};
    uint32_t q[max_jobs][438];
};

// Reproduce the host VNNI dot on the packed GPU weights. Four groups
// of eight coefficients produce eight independent integer sums. The
// coefficient pairs keep their original order through all six FMAs.
template<bool IQ2, class Meta> inline sycl::event project(const Meta* input, int jobs, float* y) {
    constexpr int cols = 1536;
    constexpr int pitch = IQ2 ? 1088 : 1600;
    constexpr int stride = pitch * 6 * 96;
    constexpr int step = IQ2 ? 16 : 32;
    constexpr int cp = IQ2 ? 2 : 1;
    const uint64_t* table2 = gguf_dev_tables(Q()).iq2xxs_raw;
    const uint32_t* table3 = gguf_dev_tables(Q()).iq3xxs_raw;
    const size_t n = size_t(jobs) * cp * cols;
    return Q().parallel_for(sycl::nd_range<1>(n, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int gid = int(it.get_global_linear_id());
        const int row = gid % cols;
        const int proj = gid / cols;
        const int job = proj / cp;
        const auto* mat = input->w[job] + (proj % cp) * stride;
        const uint32_t* q;
        if constexpr (IQ2)
            q = input->q[input->row[job]];
        else
            q = input->q[job];
        float x0[4]{}, x1[4]{};
        const int col = row % 16;
        for (int b = 0; b < 6; b++) {
            const uint32_t* data = reinterpret_cast<const uint32_t*>(mat + (row / 16 * 6 + b) * pitch) + col;
            int u[4]{}, v[4]{};
#pragma unroll 2
            for (int g = 0; g < 8; g++) {
                const uint32_t high = data[16 + g * 16];
                const uint32_t signs = high & 0x55ffffffu;
                uint32_t common = signs ^ (signs >> 16);
                common = common ^ (common >> 8);
                common = common ^ (common >> 1);
                const uint32_t codes = signs | ((common << 25) & 0xaa000000u);
                uint32_t sc = (high >> 25) & 0x55;
                sc = (sc | (sc >> 1)) & 0x33;
                const int factor = 2 * int((sc | (sc >> 2)) & 15) + 1;
                const uint32_t lows = data[144 + g * step];
                uint32_t highs = 0;
                if constexpr (!IQ2) highs = data[160 + g * step];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t m0 = (codes >> (k * 2)) & 0x01010101u;
                    const uint32_t m1 = (codes >> (k * 2 + 1)) & 0x01010101u;
                    const uint32_t lo = (lows >> (8 * k)) & 255;
                    uint32_t a, bcode;
                    if constexpr (IQ2) {
                        const uint64_t t = table2[lo];
                        a = uint32_t(t);
                        bcode = uint32_t(t >> 32);
                    } else {
                        a = table3[lo];
                        bcode = table3[(highs >> (8 * k)) & 255];
                    }
                    const int wa = int((a ^ (m0 * 255u)) + m0);
                    const int wb = int((bcode ^ (m1 * 255u)) + m1);
                    const int offs = b * 73 + 1 + g * 8 + k * 2;
                    u[k] += sycl::ext::oneapi::dot_acc(wa, int(q[offs]), 0) * factor;
                    v[k] += sycl::ext::oneapi::dot_acc(wb, int(q[offs + 1]), 0) * factor;
                }
            }
            float dw = sycl::bit_cast<float>(data[0]) * (IQ2 ? 8.f : 4.f);
            float d = sycl::bit_cast<float>(q[b * 73]) * dw * (IQ2 ? .125f : .25f);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                x0[k] = sycl::fma(float(u[k]), d, x0[k]);
                x1[k] = sycl::fma(float(v[k]), d, x1[k]);
            }
        }
        y[gid] = ((x0[0] + x0[2]) + (x0[1] + x0[3])) + ((x1[0] + x1[2]) + (x1[1] + x1[3]));
    });
}
} // namespace hybrid
} // namespace hy4s

#endif

namespace hy4s {
namespace {

namespace sq = strata::quant;

inline double wall_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Query safe available host RAM respecting Windows GlobalMemoryStatusEx and Linux cgroup v1/v2 limits.
uint64_t query_safe_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        // Respect Windows WDDM/DXGI commit & pin ceiling (~80% of available physical)
        return static_cast<uint64_t>(static_cast<double>(ms.ullAvailPhys) * 0.80);
    }
    return 16ull << 30;
#else
    uint64_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string k;
        uint64_t v = 0;
        std::string u;
        while (f >> k >> v >> u) {
            if (k == "MemAvailable:") { avail = v * 1024ull; break; }
        }
    }
    if (avail == 0) avail = 16ull << 30;
    // Check cgroup v2 memory.max & memory.current
    auto read_u64 = [](const char* path, uint64_t& out) -> bool {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        out = std::strtoull(s.c_str(), nullptr, 10);
        return true;
    };
    uint64_t cg_max = 0, cg_cur = 0;
    if (read_u64("/sys/fs/cgroup/memory.max", cg_max) && read_u64("/sys/fs/cgroup/memory.current", cg_cur)) {
        if (cg_max > cg_cur) avail = std::min(avail, cg_max - cg_cur);
    } else if (read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", cg_max) &&
               read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cg_cur)) {
        if (cg_max < (1ull << 50) && cg_max > cg_cur) avail = std::min(avail, cg_max - cg_cur);
    }
    return static_cast<uint64_t>(static_cast<double>(avail) * 0.85);
#endif
}

// Cross-platform positional file reader for Tier 4 cold SSD experts (Windows FILE_FLAG_OVERLAPPED / Linux pread + WILLNEED hints).
struct PosFile {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    bool open(const std::string& p) {
        h = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        return h != INVALID_HANDLE_VALUE;
    }
    void close() {
        if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); h = INVALID_HANDLE_VALUE; }
    }
    bool read_at(uint64_t off, void* dst, size_t n) const {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!ev) return false;
        while (done < n) {
            const DWORD want = static_cast<DWORD>(std::min<size_t>(n - done, 1u << 30));
            OVERLAPPED ov{};
            const uint64_t cur = off + done;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            ov.hEvent = ev;
            ResetEvent(ev);
            DWORD got = 0;
            BOOL ok = ReadFile(h, p + done, want, &got, &ov);
            if (!ok) {
                if (GetLastError() == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(h, &ov, &got, TRUE);
                }
            }
            if (!ok || got == 0) { CloseHandle(ev); return false; }
            done += got;
        }
        CloseHandle(ev);
        return true;
    }
    void advise_willneed(uint64_t, size_t) const {}
#else
    int fd = -1;
    bool open(const std::string& p) {
        fd = ::open(p.c_str(), O_RDONLY);
        return fd >= 0;
    }
    void close() {
        if (fd >= 0) { ::close(fd); fd = -1; }
    }
    bool read_at(uint64_t off, void* dst, size_t n) const {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }
    void advise_willneed(uint64_t off, size_t n) const {
        if (fd >= 0 && n > 0) (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_WILLNEED);
    }
#endif
    ~PosFile() { close(); }
};

struct CachedCpuType {
    const sq::DotKernel* dot = nullptr;
    const sq::DotX4Kernel* dot_x4 = nullptr;
    const sq::DotMtKernel* dot_mt = nullptr;
    const sq::ActKernel* act = nullptr;
    int act_type = -1;
    size_t act_blk_elems = 0;
    size_t act_blk_bytes = 0;
};

const CachedCpuType& cpu_type_kernels(int gguf_type) {
    static CachedCpuType cache[64];
    static std::once_flag once[64];
    const int t = (gguf_type >= 0 && gguf_type < 64) ? gguf_type : 0;
    std::call_once(once[t], [t] {
        const sq::TypeInfo* ti = sq::type_info(t);
        if (!ti) return;
        CachedCpuType c{};
        const sq::Arith arith = sq::default_arith();
        if (ti->has_dot) {
            c.dot = sq::checked_dot_kernel(ti->type, arith);
            c.dot_x4 = sq::dot_x4_kernel(ti->type, arith);
            c.dot_mt = sq::dot_mt_kernel(ti->type, arith);
            c.act_type = static_cast<int>(ti->act);
            const sq::TypeInfo* ai = sq::type_info(c.act_type);
            if (ai && ai->is_act) {
                c.act = sq::checked_act_kernel(ai->type, arith);
                c.act_blk_elems = static_cast<size_t>(ai->blck);
                c.act_blk_bytes = static_cast<size_t>(ai->bytes);
            }
        }
        cache[t] = c;
    });
    return cache[t];
}

inline float bf16_h(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void cpu_dot_rows(int fmt, const uint8_t* w, size_t rb, int K,
                  const float* x_f32, const void* x_act,
                  float* out, int r0, int r1) {
    if (fmt == FMT_GGUF_BF16) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(r) * rb);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += bf16_h(row[k]) * x_f32[k];
            out[r] = acc;
        }
        return;
    }
    if (fmt == FMT_GGUF_F32) {
        for (int r = r0; r < r1; ++r) {
            const float* row = reinterpret_cast<const float*>(w + static_cast<size_t>(r) * rb);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += row[k] * x_f32[k];
            out[r] = acc;
        }
        return;
    }
    const CachedCpuType& ct = cpu_type_kernels(fmt_to_gguf_type(fmt));
#ifdef HY4S_IQ_VNNI
    if (K == 1536 && (fmt == FMT_GGUF_IQ2_XXS || fmt == FMT_GGUF_IQ3_XXS) &&
        ct.dot && ct.dot->arith == sq::Arith::Avx2 && sq::best_isa() == sq::Isa::Avx512 && sq::caps().avx512_vnni) {
        const auto& tables = gguf_host_tables();
        const bool iq2 = fmt == FMT_GGUF_IQ2_XXS;
        const void* grid = iq2 ? static_cast<const void*>(tables.iq2xxs_grid) : static_cast<const void*>(tables.iq3xxs_grid);
        iq_dot_vnni(iq2, w + static_cast<size_t>(r0) * rb, static_cast<const uint8_t*>(x_act), out + r0, r1 - r0, grid);
        return;
    }
#endif
    if (ct.dot_x4 && ct.dot_x4->fn) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            ct.dot_x4->fn(K, out + r, w + static_cast<size_t>(r) * rb, rb, x_act);
        }
        for (; r < r1; ++r) {
            ct.dot->fn(K, out + r, w + static_cast<size_t>(r) * rb, x_act);
        }
        return;
    }
    if (ct.dot && ct.dot->fn) {
        for (int r = r0; r < r1; ++r) {
            ct.dot->fn(K, out + r, w + static_cast<size_t>(r) * rb, x_act);
        }
        return;
    }
    std::fprintf(stderr, "[hy4-sycl] no cleanroom CPU dot kernel for fmt %d\n", fmt);
    std::abort();
}

void cpu_quantize_act(int fmt, const float* x, int K, std::vector<uint8_t>& buf) {
    if (fmt == FMT_GGUF_BF16 || fmt == FMT_GGUF_F32) return;
    const CachedCpuType& ct = cpu_type_kernels(fmt_to_gguf_type(fmt));
    if (!ct.act || !ct.act->fn || ct.act_blk_elems == 0) return;
    const size_t nbytes = (static_cast<size_t>(K) / ct.act_blk_elems) * ct.act_blk_bytes;
    if (buf.size() < nbytes) buf.resize(nbytes);
    ct.act->fn(x, buf.data(), K);
}

inline float clamped_swiglu_scalar(float g, float u, float lim) {
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u > lim) u = lim;
        else if (u < -lim) u = -lim;
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

#ifdef HY4S_IQ_VNNI
// Only the Q8_K bytes leave this helper. Evaluate inputs close to a
// rounding threshold or the signed peak with the original expression.
inline void iq_activate(const float* gate, const float* up, float limit, uint8_t* out, sq::ActQuantFn pack) {
    alignas(64) float x[256];
    uint16_t refine[16];
    if (iq_q8k_interior(gate, up, limit, x, refine)) {
        for (int t = 0; t < 16; ++t)
            for (unsigned m = refine[t]; m; m &= m - 1) {
                const int i = 16 * t + std::countr_zero(m);
                x[i] = clamped_swiglu_scalar(gate[i], up[i], limit);
            }
    } else {
        for (int i = 0; i < 256; ++i) x[i] = clamped_swiglu_scalar(gate[i], up[i], limit);
    }
    pack(x, out, 256);
}
#endif

// Persistent CPU thread pool for concurrent miss execution
struct CpuPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    bool stop = false;
    int epoch = 0;
    int pending = 0;
    std::function<void(int)> task;

    void start(int n) {
        if (!workers.empty()) return;
        const int nw = std::max(1, n);
        workers.reserve(nw);
        for (int i = 0; i < nw; ++i) {
            workers.emplace_back([this, i] {
                int my_epoch = 0;
                for (;;) {
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&] { return stop || epoch != my_epoch; });
                        if (stop) return;
                        my_epoch = epoch;
                        fn = task;
                    }
                    fn(i);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--pending == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }
    void run(std::function<void(int)> fn, const std::function<void()>& submit = {}) {
        if (workers.size() <= 1) {
            if (submit) submit();
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = std::move(fn);
            pending = static_cast<int>(workers.size());
            ++epoch;
        }
        cv_work.notify_all();
        // The caller owns the SYCL queue. Drain the workers even if a
        // submission fails so they cannot outlive the captured job list.
        std::exception_ptr error;
        if (submit) {
            try { submit(); }
            catch (...) { error = std::current_exception(); }
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return pending == 0; });
        if (error) std::rethrow_exception(error);
    }
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : workers) if (t.joinable()) t.join();
    }
};

}  // namespace

bool gguf_cpu_expert_eval(int gu_fmt, int dn_fmt,
                          const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                          const float* x_in, float* y_out,
                          int dim, int ff, float swiglu_clamp) {
    if (!gate_w || !up_w || !down_w || !x_in || !y_out) return false;
    std::vector<uint8_t> act_gu, act_dn;
    cpu_quantize_act(gu_fmt, x_in, dim, act_gu);
    std::vector<float> g(ff), u(ff), h(ff);
    const size_t rb_gu = gguf_row_bytes(gu_fmt, dim);
    const size_t rb_dn = gguf_row_bytes(dn_fmt, ff);
    cpu_dot_rows(gu_fmt, gate_w, rb_gu, dim, x_in, act_gu.data(), g.data(), 0, ff);
    cpu_dot_rows(gu_fmt, up_w, rb_gu, dim, x_in, act_gu.data(), u.data(), 0, ff);
    for (int i = 0; i < ff; ++i) h[i] = clamped_swiglu_scalar(g[i], u[i], swiglu_clamp);
    cpu_quantize_act(dn_fmt, h.data(), ff, act_dn);
    cpu_dot_rows(dn_fmt, down_w, rb_dn, ff, h.data(), act_dn.data(), y_out, 0, dim);
    return true;
}

struct SyGgufExperts::Impl {
    static constexpr int NL = 41;
    static constexpr int NE = 512;

    std::vector<GgufExpertLayerDesc> layers;
    std::string shard1_path;
    PosFile file;
    float swiglu_clamp = 10.0f;
    bool use_xe2 = false;
    int nth = 8;
    bool ready = false;
    std::string isa_name = "scalar";

    // Tier 1: Hot VRAM slabs (each <= slab_mb MiB, 64-byte aligned expert slots)
    struct VramSlab {
        uint8_t* d = nullptr;
        size_t bytes = 0;
    };
    struct VramSlot {
        uint8_t* gate = nullptr;
        uint8_t* up = nullptr;
        uint8_t* down = nullptr;
        int layer = -1;
        int exp = -1;
        uint32_t last_use = 0;
    };
    std::vector<VramSlab> vram_slabs;
    std::vector<VramSlot> slots;
    std::vector<int32_t> vram_map;   // [NL * NE] -> slot index or -1
    std::vector<uint32_t> hit_cnt;   // [NL * NE] deterministic between-step hit counter
    std::vector<float> freq_score;   // [NL * NE] exponentially decaying Zipf frequency score
    std::vector<int> prev_hot_exp;   // [NL * 16] last step's top-16 experts per layer for next-layer SSD prefetch hint
    uint32_t step_clock = 0;
    GgufRouteWindow window;
    size_t vram_bytes_total = 0;
    bool adaptive_vram = true;

    // Tier 3: Host RAM resident raw GGUF expert arena (for experts not in VRAM)
    struct RamLoc {
        uint8_t* gate = nullptr;
        uint8_t* up = nullptr;
        uint8_t* down = nullptr;
    };
    std::vector<std::vector<uint8_t>> ram_chunks;
    std::vector<RamLoc> ram_map;     // [NL * NE] -> nullptr if on SSD only
    size_t ram_bytes_total = 0;
    int n_ram = 0, n_ssd = 0;

    // Device scratch for decode/verify & grouped prefill
    xe2::MoeJob* d_jobs = nullptr;
    xe2::MoeJob* h_jobs = nullptr;
    gguf_kern::PortableMoePair* d_ppairs = nullptr;
    gguf_kern::PortableMoePair* h_ppairs = nullptr;
    uint8_t* d_act_in = nullptr;
    uint8_t* d_h_act = nullptr;
    float* d_hmid_f = nullptr;
    float* d_zout_gpu = nullptr;
    // Prefill staging buffers (VRAM grouped MoE prefill + 32-expert GPU-streamed misses via Xe2 ESIMD XMX DPAS)
    uint8_t* d_pf_stage = nullptr;
    uint8_t* h_pf_stage = nullptr;
    uint8_t* h_pf_spare = nullptr;
    bool tried_spare = false;
    uint8_t* h_pf_meta = nullptr;
    size_t pf_stage_bytes = 0;
    xe2::GroupedMoeItem* d_pf_items = nullptr;
    int32_t* d_pf_ptok = nullptr;
    int32_t* d_pf_tcnt = nullptr;
    int32_t* d_pf_tidx = nullptr;
    float* d_pf_tw = nullptr;
    // The in-order queue finishes quantizing each FP32 intermediate before
    // its successor writes the same storage. Quantized input stays separate.
    float* d_pf_float = nullptr;
    uint8_t* d_pf_act = nullptr;
    size_t pf_act_bytes = 0;
    int pf_max_pairs = 0;
    int pf_max_tok = 0;

    CpuPool pool;
    GgufExpertStats st;

    ~Impl() {
#ifdef HY4S_IQ_VNNI
        if (read_cache.data) dfree(read_cache.data);
#endif
        for (auto& s : vram_slabs) if (s.d) dfree(s.d);
        if (d_jobs) dfree(d_jobs);
        if (h_jobs) dfree(h_jobs);
        if (d_ppairs) dfree(d_ppairs);
        if (h_ppairs) dfree(h_ppairs);
        if (d_act_in) dfree(d_act_in);
        if (d_h_act) dfree(d_h_act);
        if (d_hmid_f) dfree(d_hmid_f);
        if (d_zout_gpu) dfree(d_zout_gpu);
        if (d_pf_stage) dfree(d_pf_stage);
        if (h_pf_stage) dfree(h_pf_stage);
        if (h_pf_spare) dfree(h_pf_spare);
        if (h_pf_meta) dfree(h_pf_meta);
        if (d_pf_items) dfree(d_pf_items);
        if (d_pf_ptok) dfree(d_pf_ptok);
        if (d_pf_tcnt) dfree(d_pf_tcnt);
        if (d_pf_tidx) dfree(d_pf_tidx);
        if (d_pf_tw) dfree(d_pf_tw);
        if (d_pf_float) dfree(d_pf_float);
        if (d_pf_act) dfree(d_pf_act);
    }

    void ensure_pf_stage(size_t need_bytes) {
        if (need_bytes <= pf_stage_bytes && d_pf_stage && h_pf_stage) return;
        wait();
        if (d_pf_stage) dfree(d_pf_stage);
        if (h_pf_stage) dfree(h_pf_stage);
        if (h_pf_spare) dfree(h_pf_spare);
        h_pf_spare = nullptr;
        tried_spare = false;
        pf_stage_bytes = need_bytes;
        d_pf_stage = dalloc<uint8_t>(pf_stage_bytes);
        h_pf_stage = halloc<uint8_t>(pf_stage_bytes);
    }

    // One extra host slab lets the CPU pack ahead while the previous
    // slab is read. Keep the original single-buffer schedule on allocation failure.
    uint8_t* spare_stage() {
        if (!tried_spare) {
            tried_spare = true;
            try {
                h_pf_spare = sycl::malloc_host<uint8_t>(pf_stage_bytes, Q());
            } catch (const sycl::exception& e) {
                if (e.code() != sycl::errc::memory_allocation) throw;
            } catch (const std::bad_alloc&) {
                return nullptr;
            }
        }
        return h_pf_spare;
    }

    void ensure_pf_scratch(int T, int P, int D, int F, int gu_fmt, int dn_fmt) {
        const size_t need_act = std::max(
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(gu_fmt), D),
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(dn_fmt), F));
        if (P > pf_max_pairs) {
            wait();
            if (d_pf_items) dfree(d_pf_items);
            if (d_pf_ptok) dfree(d_pf_ptok);
            if (d_pf_float) dfree(d_pf_float);
            pf_max_pairs = std::max(P, 2048);
            d_pf_items = dalloc<xe2::GroupedMoeItem>(Impl::NE);
            d_pf_ptok = dalloc<int32_t>(pf_max_pairs);
            d_pf_float = dalloc<float>(static_cast<size_t>(pf_max_pairs) * std::max(D, F));
        }
        if (T > pf_max_tok) {
            wait();
            if (d_pf_tcnt) dfree(d_pf_tcnt);
            if (d_pf_tidx) dfree(d_pf_tidx);
            if (d_pf_tw) dfree(d_pf_tw);
            if (h_pf_meta) dfree(h_pf_meta);
            pf_max_tok = std::max(T, 1024);
            // Up to 16 pairs per token, plus a count, 16 offsets and 16 weights.
            const size_t row_bytes = (16 + 1 + 16) * sizeof(int32_t) + 16 * sizeof(float);
            h_pf_meta = halloc<uint8_t>(NE * sizeof(xe2::GroupedMoeItem) + pf_max_tok * row_bytes);
            d_pf_tcnt = dalloc<int32_t>(pf_max_tok);
            d_pf_tidx = dalloc<int32_t>(static_cast<size_t>(pf_max_tok) * 16);
            d_pf_tw = dalloc<float>(static_cast<size_t>(pf_max_tok) * 16);
        }
        if (need_act > pf_act_bytes) {
            wait();
            if (d_pf_act) dfree(d_pf_act);
            pf_act_bytes = std::max(need_act, static_cast<size_t>(16u << 20));
            d_pf_act = dalloc<uint8_t>(pf_act_bytes);
        }
    }

    size_t vram_slot_bytes(int L) const {
        const auto& d = layers[L];
        if (use_xe2 && xe2::pack_supported(d.gu_fmt, d.dim) && xe2::pack_supported(d.dn_fmt, d.ff)) {
            return xe2::packed_bytes(d.gu_fmt, d.ff, d.dim) * 2 + xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
        }
        return d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes;
    }

    // Read raw GGUF bytes of expert (L, e) into host buffers (from RAM if resident, else SSD)
    bool load_raw_expert_host(int L, int e, std::vector<uint8_t>& gbuf, std::vector<uint8_t>& ubuf, std::vector<uint8_t>& dbuf) {
        const auto& d = layers[L];
        const auto& rl = ram_map[static_cast<size_t>(L) * NE + e];
        if (rl.gate) {
            gbuf.assign(rl.gate, rl.gate + d.gate_exp_bytes);
            ubuf.assign(rl.up, rl.up + d.up_exp_bytes);
            dbuf.assign(rl.down, rl.down + d.down_exp_bytes);
            return true;
        }
        gbuf.resize(d.gate_exp_bytes);
        ubuf.resize(d.up_exp_bytes);
        dbuf.resize(d.down_exp_bytes);
        return file.read_at(d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes, gbuf.data(), d.gate_exp_bytes) &&
               file.read_at(d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes, ubuf.data(), d.up_exp_bytes) &&
               file.read_at(d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes, dbuf.data(), d.down_exp_bytes);
    }

    // Upload expert (L, e) into VRAM slot `si` (packing to Xe2 16-row tiles when use_xe2).
    void upload_to_slot(int si, int L, int e, const uint8_t* raw_g, const uint8_t* raw_u, const uint8_t* raw_d,
                        std::vector<uint8_t>& pack_tmp) {
        const auto& d = layers[L];
        auto& sl = slots[si];
        if (use_xe2 && xe2::pack_supported(d.gu_fmt, d.dim) && xe2::pack_supported(d.dn_fmt, d.ff)) {
            const size_t pg = xe2::packed_bytes(d.gu_fmt, d.ff, d.dim);
            const size_t pd = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
            pack_tmp.resize(std::max(pg, pd));
            xe2::pack_weights_host(d.gu_fmt, raw_g, pack_tmp.data(), d.ff, d.dim);
            Q().memcpy(sl.gate, pack_tmp.data(), pg).wait();
            xe2::pack_weights_host(d.gu_fmt, raw_u, pack_tmp.data(), d.ff, d.dim);
            Q().memcpy(sl.up, pack_tmp.data(), pg).wait();
            xe2::pack_weights_host(d.dn_fmt, raw_d, pack_tmp.data(), d.dim, d.ff);
            Q().memcpy(sl.down, pack_tmp.data(), pd).wait();
        } else {
            Q().memcpy(sl.gate, raw_g, d.gate_exp_bytes);
            Q().memcpy(sl.up, raw_u, d.up_exp_bytes);
            Q().memcpy(sl.down, raw_d, d.down_exp_bytes).wait();
        }
        install_slot(si, L, e);
    }

    void install_slot(int si, int L, int e) {
#ifdef HY4S_IQ_VNNI
        clear_replica(si);
#endif
        auto& sl = slots[si];
        if (sl.layer >= 0 && sl.exp >= 0) {
            vram_map[static_cast<size_t>(sl.layer) * NE + sl.exp] = -1;
        }
        sl.layer = L;
        sl.exp = e;
        sl.last_use = step_clock;
        vram_map[static_cast<size_t>(L) * NE + e] = si;
    }

#ifdef HY4S_IQ_VNNI
    static bool can_pack_iq(const GgufExpertLayerDesc& d) {
        return d.dim == 1536 && d.ff == 1536 && d.gu_fmt == FMT_GGUF_IQ2_XXS &&
               d.dn_fmt == FMT_GGUF_IQ3_XXS && sq::best_isa() == sq::Isa::Avx512 && sq::caps().avx512_vnni;
    }

    // A slot can hold a second, physically resident copy of a hot RAM
    // expert. Its logical owner, hit counters and reduction order stay
    // unchanged. The old packed weights remain available on the host.
    struct VerifyCache {
        static constexpr int seats = 60;
        static constexpr size_t gu = 2 * 1088 * 96 * 6;
        static constexpr size_t stride = gu + 1600 * 96 * 6;
        uint8_t* data = nullptr;
        struct Entry {
            int donor = -1, receiver = -1;
            bool fresh = false;
            unsigned char staged = 0;
        };
        std::vector<float> heat;
        std::vector<Entry> pair;
        std::vector<int> index, backup;
    } read_cache;

    void reserve_copies(size_t budget, size_t slot_stride) {
        if (!adaptive_vram || n_ssd || !n_ram || !use_xe2 || !dev_caps().is_bmg || slot_stride != VerifyCache::stride ||
            slots.size() < layers.size() * VerifyCache::seats ||
            !std::all_of(layers.begin(), layers.end(), can_pack_iq))
            return;
        const size_t count = layers.size() * VerifyCache::seats;
        const size_t bytes = count * VerifyCache::stride;
        if (budget < bytes || query_safe_ram_bytes() < bytes + (4ull << 30)) return;
        auto& a = read_cache;
        try {
            a.index.assign(layers.size() * NE, -1);
            a.backup.assign(slots.size(), -1);
            a.pair.resize(count);
            a.heat.assign(layers.size() * NE, 0);
            a.data = sycl::malloc_host<uint8_t>(bytes, Q());
        } catch (const sycl::exception& e) {
            if (e.code() != sycl::errc::memory_allocation) throw;
        } catch (const std::bad_alloc&) {
            return;
        }
        if (a.data) ram_bytes_total += bytes;
    }

    void clear_replica(int slot) {
        auto& a = read_cache;
        if (!a.data || slot < 0) return;
        int p = a.backup[slot];
        if (p < 0) return;
        a.index[p / a.seats * NE + a.pair[p].receiver] = -1;
        a.backup[slot] = -1;
        a.pair[p] = {};
    }

    // Choose only RAM experts that occur in this prefill. Give the coldest
    // slots to the experts seen most often by recent short forwards.
    void reserve_slots(int L, const std::vector<std::vector<std::pair<int, float>>>& miss,
                       const std::vector<std::vector<std::pair<int, float>>>& hit) {
        auto& a = read_cache;
        if (!a.data || !step_clock) return;
        if (pf_stage_bytes < 32 * a.stride) throw std::runtime_error("short prefill weight buffer");
        std::vector<int> donors, choices, empty, assigned;
        for (int j = 0; j < a.seats; j++) {
            const int p = L * a.seats + j;
            auto& e = a.pair[p];
            e.staged = 0;
            if (e.donor < 0)
                empty.push_back(p);
            else if (e.fresh || slots[e.donor].layer != L || a.backup[e.donor] != p ||
                     a.index[L * NE + e.receiver] != e.donor)
                throw std::runtime_error("cache slot not ready");
            else
                assigned.push_back(p);
        }
        for (int e = 0; e < NE; e++) {
            const int slot = vram_map[L * NE + e];
            if (slot >= 0) {
                const auto& sl = slots[slot];
                if (sl.layer != L || sl.exp != e || !sl.gate || sl.up != sl.gate + a.gu / 2 ||
                    sl.down != sl.gate + a.gu)
                    throw std::runtime_error("invalid physical cache");
                if (a.backup[slot] < 0) donors.push_back(e);
            } else if (!miss[e].empty() && ram_map[L * NE + e].gate && a.index[L * NE + e] < 0 &&
                       a.heat[L * NE + e] > 0)
                choices.push_back(e);
        }
        int n = std::min(empty.size(), std::min(choices.size(), donors.size()));
        auto score = [&](int e) { return a.heat[L * NE + e]; };
        std::sort(choices.begin(), choices.end(), [&](int x, int y) {
            if (score(x) != score(y)) return score(x) > score(y);
            return miss[x].size() == miss[y].size() ? x < y : miss[x].size() > miss[y].size();
        });
        std::partial_sort(donors.begin(), donors.begin() + n, donors.end(), [&](int x, int y) {
            if (score(x) != score(y)) return score(x) < score(y);
            return hit[x].size() == hit[y].size() ? x < y : hit[x].size() < hit[y].size();
        });
        for (int j = 0; j < n; j++) {
            const int p = empty[j], slot = vram_map[L * NE + donors[j]];
            a.pair[p] = {slot, choices[j], true};
            a.index[L * NE + choices[j]] = slot;
            a.backup[slot] = p;
            d2h(a.data + size_t(p) * a.stride, slots[slot].gate, a.stride);
        }
        if (n == int(choices.size())) return;
        // Reassign only physical copies. An owner needed in this prefill
        // must be back in its own slot before the resident wave starts.
        auto value = [&](int p) {
            const int e = a.pair[p].receiver;
            return vram_map[L * NE + e] >= 0 ? -1.0f : score(e);
        };
        std::sort(assigned.begin(), assigned.end(), [&](int i, int j) {
            if (value(i) != value(j)) return value(i) < value(j);
            return slots[a.pair[i].donor].exp < slots[a.pair[j].donor].exp;
        });
        for (int p : assigned) {
            if (n == int(choices.size()) || score(choices[n]) <= value(p)) break;
            auto& entry = a.pair[p];
            auto& owner = slots[entry.donor];
            if (!hit[owner.exp].empty())
                h2d(owner.gate, a.data + size_t(p) * a.stride, a.stride);
            a.index[L * NE + entry.receiver] = -1;
            entry.receiver = choices[n++];
            entry.fresh = true;
            a.index[L * NE + entry.receiver] = entry.donor;
        }
    }

    struct Promotion { int slot, layer, expert; };
    void upload_promotions(const Promotion* tasks, int n, size_t pg, size_t stride) {
        // The prefill copy has completed before this slab can be used here.
        // Pack direct from the host arena into independent contiguous slots.
        std::atomic<int> next{0};
        pool.run([&](int) {
            for (;;) {
                const int id = next.fetch_add(1, std::memory_order_relaxed);
                if (id >= n) break;
                const auto& p = tasks[id];
                const auto& host = ram_map[size_t(p.layer) * NE + p.expert];
                uint8_t* dst = h_pf_stage + id * stride;
                iq_pack_avx512(true, host.gate, dst);
                iq_pack_avx512(true, host.up, dst + pg);
                iq_pack_avx512(false, host.down, dst + 2 * pg);
            }
        });
        for (int id = 0; id < n; ++id)
            Q().memcpy(slots[tasks[id].slot].gate, h_pf_stage + id * stride, stride);
        wait();
        for (int id = 0; id < n; ++id)
            install_slot(tasks[id].slot, tasks[id].layer, tasks[id].expert);
    }
#endif

    // Group by expert to share cold reads. Fold in job order for decode, verification
    // and the small prefill path. This costs at most 63 * 16 * 1536 floats.
    void run_cpu_misses(int L, int T, const float* z_host,
                        const std::vector<std::tuple<int, int, float>>& cpu_jobs,
                        float* zout_cpu, const std::function<void()>& submit = {}) {
        const double t0 = wall_s();
        const auto& d = layers[L];
        const size_t rb_gu = gguf_row_bytes(d.gu_fmt, d.dim);
        const size_t rb_dn = gguf_row_bytes(d.dn_fmt, d.ff);
        std::memset(zout_cpu, 0, static_cast<size_t>(T) * d.dim * sizeof(float));
        if (cpu_jobs.empty()) return;

        // Pre-quantize input activations once per token
        std::vector<std::vector<uint8_t>> x_act(T);
        for (int t = 0; t < T; ++t) cpu_quantize_act(d.gu_fmt, z_host + static_cast<size_t>(t) * d.dim, d.dim, x_act[t]);

        const int count = static_cast<int>(cpu_jobs.size());
        auto fold = [&](const float* buf, int first, int last, const float* const* rows = nullptr) {
            for (int ji = 0; ji < count; ++ji) {
                const auto [tok, e, w] = cpu_jobs[ji];
                (void)e;
                float* dst = zout_cpu + static_cast<size_t>(tok) * d.dim;
                const float* src = rows ? rows[ji] : buf + static_cast<size_t>(ji) * d.dim;
                for (int k = first; k < last; ++k) dst[k] += src[k] * w;
            }
        };
        // Each IQ block has an independent Q8_K scale. Shard projections in
        // whole blocks and keep the final expert mixing order unchanged.
#ifdef HY4S_IQ_VNNI
        const auto& quant = cpu_type_kernels(fmt_to_gguf_type(d.dn_fmt));
        constexpr int seg = 256, tiles = 1536 / seg;
        const auto& input = cpu_type_kernels(fmt_to_gguf_type(d.gu_fmt));
        // A single straggler can hold up the join even with one expert per
        // worker. Share that row across the same 256-element tiles as a tail.
        const bool small_tail = count <= 2 * nth && (count % nth != 0 || (T == 1 && nth > 1 && count == nth));
        const bool verify = T > 1 && T <= 8;
        // Short prefill sends misses to the CPU until the 64-row streaming
        // threshold. Reuse the same bounded bundles and deterministic fold.
        const bool short_prefill = use_xe2 && T > 16 && T < 64;
        // When every initial miss fits in RAM, a file-only expert can still
        // appear after eviction from VRAM. Read just the assigned rows so
        // one evicted expert does not serialize the rest of the layer.
        const bool tiled_io = use_xe2 && n_ssd == 0 &&
                              (T == 1 || (verify && T <= IQ_BATCH && dev_caps().is_bmg));
        if (((T <= 16 && (small_tail || verify)) || short_prefill) && d.dim == 1536 && d.ff == 1536 &&
            input.dot && input.dot->arith == sq::Arith::Avx2 &&
            d.gu_fmt == FMT_GGUF_IQ2_XXS && d.dn_fmt == FMT_GGUF_IQ3_XXS &&
            quant.act && quant.act->fn && quant.act_blk_elems == seg &&
            quant.dot && quant.dot->arith == sq::Arith::Avx2 && sq::best_isa() == sq::Isa::Avx512 && sq::caps().avx512_vnni &&
            (tiled_io || std::all_of(cpu_jobs.begin(), cpu_jobs.end(), [&](const auto& job) {
                return ram_map[static_cast<size_t>(L) * NE + std::get<1>(job)].gate != nullptr;
            }))) {
            // Reuse each 256-row slice across the tokens of one expert. Record
            // the original job indices so the final sum sees the same order.
            struct Bundle {
                int expert, size;
                int job[IQ_BATCH];
                int start = -1;
            };
            std::vector<Bundle> groups;
            groups.reserve(count);
            int current[NE]{};
            int file_jobs = 0, file_groups = 0;
            for (int j = 0; j < count; ++j) {
                const int expert = std::get<1>(cpu_jobs[j]);
                int& g = current[expert];
                if (!g || groups[g - 1].size == IQ_BATCH) {
                    groups.push_back({expert, 0, {}});
                    g = static_cast<int>(groups.size());
                }
                auto& group = groups[g - 1];
                if (!ram_map[static_cast<size_t>(L) * NE + expert].gate) {
                    ++file_jobs;
                    if (!group.size) ++file_groups;
                }
                group.job[group.size++] = j;
            }
            const auto& tables = gguf_host_tables();
            const size_t bytes = quant.act_blk_bytes;
            // All tiles fill the quantized activations and the partial rows
            // before use. Avoid touching them on the submission thread.
            auto hq = std::make_unique_for_overwrite<uint8_t[]>(count * tiles * bytes);
            auto partial = std::make_unique_for_overwrite<float[]>(static_cast<size_t>(count) * d.dim);
            // Both sides consume exactly the same quantized input. A verify
            // window can reuse the idle prefill metadata and weight buffers.
            auto& cache = read_cache;
            hybrid::In info{};
            constexpr int max_jobs = hybrid::max_jobs;
            constexpr size_t qsize = sizeof(info.q[0]) / tiles;
            constexpr size_t meta = 16384, dnmeta = 98304;
            constexpr size_t space = meta + max_jobs * 2 * 1536 * sizeof(float);
            static_assert(IQ_BATCH == 6 && sizeof(info) <= meta && sizeof(hybrid::Mid) <= dnmeta);
            static_assert(dnmeta + max_jobs * 1536 * sizeof(float) <= space);
            int active = 0, helped = 0;
            if (cache.data && (verify || (T == 1 && count >= 9)) && submit && T <= IQ_BATCH && d_pf_stage && h_pf_stage && pf_max_tok >= 1024 &&
                pf_stage_bytes >= space && input.act && input.act->fn && input.act_blk_elems == seg &&
                input.act_blk_bytes == qsize && bytes == qsize) {
                // The host reuses one weight stream across several tokens.
                // Start with the least shared experts. Compare the remaining
                // host reads and dots with the two device projections and
                // the resident jobs queued between them.
                const int bundles = static_cast<int>(groups.size());
                const int resident = T * 16 - count;
                for (int n = 1; n <= T; ++n) {
                    for (auto& group : groups) {
                        if (group.size != n) continue;
                        const int slot = cache.index[L * NE + group.expert];
                        const int jobs = active + n;
                        if (slot < 0 || jobs > max_jobs || helped + 1 >= bundles) continue;
                        // Approximate microseconds for short IQ2_CH windows.
                        const int host = 8 * (count - jobs) + 17 * (bundles - helped - 1) + 23 * file_groups;
                        const int device = 80 + 6 * jobs + 5 * resident / 2;
                        if (host < device) continue;
                        group.start = active;
                        for (int i = 0; i < n; ++i) {
                            info.row[active] = std::get<0>(cpu_jobs[group.job[i]]);
                            info.w[active++] = slots[slot].gate;
                        }
                        ++helped;
                    }
                }
            }
            const int regular = int(groups.size()) - helped;
            if (active) {
                std::stable_partition(groups.begin(), groups.end(), [](const Bundle& q) { return q.start < 0; });
                for (int t = 0; t < T; ++t) std::memcpy(info.q[t], x_act[t].data(), sizeof(info.q[t]));
            }
            const int tasks = regular * tiles;
            // Once all gate work has been claimed, a free worker can start
            // the down projection for an earlier expert. Its latch publishes
            // all six Q8_K slices, including writes by other workers.
            struct Completion { std::latch ready{tiles}; };
            std::vector<Completion> completion(groups.size());
            std::atomic<int> next{0}, down{0};
            std::atomic<bool> failed{false};
            // The last writer of a down-projection tile sees the previous
            // slices through the acquire/release chain. It owns those columns
            // in every output row, including when one expert has many rows.
            // For assisted windows the CPU and the readback slab own
            // disjoint rows. Fold directly from those rows in route order.
            // The queue cannot reuse the slab before the worker join.
            const float* projected[16 * IQ_BATCH];
            if (active) {
                if (count > 16 * IQ_BATCH) throw std::runtime_error("too many expert rows");
                for (int i = 0; i < count; ++i) projected[i] = partial.get() + i * 1536;
                const auto* result = reinterpret_cast<const float*>(h_pf_stage + dnmeta);
                for (int j = regular; j < int(groups.size()); ++j) {
                    const auto& group = groups[j];
                    for (int i = 0; i < group.size; ++i)
                        projected[group.job[i]] = result + (group.start + i) * 1536;
                }
            }
            std::atomic<int> complete[tiles]{};
            const int ng = regular + int(active > 0);
            auto finished = [&](int tile) {
                if (complete[tile].fetch_add(1, std::memory_order_acq_rel) + 1 == ng)
                    fold(partial.get(), tile * seg, (tile + 1) * seg, active ? projected : nullptr);
            };
            pool.run(
                [&](int) {
                    // The dot consumes one slice before the next read reuses it.
                    std::vector<uint8_t> scratch;
                    auto weight = [&](const uint8_t* ptr, uint64_t origin, int expert, size_t size, size_t offset,
                                      size_t bytes) -> const uint8_t* {
                        if (ptr) return ptr + offset;
                        if (scratch.empty()) scratch.resize(seg * std::max(rb_gu, rb_dn));
                        if (!file.read_at(origin + static_cast<uint64_t>(expert) * size + offset, scratch.data(),
                                          bytes)) {
                            std::fill_n(scratch.data(), bytes, uint8_t{0});
                            failed.store(true, std::memory_order_relaxed);
                        }
                        return scratch.data();
                    };
                    float g[IQ_BATCH][seg], u[IQ_BATCH][seg];
                    for (;;) {
                        const int k = next.fetch_add(1, std::memory_order_relaxed);
                        if (k >= tasks) break;
                        const auto& batch = groups[k / tiles];
                        const auto& r = ram_map[static_cast<size_t>(L) * NE + batch.expert];
                        const size_t off = (k % tiles) * seg * rb_gu;
                        const uint8_t* act[IQ_BATCH];
                        float* gate[IQ_BATCH];
                        float* up[IQ_BATCH];
                        for (int i = 0; i < batch.size; ++i) {
                            act[i] = x_act[std::get<0>(cpu_jobs[batch.job[i]])].data();
                            gate[i] = g[i];
                            up[i] = u[i];
                        }
                        iq_multi_vnni(true,
                                      weight(r.gate, d.gate_off, batch.expert, d.gate_exp_bytes, off, seg * rb_gu), act,
                                      gate, seg, tables.iq2xxs_grid, batch.size);
                        iq_multi_vnni(true, weight(r.up, d.up_off, batch.expert, d.up_exp_bytes, off, seg * rb_gu), act,
                                      up, seg, tables.iq2xxs_grid, batch.size);
                        for (int i = 0; i < batch.size; ++i) {
                            auto* dst = hq.get() + (batch.job[i] * tiles + k % tiles) * bytes;
                            iq_activate(g[i], u[i], swiglu_clamp, dst, quant.act->fn);
                        }
                        completion[k / tiles].ready.count_down();
                    }
                    for (;;) {
                        const int k = down.fetch_add(1, std::memory_order_relaxed);
                        if (k >= tasks) break;
                        completion[k / tiles].ready.wait();
                        const auto& batch = groups[k / tiles];
                        const auto& r = ram_map[static_cast<size_t>(L) * NE + batch.expert];
                        const uint8_t* act[IQ_BATCH];
                        float* out[IQ_BATCH];
                        for (int i = 0; i < batch.size; ++i) {
                            act[i] = hq.get() + batch.job[i] * tiles * bytes;
                            out[i] = partial.get() + (batch.job[i] * tiles + k % tiles) * seg;
                        }
                        iq_multi_vnni(false,
                                      weight(r.down, d.down_off, batch.expert, d.down_exp_bytes,
                                             (k % tiles) * seg * rb_dn, seg * rb_dn),
                                      act, out, seg, tables.iq3xxs_grid, batch.size);
                        finished(k % tiles);
                    }
                },
                [&] {
                    if (!active) {
                        if (submit) submit();
                        return;
                    }
                    std::memcpy(h_pf_stage, &info, sizeof(info));
                    h2d(d_pf_stage, h_pf_stage, sizeof(info));
                    // Write the disjoint rows to the pinned return area
                    // once. The event publishes them to the CPU and lets
                    // the resident kernels run while it applies SwiGLU.
                    auto ready = hybrid::project<true>(reinterpret_cast<const hybrid::In*>(d_pf_stage), active,
                                                       reinterpret_cast<float*>(h_pf_stage + meta));
                    submit();
                    ready.wait_and_throw();

                    // Keep the clamped activation and Q8_K conversion on the
                    // host. The resident experts run while the caller does this.
                    // Only the active Q8_K rows follow the pointer table.
                    // Each packed block writes all codes, sums and its scale.
                    hybrid::Mid mid;
                    const auto* gu = reinterpret_cast<const float*>(h_pf_stage + meta);
                    for (int j = 0; j < active; ++j) {
                        mid.w[j] = info.w[j] + cache.gu;
                        for (int k = 0; k < tiles; ++k) {
                            const float* g = gu + j * 3072 + k * seg;
                            iq_activate(g, g + 1536, swiglu_clamp, reinterpret_cast<uint8_t*>(mid.q[j]) + k * bytes,
                                        quant.act->fn);
                        }
                    }
                    const size_t used = offsetof(hybrid::Mid, q) + active * sizeof(mid.q[0]);
                    std::memcpy(h_pf_stage, &mid, used);
                    h2d(d_pf_stage, h_pf_stage, used);
                    hybrid::project<false>(reinterpret_cast<const hybrid::Mid*>(d_pf_stage), active,
                                           reinterpret_cast<float*>(h_pf_stage + dnmeta))
                        .wait_and_throw();
                    for (int k = 0; k < tiles; ++k) finished(k);
                    st.offloaded += active;
                });
            // All workers have drained their latches before propagating failure.
            if (failed.load(std::memory_order_relaxed)) throw std::runtime_error("Failed to read Hy4 expert slice");
            st.cpu_ram_hits += count - file_jobs;
            st.cpu_ssd_hits += file_jobs;
            st.ssd_bytes += static_cast<double>(file_groups) * (d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes);
            st.cpu_seconds += wall_s() - t0;
            return;
        }
#endif

        // Group jobs by unique expert_id (ascending order)
        struct ExpGrp {
            int e = 0;
            std::vector<std::tuple<int, float, int>> items;  // (tok, weight, orig_ji)
        };
        std::vector<int> exp_to_g(NE, -1);
        std::vector<ExpGrp> groups;
        groups.reserve(std::min<size_t>(cpu_jobs.size(), NE));
        for (int ji = 0; ji < count; ++ji) {
            const auto [tok, e, w] = cpu_jobs[ji];
            if (exp_to_g[e] < 0) {
                exp_to_g[e] = static_cast<int>(groups.size());
                groups.push_back({e, {}});
            }
            groups[exp_to_g[e]].items.emplace_back(tok, w, ji);
        }

        const bool det_small = (T < 64);
        std::vector<float> partial;
        if (det_small) partial.assign(static_cast<size_t>(count) * d.dim, 0.0f);
        std::mutex tok_mu[64];
        std::atomic<int> next_g{0};
        std::atomic<uint64_t> ram_h{0}, ssd_h{0}, ssd_b{0};
        const int ng = static_cast<int>(groups.size());

        pool.run([&](int) {
            std::vector<float> g(d.ff), u(d.ff), h(d.ff), y(d.dim);
            std::vector<uint8_t> h_act, tmp_g, tmp_u, tmp_d;
            for (;;) {
                const int gi = next_g.fetch_add(1, std::memory_order_relaxed);
                if (gi >= ng) break;
                const auto& grp = groups[gi];
                const int e = grp.e;
                const auto& rl = ram_map[static_cast<size_t>(L) * NE + e];
                const uint8_t *gw = rl.gate, *uw = rl.up, *dw = rl.down;
                if (gw) {
                    ram_h.fetch_add(static_cast<uint64_t>(grp.items.size()), std::memory_order_relaxed);
                } else {
                    tmp_g.resize(d.gate_exp_bytes);
                    tmp_u.resize(d.up_exp_bytes);
                    tmp_d.resize(d.down_exp_bytes);
                    file.read_at(d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes, tmp_g.data(), d.gate_exp_bytes);
                    file.read_at(d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes, tmp_u.data(), d.up_exp_bytes);
                    file.read_at(d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes, tmp_d.data(), d.down_exp_bytes);
                    gw = tmp_g.data();
                    uw = tmp_u.data();
                    dw = tmp_d.data();
                    ssd_h.fetch_add(static_cast<uint64_t>(grp.items.size()), std::memory_order_relaxed);
                    ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                }
                for (const auto& [tok, w, orig_ji] : grp.items) {
                    const float* xt = z_host + static_cast<size_t>(tok) * d.dim;
                    cpu_dot_rows(d.gu_fmt, gw, rb_gu, d.dim, xt, x_act[tok].data(), g.data(), 0, d.ff);
                    cpu_dot_rows(d.gu_fmt, uw, rb_gu, d.dim, xt, x_act[tok].data(), u.data(), 0, d.ff);
                    for (int i = 0; i < d.ff; ++i) h[i] = clamped_swiglu_scalar(g[i], u[i], swiglu_clamp);
                    cpu_quantize_act(d.dn_fmt, h.data(), d.ff, h_act);
                    float* dst_y = det_small ? (partial.data() + static_cast<size_t>(orig_ji) * d.dim) : y.data();
                    cpu_dot_rows(d.dn_fmt, dw, rb_dn, d.ff, h.data(), h_act.data(), dst_y, 0, d.dim);
                    if (!det_small) {
                        std::lock_guard<std::mutex> lk(tok_mu[tok & 63]);
                        float* dst = zout_cpu + static_cast<size_t>(tok) * d.dim;
                        for (int k = 0; k < d.dim; ++k) dst[k] += y[k] * w;
                    }
                }
            }
        }, submit);

        if (det_small) fold(partial.data(), 0, d.dim);
        st.cpu_ram_hits += ram_h.load();
        st.cpu_ssd_hits += ssd_h.load();
        st.ssd_bytes += static_cast<double>(ssd_b.load());
        st.cpu_seconds += wall_s() - t0;
    }

    // Add device vectors: dst[i] += src[i]
    static void add_dev(float* dst, const float* src, size_t n) {
        Q().parallel_for(NR((n + 255) / 256, 256), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < n) dst[i] += src[i];
        });
    }
};

SyGgufExperts::SyGgufExperts() : im_(new Impl) {}
SyGgufExperts::~SyGgufExperts() = default;

bool SyGgufExperts::init(const GgufModelInfo& info, int nthreads, double vram_budget_gb, double ram_budget_gb,
                         size_t vram_reserve_bytes, size_t host_overhead_bytes, std::string& err, size_t slab_mb,
                         bool verify_cache) {
    im_->layers = info.expert_layers;
    im_->shard1_path = info.shard1_path;
    im_->swiglu_clamp = info.swiglu_clamp;
    im_->use_xe2 = xe2::esimd_enabled();
    im_->nth = nthreads > 0 ? std::min(16, std::max(4, nthreads))
                            : std::min(16, std::max(4, static_cast<int>(std::thread::hardware_concurrency() / 2)));
    im_->isa_name = sq::isa_name(sq::best_isa());
    const char* st_env = std::getenv("HY4S_VRAM_STATIC");
    im_->adaptive_vram = !(st_env && st_env[0] == '1');

    if (im_->layers.empty()) {
        err = "SyGgufExperts: no routed expert layers in GGUF";
        return false;
    }
    if (!im_->file.open(im_->shard1_path)) {
        err = "SyGgufExperts: cannot open Shard 1 " + im_->shard1_path;
        return false;
    }
    im_->pool.start(im_->nth);

    const int NL = static_cast<int>(im_->layers.size());
    im_->vram_map.assign(static_cast<size_t>(NL) * Impl::NE, -1);
    im_->hit_cnt.assign(static_cast<size_t>(NL) * Impl::NE, 0);
    im_->freq_score.assign(static_cast<size_t>(NL) * Impl::NE, 0.0f);
    im_->prev_hot_exp.assign(static_cast<size_t>(NL) * 16, -1);
    im_->ram_map.assign(static_cast<size_t>(NL) * Impl::NE, Impl::RamLoc{});

    // 1. Determine Tier-1 Hot VRAM budget (leave headroom for KV, DFly2.1, scratch, driver)
    size_t vram_budget = 0;
    if (vram_budget_gb >= 0.0) {
        vram_budget = static_cast<size_t>(vram_budget_gb * 1073741824.0);
    } else if (const char* env_v = std::getenv("HY4S_VRAM_EXPERTS_GB")) {
        const double g = std::atof(env_v);
        vram_budget = g > 0.0 ? static_cast<size_t>(g * 1073741824.0) : 0;
    } else {
        const size_t tot = dev_caps().global_mem;
        const size_t used = dev_bytes_allocated() + vram_reserve_bytes + (640ull << 20);
        const size_t safe_cap = static_cast<size_t>(static_cast<double>(tot) * 0.88);
        if (safe_cap > used + (256ull << 20)) vram_budget = safe_cap - used;
    }

    // Uniform max slot size across layers so dynamic promotion can swap any layer's expert into any slot safely!
    size_t max_gu_bytes = 0, max_dn_bytes = 0;
    for (int L = 0; L < NL; ++L) {
        const auto& d = im_->layers[L];
        if (im_->use_xe2 && xe2::pack_supported(d.gu_fmt, d.dim) && xe2::pack_supported(d.dn_fmt, d.ff)) {
            max_gu_bytes = std::max(max_gu_bytes, xe2::packed_bytes(d.gu_fmt, d.ff, d.dim));
            max_dn_bytes = std::max(max_dn_bytes, xe2::packed_bytes(d.dn_fmt, d.dim, d.ff));
        } else {
            max_gu_bytes = std::max(max_gu_bytes, std::max(d.gate_exp_bytes, d.up_exp_bytes));
            max_dn_bytes = std::max(max_dn_bytes, d.down_exp_bytes);
        }
    }
    const size_t gu_aligned = (max_gu_bytes + 63) & ~size_t(63);
    const size_t dn_aligned = (max_dn_bytes + 63) & ~size_t(63);
    const size_t slot_stride = gu_aligned * 2 + dn_aligned;

    const size_t max_slots = std::min<size_t>(static_cast<size_t>(NL) * Impl::NE, slot_stride ? (vram_budget / slot_stride) : 0);
    const size_t slab_cap = std::max<size_t>(slot_stride, slab_mb << 20);
    size_t rem_slots = max_slots;
    while (rem_slots > 0) {
        const size_t take = std::min(rem_slots, slab_cap / slot_stride);
        if (take == 0) break;
        const size_t bytes = take * slot_stride;
        uint8_t* mem = sycl::malloc_device<uint8_t>(bytes, Q());
        if (!mem) break;
        dev_bytes_allocated() += bytes;
        im_->vram_slabs.push_back({mem, bytes});
        im_->vram_bytes_total += bytes;
        for (size_t i = 0; i < take; ++i) {
            uint8_t* base = mem + i * slot_stride;
            im_->slots.push_back({base, base + gu_aligned, base + 2 * gu_aligned, -1, -1, 0});
        }
        rem_slots -= take;
    }

    // 2. Populate initial Tier-1 VRAM slots evenly across all 41 layers with parallel CPU packing!
    const size_t n_slots = im_->slots.size();
    struct InitTask { int si; int L; int e; };
    std::vector<InitTask> init_tasks;
    init_tasks.reserve(n_slots);
    for (int e = 0; e < Impl::NE && init_tasks.size() < n_slots; ++e) {
        for (int L = 0; L < NL && init_tasks.size() < n_slots; ++L) {
            init_tasks.push_back({static_cast<int>(init_tasks.size()), L, e});
        }
    }
    constexpr size_t kBatch = 32;
    std::vector<std::vector<uint8_t>> b_pg(kBatch), b_pu(kBatch), b_pd(kBatch);
    std::atomic<bool> init_ok{true};
    for (size_t b0 = 0; b0 < init_tasks.size(); b0 += kBatch) {
        const size_t bn = std::min(kBatch, init_tasks.size() - b0);
        std::atomic<size_t> next_i{0};
        im_->pool.run([&](int) {
            std::vector<uint8_t> gbuf, ubuf, dbuf;
            for (;;) {
                const size_t bi = next_i.fetch_add(1, std::memory_order_relaxed);
                if (bi >= bn) break;
                const auto& tk = init_tasks[b0 + bi];
                const auto& d = im_->layers[tk.L];
                if (!im_->load_raw_expert_host(tk.L, tk.e, gbuf, ubuf, dbuf)) {
                    init_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (im_->use_xe2 && xe2::pack_supported(d.gu_fmt, d.dim) && xe2::pack_supported(d.dn_fmt, d.ff)) {
                    const size_t pg = xe2::packed_bytes(d.gu_fmt, d.ff, d.dim);
                    const size_t pd = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
                    b_pg[bi].resize(pg); b_pu[bi].resize(pg); b_pd[bi].resize(pd);
                    xe2::pack_weights_host(d.gu_fmt, gbuf.data(), b_pg[bi].data(), d.ff, d.dim);
                    xe2::pack_weights_host(d.gu_fmt, ubuf.data(), b_pu[bi].data(), d.ff, d.dim);
                    xe2::pack_weights_host(d.dn_fmt, dbuf.data(), b_pd[bi].data(), d.dim, d.ff);
                } else {
                    b_pg[bi] = std::move(gbuf);
                    b_pu[bi] = std::move(ubuf);
                    b_pd[bi] = std::move(dbuf);
                }
            }
        });
        if (!init_ok.load()) {
            err = "SyGgufExperts: short read warming VRAM slot";
            return false;
        }
        for (size_t bi = 0; bi < bn; ++bi) {
            const auto& tk = init_tasks[b0 + bi];
            auto& sl = im_->slots[tk.si];
            Q().memcpy(sl.gate, b_pg[bi].data(), b_pg[bi].size());
            Q().memcpy(sl.up, b_pu[bi].data(), b_pu[bi].size());
            Q().memcpy(sl.down, b_pd[bi].data(), b_pd[bi].size());
            sl.layer = tk.L;
            sl.exp = tk.e;
            sl.last_use = 0;
            im_->vram_map[static_cast<size_t>(tk.L) * Impl::NE + tk.e] = tk.si;
        }
        wait();
    }

    // 3. Populate Tier-3 Safe Pageable RAM pool with remaining experts up to safe OS/cgroup RAM budget
    uint64_t ram_budget = 0;
    if (ram_budget_gb >= 0.0) {
        ram_budget = static_cast<uint64_t>(ram_budget_gb * 1073741824.0);
    } else if (const char* env_r = std::getenv("HY4S_RAM_BUDGET_GB")) {
        ram_budget = static_cast<uint64_t>(std::atof(env_r) * 1073741824.0);
    } else {
        const uint64_t avail = query_safe_ram_bytes();
        const uint64_t keep = host_overhead_bytes + (3ull << 30);
        ram_budget = (avail > keep) ? (avail - keep) : 0;
    }

    constexpr size_t kRamChunk = 256ull << 20;  // 256 MiB host chunks
    std::vector<uint8_t> cur_chunk;
    size_t cur_pos = 0;
    uint64_t ram_used = 0;
    for (int L = 0; L < NL; ++L) {
        const auto& d = im_->layers[L];
        const size_t ebytes = ((d.gate_exp_bytes + 63) & ~size_t(63)) +
                              ((d.up_exp_bytes + 63) & ~size_t(63)) +
                              ((d.down_exp_bytes + 63) & ~size_t(63));
        for (int e = 0; e < Impl::NE; ++e) {
            if (im_->vram_map[static_cast<size_t>(L) * Impl::NE + e] >= 0) continue;
            if (ram_used + ebytes > ram_budget) {
                ++im_->n_ssd;
                continue;
            }
            if (cur_chunk.empty() || cur_pos + ebytes > cur_chunk.size()) {
                if (!cur_chunk.empty()) im_->ram_chunks.push_back(std::move(cur_chunk));
                cur_chunk.resize(std::max(kRamChunk, ebytes));
                cur_pos = 0;
            }
            uint8_t* gp = cur_chunk.data() + cur_pos;
            uint8_t* up = gp + ((d.gate_exp_bytes + 63) & ~size_t(63));
            uint8_t* dp = up + ((d.up_exp_bytes + 63) & ~size_t(63));
            if (!im_->file.read_at(d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes, gp, d.gate_exp_bytes) ||
                !im_->file.read_at(d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes, up, d.up_exp_bytes) ||
                !im_->file.read_at(d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes, dp, d.down_exp_bytes)) {
                ++im_->n_ssd;
                continue;
            }
            im_->ram_map[static_cast<size_t>(L) * Impl::NE + e] = {gp, up, dp};
            cur_pos += ebytes;
            ram_used += ebytes;
            ++im_->n_ram;
        }
    }
    if (!cur_chunk.empty()) im_->ram_chunks.push_back(std::move(cur_chunk));
    im_->ram_bytes_total = static_cast<size_t>(ram_used);

    // 4. Allocate decode/verify device scratch (tiny: ~4 MB total)
    im_->d_jobs = dalloc<xe2::MoeJob>(16 * 16);
    im_->h_jobs = halloc<xe2::MoeJob>(16 * 16);
    im_->d_ppairs = dalloc<gguf_kern::PortableMoePair>(16 * 16);
    im_->h_ppairs = halloc<gguf_kern::PortableMoePair>(16 * 16);
    const size_t max_act_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, 1536),
                                        xe2::act_tok_stride(xe2::ActKind::Q8_K, 1536));
    im_->d_act_in = dalloc<uint8_t>(16 * max_act_str);
    im_->d_h_act = dalloc<uint8_t>(16 * 16 * 4 * max_act_str);
    im_->d_hmid_f = dalloc<float>(16 * 16 * 1536);
    im_->d_zout_gpu = dalloc<float>(16 * 1536);

#ifdef HY4S_IQ_VNNI
    if (verify_cache) im_->reserve_copies(ram_budget - ram_used, slot_stride);
#else
    (void)verify_cache;
#endif
    im_->ready = true;
    std::fprintf(stderr,
        "[gguf-experts] quant=%s (%s GPU + %s CPU %d thr): %zu VRAM slots (%.2f GiB, %.1f%%), %d RAM (%.2f GiB), %d SSD\n",
        info.quant_label.c_str(), im_->use_xe2 ? "Xe2-ESIMD-DPAS" : "Portable-SG32",
        im_->isa_name.c_str(), im_->nth,
        im_->slots.size(), im_->vram_bytes_total / 1073741824.0,
        100.0 * static_cast<double>(im_->slots.size()) / static_cast<double>(NL * Impl::NE),
        im_->n_ram, im_->ram_bytes_total / 1073741824.0, im_->n_ssd);
    return true;
}

bool SyGgufExperts::active() const { return im_->ready; }
int SyGgufExperts::vram_slots() const { return static_cast<int>(im_->slots.size()); }
size_t SyGgufExperts::vram_bytes() const { return im_->vram_bytes_total; }
size_t SyGgufExperts::ram_bytes() const { return im_->ram_bytes_total; }
int SyGgufExperts::ram_experts() const { return im_->n_ram; }
int SyGgufExperts::ssd_experts() const { return im_->n_ssd; }
int SyGgufExperts::nthreads() const { return im_->nth; }
const char* SyGgufExperts::cpu_isa_name() const { return im_->isa_name.c_str(); }

void SyGgufExperts::run_layer(int moe_layer, int T,
                              const float* z_dev, const float* z_host,
                              const int32_t* idx_host, const float* w_host,
                              float* zout_dev, float* zout_host_tmp, bool pinned_result) {
    const auto& d = im_->layers[moe_layer];
    const int D = d.dim, F = d.ff;
    const size_t nz = static_cast<size_t>(T) * D;

    // Fast Prefill Path (T > 16): run VRAM-resident experts via Xe2 ESIMD Grouped MoE GEMM on GPU,
    // AND for T >= 64 stream non-VRAM RAM/SSD miss experts in 32-expert Xe2-packed DMA waves onto GPU
    // (turning CPU-bound ~53 ppts prefill into GPU XMX DPAS ~200-350+ ppts!).
    if (T > 16 && im_->use_xe2 &&
        xe2::pack_supported(d.gu_fmt, D) && xe2::pack_supported(d.dn_fmt, F)) {
        const double tg0 = wall_s();
        std::vector<std::tuple<int, int, float>> cpu_jobs;
        std::vector<std::vector<std::pair<int, float>>> gpu_by_exp(Impl::NE);
        std::vector<std::vector<std::pair<int, float>>> miss_by_exp(Impl::NE);
        int P_gpu = 0;
        const bool stream_misses_to_gpu = (T >= 64);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 16; ++k) {
                const int e = idx_host[t * 16 + k];
                const float w = w_host[t * 16 + k];
                if (e < 0 || e >= Impl::NE) continue;
                const size_t key = static_cast<size_t>(moe_layer) * Impl::NE + e;
                ++im_->hit_cnt[key];
                im_->freq_score[key] += 0.25f;
                const int si = im_->vram_map[key];
                if (si >= 0) {
                    im_->slots[si].last_use = im_->step_clock;
                    gpu_by_exp[e].emplace_back(t, w);
                    ++P_gpu;
                    ++im_->st.vram_hits;
                } else if (stream_misses_to_gpu) {
                    miss_by_exp[e].emplace_back(t, w);
                } else {
                    cpu_jobs.emplace_back(t, e, w);
                }
            }
        }
        auto run_gpu_wave = [&](const std::vector<xe2::GroupedMoeItem>& h_items,
                                const std::vector<int32_t>& h_ptok,
                                const std::vector<int32_t>& h_tcnt,
                                const std::vector<int32_t>& h_tidx,
                                const std::vector<float>& h_tw,
                                int P_wave, bool accumulate, sycl::event* deferred = nullptr) -> bool {
            if (P_wave <= 0 || h_items.empty()) return false;
            im_->ensure_pf_scratch(T, P_wave, D, F, d.gu_fmt, d.dn_fmt);
            const int nitems = static_cast<int>(h_items.size());
            // Stage the pageable vectors in pinned host memory. Queue all
            // copies and the compute on the same in-order queue.
            uint8_t* cursor = im_->h_pf_meta;
            auto stage = [&](auto* device, const auto& source) {
                const size_t size = source.size() * sizeof(*device);
                const uint8_t* begin = cursor;
                std::memcpy(cursor, source.data(), size);
                cursor += size;
                return Q().memcpy(device, begin, size);
            };
            stage(im_->d_pf_items, h_items);
            stage(im_->d_pf_ptok, h_ptok);
            stage(im_->d_pf_tcnt, h_tcnt);
            stage(im_->d_pf_tidx, h_tidx);
            sycl::event copied = stage(im_->d_pf_tw, h_tw);

            const int32_t* ptok_d = im_->d_pf_ptok;
            float* pf_z_d = im_->d_pf_float;
            Q().parallel_for(NR(P_wave, 256), [=](sycl::nd_item<1> it) {
                const int p = static_cast<int>(it.get_group(0));
                const int tok = ptok_d[p];
                const float* src = z_dev + static_cast<size_t>(tok) * D;
                float* dst = pf_z_d + static_cast<size_t>(p) * D;
                for (int k = static_cast<int>(it.get_local_id(0)); k < D; k += 256) dst[k] = src[k];
            });
            const bool ok = xe2::moe_prefill_grouped(Q(), d.gu_fmt, d.dn_fmt, im_->d_pf_items, nitems, P_wave,
                                                     im_->d_pf_float, im_->d_pf_float, im_->d_pf_float,
                                                     im_->d_pf_act, im_->pf_act_bytes, D, F, im_->swiglu_clamp);
            if (!ok) {
                copied.wait();
                return false;
            }
            const int32_t* tcnt_d = im_->d_pf_tcnt;
            const int32_t* tidx_d = im_->d_pf_tidx;
            const float* tw_d = im_->d_pf_tw;
            const float* pf_y_d = im_->d_pf_float;
            Q().parallel_for(NR(T, 256), [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int cnt = tcnt_d[t];
                const int32_t* pids = tidx_d + static_cast<size_t>(t) * 16;
                const float* pws = tw_d + static_cast<size_t>(t) * 16;
                float* out = zout_dev + static_cast<size_t>(t) * D;
                for (int k = static_cast<int>(it.get_local_id(0)); k < D; k += 256) {
                    float acc = accumulate ? out[k] : 0.0f;
                    for (int j = 0; j < cnt; ++j) acc += pf_y_d[static_cast<size_t>(pids[j]) * D + k] * pws[j];
                    out[k] = acc;
                }
            });
            if (deferred) *deferred = std::move(copied);
            else copied.wait();
            return true;
        };

        // Pass 1: VRAM-resident experts (0 PCIe traffic!)
        bool zout_inited = false;
#ifdef HY4S_IQ_VNNI
        auto& cache = im_->read_cache;
        if (stream_misses_to_gpu && cache.data) {
            im_->ensure_pf_stage(32 * cache.stride);
            im_->reserve_slots(moe_layer, miss_by_exp, gpu_by_exp);
        }
#endif
        if (P_gpu > 0) {
#ifdef HY4S_IQ_VNNI
            int staged_owners = 0;
#endif
            std::vector<xe2::GroupedMoeItem> h_items;
            std::vector<int32_t> h_ptok(P_gpu);
            std::vector<int32_t> h_tcnt(T, 0);
            std::vector<int32_t> h_tidx(static_cast<size_t>(T) * 16, 0);
            std::vector<float> h_tw(static_cast<size_t>(T) * 16, 0.0f);
            int pcur = 0;
            for (int e = 0; e < Impl::NE; ++e) {
                if (gpu_by_exp[e].empty()) continue;
                const int si = im_->vram_map[static_cast<size_t>(moe_layer) * Impl::NE + e];
                xe2::GroupedMoeItem it{};
                it.gate = im_->slots[si].gate;
                it.up = im_->slots[si].up;
                it.down = im_->slots[si].down;
#ifdef HY4S_IQ_VNNI
                // Stage the logical owner before the first streamed wave
                // reuses this memory. This preserves the prefill sum order.
                if (cache.data && cache.backup[si] >= 0) {
                    const int p = cache.backup[si];
                    if (!cache.pair[p].fresh) {
                        const int ix = p - moe_layer * cache.seats;
                        if (ix < 0 || ix >= cache.seats) throw std::runtime_error("prefill donor index");
                        const bool keep = staged_owners < 32;
                        auto* tmp = keep ? im_->d_pf_stage + staged_owners++ * cache.stride : im_->slots[si].gate;
                        if (!keep) {
                            // The owner occupies this slot until its pass
                            // completes. The streamed pass can refill it.
                            if (miss_by_exp[cache.pair[p].receiver].empty()) im_->clear_replica(si);
                            else cache.pair[p].fresh = true;
                        }
                        h2d(tmp, cache.data + size_t(p) * cache.stride, cache.stride);
                        it.gate = tmp;
                        it.up = tmp + cache.gu / 2;
                        it.down = tmp + cache.gu;
                    }
                }
#endif
                it.pbase = pcur;
                it.ntok = static_cast<int>(gpu_by_exp[e].size());
                h_items.push_back(it);
                for (const auto& [tok, w] : gpu_by_exp[e]) {
                    h_ptok[pcur] = tok;
                    const int slot_k = h_tcnt[tok]++;
                    if (slot_k < 16) {
                        h_tidx[static_cast<size_t>(tok) * 16 + slot_k] = pcur;
                        h_tw[static_cast<size_t>(tok) * 16 + slot_k] = w;
                    }
                    ++pcur;
                }
            }
            zout_inited = run_gpu_wave(h_items, h_ptok, h_tcnt, h_tidx, h_tw, P_gpu, false);
        }

        // Pass 2: Stream RAM/SSD miss experts in 32-expert Xe2-packed waves onto GPU (overlaps Wave 0 pack with Pass 1 GPU!)
        if (stream_misses_to_gpu) {
            std::vector<int> miss_exps;
            miss_exps.reserve(Impl::NE);
            for (int e = 0; e < Impl::NE; ++e) {
                if (!miss_by_exp[e].empty()) miss_exps.push_back(e);
            }
            if (!miss_exps.empty()) {
                constexpr int kWave = 32;
                const size_t pg = (xe2::packed_bytes(d.gu_fmt, F, D) + 63) & ~size_t(63);
                const size_t pd = (xe2::packed_bytes(d.dn_fmt, D, F) + 63) & ~size_t(63);
                const size_t estride = pg * 2 + pd;
                im_->ensure_pf_stage(static_cast<size_t>(kWave) * estride);
                std::atomic<uint64_t> ram_h{0}, ssd_h{0}, ssd_b{0};
#ifdef HY4S_IQ_VNNI
                const bool vector_pack = Impl::can_pack_iq(d);
#endif

                const bool overlap = D == 1536 && F == 1536 && dev_caps().is_bmg &&
                    d.gu_fmt == FMT_GGUF_IQ2_XXS && d.dn_fmt == FMT_GGUF_IQ3_XXS &&
                    miss_exps.size() > kWave;
                uint8_t* spare = overlap ? im_->spare_stage() : nullptr;
                sycl::event previous;
                for (size_t w0 = 0; w0 < miss_exps.size(); w0 += kWave) {
                    uint8_t* host = (spare && (w0 / kWave) % 2) ? spare : im_->h_pf_stage;
                    const int wn = static_cast<int>(std::min<size_t>(kWave, miss_exps.size() - w0));
                    int index[kWave], resident[kWave], copies = 0;
                    for (int j = 0; j < wn; ++j) {
                        resident[j] = -1;
#ifdef HY4S_IQ_VNNI
                        if (cache.data) resident[j] = cache.index[moe_layer * Impl::NE + miss_exps[w0 + j]];
                        if (resident[j] >= 0) {
                            int p = cache.backup[resident[j]];
                            if (p < 0 || cache.pair[p].receiver != miss_exps[w0 + j])
                                throw std::runtime_error("prefill receiver index");
                            if (!cache.pair[p].fresh) {
                                index[j] = -1;
                                continue;
                            }
                        }
#endif
                        index[j] = copies++;
                    }
                    // Parallel read + Xe2-pack into pinned host staging slab (while previous GPU wave executes!)
                    std::atomic<int> next_i{0};
                    im_->pool.run([&](int) {
                        std::vector<uint8_t> gbuf, ubuf, dbuf;
                        for (;;) {
                            const int bi = next_i.fetch_add(1, std::memory_order_relaxed);
                            if (bi >= wn) break;
                            const int e = miss_exps[w0 + bi];
                            if (index[bi] < 0) {
                                ram_h.fetch_add(miss_by_exp[e].size(), std::memory_order_relaxed);
                                continue;
                            }
                            const auto& rl = im_->ram_map[static_cast<size_t>(moe_layer) * Impl::NE + e];
                            const uint8_t *gw = rl.gate, *uw = rl.up, *dw = rl.down;
                            if (gw) {
                                ram_h.fetch_add(static_cast<uint64_t>(miss_by_exp[e].size()), std::memory_order_relaxed);
                            } else {
                                gbuf.resize(d.gate_exp_bytes); ubuf.resize(d.up_exp_bytes); dbuf.resize(d.down_exp_bytes);
                                im_->file.read_at(d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes, gbuf.data(), d.gate_exp_bytes);
                                im_->file.read_at(d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes, ubuf.data(), d.up_exp_bytes);
                                im_->file.read_at(d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes, dbuf.data(), d.down_exp_bytes);
                                gw = gbuf.data(); uw = ubuf.data(); dw = dbuf.data();
                                ssd_h.fetch_add(static_cast<uint64_t>(miss_by_exp[e].size()), std::memory_order_relaxed);
                                ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                            }
                            uint8_t* dst = host + static_cast<size_t>(index[bi]) * estride;
#ifdef HY4S_IQ_VNNI
                            if (vector_pack) {
                                iq_pack_avx512(true, gw, dst);
                                iq_pack_avx512(true, uw, dst + pg);
                                iq_pack_avx512(false, dw, dst + 2 * pg);
                                continue;
                            }
#endif
                            xe2::pack_weights_host(d.gu_fmt, gw, dst, F, D);
                            xe2::pack_weights_host(d.gu_fmt, uw, dst + pg, F, D);
                            xe2::pack_weights_host(d.dn_fmt, dw, dst + 2 * pg, D, F);
                        }
                    });
                    // Two host slabs, one metadata slab and one device slab.
                    // Wait for the previous copies before reusing metadata or
                    // advancing to the next host slab. The device stays in order.
                    if (spare && w0) previous.wait();
                    if (copies) h2d(im_->d_pf_stage, host, static_cast<size_t>(copies) * estride);

                    int P_wave = 0;
                    for (int bi = 0; bi < wn; ++bi) P_wave += static_cast<int>(miss_by_exp[miss_exps[w0 + bi]].size());
                    std::vector<xe2::GroupedMoeItem> w_items;
                    w_items.reserve(wn);
                    std::vector<int32_t> w_ptok(P_wave);
                    std::vector<int32_t> w_tcnt(T, 0);
                    std::vector<int32_t> w_tidx(static_cast<size_t>(T) * 16, 0);
                    std::vector<float> w_tw(static_cast<size_t>(T) * 16, 0.0f);
                    int pcur = 0;
                    for (int bi = 0; bi < wn; ++bi) {
                        const int e = miss_exps[w0 + bi];
                        const uint8_t* base = im_->d_pf_stage + static_cast<size_t>(std::max(0, index[bi])) * estride;
#ifdef HY4S_IQ_VNNI
                        if (resident[bi] >= 0) {
                            const int p = cache.backup[resident[bi]];
                            auto* dst = im_->slots[resident[bi]].gate;
                            if (cache.pair[p].fresh) {
                                if (index[bi] < 0 || estride != cache.stride) throw std::runtime_error("guest source");
                                d2d(dst, base, estride);
                                cache.pair[p].fresh = false;
                            }
                            base = dst;
                        }
#endif
                        xe2::GroupedMoeItem it{};
                        it.gate = base;
                        it.up = base + pg;
                        it.down = base + 2 * pg;
                        it.pbase = pcur;
                        it.ntok = static_cast<int>(miss_by_exp[e].size());
                        w_items.push_back(it);
                        for (const auto& [tok, w] : miss_by_exp[e]) {
                            w_ptok[pcur] = tok;
                            const int slot_k = w_tcnt[tok]++;
                            if (slot_k < 16) {
                                w_tidx[static_cast<size_t>(tok) * 16 + slot_k] = pcur;
                                w_tw[static_cast<size_t>(tok) * 16 + slot_k] = w;
                            }
                            ++pcur;
                        }
                    }
                    if (run_gpu_wave(w_items, w_ptok, w_tcnt, w_tidx, w_tw, P_wave, zout_inited, spare ? &previous : nullptr)) {
                        zout_inited = true;
                    }
                }
                wait();
                im_->st.cpu_ram_hits += ram_h.load();
                im_->st.cpu_ssd_hits += ssd_h.load();
                im_->st.ssd_bytes += static_cast<double>(ssd_b.load());
            }
            if (!zout_inited) dzero(zout_dev, nz * sizeof(float));
#ifdef HY4S_IQ_VNNI
            if (im_->read_cache.data) {
                for (int j = 0; j < im_->read_cache.seats; j++)
                    if (im_->read_cache.pair[moe_layer * im_->read_cache.seats + j].fresh)
                        throw std::runtime_error("streamed guest was not installed");
            }
#endif
            im_->st.gpu_seconds += wall_s() - tg0;
            return;
        }

        // Small prefill (17 <= T < 64): concurrently execute CPU misses alongside Pass 1 GPU!
        std::vector<float> cpu_tmp_vec;
        float* cpu_out = zout_host_tmp;
        if (!cpu_out && !cpu_jobs.empty()) {
            cpu_tmp_vec.resize(nz);
            cpu_out = cpu_tmp_vec.data();
        }
        if (!cpu_jobs.empty()) {
            im_->run_cpu_misses(moe_layer, T, z_host, cpu_jobs, cpu_out);
        }
        if (zout_inited && !cpu_jobs.empty()) {
            if (T <= im_->pf_max_pairs) {
                h2d(im_->d_pf_float, cpu_out, nz * sizeof(float));
                Impl::add_dev(zout_dev, im_->d_pf_float, nz);
            } else {
                float* tmp_d = dalloc<float>(nz);
                h2d(tmp_d, cpu_out, nz * sizeof(float));
                Impl::add_dev(zout_dev, tmp_d, nz);
                wait();
                dfree(tmp_d);
            }
        } else if (!zout_inited && !cpu_jobs.empty()) {
            h2d(zout_dev, cpu_out, nz * sizeof(float));
        } else if (!zout_inited) {
            dzero(zout_dev, nz * sizeof(float));
        }
        if (!zout_host_tmp && !cpu_jobs.empty()) wait();
        im_->st.gpu_seconds += wall_s() - tg0;
        return;
    }

    // Decode / Verify Path (T <= 16): split routed (token, expert) pairs into GPU VRAM hits vs CPU misses (deterministic ascending expert_id)
    std::vector<std::tuple<int, int, float>> cpu_jobs;
    const bool packed = T <= 16 && im_->use_xe2 &&
        xe2::pack_supported(d.gu_fmt, D) && xe2::pack_supported(d.dn_fmt, F);
    const bool window = packed && T >= 1 && T <= 8 && D == 1536 && F == 1536 &&
                        d.gu_fmt == FMT_GGUF_IQ2_XXS && d.dn_fmt == FMT_GGUF_IQ3_XXS && dev_caps().is_bmg;
    const bool staged = im_->window.record(moe_layer, T, idx_host);
#ifdef HY4S_IQ_VNNI
    auto& cache = im_->read_cache;
    // Keep the first stride for hybrid::In and hybrid::Mid. The remaining
    // prefill scratch is idle until the next layer on the in-order queue.
    static_assert(sizeof(hybrid::In) <= Impl::VerifyCache::stride && sizeof(hybrid::Mid) <= Impl::VerifyCache::stride);
    uint8_t* owners[Impl::VerifyCache::seats]{};
    size_t used = 1;
#endif
    int row_offset[17] = {};
    int npairs_gpu = 0;

    for (int t = 0; t < T; ++t) {
        // Sort this token's 16 experts by ascending expert_id for deterministic summation order
        int order[16];
        std::iota(order, order + 16, 0);
        std::sort(order, order + 16, [&](int a, int b) {
            return idx_host[t * 16 + a] < idx_host[t * 16 + b];
        });
        for (int k = 0; k < 16; ++k) {
            const int e = idx_host[t * 16 + order[k]];
            const float w = w_host[t * 16 + order[k]];
            if (e < 0 || e >= Impl::NE) continue;
            const size_t key = static_cast<size_t>(moe_layer) * Impl::NE + e;
#ifdef HY4S_IQ_VNNI
            // Physical copies serve all rows, including siblings that will
            // not commit. Logical promotions still follow the accepted path.
            if (cache.data) cache.heat[key] += 1.0f;
#endif
            if (!staged) {
                ++im_->hit_cnt[key];
                im_->freq_score[key] += 1.0f;
            }
            if (t == 0 && k < 16) im_->prev_hot_exp[static_cast<size_t>(moe_layer) * 16 + k] = e;
            const int si = im_->vram_map[key];
            if (si >= 0 && T <= 16) {
                if (!staged) im_->slots[si].last_use = im_->step_clock;
                const auto& slot = im_->slots[si];
                if (packed) {
                    // The jobs for one row are already sorted in single-token summation order.
                    auto& job = im_->h_jobs[npairs_gpu];
                    job = {};
                    job.gate = slot.gate;
                    job.up = slot.up;
                    job.down = slot.down;
#ifdef HY4S_IQ_VNNI
                    // A decode hit always gets the logical owner's exact weights.
                    if (cache.data && cache.backup[si] >= 0) {
                        const int p = cache.backup[si];
                        if (p / cache.seats != moe_layer || cache.pair[p].fresh)
                            throw std::runtime_error("guest lifetime");
                        // A single hit on a cold owner need not evict a hot
                        // copy. Stage it once for all rows in this window.
                        auto& entry = cache.pair[p];
                        auto& tmp = owners[p % cache.seats];
                        if (!tmp && window && entry.staged < 1 && im_->d_pf_stage &&
                            used < im_->pf_stage_bytes / cache.stride) {
                            tmp = im_->d_pf_stage + used++ * cache.stride;
                            h2d(tmp, cache.data + size_t(p) * cache.stride, cache.stride);
                            ++entry.staged;
                        }
                        if (tmp) {
                            job.gate = tmp;
                            job.up = tmp + cache.gu / 2;
                            job.down = tmp + cache.gu;
                        } else {
                            h2d(im_->slots[si].gate, cache.data + size_t(p) * cache.stride, cache.stride);
                            im_->clear_replica(si);
                        }
                    }
#endif
                    job.ntok = 1;
                    if (window) job.tok[0] = t;
                    job.p[0] = w;
                } else {
                    im_->h_ppairs[npairs_gpu] = {slot.gate, slot.up, slot.down, t, w};
                }
                ++npairs_gpu;
                ++im_->st.vram_hits;
            } else {
                cpu_jobs.emplace_back(t, e, w);
            }
        }
        if (packed) row_offset[t + 1] = npairs_gpu;
    }

    // A packed VRAM slot cannot be read by the raw GGUF fallback. Keep each
    // row on the same Xe2 arithmetic as decode, including sparse verify windows.
    const double tg0 = wall_s();
    bool gpu_ran = false;
    auto submit = [&] {
        if (npairs_gpu > 0) {
            if (packed) {
                const auto kind = xe2::act_kind_for(d.gu_fmt);
                const size_t stride = xe2::act_tok_stride(kind, D);
                h2d(im_->d_jobs, im_->h_jobs, static_cast<size_t>(npairs_gpu) * sizeof(xe2::MoeJob));
                xe2::quantize_act_tokens(Q(), kind, z_dev, im_->d_act_in, T, D);
                if (window) {
                    xe2::moe_verify_iq2_ch(Q(), im_->d_jobs, row_offset, T, im_->d_act_in, im_->d_h_act,
                                           im_->d_hmid_f, zout_dev, im_->swiglu_clamp);
                    gpu_ran = true;
                    return;
                }
                for (int t = 0; t < T; ++t) {
                    float* out = im_->d_zout_gpu + static_cast<size_t>(t) * D;
                    const int first = row_offset[t];
                    const int count = row_offset[t + 1] - first;
                    if (!count) {
                        dzero(out, D * sizeof(float));
                    } else if (!xe2::moe_decode_fused(Q(), d.gu_fmt, d.dn_fmt, im_->d_jobs + first, count, 1,
                                                      im_->d_act_in + t * stride, im_->d_h_act, out,
                                                      1, D, F, im_->swiglu_clamp)) {
                        throw std::runtime_error("unsupported packed Hy4 expert dimensions");
                    }
                }
                gpu_ran = true;
            } else {
                h2d(im_->d_ppairs, im_->h_ppairs, static_cast<size_t>(npairs_gpu) * sizeof(gguf_kern::PortableMoePair));
                gpu_ran = gguf_kern::moe_gguf_portable(d.gu_fmt, d.dn_fmt, im_->d_ppairs, npairs_gpu,
                                                       z_dev, im_->d_hmid_f, im_->d_zout_gpu, T, D, F, im_->swiglu_clamp);
            }
        }
    };
    // The GPU consumes the resident job list and device input. CPU
    // workers read the host input and write a separate partial result.
    // When physical copies can also serve RAM hits, a quarter of
    // the routing slots can already keep the host busy past the
    // resident projections. Do not delay device-only work.
    int minimum = T < 3 ? 8 : 7;
#ifdef HY4S_IQ_VNNI
    if (window && T >= 2 && T <= IQ_BATCH && cache.data) minimum = 4;
#endif
    const bool overlap = (T == 1 || window) && packed && npairs_gpu > 0 &&
                         cpu_jobs.size() >= static_cast<size_t>(minimum * T) && im_->nth > 1 &&
                         im_->n_ssd == 0 && dev_caps().is_bmg;
    if (!overlap) submit();

    // On restricted-RAM rigs with Tier-4 cold SSD experts, issue non-blocking next-layer SSD read hints
    // for the previously routed hot experts of layer `moe_layer + 1` while GPU + CPU compute this layer!
    if (im_->n_ssd > 0 && moe_layer + 1 < static_cast<int>(im_->layers.size())) {
        const int next_l = moe_layer + 1;
        const auto& nd = im_->layers[next_l];
        for (int k = 0; k < 16; ++k) {
            const int pe = im_->prev_hot_exp[static_cast<size_t>(next_l) * 16 + k];
            if (pe < 0 || pe >= Impl::NE) continue;
            const size_t pk = static_cast<size_t>(next_l) * Impl::NE + pe;
            if (im_->vram_map[pk] >= 0 || im_->ram_map[pk].gate != nullptr) continue;
            im_->file.advise_willneed(nd.gate_off + static_cast<uint64_t>(pe) * nd.gate_exp_bytes, nd.gate_exp_bytes);
            im_->file.advise_willneed(nd.up_off + static_cast<uint64_t>(pe) * nd.up_exp_bytes, nd.up_exp_bytes);
            im_->file.advise_willneed(nd.down_off + static_cast<uint64_t>(pe) * nd.down_exp_bytes, nd.down_exp_bytes);
        }
    }

    std::vector<float> cpu_tmp_vec;
    float* cpu_out = zout_host_tmp;
    if (!cpu_out && !cpu_jobs.empty()) {
        cpu_tmp_vec.resize(nz);
        cpu_out = cpu_tmp_vec.data();
    }
    if (!cpu_jobs.empty()) {
        if (overlap) im_->run_cpu_misses(moe_layer, T, z_host, cpu_jobs, cpu_out, submit);
        else im_->run_cpu_misses(moe_layer, T, z_host, cpu_jobs, cpu_out);
    }

    // Combine GPU hits + CPU misses into zout_dev
    if (gpu_ran && !cpu_jobs.empty()) {
        if (window && pinned_result && zout_host_tmp) {
            // The service owns this USM host buffer until the next route
            // wait on the same queue. Read it once at the final addition.
            Impl::add_dev(zout_dev, cpu_out, nz);
        } else {
            if (!window) d2d(zout_dev, im_->d_zout_gpu, nz * sizeof(float));
            h2d(im_->d_zout_gpu, cpu_out, nz * sizeof(float));
            Impl::add_dev(zout_dev, im_->d_zout_gpu, nz);
        }
    } else if (gpu_ran) {
        if (!window) d2d(zout_dev, im_->d_zout_gpu, nz * sizeof(float));
    } else if (!cpu_jobs.empty()) {
        h2d(zout_dev, cpu_out, nz * sizeof(float));
    } else {
        dzero(zout_dev, nz * sizeof(float));
    }
    im_->st.gpu_seconds += wall_s() - tg0;
}

int SyGgufExperts::verify_room() const {
    if (!im_->adaptive_vram || im_->slots.empty()) return GgufRouteWindow::period;
    return GgufRouteWindow::room(im_->step_clock);
}

void SyGgufExperts::begin_verify(int rows) {
    if (im_->adaptive_vram && !im_->slots.empty())
        im_->window.begin(static_cast<int>(im_->layers.size()), rows);
}

void SyGgufExperts::commit_adapt(int n_committed, int next_pos, const int* path) {
    (void)next_pos;
    if (!im_->adaptive_vram || im_->slots.empty() || n_committed <= 0) return;
    im_->window.commit(path, n_committed, im_->step_clock, [&](int layer, int e, uint32_t step) {
        if (e < 0 || e >= Impl::NE) return;
        const size_t key = static_cast<size_t>(layer) * Impl::NE + e;
        ++im_->hit_cnt[key];
        im_->freq_score[key] += 1.0f;
        const int slot = im_->vram_map[key];
        if (slot >= 0) im_->slots[slot].last_use = step;
    });
    im_->step_clock += static_cast<uint32_t>(n_committed);
    // Deterministic between-step frequency-weighted recency (LFU-decay + LRU) promotion every 16 committed tokens!
    if (im_->step_clock % GgufRouteWindow::period != 0) return;

    const int NL = static_cast<int>(im_->layers.size());
    std::vector<uint8_t> gbuf, ubuf, dbuf, pack_tmp;
    constexpr int limit = 16;
#ifdef HY4S_IQ_VNNI
    Impl::Promotion pending[limit];
    int queued = 0;
    // Same layout as a prefill wave. No extra staging allocation on short prompts.
    static const size_t pg = xe2::packed_bytes(FMT_GGUF_IQ2_XXS, 1536, 1536);
    static const size_t stride = pg * 2 + xe2::packed_bytes(FMT_GGUF_IQ3_XXS, 1536, 1536);
    const bool batch = im_->use_xe2 && im_->h_pf_stage && stride &&
                       im_->pf_stage_bytes >= stride * limit;
#endif
    int promoted = 0;
    for (int L = 0; L < NL && promoted < limit; ++L) {
        // Pick hottest non-VRAM expert (prefers RAM-resident; also allows hot SSD experts on restricted-RAM rigs!)
        int best_e = -1;
        float best_score = 2.0f;
        for (int e = 0; e < Impl::NE; ++e) {
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0) continue;
            const bool in_ram = (im_->ram_map[key].gate != nullptr);
            // Slight bonus for zero-SSD-stall RAM promotion; hot SSD experts still promote when freq_score is high!
            const float sc = im_->freq_score[key] * (in_ram ? 1.15f : 1.0f);
            if (sc > best_score) {
                best_score = sc;
                best_e = e;
            }
        }
        if (best_e < 0) continue;
        // Pick victim in layer L with lowest frequency-weighted recency retention score:
        //   retention(slot) = freq_score * (1 / (1 + 0.05 * age))
        // Protects Zipf-hot experts from transient eviction while reclaiming stale cold slots!
        int victim = -1;
        float worst_ret = 1e30f;
        for (size_t i = 0; i < im_->slots.size(); ++i) {
            const auto& sl = im_->slots[i];
            if (sl.layer != L) continue;
            const size_t vkey = static_cast<size_t>(sl.layer) * Impl::NE + sl.exp;
            const float age = static_cast<float>(im_->step_clock > sl.last_use ? (im_->step_clock - sl.last_use) : 0u);
            const float ret = (im_->freq_score[vkey] + 0.25f) / (1.0f + 0.05f * age);
            if (ret < worst_ret) {
                worst_ret = ret;
                victim = static_cast<int>(i);
            }
        }
        // Only swap if candidate materially beats victim's retention score (hysteresis prevents thrashing!)
        if (victim < 0 || !(best_score > worst_ret * 1.5f)) continue;
#ifdef HY4S_IQ_VNNI
        // One victim per layer. Recording it now and installing it after
        // the scan cannot change the choice in another layer.
        const auto& sl = im_->slots[victim];
        if (batch && Impl::can_pack_iq(im_->layers[L]) && im_->ram_map[size_t(L) * Impl::NE + best_e].gate &&
            sl.up == sl.gate + pg && sl.down == sl.gate + 2 * pg) {
            pending[queued++] = {victim, L, best_e};
            ++promoted;
            continue;
        }
#endif
        if (im_->load_raw_expert_host(L, best_e, gbuf, ubuf, dbuf)) {
            im_->upload_to_slot(victim, L, best_e, gbuf.data(), ubuf.data(), dbuf.data(), pack_tmp);
            ++promoted;
        }
    }
#ifdef HY4S_IQ_VNNI
    if (queued > 0) im_->upload_promotions(pending, queued, pg, stride);
#endif
    im_->st.promotions += promoted;
    // Gentle exponential decay so Zipf hot experts stay pinned while adapting smoothly to topic shifts
    for (auto& c : im_->hit_cnt) c >>= 1;
    for (auto& f : im_->freq_score) f *= 0.875f;
#ifdef HY4S_IQ_VNNI
    for (auto& f : im_->read_cache.heat) f *= .975f;
#endif
}

const GgufExpertStats& SyGgufExperts::stats() const { return im_->st; }
void SyGgufExperts::reset_stats() { im_->st = GgufExpertStats{}; }

}  // namespace hy4s
