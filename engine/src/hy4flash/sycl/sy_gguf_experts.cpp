// SPDX-License-Identifier: MIT
// sy_gguf_experts.cpp - Whole-PC 4-Tier Native GGUF MoE Expert Pool for Hy4.1-Flash on Intel Arc SYCL.
// Uses cleanroom strata::quant (AVX-512 VNNI / AVX2 / scalar) for CPU misses & Xe2 GRF128 ESIMD XMX DPAS
// (with portable SG32 Alchemist fallback) for hot VRAM experts and grouped prefill!

#include "sy_gguf_experts.hpp"
#include "sy_gguf_portable.h"
#include "sy_xe2_esimd.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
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
    if (fmt == FMT_GGUF_F16) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + static_cast<size_t>(r) * rb;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += h2f_bits(ld16(row + static_cast<size_t>(k) * 2)) * x_f32[k];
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
    if (fmt == FMT_GGUF_Q1_0) {
        const int nb = K / 128;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + static_cast<size_t>(r) * rb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 18;
                const float d = h2f_bits(ld16(blk));
                const float* xb = x_f32 + static_cast<size_t>(b) * 128;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t bits = blk[2 + j];
                    const float* x8 = xb + j * 8;
                    s += ((bits & 0x01u) ? x8[0] : -x8[0])
                       + ((bits & 0x02u) ? x8[1] : -x8[1])
                       + ((bits & 0x04u) ? x8[2] : -x8[2])
                       + ((bits & 0x08u) ? x8[3] : -x8[3])
                       + ((bits & 0x10u) ? x8[4] : -x8[4])
                       + ((bits & 0x20u) ? x8[5] : -x8[5])
                       + ((bits & 0x40u) ? x8[6] : -x8[6])
                       + ((bits & 0x80u) ? x8[7] : -x8[7]);
                }
                acc += d * s;
            }
            out[r] = acc;
        }
        return;
    }
    const CachedCpuType& ct = cpu_type_kernels(fmt_to_gguf_type(fmt));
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
    if (fmt == FMT_GGUF_BF16 || fmt == FMT_GGUF_F16 || fmt == FMT_GGUF_F32 || fmt == FMT_GGUF_Q1_0) return;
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
    void run(std::function<void(int)> fn) {
        if (workers.size() <= 1) { fn(0); return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = std::move(fn);
            pending = static_cast<int>(workers.size());
            ++epoch;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return pending == 0; });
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

bool gguf_cpu_expert_eval_mixed(int gate_fmt, int up_fmt, int dn_fmt,
                                const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                                const float* x_in, float* y_out,
                                int dim, int ff, float swiglu_clamp) {
    if (!gate_w || !up_w || !down_w || !x_in || !y_out) return false;
    std::vector<uint8_t> act_g, act_u, act_dn;
    cpu_quantize_act(gate_fmt, x_in, dim, act_g);
    const void* act_u_ptr = act_g.data();
    if (up_fmt != gate_fmt) {
        cpu_quantize_act(up_fmt, x_in, dim, act_u);
        act_u_ptr = act_u.data();
    }
    std::vector<float> g(ff), u(ff), h(ff);
    const size_t rb_g = gguf_row_bytes(gate_fmt, dim);
    const size_t rb_u = gguf_row_bytes(up_fmt, dim);
    const size_t rb_dn = gguf_row_bytes(dn_fmt, ff);
    cpu_dot_rows(gate_fmt, gate_w, rb_g, dim, x_in, act_g.data(), g.data(), 0, ff);
    cpu_dot_rows(up_fmt, up_w, rb_u, dim, x_in, act_u_ptr, u.data(), 0, ff);
    for (int i = 0; i < ff; ++i) h[i] = clamped_swiglu_scalar(g[i], u[i], swiglu_clamp);
    cpu_quantize_act(dn_fmt, h.data(), ff, act_dn);
    cpu_dot_rows(dn_fmt, down_w, rb_dn, ff, h.data(), act_dn.data(), y_out, 0, dim);
    return true;
}

bool gguf_cpu_expert_eval(int gu_fmt, int dn_fmt,
                          const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                          const float* x_in, float* y_out,
                          int dim, int ff, float swiglu_clamp) {
    return gguf_cpu_expert_eval_mixed(gu_fmt, gu_fmt, dn_fmt, gate_w, up_w, down_w, x_in, y_out, dim, ff, swiglu_clamp);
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
    size_t vram_bytes_total = 0;
    bool adaptive_vram = true;

    // Multi-GPU Peer Expert Pools (M1: dual Arc Pro B70 / dual B60 async grouped-XMX overlap + concurrent decode)
    struct PeerPool {
        int dev_idx = -1;
        std::string name;
        size_t global_mem = 0;
        size_t vram_bytes = 0;
        bool p2p_ok = false;
        bool use_xe2 = false;
        sycl::queue* q = nullptr;
        std::vector<VramSlab> slabs;
        std::vector<VramSlot> slots;
        // Decode scratch (on peer device + pinned host + GPU 0 receive buffer)
        xe2::MoeJob* d_jobs = nullptr;
        xe2::MoeJob* h_jobs = nullptr;
        gguf_kern::PortableMoePair* d_ppairs = nullptr;
        gguf_kern::PortableMoePair* h_ppairs = nullptr;
        float* d_z = nullptr;
        uint8_t* d_act_in = nullptr;
        uint8_t* d_act_in_u = nullptr;
        uint8_t* d_h_act = nullptr;
        float* d_gmid_f = nullptr;
        float* d_hmid_f = nullptr;
        float* d_mix_gu = nullptr;
        size_t mix_cap = 0;
        float* d_zout = nullptr;
        float* h_zout = nullptr;
        float* d_zpeer0 = nullptr;
        // Prefill scratch (lazy-allocated on peer when T > 16)
        xe2::GroupedMoeItem* d_pf_items = nullptr;
        int32_t* d_pf_ptok = nullptr;
        int32_t* d_pf_tcnt = nullptr;
        int32_t* d_pf_tidx = nullptr;
        float* d_pf_tw = nullptr;
        float* d_pf_zin = nullptr;
        float* d_pf_z = nullptr;
        float* d_pf_h = nullptr;
        float* d_pf_u = nullptr;
        float* d_pf_y = nullptr;
        float* d_pf_zout = nullptr;
        float* h_pf_zout = nullptr;
        float* d_pf_zpeer0 = nullptr;
        uint8_t* d_pf_act = nullptr;
        size_t pf_act_bytes = 0;
        int pf_max_pairs = 0;
        int pf_max_tok = 0;
        bool pf_launched = false;
        bool dec_launched = false;

        void ensure_mixed_dec_tmp(size_t need_floats) {
            if (!q || need_floats <= mix_cap) return;
            q->wait();
            if (d_mix_gu) sycl::free(d_mix_gu, *q);
            mix_cap = std::max(need_floats, static_cast<size_t>(512) * 1536);
            d_mix_gu = sycl::malloc_device<float>(mix_cap, *q);
        }

        void ensure_pf_scratch(int T, int P, int D, int F, int gate_fmt, int up_fmt, int dn_fmt) {
            if (!q) return;
            const size_t need_act = std::max({
                static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(gate_fmt), D),
                static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(up_fmt), D),
                static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(dn_fmt), F)
            });
            if (P > pf_max_pairs) {
                q->wait();
                if (d_pf_items) sycl::free(d_pf_items, *q);
                if (d_pf_ptok) sycl::free(d_pf_ptok, *q);
                if (d_pf_z) sycl::free(d_pf_z, *q);
                if (d_pf_h) sycl::free(d_pf_h, *q);
                if (d_pf_u) { sycl::free(d_pf_u, *q); d_pf_u = nullptr; }
                if (d_pf_y) sycl::free(d_pf_y, *q);
                pf_max_pairs = std::max(P, 2048);
                d_pf_items = sycl::malloc_device<xe2::GroupedMoeItem>(Impl::NE, *q);
                d_pf_ptok = sycl::malloc_device<int32_t>(pf_max_pairs, *q);
                d_pf_z = sycl::malloc_device<float>(static_cast<size_t>(pf_max_pairs) * D, *q);
                d_pf_h = sycl::malloc_device<float>(static_cast<size_t>(pf_max_pairs) * F, *q);
                d_pf_y = sycl::malloc_device<float>(static_cast<size_t>(pf_max_pairs) * D, *q);
            }
            if (gate_fmt != up_fmt && !d_pf_u) {
                d_pf_u = sycl::malloc_device<float>(static_cast<size_t>(pf_max_pairs) * F, *q);
            }
            if (T > pf_max_tok) {
                q->wait();
                if (d_pf_tcnt) sycl::free(d_pf_tcnt, *q);
                if (d_pf_tidx) sycl::free(d_pf_tidx, *q);
                if (d_pf_tw) sycl::free(d_pf_tw, *q);
                if (d_pf_zin) sycl::free(d_pf_zin, *q);
                if (d_pf_zout) sycl::free(d_pf_zout, *q);
                if (h_pf_zout) sycl::free(h_pf_zout, *q);
                if (d_pf_zpeer0) { wait(); dfree(d_pf_zpeer0); }
                pf_max_tok = std::max(T, 1024);
                d_pf_tcnt = sycl::malloc_device<int32_t>(pf_max_tok, *q);
                d_pf_tidx = sycl::malloc_device<int32_t>(static_cast<size_t>(pf_max_tok) * 16, *q);
                d_pf_tw = sycl::malloc_device<float>(static_cast<size_t>(pf_max_tok) * 16, *q);
                d_pf_zin = sycl::malloc_device<float>(static_cast<size_t>(pf_max_tok) * D, *q);
                d_pf_zout = sycl::malloc_device<float>(static_cast<size_t>(pf_max_tok) * D, *q);
                h_pf_zout = sycl::malloc_host<float>(static_cast<size_t>(pf_max_tok) * D, *q);
                d_pf_zpeer0 = dalloc<float>(static_cast<size_t>(pf_max_tok) * D);
            }
            if (need_act > pf_act_bytes) {
                q->wait();
                if (d_pf_act) sycl::free(d_pf_act, *q);
                pf_act_bytes = std::max(need_act, static_cast<size_t>(16u << 20));
                d_pf_act = sycl::malloc_device<uint8_t>(pf_act_bytes, *q);
            }
        }

        void release() {
            if (q) {
                try { q->wait(); } catch (...) {}
                for (auto& s : slabs) if (s.d) sycl::free(s.d, *q);
                if (d_jobs) sycl::free(d_jobs, *q);
                if (h_jobs) sycl::free(h_jobs, *q);
                if (d_ppairs) sycl::free(d_ppairs, *q);
                if (h_ppairs) sycl::free(h_ppairs, *q);
                if (d_z) sycl::free(d_z, *q);
                if (d_act_in) sycl::free(d_act_in, *q);
                if (d_act_in_u) sycl::free(d_act_in_u, *q);
                if (d_h_act) sycl::free(d_h_act, *q);
                if (d_gmid_f) sycl::free(d_gmid_f, *q);
                if (d_hmid_f) sycl::free(d_hmid_f, *q);
                if (d_mix_gu) sycl::free(d_mix_gu, *q);
                if (d_zout) sycl::free(d_zout, *q);
                if (h_zout) sycl::free(h_zout, *q);
                if (d_pf_items) sycl::free(d_pf_items, *q);
                if (d_pf_ptok) sycl::free(d_pf_ptok, *q);
                if (d_pf_tcnt) sycl::free(d_pf_tcnt, *q);
                if (d_pf_tidx) sycl::free(d_pf_tidx, *q);
                if (d_pf_tw) sycl::free(d_pf_tw, *q);
                if (d_pf_zin) sycl::free(d_pf_zin, *q);
                if (d_pf_z) sycl::free(d_pf_z, *q);
                if (d_pf_h) sycl::free(d_pf_h, *q);
                if (d_pf_u) sycl::free(d_pf_u, *q);
                if (d_pf_y) sycl::free(d_pf_y, *q);
                if (d_pf_zout) sycl::free(d_pf_zout, *q);
                if (h_pf_zout) sycl::free(h_pf_zout, *q);
                if (d_pf_act) sycl::free(d_pf_act, *q);
                delete q;
                q = nullptr;
            }
            if (d_zpeer0) { dfree(d_zpeer0); d_zpeer0 = nullptr; }
            if (d_pf_zpeer0) { dfree(d_pf_zpeer0); d_pf_zpeer0 = nullptr; }
            slabs.clear();
            slots.clear();
        }
    };
    std::vector<PeerPool> peers;
    std::vector<int8_t> peer_owner;   // [NL * NE] -> peer ordinal 0..P-1 or -1
    std::vector<int32_t> peer_slot;   // [NL * NE] -> slot index in peers[owner].slots or -1
    int total_peer_slots = 0;
    size_t total_peer_vram_bytes = 0;

    // Tier 3: Host RAM resident raw GGUF expert arena (for experts not in VRAM or peers)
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
    uint8_t* d_act_in_u = nullptr;
    uint8_t* d_h_act = nullptr;
    float* d_gmid_f = nullptr;
    float* d_hmid_f = nullptr;
    float* d_mix_gu = nullptr;
    size_t mix_cap = 0;
    float* d_zout_gpu = nullptr;
    // Prefill staging buffers (VRAM grouped MoE prefill + 32-expert GPU-streamed misses via Xe2 ESIMD XMX DPAS)
    uint8_t* d_pf_stage = nullptr;
    uint8_t* h_pf_stage = nullptr;
    size_t pf_stage_bytes = 0;
    xe2::GroupedMoeItem* d_pf_items = nullptr;
    int32_t* d_pf_ptok = nullptr;
    int32_t* d_pf_tcnt = nullptr;
    int32_t* d_pf_tidx = nullptr;
    float* d_pf_tw = nullptr;
    float* d_pf_z = nullptr;
    float* d_pf_h = nullptr;
    float* d_pf_u = nullptr;
    float* d_pf_y = nullptr;
    uint8_t* d_pf_act = nullptr;
    size_t pf_act_bytes = 0;
    int pf_max_pairs = 0;
    int pf_max_tok = 0;

    CpuPool pool;
    GgufExpertStats st;

    ~Impl() {
        for (auto& pr : peers) pr.release();
        peers.clear();
        for (auto& s : vram_slabs) if (s.d) dfree(s.d);
        if (d_jobs) dfree(d_jobs);
        if (h_jobs) dfree(h_jobs);
        if (d_ppairs) dfree(d_ppairs);
        if (h_ppairs) dfree(h_ppairs);
        if (d_act_in) dfree(d_act_in);
        if (d_act_in_u) dfree(d_act_in_u);
        if (d_h_act) dfree(d_h_act);
        if (d_gmid_f) dfree(d_gmid_f);
        if (d_hmid_f) dfree(d_hmid_f);
        if (d_mix_gu) dfree(d_mix_gu);
        if (d_zout_gpu) dfree(d_zout_gpu);
        if (d_pf_stage) dfree(d_pf_stage);
        if (h_pf_stage) dfree(h_pf_stage);
        if (d_pf_items) dfree(d_pf_items);
        if (d_pf_ptok) dfree(d_pf_ptok);
        if (d_pf_tcnt) dfree(d_pf_tcnt);
        if (d_pf_tidx) dfree(d_pf_tidx);
        if (d_pf_tw) dfree(d_pf_tw);
        if (d_pf_z) dfree(d_pf_z);
        if (d_pf_h) dfree(d_pf_h);
        if (d_pf_u) dfree(d_pf_u);
        if (d_pf_y) dfree(d_pf_y);
        if (d_pf_act) dfree(d_pf_act);
    }

    void ensure_mixed_dec_tmp(size_t need_floats) {
        if (need_floats <= mix_cap) return;
        wait();
        if (d_mix_gu) dfree(d_mix_gu);
        mix_cap = std::max(need_floats, static_cast<size_t>(512) * 1536);
        d_mix_gu = dalloc<float>(mix_cap);
    }

    void ensure_pf_stage(size_t need_bytes) {
        if (need_bytes <= pf_stage_bytes && d_pf_stage && h_pf_stage) return;
        wait();
        if (d_pf_stage) dfree(d_pf_stage);
        if (h_pf_stage) dfree(h_pf_stage);
        pf_stage_bytes = need_bytes;
        d_pf_stage = dalloc<uint8_t>(pf_stage_bytes);
        h_pf_stage = halloc<uint8_t>(pf_stage_bytes);
    }

    void ensure_pf_scratch(int T, int P, int D, int F, int gate_fmt, int up_fmt, int dn_fmt) {
        const size_t need_act = std::max({
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(gate_fmt), D),
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(up_fmt), D),
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(dn_fmt), F)
        });
        if (P > pf_max_pairs) {
            wait();
            if (d_pf_items) dfree(d_pf_items);
            if (d_pf_ptok) dfree(d_pf_ptok);
            if (d_pf_z) dfree(d_pf_z);
            if (d_pf_h) dfree(d_pf_h);
            if (d_pf_u) { dfree(d_pf_u); d_pf_u = nullptr; }
            if (d_pf_y) dfree(d_pf_y);
            pf_max_pairs = std::max(P, 2048);
            d_pf_items = dalloc<xe2::GroupedMoeItem>(Impl::NE);
            d_pf_ptok = dalloc<int32_t>(pf_max_pairs);
            d_pf_z = dalloc<float>(static_cast<size_t>(pf_max_pairs) * D);
            d_pf_h = dalloc<float>(static_cast<size_t>(pf_max_pairs) * F);
            d_pf_y = dalloc<float>(static_cast<size_t>(pf_max_pairs) * D);
        }
        if (gate_fmt != up_fmt && !d_pf_u) {
            d_pf_u = dalloc<float>(static_cast<size_t>(pf_max_pairs) * F);
        }
        if (T > pf_max_tok) {
            wait();
            if (d_pf_tcnt) dfree(d_pf_tcnt);
            if (d_pf_tidx) dfree(d_pf_tidx);
            if (d_pf_tw) dfree(d_pf_tw);
            pf_max_tok = std::max(T, 1024);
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

    static bool layer_xe2_packable(const GgufExpertLayerDesc& d) {
        return xe2::pack_supported(d.gate_fmt, d.dim) &&
               xe2::pack_supported(d.up_fmt, d.dim) &&
               xe2::pack_supported(d.dn_fmt, d.ff);
    }

    size_t vram_slot_bytes(int L) const {
        const auto& d = layers[L];
        if (use_xe2 && layer_xe2_packable(d)) {
            return xe2::packed_bytes(d.gate_fmt, d.ff, d.dim) +
                   xe2::packed_bytes(d.up_fmt, d.ff, d.dim) +
                   xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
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
    bool upload_to_slot(int si, int L, int e, const uint8_t* raw_g, const uint8_t* raw_u, const uint8_t* raw_d,
                        std::vector<uint8_t>& pack_tmp) {
        const auto& d = layers[L];
        auto& sl = slots[si];
        if (use_xe2 && layer_xe2_packable(d)) {
            const size_t pg = xe2::packed_bytes(d.gate_fmt, d.ff, d.dim);
            const size_t pu = xe2::packed_bytes(d.up_fmt, d.ff, d.dim);
            const size_t pd = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
            pack_tmp.resize(std::max({pg, pu, pd}));
            xe2::pack_weights_host(d.gate_fmt, raw_g, pack_tmp.data(), d.ff, d.dim);
            Q().memcpy(sl.gate, pack_tmp.data(), pg).wait();
            xe2::pack_weights_host(d.up_fmt, raw_u, pack_tmp.data(), d.ff, d.dim);
            Q().memcpy(sl.up, pack_tmp.data(), pu).wait();
            xe2::pack_weights_host(d.dn_fmt, raw_d, pack_tmp.data(), d.dim, d.ff);
            Q().memcpy(sl.down, pack_tmp.data(), pd).wait();
        } else {
            Q().memcpy(sl.gate, raw_g, d.gate_exp_bytes);
            Q().memcpy(sl.up, raw_u, d.up_exp_bytes);
            Q().memcpy(sl.down, raw_d, d.down_exp_bytes).wait();
        }
        if (sl.layer >= 0 && sl.exp >= 0) {
            vram_map[static_cast<size_t>(sl.layer) * NE + sl.exp] = -1;
        }
        sl.layer = L;
        sl.exp = e;
        sl.last_use = step_clock;
        vram_map[static_cast<size_t>(L) * NE + e] = si;
        return true;
    }

    // Run CPU misses grouped by unique expert_id so each cold SSD/RAM expert is read ONCE per layer!
    // Supports arbitrary mixed (gate_fmt, up_fmt, dn_fmt) per layer.
    void run_cpu_misses(int L, int T, const float* z_host,
                        const std::vector<std::tuple<int, int, float>>& cpu_jobs,
                        float* zout_cpu) {
        const double t0 = wall_s();
        const auto& d = layers[L];
        const size_t rb_g = gguf_row_bytes(d.gate_fmt, d.dim);
        const size_t rb_u = gguf_row_bytes(d.up_fmt, d.dim);
        const size_t rb_dn = gguf_row_bytes(d.dn_fmt, d.ff);
        std::memset(zout_cpu, 0, static_cast<size_t>(T) * d.dim * sizeof(float));
        if (cpu_jobs.empty()) return;

        // Pre-quantize input activations once per token (and separately for up_fmt if different)
        std::vector<std::vector<uint8_t>> x_act_g(T), x_act_u;
        for (int t = 0; t < T; ++t) cpu_quantize_act(d.gate_fmt, z_host + static_cast<size_t>(t) * d.dim, d.dim, x_act_g[t]);
        const bool sep_u_act = (d.up_fmt != d.gate_fmt);
        if (sep_u_act) {
            x_act_u.resize(T);
            for (int t = 0; t < T; ++t) cpu_quantize_act(d.up_fmt, z_host + static_cast<size_t>(t) * d.dim, d.dim, x_act_u[t]);
        }

        // Group jobs by unique expert_id (ascending order)
        struct ExpGrp {
            int e = 0;
            std::vector<std::tuple<int, float, int>> items;  // (tok, weight, orig_ji)
        };
        std::vector<int> exp_to_g(NE, -1);
        std::vector<ExpGrp> groups;
        groups.reserve(std::min<size_t>(cpu_jobs.size(), NE));
        const int nj = static_cast<int>(cpu_jobs.size());
        for (int ji = 0; ji < nj; ++ji) {
            const auto [tok, e, w] = cpu_jobs[ji];
            if (exp_to_g[e] < 0) {
                exp_to_g[e] = static_cast<int>(groups.size());
                groups.push_back({e, {}});
            }
            groups[exp_to_g[e]].items.emplace_back(tok, w, ji);
        }

        const bool det_small = (T <= 16);
        std::vector<float> partial;
        if (det_small) partial.assign(static_cast<size_t>(nj) * d.dim, 0.0f);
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
                    cpu_dot_rows(d.gate_fmt, gw, rb_g, d.dim, xt, x_act_g[tok].data(), g.data(), 0, d.ff);
                    cpu_dot_rows(d.up_fmt, uw, rb_u, d.dim, xt, (sep_u_act ? x_act_u[tok].data() : x_act_g[tok].data()), u.data(), 0, d.ff);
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
        });

        if (det_small) {
            for (int ji = 0; ji < nj; ++ji) {
                const auto [tok, e, w] = cpu_jobs[ji];
                (void)e;
                float* dst = zout_cpu + static_cast<size_t>(tok) * d.dim;
                const float* src = partial.data() + static_cast<size_t>(ji) * d.dim;
                for (int k = 0; k < d.dim; ++k) dst[k] += src[k] * w;
            }
        }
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

bool SyGgufExperts::init(const GgufModelInfo& info, int nthreads,
                         double vram_budget_gb, double ram_budget_gb,
                         size_t vram_reserve_bytes, size_t host_overhead_bytes,
                         std::string& err, size_t slab_mb,
                         const std::vector<int>& peer_devs) {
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
    im_->peer_owner.assign(static_cast<size_t>(NL) * Impl::NE, -1);
    im_->peer_slot.assign(static_cast<size_t>(NL) * Impl::NE, -1);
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
    size_t max_gate_bytes = 0, max_up_bytes = 0, max_dn_bytes = 0;
    for (int L = 0; L < NL; ++L) {
        const auto& d = im_->layers[L];
        if (im_->use_xe2 && Impl::layer_xe2_packable(d)) {
            max_gate_bytes = std::max(max_gate_bytes, xe2::packed_bytes(d.gate_fmt, d.ff, d.dim));
            max_up_bytes = std::max(max_up_bytes, xe2::packed_bytes(d.up_fmt, d.ff, d.dim));
            max_dn_bytes = std::max(max_dn_bytes, xe2::packed_bytes(d.dn_fmt, d.dim, d.ff));
        } else {
            max_gate_bytes = std::max(max_gate_bytes, d.gate_exp_bytes);
            max_up_bytes = std::max(max_up_bytes, d.up_exp_bytes);
            max_dn_bytes = std::max(max_dn_bytes, d.down_exp_bytes);
        }
    }
    const size_t gate_aligned = (max_gate_bytes + 63) & ~size_t(63);
    const size_t up_aligned = (max_up_bytes + 63) & ~size_t(63);
    const size_t dn_aligned = (max_dn_bytes + 63) & ~size_t(63);
    const size_t slot_stride = gate_aligned + up_aligned + dn_aligned;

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
            im_->slots.push_back({base, base + gate_aligned, base + gate_aligned + up_aligned, -1, -1, 0});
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
                if (im_->use_xe2 && Impl::layer_xe2_packable(d)) {
                    const size_t pg = xe2::packed_bytes(d.gate_fmt, d.ff, d.dim);
                    const size_t pu = xe2::packed_bytes(d.up_fmt, d.ff, d.dim);
                    const size_t pd = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
                    b_pg[bi].resize(pg); b_pu[bi].resize(pu); b_pd[bi].resize(pd);
                    xe2::pack_weights_host(d.gate_fmt, gbuf.data(), b_pg[bi].data(), d.ff, d.dim);
                    xe2::pack_weights_host(d.up_fmt, ubuf.data(), b_pu[bi].data(), d.ff, d.dim);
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

    // 2b. M1: Populate Multi-GPU Peer VRAM Expert Pools (dual Arc Pro B70 / dual B60)
    if (!peer_devs.empty()) {
        auto all_devs = enum_gpu_devices();
        if (all_devs.size() >= 2) {
            const size_t max_act_str_p = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, 1536),
                                                  xe2::act_tok_stride(xe2::ActKind::Q8_K, 1536));
            size_t raw_g_max = 0, raw_u_max = 0, raw_dn_max = 0;
            size_t xe2_g_max = 0, xe2_u_max = 0, xe2_dn_max = 0;
            for (int L = 0; L < NL; ++L) {
                const auto& d = im_->layers[L];
                raw_g_max = std::max(raw_g_max, d.gate_exp_bytes);
                raw_u_max = std::max(raw_u_max, d.up_exp_bytes);
                raw_dn_max = std::max(raw_dn_max, d.down_exp_bytes);
                if (Impl::layer_xe2_packable(d)) {
                    xe2_g_max = std::max(xe2_g_max, xe2::packed_bytes(d.gate_fmt, d.ff, d.dim));
                    xe2_u_max = std::max(xe2_u_max, xe2::packed_bytes(d.up_fmt, d.ff, d.dim));
                    xe2_dn_max = std::max(xe2_dn_max, xe2::packed_bytes(d.dn_fmt, d.dim, d.ff));
                }
            }
            const sycl::device primary_dev = Q().get_device();
            for (int pd_idx : peer_devs) {
                if (pd_idx < 0 || pd_idx >= static_cast<int>(all_devs.size())) continue;
                if (all_devs[pd_idx] == primary_dev) continue;
                bool dup = false;
                for (const auto& ep : im_->peers) if (ep.dev_idx == pd_idx) { dup = true; break; }
                if (dup) continue;

                Impl::PeerPool pp;
                pp.dev_idx = pd_idx;
                pp.name = all_devs[pd_idx].get_info<sycl::info::device::name>();
                pp.global_mem = all_devs[pd_idx].get_info<sycl::info::device::global_mem_size>();
                pp.use_xe2 = device_is_xe2_plus(all_devs[pd_idx]);
                try {
                    pp.q = new sycl::queue(all_devs[pd_idx], sycl::property_list{sycl::property::queue::in_order()});
                } catch (const sycl::exception& e) {
                    std::fprintf(stderr, "[gguf-peer] GPU%d queue failed: %s\n", pd_idx, e.what());
                    continue;
                }
                pp.p2p_ok = probe_peer_p2p(Q(), *pp.q);
                const size_t p_g = ((pp.use_xe2 && xe2_g_max > 0 ? xe2_g_max : raw_g_max) + 63) & ~size_t(63);
                const size_t p_u = ((pp.use_xe2 && xe2_u_max > 0 ? xe2_u_max : raw_u_max) + 63) & ~size_t(63);
                const size_t p_dn = ((pp.use_xe2 && xe2_dn_max > 0 ? xe2_dn_max : raw_dn_max) + 63) & ~size_t(63);
                const size_t p_stride = p_g + p_u + p_dn;
                const size_t p_safe = static_cast<size_t>(static_cast<double>(pp.global_mem) * 0.88);
                const size_t p_ws_res = 512ull << 20;
                size_t p_budget = (p_safe > p_ws_res) ? (p_safe - p_ws_res) : 0;
                if (vram_budget_gb >= 0.0) {
                    const size_t cap_b = static_cast<size_t>(vram_budget_gb * 1073741824.0);
                    p_budget = std::min(p_budget, cap_b);
                }

                // Count remaining unplaced experts across all layers
                size_t unplaced = 0;
                for (size_t k = 0; k < static_cast<size_t>(NL) * Impl::NE; ++k) {
                    if (im_->vram_map[k] < 0 && im_->peer_owner[k] < 0) ++unplaced;
                }
                const size_t p_max_slots = std::min(unplaced, p_stride ? (p_budget / p_stride) : 0);
                const size_t p_slab_cap = std::max<size_t>(p_stride, slab_mb << 20);
                size_t p_rem = p_max_slots;
                while (p_rem > 0) {
                    const size_t take = std::min(p_rem, p_slab_cap / p_stride);
                    if (take == 0) break;
                    const size_t bytes = take * p_stride;
                    uint8_t* mem = sycl::malloc_device<uint8_t>(bytes, *pp.q);
                    if (!mem) break;
                    pp.slabs.push_back({mem, bytes});
                    pp.vram_bytes += bytes;
                    for (size_t i = 0; i < take; ++i) {
                        uint8_t* base = mem + i * p_stride;
                        pp.slots.push_back({base, base + p_g, base + p_g + p_u, -1, -1, 0});
                    }
                    p_rem -= take;
                }
                if (pp.slots.empty()) {
                    pp.release();
                    continue;
                }

                // Allocate tiny peer decode scratch
                pp.d_jobs = sycl::malloc_device<xe2::MoeJob>(16 * 16, *pp.q);
                pp.h_jobs = sycl::malloc_host<xe2::MoeJob>(16 * 16, *pp.q);
                pp.d_ppairs = sycl::malloc_device<gguf_kern::PortableMoePair>(16 * 16, *pp.q);
                pp.h_ppairs = sycl::malloc_host<gguf_kern::PortableMoePair>(16 * 16, *pp.q);
                pp.d_z = sycl::malloc_device<float>(16 * 1536, *pp.q);
                pp.d_act_in = sycl::malloc_device<uint8_t>(16 * max_act_str_p, *pp.q);
                pp.d_act_in_u = sycl::malloc_device<uint8_t>(16 * max_act_str_p, *pp.q);
                pp.d_h_act = sycl::malloc_device<uint8_t>(16 * 16 * 4 * max_act_str_p, *pp.q);
                pp.d_gmid_f = sycl::malloc_device<float>(16 * 16 * 1536, *pp.q);
                pp.d_hmid_f = sycl::malloc_device<float>(16 * 16 * 1536, *pp.q);
                pp.d_zout = sycl::malloc_device<float>(16 * 1536, *pp.q);
                pp.h_zout = sycl::malloc_host<float>(16 * 1536, *pp.q);
                pp.d_zpeer0 = dalloc<float>(16 * 1536);

                // Warm peer codebook tables on peer device
                (void)gguf_dev_tables(*pp.q);

                const int peer_ord = static_cast<int>(im_->peers.size());
                std::vector<InitTask> ptasks;
                ptasks.reserve(pp.slots.size());
                for (int e = 0; e < Impl::NE && ptasks.size() < pp.slots.size(); ++e) {
                    for (int L = 0; L < NL && ptasks.size() < pp.slots.size(); ++L) {
                        const size_t key = static_cast<size_t>(L) * Impl::NE + e;
                        if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
                        ptasks.push_back({static_cast<int>(ptasks.size()), L, e});
                    }
                }
                for (size_t b0 = 0; b0 < ptasks.size(); b0 += kBatch) {
                    const size_t bn = std::min(kBatch, ptasks.size() - b0);
                    std::atomic<size_t> next_i{0};
                    im_->pool.run([&](int) {
                        std::vector<uint8_t> gbuf, ubuf, dbuf;
                        for (;;) {
                            const size_t bi = next_i.fetch_add(1, std::memory_order_relaxed);
                            if (bi >= bn) break;
                            const auto& tk = ptasks[b0 + bi];
                            const auto& d = im_->layers[tk.L];
                            if (!im_->load_raw_expert_host(tk.L, tk.e, gbuf, ubuf, dbuf)) {
                                init_ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            if (pp.use_xe2 && Impl::layer_xe2_packable(d)) {
                                const size_t pg = xe2::packed_bytes(d.gate_fmt, d.ff, d.dim);
                                const size_t pu = xe2::packed_bytes(d.up_fmt, d.ff, d.dim);
                                const size_t pd = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
                                b_pg[bi].resize(pg); b_pu[bi].resize(pu); b_pd[bi].resize(pd);
                                xe2::pack_weights_host(d.gate_fmt, gbuf.data(), b_pg[bi].data(), d.ff, d.dim);
                                xe2::pack_weights_host(d.up_fmt, ubuf.data(), b_pu[bi].data(), d.ff, d.dim);
                                xe2::pack_weights_host(d.dn_fmt, dbuf.data(), b_pd[bi].data(), d.dim, d.ff);
                            } else {
                                b_pg[bi] = std::move(gbuf);
                                b_pu[bi] = std::move(ubuf);
                                b_pd[bi] = std::move(dbuf);
                            }
                        }
                    });
                    if (!init_ok.load()) {
                        pp.release();
                        err = "SyGgufExperts: short read warming peer VRAM slot";
                        return false;
                    }
                    for (size_t bi = 0; bi < bn; ++bi) {
                        const auto& tk = ptasks[b0 + bi];
                        auto& sl = pp.slots[tk.si];
                        pp.q->memcpy(sl.gate, b_pg[bi].data(), b_pg[bi].size());
                        pp.q->memcpy(sl.up, b_pu[bi].data(), b_pu[bi].size());
                        pp.q->memcpy(sl.down, b_pd[bi].data(), b_pd[bi].size());
                        sl.layer = tk.L;
                        sl.exp = tk.e;
                        sl.last_use = 0;
                        const size_t key = static_cast<size_t>(tk.L) * Impl::NE + tk.e;
                        im_->peer_owner[key] = static_cast<int8_t>(peer_ord);
                        im_->peer_slot[key] = tk.si;
                    }
                    pp.q->wait();
                }
                im_->total_peer_slots += static_cast<int>(pp.slots.size());
                im_->total_peer_vram_bytes += pp.vram_bytes;
                im_->peers.push_back(std::move(pp));
            }
        }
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
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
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

    // 4. Allocate decode/verify device scratch (tiny: ~5.5 MB total)
    im_->d_jobs = dalloc<xe2::MoeJob>(16 * 16);
    im_->h_jobs = halloc<xe2::MoeJob>(16 * 16);
    im_->d_ppairs = dalloc<gguf_kern::PortableMoePair>(16 * 16);
    im_->h_ppairs = halloc<gguf_kern::PortableMoePair>(16 * 16);
    const size_t max_act_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, 1536),
                                        xe2::act_tok_stride(xe2::ActKind::Q8_K, 1536));
    im_->d_act_in = dalloc<uint8_t>(16 * max_act_str);
    im_->d_act_in_u = dalloc<uint8_t>(16 * max_act_str);
    im_->d_h_act = dalloc<uint8_t>(16 * 16 * 4 * max_act_str);
    im_->d_gmid_f = dalloc<float>(16 * 16 * 1536);
    im_->d_hmid_f = dalloc<float>(16 * 16 * 1536);
    im_->d_zout_gpu = dalloc<float>(16 * 1536);

    im_->ready = true;
    const std::string pdesc = peer_describe();
    std::fprintf(stderr,
        "[gguf-experts] quant=%s (%s GPU + %s CPU %d thr): %zu VRAM slots (%.2f GiB, %.1f%%)%s%s, %d RAM (%.2f GiB), %d SSD%s\n",
        info.quant_label.c_str(), im_->use_xe2 ? "Xe2-ESIMD-DPAS" : "Portable-SG32",
        im_->isa_name.c_str(), im_->nth,
        im_->slots.size(), im_->vram_bytes_total / 1073741824.0,
        100.0 * static_cast<double>(im_->slots.size()) / static_cast<double>(NL * Impl::NE),
        !pdesc.empty() ? ", peers: " : "", pdesc.c_str(),
        im_->n_ram, im_->ram_bytes_total / 1073741824.0, im_->n_ssd,
        !im_->peers.empty() ? (peer_xmx_overlap_on() ? " [peer-xmx=ON]" : " [peer-xmx=OFF]") : "");
    return true;
}

bool SyGgufExperts::active() const { return im_->ready; }
int SyGgufExperts::vram_slots() const { return static_cast<int>(im_->slots.size()); }
int SyGgufExperts::peer_slots() const { return im_->total_peer_slots; }
size_t SyGgufExperts::vram_bytes() const { return im_->vram_bytes_total; }
size_t SyGgufExperts::peer_vram_bytes() const { return im_->total_peer_vram_bytes; }
std::string SyGgufExperts::peer_describe() const {
    if (im_->peers.empty()) return "";
    std::string s;
    for (const auto& pr : im_->peers) {
        if (!s.empty()) s += ", ";
        char buf[256];
        std::snprintf(buf, sizeof buf, "GPU%d(%s, %zu exp, %.2f GiB, %s, %s)",
                      pr.dev_idx, pr.name.c_str(), pr.slots.size(),
                      pr.vram_bytes / 1073741824.0, pr.p2p_ok ? "p2p" : "pinned",
                      pr.use_xe2 ? "Xe2" : "SG32");
        s += buf;
    }
    return s;
}
size_t SyGgufExperts::ram_bytes() const { return im_->ram_bytes_total; }
int SyGgufExperts::ram_experts() const { return im_->n_ram; }
int SyGgufExperts::ssd_experts() const { return im_->n_ssd; }
int SyGgufExperts::nthreads() const { return im_->nth; }
const char* SyGgufExperts::cpu_isa_name() const { return im_->isa_name.c_str(); }

void SyGgufExperts::run_layer(int moe_layer, int T,
                              const float* z_dev, const float* z_host,
                              const int32_t* idx_host, const float* w_host,
                              float* zout_dev, float* zout_host_tmp) {
    const auto& d = im_->layers[moe_layer];
    const int D = d.dim, F = d.ff;
    const size_t nz = static_cast<size_t>(T) * D;

    // Fast Prefill Path (T > 16): run VRAM-resident experts via Xe2 ESIMD Grouped MoE GEMM on GPU,
    // AND for T >= 64 stream non-VRAM RAM/SSD miss experts in 32-expert Xe2-packed DMA waves onto GPU
    // (turning CPU-bound ~53 ppts prefill into GPU XMX DPAS ~200-350+ ppts!).
    if (T > 16 && im_->use_xe2 && Impl::layer_xe2_packable(d)) {
        const double tg0 = wall_s();
        std::vector<std::tuple<int, int, float>> cpu_jobs;
        std::vector<std::vector<std::pair<int, float>>> gpu_by_exp(Impl::NE);
        std::vector<std::vector<std::pair<int, float>>> miss_by_exp(Impl::NE);
        const size_t npeers = im_->peers.size();
        std::vector<std::vector<std::vector<std::pair<int, float>>>> peer_by_exp(npeers);
        std::vector<int> peer_P(npeers, 0);
        for (size_t pi = 0; pi < npeers; ++pi) {
            im_->peers[pi].pf_launched = false;
            if (im_->peers[pi].use_xe2) peer_by_exp[pi].resize(Impl::NE);
        }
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
                const int po = im_->peer_owner[key];
                if (si >= 0) {
                    im_->slots[si].last_use = im_->step_clock;
                    gpu_by_exp[e].emplace_back(t, w);
                    ++P_gpu;
                    ++im_->st.vram_hits;
                } else if (po >= 0 && im_->peers[po].use_xe2) {
                    peer_by_exp[po][e].emplace_back(t, w);
                    ++peer_P[po];
                    ++im_->st.peer_vram_hits;
                } else if (stream_misses_to_gpu) {
                    miss_by_exp[e].emplace_back(t, w);
                } else {
                    cpu_jobs.emplace_back(t, e, w);
                }
            }
        }

        // M1: Launch async grouped-XMX peer prefill BEFORE GPU 0 Pass 1 so dual-B70 / dual-B60 overlap 100%!
        auto launch_peer_pf = [&](size_t pi) {
            auto& pr = im_->peers[pi];
            const int P_p = peer_P[pi];
            if (P_p <= 0 || !pr.use_xe2 || !pr.q) return;
            pr.ensure_pf_scratch(T, P_p, D, F, d.gate_fmt, d.up_fmt, d.dn_fmt);
            std::vector<xe2::GroupedMoeItem> h_items;
            std::vector<int32_t> h_ptok(P_p);
            std::vector<int32_t> h_tcnt(T, 0);
            std::vector<int32_t> h_tidx(static_cast<size_t>(T) * 16, 0);
            std::vector<float> h_tw(static_cast<size_t>(T) * 16, 0.0f);
            int pcur = 0;
            for (int e = 0; e < Impl::NE; ++e) {
                if (peer_by_exp[pi][e].empty()) continue;
                const int psi = im_->peer_slot[static_cast<size_t>(moe_layer) * Impl::NE + e];
                xe2::GroupedMoeItem it{};
                it.gate = pr.slots[psi].gate;
                it.up = pr.slots[psi].up;
                it.down = pr.slots[psi].down;
                it.pbase = pcur;
                it.ntok = static_cast<int>(peer_by_exp[pi][e].size());
                h_items.push_back(it);
                for (const auto& [tok, w] : peer_by_exp[pi][e]) {
                    h_ptok[pcur] = tok;
                    const int slot_k = h_tcnt[tok]++;
                    if (slot_k < 16) {
                        h_tidx[static_cast<size_t>(tok) * 16 + slot_k] = pcur;
                        h_tw[static_cast<size_t>(tok) * 16 + slot_k] = w;
                    }
                    ++pcur;
                }
            }
            const int nitems = static_cast<int>(h_items.size());
            sycl::queue& pq = *pr.q;
            if (pr.p2p_ok) {
                wait();  // ensure z_dev on GPU 0 is ready before peer reads it
                pq.memcpy(pr.d_pf_zin, z_dev, nz * sizeof(float));
            } else {
                pq.memcpy(pr.d_pf_zin, z_host, nz * sizeof(float));
            }
            pq.memcpy(pr.d_pf_items, h_items.data(), static_cast<size_t>(nitems) * sizeof(xe2::GroupedMoeItem));
            pq.memcpy(pr.d_pf_ptok, h_ptok.data(), static_cast<size_t>(P_p) * sizeof(int32_t));
            pq.memcpy(pr.d_pf_tcnt, h_tcnt.data(), static_cast<size_t>(T) * sizeof(int32_t));
            pq.memcpy(pr.d_pf_tidx, h_tidx.data(), static_cast<size_t>(T) * 16 * sizeof(int32_t));
            pq.memcpy(pr.d_pf_tw, h_tw.data(), static_cast<size_t>(T) * 16 * sizeof(float)).wait();

            const int32_t* ptok_d = pr.d_pf_ptok;
            const float* zin_d = pr.d_pf_zin;
            float* pf_z_d = pr.d_pf_z;
            pq.parallel_for(NR(P_p, 256), [=](sycl::nd_item<1> it) {
                const int p = static_cast<int>(it.get_group(0));
                const int tok = ptok_d[p];
                const float* src = zin_d + static_cast<size_t>(tok) * D;
                float* dst = pf_z_d + static_cast<size_t>(p) * D;
                for (int k = static_cast<int>(it.get_local_id(0)); k < D; k += 256) dst[k] = src[k];
            });
            const bool ok = xe2::moe_prefill_grouped_mixed(pq, d.gate_fmt, d.up_fmt, d.dn_fmt, pr.d_pf_items, nitems, P_p,
                                                           pr.d_pf_z, pr.d_pf_h, pr.d_pf_u, pr.d_pf_y,
                                                           pr.d_pf_act, pr.pf_act_bytes, D, F, im_->swiglu_clamp);
            if (!ok) return;
            const int32_t* tcnt_d = pr.d_pf_tcnt;
            const int32_t* tidx_d = pr.d_pf_tidx;
            const float* tw_d = pr.d_pf_tw;
            const float* pf_y_d = pr.d_pf_y;
            float* zout_p = pr.d_pf_zout;
            pq.parallel_for(NR(T, 256), [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int cnt = tcnt_d[t];
                const int32_t* pids = tidx_d + static_cast<size_t>(t) * 16;
                const float* pws = tw_d + static_cast<size_t>(t) * 16;
                float* out = zout_p + static_cast<size_t>(t) * D;
                for (int k = static_cast<int>(it.get_local_id(0)); k < D; k += 256) {
                    float acc = 0.0f;
                    for (int j = 0; j < cnt; ++j) acc += pf_y_d[static_cast<size_t>(pids[j]) * D + k] * pws[j];
                    out[k] = acc;
                }
            });
            if (pr.p2p_ok) {
                pq.memcpy(pr.d_pf_zpeer0, pr.d_pf_zout, nz * sizeof(float));
            } else {
                pq.memcpy(pr.h_pf_zout, pr.d_pf_zout, nz * sizeof(float));
            }
            pr.pf_launched = true;
        };
        const bool overlap_peers = peer_xmx_overlap_on();
        if (overlap_peers) {
            for (size_t pi = 0; pi < npeers; ++pi) launch_peer_pf(pi);
        }
        auto run_gpu_wave = [&](const std::vector<xe2::GroupedMoeItem>& h_items,
                                const std::vector<int32_t>& h_ptok,
                                const std::vector<int32_t>& h_tcnt,
                                const std::vector<int32_t>& h_tidx,
                                const std::vector<float>& h_tw,
                                int P_wave, bool accumulate) -> bool {
            if (P_wave <= 0 || h_items.empty()) return false;
            im_->ensure_pf_scratch(T, P_wave, D, F, d.gate_fmt, d.up_fmt, d.dn_fmt);
            const int nitems = static_cast<int>(h_items.size());
            h2d(im_->d_pf_items, h_items.data(), static_cast<size_t>(nitems) * sizeof(xe2::GroupedMoeItem));
            h2d(im_->d_pf_ptok, h_ptok.data(), static_cast<size_t>(P_wave) * sizeof(int32_t));
            h2d(im_->d_pf_tcnt, h_tcnt.data(), static_cast<size_t>(T) * sizeof(int32_t));
            h2d(im_->d_pf_tidx, h_tidx.data(), static_cast<size_t>(T) * 16 * sizeof(int32_t));
            Q().memcpy(im_->d_pf_tw, h_tw.data(), static_cast<size_t>(T) * 16 * sizeof(float)).wait();

            const int32_t* ptok_d = im_->d_pf_ptok;
            float* pf_z_d = im_->d_pf_z;
            Q().parallel_for(NR(P_wave, 256), [=](sycl::nd_item<1> it) {
                const int p = static_cast<int>(it.get_group(0));
                const int tok = ptok_d[p];
                const float* src = z_dev + static_cast<size_t>(tok) * D;
                float* dst = pf_z_d + static_cast<size_t>(p) * D;
                for (int k = static_cast<int>(it.get_local_id(0)); k < D; k += 256) dst[k] = src[k];
            });
            const bool ok = xe2::moe_prefill_grouped_mixed(Q(), d.gate_fmt, d.up_fmt, d.dn_fmt, im_->d_pf_items, nitems, P_wave,
                                                           im_->d_pf_z, im_->d_pf_h, im_->d_pf_u, im_->d_pf_y,
                                                           im_->d_pf_act, im_->pf_act_bytes, D, F, im_->swiglu_clamp);
            if (!ok) return false;
            const int32_t* tcnt_d = im_->d_pf_tcnt;
            const int32_t* tidx_d = im_->d_pf_tidx;
            const float* tw_d = im_->d_pf_tw;
            const float* pf_y_d = im_->d_pf_y;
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
            return true;
        };

        // Pass 1: VRAM-resident experts (0 PCIe traffic!)
        bool zout_inited = false;
        if (P_gpu > 0) {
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
                const size_t pg = (xe2::packed_bytes(d.gate_fmt, F, D) + 63) & ~size_t(63);
                const size_t pu = (xe2::packed_bytes(d.up_fmt, F, D) + 63) & ~size_t(63);
                const size_t pd = (xe2::packed_bytes(d.dn_fmt, D, F) + 63) & ~size_t(63);
                const size_t estride = pg + pu + pd;
                im_->ensure_pf_stage(static_cast<size_t>(kWave) * estride);
                std::atomic<uint64_t> ram_h{0}, ssd_h{0}, ssd_b{0};

                for (size_t w0 = 0; w0 < miss_exps.size(); w0 += kWave) {
                    const int wn = static_cast<int>(std::min<size_t>(kWave, miss_exps.size() - w0));
                    // Parallel read + Xe2-pack into pinned host staging slab (while previous GPU wave executes!)
                    std::atomic<int> next_i{0};
                    im_->pool.run([&](int) {
                        std::vector<uint8_t> gbuf, ubuf, dbuf;
                        for (;;) {
                            const int bi = next_i.fetch_add(1, std::memory_order_relaxed);
                            if (bi >= wn) break;
                            const int e = miss_exps[w0 + bi];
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
                            uint8_t* dst = im_->h_pf_stage + static_cast<size_t>(bi) * estride;
                            xe2::pack_weights_host(d.gate_fmt, gw, dst, F, D);
                            xe2::pack_weights_host(d.up_fmt, uw, dst + pg, F, D);
                            xe2::pack_weights_host(d.dn_fmt, dw, dst + pg + pu, D, F);
                        }
                    });
                    // Wait for prior GPU wave before overwriting d_pf_stage, then single coalesced pinned DMA -> GPU!
                    wait();
                    h2d(im_->d_pf_stage, im_->h_pf_stage, static_cast<size_t>(wn) * estride);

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
                        const uint8_t* base = im_->d_pf_stage + static_cast<size_t>(bi) * estride;
                        xe2::GroupedMoeItem it{};
                        it.gate = base;
                        it.up = base + pg;
                        it.down = base + pg + pu;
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
                    if (run_gpu_wave(w_items, w_ptok, w_tcnt, w_tidx, w_tw, P_wave, zout_inited)) {
                        zout_inited = true;
                    }
                }
                wait();
                im_->st.cpu_ram_hits += ram_h.load();
                im_->st.cpu_ssd_hits += ssd_h.load();
                im_->st.ssd_bytes += static_cast<double>(ssd_b.load());
            }
            if (!zout_inited) dzero(zout_dev, nz * sizeof(float));
            if (!overlap_peers) {
                for (size_t pi = 0; pi < npeers; ++pi) launch_peer_pf(pi);
            }
            for (size_t pi = 0; pi < npeers; ++pi) {
                auto& pr = im_->peers[pi];
                if (!pr.pf_launched) continue;
                pr.q->wait();
                if (!pr.p2p_ok) h2d(pr.d_pf_zpeer0, pr.h_pf_zout, nz * sizeof(float));
                Impl::add_dev(zout_dev, pr.d_pf_zpeer0, nz);
            }
            im_->st.gpu_seconds += wall_s() - tg0;
            return;
        }

        // Small prefill (17 <= T < 64): concurrently execute CPU misses alongside Pass 1 GPU + Peers!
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
                h2d(im_->d_pf_z, cpu_out, nz * sizeof(float));
                Impl::add_dev(zout_dev, im_->d_pf_z, nz);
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
        if (!overlap_peers) {
            for (size_t pi = 0; pi < npeers; ++pi) launch_peer_pf(pi);
        }
        for (size_t pi = 0; pi < npeers; ++pi) {
            auto& pr = im_->peers[pi];
            if (!pr.pf_launched) continue;
            pr.q->wait();
            if (!pr.p2p_ok) h2d(pr.d_pf_zpeer0, pr.h_pf_zout, nz * sizeof(float));
            Impl::add_dev(zout_dev, pr.d_pf_zpeer0, nz);
        }
        if (!zout_host_tmp && !cpu_jobs.empty()) wait();
        im_->st.gpu_seconds += wall_s() - tg0;
        return;
    }

    // Decode / Verify / Short-Prompt Path (T <= 16): split routed (token, expert) pairs into GPU 0 VRAM hits,
    // Peer GPU hits, and CPU misses (deterministic ascending expert_id).
    // CRITICAL: When VRAM slots hold Xe2-packed tiles (use_xe2 && layer_xe2_packable), chunk ANY 1 <= T <= 16
    // into <= 4-token Xe2 decode waves so moe_gguf_portable_mixed NEVER reads Xe2-packed tiles as raw GGUF!
    struct HitRec {
        int tok = 0;
        int exp = 0;
        int slot = 0;
        float weight = 0.0f;
    };
    std::vector<std::tuple<int, int, float>> cpu_jobs;
    std::vector<HitRec> gpu_hits;
    gpu_hits.reserve(static_cast<size_t>(std::min(T, 16)) * 16);

    const size_t npeers = im_->peers.size();
    std::vector<std::vector<HitRec>> peer_hits(npeers);
    for (size_t pi = 0; pi < npeers; ++pi) im_->peers[pi].dec_launched = false;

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
            ++im_->hit_cnt[key];
            im_->freq_score[key] += 1.0f;
            if (t == 0 && k < 16) im_->prev_hot_exp[static_cast<size_t>(moe_layer) * 16 + k] = e;
            const int si = im_->vram_map[key];
            const int po = im_->peer_owner[key];
            if (si >= 0 && T <= 16) {
                im_->slots[si].last_use = im_->step_clock;
                gpu_hits.push_back({t, e, si, w});
                ++im_->st.vram_hits;
            } else if (po >= 0 && T <= 16) {
                const int psi = im_->peer_slot[key];
                peer_hits[po].push_back({t, e, psi, w});
                ++im_->st.peer_vram_hits;
            } else {
                cpu_jobs.emplace_back(t, e, w);
            }
        }
    }

    const bool layer_packable = Impl::layer_xe2_packable(d);
    const xe2::ActKind g_ak = xe2::act_kind_for(d.gate_fmt);
    const xe2::ActKind u_ak = xe2::act_kind_for(d.up_fmt);
    const size_t g_astr = xe2::act_tok_stride(g_ak, D);
    const size_t u_astr = xe2::act_tok_stride(u_ak, D);

    // Helper: run 1 <= T <= 16 VRAM hits on Xe2-packed slots in <= 4-token waves (0-ULP invariant across T=1..16!)
    auto run_xe2_waves = [&](sycl::queue& q, const std::vector<HitRec>& hits,
                             const std::vector<Impl::VramSlot>& vslots,
                             xe2::MoeJob* h_jobs_buf, xe2::MoeJob* d_jobs_buf,
                             const float* z_in, uint8_t* d_act_g, uint8_t* d_act_u,
                             auto&& ensure_mix_fn, float*& d_mix_gu_ref,
                             uint8_t* d_h_act_buf, float* d_zout_buf) {
        struct WaveDesc { int off; int nj; int max_ntok; int t0; int tw; };
        WaveDesc waves[4];
        int nwaves = 0, total_jobs = 0;
        size_t max_mix_need = 0;

        for (int t0 = 0; t0 < T; t0 += xe2::kMaxTok) {
            const int tw = std::min(xe2::kMaxTok, T - t0);
            const int w_off = total_jobs;
            std::unordered_map<int, int> exp_to_j;
            int w_exp[64];
            int w_nj = 0;
            for (const auto& hr : hits) {
                if (hr.tok < t0 || hr.tok >= t0 + tw) continue;
                const int lt = hr.tok - t0;
                auto it = exp_to_j.find(hr.exp);
                if (it == exp_to_j.end()) {
                    const int ji = w_nj++;
                    exp_to_j[hr.exp] = ji;
                    w_exp[ji] = hr.exp;
                    xe2::MoeJob& jb = h_jobs_buf[w_off + ji];
                    jb = xe2::MoeJob{};
                    jb.gate = vslots[hr.slot].gate;
                    jb.up = vslots[hr.slot].up;
                    jb.down = vslots[hr.slot].down;
                    jb.ntok = 1;
                    jb.tok[0] = lt;
                    jb.p[0] = hr.weight;
                } else {
                    xe2::MoeJob& jb = h_jobs_buf[w_off + it->second];
                    const int pos = jb.ntok++;
                    jb.tok[pos] = lt;
                    jb.p[pos] = hr.weight;
                }
            }
            // Sort wave jobs by ascending expert_id for 0-ULP bit-exact Plain == DFly2.1 summation order!
            if (w_nj > 1) {
                int jord[64];
                std::iota(jord, jord + w_nj, 0);
                std::sort(jord, jord + w_nj, [&](int a, int b) { return w_exp[a] < w_exp[b]; });
                xe2::MoeJob sorted_w[64];
                for (int i = 0; i < w_nj; ++i) sorted_w[i] = h_jobs_buf[w_off + jord[i]];
                std::memcpy(h_jobs_buf + w_off, sorted_w, static_cast<size_t>(w_nj) * sizeof(xe2::MoeJob));
            }
            int w_max_ntok = 1;
            for (int i = 0; i < w_nj; ++i) w_max_ntok = std::max(w_max_ntok, h_jobs_buf[w_off + i].ntok);
            if (d.gate_fmt != d.up_fmt && w_nj > 0) {
                const int R_eff = std::max(w_max_ntok, tw);
                const int R = (R_eff <= 1) ? 1 : (R_eff <= 2) ? 2 : 4;
                max_mix_need = std::max(max_mix_need, static_cast<size_t>(2) * w_nj * R * F);
            }
            waves[nwaves++] = {w_off, w_nj, w_max_ntok, t0, tw};
            total_jobs += w_nj;
        }

        if (total_jobs > 0) {
            q.memcpy(d_jobs_buf, h_jobs_buf, static_cast<size_t>(total_jobs) * sizeof(xe2::MoeJob));
            xe2::quantize_act_tokens(q, g_ak, z_in, d_act_g, T, D);
            const uint8_t* act_u_ptr = d_act_g;
            if (u_ak != g_ak) {
                xe2::quantize_act_tokens(q, u_ak, z_in, d_act_u, T, D);
                act_u_ptr = d_act_u;
            }
            if (max_mix_need > 0) ensure_mix_fn(max_mix_need);
            for (int wi = 0; wi < nwaves; ++wi) {
                const auto& wv = waves[wi];
                float* z_dst = d_zout_buf + static_cast<size_t>(wv.t0) * D;
                if (wv.nj <= 0) {
                    q.memset(z_dst, 0, static_cast<size_t>(wv.tw) * D * sizeof(float));
                    continue;
                }
                const bool ok = xe2::moe_decode_fused_mixed(
                    q, d.gate_fmt, d.up_fmt, d.dn_fmt,
                    d_jobs_buf + wv.off, wv.nj, wv.max_ntok,
                    d_act_g + static_cast<size_t>(wv.t0) * g_astr,
                    act_u_ptr + static_cast<size_t>(wv.t0) * u_astr,
                    d_mix_gu_ref, d_h_act_buf, z_dst, wv.tw, D, F, im_->swiglu_clamp);
                if (!ok) {
                    std::fprintf(stderr, "[hy4-sycl] FATAL: xe2::moe_decode_fused_mixed failed on Xe2-packed VRAM slots (T=%d, wv.tw=%d, wv.nj=%d)\n",
                                 T, wv.tw, wv.nj);
                    std::abort();
                }
            }
        } else {
            q.memset(d_zout_buf, 0, static_cast<size_t>(T) * D * sizeof(float));
        }
    };

    // Launch Peer GPUs + GPU 0 VRAM hits asynchronously while CPU computes misses concurrently!
    const double tg0 = wall_s();
    bool any_peer_p2p = false;
    for (size_t pi = 0; pi < npeers; ++pi) {
        if (!peer_hits[pi].empty() && im_->peers[pi].p2p_ok) { any_peer_p2p = true; break; }
    }
    if (any_peer_p2p) wait();
    for (size_t pi = 0; pi < npeers; ++pi) {
        if (peer_hits[pi].empty()) continue;
        auto& pr = im_->peers[pi];
        sycl::queue& pq = *pr.q;
        if (pr.p2p_ok) pq.memcpy(pr.d_z, z_dev, nz * sizeof(float));
        else pq.memcpy(pr.d_z, z_host, nz * sizeof(float));
        bool p_ran = false;
        if (pr.use_xe2 && layer_packable) {
            // Peer slots hold Xe2-packed tiles: NEVER fall through to raw portable kernel!
            run_xe2_waves(pq, peer_hits[pi], pr.slots, pr.h_jobs, pr.d_jobs,
                          pr.d_z, pr.d_act_in, pr.d_act_in_u,
                          [&](size_t need) { pr.ensure_mixed_dec_tmp(need); }, pr.d_mix_gu,
                          pr.d_h_act, pr.d_zout);
            p_ran = true;
        } else {
            const int np = static_cast<int>(peer_hits[pi].size());
            for (int i = 0; i < np; ++i) {
                const auto& hr = peer_hits[pi][i];
                pr.h_ppairs[i] = {pr.slots[hr.slot].gate, pr.slots[hr.slot].up, pr.slots[hr.slot].down, hr.tok, hr.weight};
            }
            pq.memcpy(pr.d_ppairs, pr.h_ppairs, static_cast<size_t>(np) * sizeof(gguf_kern::PortableMoePair));
            p_ran = gguf_kern::moe_gguf_portable_mixed(d.gate_fmt, d.up_fmt, d.dn_fmt, pr.d_ppairs, np,
                                                       pr.d_z, pr.d_gmid_f, pr.d_hmid_f, pr.d_zout, T, D, F, im_->swiglu_clamp, pq);
        }
        if (p_ran) {
            if (pr.p2p_ok) pq.memcpy(pr.d_zpeer0, pr.d_zout, nz * sizeof(float));
            else pq.memcpy(pr.h_zout, pr.d_zout, nz * sizeof(float));
            pr.dec_launched = true;
        }
    }

    bool gpu_ran = false;
    if (!gpu_hits.empty()) {
        if (im_->use_xe2 && layer_packable) {
            // GPU 0 slots hold Xe2-packed tiles: NEVER fall through to raw portable kernel!
            run_xe2_waves(Q(), gpu_hits, im_->slots, im_->h_jobs, im_->d_jobs,
                          z_dev, im_->d_act_in, im_->d_act_in_u,
                          [&](size_t need) { im_->ensure_mixed_dec_tmp(need); }, im_->d_mix_gu,
                          im_->d_h_act, im_->d_zout_gpu);
            gpu_ran = true;
        } else {
            const int np = static_cast<int>(gpu_hits.size());
            for (int i = 0; i < np; ++i) {
                const auto& hr = gpu_hits[i];
                im_->h_ppairs[i] = {im_->slots[hr.slot].gate, im_->slots[hr.slot].up, im_->slots[hr.slot].down, hr.tok, hr.weight};
            }
            h2d(im_->d_ppairs, im_->h_ppairs, static_cast<size_t>(np) * sizeof(gguf_kern::PortableMoePair));
            gpu_ran = gguf_kern::moe_gguf_portable_mixed(d.gate_fmt, d.up_fmt, d.dn_fmt, im_->d_ppairs, np,
                                                         z_dev, im_->d_gmid_f, im_->d_hmid_f, im_->d_zout_gpu, T, D, F, im_->swiglu_clamp);
        }
    }

    // On restricted-RAM rigs with Tier-4 cold SSD experts, issue non-blocking next-layer SSD read hints
    // for the previously routed hot experts of layer `moe_layer + 1` while GPU + CPU compute this layer!
    if (im_->n_ssd > 0 && moe_layer + 1 < static_cast<int>(im_->layers.size())) {
        const int next_l = moe_layer + 1;
        const auto& nd = im_->layers[next_l];
        for (int k = 0; k < 16; ++k) {
            const int pe = im_->prev_hot_exp[static_cast<size_t>(next_l) * 16 + k];
            if (pe < 0 || pe >= Impl::NE) continue;
            const size_t pk = static_cast<size_t>(next_l) * Impl::NE + pe;
            if (im_->vram_map[pk] >= 0 || im_->peer_owner[pk] >= 0 || im_->ram_map[pk].gate != nullptr) continue;
            im_->file.advise_willneed(nd.gate_off + static_cast<uint64_t>(pe) * nd.gate_exp_bytes, nd.gate_exp_bytes);
            im_->file.advise_willneed(nd.up_off + static_cast<uint64_t>(pe) * nd.up_exp_bytes, nd.up_exp_bytes);
            im_->file.advise_willneed(nd.down_off + static_cast<uint64_t>(pe) * nd.down_exp_bytes, nd.down_exp_bytes);
        }
    }

    // Execute CPU misses in parallel with GPU queue + Peer queues!
    std::vector<float> cpu_tmp_vec;
    float* cpu_out = zout_host_tmp;
    if (!cpu_out && !cpu_jobs.empty()) {
        cpu_tmp_vec.resize(nz);
        cpu_out = cpu_tmp_vec.data();
    }
    if (!cpu_jobs.empty()) {
        im_->run_cpu_misses(moe_layer, T, z_host, cpu_jobs, cpu_out);
    }

    // Combine GPU 0 hits + Peer GPU hits + CPU misses into zout_dev in deterministic order
    bool z_has = false;
    if (gpu_ran) {
        d2d(zout_dev, im_->d_zout_gpu, nz * sizeof(float));
        z_has = true;
    }
    for (size_t pi = 0; pi < npeers; ++pi) {
        auto& pr = im_->peers[pi];
        if (!pr.dec_launched) continue;
        pr.q->wait();
        if (!pr.p2p_ok) h2d(pr.d_zpeer0, pr.h_zout, nz * sizeof(float));
        if (z_has) Impl::add_dev(zout_dev, pr.d_zpeer0, nz);
        else { d2d(zout_dev, pr.d_zpeer0, nz * sizeof(float)); z_has = true; }
    }
    if (!cpu_jobs.empty()) {
        if (z_has) {
            h2d(im_->d_zout_gpu, cpu_out, nz * sizeof(float));
            Impl::add_dev(zout_dev, im_->d_zout_gpu, nz);
        } else {
            h2d(zout_dev, cpu_out, nz * sizeof(float));
            z_has = true;
        }
    }
    if (!z_has) dzero(zout_dev, nz * sizeof(float));
    im_->st.gpu_seconds += wall_s() - tg0;
}

void SyGgufExperts::commit_adapt(int n_committed, int next_pos) {
    (void)next_pos;
    if (!im_->adaptive_vram || im_->slots.empty() || n_committed <= 0) return;
    im_->step_clock += static_cast<uint32_t>(n_committed);
    // Deterministic between-step frequency-weighted recency (LFU-decay + LRU) promotion every 16 committed tokens!
    if ((im_->step_clock & 15u) != 0u) return;

    const int NL = static_cast<int>(im_->layers.size());
    std::vector<uint8_t> gbuf, ubuf, dbuf, pack_tmp;
    int promoted = 0;
    for (int L = 0; L < NL && promoted < 16; ++L) {
        // Pick hottest non-VRAM expert (prefers RAM-resident; also allows hot SSD experts on restricted-RAM rigs!)
        int best_e = -1;
        float best_score = 2.0f;
        for (int e = 0; e < Impl::NE; ++e) {
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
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
        if (victim >= 0 && best_score > worst_ret * 1.5f &&
            im_->load_raw_expert_host(L, best_e, gbuf, ubuf, dbuf)) {
            im_->upload_to_slot(victim, L, best_e, gbuf.data(), ubuf.data(), dbuf.data(), pack_tmp);
            ++im_->st.promotions;
            ++promoted;
        }
    }
    // Gentle exponential decay so Zipf hot experts stay pinned while adapting smoothly to topic shifts
    for (auto& c : im_->hit_cnt) c >>= 1;
    for (auto& f : im_->freq_score) f *= 0.875f;
}

const GgufExpertStats& SyGgufExperts::stats() const { return im_->st; }
void SyGgufExperts::reset_stats() { im_->st = GgufExpertStats{}; }

}  // namespace hy4s
