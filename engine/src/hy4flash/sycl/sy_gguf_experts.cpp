// SPDX-License-Identifier: MIT
// sy_gguf_experts.cpp - Whole-PC 4-Tier Native GGUF MoE Expert Pool for Hy4.1-Flash on Intel Arc SYCL.
// Uses cleanroom strata::quant (AVX-512 VNNI / AVX2 / scalar) for CPU misses & Xe2 GRF128 ESIMD XMX DPAS
// (with portable SG32 Alchemist fallback) for hot VRAM experts and grouped prefill!

#include "sy_gguf_experts.hpp"
#include "sy_dfly_v3_turbo.hpp"
#include "sy_esimd_moe_decode_v3.dp.hpp"
#include "sy_esimd_moe_v2.dp.hpp"
#include "sy_gguf_portable.h"
#include "sy_l0_copy_engine.hpp"
#include "sy_xe2_esimd.hpp"

#include "strata/core/async_promo.hpp"
#include "strata/hy4flash_gguf/expert_mask.hpp"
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
#include <future>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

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
        // Respect Windows WDDM/DXGI commit & pin ceiling (~80% of available physical AND commit pagefile)
        const uint64_t phys_cap = static_cast<uint64_t>(static_cast<double>(ms.ullAvailPhys) * 0.80);
        const uint64_t commit_cap = static_cast<uint64_t>(static_cast<double>(ms.ullAvailPageFile) * 0.80);
        return std::min(phys_cap, commit_cap);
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

#ifdef _WIN32
// Thread-local reusable Windows manual-reset event so PosFile::read_at avoids per-read CreateEventA/CloseHandle syscalls.
struct ThreadLocalEvent {
    HANDLE ev = nullptr;
    HANDLE get() {
        if (!ev) ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        return ev;
    }
    ~ThreadLocalEvent() {
        if (ev) { CloseHandle(ev); ev = nullptr; }
    }
};
#endif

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
        static thread_local ThreadLocalEvent tls_ev;
        HANDLE ev = tls_ev.get();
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
            if (!ok || got == 0) return false;
            done += got;
        }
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

// I11: Persistent low-latency CPU thread pool with atomic-epoch active spin-wait (sleeps cleanly after idle!)
// Eliminates 18-27 OS futex/SRW wakeups per token between MoE layers while keeping idle CPU at 0.0%.
struct CpuPool {
    std::vector<std::thread> workers;
    std::mutex run_mu;
    std::mutex mu;
    std::mutex mu_done;
    std::condition_variable cv_work, cv_done;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> pending{0};
    std::atomic<int> sleeping_workers{0};
    std::atomic<uint64_t> spin_wakes{0};
    std::atomic<uint64_t> sleep_wakes{0};
    int spin_us = 3000;  // Default 3,000 us active spin between layers (tuned on B70, sleeps to 0% idle after!)
    std::function<void(int)> task;

    static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void start(int n) {
        if (!workers.empty()) return;
        if (const char* env_sp = std::getenv("HY4S_CPU_SPIN_US")) {
            spin_us = std::max(0, std::atoi(env_sp));
        }
        const int nw = std::max(1, n);
        workers.reserve(nw);
        for (int i = 0; i < nw; ++i) {
            workers.emplace_back([this, i] {
                uint64_t my_epoch = 0;
                for (;;) {
                    uint64_t e = epoch.load(std::memory_order_acquire);
                    if (e == my_epoch) {
                        bool got_spin = false;
                        if (spin_us > 0) {
                            const auto t_start = std::chrono::steady_clock::now();
                            uint32_t iters = 0;
                            for (;;) {
                                if (stop.load(std::memory_order_acquire)) return;
                                e = epoch.load(std::memory_order_acquire);
                                if (e != my_epoch) { got_spin = true; break; }
                                cpu_relax();
                                if ((++iters & 127u) == 0u) {
                                    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t_start).count();
                                    if (elapsed_us >= spin_us) break;
                                }
                            }
                        }
                        if (got_spin) {
                            spin_wakes.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                            e = epoch.load(std::memory_order_seq_cst);
                            if (e == my_epoch && !stop.load(std::memory_order_acquire)) {
                                std::unique_lock<std::mutex> lk(mu);
                                cv_work.wait(lk, [&] {
                                    return stop.load(std::memory_order_acquire) ||
                                           epoch.load(std::memory_order_acquire) != my_epoch;
                                });
                            }
                            sleeping_workers.fetch_sub(1, std::memory_order_seq_cst);
                            if (stop.load(std::memory_order_acquire)) return;
                            e = epoch.load(std::memory_order_acquire);
                            sleep_wakes.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        spin_wakes.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (stop.load(std::memory_order_acquire)) return;
                    my_epoch = e;
                    task(i);
                    if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mu_done);
                        cv_done.notify_one();
                    }
                }
            });
        }
    }
    void run(std::function<void(int)> fn) {
        if (workers.size() <= 1) { fn(0); return; }
        std::lock_guard<std::mutex> rlk(run_mu);
        task = std::move(fn);
        pending.store(static_cast<int>(workers.size()), std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_all();
        }
        uint32_t spins = 0;
        while (pending.load(std::memory_order_acquire) > 0) {
            cpu_relax();
            if (++spins >= 16384u) {
                std::unique_lock<std::mutex> lk(mu_done);
                cv_done.wait(lk, [&] { return pending.load(std::memory_order_acquire) == 0; });
                break;
            }
        }
    }
    ~CpuPool() {
        stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu);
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

bool gguf_cpu_expert_eval_row_split(int gate_fmt, int up_fmt, int dn_fmt,
                                    const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                                    const float* x_in, float* y_out,
                                    int dim, int ff, int splits, float swiglu_clamp) {
    if (!gate_w || !up_w || !down_w || !x_in || !y_out || dim <= 0 || ff <= 0) return false;
    splits = std::max(1, splits);
    const size_t rb_g = gguf_row_bytes(gate_fmt, dim);
    const size_t rb_u = gguf_row_bytes(up_fmt, dim);
    const size_t rb_dn = gguf_row_bytes(dn_fmt, ff);
#if defined(HY4S_HAVE_FUSED_GU_CPU)
    namespace fv2 = strata::hy4_flash::cpu::fused_v2;
    namespace orows = strata::hy4_flash::cpu::own_rows;
    const int gt = turbo_v3::sycl_fmt_to_gguf_type_v3(gate_fmt);
    const int ut = turbo_v3::sycl_fmt_to_gguf_type_v3(up_fmt);
    const int dt = turbo_v3::sycl_fmt_to_gguf_type_v3(dn_fmt);
    auto ok_t = [](int t) { return fv2::has_fused_simd(t) || orows::type_supported(t); };
    if (ok_t(gt) && ok_t(ut) && ok_t(dt) && (dim & 31) == 0 && (ff & 31) == 0 &&
        ((ff / 32) % splits) == 0 && ((dim / 32) % splits) == 0) {
        std::vector<uint8_t> act_buf;
        std::vector<const void*> act_ptrs;
        if (turbo_v3::quantize_tokens_rule_e_v3(x_in, 1, dim, act_buf, act_ptrs)) {
            std::vector<uint8_t> hq_buf(strata::hy4_flash::own::act_row_bytes(ff));
            void* hq_p = hq_buf.data();
            const void* hq_cp = hq_buf.data();
            const int ff_step = ff / splits;
            for (int s = 0; s < splits; ++s) {
                fv2::fused_gu_swiglu_quant_rows(gt, gate_w, rb_g, ut, up_w, rb_u, dim, swiglu_clamp,
                                                act_ptrs.data(), 1, s * ff_step, (s + 1) * ff_step, &hq_p, nullptr);
            }
            const int dim_step = dim / splits;
            float* out_p = y_out;
            for (int s = 0; s < splits; ++s) {
                fv2::fused_down_rows(dt, down_w, rb_dn, ff, &hq_cp, 1, s * dim_step, (s + 1) * dim_step, &out_p);
            }
            return true;
        }
    }
#endif
    std::vector<uint8_t> act_g, act_u, act_dn;
    cpu_quantize_act(gate_fmt, x_in, dim, act_g);
    const void* act_u_ptr = act_g.data();
    if (up_fmt != gate_fmt) {
        cpu_quantize_act(up_fmt, x_in, dim, act_u);
        act_u_ptr = act_u.data();
    }
    std::vector<float> g(ff), u(ff), h(ff);
    const int ff_step = std::max(1, (ff + splits - 1) / splits);
    for (int r0 = 0; r0 < ff; r0 += ff_step) {
        const int r1 = std::min(ff, r0 + ff_step);
        cpu_dot_rows(gate_fmt, gate_w, rb_g, dim, x_in, act_g.data(), g.data(), r0, r1);
        cpu_dot_rows(up_fmt, up_w, rb_u, dim, x_in, act_u_ptr, u.data(), r0, r1);
        for (int i = r0; i < r1; ++i) h[i] = clamped_swiglu_scalar(g[i], u[i], swiglu_clamp);
    }
    cpu_quantize_act(dn_fmt, h.data(), ff, act_dn);
    const int dim_step = std::max(1, (dim + splits - 1) / splits);
    for (int r0 = 0; r0 < dim; r0 += dim_step) {
        const int r1 = std::min(dim, r0 + dim_step);
        cpu_dot_rows(dn_fmt, down_w, rb_dn, ff, h.data(), act_dn.data(), y_out, r0, r1);
    }
    return true;
}

struct SyGgufExperts::Impl {
    static constexpr int NL = 41;
    static constexpr int NE = 512;
    static constexpr int kPfWave = 32;

    std::vector<GgufExpertLayerDesc> layers;
    std::string shard1_path;
    PosFile file;
    float swiglu_clamp = 10.0f;
    bool use_xe2 = false;
    bool ram_prepack_on = false;
    bool compact_slots_on = true;
    bool pingpong_on = false;
    bool queue_has_events = true;
    int nth = 8;
    bool ready = false;
    std::string isa_name = "scalar";

    // Per-layer exact (64-byte aligned) slot sizes for compact mixed-quant VRAM & RAM pools
    std::vector<size_t> layer_pg, layer_pu, layer_pd, layer_pstride;
    std::vector<uint8_t> layer_raw_v2;  // [NL]: 1 iff raw-GGUF ESIMD MoE v2 active (ZERO packing bloat!)
    std::vector<uint8_t> layer_dec_v3;  // [NL]: 1 iff B2.2 MT=1 K-split raw-GGUF decode v3 active!
    int n_raw_v2_layers = 0;
    int n_dec_v3_layers = 0;
    size_t max_estride = 0;
    size_t max_raw_estride = 0;

    // Wave-B V2/V3: Level Zero V2 Hardware Copy Engine + Streaming Ring + Raw-GGUF ESIMD Workspaces + GPU Table
    l0v2::L0CopyEngine l0_ce;
    l0v2::ExpertStreamRing stream_ring;
    xe2_v2::MoeV2Workspace ws_v2_dec;   // Preallocated ONCE at init; NEVER reallocated (command_graph safe!)
    xe2_v2::MoeV2Workspace ws_v2_pf;    // Prefill & Layer-Major superchunk workspace (eliminates 805 MiB d_pf_z/d_pf_h!)
    xe2_v3::MoeDecodeV3Workspace ws_v3_dec;  // B2.2 MT=1 K-split decode/verify workspace (command_graph safe!)
    turbo_v3::SyclDirectSsdReaderV3 direct_ssd;  // B2.4 Win32 IOCP / Linux O_DIRECT Tier-4 reader + page-cache eviction
    v3::VasyncUsmHostPool usm_host_pool;         // B2.3 USM host-pinned zero-sync pool (<=38% Windows WDDM ceiling)
    l0v2::ExpertPtrTriple* d_exp_tbl = nullptr;  // [NL * NE] GPU resident expert table
    std::vector<l0v2::ExpertPtrTriple> h_exp_tbl;
    std::vector<int32_t> layer_vram_cnt;         // [NL] Tier-1 VRAM expert count per layer
    std::vector<int32_t> layer_gpu_acc_cnt;      // [NL] Tier-1 VRAM + Tier-3 USM pinned count per layer
    std::vector<uint8_t> layer_full_vram_flag;   // [NL] 1 if 100% active experts in Tier-1 VRAM
    std::vector<uint8_t> layer_vasync_on;        // [NL] 1 if 100% active experts in VRAM+USM (zero-sync GPU verify!)
    int n_full_vram_layers = 0;
    int n_vasync_layers = 0;
    int n_usm_pinned = 0;
    bool hybrid_packer_on = true;
    bool vasync_on = false;
    l0v2::MoeJobV2* d_jobs_v2 = nullptr;         // [16 * 16]
    l0v2::MoeJobV2* h_jobs_v2 = nullptr;         // [16 * 16]
    int32_t* d_njobs_v2 = nullptr;               // [4]
    xe2_v2::RawMoeItem* d_v2_items = nullptr;    // [NE]
    xe2_v2::RawMoeItem* h_v2_items[2] = {nullptr, nullptr};
    float* d_zout_ram_tmp = nullptr;             // [16 * 1536] for Q1_0 RAM-ring decode misses

    // ARCH-12: Prompt-warmed heat seeding, cooldown anti-thrash, async zero-stall Copy Engine promotion, & opt-in mask
    std::vector<int32_t> prefill_hits;           // [NL * NE]
    int64_t prefill_tokens_acc = 0;
    std::vector<uint64_t> total_hit_cnt;         // [NL * NE] non-decayed lifetime hits (--expert-stats-out)
    strata::core::async_promo::CooldownTracker cooldown;
    struct PendingPromo {
        int slot = -1;
        int L = -1;
        int e = -1;
        int old_e = -1;            // I2: evicted VRAM expert to preserve in RAM
        int evict_buf_idx = -1;    // I2: slot index inside h_evict_buf holding D2H copy of old_e
        int ram_donor_e = -1;      // I2: expert whose RAM slot is vacated for old_e
        uint8_t* evict_ram_g = nullptr;
        uint8_t* evict_ram_u = nullptr;
        uint8_t* evict_ram_d = nullptr;
        bool from_ssd_promo = false;
        sycl::event ev_copy{};
    };
    std::vector<PendingPromo> pending_promos;
    std::vector<uint8_t> slot_inflight;          // [slots.size()]
    uint8_t* h_promo_buf = nullptr;              // pinned host staging for up to 32 concurrent async promos
    uint8_t* h_evict_buf = nullptr;              // I2: pinned host staging for D2H evicted VRAM experts -> RAM
    size_t promo_stride = 0;
    int promo_cap = 0;
    strata::hy4_flash::ExpertMask emask;         // opt-in non-destructive expert mask (inactive = 0-ULP stock!)

    // I17: Thread-safe SSD read error tracking (never silently feed corrupt weights!)
    std::atomic<uint64_t> ssd_read_errors{0};
    mutable std::mutex io_err_mu;
    std::string last_io_err;

    void record_ssd_read_error(int L, int e, uint64_t off, size_t bytes, const char* where) {
        const uint64_t n = ssd_read_errors.fetch_add(1, std::memory_order_relaxed) + 1;
        char buf[256];
        std::snprintf(buf, sizeof buf, "SSD read failed in %s (layer=%d expert=%d off=%llu bytes=%zu)",
                      where ? where : "gguf-experts", L, e,
                      static_cast<unsigned long long>(off), bytes);
        if (n <= 8) {
            std::fprintf(stderr, "[gguf-experts] ERR io: %s\n", buf);
        }
        std::lock_guard<std::mutex> lk(io_err_mu);
        if (last_io_err.empty()) last_io_err = buf;
    }

    // Tier 1: Hot VRAM slabs (each <= slab_mb MiB, 64-byte aligned compact per-layer expert slots)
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
        int capacity_layer = -1;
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
            if (P > pf_max_pairs || !d_pf_items || !d_pf_z || !d_pf_h) {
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

    // Tier 3: Host RAM resident expert arena (Xe2 pre-packed ONCE at load on Xe2; raw GGUF on portable)
    struct RamLoc {
        uint8_t* gate = nullptr;
        uint8_t* up = nullptr;
        uint8_t* down = nullptr;
        bool is_packed = false;
    };
    std::vector<std::vector<uint8_t>> ram_chunks;
    std::vector<RamLoc> ram_map;     // [NL * NE] -> nullptr if on SSD only
    size_t ram_bytes_total = 0;
    int n_ram = 0, n_ram_prepacked = 0, n_ssd = 0;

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
    // True 2-slot ping-pong staging buffers (2 x 32-expert waves = 64 slots contiguous) + 2 pinned metadata slots
    uint8_t* d_pf_stage = nullptr;
    uint8_t* h_pf_stage = nullptr;
    size_t pf_slot_stride = 0;
    size_t pf_stage_bytes = 0;
    xe2::GroupedMoeItem* d_pf_items = nullptr;
    int32_t* d_pf_ptok = nullptr;
    int32_t* d_pf_tcnt = nullptr;
    int32_t* d_pf_tidx = nullptr;
    float* d_pf_tw = nullptr;
    xe2::GroupedMoeItem* h_pf_items[2] = {nullptr, nullptr};
    int32_t* h_pf_ptok[2] = {nullptr, nullptr};
    int32_t* h_pf_tcnt[2] = {nullptr, nullptr};
    int32_t* h_pf_tidx[2] = {nullptr, nullptr};
    float* h_pf_tw[2] = {nullptr, nullptr};
    sycl::event pf_h2d_ev[2];
    bool pf_h2d_busy[2] = {false, false};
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

    // Async Layer L+1 cold-expert Copy Engine prefetch state (overlaps cold H2D under Layer L->L+1 dense attention!)
    struct LayerColdPrefetch {
        int layer = -1;
        std::vector<int> exp_ids;
        std::vector<int> ring_slots;
        std::vector<int> exp_to_slot;  // [NE] -> ring_slot or -1
        uint64_t ram_exps = 0;
        uint64_t ssd_exps = 0;
        uint64_t ssd_bytes = 0;
        std::future<void> fut;
        bool active = false;
    };
    LayerColdPrefetch next_pf;

    void cancel_or_drain_layer_prefetch() {
        if (!next_pf.active) return;
        if (next_pf.fut.valid()) {
            try { next_pf.fut.wait(); } catch (...) {}
        }
        if (!next_pf.ring_slots.empty() && stream_ring.active()) {
            sycl::event ev = Q().ext_oneapi_submit_barrier();
            stream_ring.mark_wave_consumed(next_pf.ring_slots.data(),
                                           static_cast<int>(next_pf.ring_slots.size()), ev);
        }
        next_pf.active = false;
        next_pf.layer = -1;
        next_pf.exp_ids.clear();
        next_pf.ring_slots.clear();
        next_pf.exp_to_slot.clear();
    }

    ~Impl() {
        cancel_or_drain_layer_prefetch();
        for (auto& pp : pending_promos) {
            try { pp.ev_copy.wait(); } catch (...) {}
        }
        pending_promos.clear();
        stream_ring.release();
        l0_ce.shutdown();
        direct_ssd.close();
        try {
            ws_v3_dec.release(Q());
            ws_v2_dec.release(Q());
            ws_v2_pf.release(Q());
            usm_host_pool.release();
        } catch (...) {}
        if (d_exp_tbl) dfree(d_exp_tbl);
        if (d_jobs_v2) dfree(d_jobs_v2);
        if (h_jobs_v2) dfree(h_jobs_v2);
        if (d_njobs_v2) dfree(d_njobs_v2);
        if (d_v2_items) dfree(d_v2_items);
        for (int s = 0; s < 2; ++s) {
            if (h_v2_items[s]) dfree(h_v2_items[s]);
        }
        if (d_zout_ram_tmp) dfree(d_zout_ram_tmp);
        if (h_promo_buf) dfree(h_promo_buf);
        if (h_evict_buf) dfree(h_evict_buf);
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
        for (int s = 0; s < 2; ++s) {
            if (h_pf_items[s]) dfree(h_pf_items[s]);
            if (h_pf_ptok[s]) dfree(h_pf_ptok[s]);
            if (h_pf_tcnt[s]) dfree(h_pf_tcnt[s]);
            if (h_pf_tidx[s]) dfree(h_pf_tidx[s]);
            if (h_pf_tw[s]) dfree(h_pf_tw[s]);
        }
        if (d_pf_z) dfree(d_pf_z);
        if (d_pf_h) dfree(d_pf_h);
        if (d_pf_u) dfree(d_pf_u);
        if (d_pf_y) dfree(d_pf_y);
        if (d_pf_act) dfree(d_pf_act);
    }

    void wait_pf_slot(int s) {
        if (!pf_h2d_busy[s]) return;
        if (queue_has_events) pf_h2d_ev[s].wait();
        else wait();
        pf_h2d_busy[s] = false;
    }

    void wait_pf_all() {
        if (!pf_h2d_busy[0] && !pf_h2d_busy[1]) return;
        if (queue_has_events) {
            if (pf_h2d_busy[0]) pf_h2d_ev[0].wait();
            if (pf_h2d_busy[1]) pf_h2d_ev[1].wait();
        } else {
            wait();
        }
        pf_h2d_busy[0] = pf_h2d_busy[1] = false;
    }

    void ensure_mixed_dec_tmp(size_t need_floats) {
        if (need_floats <= mix_cap) return;
        wait();
        pf_h2d_busy[0] = pf_h2d_busy[1] = false;
        if (d_mix_gu) dfree(d_mix_gu);
        mix_cap = std::max(need_floats, static_cast<size_t>(512) * 1536);
        d_mix_gu = dalloc<float>(mix_cap);
    }

    void ensure_pf_stage(size_t slot_bytes) {
        const size_t aligned_slot = (slot_bytes + 63) & ~size_t(63);
        const size_t total_need = aligned_slot * 2;
        if (aligned_slot <= pf_slot_stride && total_need <= pf_stage_bytes && d_pf_stage && h_pf_stage) return;
        wait();
        pf_h2d_busy[0] = pf_h2d_busy[1] = false;
        if (d_pf_stage) dfree(d_pf_stage);
        if (h_pf_stage) dfree(h_pf_stage);
        pf_slot_stride = aligned_slot;
        pf_stage_bytes = total_need;
        d_pf_stage = dalloc<uint8_t>(pf_stage_bytes);
        h_pf_stage = halloc<uint8_t>(pf_stage_bytes);
    }

    void ensure_pf_scratch(int T, int P, int D, int F, int gate_fmt, int up_fmt, int dn_fmt) {
        const size_t need_act = std::max({
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(gate_fmt), D),
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(up_fmt), D),
            static_cast<size_t>(P) * xe2::act_tok_stride(xe2::act_kind_for(dn_fmt), F)
        });
        if (P > pf_max_pairs || !d_pf_items || !d_pf_z || !d_pf_h || !h_pf_items[0]) {
            wait();
            pf_h2d_busy[0] = pf_h2d_busy[1] = false;
            if (d_pf_items) dfree(d_pf_items);
            if (d_pf_ptok) dfree(d_pf_ptok);
            for (int s = 0; s < 2; ++s) {
                if (h_pf_items[s]) dfree(h_pf_items[s]);
                if (h_pf_ptok[s]) dfree(h_pf_ptok[s]);
            }
            if (d_pf_z) dfree(d_pf_z);
            if (d_pf_h) dfree(d_pf_h);
            if (d_pf_u) { dfree(d_pf_u); d_pf_u = nullptr; }
            if (d_pf_y) dfree(d_pf_y);
            pf_max_pairs = std::max(P, 2048);
            d_pf_items = dalloc<xe2::GroupedMoeItem>(Impl::NE);
            d_pf_ptok = dalloc<int32_t>(pf_max_pairs);
            for (int s = 0; s < 2; ++s) {
                h_pf_items[s] = halloc<xe2::GroupedMoeItem>(Impl::NE);
                h_pf_ptok[s] = halloc<int32_t>(pf_max_pairs);
            }
            d_pf_z = dalloc<float>(static_cast<size_t>(pf_max_pairs) * D);
            d_pf_h = dalloc<float>(static_cast<size_t>(pf_max_pairs) * F);
            d_pf_y = dalloc<float>(static_cast<size_t>(pf_max_pairs) * D);
        }
        if (gate_fmt != up_fmt && !d_pf_u) {
            d_pf_u = dalloc<float>(static_cast<size_t>(pf_max_pairs) * F);
        }
        if (T > pf_max_tok) {
            wait();
            pf_h2d_busy[0] = pf_h2d_busy[1] = false;
            if (d_pf_tcnt) dfree(d_pf_tcnt);
            if (d_pf_tidx) dfree(d_pf_tidx);
            if (d_pf_tw) dfree(d_pf_tw);
            for (int s = 0; s < 2; ++s) {
                if (h_pf_tcnt[s]) dfree(h_pf_tcnt[s]);
                if (h_pf_tidx[s]) dfree(h_pf_tidx[s]);
                if (h_pf_tw[s]) dfree(h_pf_tw[s]);
            }
            pf_max_tok = std::max(T, 1024);
            d_pf_tcnt = dalloc<int32_t>(pf_max_tok);
            d_pf_tidx = dalloc<int32_t>(static_cast<size_t>(pf_max_tok) * 16);
            d_pf_tw = dalloc<float>(static_cast<size_t>(pf_max_tok) * 16);
            for (int s = 0; s < 2; ++s) {
                h_pf_tcnt[s] = halloc<int32_t>(pf_max_tok);
                h_pf_tidx[s] = halloc<int32_t>(static_cast<size_t>(pf_max_tok) * 16);
                h_pf_tw[s] = halloc<float>(static_cast<size_t>(pf_max_tok) * 16);
            }
        }
        if (need_act > pf_act_bytes) {
            wait();
            pf_h2d_busy[0] = pf_h2d_busy[1] = false;
            if (d_pf_act) dfree(d_pf_act);
            pf_act_bytes = std::max(need_act, static_cast<size_t>(16u << 20));
            d_pf_act = dalloc<uint8_t>(pf_act_bytes);
        }
    }

    // Lightweight V2 prefill metadata + output scratch (NEVER allocates Stage-1's 805 MiB d_pf_z/d_pf_h!).
    void ensure_v2_pf_meta(int T, int P, int D) {
        if (P > pf_max_pairs || !d_pf_ptok || !d_pf_y) {
            wait();
            pf_h2d_busy[0] = pf_h2d_busy[1] = false;
            if (d_pf_ptok) dfree(d_pf_ptok);
            for (int s = 0; s < 2; ++s) {
                if (h_pf_ptok[s]) dfree(h_pf_ptok[s]);
            }
            if (d_pf_y) dfree(d_pf_y);
            pf_max_pairs = std::max(P, 2048);
            d_pf_ptok = dalloc<int32_t>(pf_max_pairs);
            for (int s = 0; s < 2; ++s) {
                h_pf_ptok[s] = halloc<int32_t>(pf_max_pairs);
            }
            d_pf_y = dalloc<float>(static_cast<size_t>(pf_max_pairs) * D);
        }
        if (T > pf_max_tok) {
            wait();
            pf_h2d_busy[0] = pf_h2d_busy[1] = false;
            if (d_pf_tcnt) dfree(d_pf_tcnt);
            if (d_pf_tidx) dfree(d_pf_tidx);
            if (d_pf_tw) dfree(d_pf_tw);
            for (int s = 0; s < 2; ++s) {
                if (h_pf_tcnt[s]) dfree(h_pf_tcnt[s]);
                if (h_pf_tidx[s]) dfree(h_pf_tidx[s]);
                if (h_pf_tw[s]) dfree(h_pf_tw[s]);
            }
            pf_max_tok = std::max(T, 1024);
            d_pf_tcnt = dalloc<int32_t>(pf_max_tok);
            d_pf_tidx = dalloc<int32_t>(static_cast<size_t>(pf_max_tok) * 16);
            d_pf_tw = dalloc<float>(static_cast<size_t>(pf_max_tok) * 16);
            for (int s = 0; s < 2; ++s) {
                h_pf_tcnt[s] = halloc<int32_t>(pf_max_tok);
                h_pf_tidx[s] = halloc<int32_t>(static_cast<size_t>(pf_max_tok) * 16);
                h_pf_tw[s] = halloc<float>(static_cast<size_t>(pf_max_tok) * 16);
            }
        }
    }

    static bool layer_xe2_packable(const GgufExpertLayerDesc& d) {
        return xe2::pack_supported(d.gate_fmt, d.dim) &&
               xe2::pack_supported(d.up_fmt, d.dim) &&
               xe2::pack_supported(d.dn_fmt, d.ff);
    }

    static bool layer_raw_v2_supported(const GgufExpertLayerDesc& d) {
        return xe2_v2::raw_moe_v2_supported(d.gate_fmt, d.dim) &&
               xe2_v2::raw_moe_v2_supported(d.up_fmt, d.dim) &&
               xe2_v2::raw_moe_v2_supported(d.dn_fmt, d.ff);
    }

    static bool layer_dec_v3_supported(const GgufExpertLayerDesc& d) {
        return xe2_v3::moe_decode_v3_supported(d.gate_fmt, d.dim) &&
               xe2_v3::moe_decode_v3_supported(d.up_fmt, d.dim) &&
               xe2_v3::moe_decode_v3_supported(d.dn_fmt, d.ff);
    }

    static bool layer_has_q1_0(const GgufExpertLayerDesc& d) {
        return d.gate_fmt == FMT_GGUF_Q1_0 || d.up_fmt == FMT_GGUF_Q1_0 || d.dn_fmt == FMT_GGUF_Q1_0;
    }

    void update_exp_tbl_entry(int L, int e, const uint8_t* g, const uint8_t* u, const uint8_t* d, uint32_t flags) {
        const size_t key = static_cast<size_t>(L) * NE + e;
        l0v2::ExpertPtrTriple tr{g, u, d, flags, 0u};
        h_exp_tbl[key] = tr;
        if (d_exp_tbl) {
            Q().memcpy(d_exp_tbl + key, &h_exp_tbl[key], sizeof(l0v2::ExpertPtrTriple));
        }
    }

    void ensure_promo_buffers(int cap) {
        const size_t max_es = std::max<size_t>(max_raw_estride, max_estride);
        const size_t aligned = (max_es + 63) & ~size_t(63);
        if (h_promo_buf && h_evict_buf && promo_stride >= aligned && promo_cap >= cap) return;
        apply_pending_promos();
        if (h_promo_buf) { dfree(h_promo_buf); h_promo_buf = nullptr; }
        if (h_evict_buf) { dfree(h_evict_buf); h_evict_buf = nullptr; }
        promo_stride = aligned;
        promo_cap = cap;
        h_promo_buf = halloc<uint8_t>(static_cast<size_t>(promo_cap) * promo_stride);
        h_evict_buf = halloc<uint8_t>(static_cast<size_t>(promo_cap) * promo_stride);
    }

    // I2: Find a RAM slot to receive evicted VRAM expert `old_e` in layer `L` (0 extra RAM allocated!).
    //   1. If promoted `new_e` is in raw RAM, reuse `new_e`'s vacated RAM slot (1:1 swap!).
    //   2. If promoted `new_e` came from SSD, reuse the coldest unclaimed raw-RAM expert in layer `L`
    //      that is colder than `old_e` (demoting that cold expert to SSD instead of `old_e`!).
    int find_ram_donor_for_evict(int L, int new_e, int old_e,
                                 const std::vector<uint8_t>& claimed_ram_key,
                                 bool& out_from_ssd_promo) const {
        out_from_ssd_promo = false;
        if (old_e < 0 || old_e >= NE) return -1;
        const size_t old_key = static_cast<size_t>(L) * NE + old_e;
        if (ram_map[old_key].gate != nullptr) return -1;  // already in RAM
        const size_t new_key = static_cast<size_t>(L) * NE + new_e;
        if (ram_map[new_key].gate != nullptr && !ram_map[new_key].is_packed && !claimed_ram_key[new_key]) {
            return new_e;
        }
        // new_e came from SSD: check if a colder unclaimed raw-RAM expert in layer L can donate its slot!
        const float old_sc = freq_score[old_key];
        int cold_e = -1;
        float cold_sc = old_sc;
        for (int e = 0; e < NE; ++e) {
            const size_t k = static_cast<size_t>(L) * NE + e;
            if (vram_map[k] >= 0 || claimed_ram_key[k]) continue;
            const auto& rl = ram_map[k];
            if (!rl.gate || rl.is_packed) continue;
            const float sc = freq_score[k];
            if (cold_e < 0 ? (sc <= cold_sc) : (sc < cold_sc)) {
                cold_sc = sc;
                cold_e = e;
            }
        }
        if (cold_e >= 0) {
            out_from_ssd_promo = true;
            return cold_e;
        }
        return -1;
    }

    void apply_pending_promos() {
        if (pending_promos.empty()) return;
        for (auto& pp : pending_promos) {
            try { pp.ev_copy.wait(); } catch (...) {}
            auto& sl = slots[pp.slot];
            sl.layer = pp.L;
            sl.exp = pp.e;
            sl.last_use = step_clock;
            const size_t key = static_cast<size_t>(pp.L) * NE + pp.e;
            vram_map[key] = pp.slot;
            if (pp.slot >= 0 && pp.slot < static_cast<int>(slot_inflight.size())) {
                slot_inflight[pp.slot] = 0;
            }
            update_exp_tbl_entry(pp.L, pp.e, sl.gate, sl.up, sl.down,
                                 v3::kExpFlagGpuAccessible | v3::kExpFlagVramResident);
            // I2: Complete VRAM -> RAM preservation of the evicted expert into the vacated RAM slot!
            if (pp.evict_ram_g && pp.old_e >= 0 && pp.evict_buf_idx >= 0 && h_evict_buf) {
                const auto& d = layers[pp.L];
                const uint8_t* src = h_evict_buf + static_cast<size_t>(pp.evict_buf_idx) * promo_stride;
                std::memcpy(pp.evict_ram_g, src, d.gate_exp_bytes);
                std::memcpy(pp.evict_ram_u, src + layer_pg[pp.L], d.up_exp_bytes);
                std::memcpy(pp.evict_ram_d, src + layer_pg[pp.L] + layer_pu[pp.L], d.down_exp_bytes);
                if (pp.ram_donor_e >= 0) {
                    const size_t donor_key = static_cast<size_t>(pp.L) * NE + pp.ram_donor_e;
                    ram_map[donor_key] = RamLoc{};
                }
                const size_t old_key = static_cast<size_t>(pp.L) * NE + pp.old_e;
                ram_map[old_key] = {pp.evict_ram_g, pp.evict_ram_u, pp.evict_ram_d, false};
                ++st.vram_evicts_to_ram;
                if (pp.from_ssd_promo) ++st.ram_swaps_from_ssd_promo;
            }
            ++st.async_promo_landed;
            ++st.promotions;
        }
        pending_promos.clear();
    }

    // Core Raw-GGUF ESIMD MoE v2 + L0 V2 Copy Engine wave executor (serves BOTH Tc prefill & 8K-32K Superchunks!).
    bool run_raw_v2_prefill_csr(int moe_layer, int N_tok,
                                const int8_t* xq_tok_dev, const float* dx_tok_dev,
                                const l0v2::SuperchunkLayerCsr& csr,
                                float* zout_dev) {
        const auto& d = layers[moe_layer];
        const int D = d.dim, F = d.ff;
        const size_t nz = static_cast<size_t>(N_tok) * D;
        const bool is_mixed = (d.gate_fmt != d.up_fmt);
        // I12: Use 21 GiB floor so 24 GB Arc Pro B60 (~22.8-23.5 GiB) gets full 24576 wave pairs!
        const int kMaxWavePairs = (!is_mixed && dev_caps().global_mem >= kVram24GbFloorBytes) ? 24576 : 16384;

        // If a different layer was prefetched, release its ring slots cleanly.
        if (next_pf.active && next_pf.layer != moe_layer) {
            cancel_or_drain_layer_prefetch();
        }
        // Check if Layer `moe_layer` cold experts were prefetched asynchronously during Sub-pass C+A!
        const bool have_pf = (next_pf.active && next_pf.layer == moe_layer);
        if (have_pf && next_pf.fut.valid()) {
            next_pf.fut.wait();
        }

        std::vector<int> vram_exps, pf_exps, miss_exps;
        vram_exps.reserve(csr.active_experts.size());
        pf_exps.reserve(have_pf ? next_pf.exp_ids.size() : 0u);
        miss_exps.reserve(csr.active_experts.size());
        for (int e : csr.active_experts) {
            const size_t key = static_cast<size_t>(moe_layer) * NE + e;
            const int ntok_e = csr.offsets[e + 1] - csr.offsets[e];
            if (ntok_e <= 0) continue;
            hit_cnt[key] += static_cast<uint32_t>(ntok_e);
            total_hit_cnt[key] += static_cast<uint64_t>(ntok_e);
            prefill_hits[key] += ntok_e;
            const int si = vram_map[key];
            if (si >= 0) {
                slots[si].last_use = step_clock;
                vram_exps.push_back(e);
                st.vram_hits += static_cast<uint64_t>(ntok_e);
            } else if (have_pf && e < static_cast<int>(next_pf.exp_to_slot.size()) && next_pf.exp_to_slot[e] >= 0) {
                pf_exps.push_back(e);
                const auto& rl = ram_map[key];
                if (rl.gate && !rl.is_packed) st.cpu_ram_hits += static_cast<uint64_t>(ntok_e);
                else st.cpu_ssd_hits += static_cast<uint64_t>(ntok_e);
            } else {
                miss_exps.push_back(e);
            }
        }
        if (have_pf) {
            st.ssd_bytes += static_cast<double>(next_pf.ssd_bytes);
            if (!pf_exps.empty()) {
                ++st.l_next_ce_prefetch;
                st.l_next_ce_prefetch_experts += static_cast<uint64_t>(pf_exps.size());
            }
        }

        ensure_v2_pf_meta(N_tok, std::min(kMaxWavePairs, std::max(2048, csr.total_pairs)), D);
        bool zout_inited = false;
        int meta_slot = 0;

        auto dispatch_subwave = [&](const std::vector<xe2_v2::RawMoeItem>& items,
                                    const std::vector<std::pair<int, int>>& ranges) -> bool {
            // ranges[i] = (csr_start, csr_count) matching items[i]
            if (items.empty()) return false;
            const int slot = meta_slot;
            meta_slot ^= 1;
            wait_pf_slot(slot);
            xe2_v2::RawMoeItem* hi = h_v2_items[slot];
            int32_t* hp = h_pf_ptok[slot];
            int32_t* hcnt = h_pf_tcnt[slot];
            int32_t* hidx = h_pf_tidx[slot];
            float* hw = h_pf_tw[slot];
            std::memset(hcnt, 0, static_cast<size_t>(N_tok) * sizeof(int32_t));
            int pcur = 0;
            const int ni = static_cast<int>(items.size());
            for (int i = 0; i < ni; ++i) {
                hi[i] = items[i];
                hi[i].pbase = pcur;
                hi[i].ntok = ranges[i].second;
                const int off0 = ranges[i].first;
                const int cnt = ranges[i].second;
                for (int k = 0; k < cnt; ++k) {
                    const int tok = csr.ptok[off0 + k];
                    const float w = csr.pw[off0 + k];
                    hp[pcur] = tok;
                    const int sk = hcnt[tok]++;
                    if (sk < 16) {
                        hidx[static_cast<size_t>(tok) * 16 + sk] = pcur;
                        hw[static_cast<size_t>(tok) * 16 + sk] = w;
                    }
                    ++pcur;
                }
            }
            if (pcur <= 0) return false;
            Q().memcpy(d_v2_items, hi, static_cast<size_t>(ni) * sizeof(xe2_v2::RawMoeItem));
            Q().memcpy(d_pf_ptok, hp, static_cast<size_t>(pcur) * sizeof(int32_t));
            Q().memcpy(d_pf_tcnt, hcnt, static_cast<size_t>(N_tok) * sizeof(int32_t));
            Q().memcpy(d_pf_tidx, hidx, static_cast<size_t>(N_tok) * 16 * sizeof(int32_t));
            pf_h2d_ev[slot] = Q().memcpy(d_pf_tw, hw, static_cast<size_t>(N_tok) * 16 * sizeof(float));
            pf_h2d_busy[slot] = true;

            if (!xe2_v2::moe_prefill_raw_prequant_v2(
                    Q(), d.gate_fmt, d.up_fmt, d.dn_fmt,
                    d_v2_items, ni, pcur,
                    xq_tok_dev, dx_tok_dev, d_pf_ptok,
                    d_pf_y, ws_v2_pf, D, F, swiglu_clamp)) {
                return false;
            }
            if (!xe2_v2::scatter_moe_out_v2(
                    Q(), d_pf_y, d_pf_tcnt, d_pf_tidx, d_pf_tw,
                    zout_dev, N_tok, D, 16, zout_inited)) {
                return false;
            }
            zout_inited = true;
            return true;
        };

        // Pass 1: VRAM-resident active experts (zero PCIe transfers, slices cleanly to <= kMaxWavePairs/wave!)
        if (!vram_exps.empty()) {
            std::vector<xe2_v2::RawMoeItem> w_items;
            std::vector<std::pair<int, int>> w_ranges;
            int p_acc = 0;
            for (int e : vram_exps) {
                const int si = vram_map[static_cast<size_t>(moe_layer) * NE + e];
                int off = csr.offsets[e];
                int rem = csr.offsets[e + 1] - off;
                while (rem > 0) {
                    if (p_acc > 0 && p_acc + std::min(rem, kMaxWavePairs) > kMaxWavePairs) {
                        if (!dispatch_subwave(w_items, w_ranges)) return false;
                        w_items.clear();
                        w_ranges.clear();
                        p_acc = 0;
                    }
                    const int take = std::min(rem, kMaxWavePairs - p_acc);
                    xe2_v2::RawMoeItem it{};
                    it.gate = slots[si].gate;
                    it.up = slots[si].up;
                    it.down = slots[si].down;
                    w_items.push_back(it);
                    w_ranges.emplace_back(off, take);
                    p_acc += take;
                    off += take;
                    rem -= take;
                }
            }
            if (!w_items.empty()) {
                if (!dispatch_subwave(w_items, w_ranges)) return false;
            }
        }

        // Pass 1b: Consume Layer L cold experts ALREADY DMA'd into stream_ring during Sub-pass C+A (ZERO CPU/H2D wait!)
        if (have_pf) {
            const size_t eg = layer_pg[moe_layer];
            const size_t eu = layer_pu[moe_layer];
            if (!pf_exps.empty()) {
                std::vector<int> used_pf_slots;
                used_pf_slots.reserve(pf_exps.size());
                for (int e : pf_exps) used_pf_slots.push_back(next_pf.exp_to_slot[e]);
                stream_ring.barrier_compute_for_wave(Q(), used_pf_slots.data(), static_cast<int>(used_pf_slots.size()));

                std::vector<xe2_v2::RawMoeItem> w_items;
                std::vector<std::pair<int, int>> w_ranges;
                int p_acc = 0;
                for (int e : pf_exps) {
                    const int rslot = next_pf.exp_to_slot[e];
                    const uint8_t* base = stream_ring.slot(rslot).dev_ptr;
                    int off = csr.offsets[e];
                    int rem = csr.offsets[e + 1] - off;
                    while (rem > 0) {
                        if (p_acc > 0 && p_acc + std::min(rem, kMaxWavePairs) > kMaxWavePairs) {
                            if (!dispatch_subwave(w_items, w_ranges)) return false;
                            w_items.clear();
                            w_ranges.clear();
                            p_acc = 0;
                        }
                        const int take = std::min(rem, kMaxWavePairs - p_acc);
                        xe2_v2::RawMoeItem it{};
                        it.gate = base;
                        it.up = base + eg;
                        it.down = base + eg + eu;
                        w_items.push_back(it);
                        w_ranges.emplace_back(off, take);
                        p_acc += take;
                        off += take;
                        rem -= take;
                    }
                }
                if (!w_items.empty()) {
                    if (!dispatch_subwave(w_items, w_ranges)) return false;
                }
                ++st.ce_waves;
            }
            sycl::event ev_pf_done = Q().ext_oneapi_submit_barrier();
            if (!next_pf.ring_slots.empty()) {
                stream_ring.mark_wave_consumed(next_pf.ring_slots.data(),
                                               static_cast<int>(next_pf.ring_slots.size()), ev_pf_done);
            }
            next_pf.active = false;
            next_pf.layer = -1;
            next_pf.exp_ids.clear();
            next_pf.ring_slots.clear();
            next_pf.exp_to_slot.clear();
        }

        // Pass 2: RAM & SSD miss experts streamed via Level Zero V2 Hardware Copy Engine + ExpertStreamRing!
        // Uses granular 8-expert mini-batches inside each wave so L0 CE (57.1 GB/s) begins DMA'ing immediately
        // while CPU threads / SSD stage the next 8 experts, overlapping PCIe H2D with CPU staging & GPU compute!
        if (!miss_exps.empty()) {
            const size_t eg = layer_pg[moe_layer];
            const size_t eu = layer_pu[moe_layer];
            const size_t estride = layer_pstride[moe_layer];
            if (!stream_ring.active()) {
                if (!l0_ce.active()) l0_ce.init(Q(), "hy4flash");
                stream_ring.init(Q(), l0_ce, 32, std::max(estride, max_raw_estride), 128ull << 20, true);
            }
            const int max_wave_exps = std::max(1, std::min(32, std::max(1, stream_ring.num_slots() / 2)));
            std::atomic<uint64_t> ram_h{0}, ssd_h{0}, ssd_b{0};

            for (size_t w0 = 0; w0 < miss_exps.size(); w0 += static_cast<size_t>(max_wave_exps)) {
                const int wn = static_cast<int>(std::min<size_t>(max_wave_exps, miss_exps.size() - w0));
                std::vector<int> wave_slots(wn);
                for (int bi = 0; bi < wn; ++bi) {
                    wave_slots[bi] = stream_ring.acquire_next_slot();
                }

                // Stage & submit H2D in 8-expert micro-waves so the 57.1 GB/s Copy Engine overlaps with RAM/SSD staging!
                constexpr int kMiniBatch = 8;
                for (int mb0 = 0; mb0 < wn; mb0 += kMiniBatch) {
                    const int mbn = std::min(kMiniBatch, wn - mb0);
                    std::atomic<int> next_i{0};
                    pool.run([&](int) {
                        for (;;) {
                            const int li = next_i.fetch_add(1, std::memory_order_relaxed);
                            if (li >= mbn) break;
                            const int bi = mb0 + li;
                            const int e = miss_exps[w0 + bi];
                            const auto& rl = ram_map[static_cast<size_t>(moe_layer) * NE + e];
                            uint8_t* dst = stream_ring.slot(wave_slots[bi]).host_ptr;
                            const uint64_t cnt = static_cast<uint64_t>(csr.offsets[e + 1] - csr.offsets[e]);
                            if (rl.gate && !rl.is_packed) {
                                std::memcpy(dst, rl.gate, d.gate_exp_bytes);
                                std::memcpy(dst + eg, rl.up, d.up_exp_bytes);
                                std::memcpy(dst + eg + eu, rl.down, d.down_exp_bytes);
                                ram_h.fetch_add(cnt, std::memory_order_relaxed);
                            } else {
                                const uint64_t og = d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes;
                                const uint64_t ou = d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes;
                                const uint64_t od = d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes;
                                if (!direct_ssd.is_open() ||
                                    !direct_ssd.read_expert_triple(og, d.gate_exp_bytes, dst,
                                                                   ou, d.up_exp_bytes, dst + eg,
                                                                   od, d.down_exp_bytes, dst + eg + eu)) {
                                    // I17: Check all SSD reads; never silently feed corrupt weights!
                                    const bool ok_g = file.read_at(og, dst, d.gate_exp_bytes);
                                    const bool ok_u = ok_g && file.read_at(ou, dst + eg, d.up_exp_bytes);
                                    const bool ok_d = ok_u && file.read_at(od, dst + eg + eu, d.down_exp_bytes);
                                    if (!ok_d) {
                                        std::memset(dst, 0, estride);
                                        record_ssd_read_error(moe_layer, e, !ok_g ? og : (!ok_u ? ou : od),
                                                              !ok_g ? d.gate_exp_bytes : (!ok_u ? d.up_exp_bytes : d.down_exp_bytes),
                                                              "prefill_csr");
                                    }
                                }
                                ssd_h.fetch_add(cnt, std::memory_order_relaxed);
                                ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                            }
                        }
                    });
                    if (ssd_read_errors.load(std::memory_order_relaxed) > 0) return false;
                    // Immediately fire async H2D on L0 V2 Copy Engine while next micro-batch stages on CPU/SSD!
                    for (int li = 0; li < mbn; ++li) {
                        const int bi = mb0 + li;
                        stream_ring.submit_h2d(wave_slots[bi], nullptr, estride, moe_layer, miss_exps[w0 + bi]);
                    }
                }
                stream_ring.barrier_compute_for_wave(Q(), wave_slots.data(), wn);

                // Dispatch compute sub-waves (slicing at <= kMaxWavePairs while reusing already-DMA'd dev_ptr!)
                std::vector<xe2_v2::RawMoeItem> w_items;
                std::vector<std::pair<int, int>> w_ranges;
                int p_acc = 0;
                for (int bi = 0; bi < wn; ++bi) {
                    const int e = miss_exps[w0 + bi];
                    const uint8_t* base = stream_ring.slot(wave_slots[bi]).dev_ptr;
                    int off = csr.offsets[e];
                    int rem = csr.offsets[e + 1] - off;
                    while (rem > 0) {
                        if (p_acc > 0 && p_acc + std::min(rem, kMaxWavePairs) > kMaxWavePairs) {
                            if (!dispatch_subwave(w_items, w_ranges)) return false;
                            w_items.clear();
                            w_ranges.clear();
                            p_acc = 0;
                        }
                        const int take = std::min(rem, kMaxWavePairs - p_acc);
                        xe2_v2::RawMoeItem it{};
                        it.gate = base;
                        it.up = base + eg;
                        it.down = base + eg + eu;
                        w_items.push_back(it);
                        w_ranges.emplace_back(off, take);
                        p_acc += take;
                        off += take;
                        rem -= take;
                    }
                }
                if (!w_items.empty()) {
                    if (!dispatch_subwave(w_items, w_ranges)) return false;
                }
                sycl::event ev_done = Q().ext_oneapi_submit_barrier();
                stream_ring.mark_wave_consumed(wave_slots.data(), wn, ev_done);
                ++st.ce_waves;
            }
            st.cpu_ram_hits += ram_h.load();
            st.cpu_ssd_hits += ssd_h.load();
            st.ssd_bytes += static_cast<double>(ssd_b.load());
            st.ce_ring_slots_submitted = stream_ring.stats().slots_submitted;
            st.ce_bytes_transferred = stream_ring.stats().bytes_transferred;
        }

        if (!zout_inited) dzero(zout_dev, nz * sizeof(float));
        return true;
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

    // Read raw GGUF bytes of expert (L, e) into host buffers (from raw RAM if resident, else SSD)
    bool load_raw_expert_host(int L, int e, std::vector<uint8_t>& gbuf, std::vector<uint8_t>& ubuf, std::vector<uint8_t>& dbuf) {
        const auto& d = layers[L];
        const auto& rl = ram_map[static_cast<size_t>(L) * NE + e];
        if (rl.gate && !rl.is_packed) {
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

    // Upload already-Xe2-packed RAM expert (L, e) directly into compact VRAM slot `si` (zero CPU repacking!).
    // I2: Preserves the evicted VRAM expert in the vacated packed RAM slot before overwriting `si`.
    bool upload_packed_to_slot(int si, int L, int e, uint8_t* pk_g, uint8_t* pk_u, uint8_t* pk_d) {
        const auto& d = layers[L];
        auto& sl = slots[si];
        if (sl.capacity_layer >= 0 && sl.capacity_layer != L) return false;
        const size_t pg = xe2::packed_bytes(d.gate_fmt, d.ff, d.dim);
        const size_t pu = xe2::packed_bytes(d.up_fmt, d.ff, d.dim);
        const size_t pd = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
        const int old_l = sl.layer, old_e = sl.exp;
        std::vector<uint8_t> ev_g, ev_u, ev_d;
        const bool preserve_in_ram = (old_l == L && old_e >= 0 && old_e != e &&
                                      ram_map[static_cast<size_t>(L) * NE + old_e].gate == nullptr &&
                                      pk_g && pk_u && pk_d);
        if (preserve_in_ram) {
            ev_g.resize(pg); ev_u.resize(pu); ev_d.resize(pd);
            Q().memcpy(ev_g.data(), sl.gate, pg);
            Q().memcpy(ev_u.data(), sl.up, pu);
            Q().memcpy(ev_d.data(), sl.down, pd).wait();
        }
        Q().memcpy(sl.gate, pk_g, pg);
        Q().memcpy(sl.up, pk_u, pu);
        Q().memcpy(sl.down, pk_d, pd).wait();
        if (old_l >= 0 && old_e >= 0) {
            vram_map[static_cast<size_t>(old_l) * NE + old_e] = -1;
        }
        if (preserve_in_ram) {
            std::memcpy(pk_g, ev_g.data(), pg);
            std::memcpy(pk_u, ev_u.data(), pu);
            std::memcpy(pk_d, ev_d.data(), pd);
            ram_map[static_cast<size_t>(L) * NE + e] = RamLoc{};
            ram_map[static_cast<size_t>(L) * NE + old_e] = {pk_g, pk_u, pk_d, true};
            ++st.vram_evicts_to_ram;
        }
        sl.layer = L;
        sl.exp = e;
        sl.last_use = step_clock;
        vram_map[static_cast<size_t>(L) * NE + e] = si;
        return true;
    }

    // Upload expert (L, e) into compact VRAM slot `si` (raw GGUF when layer_raw_v2, else Xe2 packed or portable raw).
    // I2: Preserves evicted VRAM expert in the vacated raw RAM slot when applicable.
    bool upload_to_slot(int si, int L, int e, const uint8_t* raw_g, const uint8_t* raw_u, const uint8_t* raw_d,
                        std::vector<uint8_t>& pack_tmp) {
        const auto& d = layers[L];
        auto& sl = slots[si];
        if (sl.capacity_layer >= 0 && sl.capacity_layer != L) return false;
        const int old_l = sl.layer, old_e = sl.exp;
        const size_t new_key = static_cast<size_t>(L) * NE + e;
        const auto donor_rl = ram_map[new_key];
        const bool slot_is_raw = !(use_xe2 && !layer_raw_v2[L] && layer_xe2_packable(d));
        const bool preserve_raw = (slot_is_raw && old_l == L && old_e >= 0 && old_e != e &&
                                   ram_map[static_cast<size_t>(L) * NE + old_e].gate == nullptr &&
                                   donor_rl.gate != nullptr && !donor_rl.is_packed);
        std::vector<uint8_t> ev_g, ev_u, ev_d;
        if (preserve_raw) {
            ev_g.resize(d.gate_exp_bytes);
            ev_u.resize(d.up_exp_bytes);
            ev_d.resize(d.down_exp_bytes);
            Q().memcpy(ev_g.data(), sl.gate, d.gate_exp_bytes);
            Q().memcpy(ev_u.data(), sl.up, d.up_exp_bytes);
            Q().memcpy(ev_d.data(), sl.down, d.down_exp_bytes).wait();
        }
        if (!slot_is_raw) {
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
        if (old_l >= 0 && old_e >= 0) {
            vram_map[static_cast<size_t>(old_l) * NE + old_e] = -1;
            update_exp_tbl_entry(old_l, old_e, nullptr, nullptr, nullptr, 0u);
        }
        if (preserve_raw) {
            std::memcpy(donor_rl.gate, ev_g.data(), d.gate_exp_bytes);
            std::memcpy(donor_rl.up, ev_u.data(), d.up_exp_bytes);
            std::memcpy(donor_rl.down, ev_d.data(), d.down_exp_bytes);
            ram_map[new_key] = RamLoc{};
            ram_map[static_cast<size_t>(L) * NE + old_e] = {donor_rl.gate, donor_rl.up, donor_rl.down, false};
            ++st.vram_evicts_to_ram;
        }
        sl.layer = L;
        sl.exp = e;
        sl.last_use = step_clock;
        vram_map[new_key] = si;
        update_exp_tbl_entry(L, e, sl.gate, sl.up, sl.down,
                             v3::kExpFlagGpuAccessible | v3::kExpFlagVramResident);
        return true;
    }

    // Run CPU misses grouped by unique expert_id so each cold SSD/RAM expert is read ONCE per layer!
    // B2.4 + I11 + I17: Uses Wave-A AVX-512 VNNI / AVX2 L1-fused Gate+Up+Clamped-SwiGLU+Rule-E -> 2-row Down,
    // row-split parallelism across workers when unique miss experts < 2*nth (saturates all cores during decode!),
    // spin-wait CpuPool, and strict SSD read error checking!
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

        // Pre-quantize input activations ONCE per token into Rule-E ActBlocks for Wave-A fused_gu_cpu!
        std::vector<uint8_t> rule_e_buf;
        std::vector<const void*> rule_e_ptrs;
        const bool want_fused_cpu = turbo_v3::quantize_tokens_rule_e_v3(z_host, T, d.dim, rule_e_buf, rule_e_ptrs);

        // Check whether fallback portable quant activations are needed (e.g. BF16/F16/F32 or unsupported type).
        bool use_fused_path = false;
#if defined(HY4S_HAVE_FUSED_GU_CPU)
        if (want_fused_cpu) {
            namespace fv2 = strata::hy4_flash::cpu::fused_v2;
            namespace orows = strata::hy4_flash::cpu::own_rows;
            const int gt = turbo_v3::sycl_fmt_to_gguf_type_v3(d.gate_fmt);
            const int ut = turbo_v3::sycl_fmt_to_gguf_type_v3(d.up_fmt);
            const int dt = turbo_v3::sycl_fmt_to_gguf_type_v3(d.dn_fmt);
            auto ok_t = [](int t) { return fv2::has_fused_simd(t) || orows::type_supported(t); };
            use_fused_path = ok_t(gt) && ok_t(ut) && ok_t(dt);
        }
#endif
        std::vector<std::vector<uint8_t>> x_act_g, x_act_u;
        const bool sep_u_act = (d.up_fmt != d.gate_fmt);
        if (!use_fused_path) {
            x_act_g.resize(T);
            for (int t = 0; t < T; ++t) cpu_quantize_act(d.gate_fmt, z_host + static_cast<size_t>(t) * d.dim, d.dim, x_act_g[t]);
            if (sep_u_act) {
                x_act_u.resize(T);
                for (int t = 0; t < T; ++t) cpu_quantize_act(d.up_fmt, z_host + static_cast<size_t>(t) * d.dim, d.dim, x_act_u[t]);
            }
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
        const int ng = static_cast<int>(groups.size());
        int n_ssd_groups = 0;
        for (int gi = 0; gi < ng; ++gi) {
            const auto& rl = ram_map[static_cast<size_t>(L) * NE + groups[gi].e];
            if (!rl.gate) ++n_ssd_groups;
        }
        // I11: Use row-split parallelism on RAM-bound or small-batch CPU misses (saturates all cores!).
        // On heavy concurrent NVMe SSD batches (n_ssd_groups > 0 && ng >= nth/2), keep 1-barrier whole-expert
        // parallel (still with spin-wait CpuPool!) so threads overlap NVMe reads with AVX-512 compute!
        const bool prefer_io_overlap = (n_ssd_groups > 0 && ng >= std::max(4, nth / 2));
        const int row_splits = (use_fused_path && det_small && !prefer_io_overlap)
                                   ? choose_cpu_miss_row_splits(ng, nth, d.ff, d.dim)
                                   : 1;
        std::vector<float> partial;
        if (det_small) partial.assign(static_cast<size_t>(nj) * d.dim, 0.0f);
        std::mutex tok_mu[64];
        std::atomic<uint64_t> ram_h{0}, ssd_h{0}, ssd_b{0}, fused_exps{0}, fused_toks{0};

#if defined(HY4S_HAVE_FUSED_GU_CPU)
        if (row_splits > 1) {
            // I11: Row-split parallelism! Splits Gate+Up+SwiGLU+Q8_1 across [0, ff) and Down across [0, dim)
            // so all CPU cores stay busy even when only 1..27 miss experts occur in decode! 0-ULP bit-exact!
            namespace fv2 = strata::hy4_flash::cpu::fused_v2;
            const int gt = turbo_v3::sycl_fmt_to_gguf_type_v3(d.gate_fmt);
            const int ut = turbo_v3::sycl_fmt_to_gguf_type_v3(d.up_fmt);
            const int dt = turbo_v3::sycl_fmt_to_gguf_type_v3(d.dn_fmt);

            struct PrepExp {
                const uint8_t* gw = nullptr;
                const uint8_t* uw = nullptr;
                const uint8_t* dw = nullptr;
                std::vector<uint8_t> tmp_g, tmp_u, tmp_d;
                bool ok = true;
            };
            std::vector<PrepExp> prep(static_cast<size_t>(ng));
            std::vector<int> io_list;
            io_list.reserve(static_cast<size_t>(ng));
            for (int gi = 0; gi < ng; ++gi) {
                const int e = groups[gi].e;
                const auto& rl = ram_map[static_cast<size_t>(L) * NE + e];
                if (rl.gate && !rl.is_packed) {
                    prep[gi].gw = rl.gate;
                    prep[gi].uw = rl.up;
                    prep[gi].dw = rl.down;
                    ram_h.fetch_add(static_cast<uint64_t>(groups[gi].items.size()), std::memory_order_relaxed);
                } else {
                    io_list.push_back(gi);
                }
            }
            if (!io_list.empty()) {
                std::atomic<size_t> next_io{0};
                auto load_worker = [&](int) {
                    for (;;) {
                        const size_t idx = next_io.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= io_list.size()) break;
                        const int gi = io_list[idx];
                        const int e = groups[gi].e;
                        const auto& rl = ram_map[static_cast<size_t>(L) * NE + e];
                        auto& pe = prep[gi];
                        pe.tmp_g.resize(d.gate_exp_bytes);
                        pe.tmp_u.resize(d.up_exp_bytes);
                        pe.tmp_d.resize(d.down_exp_bytes);
                        if (rl.gate && rl.is_packed) {
                            xe2::unpack_weights_host(d.gate_fmt, rl.gate, pe.tmp_g.data(), d.ff, d.dim);
                            xe2::unpack_weights_host(d.up_fmt, rl.up, pe.tmp_u.data(), d.ff, d.dim);
                            xe2::unpack_weights_host(d.dn_fmt, rl.down, pe.tmp_d.data(), d.dim, d.ff);
                            ram_h.fetch_add(static_cast<uint64_t>(groups[gi].items.size()), std::memory_order_relaxed);
                        } else {
                            const uint64_t og = d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes;
                            const uint64_t ou = d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes;
                            const uint64_t od = d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes;
                            if (!direct_ssd.is_open() ||
                                !direct_ssd.read_expert_triple(og, d.gate_exp_bytes, pe.tmp_g.data(),
                                                               ou, d.up_exp_bytes, pe.tmp_u.data(),
                                                               od, d.down_exp_bytes, pe.tmp_d.data())) {
                                const bool ok_g = file.read_at(og, pe.tmp_g.data(), d.gate_exp_bytes);
                                const bool ok_u = ok_g && file.read_at(ou, pe.tmp_u.data(), d.up_exp_bytes);
                                const bool ok_d = ok_u && file.read_at(od, pe.tmp_d.data(), d.down_exp_bytes);
                                if (!ok_d) {
                                    pe.ok = false;
                                    record_ssd_read_error(L, e, !ok_g ? og : (!ok_u ? ou : od),
                                                          !ok_g ? d.gate_exp_bytes : (!ok_u ? d.up_exp_bytes : d.down_exp_bytes),
                                                          "cpu_misses_rowsplit");
                                    continue;
                                }
                            }
                            ssd_h.fetch_add(static_cast<uint64_t>(groups[gi].items.size()), std::memory_order_relaxed);
                            ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                        }
                        pe.gw = pe.tmp_g.data();
                        pe.uw = pe.tmp_u.data();
                        pe.dw = pe.tmp_d.data();
                    }
                };
                if (io_list.size() == 1) load_worker(0);
                else pool.run(load_worker);
            }

            // Per-job Rule-E intermediate hq arena (15 KiB for T=1, 8 misses -> L1/L2 hot!)
            const size_t hq_row_b = strata::hy4_flash::own::act_row_bytes(d.ff);
            std::vector<uint8_t> hq_arena(static_cast<size_t>(nj) * hq_row_b);
            const int total_tasks = ng * row_splits;
            const int ff_step = d.ff / row_splits;
            const int dim_step = d.dim / row_splits;

            // Phase 1: Parallel row-split Gate+Up+Clamped-SwiGLU+Rule-E Q8_1 across [0, ff)
            std::atomic<int> next_t1{0};
            pool.run([&](int) {
                for (;;) {
                    const int tk = next_t1.fetch_add(1, std::memory_order_relaxed);
                    if (tk >= total_tasks) break;
                    const int gi = tk / row_splits;
                    const int si = tk % row_splits;
                    const auto& pe = prep[gi];
                    if (!pe.ok) continue;
                    const auto& grp = groups[gi];
                    const int r0 = si * ff_step;
                    const int r1 = r0 + ff_step;
                    const size_t n_it = grp.items.size();
                    for (size_t i0 = 0; i0 < n_it; i0 += 8) {
                        const int nt = static_cast<int>(std::min<size_t>(8, n_it - i0));
                        const void* acts[8];
                        void* hq_ptrs[8];
                        for (int bi = 0; bi < nt; ++bi) {
                            const auto [tok, w, orig_ji] = grp.items[i0 + bi];
                            (void)w;
                            acts[bi] = rule_e_ptrs[tok];
                            hq_ptrs[bi] = hq_arena.data() + static_cast<size_t>(orig_ji) * hq_row_b;
                        }
                        fv2::fused_gu_swiglu_quant_rows(gt, pe.gw, rb_g, ut, pe.uw, rb_u,
                                                        d.dim, swiglu_clamp, acts, nt, r0, r1, hq_ptrs, nullptr);
                    }
                }
            });

            // Phase 2: Parallel row-split Down projection across [0, dim)
            std::atomic<int> next_t2{0};
            pool.run([&](int) {
                for (;;) {
                    const int tk = next_t2.fetch_add(1, std::memory_order_relaxed);
                    if (tk >= total_tasks) break;
                    const int gi = tk / row_splits;
                    const int si = tk % row_splits;
                    const auto& pe = prep[gi];
                    if (!pe.ok) continue;
                    const auto& grp = groups[gi];
                    const int r0 = si * dim_step;
                    const int r1 = r0 + dim_step;
                    const size_t n_it = grp.items.size();
                    for (size_t i0 = 0; i0 < n_it; i0 += 8) {
                        const int nt = static_cast<int>(std::min<size_t>(8, n_it - i0));
                        const void* hq_cptrs[8];
                        float* outs[8];
                        for (int bi = 0; bi < nt; ++bi) {
                            const auto [tok, w, orig_ji] = grp.items[i0 + bi];
                            (void)tok; (void)w;
                            hq_cptrs[bi] = hq_arena.data() + static_cast<size_t>(orig_ji) * hq_row_b;
                            outs[bi] = partial.data() + static_cast<size_t>(orig_ji) * d.dim;
                        }
                        fv2::fused_down_rows(dt, pe.dw, rb_dn, d.ff, hq_cptrs, nt, r0, r1, outs);
                    }
                }
            });

            for (int gi = 0; gi < ng; ++gi) {
                if (prep[gi].ok) {
                    fused_exps.fetch_add(1, std::memory_order_relaxed);
                    fused_toks.fetch_add(static_cast<uint64_t>(groups[gi].items.size()), std::memory_order_relaxed);
                }
            }
            ++st.cpu_row_split_dispatches;
            st.cpu_row_split_chunks += static_cast<uint64_t>(total_tasks);
        } else
#endif
        {
            std::atomic<int> next_g{0};
            pool.run([&](int) {
                std::vector<float> g, u, h, y, y_batch;
                if (!use_fused_path) {
                    g.resize(d.ff); u.resize(d.ff); h.resize(d.ff); y.resize(d.dim);
                } else if (!det_small) {
                    y_batch.resize(static_cast<size_t>(8) * d.dim);
                }
                std::vector<uint8_t> h_act, tmp_g, tmp_u, tmp_d;
                for (;;) {
                    const int gi = next_g.fetch_add(1, std::memory_order_relaxed);
                    if (gi >= ng) break;
                    const auto& grp = groups[gi];
                    const int e = grp.e;
                    const auto& rl = ram_map[static_cast<size_t>(L) * NE + e];
                    const uint8_t *gw = rl.gate, *uw = rl.up, *dw = rl.down;
                    if (gw && !rl.is_packed) {
                        ram_h.fetch_add(static_cast<uint64_t>(grp.items.size()), std::memory_order_relaxed);
                    } else if (gw && rl.is_packed) {
                        tmp_g.resize(d.gate_exp_bytes);
                        tmp_u.resize(d.up_exp_bytes);
                        tmp_d.resize(d.down_exp_bytes);
                        xe2::unpack_weights_host(d.gate_fmt, gw, tmp_g.data(), d.ff, d.dim);
                        xe2::unpack_weights_host(d.up_fmt, uw, tmp_u.data(), d.ff, d.dim);
                        xe2::unpack_weights_host(d.dn_fmt, dw, tmp_d.data(), d.dim, d.ff);
                        gw = tmp_g.data();
                        uw = tmp_u.data();
                        dw = tmp_d.data();
                        ram_h.fetch_add(static_cast<uint64_t>(grp.items.size()), std::memory_order_relaxed);
                    } else {
                        tmp_g.resize(d.gate_exp_bytes);
                        tmp_u.resize(d.up_exp_bytes);
                        tmp_d.resize(d.down_exp_bytes);
                        const uint64_t og = d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes;
                        const uint64_t ou = d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes;
                        const uint64_t od = d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes;
                        if (!direct_ssd.is_open() ||
                            !direct_ssd.read_expert_triple(og, d.gate_exp_bytes, tmp_g.data(),
                                                           ou, d.up_exp_bytes, tmp_u.data(),
                                                           od, d.down_exp_bytes, tmp_d.data())) {
                            // I17: Check all SSD read returns; never silently execute corrupt weights!
                            const bool ok_g = file.read_at(og, tmp_g.data(), d.gate_exp_bytes);
                            const bool ok_u = ok_g && file.read_at(ou, tmp_u.data(), d.up_exp_bytes);
                            const bool ok_d = ok_u && file.read_at(od, tmp_d.data(), d.down_exp_bytes);
                            if (!ok_d) {
                                record_ssd_read_error(L, e, !ok_g ? og : (!ok_u ? ou : od),
                                                      !ok_g ? d.gate_exp_bytes : (!ok_u ? d.up_exp_bytes : d.down_exp_bytes),
                                                      "cpu_misses");
                                continue;
                            }
                        }
                        gw = tmp_g.data();
                        uw = tmp_u.data();
                        dw = tmp_d.data();
                        ssd_h.fetch_add(static_cast<uint64_t>(grp.items.size()), std::memory_order_relaxed);
                        ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                    }
                    if (use_fused_path) {
                        const size_t n_it = grp.items.size();
                        for (size_t i0 = 0; i0 < n_it; i0 += 8) {
                            const int nt = static_cast<int>(std::min<size_t>(8, n_it - i0));
                            const void* acts[8];
                            float* outs[8];
                            for (int bi = 0; bi < nt; ++bi) {
                                const auto [tok, w, orig_ji] = grp.items[i0 + bi];
                                (void)w;
                                acts[bi] = rule_e_ptrs[tok];
                                outs[bi] = det_small ? (partial.data() + static_cast<size_t>(orig_ji) * d.dim)
                                                     : (y_batch.data() + static_cast<size_t>(bi) * d.dim);
                            }
                            if (turbo_v3::eval_sycl_expert_fused_cpu_v3(
                                    d.gate_fmt, gw, rb_g, d.up_fmt, uw, rb_u, d.dn_fmt, dw, rb_dn,
                                    d.dim, d.ff, swiglu_clamp, acts, nt, outs)) {
                                fused_exps.fetch_add(1, std::memory_order_relaxed);
                                fused_toks.fetch_add(static_cast<uint64_t>(nt), std::memory_order_relaxed);
                                if (!det_small) {
                                    for (int bi = 0; bi < nt; ++bi) {
                                        const auto [tok, w, orig_ji] = grp.items[i0 + bi];
                                        (void)orig_ji;
                                        std::lock_guard<std::mutex> lk(tok_mu[tok & 63]);
                                        float* dst = zout_cpu + static_cast<size_t>(tok) * d.dim;
                                        const float* src = outs[bi];
                                        for (int k = 0; k < d.dim; ++k) dst[k] += src[k] * w;
                                    }
                                }
                            }
                        }
                    } else {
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
                }
            });
        }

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
        st.fused_gu_cpu_experts += fused_exps.load();
        st.fused_gu_cpu_tokens += fused_toks.load();
        st.direct_io_batches = direct_ssd.batches_done();
        st.direct_io_bytes = direct_ssd.bytes_read();
        st.cpu_pool_spin_wakes = pool.spin_wakes.load(std::memory_order_relaxed);
        st.cpu_pool_sleep_wakes = pool.sleep_wakes.load(std::memory_order_relaxed);
        st.ssd_read_errors = ssd_read_errors.load(std::memory_order_relaxed);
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
                         const std::vector<int>& peer_devs,
                         const strata::hy4_flash::ExpertMask* expert_mask) {
    im_->layers = info.expert_layers;
    im_->shard1_path = info.shard1_path;
    im_->swiglu_clamp = info.swiglu_clamp;
    im_->use_xe2 = xe2::esimd_enabled();
    im_->queue_has_events = !Q().has_property<sycl::ext::oneapi::property::queue::discard_events>();
    im_->ram_prepack_on = im_->use_xe2;
    bool ram_prepack_force = false;
    if (const char* env_rp = std::getenv("HY4S_RAM_PREPACK")) {
        im_->ram_prepack_on = (env_rp[0] != '0') && im_->use_xe2;
        ram_prepack_force = im_->ram_prepack_on;
    }
    im_->compact_slots_on = true;
    im_->nth = nthreads > 0 ? std::min(16, std::max(4, nthreads))
                            : std::min(16, std::max(4, static_cast<int>(std::thread::hardware_concurrency() / 2)));
    im_->isa_name = sq::isa_name(sq::best_isa());
    const char* st_env = std::getenv("HY4S_VRAM_STATIC");
    im_->adaptive_vram = !(st_env && st_env[0] == '1');
    if (expert_mask && expert_mask->active()) {
        im_->emask = *expert_mask;
    } else {
        im_->emask.clear();
    }

    if (im_->layers.empty()) {
        err = "SyGgufExperts: no routed expert layers in GGUF";
        return false;
    }
    if (!im_->file.open(im_->shard1_path)) {
        err = "SyGgufExperts: cannot open Shard 1 " + im_->shard1_path;
        return false;
    }
    // B2.4: On Linux, open Direct-IO SSD reader (O_DIRECT + io_uring + POSIX_FADV_DONTNEED) to avoid OS page-cache
    // double-buffering; on Windows, lock-free per-thread buffered FILE_FLAG_OVERLAPPED (`PosFile::read_at`) preserves
    // Windows Standby Page Cache for cold Tier-4 experts (~8-10 GiB DRAM hit rate) and avoids single-thread IOCP bounce
    // (+41.6% Plain TG / +59.8% DFly TG verified on Arc Pro B70 Win11).
#if !defined(_WIN32)
    (void)im_->direct_ssd.open(im_->shard1_path, std::max(8, im_->nth), true);
#endif
    im_->pool.start(im_->nth);

    const int NL = static_cast<int>(im_->layers.size());
    im_->vram_map.assign(static_cast<size_t>(NL) * Impl::NE, -1);
    im_->peer_owner.assign(static_cast<size_t>(NL) * Impl::NE, -1);
    im_->peer_slot.assign(static_cast<size_t>(NL) * Impl::NE, -1);
    im_->hit_cnt.assign(static_cast<size_t>(NL) * Impl::NE, 0);
    im_->total_hit_cnt.assign(static_cast<size_t>(NL) * Impl::NE, 0);
    im_->prefill_hits.assign(static_cast<size_t>(NL) * Impl::NE, 0);
    im_->prefill_tokens_acc = 0;
    im_->freq_score.assign(static_cast<size_t>(NL) * Impl::NE, 0.0f);
    im_->prev_hot_exp.assign(static_cast<size_t>(NL) * 16, -1);
    im_->ram_map.assign(static_cast<size_t>(NL) * Impl::NE, Impl::RamLoc{});
    im_->h_exp_tbl.assign(static_cast<size_t>(NL) * Impl::NE, l0v2::ExpertPtrTriple{nullptr, nullptr, nullptr, 0u, 0u});
    im_->layer_vram_cnt.assign(NL, 0);
    im_->layer_gpu_acc_cnt.assign(NL, 0);
    im_->layer_full_vram_flag.assign(NL, 0);
    im_->layer_vasync_on.assign(NL, 0);
    im_->n_full_vram_layers = 0;
    im_->n_vasync_layers = 0;
    im_->n_usm_pinned = 0;

    // Initialize Level Zero V2 Hardware Copy Engine (`qc`, 57.1 GB/s on Arc Pro B70!).
    if (im_->use_xe2) {
        im_->l0_ce.init(Q(), "hy4flash");
    }

    // I4: Resolve valid peer devices BEFORE choosing Card 0 expert layout so Card 0 & Peer(s)
    // ALWAYS store the exact layout expected by the active single-GPU vs multi-GPU dispatch path!
    bool has_valid_peers = false;
    if (!peer_devs.empty()) {
        auto all_devs = enum_gpu_devices();
        if (all_devs.size() >= 2) {
            const sycl::device primary_dev = Q().get_device();
            for (int pd_idx : peer_devs) {
                if (pd_idx >= 0 && pd_idx < static_cast<int>(all_devs.size()) && all_devs[pd_idx] != primary_dev) {
                    has_valid_peers = true;
                    break;
                }
            }
        }
    }

    // Compute per-layer exact 64-byte aligned slot sizes:
    // For single-GPU layers supported by Wave-B Raw-GGUF ESIMD MoE v2 (`layer_raw_v2[L] == 1`), store RAW GGUF bytes directly
    // (ZERO host CPU repacking, ZERO +34.55% Q3_K bloat -> reclaims up to +20.54 GiB across 20,992 experts!).
    // For 2-card multi-GPU (`has_valid_peers`), align Card 0 to Xe2-packed layout matching the multi-GPU dispatch path (I4)!
    im_->layer_pg.resize(NL);
    im_->layer_pu.resize(NL);
    im_->layer_pd.resize(NL);
    im_->layer_pstride.resize(NL);
    im_->layer_raw_v2.assign(NL, 0);
    im_->layer_dec_v3.assign(NL, 0);
    im_->n_raw_v2_layers = 0;
    im_->n_dec_v3_layers = 0;
    std::vector<size_t> layer_packed_stride(NL, 0);
    size_t max_gate_bytes = 0, max_up_bytes = 0, max_dn_bytes = 0;
    size_t total_all_vram_bytes = 0;
    im_->max_estride = 0;
    im_->max_raw_estride = 0;
    for (int L = 0; L < NL; ++L) {
        const auto& d = im_->layers[L];
        const auto lp = plan_card_expert_layout(im_->use_xe2, has_valid_peers,
                                                Impl::layer_raw_v2_supported(d), Impl::layer_xe2_packable(d));
        const bool raw_v2_ok = lp.card0_raw_v2;
        const bool dec_v3_ok = raw_v2_ok && Impl::layer_dec_v3_supported(d);
        im_->layer_raw_v2[L] = raw_v2_ok ? 1 : 0;
        im_->layer_dec_v3[L] = dec_v3_ok ? 1 : 0;
        if (raw_v2_ok) ++im_->n_raw_v2_layers;
        if (dec_v3_ok) ++im_->n_dec_v3_layers;

        size_t gb = d.gate_exp_bytes, ub = d.up_exp_bytes, db = d.down_exp_bytes;
        size_t p_gb = gb, p_ub = ub, p_db = db;
        if (im_->use_xe2 && Impl::layer_xe2_packable(d)) {
            p_gb = xe2::packed_bytes(d.gate_fmt, d.ff, d.dim);
            p_ub = xe2::packed_bytes(d.up_fmt, d.ff, d.dim);
            p_db = xe2::packed_bytes(d.dn_fmt, d.dim, d.ff);
            if (!raw_v2_ok) {
                gb = p_gb;
                ub = p_ub;
                db = p_db;
            }
        }
        layer_packed_stride[L] = ((p_gb + 63) & ~size_t(63)) +
                                 ((p_ub + 63) & ~size_t(63)) +
                                 ((p_db + 63) & ~size_t(63));
        max_gate_bytes = std::max(max_gate_bytes, gb);
        max_up_bytes = std::max(max_up_bytes, ub);
        max_dn_bytes = std::max(max_dn_bytes, db);
        im_->layer_pg[L] = (gb + 63) & ~size_t(63);
        im_->layer_pu[L] = (ub + 63) & ~size_t(63);
        im_->layer_pd[L] = (db + 63) & ~size_t(63);
        im_->layer_pstride[L] = im_->layer_pg[L] + im_->layer_pu[L] + im_->layer_pd[L];
        im_->max_estride = std::max(im_->max_estride, im_->layer_pstride[L]);
        if (raw_v2_ok) im_->max_raw_estride = std::max(im_->max_raw_estride, im_->layer_pstride[L]);
        const int active_in_l = im_->emask.active() ? im_->emask.layer_active_count(L) : Impl::NE;
        total_all_vram_bytes += static_cast<size_t>(active_in_l) * im_->layer_pstride[L];
    }
    const size_t uniform_max_stride = ((max_gate_bytes + 63) & ~size_t(63)) +
                                      ((max_up_bytes + 63) & ~size_t(63)) +
                                      ((max_dn_bytes + 63) & ~size_t(63));

    // 1. Determine Tier-1 Hot VRAM budget using B1.4 per-SKU Intel Arc profile
    // (B70 bmg-g31: 768 MiB driver + 768 MiB ws -> reclaims ~1.0 GiB = +560 extra hot VRAM experts!).
    const auto& sku = sku_profile();
    size_t vram_budget = 0;
    const bool auto_vram = (vram_budget_gb < 0.0 && std::getenv("HY4S_VRAM_EXPERTS_GB") == nullptr);
    if (vram_budget_gb >= 0.0) {
        vram_budget = static_cast<size_t>(vram_budget_gb * 1073741824.0);
    } else if (const char* env_v = std::getenv("HY4S_VRAM_EXPERTS_GB")) {
        const double g = std::atof(env_v);
        vram_budget = g > 0.0 ? static_cast<size_t>(g * 1073741824.0) : 0;
    } else {
        const size_t tot = dev_caps().global_mem;
        const size_t driver_margin = (sku.sku != v3::IntelSkuV3::Unknown)
                                         ? (sku.driver_margin_mib << 20)
                                         : std::max<size_t>(1536ull << 20, static_cast<size_t>(static_cast<double>(tot) * 0.055));
        const size_t safe_cap = (tot > driver_margin) ? (tot - driver_margin) : 0;
        const size_t ws_headroom = (sku.sku != v3::IntelSkuV3::Unknown)
                                       ? (sku.ws_headroom_mib << 20)
                                       : (1024ull << 20);
        const size_t used = dev_bytes_allocated() + vram_reserve_bytes + ws_headroom;
        if (safe_cap > used + (256ull << 20)) vram_budget = safe_cap - used;
    }

    // Pre-allocate Level Zero V2 ExpertStreamRing (up to 512 slots, capped at 256 MiB VRAM) on partial-VRAM Xe2 GPUs
    // so late prefill/superchunk streaming NEVER overshoots the safe VRAM cap or triggers WDDM spill!
    if (im_->use_xe2 && total_all_vram_bytes > vram_budget) {
        if (im_->n_raw_v2_layers > 0 && im_->max_raw_estride > 0) {
            if (im_->stream_ring.init(Q(), im_->l0_ce, l0v2::ExpertStreamRing::kMaxSlots,
                                      im_->max_raw_estride, 256ull << 20, true)) {
                dev_bytes_allocated() += im_->stream_ring.total_vram_bytes();
                im_->pingpong_on = true;
                if (auto_vram) {
                    const size_t rb = im_->stream_ring.total_vram_bytes();
                    vram_budget = (vram_budget > rb) ? (vram_budget - rb) : 0;
                }
            }
        }
        // Only allocate Stage-1 2-slot packed ping-pong staging if any layer still uses packed fallback.
        if (im_->n_raw_v2_layers < NL && im_->max_estride > 0) {
            const size_t slot_b = static_cast<size_t>(Impl::kPfWave) * im_->max_estride;
            const size_t total_stage = 2 * ((slot_b + 63) & ~size_t(63));
            im_->ensure_pf_stage(slot_b);
            im_->pingpong_on = true;
            if (auto_vram) {
                vram_budget = (vram_budget > total_stage) ? (vram_budget - total_stage) : 0;
            }
        }
    }

    struct InitTask { int si; int L; int e; };
    std::vector<InitTask> init_tasks;
    {
        // B2.3: Hybrid Full-VRAM Early-Layer Packer (default-ON on single-GPU raw_v2 Xe2, zero env vars):
        // Packs ~18-24 early/compact layers at 100% VRAM (`layer_all_vram==true` -> ZERO evw.wait() syncs!)
        // while retaining a 22% dynamic ARCH-12 hot pool on remaining layers (+32.4% Plain TG on Arc Pro B70!).
        im_->hybrid_packer_on = im_->use_xe2 && (im_->n_raw_v2_layers > 0) && peer_devs.empty();
        struct PlanItem { int L; int e; };
        std::vector<PlanItem> planned;
        if (im_->hybrid_packer_on) {
            std::vector<uint8_t> act_mask;
            const std::vector<uint8_t>* mask_ptr = nullptr;
            if (im_->emask.active()) {
                act_mask.assign(static_cast<size_t>(NL) * Impl::NE, 1u);
                for (int L = 0; L < NL; ++L)
                    for (int e = 0; e < Impl::NE; ++e)
                        if (im_->emask.is_masked(L, e)) act_mask[static_cast<size_t>(L) * Impl::NE + e] = 0u;
                mask_ptr = &act_mask;
            }
            const auto hplan = v3::plan_hybrid_vram_placement_v3(
                NL, Impl::NE, im_->layer_pstride, vram_budget, mask_ptr, 0.22, true);
            planned.reserve(hplan.pairs.size());
            for (const auto& pr : hplan.pairs) planned.push_back({pr.layer, pr.expert});
        } else {
            size_t planned_bytes = 0;
            for (int e = 0; e < Impl::NE; ++e) {
                bool any_added = false;
                for (int L = 0; L < NL; ++L) {
                    if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
                    const size_t sb = im_->layer_pstride[L];
                    if (sb > 0 && planned_bytes + sb <= vram_budget) {
                        planned_bytes += sb;
                        planned.push_back({L, e});
                        any_added = true;
                    }
                }
                if (!any_added) break;
            }
        }
        const size_t slab_cap = std::max<size_t>(im_->max_estride, slab_mb << 20);
        init_tasks.reserve(planned.size());
        size_t idx = 0;
        while (idx < planned.size()) {
            size_t end = idx;
            size_t slab_bytes = 0;
            while (end < planned.size()) {
                const size_t sb = im_->layer_pstride[planned[end].L];
                if (slab_bytes + sb > slab_cap && end > idx) break;
                slab_bytes += sb;
                ++end;
            }
            uint8_t* mem = sycl::malloc_device<uint8_t>(slab_bytes, Q());
            if (!mem) break;
            dev_bytes_allocated() += slab_bytes;
            im_->vram_slabs.push_back({mem, slab_bytes});
            im_->vram_bytes_total += slab_bytes;
            size_t off = 0;
            for (size_t j = idx; j < end; ++j) {
                const int L = planned[j].L;
                const int e = planned[j].e;
                uint8_t* base = mem + off;
                const int si = static_cast<int>(im_->slots.size());
                im_->slots.push_back({base, base + im_->layer_pg[L], base + im_->layer_pg[L] + im_->layer_pu[L], -1, -1, 0, L});
                init_tasks.push_back({si, L, e});
                if (im_->layer_raw_v2[L] && layer_packed_stride[L] > im_->layer_pstride[L]) {
                    im_->st.raw_vram_reclaimed_bytes += (layer_packed_stride[L] - im_->layer_pstride[L]);
                }
                off += im_->layer_pstride[L];
            }
            idx = end;
        }
    }
    const size_t uniform_equiv_bytes = im_->slots.size() * uniform_max_stride;
    im_->st.compact_vram_saved_bytes = (uniform_equiv_bytes > im_->vram_bytes_total)
                                           ? (uniform_equiv_bytes - im_->vram_bytes_total)
                                           : 0;

    // 2. Populate initial Tier-1 VRAM slots evenly across all 41 layers (ZERO repacking for layer_raw_v2!).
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
                if (im_->use_xe2 && !im_->layer_raw_v2[tk.L] && Impl::layer_xe2_packable(d)) {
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
            sl.capacity_layer = tk.L;
            const size_t key = static_cast<size_t>(tk.L) * Impl::NE + tk.e;
            im_->vram_map[key] = tk.si;
            im_->h_exp_tbl[key] = {sl.gate, sl.up, sl.down,
                                   v3::kExpFlagGpuAccessible | v3::kExpFlagVramResident, 0u};
            ++im_->layer_vram_cnt[tk.L];
            ++im_->layer_gpu_acc_cnt[tk.L];
        }
        wait();
    }

    // Track 100%-VRAM layers & evict OS page cache covering VRAM-resident expert ranges (B2.4 cache_complement).
    {
        std::vector<std::pair<uint64_t, uint64_t>> vram_ranges;
        vram_ranges.reserve(init_tasks.size() * 3);
        for (const auto& tk : init_tasks) {
            const auto& d = im_->layers[tk.L];
            vram_ranges.emplace_back(d.gate_off + static_cast<uint64_t>(tk.e) * d.gate_exp_bytes, d.gate_exp_bytes);
            vram_ranges.emplace_back(d.up_off + static_cast<uint64_t>(tk.e) * d.up_exp_bytes, d.up_exp_bytes);
            vram_ranges.emplace_back(d.down_off + static_cast<uint64_t>(tk.e) * d.down_exp_bytes, d.down_exp_bytes);
        }
        im_->st.page_cache_evicted_bytes = im_->direct_ssd.evict_vram_resident_ranges(vram_ranges);
        for (int L = 0; L < NL; ++L) {
            const int need = im_->emask.active() ? im_->emask.layer_active_count(L) : Impl::NE;
            if (im_->layer_raw_v2[L] && im_->layer_vram_cnt[L] >= need) {
                im_->layer_full_vram_flag[L] = 1;
                ++im_->n_full_vram_layers;
            }
        }
        im_->st.full_vram_layers = im_->n_full_vram_layers;
    }

    // Allocate GPU resident expert pointer table [NL * NE] (671 KiB total VRAM); uploaded after Tier-3 USM setup!
    im_->d_exp_tbl = dalloc<l0v2::ExpertPtrTriple>(static_cast<size_t>(NL) * Impl::NE);

    // 2b. M1: Populate Multi-GPU Peer VRAM Expert Pools (dual Arc Pro B70 / dual B60, compact per-layer slots)
    if (!peer_devs.empty()) {
        auto all_devs = enum_gpu_devices();
        if (all_devs.size() >= 2) {
            const size_t max_act_str_p = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, 1536),
                                                  xe2::act_tok_stride(xe2::ActKind::Q8_K, 1536));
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
                std::vector<size_t> pg_p(NL), pu_p(NL), pd_p(NL), pstr_p(NL);
                size_t p_max_stride = 0;
                for (int L = 0; L < NL; ++L) {
                    const auto& d = im_->layers[L];
                    const bool pk = pp.use_xe2 && Impl::layer_xe2_packable(d);
                    pg_p[L] = ((pk ? xe2::packed_bytes(d.gate_fmt, d.ff, d.dim) : d.gate_exp_bytes) + 63) & ~size_t(63);
                    pu_p[L] = ((pk ? xe2::packed_bytes(d.up_fmt, d.ff, d.dim) : d.up_exp_bytes) + 63) & ~size_t(63);
                    pd_p[L] = ((pk ? xe2::packed_bytes(d.dn_fmt, d.dim, d.ff) : d.down_exp_bytes) + 63) & ~size_t(63);
                    pstr_p[L] = pg_p[L] + pu_p[L] + pd_p[L];
                    p_max_stride = std::max(p_max_stride, pstr_p[L]);
                }
                const size_t p_safe = static_cast<size_t>(static_cast<double>(pp.global_mem) * 0.88);
                const size_t p_ws_res = 512ull << 20;
                size_t p_budget = (p_safe > p_ws_res) ? (p_safe - p_ws_res) : 0;
                if (vram_budget_gb >= 0.0) {
                    const size_t cap_b = static_cast<size_t>(vram_budget_gb * 1073741824.0);
                    p_budget = std::min(p_budget, cap_b);
                }

                struct PeerPlan { int L; int e; };
                std::vector<PeerPlan> pplanned;
                size_t p_planned_bytes = 0;
                for (int e = 0; e < Impl::NE; ++e) {
                    bool added = false;
                    for (int L = 0; L < NL; ++L) {
                        const size_t key = static_cast<size_t>(L) * Impl::NE + e;
                        if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
                        if (pstr_p[L] > 0 && p_planned_bytes + pstr_p[L] <= p_budget) {
                            p_planned_bytes += pstr_p[L];
                            pplanned.push_back({L, e});
                            added = true;
                        }
                    }
                    if (!added && p_planned_bytes + p_max_stride > p_budget) break;
                }
                const size_t p_slab_cap = std::max<size_t>(p_max_stride, slab_mb << 20);
                std::vector<InitTask> ptasks;
                ptasks.reserve(pplanned.size());
                size_t pidx = 0;
                while (pidx < pplanned.size()) {
                    size_t pend = pidx, psb = 0;
                    while (pend < pplanned.size()) {
                        const size_t sb = pstr_p[pplanned[pend].L];
                        if (psb + sb > p_slab_cap && pend > pidx) break;
                        psb += sb;
                        ++pend;
                    }
                    uint8_t* mem = sycl::malloc_device<uint8_t>(psb, *pp.q);
                    if (!mem) break;
                    pp.slabs.push_back({mem, psb});
                    pp.vram_bytes += psb;
                    size_t off = 0;
                    for (size_t j = pidx; j < pend; ++j) {
                        const int L = pplanned[j].L, e = pplanned[j].e;
                        uint8_t* base = mem + off;
                        const int psi = static_cast<int>(pp.slots.size());
                        pp.slots.push_back({base, base + pg_p[L], base + pg_p[L] + pu_p[L], -1, -1, 0, L});
                        ptasks.push_back({psi, L, e});
                        off += pstr_p[L];
                    }
                    pidx = pend;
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
                        sl.capacity_layer = tk.L;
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

    // 3. Populate Tier-3 Host RAM pool (optional B2.3 USM host-pinned `vasync` respecting <= 38% Windows WDDM pin ceiling
    //    + safe pageable RAM overflow) with remaining experts up to strict OS/cgroup RAM safety floor!
    uint64_t ram_budget = 0;
    if (ram_budget_gb >= 0.0) {
        ram_budget = static_cast<uint64_t>(ram_budget_gb * 1073741824.0);
    } else if (const char* env_r = std::getenv("HY4S_RAM_BUDGET_GB")) {
        ram_budget = static_cast<uint64_t>(std::atof(env_r) * 1073741824.0);
    } else {
        const uint64_t avail = query_safe_ram_bytes();
        // Enforce a >= 4 GiB host-RAM safety floor (plus host_overhead_bytes + 3 GiB) so 31.5 GiB hosts never OOM
        // and overflow experts spill cleanly to Tier-4 SSD!
        const uint64_t keep = std::max<uint64_t>(host_overhead_bytes + (3ull << 30), 4ull << 30);
        ram_budget = (avail > keep) ? (avail - keep) : 0;
    }

    // Compute missing bytes per layer for B2.3 USM host-pinned `vasync` A/B planning.
    uint64_t total_missing_bytes = 0;
    std::vector<uint64_t> layer_missing_bytes(NL, 0);
    for (int L = 0; L < NL; ++L) {
        const auto& d = im_->layers[L];
        const size_t raw_eb = ((d.gate_exp_bytes + 63) & ~size_t(63)) +
                              ((d.up_exp_bytes + 63) & ~size_t(63)) +
                              ((d.down_exp_bytes + 63) & ~size_t(63));
        for (int e = 0; e < Impl::NE; ++e) {
            if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
            layer_missing_bytes[L] += raw_eb;
            total_missing_bytes += raw_eb;
        }
    }
    // B2.3: Respect Windows WDDM <= 38% pin ceiling; enable USM host-pinned `vasync` on unified-memory Intel Core Ultra UMA
    // (on discrete PCIe Arc Pro B70 with 28-core AVX-512 VNNI host, Hybrid Packer + local DDR5 `fused_gu_cpu` beats PCIe USM
    // zero-copy by +11.9% Plain TG / +8.5% DFly TG).
    const bool vasync_want = sku.is_uma && sku.allow_vasync_usm;
    const v3::VasyncHostRamInfoV3 hram_info = v3::query_host_ram_info_v3(query_safe_ram_bytes());
    const v3::VasyncUsmBudgetV3 usm_budget = v3::plan_vasync_usm_pin_budget_v3(
        total_missing_bytes, hram_info, host_overhead_bytes,
        sku.allow_vasync_usm && vasync_want && peer_devs.empty() && im_->n_raw_v2_layers > 0, true);
    const uint64_t eff_usm_cap = std::min(usm_budget.usm_pin_budget_bytes, ram_budget);
    std::vector<uint8_t> layer_want_usm(NL, 0);
    if (vasync_want && eff_usm_cap > 0) {
        // Pick complete non-full raw_v2 layers (smallest missing bytes first) so every chosen layer becomes 100% zero-sync!
        std::vector<int> cand_layers;
        for (int L = 0; L < NL; ++L) {
            if (im_->layer_raw_v2[L] && !im_->layer_full_vram_flag[L] && layer_missing_bytes[L] > 0) {
                cand_layers.push_back(L);
            }
        }
        std::stable_sort(cand_layers.begin(), cand_layers.end(), [&](int a, int b) {
            return layer_missing_bytes[a] < layer_missing_bytes[b];
        });
        uint64_t usm_planned = 0;
        for (int L : cand_layers) {
            if (usm_planned + layer_missing_bytes[L] <= eff_usm_cap) {
                layer_want_usm[L] = 1;
                usm_planned += layer_missing_bytes[L];
            }
        }
        if (usm_planned > 0) {
            im_->usm_host_pool.init(Q(), usm_planned + (64ull << 20));
            im_->vasync_on = true;
        }
    }

    struct RamTask {
        int L = 0;
        int e = 0;
        size_t chunk_idx = 0;
        size_t off_g = 0, off_u = 0, off_d = 0;
        uint8_t* usm_base = nullptr;
        bool want_pack = false;
    };
    std::vector<RamTask> ram_tasks;
    constexpr size_t kRamChunk = 256ull << 20;  // 256 MiB host chunks (capped strictly to remaining ram_budget!)
    size_t cur_chunk_idx = 0, cur_chunk_cap = 0, cur_pos = 0;
    uint64_t ram_used = 0;
    std::vector<bool> layer_want_pack(NL, false);
    std::vector<size_t> layer_ram_eg(NL, 0), layer_ram_eu(NL, 0), layer_ram_ed(NL, 0), layer_ram_eb(NL, 0);
    for (int L = 0; L < NL; ++L) {
        const auto& d = im_->layers[L];
        const size_t raw_eb = ((d.gate_exp_bytes + 63) & ~size_t(63)) +
                              ((d.up_exp_bytes + 63) & ~size_t(63)) +
                              ((d.down_exp_bytes + 63) & ~size_t(63));
        const size_t pack_eb = layer_packed_stride[L];
        const bool want_pack = !im_->layer_raw_v2[L] && im_->ram_prepack_on && Impl::layer_xe2_packable(d) &&
                               (ram_prepack_force || pack_eb * 100 <= raw_eb * 120);
        layer_want_pack[L] = want_pack;
        layer_ram_eg[L] = want_pack ? im_->layer_pg[L] : ((d.gate_exp_bytes + 63) & ~size_t(63));
        layer_ram_eu[L] = want_pack ? im_->layer_pu[L] : ((d.up_exp_bytes + 63) & ~size_t(63));
        layer_ram_ed[L] = want_pack ? im_->layer_pd[L] : ((d.down_exp_bytes + 63) & ~size_t(63));
        layer_ram_eb[L] = layer_ram_eg[L] + layer_ram_eu[L] + layer_ram_ed[L];
    }
    // Pass 3a: Populate complete USM host-pinned `vasync` layers first (UMA Core Ultra only).
    std::vector<uint8_t> ram_assigned(static_cast<size_t>(NL) * Impl::NE, 0u);
    for (int L = 0; L < NL; ++L) {
        if (!layer_want_usm[L] || layer_want_pack[L]) continue;
        const size_t eg = layer_ram_eg[L], eu = layer_ram_eu[L], ebytes = layer_ram_eb[L];
        const size_t pack_eb = layer_packed_stride[L];
        for (int e = 0; e < Impl::NE; ++e) {
            if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
            if (ram_used + ebytes > ram_budget) break;
            uint8_t* usm_ptr = im_->usm_host_pool.alloc(ebytes);
            if (!usm_ptr) break;
            ram_tasks.push_back({L, e, 0, 0, eg, eg + eu, usm_ptr, false});
            ram_assigned[key] = 1u;
            if (im_->layer_raw_v2[L] && pack_eb > ebytes) {
                im_->st.raw_ram_reclaimed_bytes += (pack_eb - ebytes);
            }
            ram_used += ebytes;
        }
    }
    // Pass 3b (I2 + I10): Hybrid Reserve-Then-Layer-Major Tier-3 pageable RAM packing:
    //   1. Reserve up to 32 RAM slots per partial layer round-robin so EVERY partial layer can
    //      preserve evicted VRAM experts in RAM (I2) and perform post-prefill warmup (I10).
    //   2. Pack all remaining RAM budget layer-major (smallest/earliest layers first) to maximize
    //      total RAM experts and preserve 100%-RAM early layers on heavy-SSD quants like Q3_K_S!
    auto try_add_ram_slot = [&](int L, int e) -> bool {
        if (im_->emask.active() && im_->emask.is_masked(L, e)) return false;
        const size_t key = static_cast<size_t>(L) * Impl::NE + e;
        if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0 || ram_assigned[key]) return false;
        const size_t eg = layer_ram_eg[L], eu = layer_ram_eu[L], ebytes = layer_ram_eb[L];
        const size_t pack_eb = layer_packed_stride[L];
        if (ram_used + ebytes > ram_budget) return false;
        if (im_->ram_chunks.empty() || cur_pos + ebytes > cur_chunk_cap) {
            const size_t rem_b = static_cast<size_t>(ram_budget - ram_used);
            const size_t alloc_b = std::max(ebytes, std::min(kRamChunk, rem_b));
            im_->ram_chunks.emplace_back(alloc_b);
            cur_chunk_idx = im_->ram_chunks.size() - 1;
            cur_chunk_cap = alloc_b;
            cur_pos = 0;
        }
        ram_tasks.push_back({L, e, cur_chunk_idx, cur_pos, cur_pos + eg, cur_pos + eg + eu, nullptr, layer_want_pack[L]});
        ram_assigned[key] = 1u;
        if (im_->layer_raw_v2[L] && pack_eb > ebytes) {
            im_->st.raw_ram_reclaimed_bytes += (pack_eb - ebytes);
        }
        cur_pos += ebytes;
        ram_used += ebytes;
        return true;
    };
    constexpr int kReservePerLayer = 32;
    std::vector<int> layer_ram_reserved(NL, 0);
    for (int r = 0; r < kReservePerLayer; ++r) {
        bool any_added = false;
        for (int L = 0; L < NL; ++L) {
            if (layer_ram_reserved[L] >= kReservePerLayer) continue;
            for (int e = 0; e < Impl::NE; ++e) {
                const size_t key = static_cast<size_t>(L) * Impl::NE + e;
                if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0 || ram_assigned[key]) continue;
                if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
                if (try_add_ram_slot(L, e)) {
                    ++layer_ram_reserved[L];
                    any_added = true;
                }
                break;
            }
        }
        if (!any_added) break;
    }
    for (int L = 0; L < NL; ++L) {
        for (int e = 0; e < Impl::NE; ++e) {
            if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0 || ram_assigned[key]) continue;
            if (!try_add_ram_slot(L, e)) {
                ++im_->n_ssd;
            }
        }
    }
    if (!ram_tasks.empty()) {
        std::atomic<size_t> next_r{0};
        std::atomic<int> ok_ram{0}, ok_prepack{0}, ok_usm{0}, fail_ram{0};
        std::vector<std::atomic<int>> layer_usm_ok(NL);
        for (int L = 0; L < NL; ++L) layer_usm_ok[L].store(0);
        im_->pool.run([&](int) {
            std::vector<uint8_t> gbuf, ubuf, dbuf;
            for (;;) {
                const size_t ri = next_r.fetch_add(1, std::memory_order_relaxed);
                if (ri >= ram_tasks.size()) break;
                const auto& tk = ram_tasks[ri];
                const auto& d = im_->layers[tk.L];
                uint8_t* base = tk.usm_base ? tk.usm_base : im_->ram_chunks[tk.chunk_idx].data();
                uint8_t* gp = base + tk.off_g;
                uint8_t* up = base + tk.off_u;
                uint8_t* dp = base + tk.off_d;
                if (tk.want_pack) {
                    gbuf.resize(d.gate_exp_bytes);
                    ubuf.resize(d.up_exp_bytes);
                    dbuf.resize(d.down_exp_bytes);
                    if (!im_->file.read_at(d.gate_off + static_cast<uint64_t>(tk.e) * d.gate_exp_bytes, gbuf.data(), d.gate_exp_bytes) ||
                        !im_->file.read_at(d.up_off + static_cast<uint64_t>(tk.e) * d.up_exp_bytes, ubuf.data(), d.up_exp_bytes) ||
                        !im_->file.read_at(d.down_off + static_cast<uint64_t>(tk.e) * d.down_exp_bytes, dbuf.data(), d.down_exp_bytes)) {
                        fail_ram.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    xe2::pack_weights_host(d.gate_fmt, gbuf.data(), gp, d.ff, d.dim);
                    xe2::pack_weights_host(d.up_fmt, ubuf.data(), up, d.ff, d.dim);
                    xe2::pack_weights_host(d.dn_fmt, dbuf.data(), dp, d.dim, d.ff);
                    im_->ram_map[static_cast<size_t>(tk.L) * Impl::NE + tk.e] = {gp, up, dp, true};
                    ok_ram.fetch_add(1, std::memory_order_relaxed);
                    ok_prepack.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (!im_->file.read_at(d.gate_off + static_cast<uint64_t>(tk.e) * d.gate_exp_bytes, gp, d.gate_exp_bytes) ||
                        !im_->file.read_at(d.up_off + static_cast<uint64_t>(tk.e) * d.up_exp_bytes, up, d.up_exp_bytes) ||
                        !im_->file.read_at(d.down_off + static_cast<uint64_t>(tk.e) * d.down_exp_bytes, dp, d.down_exp_bytes)) {
                        fail_ram.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    im_->ram_map[static_cast<size_t>(tk.L) * Impl::NE + tk.e] = {gp, up, dp, false};
                    ok_ram.fetch_add(1, std::memory_order_relaxed);
                    if (tk.usm_base) {
                        ok_usm.fetch_add(1, std::memory_order_relaxed);
                        layer_usm_ok[tk.L].fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        im_->n_ram = ok_ram.load();
        im_->n_ram_prepacked = ok_prepack.load();
        im_->n_usm_pinned = ok_usm.load();
        im_->n_ssd += fail_ram.load();
        // Activate zero-sync `vasync` ONLY on layers where 100% of active experts are VRAM + USM host-pinned!
        for (int L = 0; L < NL; ++L) {
            if (!layer_want_usm[L]) continue;
            const int need = im_->emask.active() ? im_->emask.layer_active_count(L) : Impl::NE;
            im_->layer_gpu_acc_cnt[L] = im_->layer_vram_cnt[L] + layer_usm_ok[L].load();
            if (im_->layer_raw_v2[L] && im_->layer_gpu_acc_cnt[L] >= need) {
                im_->layer_vasync_on[L] = 1;
                ++im_->n_vasync_layers;
                for (int e = 0; e < Impl::NE; ++e) {
                    const size_t key = static_cast<size_t>(L) * Impl::NE + e;
                    if (im_->vram_map[key] >= 0) continue;
                    const auto& rl = im_->ram_map[key];
                    if (rl.gate) {
                        im_->h_exp_tbl[key] = {rl.gate, rl.up, rl.down,
                                               v3::kExpFlagGpuAccessible | v3::kExpFlagUsmHostPinned, 0u};
                    }
                }
            }
        }
        im_->st.vasync_layers = im_->n_vasync_layers;
        im_->st.usm_pinned_experts = im_->n_usm_pinned;
        im_->st.usm_pinned_bytes = im_->usm_host_pool.used_bytes();
    }
    im_->ram_bytes_total = static_cast<size_t>(ram_used);

    // Upload GPU resident expert pointer table [NL * NE] (includes both Tier-1 VRAM and active B2.3 USM `vasync` layers!).
    Q().memcpy(im_->d_exp_tbl, im_->h_exp_tbl.data(),
               im_->h_exp_tbl.size() * sizeof(l0v2::ExpertPtrTriple)).wait();

    // 4. Allocate decode/verify device scratch (tiny; ws_v2_dec preallocated ONCE for command_graph stability!)
    im_->d_jobs = dalloc<xe2::MoeJob>(16 * 16);
    im_->h_jobs = halloc<xe2::MoeJob>(16 * 16);
    im_->d_jobs_v2 = dalloc<l0v2::MoeJobV2>(16 * 16);
    im_->h_jobs_v2 = halloc<l0v2::MoeJobV2>(16 * 16);
    im_->d_njobs_v2 = dalloc<int32_t>(4);
    im_->d_v2_items = dalloc<xe2_v2::RawMoeItem>(Impl::NE);
    for (int s = 0; s < 2; ++s) {
        im_->h_v2_items[s] = halloc<xe2_v2::RawMoeItem>(Impl::NE);
    }
    im_->d_zout_ram_tmp = dalloc<float>(16 * 1536);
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
    if (im_->n_raw_v2_layers > 0) {
        if (!im_->ws_v2_dec.ensure_decode(Q(), 128, 8, 1536, 1536, true)) {
            err = "SyGgufExperts: failed to allocate ws_v2_dec";
            return false;
        }
    }
    if (im_->n_dec_v3_layers > 0) {
        if (!im_->ws_v3_dec.ensure(Q(), 128, 8, 1536, 1536, true)) {
            err = "SyGgufExperts: failed to allocate ws_v3_dec";
            return false;
        }
    }
    im_->cooldown.resize(im_->slots.size());
    im_->slot_inflight.assign(im_->slots.size(), 0);

    im_->ready = true;
    const std::string pdesc = peer_describe();
    const auto ce = im_->l0_ce.info();
    std::fprintf(stderr,
        "[gguf-experts] quant=%s sku=%s (%s raw_v2=%d/%d dec_v3=%d/%d GPU + %s/%s CPU %d thr, dio=%s): "
        "%zu VRAM slots (%.2f GiB, %.1f%%, full_vram_layers=%d/%d, vasync_layers=%d, usm=%d, raw reclaimed %.2f GiB)%s%s, "
        "%d RAM (%.2f GiB), %d SSD [l0v2=%d ce=%d ring=%d]\n",
        info.quant_label.c_str(), sku.sku_name, im_->use_xe2 ? "Xe2-ESIMD-V3" : "Portable-SG32",
        im_->n_raw_v2_layers, NL, im_->n_dec_v3_layers, NL,
        turbo_v3::fused_cpu_active_tier_name_v3(), im_->isa_name.c_str(), im_->nth,
        direct_io_backend_name(),
        im_->slots.size(), im_->vram_bytes_total / 1073741824.0,
        100.0 * static_cast<double>(im_->slots.size()) / static_cast<double>(NL * Impl::NE),
        im_->n_full_vram_layers, NL, im_->n_vasync_layers, im_->n_usm_pinned,
        im_->st.raw_vram_reclaimed_bytes / 1073741824.0,
        !pdesc.empty() ? ", peers: " : "", pdesc.c_str(),
        im_->n_ram, im_->ram_bytes_total / 1073741824.0, im_->n_ssd,
        ce.l0_v2_detected ? 1 : 0, ce.using_copy_engine ? 1 : 0, im_->stream_ring.num_slots());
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
int SyGgufExperts::ram_prepacked_experts() const { return im_->n_ram_prepacked; }
int SyGgufExperts::ssd_experts() const { return im_->n_ssd; }
int SyGgufExperts::nthreads() const { return im_->nth; }
const char* SyGgufExperts::cpu_isa_name() const { return im_->isa_name.c_str(); }
bool SyGgufExperts::compact_slots_active() const { return im_->compact_slots_on; }
bool SyGgufExperts::pingpong_active() const { return im_->pingpong_on; }
bool SyGgufExperts::prefill_gpu_only(int moe_layer, int T) const {
    if (!im_->ready || T < 64 || !im_->use_xe2 || moe_layer < 0 || moe_layer >= static_cast<int>(im_->layers.size())) return false;
    if (!im_->layer_raw_v2[moe_layer] && !Impl::layer_xe2_packable(im_->layers[moe_layer])) return false;
    for (const auto& pr : im_->peers) {
        if (!pr.use_xe2 || !pr.p2p_ok) return false;
    }
    return true;
}

bool SyGgufExperts::layer_raw_v2(int moe_layer) const {
    return im_->ready && moe_layer >= 0 && moe_layer < static_cast<int>(im_->layer_raw_v2.size()) && im_->layer_raw_v2[moe_layer] != 0;
}
bool SyGgufExperts::layer_dec_v3(int moe_layer) const {
    return im_->ready && moe_layer >= 0 && moe_layer < static_cast<int>(im_->layer_dec_v3.size()) && im_->layer_dec_v3[moe_layer] != 0;
}
bool SyGgufExperts::all_layers_raw_v2() const {
    return im_->ready && !im_->layers.empty() && im_->n_raw_v2_layers == static_cast<int>(im_->layers.size());
}
bool SyGgufExperts::layer_all_vram(int moe_layer) const {
    if (!layer_raw_v2(moe_layer) || !im_->peers.empty()) return false;
    const int need = im_->emask.active() ? im_->emask.layer_active_count(moe_layer) : Impl::NE;
    return im_->layer_vram_cnt[moe_layer] >= need || im_->layer_vasync_on[moe_layer] != 0;
}
int SyGgufExperts::raw_v2_layers() const { return im_->n_raw_v2_layers; }
int SyGgufExperts::dec_v3_layers() const { return im_->n_dec_v3_layers; }
int SyGgufExperts::full_vram_layers() const { return im_->n_full_vram_layers; }
int SyGgufExperts::vasync_layers() const { return im_->n_vasync_layers; }
int SyGgufExperts::usm_pinned_experts() const { return im_->n_usm_pinned; }
const char* SyGgufExperts::fused_cpu_tier_name() const { return turbo_v3::fused_cpu_active_tier_name_v3(); }
const char* SyGgufExperts::direct_io_backend_name() const {
    if (im_->direct_ssd.is_open()) return im_->direct_ssd.backend_name();
#if defined(_WIN32)
    return "win_overlapped_cached";
#else
    return "posix_pread";
#endif
}
void SyGgufExperts::note_zero_sync_layer(int moe_layer, int T) {
    if (moe_layer < 0 || moe_layer >= static_cast<int>(im_->layers.size())) return;
    im_->st.vram_hits += static_cast<uint64_t>(T) * 16u;
    ++im_->st.wddm_evw_waits_avoided;
    if (im_->layer_vasync_on[moe_layer]) ++im_->st.vasync_zero_sync_layers_run;
    else ++im_->st.full_vram_zero_sync_layers_run;
}
int SyGgufExperts::stream_ring_slots() const { return im_->stream_ring.num_slots(); }
l0v2::CopyEngineInfo SyGgufExperts::copy_engine_info() const { return im_->l0_ce.info(); }
const l0v2::ExpertPtrTriple* SyGgufExperts::layer_exp_table(int moe_layer) const {
    if (!im_->d_exp_tbl || moe_layer < 0 || moe_layer >= static_cast<int>(im_->layers.size())) return nullptr;
    return im_->d_exp_tbl + static_cast<size_t>(moe_layer) * Impl::NE;
}
bool SyGgufExperts::has_peers() const { return !im_->peers.empty(); }
bool SyGgufExperts::expert_mask_active() const { return im_->emask.active(); }

bool SyGgufExperts::can_gpu_prelaunch_vram(int moe_layer, int T) const {
    return im_->ready && im_->peers.empty() && layer_raw_v2(moe_layer) && T >= 1 && T <= l0v2::kMaxTokV2 && !im_->slots.empty();
}

void SyGgufExperts::launch_gpu_vram_pre(int moe_layer, int T,
                                        const int32_t* d_idx, const float* d_w,
                                        const float* z_dev, float* zout_gpu_dev) {
    const auto& d = im_->layers[moe_layer];
    if (im_->layer_dec_v3[moe_layer]) {
        // B2.2: Single-launch fused job-prep + token Q8_1 quant + 3-launch MT=1 K-split raw-GGUF decode v3
        // (7 -> 4 total launches/layer, kills 90%-96.9% padded 32-row DPAS waste, 0 B spills @ GRF128!).
        xe2_v3::prep_resident_jobs_and_quant_v3(
            Q(), d_idx, d_w,
            im_->d_exp_tbl + static_cast<size_t>(moe_layer) * Impl::NE,
            im_->d_jobs_v2, im_->d_njobs_v2, z_dev, im_->ws_v3_dec,
            T, Impl::NE, 16, d.dim, v3::kExpFlagGpuAccessible);
        xe2_v3::moe_decode_raw_prequant_v3(
            Q(), d.gate_fmt, d.up_fmt, d.dn_fmt,
            im_->d_jobs_v2, im_->d_njobs_v2, T * 16, T,
            zout_gpu_dev, im_->ws_v3_dec, d.dim, d.ff, im_->swiglu_clamp);
    } else {
        l0v2::gpu_prep_resident_jobs(Q(), d_idx, d_w,
                                     im_->d_exp_tbl + static_cast<size_t>(moe_layer) * Impl::NE,
                                     im_->d_jobs_v2, im_->d_njobs_v2, T, Impl::NE, 16);
        xe2_v2::moe_decode_raw_v2(Q(), d.gate_fmt, d.up_fmt, d.dn_fmt,
                                  im_->d_jobs_v2, im_->d_njobs_v2, T * 16, T,
                                  z_dev, zout_gpu_dev, im_->ws_v2_dec, d.dim, d.ff, im_->swiglu_clamp);
    }
    ++im_->st.gpu_resident_dec_layers;
}

void SyGgufExperts::finish_decode_with_prelaunched_vram(int moe_layer, int T,
                                                        const float* z_dev, const float* z_host,
                                                        const int32_t* idx_host, const float* w_host,
                                                        const float* zout_gpu_dev,
                                                        float* zout_dev, float* zout_host_tmp) {
    const double tg0 = wall_s();
    const auto& d = im_->layers[moe_layer];
    const int D = d.dim, F = d.ff;
    const size_t nz = static_cast<size_t>(T) * D;
    const bool q1_stream_ram = Impl::layer_has_q1_0(d);

    struct RamMiss { int tok; int exp; float w; };
    std::vector<RamMiss> ram_gpu_misses;
    std::vector<std::tuple<int, int, float>> cpu_jobs;
    const size_t npeers = im_->peers.size();
    struct PeerHitRec { int tok; int exp; int slot; float weight; };
    std::vector<std::vector<PeerHitRec>> peer_hits(npeers);
    for (size_t pi = 0; pi < npeers; ++pi) im_->peers[pi].dec_launched = false;

    for (int t = 0; t < T; ++t) {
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
            ++im_->total_hit_cnt[key];
            im_->freq_score[key] += 1.0f;
            if (t == 0 && k < 16) im_->prev_hot_exp[static_cast<size_t>(moe_layer) * 16 + k] = e;
            const int si = im_->vram_map[key];
            const int po = im_->peer_owner[key];
            const auto& rl = im_->ram_map[key];
            if (si >= 0) {
                im_->slots[si].last_use = im_->step_clock;
                ++im_->st.vram_hits;
            } else if (po >= 0) {
                peer_hits[po].push_back({t, e, im_->peer_slot[key], w});
                ++im_->st.peer_vram_hits;
            } else if (q1_stream_ram && rl.gate != nullptr && !rl.is_packed) {
                // Format-only policy (0-ULP T=1 == T=2..8): stream Q1_0 RAM misses via L0 V2 CE (57.3 GB/s) -> GPU;
                // non-Q1_0 RAM misses run concurrently on AVX-512 CPU (verified +26.2% DFly TG / +14.1% Plain TG on Arc B70!).
                ram_gpu_misses.push_back({t, e, w});
                ++im_->st.cpu_ram_hits;
            } else {
                cpu_jobs.emplace_back(t, e, w);
            }
        }
    }

    // Issue non-blocking next-layer SSD prefetch hints for cold Tier-4 experts while CPU + GPU execute!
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

    // Start from already-launched GPU VRAM output (in-order Q() guarantees zout_gpu_dev is ready!).
    if (zout_dev != zout_gpu_dev) {
        d2d(zout_dev, zout_gpu_dev, nz * sizeof(float));
    }

    // Stream Q1_0 raw RAM misses via L0 V2 Copy Engine + ExpertStreamRing + moe_decode_raw_v2 (deterministic ascending expert_id!).
    if (!ram_gpu_misses.empty()) {
        std::vector<int> exp_map(Impl::NE, -1);
        std::vector<int> uniq_exps;
        std::vector<l0v2::MoeJobV2> jobs;
        uniq_exps.reserve(ram_gpu_misses.size());
        for (const auto& rm : ram_gpu_misses) {
            if (exp_map[rm.exp] < 0) {
                exp_map[rm.exp] = static_cast<int>(uniq_exps.size());
                uniq_exps.push_back(rm.exp);
            }
        }
        std::sort(uniq_exps.begin(), uniq_exps.end());
        for (size_t i = 0; i < uniq_exps.size(); ++i) exp_map[uniq_exps[i]] = static_cast<int>(i);
        jobs.assign(uniq_exps.size(), l0v2::MoeJobV2{});
        for (size_t i = 0; i < uniq_exps.size(); ++i) jobs[i].expert_id = uniq_exps[i];
        for (const auto& rm : ram_gpu_misses) {
            auto& jb = jobs[exp_map[rm.exp]];
            if (jb.ntok < l0v2::kMaxTokV2) {
                jb.tok[jb.ntok] = rm.tok;
                jb.p[jb.ntok] = rm.w;
                ++jb.ntok;
            }
        }
        const size_t eg = im_->layer_pg[moe_layer];
        const size_t eu = im_->layer_pu[moe_layer];
        const size_t estride = im_->layer_pstride[moe_layer];
        if (!im_->stream_ring.active()) {
            if (!im_->l0_ce.active()) im_->l0_ce.init(Q(), "hy4flash");
            im_->stream_ring.init(Q(), im_->l0_ce, 64, std::max(estride, im_->max_raw_estride), 128ull << 20, true);
        }
        const int max_w = std::max(1, std::min(64, im_->stream_ring.num_slots()));
        for (size_t w0 = 0; w0 < uniq_exps.size(); w0 += static_cast<size_t>(max_w)) {
            const int wn = static_cast<int>(std::min<size_t>(max_w, uniq_exps.size() - w0));
            std::vector<int> wslots(wn);
            for (int bi = 0; bi < wn; ++bi) wslots[bi] = im_->stream_ring.acquire_next_slot();
            auto copy_one = [&](int bi) {
                const int e = uniq_exps[w0 + bi];
                const auto& rl = im_->ram_map[static_cast<size_t>(moe_layer) * Impl::NE + e];
                uint8_t* dst = im_->stream_ring.slot(wslots[bi]).host_ptr;
                std::memcpy(dst, rl.gate, d.gate_exp_bytes);
                std::memcpy(dst + eg, rl.up, d.up_exp_bytes);
                std::memcpy(dst + eg + eu, rl.down, d.down_exp_bytes);
            };
            if (wn >= 4) {
                std::atomic<int> next_i{0};
                im_->pool.run([&](int) {
                    for (;;) {
                        const int bi = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (bi >= wn) break;
                        copy_one(bi);
                    }
                });
            } else {
                for (int bi = 0; bi < wn; ++bi) copy_one(bi);
            }
            for (int bi = 0; bi < wn; ++bi) {
                im_->stream_ring.submit_h2d(wslots[bi], nullptr, estride, moe_layer, uniq_exps[w0 + bi]);
                const uint8_t* dp = im_->stream_ring.slot(wslots[bi]).dev_ptr;
                auto jb = jobs[w0 + bi];
                jb.gate = dp;
                jb.up = dp + eg;
                jb.down = dp + eg + eu;
                im_->h_jobs_v2[bi] = jb;
            }
            im_->stream_ring.barrier_compute_for_wave(Q(), wslots.data(), wn);
            const int32_t nj_val = wn;
            Q().memcpy(im_->d_jobs_v2, im_->h_jobs_v2, static_cast<size_t>(wn) * sizeof(l0v2::MoeJobV2));
            Q().memcpy(im_->d_njobs_v2, &nj_val, sizeof(int32_t));
            if (im_->layer_dec_v3[moe_layer]) {
                xe2_v3::moe_decode_raw_prequant_v3(
                    Q(), d.gate_fmt, d.up_fmt, d.dn_fmt,
                    im_->d_jobs_v2, im_->d_njobs_v2, wn, T,
                    im_->d_zout_ram_tmp, im_->ws_v3_dec, D, F, im_->swiglu_clamp);
            } else {
                xe2_v2::moe_decode_raw_v2(Q(), d.gate_fmt, d.up_fmt, d.dn_fmt,
                                          im_->d_jobs_v2, im_->d_njobs_v2, wn, T,
                                          z_dev, im_->d_zout_ram_tmp, im_->ws_v2_dec, D, F, im_->swiglu_clamp);
            }
            Impl::add_dev(zout_dev, im_->d_zout_ram_tmp, nz);
            sycl::event ev_done = Q().ext_oneapi_submit_barrier();
            im_->stream_ring.mark_wave_consumed(wslots.data(), wn, ev_done);
            ++im_->st.ce_waves;
        }
        im_->st.ce_ring_slots_submitted = im_->stream_ring.stats().slots_submitted;
        im_->st.ce_bytes_transferred = im_->stream_ring.stats().bytes_transferred;
    }

    // Execute CPU misses concurrently with GPU queue!
    std::vector<float> cpu_tmp_vec;
    float* cpu_out = zout_host_tmp;
    if (!cpu_out && !cpu_jobs.empty()) {
        cpu_tmp_vec.resize(nz);
        cpu_out = cpu_tmp_vec.data();
    }
    if (!cpu_jobs.empty()) {
        im_->run_cpu_misses(moe_layer, T, z_host, cpu_jobs, cpu_out);
        h2d(im_->d_zout_ram_tmp, cpu_out, nz * sizeof(float));
        Impl::add_dev(zout_dev, im_->d_zout_ram_tmp, nz);
    }
    if (!zout_host_tmp && !cpu_jobs.empty()) wait();
    im_->st.gpu_seconds += wall_s() - tg0;
}

bool SyGgufExperts::run_layer_superchunk(int moe_layer, int N_sc,
                                         const int8_t* xq_tok_dev, const float* dx_tok_dev,
                                         const int32_t* idx_host, const float* w_host,
                                         float* zout_sc_dev) {
    if (!im_->ready || !layer_raw_v2(moe_layer) || N_sc <= 0) return false;
    const double tg0 = wall_s();
    l0v2::SuperchunkLayerCsr csr;
    l0v2::build_superchunk_csr(idx_host, w_host, N_sc, 16, Impl::NE, csr);
    if (moe_layer == 0) im_->prefill_tokens_acc += N_sc;
    const bool ok = im_->run_raw_v2_prefill_csr(moe_layer, N_sc, xq_tok_dev, dx_tok_dev, csr, zout_sc_dev);
    if (ok) ++im_->st.layer_major_sweeps;
    im_->st.gpu_seconds += wall_s() - tg0;
    return ok;
}

void SyGgufExperts::prefetch_layer_cold_async(int next_moe_layer) {
    if (!im_->ready || !im_->stream_ring.active() || !im_->peers.empty()) return;
    if (next_moe_layer < 0 || next_moe_layer >= static_cast<int>(im_->layers.size())) return;
    if (!im_->layer_raw_v2[next_moe_layer] || im_->layer_full_vram_flag[next_moe_layer]) return;

    im_->cancel_or_drain_layer_prefetch();

    const int max_pf = std::max(0, std::min(64, im_->stream_ring.num_slots() / 2));
    if (max_pf <= 0) return;

    std::vector<int> cands;
    cands.reserve(max_pf);
    for (int e = 0; e < Impl::NE && static_cast<int>(cands.size()) < max_pf; ++e) {
        if (im_->emask.active() && im_->emask.is_masked(next_moe_layer, e)) continue;
        const size_t key = static_cast<size_t>(next_moe_layer) * Impl::NE + e;
        if (im_->vram_map[key] >= 0) continue;
        cands.push_back(e);
    }
    if (cands.empty()) return;

    const int n_pf = static_cast<int>(cands.size());
    im_->next_pf.layer = next_moe_layer;
    im_->next_pf.exp_ids = std::move(cands);
    im_->next_pf.ring_slots.resize(n_pf);
    im_->next_pf.exp_to_slot.assign(Impl::NE, -1);
    im_->next_pf.ram_exps = 0;
    im_->next_pf.ssd_exps = 0;
    im_->next_pf.ssd_bytes = 0;
    for (int i = 0; i < n_pf; ++i) {
        const int sl = im_->stream_ring.acquire_next_slot();
        im_->next_pf.ring_slots[i] = sl;
        im_->next_pf.exp_to_slot[im_->next_pf.exp_ids[i]] = sl;
    }
    im_->next_pf.active = true;

    const size_t eg = im_->layer_pg[next_moe_layer];
    const size_t eu = im_->layer_pu[next_moe_layer];
    const size_t estride = im_->layer_pstride[next_moe_layer];

    im_->next_pf.fut = std::async(std::launch::async, [this, next_moe_layer, n_pf, eg, eu, estride]() {
        const auto& d = im_->layers[next_moe_layer];
        std::atomic<uint64_t> ssd_b{0};
        constexpr int kBatch = 8;
        for (int b0 = 0; b0 < n_pf; b0 += kBatch) {
            const int bn = std::min(kBatch, n_pf - b0);
            std::atomic<int> next_i{0};
            im_->pool.run([&](int) {
                for (;;) {
                    const int li = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (li >= bn) break;
                    const int bi = b0 + li;
                    const int e = im_->next_pf.exp_ids[bi];
                    const int sl = im_->next_pf.ring_slots[bi];
                    uint8_t* dst = im_->stream_ring.slot(sl).host_ptr;
                    const auto& rl = im_->ram_map[static_cast<size_t>(next_moe_layer) * Impl::NE + e];
                    if (rl.gate && !rl.is_packed) {
                        std::memcpy(dst, rl.gate, d.gate_exp_bytes);
                        std::memcpy(dst + eg, rl.up, d.up_exp_bytes);
                        std::memcpy(dst + eg + eu, rl.down, d.down_exp_bytes);
                    } else {
                        const uint64_t og = d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes;
                        const uint64_t ou = d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes;
                        const uint64_t od = d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes;
                        if (!im_->direct_ssd.is_open() ||
                            !im_->direct_ssd.read_expert_triple(og, d.gate_exp_bytes, dst,
                                                                ou, d.up_exp_bytes, dst + eg,
                                                                od, d.down_exp_bytes, dst + eg + eu)) {
                            const bool ok_g = im_->file.read_at(og, dst, d.gate_exp_bytes);
                            const bool ok_u = ok_g && im_->file.read_at(ou, dst + eg, d.up_exp_bytes);
                            const bool ok_d = ok_u && im_->file.read_at(od, dst + eg + eu, d.down_exp_bytes);
                            if (!ok_d) {
                                std::memset(dst, 0, estride);
                                im_->record_ssd_read_error(next_moe_layer, e, !ok_g ? og : (!ok_u ? ou : od),
                                                           !ok_g ? d.gate_exp_bytes : (!ok_u ? d.up_exp_bytes : d.down_exp_bytes),
                                                           "prefetch_layer_cold_async");
                            }
                        }
                        ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                    }
                }
            });
            for (int li = 0; li < bn; ++li) {
                const int bi = b0 + li;
                im_->stream_ring.submit_h2d(im_->next_pf.ring_slots[bi], nullptr, estride,
                                            next_moe_layer, im_->next_pf.exp_ids[bi]);
            }
        }
        im_->next_pf.ssd_bytes = ssd_b.load();
    });
}

void SyGgufExperts::clear_layer_prefetch() {
    im_->cancel_or_drain_layer_prefetch();
}

void SyGgufExperts::run_layer(int moe_layer, int T,
                              const float* z_dev, const float* z_host,
                              const int32_t* idx_host, const float* w_host,
                              float* zout_dev, float* zout_host_tmp) {
    const auto& d = im_->layers[moe_layer];
    const int D = d.dim, F = d.ff;
    const size_t nz = static_cast<size_t>(T) * D;

    // Wave-B Raw-GGUF ESIMD MoE v2 Prefill Path (T > 16):
    // Quantizes T unique tokens ONCE, executes VRAM hits + L0 V2 Copy Engine streaming ring waves at 50.3 TF
    // with ZERO host repacking and ZERO 805 MiB d_pf_z/d_pf_h buffers!
    if (T > 16 && im_->layer_raw_v2[moe_layer] && im_->peers.empty()) {
        const double tg0 = wall_s();
        if (moe_layer == 0) im_->prefill_tokens_acc += T;
        if (!im_->ws_v2_pf.ensure(Q(), 512, T, 2560, 1024, D, F, (d.gate_fmt != d.up_fmt) ? 16384 : 0)) {
            std::fprintf(stderr, "[hy4-sycl] FATAL: ws_v2_pf token buffer alloc failed (T=%d)\n", T);
            std::abort();
        }
        xe2_v2::quantize_tokens_f32_q81(Q(), z_dev, im_->ws_v2_pf.xq_tok, im_->ws_v2_pf.dx_tok, T, D);
        l0v2::SuperchunkLayerCsr csr;
        l0v2::build_superchunk_csr(idx_host, w_host, T, 16, Impl::NE, csr);
        im_->run_raw_v2_prefill_csr(moe_layer, T, im_->ws_v2_pf.xq_tok, im_->ws_v2_pf.dx_tok, csr, zout_dev);
        im_->st.gpu_seconds += wall_s() - tg0;
        return;
    }

    // Wave-B Raw-GGUF ESIMD MoE v2 Decode/Verify Direct Path (1 <= T <= 16, chunked in <= kMaxTokV2 waves for 0-ULP T=1 == T=2..16!):
    if (T <= 16 && im_->layer_raw_v2[moe_layer] && im_->peers.empty()) {
        // Upload host routing if caller did not prelaunch on GPU (e.g. unit tests, T=9..16, or force_route)
        const int max_w = std::min(T, l0v2::kMaxTokV2);
        int32_t* d_idx_tmp = dalloc<int32_t>(static_cast<size_t>(max_w) * 16);
        float* d_w_tmp = dalloc<float>(static_cast<size_t>(max_w) * 16);
        for (int t0 = 0; t0 < T; t0 += l0v2::kMaxTokV2) {
            const int tw = std::min(l0v2::kMaxTokV2, T - t0);
            h2d(d_idx_tmp, idx_host + static_cast<size_t>(t0) * 16, static_cast<size_t>(tw) * 16 * sizeof(int32_t));
            h2d(d_w_tmp, w_host + static_cast<size_t>(t0) * 16, static_cast<size_t>(tw) * 16 * sizeof(float));
            launch_gpu_vram_pre(moe_layer, tw, d_idx_tmp, d_w_tmp,
                                z_dev + static_cast<size_t>(t0) * D, im_->d_zout_gpu);
            finish_decode_with_prelaunched_vram(
                moe_layer, tw,
                z_dev + static_cast<size_t>(t0) * D,
                z_host ? (z_host + static_cast<size_t>(t0) * D) : nullptr,
                idx_host + static_cast<size_t>(t0) * 16,
                w_host + static_cast<size_t>(t0) * 16,
                im_->d_zout_gpu,
                zout_dev + static_cast<size_t>(t0) * D,
                zout_host_tmp ? (zout_host_tmp + static_cast<size_t>(t0) * D) : nullptr);
            wait();
        }
        dfree(d_idx_tmp);
        dfree(d_w_tmp);
        return;
    }

    // Legacy Stage-1 Packed Prefill Path (only for non-raw_v2 layers or multi-GPU peers; I4 guarantees !layer_raw_v2!)
    if (T > 16 && im_->use_xe2 && !im_->layer_raw_v2[moe_layer] && Impl::layer_xe2_packable(d)) {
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
                const auto& rl = im_->ram_map[key];
                if (si >= 0) {
                    im_->slots[si].last_use = im_->step_clock;
                    gpu_by_exp[e].emplace_back(t, w);
                    ++P_gpu;
                    ++im_->st.vram_hits;
                } else if (po >= 0 && im_->peers[po].use_xe2) {
                    peer_by_exp[po][e].emplace_back(t, w);
                    ++peer_P[po];
                    ++im_->st.peer_vram_hits;
                } else if (stream_misses_to_gpu || (rl.gate != nullptr && rl.is_packed)) {
                    miss_by_exp[e].emplace_back(t, w);
                } else {
                    cpu_jobs.emplace_back(t, e, w);
                }
            }
        }

        std::vector<int> miss_exps;
        miss_exps.reserve(Impl::NE);
        for (int e = 0; e < Impl::NE; ++e) {
            if (!miss_by_exp[e].empty()) miss_exps.push_back(e);
        }

        // Pre-compute max P across Pass 1 and all Pass 2 waves so ensure_pf_scratch NEVER stalls mid-layer!
        int max_P_needed = P_gpu;
        for (size_t w0 = 0; w0 < miss_exps.size(); w0 += Impl::kPfWave) {
            const size_t wend = std::min(miss_exps.size(), w0 + static_cast<size_t>(Impl::kPfWave));
            int P_w = 0;
            for (size_t wi = w0; wi < wend; ++wi) P_w += static_cast<int>(miss_by_exp[miss_exps[wi]].size());
            max_P_needed = std::max(max_P_needed, P_w);
        }
        if (max_P_needed > 0) {
            im_->ensure_pf_scratch(T, max_P_needed, D, F, d.gate_fmt, d.up_fmt, d.dn_fmt);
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
        // Async GPU wave launcher using pinned 2-slot metadata (ZERO inner Q().memcpy().wait() drains!).
        auto launch_gpu_wave = [&](int slot, int nitems, int P_wave, bool accumulate) -> bool {
            if (P_wave <= 0 || nitems <= 0) return false;
            Q().memcpy(im_->d_pf_items, im_->h_pf_items[slot], static_cast<size_t>(nitems) * sizeof(xe2::GroupedMoeItem));
            Q().memcpy(im_->d_pf_ptok, im_->h_pf_ptok[slot], static_cast<size_t>(P_wave) * sizeof(int32_t));
            Q().memcpy(im_->d_pf_tcnt, im_->h_pf_tcnt[slot], static_cast<size_t>(T) * sizeof(int32_t));
            Q().memcpy(im_->d_pf_tidx, im_->h_pf_tidx[slot], static_cast<size_t>(T) * 16 * sizeof(int32_t));
            im_->pf_h2d_ev[slot] = Q().memcpy(im_->d_pf_tw, im_->h_pf_tw[slot], static_cast<size_t>(T) * 16 * sizeof(float));
            im_->pf_h2d_busy[slot] = true;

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

        // Pass 1: VRAM-resident experts (0 PCIe traffic, async metadata slot 0!)
        bool zout_inited = false;
        if (P_gpu > 0) {
            constexpr int s0 = 0;
            im_->wait_pf_slot(s0);
            xe2::GroupedMoeItem* h_items = im_->h_pf_items[s0];
            int32_t* h_ptok = im_->h_pf_ptok[s0];
            int32_t* h_tcnt = im_->h_pf_tcnt[s0];
            int32_t* h_tidx = im_->h_pf_tidx[s0];
            float* h_tw = im_->h_pf_tw[s0];
            std::memset(h_tcnt, 0, static_cast<size_t>(T) * sizeof(int32_t));
            int nitems = 0, pcur = 0;
            for (int e = 0; e < Impl::NE; ++e) {
                if (gpu_by_exp[e].empty()) continue;
                const int si = im_->vram_map[static_cast<size_t>(moe_layer) * Impl::NE + e];
                xe2::GroupedMoeItem it{};
                it.gate = im_->slots[si].gate;
                it.up = im_->slots[si].up;
                it.down = im_->slots[si].down;
                it.pbase = pcur;
                it.ntok = static_cast<int>(gpu_by_exp[e].size());
                h_items[nitems++] = it;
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
            zout_inited = launch_gpu_wave(s0, nitems, P_gpu, false);
        }

        // Pass 2: True 2-slot ping-pong streaming of pre-packed RAM & cold SSD experts onto GPU!
        // Wave 0 uses slot 1 (overlapping 100% with Pass 1 on GPU), Wave 1 uses slot 0, Wave 2 uses slot 1...
        // ZERO full-GPU wait() drains inside the wave loop AND ZERO CPU repacking for RAM-resident experts!
        if (!miss_exps.empty()) {
            const size_t pg_raw = xe2::packed_bytes(d.gate_fmt, F, D);
            const size_t pu_raw = xe2::packed_bytes(d.up_fmt, F, D);
            const size_t pd_raw = xe2::packed_bytes(d.dn_fmt, D, F);
            const size_t pg = (pg_raw + 63) & ~size_t(63);
            const size_t pu = (pu_raw + 63) & ~size_t(63);
            const size_t pd = (pd_raw + 63) & ~size_t(63);
            const size_t estride = pg + pu + pd;
            im_->ensure_pf_stage(static_cast<size_t>(Impl::kPfWave) * estride);
            im_->pingpong_on = true;
            std::atomic<uint64_t> ram_h{0}, prepack_h{0}, ssd_h{0}, ssd_b{0};

            for (size_t w0 = 0, wave_idx = 0; w0 < miss_exps.size(); w0 += Impl::kPfWave, ++wave_idx) {
                const int wn = static_cast<int>(std::min<size_t>(Impl::kPfWave, miss_exps.size() - w0));
                const int slot = static_cast<int>((wave_idx + 1) & 1);
                // Wait ONLY for the prior H2D that read this slot (wave_idx - 2) — never drains current GPU compute!
                im_->wait_pf_slot(slot);

                uint8_t* h_stage_s = im_->h_pf_stage + static_cast<size_t>(slot) * im_->pf_slot_stride;
                uint8_t* d_stage_s = im_->d_pf_stage + static_cast<size_t>(slot) * im_->pf_slot_stride;

                // Parallel memcpy (pre-packed RAM) or SSD read+pack into pinned host staging slot (overlaps with other slot on GPU!)
                std::atomic<int> next_i{0};
                im_->pool.run([&](int) {
                    std::vector<uint8_t> gbuf, ubuf, dbuf;
                    for (;;) {
                        const int bi = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (bi >= wn) break;
                        const int e = miss_exps[w0 + bi];
                        const auto& rl = im_->ram_map[static_cast<size_t>(moe_layer) * Impl::NE + e];
                        uint8_t* dst = h_stage_s + static_cast<size_t>(bi) * estride;
                        if (rl.gate && rl.is_packed) {
                            std::memcpy(dst, rl.gate, pg_raw);
                            std::memcpy(dst + pg, rl.up, pu_raw);
                            std::memcpy(dst + pg + pu, rl.down, pd_raw);
                            const uint64_t cnt = static_cast<uint64_t>(miss_by_exp[e].size());
                            ram_h.fetch_add(cnt, std::memory_order_relaxed);
                            prepack_h.fetch_add(cnt, std::memory_order_relaxed);
                        } else if (rl.gate) {
                            xe2::pack_weights_host(d.gate_fmt, rl.gate, dst, F, D);
                            xe2::pack_weights_host(d.up_fmt, rl.up, dst + pg, F, D);
                            xe2::pack_weights_host(d.dn_fmt, rl.down, dst + pg + pu, D, F);
                            ram_h.fetch_add(static_cast<uint64_t>(miss_by_exp[e].size()), std::memory_order_relaxed);
                        } else {
                            gbuf.resize(d.gate_exp_bytes); ubuf.resize(d.up_exp_bytes); dbuf.resize(d.down_exp_bytes);
                            const uint64_t og = d.gate_off + static_cast<uint64_t>(e) * d.gate_exp_bytes;
                            const uint64_t ou = d.up_off + static_cast<uint64_t>(e) * d.up_exp_bytes;
                            const uint64_t od = d.down_off + static_cast<uint64_t>(e) * d.down_exp_bytes;
                            const bool ok_g = im_->file.read_at(og, gbuf.data(), d.gate_exp_bytes);
                            const bool ok_u = ok_g && im_->file.read_at(ou, ubuf.data(), d.up_exp_bytes);
                            const bool ok_d = ok_u && im_->file.read_at(od, dbuf.data(), d.down_exp_bytes);
                            if (!ok_d) {
                                std::memset(dst, 0, estride);
                                im_->record_ssd_read_error(moe_layer, e, !ok_g ? og : (!ok_u ? ou : od),
                                                           !ok_g ? d.gate_exp_bytes : (!ok_u ? d.up_exp_bytes : d.down_exp_bytes),
                                                           "packed_prefill");
                                continue;
                            }
                            xe2::pack_weights_host(d.gate_fmt, gbuf.data(), dst, F, D);
                            xe2::pack_weights_host(d.up_fmt, ubuf.data(), dst + pg, F, D);
                            xe2::pack_weights_host(d.dn_fmt, dbuf.data(), dst + pg + pu, D, F);
                            ssd_h.fetch_add(static_cast<uint64_t>(miss_by_exp[e].size()), std::memory_order_relaxed);
                            ssd_b.fetch_add(d.gate_exp_bytes + d.up_exp_bytes + d.down_exp_bytes, std::memory_order_relaxed);
                        }
                    }
                });

                // Fill pinned metadata slot while CPU threads are done; enqueue async weight DMA + GPU wave!
                xe2::GroupedMoeItem* w_items = im_->h_pf_items[slot];
                int32_t* w_ptok = im_->h_pf_ptok[slot];
                int32_t* w_tcnt = im_->h_pf_tcnt[slot];
                int32_t* w_tidx = im_->h_pf_tidx[slot];
                float* w_tw = im_->h_pf_tw[slot];
                std::memset(w_tcnt, 0, static_cast<size_t>(T) * sizeof(int32_t));
                int pcur = 0;
                for (int bi = 0; bi < wn; ++bi) {
                    const int e = miss_exps[w0 + bi];
                    const uint8_t* base = d_stage_s + static_cast<size_t>(bi) * estride;
                    xe2::GroupedMoeItem it{};
                    it.gate = base;
                    it.up = base + pg;
                    it.down = base + pg + pu;
                    it.pbase = pcur;
                    it.ntok = static_cast<int>(miss_by_exp[e].size());
                    w_items[bi] = it;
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
                // Single coalesced async pinned DMA into d_stage_s (in-order queue guarantees prior slot user finished!)
                h2d(d_stage_s, h_stage_s, static_cast<size_t>(wn) * estride);
                if (launch_gpu_wave(slot, wn, pcur, zout_inited)) {
                    zout_inited = true;
                }
                ++im_->st.pingpong_waves;
            }
            im_->st.cpu_ram_hits += ram_h.load();
            im_->st.ram_prepack_hits += prepack_h.load();
            im_->st.cpu_ssd_hits += ssd_h.load();
            im_->st.ssd_bytes += static_cast<double>(ssd_b.load());
        }

        if (stream_misses_to_gpu) {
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
    // pre-packed RAM GPU-staged hits (Xe2, zero repacking & 0-ULP invariant!), Peer GPU hits, and CPU misses.
    struct HitRec {
        int tok = 0;
        int exp = 0;
        int slot = 0;
        float weight = 0.0f;
        bool from_ram = false;
    };
    const bool layer_packable = Impl::layer_xe2_packable(d);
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
            const auto& rl = im_->ram_map[key];
            if (si >= 0 && T <= 16) {
                im_->slots[si].last_use = im_->step_clock;
                gpu_hits.push_back({t, e, si, w, false});
                ++im_->st.vram_hits;
            } else if (po >= 0 && T <= 16) {
                const int psi = im_->peer_slot[key];
                peer_hits[po].push_back({t, e, psi, w, false});
                ++im_->st.peer_vram_hits;
            } else if (T <= 16 && im_->use_xe2 && layer_packable && rl.gate != nullptr && rl.is_packed) {
                gpu_hits.push_back({t, e, -1, w, true});
                ++im_->st.cpu_ram_hits;
                ++im_->st.ram_prepack_hits;
            } else {
                cpu_jobs.emplace_back(t, e, w);
            }
        }
    }

    const xe2::ActKind g_ak = xe2::act_kind_for(d.gate_fmt);
    const xe2::ActKind u_ak = xe2::act_kind_for(d.up_fmt);
    const size_t g_astr = xe2::act_tok_stride(g_ak, D);
    const size_t u_astr = xe2::act_tok_stride(u_ak, D);

    // Helper: run 1 <= T <= 16 VRAM + pre-packed RAM hits on Xe2-packed tiles in <= 4-token waves (0-ULP invariant across T=1..16!)
    auto run_xe2_waves = [&](sycl::queue& q, bool allow_ram_stage, const std::vector<HitRec>& hits,
                             const std::vector<Impl::VramSlot>& vslots,
                             xe2::MoeJob* h_jobs_buf, xe2::MoeJob* d_jobs_buf,
                             const float* z_in, uint8_t* d_act_g, uint8_t* d_act_u,
                             auto&& ensure_mix_fn, float*& d_mix_gu_ref,
                             uint8_t* d_h_act_buf, float* d_zout_buf) {
        struct RamRef { int job_idx; int exp; };
        struct WaveDesc { int off; int nj; int max_ntok; int t0; int tw; std::vector<RamRef> ram_refs; };
        WaveDesc waves[4];
        int nwaves = 0, total_jobs = 0;
        size_t max_mix_need = 0;
        bool any_ram_staged = false;
        if (allow_ram_stage) im_->wait_pf_all();

        for (int t0 = 0; t0 < T; t0 += xe2::kMaxTok) {
            const int tw = std::min(xe2::kMaxTok, T - t0);
            const int w_off = total_jobs;
            std::unordered_map<int, int> exp_to_j;
            int w_exp[64];
            bool w_is_ram[64];
            int w_nj = 0;
            for (const auto& hr : hits) {
                if (hr.tok < t0 || hr.tok >= t0 + tw) continue;
                const int lt = hr.tok - t0;
                auto it = exp_to_j.find(hr.exp);
                if (it == exp_to_j.end()) {
                    const int ji = w_nj++;
                    exp_to_j[hr.exp] = ji;
                    w_exp[ji] = hr.exp;
                    w_is_ram[ji] = hr.from_ram;
                    xe2::MoeJob& jb = h_jobs_buf[w_off + ji];
                    jb = xe2::MoeJob{};
                    if (!hr.from_ram) {
                        jb.gate = vslots[hr.slot].gate;
                        jb.up = vslots[hr.slot].up;
                        jb.down = vslots[hr.slot].down;
                    }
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
            int sorted_exp[64];
            bool sorted_ram[64];
            if (w_nj > 1) {
                int jord[64];
                std::iota(jord, jord + w_nj, 0);
                std::sort(jord, jord + w_nj, [&](int a, int b) { return w_exp[a] < w_exp[b]; });
                xe2::MoeJob sorted_w[64];
                for (int i = 0; i < w_nj; ++i) {
                    sorted_w[i] = h_jobs_buf[w_off + jord[i]];
                    sorted_exp[i] = w_exp[jord[i]];
                    sorted_ram[i] = w_is_ram[jord[i]];
                }
                std::memcpy(h_jobs_buf + w_off, sorted_w, static_cast<size_t>(w_nj) * sizeof(xe2::MoeJob));
            } else if (w_nj == 1) {
                sorted_exp[0] = w_exp[0];
                sorted_ram[0] = w_is_ram[0];
            }
            WaveDesc wd;
            wd.off = w_off;
            wd.nj = w_nj;
            wd.t0 = t0;
            wd.tw = tw;
            int w_max_ntok = 1;
            for (int i = 0; i < w_nj; ++i) {
                w_max_ntok = std::max(w_max_ntok, h_jobs_buf[w_off + i].ntok);
                if (allow_ram_stage && sorted_ram[i]) {
                    wd.ram_refs.push_back({w_off + i, sorted_exp[i]});
                    any_ram_staged = true;
                }
            }
            wd.max_ntok = w_max_ntok;
            if (d.gate_fmt != d.up_fmt && w_nj > 0) {
                const int R_eff = std::max(w_max_ntok, tw);
                const int R = (R_eff <= 1) ? 1 : (R_eff <= 2) ? 2 : 4;
                max_mix_need = std::max(max_mix_need, static_cast<size_t>(2) * w_nj * R * F);
            }
            waves[nwaves++] = std::move(wd);
            total_jobs += w_nj;
        }

        if (total_jobs > 0) {
            xe2::quantize_act_tokens(q, g_ak, z_in, d_act_g, T, D);
            const uint8_t* act_u_ptr = d_act_g;
            if (u_ak != g_ak) {
                xe2::quantize_act_tokens(q, u_ak, z_in, d_act_u, T, D);
                act_u_ptr = d_act_u;
            }
            if (max_mix_need > 0) ensure_mix_fn(max_mix_need);
            if (!any_ram_staged) {
                q.memcpy(d_jobs_buf, h_jobs_buf, static_cast<size_t>(total_jobs) * sizeof(xe2::MoeJob));
            }
            const size_t pg_raw = any_ram_staged ? xe2::packed_bytes(d.gate_fmt, F, D) : 0;
            const size_t pu_raw = any_ram_staged ? xe2::packed_bytes(d.up_fmt, F, D) : 0;
            const size_t pd_raw = any_ram_staged ? xe2::packed_bytes(d.dn_fmt, D, F) : 0;
            const size_t pg = (pg_raw + 63) & ~size_t(63);
            const size_t pu = (pu_raw + 63) & ~size_t(63);
            const size_t pd = (pd_raw + 63) & ~size_t(63);
            const size_t estride = pg + pu + pd;
            if (any_ram_staged) {
                im_->ensure_pf_stage(static_cast<size_t>(Impl::kPfWave) * estride);
            }

            for (int wi = 0; wi < nwaves; ++wi) {
                const auto& wv = waves[wi];
                float* z_dst = d_zout_buf + static_cast<size_t>(wv.t0) * D;
                if (wv.nj <= 0) {
                    q.memset(z_dst, 0, static_cast<size_t>(wv.tw) * D * sizeof(float));
                    continue;
                }
                if (any_ram_staged) {
                    const size_t nr = wv.ram_refs.size();
                    if (nr > 0) {
                        uint8_t* h_base = nullptr;
                        uint8_t* d_base = nullptr;
                        const bool single_slot = (nr <= static_cast<size_t>(Impl::kPfWave));
                        const int slot = wi & 1;
                        if (single_slot) {
                            im_->wait_pf_slot(slot);
                            h_base = im_->h_pf_stage + static_cast<size_t>(slot) * im_->pf_slot_stride;
                            d_base = im_->d_pf_stage + static_cast<size_t>(slot) * im_->pf_slot_stride;
                        } else {
                            im_->wait_pf_all();
                            h_base = im_->h_pf_stage;
                            d_base = im_->d_pf_stage;
                        }
                        auto copy_one = [&](size_t ri) {
                            const int e = wv.ram_refs[ri].exp;
                            const auto& rl = im_->ram_map[static_cast<size_t>(moe_layer) * Impl::NE + e];
                            uint8_t* dst = h_base + ri * estride;
                            std::memcpy(dst, rl.gate, pg_raw);
                            std::memcpy(dst + pg, rl.up, pu_raw);
                            std::memcpy(dst + pg + pu, rl.down, pd_raw);
                        };
                        if (nr >= 4) {
                            std::atomic<size_t> next_r{0};
                            im_->pool.run([&](int) {
                                for (;;) {
                                    const size_t ri = next_r.fetch_add(1, std::memory_order_relaxed);
                                    if (ri >= nr) break;
                                    copy_one(ri);
                                }
                            });
                        } else {
                            for (size_t ri = 0; ri < nr; ++ri) copy_one(ri);
                        }
                        for (size_t ri = 0; ri < nr; ++ri) {
                            const uint8_t* db = d_base + ri * estride;
                            auto& jb = h_jobs_buf[wv.ram_refs[ri].job_idx];
                            jb.gate = db;
                            jb.up = db + pg;
                            jb.down = db + pg + pu;
                        }
                        q.memcpy(d_base, h_base, nr * estride);
                        sycl::event ev = q.memcpy(d_jobs_buf + wv.off, h_jobs_buf + wv.off, static_cast<size_t>(wv.nj) * sizeof(xe2::MoeJob));
                        if (single_slot) {
                            im_->pf_h2d_ev[slot] = ev;
                            im_->pf_h2d_busy[slot] = true;
                        } else {
                            im_->pf_h2d_ev[0] = im_->pf_h2d_ev[1] = ev;
                            im_->pf_h2d_busy[0] = im_->pf_h2d_busy[1] = true;
                        }
                    } else {
                        const int slot = wi & 1;
                        im_->pf_h2d_ev[slot] = q.memcpy(d_jobs_buf + wv.off, h_jobs_buf + wv.off, static_cast<size_t>(wv.nj) * sizeof(xe2::MoeJob));
                        im_->pf_h2d_busy[slot] = true;
                    }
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

    // Launch Peer GPUs + GPU 0 VRAM/RAM hits asynchronously while CPU computes SSD misses concurrently!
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
            run_xe2_waves(pq, false, peer_hits[pi], pr.slots, pr.h_jobs, pr.d_jobs,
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
        if (im_->use_xe2 && !im_->layer_raw_v2[moe_layer] && layer_packable) {
            // GPU 0 slots hold Xe2-packed tiles: NEVER fall through to raw portable kernel!
            run_xe2_waves(Q(), true, gpu_hits, im_->slots, im_->h_jobs, im_->d_jobs,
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
    if (!zout_host_tmp && !cpu_jobs.empty()) wait();
    im_->st.gpu_seconds += wall_s() - tg0;
}

void SyGgufExperts::seed_prefill_heat() {
    if (!im_->ready || im_->prefill_tokens_acc <= 0) return;
    const int NL = static_cast<int>(im_->layers.size());
    const int64_t pf_toks = im_->prefill_tokens_acc;
    const strata::core::async_promo::Config cfg{};
    for (int L = 0; L < NL; ++L) {
        strata::core::async_promo::seed_usage_from_prefill(
            im_->freq_score.data() + static_cast<size_t>(L) * Impl::NE,
            im_->prefill_hits.data() + static_cast<size_t>(L) * Impl::NE,
            Impl::NE, pf_toks, 16, cfg.prompt_weight, 6.0f);
    }
    if (im_->emask.active()) {
        im_->emask.filter_heat_scores(im_->freq_score);
    }
    // Keep snapshot of raw prefill_hits for I10 ranking before clearing
    std::vector<int32_t> pf_hits_snap = im_->prefill_hits;
    std::fill(im_->prefill_hits.begin(), im_->prefill_hits.end(), 0);
    im_->prefill_tokens_acc = 0;
    ++im_->st.prefill_heat_seeded;

    // I10 + I2: Fast post-prefill hot-expert cache warmup across ALL 41 partial layers!
    // Lifts the legacy 16-expert layer-0 cap: pairs the hottest prompt-routed RAM (and top hot SSD)
    // experts against the coldest VRAM slots in EVERY partial layer, executing 32-expert L0 CE swap
    // batches while preserving every evicted VRAM expert in RAM (I2)!
    // Deterministic across Plain & DFly2.1 because both execute the exact same prefill prior to Token 1.
    if (im_->adaptive_vram && !im_->slots.empty() && im_->n_raw_v2_layers > 0 && im_->l0_ce.active()) {
        im_->apply_pending_promos();
        im_->cooldown.advance_round();
        constexpr int kBatchCap = 32;
        im_->ensure_promo_buffers(kBatchCap);

        struct WarmSwap {
            int L = 0;
            int new_e = 0;
            int victim_slot = 0;
            float gain = 0.0f;
            bool from_ram = false;
        };
        std::vector<WarmSwap> all_swaps;
        all_swaps.reserve(1024);

        // Build per-layer VRAM slot lists once so scanning all 41 layers is O(slots), not O(NL * slots).
        std::vector<std::vector<int>> layer_vram_slots(NL);
        for (size_t i = 0; i < im_->slots.size(); ++i) {
            const auto& sl = im_->slots[i];
            if (sl.layer >= 0 && sl.layer < NL && sl.exp >= 0 && !im_->slot_inflight[i]) {
                layer_vram_slots[sl.layer].push_back(static_cast<int>(i));
            }
        }

        const int min_ssd_hits = static_cast<int>(std::max<int64_t>(4, pf_toks / 128));
        for (int L = 0; L < NL; ++L) {
            if (!im_->layer_raw_v2[L] || im_->layer_full_vram_flag[L] || im_->layer_vasync_on[L]) continue;
            auto& vslots = layer_vram_slots[L];
            if (vslots.empty()) continue;

            // Coldest VRAM victims in layer L (ascending prompt frequency / score)
            std::vector<std::pair<float, int>> victims;
            victims.reserve(vslots.size());
            for (int si : vslots) {
                if (im_->cooldown.protected_slot(si, cfg.cooldown_rounds)) continue;
                const auto& sl = im_->slots[si];
                const size_t vkey = static_cast<size_t>(L) * Impl::NE + sl.exp;
                victims.emplace_back(im_->freq_score[vkey] + 0.25f, si);
            }
            if (victims.empty()) continue;
            std::stable_sort(victims.begin(), victims.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });

            // Hottest non-VRAM experts in layer L (RAM preferred; top SSD experts included on >= 2K prompts!)
            struct CandExp { float score; int e; bool from_ram; };
            std::vector<CandExp> cands;
            for (int e = 0; e < Impl::NE; ++e) {
                if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
                const size_t key = static_cast<size_t>(L) * Impl::NE + e;
                if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
                const float sc = im_->freq_score[key];
                if (sc <= cfg.min_heat) continue;
                const auto& rl = im_->ram_map[key];
                const bool in_raw_ram = (rl.gate != nullptr && !rl.is_packed);
                if (in_raw_ram) {
                    cands.push_back({sc, e, true});
                } else if (pf_toks >= 2048 && pf_hits_snap[key] >= min_ssd_hits) {
                    cands.push_back({sc, e, false});
                }
            }
            if (cands.empty()) continue;
            std::stable_sort(cands.begin(), cands.end(), [](const CandExp& a, const CandExp& b) {
                if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
                return a.score > b.score;
            });

            const size_t eb = im_->layer_pstride[L];
            size_t vi = 0;
            for (const auto& c : cands) {
                if (vi >= victims.size()) break;
                const float vret = victims[vi].first;
                const float req_margin = c.from_ram ? cfg.admit_margin : 1.50f;
                if (strata::core::async_promo::beats_victim(c.score, eb, vret, eb, 0.25f, req_margin)) {
                    all_swaps.push_back({L, c.e, victims[vi].second, c.score - vret, c.from_ram});
                    ++vi;
                }
            }
        }

        // Prioritize highest-gain swaps across ALL 41 layers; cap cleanly so 4K/8K PP has < 1% overhead!
        std::stable_sort(all_swaps.begin(), all_swaps.end(), [](const WarmSwap& a, const WarmSwap& b) {
            if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
            return a.gain > b.gain;
        });
        const size_t max_ram_swaps = (pf_toks >= 1024) ? 512u : 128u;
        const size_t max_ssd_swaps = (pf_toks >= 4096) ? 96u : ((pf_toks >= 2048) ? 48u : 0u);
        std::vector<WarmSwap> chosen;
        chosen.reserve(std::min<size_t>(all_swaps.size(), max_ram_swaps + max_ssd_swaps));
        size_t n_ram_sel = 0, n_ssd_sel = 0;
        for (const auto& sw : all_swaps) {
            if (sw.from_ram) {
                if (n_ram_sel >= max_ram_swaps) continue;
                ++n_ram_sel;
            } else {
                if (n_ssd_sel >= max_ssd_swaps) continue;
                ++n_ssd_sel;
            }
            chosen.push_back(sw);
        }

        std::vector<uint8_t> claimed_ram(static_cast<size_t>(NL) * Impl::NE, 0u);
        for (size_t b0 = 0; b0 < chosen.size(); b0 += kBatchCap) {
            const int bn = static_cast<int>(std::min<size_t>(kBatchCap, chosen.size() - b0));
            std::fill(claimed_ram.begin(), claimed_ram.end(), 0u);
            std::vector<uint8_t> ok_stage(static_cast<size_t>(bn), 0u);

            // Stage host buffers in parallel (instant memcpy for RAM; multi-threaded parallel NVMe for SSD!)
            std::atomic<int> next_i{0};
            im_->pool.run([&](int) {
                std::vector<uint8_t> gbuf, ubuf, dbuf;
                for (;;) {
                    const int bi = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (bi >= bn) break;
                    const auto& sw = chosen[b0 + bi];
                    const auto& d = im_->layers[sw.L];
                    uint8_t* hbuf = im_->h_promo_buf + static_cast<size_t>(bi) * im_->promo_stride;
                    const auto& rl = im_->ram_map[static_cast<size_t>(sw.L) * Impl::NE + sw.new_e];
                    if (rl.gate && !rl.is_packed) {
                        std::memcpy(hbuf, rl.gate, d.gate_exp_bytes);
                        std::memcpy(hbuf + im_->layer_pg[sw.L], rl.up, d.up_exp_bytes);
                        std::memcpy(hbuf + im_->layer_pg[sw.L] + im_->layer_pu[sw.L], rl.down, d.down_exp_bytes);
                        ok_stage[bi] = 1u;
                    } else if (im_->load_raw_expert_host(sw.L, sw.new_e, gbuf, ubuf, dbuf)) {
                        std::memcpy(hbuf, gbuf.data(), d.gate_exp_bytes);
                        std::memcpy(hbuf + im_->layer_pg[sw.L], ubuf.data(), d.up_exp_bytes);
                        std::memcpy(hbuf + im_->layer_pg[sw.L] + im_->layer_pu[sw.L], dbuf.data(), d.down_exp_bytes);
                        ok_stage[bi] = 1u;
                    }
                }
            });

            // Single barrier from compute Q() -> Copy Engine for the whole 32-expert batch
            sycl::event ev_q = Q().ext_oneapi_submit_barrier();
            im_->l0_ce.copy_queue().ext_oneapi_submit_barrier({ev_q});

            for (int bi = 0; bi < bn; ++bi) {
                if (!ok_stage[bi]) continue;
                const auto& sw = chosen[b0 + bi];
                auto& sl = im_->slots[sw.victim_slot];
                const int old_e = sl.exp;
                if (old_e < 0 || sl.layer != sw.L) continue;
                const size_t old_key = static_cast<size_t>(sw.L) * Impl::NE + old_e;
                const size_t eb = im_->layer_pstride[sw.L];

                // I2: Claim vacated RAM slot (from sw.new_e or coldest RAM expert in layer L) for old_e!
                bool from_ssd_p = false;
                const int donor_e = im_->find_ram_donor_for_evict(sw.L, sw.new_e, old_e, claimed_ram, from_ssd_p);
                uint8_t *ev_g = nullptr, *ev_u = nullptr, *ev_d = nullptr;
                if (donor_e >= 0) {
                    const size_t dk = static_cast<size_t>(sw.L) * Impl::NE + donor_e;
                    claimed_ram[dk] = 1u;
                    ev_g = im_->ram_map[dk].gate;
                    ev_u = im_->ram_map[dk].up;
                    ev_d = im_->ram_map[dk].down;
                }

                // Evict old_e from VRAM table, D2H old_e -> h_evict_buf[bi], then H2D h_promo_buf[bi] -> sl.gate!
                im_->vram_map[old_key] = -1;
                im_->update_exp_tbl_entry(sw.L, old_e, nullptr, nullptr, nullptr, 0u);
                sl.exp = -1;
                im_->slot_inflight[sw.victim_slot] = 1;

                if (ev_g) {
                    uint8_t* h_ev = im_->h_evict_buf + static_cast<size_t>(bi) * im_->promo_stride;
                    (void)im_->l0_ce.memcpy_d2h_async(h_ev, sl.gate, eb);
                }
                uint8_t* hbuf = im_->h_promo_buf + static_cast<size_t>(bi) * im_->promo_stride;
                sycl::event ev_cp = im_->l0_ce.memcpy_h2d_async(sl.gate, hbuf, eb);
                im_->cooldown.mark_promoted(sw.victim_slot);
                im_->pending_promos.push_back({sw.victim_slot, sw.L, sw.new_e, old_e,
                                               ev_g ? bi : -1, donor_e, ev_g, ev_u, ev_d, from_ssd_p, ev_cp});
                ++im_->st.async_promo_queued;
                ++im_->st.prefill_warmup_swaps;
            }
            // Land batch so all evicted VRAM experts move cleanly into RAM before next batch!
            im_->apply_pending_promos();
        }
    }
}

void SyGgufExperts::commit_adapt(int n_committed, int next_pos) {
    (void)next_pos;
    if (!im_->adaptive_vram || im_->slots.empty() || n_committed <= 0) return;
    const uint32_t prev_clock = im_->step_clock;
    im_->step_clock += static_cast<uint32_t>(n_committed);
    // Deterministic 16-token bucket boundary (guarantees Plain (+1) == DFly2.1 (+1..+8) 0-ULP parity!).
    if ((prev_clock >> 4) == (im_->step_clock >> 4)) return;

    // 1. Land prior round's async L0 V2 Copy Engine promotions & VRAM->RAM evictions (DMA finished ~16 tokens ago!).
    im_->apply_pending_promos();
    im_->cooldown.advance_round();

    const strata::core::async_promo::Config cfg{};
    const int NL = static_cast<int>(im_->layers.size());
    std::vector<uint8_t> gbuf, ubuf, dbuf, pack_tmp;
    const bool async_ready = im_->l0_ce.active() && im_->n_raw_v2_layers > 0;
    if (async_ready) {
        im_->ensure_promo_buffers(32);
    }

    std::vector<uint8_t> claimed_ram(static_cast<size_t>(NL) * Impl::NE, 0u);
    int promoted = 0;
    int async_slot_i = 0;
    for (int L = 0; L < NL && promoted < 16; ++L) {
        if (im_->layer_full_vram_flag[L] || im_->layer_vasync_on[L]) continue;
        int best_e = -1;
        float best_score = cfg.min_heat;
        for (int e = 0; e < Impl::NE; ++e) {
            if (im_->emask.active() && im_->emask.is_masked(L, e)) continue;
            const size_t key = static_cast<size_t>(L) * Impl::NE + e;
            if (im_->vram_map[key] >= 0 || im_->peer_owner[key] >= 0) continue;
            const bool in_ram = (im_->ram_map[key].gate != nullptr);
            const float sc = im_->freq_score[key] * (in_ram ? 1.15f : 1.0f);
            if (sc > best_score) {
                best_score = sc;
                best_e = e;
            }
        }
        if (best_e < 0) continue;

        int victim = -1;
        float worst_ret = 1e30f;
        for (size_t i = 0; i < im_->slots.size(); ++i) {
            const auto& sl = im_->slots[i];
            if (sl.layer != L || im_->slot_inflight[i]) continue;
            if (im_->cooldown.protected_slot(static_cast<int32_t>(i), cfg.cooldown_rounds)) continue;
            const size_t vkey = static_cast<size_t>(sl.layer) * Impl::NE + sl.exp;
            const float age = static_cast<float>(im_->step_clock > sl.last_use ? (im_->step_clock - sl.last_use) : 0u);
            const float ret = (im_->freq_score[vkey] + 0.25f) / (1.0f + 0.05f * age);
            if (ret < worst_ret) {
                worst_ret = ret;
                victim = static_cast<int>(i);
            }
        }
        const size_t eb = im_->layer_pstride[L];
        if (victim >= 0 && strata::core::async_promo::beats_victim(best_score, eb, worst_ret, eb, 0.25f, cfg.admit_margin)) {
            const auto& rl = im_->ram_map[static_cast<size_t>(L) * Impl::NE + best_e];
            if (async_ready && im_->layer_raw_v2[L] && async_slot_i < im_->promo_cap) {
                uint8_t* hbuf = im_->h_promo_buf + static_cast<size_t>(async_slot_i) * im_->promo_stride;
                const auto& d = im_->layers[L];
                bool ok_host = false;
                if (rl.gate && !rl.is_packed) {
                    std::memcpy(hbuf, rl.gate, d.gate_exp_bytes);
                    std::memcpy(hbuf + im_->layer_pg[L], rl.up, d.up_exp_bytes);
                    std::memcpy(hbuf + im_->layer_pg[L] + im_->layer_pu[L], rl.down, d.down_exp_bytes);
                    ok_host = true;
                } else if (im_->load_raw_expert_host(L, best_e, gbuf, ubuf, dbuf)) {
                    std::memcpy(hbuf, gbuf.data(), d.gate_exp_bytes);
                    std::memcpy(hbuf + im_->layer_pg[L], ubuf.data(), d.up_exp_bytes);
                    std::memcpy(hbuf + im_->layer_pg[L] + im_->layer_pu[L], dbuf.data(), d.down_exp_bytes);
                    ok_host = true;
                }
                if (ok_host) {
                    auto& sl = im_->slots[victim];
                    const int old_e = sl.exp;
                    const size_t old_key = static_cast<size_t>(sl.layer) * Impl::NE + old_e;

                    // I2: Claim vacated RAM slot (1:1 from best_e if in RAM, or coldest same-layer RAM expert)
                    // so the evicted VRAM expert is preserved in RAM instead of dropped to SSD!
                    bool from_ssd_p = false;
                    const int donor_e = im_->find_ram_donor_for_evict(L, best_e, old_e, claimed_ram, from_ssd_p);
                    uint8_t *ev_g = nullptr, *ev_u = nullptr, *ev_d = nullptr;
                    if (donor_e >= 0) {
                        const size_t dk = static_cast<size_t>(L) * Impl::NE + donor_e;
                        claimed_ram[dk] = 1u;
                        ev_g = im_->ram_map[dk].gate;
                        ev_u = im_->ram_map[dk].up;
                        ev_d = im_->ram_map[dk].down;
                    }

                    // Race-free protocol: evict victim from vram_map + d_exp_tbl BEFORE Copy Engine D2H+H2D!
                    im_->vram_map[old_key] = -1;
                    im_->update_exp_tbl_entry(sl.layer, old_e, nullptr, nullptr, nullptr, 0u);
                    sl.exp = -1;
                    im_->slot_inflight[victim] = 1;
                    sycl::event ev_q = Q().ext_oneapi_submit_barrier();
                    im_->l0_ce.copy_queue().ext_oneapi_submit_barrier({ev_q});
                    if (ev_g) {
                        uint8_t* h_ev = im_->h_evict_buf + static_cast<size_t>(async_slot_i) * im_->promo_stride;
                        (void)im_->l0_ce.memcpy_d2h_async(h_ev, sl.gate, eb);
                    }
                    sycl::event ev_cp = im_->l0_ce.memcpy_h2d_async(sl.gate, hbuf, eb);
                    im_->cooldown.mark_promoted(victim);
                    im_->pending_promos.push_back({victim, L, best_e, old_e,
                                                   ev_g ? async_slot_i : -1, donor_e, ev_g, ev_u, ev_d, from_ssd_p, ev_cp});
                    ++im_->st.async_promo_queued;
                    ++async_slot_i;
                    ++promoted;
                }
            } else if (rl.gate && rl.is_packed) {
                if (im_->upload_packed_to_slot(victim, L, best_e, rl.gate, rl.up, rl.down)) {
                    im_->cooldown.mark_promoted(victim);
                    ++im_->st.ram_prepack_hits;
                    ++im_->st.promotions;
                    ++promoted;
                }
            } else if (im_->load_raw_expert_host(L, best_e, gbuf, ubuf, dbuf)) {
                if (im_->upload_to_slot(victim, L, best_e, gbuf.data(), ubuf.data(), dbuf.data(), pack_tmp)) {
                    im_->cooldown.mark_promoted(victim);
                    ++im_->st.promotions;
                    ++promoted;
                }
            }
        }
    }
    // Gentle exponential decay so Zipf hot experts stay pinned while adapting smoothly to topic shifts
    for (auto& c : im_->hit_cnt) c >>= 1;
    for (auto& f : im_->freq_score) f *= 0.875f;
}

bool SyGgufExperts::has_io_error() const {
    return im_->ssd_read_errors.load(std::memory_order_relaxed) > 0;
}

std::string SyGgufExperts::last_io_error() const {
    std::lock_guard<std::mutex> lk(im_->io_err_mu);
    return im_->last_io_err;
}

void SyGgufExperts::clear_io_error() {
    im_->ssd_read_errors.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(im_->io_err_mu);
    im_->last_io_err.clear();
}

bool SyGgufExperts::write_expert_stats(const std::string& path, std::string& err) const {
    if (!im_->ready) {
        err = "expert pool not active";
        return false;
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot open expert stats output path: " + path;
        return false;
    }
    const int NL = static_cast<int>(im_->layers.size());
    out << "{\"n_layers\":" << NL << ",\"n_experts\":" << Impl::NE << ",\"counts\":[\n";
    for (int L = 0; L < NL; ++L) {
        out << "[";
        const size_t base = static_cast<size_t>(L) * Impl::NE;
        for (int e = 0; e < Impl::NE; ++e) {
            if (e > 0) out << ",";
            out << im_->total_hit_cnt[base + e];
        }
        out << "]" << (L + 1 < NL ? ",\n" : "\n");
    }
    out << "]}\n";
    if (!out) {
        err = "failed writing expert stats to " + path;
        return false;
    }
    return true;
}

const GgufExpertStats& SyGgufExperts::stats() const { return im_->st; }
void SyGgufExperts::reset_stats() { im_->st = GgufExpertStats{}; }

}  // namespace hy4s
