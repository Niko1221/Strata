// hy4_gpu_model.hip.h - GPU residency of a Hy4-Flash .strata: trunk (Section 1) and the expert arena (Section 4) as device buffers
#pragma once
#include "hy4_gpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hy4_io.h"
#include "hy4_gguf_loader.h"
#include "hy4_kv_resident.h"
#include "hy4_manifest.h"
#include "hy4_plan_math.h"
#include "hy4_uma_pool.h"
#include "strata/artifact/strata_reader.hpp"
#include "strata/hy4flash_gguf/expert_mask.hpp"
#include "strata/hy4flash_gguf/zipf_profile.hpp"
#include "strata/platform/cgroup_mem.hpp"
#if !HY4_CUDA
#include "strata/hip_uma_guard.hpp"
#endif
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

#define HCK(x)                                                                                                        \
    do {                                                                                                              \
        hipError_t e_ = (x);                                                                                          \
        if (e_ != hipSuccess) {                                                                                       \
            fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)e_, hipGetErrorString(e_), __FILE__, __LINE__);      \
            exit(3);                                                                                                  \
        }                                                                                                             \
    } while (0)

namespace hy4 {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool gpu_is_uma(int dev = -1) {
    static std::atomic<signed char> cached[64] = {};
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess) dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    signed char v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t dp{};
        v = (hipGetDeviceProperties(&dp, dev) == hipSuccess && dp.integrated != 0) ? 2 : 1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

// hipMemGetInfo of the current GPU. On Linux it counts only this process, so a desktop, a browser or a game was invisible and the plan gave
// their memory to the experts: there the amdgpu driver's figure for the same card is used when it is lower.
inline hipError_t gpu_mem_info(size_t* fr, size_t* tot) {
    const hipError_t e = hipMemGetInfo(fr, tot);
#if !HY4_CUDA && defined(__linux__)
    int dev = 0;
    char bus[64] = {0};
    uint64_t real = 0;
    if (e == hipSuccess && !gpu_is_uma() && hipGetDevice(&dev) == hipSuccess && hipDeviceGetPCIBusId(bus, (int)sizeof bus, dev) == hipSuccess &&
        amdgpu_vram_free("/sys/bus/pci/devices", bus, real))
        *fr = std::min(*fr, (size_t)real);
#endif
    return e;
}

inline void gpu_mem_avail(size_t& fr, size_t& tot) {
    HCK(gpu_mem_info(&fr, &tot));
#if !HY4_CUDA
    if (gpu_is_uma()) {
        // First-class UMA / iGPU memory pool query on BOTH Windows (780M gfx1103, 890M gfx1150, Strix Halo gfx1151)
        // and Linux: accounts for coherent GTT / system RAM so a 512 MB - 4 GB BIOS carveout never falsely OOMs!
        uint64_t ufr = fr, utot = tot;
        strata::hip_uma::effective_uma_memory(true, fr, tot, ufr, utot);
        fr = (size_t)ufr;
        tot = (size_t)utot;
    }
#elif !defined(_WIN32)
    if (gpu_is_uma()) {
        size_t avail = 0;
        if (FILE* f = fopen("/proc/meminfo", "r")) {
            char ln[256];
            unsigned long long total_kb = 0, avail_kb = 0, used_kb = 0, v = 0;
            while (fgets(ln, sizeof ln, f)) {
                if (sscanf(ln, "MemTotal: %llu kB", &v) == 1) total_kb = v;
                else if (sscanf(ln, "MemAvailable: %llu kB", &v) == 1) avail_kb = v;
                else if (sscanf(ln, "AnonPages: %llu kB", &v) == 1 ||
                         sscanf(ln, "Shmem: %llu kB", &v) == 1 ||
                         sscanf(ln, "SUnreclaim: %llu kB", &v) == 1 ||
                         sscanf(ln, "KernelStack: %llu kB", &v) == 1 ||
                         sscanf(ln, "PageTables: %llu kB", &v) == 1 ||
                         sscanf(ln, "Mlocked: %llu kB", &v) == 1 ||
                         sscanf(ln, "Percpu: %llu kB", &v) == 1 ||
                         sscanf(ln, "VmallocUsed: %llu kB", &v) == 1 ||
                         sscanf(ln, "GPUActive: %llu kB", &v) == 1)
                    used_kb += v;
            }
            fclose(f);
            const unsigned long long margin_kb = 4ull << 20;
            if (total_kb > used_kb + margin_kb) avail = (size_t)(total_kb - used_kb - margin_kb) * 1024ull;
            else avail = (size_t)avail_kb * 1024ull;
        }
        const char* limf[2] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
        const char* curf[2] = {"/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"};
        for (int i = 0; i < 2; ++i) {
            FILE* fl = fopen(limf[i], "r");
            if (!fl) continue;
            char buf[64] = {0};
            unsigned long long lim = 0, cur = 0, file_cache = 0;
            if (fgets(buf, sizeof buf, fl) && buf[0] >= '0' && buf[0] <= '9') lim = strtoull(buf, nullptr, 10);
            fclose(fl);
            if (lim > (1ull << 30) && lim < (1ull << 50)) {
                if (FILE* fc = fopen(curf[i], "r")) {
                    char b2[64] = {0};
                    if (fgets(b2, sizeof b2, fc) && b2[0] >= '0' && b2[0] <= '9') cur = strtoull(b2, nullptr, 10);
                    fclose(fc);
                }
                if (i == 0) {
                    if (FILE* fs = fopen("/sys/fs/cgroup/memory.stat", "r")) {
                        char ln[128];
                        unsigned long long fv = 0;
                        while (fgets(ln, sizeof ln, fs))
                            if (sscanf(ln, "file %llu", &fv) == 1) { file_cache = fv; break; }
                        fclose(fs);
                    }
                }
                const unsigned long long non_file = cur > file_cache ? cur - file_cache : 0;
                const unsigned long long margin = 4ull << 30;
                const size_t cg = lim > non_file + margin ? (size_t)(lim - non_file - margin) : 0;
                if (avail == 0 || cg < avail) avail = cg;
            }
        }
        if (avail > fr && avail <= tot) fr = avail;
    }
#endif
}

struct ExpertRef {  // per (moe_layer, expert id); offsets relative to the arena base
    uint64_t body_off;
    uint32_t dn_off;  // relative to body_off
    uint8_t gu_code, dn_code;
    uint8_t tier = 0;     // 0 device arena, 1 pinned host memory read by the GPU, 2 host RAM computed by the CPU (hybrid)
    uint8_t up_code = 0;  // 0 = same as gu_code (legacy .strata / uniform GGUF); else GGUF up quant code
};

struct PeerGpu {
    int dev = 0;
    bool can_p2p = false;
    uint8_t* d_sec4 = nullptr;
    uint64_t vram_bytes = 0, n_experts = 0;
    std::vector<ExpertRef> experts;  // [41*512], tier=0 on this peer, tier=4 elsewhere
    // L4: per-card adaptive VRAM expert cache slabs on peer GPU
    std::vector<uint8_t*> vcache_slabs;
    int vcache_slots_per_slab = 0;
    size_t vcache_slot_bytes = 0;
    int vcache_nslots = 0;
    uint8_t* vcache_slot_ptr(int s) const {
        return vcache_slabs[(size_t)(s / vcache_slots_per_slab)] + (size_t)(s % vcache_slots_per_slab) * vcache_slot_bytes;
    }
    uint64_t vcache_slot_off(int s) const {
        return (uint64_t)(uintptr_t)vcache_slot_ptr(s) - (uint64_t)(uintptr_t)d_sec4;
    }
};

struct GpuModel {
    Manifest man;
    strata::artifact::StrataFileReader rd;
    std::string path;
    bool is_gguf = false;
    bool has_mtp = false;
    bool trunk_q8_active = false;
    bool gguf_slot_guard_active = false;
    bool uma_noncoherent_used = false;
    strata::hy4_flash::ExpertMask expert_mask;
    std::vector<GgufExpertLoc> gguf_expert_locs;  // [41*512] when is_gguf
    std::string gguf_shard2_path;                 // auto-discovered Shard 2 FP8 E4M3 Engram GGUF
    int primary_gpu = 0;
    int planned_chunk = 2048;
    bool has_vision = false;
    bool draft_enabled = false;
    double vram_experts_gb_cap = -1.0;  // >= 0: --vram-experts-gb total cap across all selected GPUs (GiB)
    double ram_experts_gb_cap = -1.0;   // >= 0: --ram-experts-gb host RAM cap (GiB)
    std::string layer_split_spec;       // "" = default EP, "auto" or "K1,K2,..." = layer-partitioned multi-GPU
    std::vector<int> layer_split_counts;
    std::vector<int> layer_owner;       // [42] -> GPU ordinal 0..ng-1 when layer_split is active
    std::vector<int> peer_devs;   // secondary GPU device ids for multi-GPU expert split (--gpus 0,1,...)
    std::vector<PeerGpu> peers;
#ifdef STRATA_HY4_DISTRIBUTED
    int expert_shard = -1;
#endif
    uint8_t* d_trunk = nullptr;   // Section 1
    uint8_t* h_trunk_mapped = nullptr;  // pinned mapped host trunk fallback on 4 GB / tight 6 GB discrete GPUs
    uint8_t* d_sec4 = nullptr;    // Section 4 (expert bodies), 4 KiB aligned bodies, same offsets as the file's directory
    std::vector<uint8_t*> d_sec4_chunks;  // multi-chunk device buffers when sec4 exceeds single-alloc cap (e.g. >16 GiB on Windows WDDM/UMA)
    std::vector<uint8_t*> h_sec4_chunks;  // matching host pointers for coherent UMA-mapped chunks (nullptr for pure VRAM chunks)
    uint64_t trunk_bytes = 0, sec4_bytes = 0;
    std::vector<ExpertRef> experts;  // [41*512] indexed by moe_layer*512 + expert_id
    std::vector<uint8_t> seed;       // Section 2 (engram hot seed), host
    // expert tiering (load_experts_tiered): per directory index (layer*512 + rank) tier 0 = device arena, 1 = pinned host memory read by the GPU
    uint8_t* h_arena = nullptr;
    uint64_t vram_expert_bytes = 0, host_expert_bytes = 0, n_vram_experts = 0, n_host_experts = 0;
    std::vector<uint8_t> expert_tier;
    std::vector<int> expert_rank;              // [41*512] indexed by moe_layer*512 + expert_id -> hotness rank 0..511
    std::string expert_profile_path;           // A13: explicit --expert-profile <path> (or companion auto-discovered STRP)
    std::string save_expert_profile_path;      // A13: optional --save-expert-profile <path>
    std::vector<float> expert_heat;            // [41*512] normalized per-layer routing frequency prior (STRP or router prior)
    bool expert_profile_loaded = false;        // true when calibrated STRP file was loaded
    bool expert_rank_by_profile = false;       // true when VRAM/RAM/SSD ordering uses routing profile or router prior
    std::vector<std::vector<bool>> cpu_mask;   // [41][512] by expert id: tier-2 experts (resident in host RAM, computed by hy4_cpu_experts); empty when none
    std::vector<std::vector<bool>> cold_mask;  // [41][512] by expert id: tier-3 experts (do not fit the RAM budget: read from the .strata on demand by hy4_cpu_experts); empty when none
    // host-mapped embed_tokens (discrete cards < 48 GB): frees 0.38 GB of d_trunk VRAM
    uint8_t* h_embed = nullptr;
    uint8_t* d_embed_mapped = nullptr;
    // adaptive VRAM expert cache pool allocated as independent ~384 MiB slabs so kv_grow_to() can reclaim slabs to keep 32K-128K KV 100% in VRAM!
    std::vector<uint8_t*> vcache_slabs;
    int vcache_slots_per_slab = 0;
    size_t vcache_slot_bytes = 0;
    int vcache_nslots = 0;
    uint8_t* vcache_slot_ptr(int s) const {
        return vcache_slabs[(size_t)(s / vcache_slots_per_slab)] + (size_t)(s % vcache_slots_per_slab) * vcache_slot_bytes;
    }
    uint64_t vcache_slot_off(int s) const {
        return (uint64_t)(uintptr_t)vcache_slot_ptr(s) - (uint64_t)(uintptr_t)d_sec4;
    }
    double t_load_trunk = 0, t_load_experts = 0;

    const uint8_t* tensor_dev(const std::string& name) const {
        if (d_embed_mapped && name == "model.embed_tokens.weight") return d_embed_mapped;
        return d_trunk + man.get(name).off;
    }
};

#ifdef STRATA_HY4_DISTRIBUTED
// The directory stores hotness order within each layer. Alternate ranks so both
// GPUs receive a mix of hot and cold experts without changing routed expert IDs.
inline bool load_expert_shard(GpuModel& g, const std::string& path, size_t budget, std::string& err) {
    const auto& dir = g.rd.expert_directory();
    const auto& section = g.rd.header().sections[4];
    constexpr size_t count = 41 * 512;
    if (dir.size() != count) { err = "Hy4 expert directory has the wrong geometry"; return false; }
    g.experts.assign(count, ExpertRef{0, 0, 0, 0, 4});
    g.expert_rank.assign(count, -1);
    uint64_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& e = dir[i];
        const size_t idx = (i / 512) * 512 + e.expert_id;
        if (e.expert_id >= 512 || g.expert_rank[idx] != -1) { err = "invalid Hy4 expert ID"; return false; }
        if (e.dn_offset >= e.body_bytes || e.body_offset > section.byte_length || e.body_bytes > section.byte_length - e.body_offset) {
            err = "Hy4 expert body lies outside its data section";
            return false;
        }
        g.expert_rank[idx] = int(i % 512);
        if ((i & 1) != size_t(g.expert_shard)) continue;
        g.experts[idx] = ExpertRef{bytes, e.dn_offset, e.gu_code_id, e.dn_code_id, 0};
        bytes += (uint64_t(e.body_bytes) + 4095) & ~4095ull;
    }
    if (!bytes || bytes > budget) { err = "Hy4 expert shard exceeds the local GPU memory budget"; return false; }
    const hipError_t allocation = hipMalloc((void**)&g.d_sec4, bytes);
    if (allocation != hipSuccess) { err = hipGetErrorString(allocation); return false; }
    const double started = now_s();
    std::atomic<bool> failed{false};
    std::atomic<size_t> next{size_t(g.expert_shard)};
    std::vector<std::jthread> threads;
    for (int t = 0; t < 4; ++t) threads.emplace_back([&] {
      try {
        if (hipSetDevice(g.primary_gpu) != hipSuccess) { failed = true; return; }
        AlignedFile file;
        if (!file.open(path, false)) { failed = true; return; }
        std::vector<uint8_t> staging;
        for (size_t i; !failed && (i = next.fetch_add(2)) < count;) {
            const auto& e = dir[i];
            const auto& local = g.experts[(i / 512) * 512 + e.expert_id];
            staging.resize(e.body_bytes);
            if (file.read_at(section.file_offset + e.body_offset, staging.data(), staging.size()) != staging.size() ||
                hipMemcpy(g.d_sec4 + local.body_off, staging.data(), staging.size(), hipMemcpyHostToDevice) != hipSuccess) {
                failed = true;
                break;
            }
        }
      } catch (const std::exception&) { failed = true; }
    });
    for (auto& thread : threads) thread.join();
    if (failed) { hipFree(g.d_sec4); g.d_sec4 = nullptr; err = "Hy4 expert shard loading failed"; return false; }
    g.n_vram_experts = count / 2;
    g.vram_expert_bytes = bytes;
    g.t_load_experts = now_s() - started;
    fprintf(stderr, "[load] rank %d: %llu local experts, %.2f GB in %.1f s\n", g.expert_shard,
            (unsigned long long)g.n_vram_experts, bytes / 1e9, g.t_load_experts);
    return true;
}
#endif

// Parallel direct read into a host-accessible buffer (checked non-exiting variant for HY-04 Vision error handling).
inline bool read_file_parallel_checked(const std::string& path, uint64_t file_off, uint64_t bytes, uint8_t* dst, double* seconds, const char* what, std::string& err) {
    if (bytes == 0) { *seconds = 0.0; return true; }
    const size_t CH = 64ull << 20;
    const uint64_t nchunks = (bytes + CH - 1) / CH;
    const int NT = (int)std::min<uint64_t>(4, std::max<uint64_t>(1, nchunks));
    std::atomic<uint64_t> next{0}, done_chunks{0};
    std::atomic<int> failed{0};
    double t0 = now_s();
    std::vector<std::thread> th;
    for (int t = 0; t < NT; ++t) {
        th.emplace_back([&]() {
            AlignedFile f;
            if (!f.open(path, true)) { failed = 1; return; }
            for (;;) {
                uint64_t c = next.fetch_add(1);
                if (c >= nchunks || failed.load()) break;
                size_t want = (size_t)std::min<uint64_t>(CH, bytes - c * CH);
                size_t rd_len = (want + 4095) & ~(size_t)4095;
                size_t got = f.read_at(file_off + c * CH, dst + c * CH, rd_len);
                if (got < want) {
                    fprintf(stderr, "short read in %s chunk %llu (%zu < %zu)\n", what, (unsigned long long)c, got, want);
                    failed = 1;
                    break;
                }
                uint64_t d = done_chunks.fetch_add(1) + 1;
                if (nchunks > 16 && (d * 10 / nchunks) != ((d - 1) * 10 / nchunks)) {
                    double dt = now_s() - t0;
                    fprintf(stderr, "[load %s] %llu%% %.1f s %.2f GB/s\n", what, (unsigned long long)(d * 10 / nchunks * 10), dt, (double)d * CH / std::max(dt, 1e-6) / 1e9);
                }
            }
        });
    }
    for (auto& t : th) t.join();
    if (failed.load()) {
        err = std::string("short read while loading ") + what + " from " + path;
        return false;
    }
    *seconds = now_s() - t0;
    return true;
}

inline void read_file_parallel(const std::string& path, uint64_t file_off, uint64_t bytes, uint8_t* dst, double* seconds, const char* what) {
    std::string err;
    if (!read_file_parallel_checked(path, file_off, bytes, dst, seconds, what, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        exit(1);
    }
}

// Non-exiting variant of stream_to_device (HY-04: allows bad/truncated .strata Vision shards to report ERR instead of exit(1)/exit(3)).
inline bool stream_to_device_checked(const std::string& path, uint64_t file_off, uint64_t bytes, uint8_t* dst, double* seconds, const char* what, std::string& err) {
    if (bytes == 0) { *seconds = 0.0; return true; }
    const uint64_t fo_al = file_off & ~4095ull;
    const size_t head_skip = (size_t)(file_off - fo_al);
    const uint64_t total_span = bytes + head_skip;
    const size_t CH = 64ull << 20;
    const int NB = 4;
    std::vector<void*> buf(NB, nullptr);
    std::vector<hipEvent_t> ev(NB, nullptr);
    hipStream_t st = nullptr;
    auto cleanup = [&]() {
        if (st) { (void)hipStreamSynchronize(st); (void)hipStreamDestroy(st); st = nullptr; }
        for (int i = 0; i < NB; ++i) {
            if (ev[i]) { (void)hipEventDestroy(ev[i]); ev[i] = nullptr; }
            if (buf[i]) { (void)hipHostFree(buf[i]); buf[i] = nullptr; }
        }
    };
    for (int i = 0; i < NB; ++i) {
        if (hipHostMalloc(&buf[i], CH, hipHostMallocDefault) != hipSuccess ||
            hipEventCreateWithFlags(&ev[i], hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            cleanup();
            err = std::string("failed to allocate pinned staging buffers for ") + what;
            return false;
        }
    }
    if (hipStreamCreate(&st) != hipSuccess) {
        (void)hipGetLastError();
        cleanup();
        err = std::string("failed to create HIP stream for ") + what;
        return false;
    }
    uint64_t nchunks = (total_span + CH - 1) / CH;
    const int NRD = (int)std::min<uint64_t>(4, std::max<uint64_t>(1, nchunks));
    std::vector<std::atomic<int>> slot_state(NB);
    for (int i = 0; i < NB; ++i) slot_state[i].store(0, std::memory_order_relaxed);
    std::vector<uint64_t> slot_chunk(NB, 0);
    std::vector<size_t> slot_len(NB, 0);
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<int> failed{0};
    std::mutex qm;
    double t0 = now_s();
    std::vector<std::thread> readers;
    for (int rt = 0; rt < NRD; ++rt) {
        readers.emplace_back([&]() {
            AlignedFile f;
            if (!f.open(path, true)) { failed = 1; return; }
            for (;;) {
                uint64_t c = 0;
                int s = -1;
                {
                    std::lock_guard<std::mutex> lk(qm);
                    if (next_chunk.load() >= nchunks || failed.load()) return;
                    for (int i = 0; i < NB; ++i) {
                        if (slot_state[i].load(std::memory_order_acquire) == 0) {
                            s = i;
                            slot_state[i].store(1, std::memory_order_relaxed);
                            c = next_chunk.fetch_add(1);
                            break;
                        }
                    }
                }
                if (s < 0) { std::this_thread::sleep_for(std::chrono::microseconds(100)); continue; }
                size_t want = (size_t)std::min<uint64_t>(CH, total_span - c * CH);
                size_t rd_len = (want + 4095) & ~(size_t)4095;
                size_t got = f.read_at(fo_al + c * CH, buf[s], rd_len);
                if (got < want) {
                    fprintf(stderr, "short read in %s chunk %llu (%zu < %zu)\n", what, (unsigned long long)c, got, want);
                    failed = 1;
                    slot_state[s].store(0, std::memory_order_release);
                    return;
                }
                slot_chunk[s] = c;
                slot_len[s] = want;
                slot_state[s].store(2, std::memory_order_release);
            }
        });
    }
    uint64_t copied = 0, last_print = 0;
    while (copied < nchunks && !failed.load()) {
        bool did = false;
        for (int s = 0; s < NB; ++s) {
            if (slot_state[s].load(std::memory_order_acquire) == 2) {
                uint64_t c = slot_chunk[s];
                const size_t sk = (c == 0) ? head_skip : 0;
                const uint64_t dst_off = (c == 0) ? 0 : (c * CH - head_skip);
                if (hipMemcpyAsync(dst + dst_off, (const uint8_t*)buf[s] + sk, slot_len[s] - sk, hipMemcpyHostToDevice, st) != hipSuccess ||
                    hipEventRecord(ev[s], st) != hipSuccess ||
                    hipEventSynchronize(ev[s]) != hipSuccess) {
                    (void)hipGetLastError();
                    failed = 1;
                    slot_state[s].store(0, std::memory_order_release);
                    break;
                }
                slot_state[s].store(0, std::memory_order_release);
                ++copied;
                did = true;
                if (nchunks > 16 && copied * 10 / nchunks != last_print) {
                    last_print = copied * 10 / nchunks;
                    double dt = now_s() - t0;
                    fprintf(stderr, "[load %s] %llu%% %.1f s %.2f GB/s\n", what, (unsigned long long)(last_print * 10), dt, (double)copied * CH / std::max(dt, 1e-6) / 1e9);
                }
            }
        }
        if (!did) std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    for (auto& t : readers) t.join();
    cleanup();
    if (failed.load()) {
        err = std::string("failed streaming ") + what + " from " + path;
        return false;
    }
    *seconds = now_s() - t0;
    return true;
}

// Streams [file_off, file_off+bytes) into device memory dst with parallel unbuffered readers and a ring of pinned staging buffers (handles arbitrary file_off alignment).
inline void stream_to_device(const std::string& path, uint64_t file_off, uint64_t bytes, uint8_t* dst, double* seconds, const char* what) {
    std::string err;
    if (!stream_to_device_checked(path, file_off, bytes, dst, seconds, what, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        exit(1);
    }
}

// Modern x86-64 CPUs (AVX2 / AVX-512) and ARM64 dotprod CPUs run fast CPU experts + AdaptiveExpertCache + bounce-ring prefill streaming.
inline bool host_cpu_fast() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__)
    return __builtin_cpu_supports("avx2");
#else
    return true;
#endif
#elif defined(__aarch64__)
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & (1ul << 20)) != 0;  // HWCAP_ASIMDDP
#else
    return true;
#endif
#else
    return false;
#endif
}

// Memory plan for a context of max_ctx tokens and prefill chunks of `chunk` tokens (chunk <= 0: pick one) on a card with `total` bytes: returns the chunk and, unless the
// user set them, exports HY4_KV_HOST (1: sparse-layer KV cache, IndexPool state and the absorbed kv_b copies live in pinned host memory read by the GPU, so a 128K context
// fits 8 GB cards) and HY4_RESERVE_GB (VRAM kept free for the runner when the hot experts are placed).
inline void hy4_setenv(const char* k, const char* v, int) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

inline double wddm_vram_floor_gb(size_t total_bytes) {
    const double tot_gib = (double)total_bytes / 1073741824.0;
#ifdef _WIN32
    // Hard Windows WDDM free-VRAM floor so desktop compositor, cuBLAS, CUDA Graph, and KV growth never page or OOM (#6528, #6693):
    // >= 30 GiB cards keep >= 2.00 GiB free; 20-30 GiB keep >= 1.50 GiB; 12-16 GiB keep >= 1.00 GiB; 6-8 GiB keep >= 600 MiB; 4 GiB keep >= 450 MiB.
    if (tot_gib >= 30.0) return 2.15;   // 2.00 GiB
    if (tot_gib >= 20.0) return 1.61;   // 1.50 GiB
    if (tot_gib >= 11.0) return 1.074;  // 1.00 GiB
    if (tot_gib >= 5.5)  return 0.644;  // 600 MiB
    return 0.483;                       // 450 MiB
#else
    // Reserve safe VRAM headroom for cuBLAS workspaces, CUDA Graph capture, and KV growth (#6693):
    // >= 30 GiB cards (e.g. 48 GB RTX 4090) keep >= 2.00 GiB free; 20-30 GiB keep >= 1.00 GiB; 12-16 GiB keep >= 0.65 GB.
    if (tot_gib >= 30.0) return 2.15;   // 2.00 GiB
    if (tot_gib >= 20.0) return 1.074;  // 1.00 GiB
    if (tot_gib >= 11.0) return 0.65;
    if (tot_gib >= 5.5)  return 0.35;
    return 0.25;
#endif
}

// Auto-enable load-time BF16->Q8_0 dense trunk compression on discrete GPUs <= 32 GB (< 36 GiB, e.g. RX 6700 XT 12 GB, 16 GB, RX 7900 XT/XTX 20-24 GB, R9700 32 GB)
// AND on unified memory APUs (e.g. Strix Halo 128 GB UMA @ 256 GB/s LPDDR5X), where shrinking BF16 dense trunk projections (~4.7 -> 2.5 GiB)
// frees +2.21 GiB VRAM for extra hot expert slots on discrete cards and cuts 2.21 GiB/tok of LPDDR5X decode traffic on UMA (+18-24% plain TG).
// >= 48 GB discrete cards keep native BF16 trunk. Override anytime with HY4_TRUNK_Q8=0|1.
inline bool want_gguf_trunk_q8(size_t total_vram) {
    if (const char* e = getenv("HY4_TRUNK_Q8")) return atoi(e) != 0;
    return gpu_is_uma() || (total_vram > 0 && total_vram < (36ull << 30));
}

// Tracks whether plan_memory auto-selected lossless Q8_0 KV (for HY4_FLASH_ACTIVE_FEATURES telemetry).
inline bool& q8_kv_auto_selected() {
    static bool v = false;
    return v;
}

inline int plan_memory(int max_ctx, int chunk, size_t total, const std::string& model_path, bool multi_gpu = false, bool has_vision = false, int n_peers = 0, size_t min_peer_total = 0, size_t free_bytes = 0, bool has_draft = true, int kv_resident_arg = -1) {
    const double GB = 1e9, tot = (double)total / GB;
    const double free_gb = (free_bytes > 0 && free_bytes <= total) ? ((double)free_bytes / GB) : tot;
    const double eff_tot = std::min(tot, free_gb + 0.35);
    const double min_card_gb = (multi_gpu && min_peer_total > 0) ? std::min(tot, (double)min_peer_total / GB) : tot;
    const double wddm_floor = wddm_vram_floor_gb(total);
    double trunk = 5.92, sec4_gb = 0.0;
    if (!model_path.empty()) {
        if (is_gguf_file(model_path)) {
            uint64_t tb = 0, eb = 0;
            if (probe_gguf_sizes(model_path, tb, eb, want_gguf_trunk_q8(total))) {
                trunk = (double)tb / GB;
                sec4_gb = (double)eb / GB;
            }
        } else {
            strata::artifact::StrataFileReader rd;
            std::string e;
            if (rd.open(model_path, e)) {
                trunk = (double)rd.header().sections[1].byte_length / GB;
                sec4_gb = (double)rd.header().sections[4].byte_length / GB;
            }
        }
    }
    // Discrete cards (< 48 GB) keep embed_tokens (0.38 GB) in pinned mapped host memory
    const bool host_embed = !getenv("HY4_EMBED_VRAM") && (total < (48ull << 30));
    if (host_embed && trunk > 0.5) trunk -= 0.38;
    // Compressed Q8 MLA KV cache (656 B/slot vs 1152 B/slot FP16, lossless FP16 RoPE):
    // Auto-select Q8_0 KV on tight discrete cards (<= 18 GiB) at >= 64K context so 12-16 GB cards
    // keep full 128K KV in VRAM via L3 elastic KV (6x faster than PCIe host-mapped KV above 8K).
    bool kv_q8 = false;
    q8_kv_auto_selected() = false;
    if (getenv("HY4_KV_Q8")) {
        kv_q8 = atoi(getenv("HY4_KV_Q8")) != 0;
    } else if (!gpu_is_uma() && eff_tot <= 18.0 && max_ctx >= 65536) {
        kv_q8 = true;
        q8_kv_auto_selected() = true;
        hy4_setenv("HY4_KV_Q8", "1", 1);
    }
    const double kv_row_b = kv_q8 ? 656.0 : 1152.0;
    // Plan explicit or OOTB auto --kv-resident <cells> (authoritative full-ctx pinned host KV + hot VRAM window).
    // Respects Windows WDDM commit ceilings, Linux cgroup v1/v2 memory.stat, and Linux AMDGPU ttm.pages_limit.
    int eff_kv_res_arg = kv_resident_arg;
    if (eff_kv_res_arg < 0) {
        if (const char* kr = getenv("HY4_KV_RESIDENT")) eff_kv_res_arg = atoi(kr);
    }
    const bool explicit_kv_host_env = (getenv("HY4_KV_HOST") != nullptr);
    const uint64_t host_pin_cap = kv_host_pin_ceiling_bytes();
    const KvResidentDecision krd = plan_kv_resident(
        eff_tot * 1.0e9 / 1073741824.0, max_ctx, kv_q8, 12,
        gpu_is_uma(), host_pin_cap, eff_kv_res_arg, explicit_kv_host_env);
    if (krd.enabled) {
        char rb[16];
        snprintf(rb, sizeof rb, "%d", krd.resident_cells);
        hy4_setenv("HY4_KV_RESIDENT_CELLS", rb, 1);
    } else {
        hy4_setenv("HY4_KV_RESIDENT_CELLS", "0", 1);
    }
    // Elastic KV initial sizing on single discrete cards (< 44 GiB, i.e. <= 32 GB cards) so idle KV never starves hot experts on 4-32 GB cards:
    //   <= 8 GB -> init 4096 (step 4096); 12 GB -> init 8192 (step 8192); 16..32 GB -> init 16384 (step 16384).
    // 48 GB cards (47.4 GiB >= 44 GiB) allocate full max_ctx KV directly without under-reserving (#6693).
    const double per_pos = 12.0 * kv_row_b + 12.0 * 512.0 + 12.0 * 64.0;
    int init_slots = krd.enabled ? krd.resident_cells : max_ctx;
    int kv_step = 16384;
    if (!krd.enabled && !multi_gpu && !getenv("HY4_KV_NO_GROW") && total < (44ull << 30)) {
        const int target_init = (tot <= 9.0) ? 4096 : (tot <= 13.5 ? 8192 : 16384);
        kv_step = target_init;
        if (max_ctx > target_init) {
            init_slots = target_init;
            if (getenv("HY4_KV_INIT_SLOTS")) init_slots = std::max(2048, std::min(max_ctx, atoi(getenv("HY4_KV_INIT_SLOTS"))));
            else {
                char b[16];
                snprintf(b, sizeof b, "%d", init_slots);
                hy4_setenv("HY4_KV_INIT_SLOTS", b, 1);
            }
        }
        if (!getenv("HY4_KV_STEP_SLOTS")) {
            char bs[16];
            snprintf(bs, sizeof bs, "%d", kv_step);
            hy4_setenv("HY4_KV_STEP_SLOTS", bs, 1);
        }
    }
    const double kv_init_gb = (double)((init_slots + 8 + 15) / 16 * 16) * per_pos / GB;
    const double wkv = 0.03;  // single-layer reusable FP16 wk/wv prefill scratch (28 MiB)
    const double cublas_gb = HY4_CUDA ? 0.12 : 0.0;  // reusable side-stream FP16 dequant + cuBLAS workspace/handles
    const double dfly_gb = has_draft ? (is_gguf_file(model_path) ? 1.15 : 0.28) : 0.0;  // DFly2.1 external GGUF weights (0.86 GiB) + runtime KV/logit/graph buffers
    auto est_work_gb = [&](int c) {
        // Aliased work_arena (max(2*c*16384*4, moe_ws_bytes(c))) + qa_h/H1/x/z/etc (~0.195 MB/tok) + SWA rings (30*(512+c)*kv_row_b) + misc 0.22 GB
        // #6744: the score buffer (chunk x (max_ctx / 4 + 8) floats) is part of the arena and grows with the context
        const double arena = (double)work_arena_bytes((uint64_t)(2.0 * c * 16384.0 * 4.0), (uint64_t)c, (uint64_t)max_ctx, (uint64_t)((double)c * 16.0 * 1536.0 * 6.0)) / GB;
        return arena + c * 0.195e6 / GB + 0.22 + 30.0 * (512.0 + c) * kv_row_b / GB;
    };
    if (chunk <= 0) {
        // L1: with zero-copy pinned-RAM prefill (HY4_PF_BOUNCE=0), 4096 chunks on 16+ GB cards and 8192 on 32+ GB cards
        // amortize PCIe/stream overhead (especially on x4/x8 links), while est_work_gb steps down cleanly at 256K-1M ctx (#6744).
        int c = (multi_gpu && max_ctx >= 98304 && tot < 40.0) ? 2048
              : (tot >= 44.0 ? ((max_ctx >= 8192) ? 8192 : 4096)
              : (tot >= 28.0 ? ((max_ctx >= 8192 && max_ctx <= 65536) ? 8192 : 4096)
              : (tot >= 15.0 ? 4096 : (tot >= 11.5 ? 2048 : (tot >= 7.0 ? 1024 : 512)))));
        if (multi_gpu && min_card_gb < 14.0 && c > 4096) c = 4096;
        if (multi_gpu && min_card_gb < 10.0 && c > 2048) c = 2048;
        const double work_cap = (tot >= 15.0) ? 0.22 : (tot >= 7.0 ? 0.16 : 0.14);
        while (c > 256 && est_work_gb(c) > work_cap * eff_tot) c >>= 1;
        while (c > 256 && trunk + est_work_gb(c) + kv_init_gb + wkv + cublas_gb + dfly_gb + wddm_floor > eff_tot) c >>= 1;
        // Preserve 100%-resident placement when a smaller chunk keeps all experts + full KV in VRAM (e.g. SQ-96 128K on 96 GB card)
        if (sec4_gb > 0.0 && c > 4096) {
            const double kv_full = (double)((max_ctx + 8 + 15) / 16 * 16) * per_pos / GB;
            if (trunk + sec4_gb + est_work_gb(c) + kv_full + wkv + cublas_gb + dfly_gb + wddm_floor > eff_tot &&
                trunk + sec4_gb + est_work_gb(c >> 1) + kv_full + wkv + cublas_gb + dfly_gb + wddm_floor <= eff_tot)
                c >>= 1;
        }
        chunk = c;
    }
    const double slots = (double)((max_ctx + 8 + 15) / 16 * 16);
    const double rows = 12.0 * slots * kv_row_b / GB;                                                       // full max_ctx sparse-layer KV rows
    const double pivg = 12.0 * (double)max_ctx * 512.0 / GB + 12.0 * (double)(max_ctx / 4 + 8) * 256.0 / GB;  // full max_ctx IndexPool iv/ig + pooled keys
    const double work_gb = est_work_gb(chunk);
    // Check if initial elastic KV fits in VRAM with WDDM floor + DFly2; on 4-6 GB cards (where trunk spills or barely fits), put KV in pinned host RAM.
    const double trunk_in_vram = (eff_tot < trunk + wddm_floor + 0.50) ? 0.0 : trunk;
    int mask = 0;
    if (!krd.enabled && trunk_in_vram + work_gb + pivg + rows + wkv + cublas_gb + dfly_gb + wddm_floor > eff_tot) mask |= 1;
    long dev_pos = 0;
    if (!krd.enabled && (mask & 1) && !getenv("HY4_KV_HOST")) {
        const double avail = eff_tot - trunk_in_vram - work_gb - wkv - cublas_gb - dfly_gb - wddm_floor;
        dev_pos = avail > 0 ? (long)(avail * GB / per_pos) / 1024 * 1024 : 0;
        if (dev_pos >= 4096 && dev_pos < max_ctx && trunk_in_vram > 0.0) {
            mask &= ~1;
            char b[16];
            snprintf(b, sizeof b, "%ld", dev_pos);
            hy4_setenv("HY4_KV_DEVPOS", b, 1);
        } else dev_pos = 0;
    }
    if (krd.enabled) {
        mask = 0;
        hy4_setenv("HY4_KV_HOST", "0", 1);
    } else if (getenv("HY4_KV_HOST")) mask = atoi(getenv("HY4_KV_HOST"));
    else {
        char m[8];
        snprintf(m, sizeof m, "%d", mask);
        hy4_setenv("HY4_KV_HOST", m, 1);
    }
    {
        char b[32];
        const double host_kv = krd.enabled ? ((double)krd.full_host_bytes / GB)
                             : (((mask & 1) || dev_pos) ? (rows + (dev_pos ? pivg : 0.0)) : 0.0);
        const double host_emb = host_embed ? 0.40 : 0.0;
        const double host_trunk = (trunk_in_vram == 0.0) ? trunk : 0.0;
        const double host_bounce = (tot < 48.0) ? ((tot >= 20.0) ? 0.82 : ((tot >= 10.0) ? 0.28 : 0.22)) : 0.0;
        snprintf(b, sizeof b, "%.2f", host_kv + host_emb + host_trunk + host_bounce + 0.35);
        hy4_setenv("HY4_HOST_NEED_GB", b, 1);
    }
    if (!getenv("HY4_RESERVE_GB")) {
        // L3: Extend elastic growing KV reserve to 32 GB cards (total < 44 GiB, matching init_slots above) so idle KV
        // never starves hot experts on 4-32 GB cards; load_experts_tiered ensures reclaimable vcache slabs cover KV growth
        // and kv_grow_to() spills cleanly to host RAM if context reaches 1M (#6693).
        const double full_kv_gb = rows + pivg;
        const bool elastic_kv_vram = !krd.enabled && !(mask & 1) && !dev_pos && (init_slots < max_ctx) && (total < (44ull << 30));
        const double kv_res = krd.enabled ? ((double)krd.vram_res_bytes / GB)
                            : ((mask & 1) ? 0.0
                            : (dev_pos ? (dev_pos * per_pos / GB)
                            : (elastic_kv_vram ? kv_init_gb : full_kv_gb)));
        if (elastic_kv_vram && full_kv_gb > kv_init_gb) {
            char bg[32];
            snprintf(bg, sizeof bg, "%.2f", std::max(0.0, full_kv_gb - kv_init_gb));
            hy4_setenv("HY4_KV_GROW_DELTA_GB", bg, 1);
        } else {
            hy4_setenv("HY4_KV_GROW_DELTA_GB", "0", 1);
        }
        // Compact double-buffered d_scratch[0..1]: 2x96 MiB on 8 GB, 2x160 MiB on 10-12 GB, 2x256 MiB on 16 GB, 2x384 MiB on 24-48 GB!
        const double pf_res = (mask != 0 || tot >= 64.0) ? 0.0
                            : (tot >= 21.5 ? 0.82 : (tot >= 14.5 ? 0.56 : (tot >= 10.0 ? 0.34 : 0.22)));
        const double vis_res = (multi_gpu && has_vision) ? 1.15 : 0.0;
        const int eff_peers = std::max(n_peers, multi_gpu ? 1 : 0);
        const double peer_graph_res = multi_gpu ? ((double)eff_peers * ((double)chunk * 1536.0 * 4.0 / GB + 0.05) + 0.30) : 0.0;
        // Convert decimal GB -> GiB to match load_gpu_model's reserve_gb * 1073741824.0 without 7.4% silent waste!
        const double reserve_gib = (work_gb + kv_res + wkv + cublas_gb + dfly_gb + pf_res + vis_res + peer_graph_res + wddm_floor) / 1.073741824;
        char b[32];
        snprintf(b, sizeof b, "%.2f", reserve_gib);
        hy4_setenv("HY4_RESERVE_GB", b, 1);
    }
    fprintf(stderr, "[plan] ctx %d (init %d, kv=%s) chunk %d: buffers ~%.2f GB, KV+idx %.2f GB (128K full %.2f GB), dfly %.2f GB, floor %.2f GB, trunk %.2f GB%s on %.1f/%.1f GB -> host mask %d; reserve %s GiB\n",
            max_ctx, init_slots, kv_q8 ? "q8" : "fp16", chunk, work_gb, kv_init_gb, rows + pivg, dfly_gb, wddm_floor, trunk, host_embed ? " (embed in RAM)" : "", free_gb, tot, atoi(getenv("HY4_KV_HOST")), getenv("HY4_RESERVE_GB"));
    if (krd.enabled) {
        fprintf(stderr, "[plan] --kv-resident active (%s): %d VRAM cells (%.1f MiB VRAM) + %d full ctx pinned host (%.2f GiB RAM, pin cap %.1f GiB) -> saved %.2f GiB VRAM\n",
                krd.reason, krd.resident_cells, krd.vram_res_bytes / 1048576.0, max_ctx,
                krd.full_host_bytes / 1073741824.0, host_pin_cap / 1073741824.0,
                (double)(krd.full_host_bytes > krd.vram_res_bytes ? (krd.full_host_bytes - krd.vram_res_bytes) : 0) / 1073741824.0);
    }
    if (dev_pos) fprintf(stderr, "[plan] growable KV: up to %ld positions stay in VRAM, moves to pinned host memory if context exceeds that\n", dev_pos);
    return chunk;
}

inline double host_mem_gb();
// RAM this process may use: min(MemTotal, the tightest cgroup v1/v2 available ceiling crediting reclaimable file cache), in GiB
inline double ram_limit_gb(bool* out_cgroup_limited = nullptr) {
    const double host_gb = host_mem_gb();
#ifndef _WIN32
    const uint64_t host_bytes = strata::platform::cgroup_mem::gib_to_bytes(host_gb);
    const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(host_bytes);
    if (out_cgroup_limited) *out_cgroup_limited = cg.limited;
    if (cg.limited && cg.available_bytes != strata::platform::cgroup_mem::kUnlimited) {
        return std::min(host_gb, static_cast<double>(cg.available_bytes) / 1073741824.0);
    }
    if (cg.limit_bytes != strata::platform::cgroup_mem::kUnlimited) {
        return std::min(host_gb, static_cast<double>(cg.limit_bytes) / 1073741824.0);
    }
#else
    if (out_cgroup_limited) *out_cgroup_limited = false;
#endif
    return host_gb;
}

inline double host_mem_gb() {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (double)ms.ullTotalPhys / 1073741824.0;
    return 64.0;
#else
    FILE* f = fopen("/proc/meminfo", "r");
    double kb = 64.0 * 1048576.0;
    if (f) {
        char ln[256];
        while (fgets(ln, sizeof ln, f))
            if (sscanf(ln, "MemTotal: %lf kB", &kb) == 1) break;
        fclose(f);
    }
    return kb / 1048576.0;
#endif
}

// Available host RAM right now (MemAvailable / ullAvailPhys, capped by cgroup free headroom), in GiB
inline double ram_avail_gb() {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (double)ms.ullAvailPhys / 1073741824.0;
    return 0.0;
#else
    double avail_kb = 0.0, free_kb = 0.0, buf_kb = 0.0, cache_kb = 0.0;
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char ln[256];
        double v = 0.0;
        while (fgets(ln, sizeof ln, f)) {
            if (sscanf(ln, "MemAvailable: %lf kB", &v) == 1) avail_kb = v;
            else if (sscanf(ln, "MemFree: %lf kB", &v) == 1) free_kb = v;
            else if (sscanf(ln, "Buffers: %lf kB", &v) == 1) buf_kb = v;
            else if (sscanf(ln, "Cached: %lf kB", &v) == 1) cache_kb = v;
        }
        fclose(f);
    }
    double gb = (avail_kb > 0.0 ? avail_kb : (free_kb + buf_kb + cache_kb)) / 1048576.0;
    if (FILE* fm = fopen("/sys/fs/cgroup/memory.max", "r")) {
        char buf[64] = {0};
        double lim = 0.0;
        if (fgets(buf, sizeof buf, fm) && sscanf(buf, "%lf", &lim) == 1 && lim > 1e9 && lim < 1e15) {
            double cur = 0.0, inact = 0.0;
            if (FILE* fc = fopen("/sys/fs/cgroup/memory.current", "r")) {
                if (fscanf(fc, "%lf", &cur) != 1) cur = 0.0;
                fclose(fc);
            }
            if (FILE* fs = fopen("/sys/fs/cgroup/memory.stat", "r")) {
                char ln[256];
                double v = 0.0;
                while (fgets(ln, sizeof ln, fs))
                    if (sscanf(ln, "inactive_file %lf", &v) == 1) { inact = v; break; }
                fclose(fs);
            }
            const double cg_avail = std::max(0.0, lim - std::max(0.0, cur - inact)) / 1073741824.0;
            gb = (gb > 0.0) ? std::min(gb, cg_avail) : cg_avail;
        }
        fclose(fm);
    }
    if (FILE* fm = fopen("/sys/fs/cgroup/memory/memory.limit_in_bytes", "r")) {
        char buf[64] = {0};
        double lim = 0.0;
        if (fgets(buf, sizeof buf, fm) && sscanf(buf, "%lf", &lim) == 1 && lim > 1e9 && lim < 1e15) {
            double cur = 0.0, inact = 0.0;
            if (FILE* fc = fopen("/sys/fs/cgroup/memory/memory.usage_in_bytes", "r")) {
                if (fscanf(fc, "%lf", &cur) != 1) cur = 0.0;
                fclose(fc);
            }
            if (FILE* fs = fopen("/sys/fs/cgroup/memory/memory.stat", "r")) {
                char ln[256];
                double v = 0.0;
                while (fgets(ln, sizeof ln, fs))
                    if (sscanf(ln, "total_inactive_file %lf", &v) == 1) { inact = v; break; }
                fclose(fs);
            }
            const double cg_avail = std::max(0.0, lim - std::max(0.0, cur - inact)) / 1073741824.0;
            gb = (gb > 0.0) ? std::min(gb, cg_avail) : cg_avail;
        }
        fclose(fm);
    }
    return gb;
#endif
}

#if HY4_CUDA || HY4_HIP_PEERS
// Returns false on Linux when two CUDA GPUs sit behind separate PCIe root ports (PHB / SYS) without
// NVLink / native P2P atomics. Avoiding cudaDeviceEnablePeerAccess + cudaMemcpyPeer on PHB/ACS boards
// (e.g. 2x RTX A4000) prevents faulting the peer GPU's context or hitting ~98 ms/copy PHB stalls.
inline bool p2p_topology_safe(int dev0, int dev1) {
    if (const char* fp = getenv("HY4_PEER_FORCE_P2P"); fp && atoi(fp) != 0) return true;
#if HY4_CUDA
    int atomic_ok = 0;
    if (cudaDeviceGetP2PAttribute(&atomic_ok, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) == cudaSuccess && atomic_ok) {
        return true;  // NVLink or true hardware P2P switch with native atomics
    }
    (void)cudaGetLastError();
#if defined(__linux__)
    auto ancestors = [](int d) -> std::vector<std::string> {
        char bdf[64] = {};
        if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), d) != cudaSuccess) { (void)cudaGetLastError(); return {}; }
        for (char* p = bdf; *p; ++p) if (*p >= 'A' && *p <= 'Z') *p = (char)(*p - 'A' + 'a');
        std::string sys = std::string("/sys/bus/pci/devices/") + bdf;
        char resolved[4096] = {};
        if (!realpath(sys.c_str(), resolved)) return {};
        std::vector<std::string> parts;
        std::string s(resolved);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t nxt = s.find('/', pos);
            if (nxt == std::string::npos) nxt = s.size();
            if (nxt > pos) parts.push_back(s.substr(pos, nxt - pos));
            pos = nxt + 1;
        }
        if (!parts.empty()) parts.pop_back();
        return parts;
    };
    const auto a0 = ancestors(dev0), a1 = ancestors(dev1);
    if (!a0.empty() && !a1.empty()) {
        size_t common_bridges = 0;
        const size_t n = std::min(a0.size(), a1.size());
        for (size_t i = 0; i < n && a0[i] == a1[i]; ++i) {
            if (a0[i].find(':') != std::string::npos && a0[i].find('.') != std::string::npos) ++common_bridges;
        }
        if (common_bridges == 0) return false;  // PHB / NODE / SYS (no shared PCIe switch)
    }
#endif
#endif
    return true;
}

// Verify that peer access actually moves data both ways AND is fast (not a broken/stalling PHB):
// some PCIe host-bridge ("PHB") pairs (e.g. 2x RTX A4000 behind CPU root complex) report
// hipDeviceCanAccessPeer==1 and succeed on hipDeviceEnablePeerAccess, yet hipMemcpyPeerAsync either
// leaves destination buffers zeroed/corrupt OR stalls at ~98 ms/copy (8.1 s/step across 41 layers vs
// ~25 us for portable host-pinned DMA). Test the exact async peer copy path both ways and require
// both bit-exact data integrity and <= 2.0 ms per 64 KiB roundtrip.
inline bool p2p_probe_pair(int dev0, int dev1, double* out_ms = nullptr) {
    constexpr size_t kN = 1 << 14;  // 64 KiB
    std::vector<uint32_t> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) h[i] = 0x9e3779b9u ^ (uint32_t)(i * 2654435761u);
    uint32_t* d[2] = {nullptr, nullptr};
    hipStream_t st[2] = {nullptr, nullptr};
    const int dev[2] = {dev0, dev1};
    bool ok = true, tested = true;
    for (int k = 0; k < 2 && tested; ++k) {
        if (hipSetDevice(dev[k]) != hipSuccess ||
            hipMalloc((void**)&d[k], kN * 4) != hipSuccess ||
            hipStreamCreate(&st[k]) != hipSuccess) {
            (void)hipGetLastError();
            tested = false;
        }
    }
    double total_copy_ms = 0.0;
    for (int dir = 0; dir < 2 && tested && ok; ++dir) {
        const int from = dir == 0 ? 0 : 1, to = 1 - from;
        if (hipSetDevice(dev[from]) != hipSuccess ||
            hipMemcpy(d[from], h.data(), kN * 4, hipMemcpyHostToDevice) != hipSuccess) {
            tested = false;
            break;
        }
        if (hipSetDevice(dev[to]) != hipSuccess ||
            hipMemset(d[to], 0, kN * 4) != hipSuccess) {
            tested = false;
            break;
        }
        const double t0 = now_s();
        if (hipMemcpyPeerAsync(d[to], dev[to], d[from], dev[from], kN * 4, st[to]) != hipSuccess ||
            hipStreamSynchronize(st[to]) != hipSuccess) {
            tested = false;
            break;
        }
        total_copy_ms += (now_s() - t0) * 1000.0;
        if (hipMemcpy(back.data(), d[to], kN * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            tested = false;
            break;
        }
        ok = std::memcmp(back.data(), h.data(), kN * 4) == 0;
        if (total_copy_ms > 5.0) break;  // early-exit slow PHB stall before wasting a second direction
    }
    for (int k = 0; k < 2; ++k) {
        (void)hipSetDevice(dev[k]);
        if (st[k]) (void)hipStreamDestroy(st[k]);
        if (d[k]) (void)hipFree(d[k]);
    }
    (void)hipSetDevice(dev0);
    if (out_ms) *out_ms = total_copy_ms;
    if (!tested) {
        (void)hipGetLastError();
        return false;
    }
    if (!ok) return false;
    const char* force_p2p = getenv("HY4_PEER_FORCE_P2P");
    if (!(force_p2p && atoi(force_p2p) != 0) && total_copy_ms > 2.0) return false;
    return true;
}
#endif

// The GPU's own (dedicated, BIOS carve-out) memory on a unified-memory chip: what is NOT the system RAM. Windows: hipMemGetInfo's total (the
// dedicated video memory; a Strix Halo with a 112 GB carve-out reports 111.8 GB there and leaves the OS 31.6 GB). Linux: the amdgpu driver's
// mem_info_vram_total of the device (the carve-out, 0.5-4 GiB on a GTT-backed Strix Halo; hipMemGetInfo reports the GTT there, which is RAM).
// Unreadable on Linux: 4 GiB at most (the safe side: the RAM budget caps the arena).
inline uint64_t uma_dedicated_bytes(int dev) {
    size_t fr = 0, tot = 0;
    (void)hipSetDevice(dev);
    const bool have = hipMemGetInfo(&fr, &tot) == hipSuccess;
    if (!have) (void)hipGetLastError();
#ifdef _WIN32
    return have ? (uint64_t)tot : 0;
#else
    char bus[64] = {0};
    if (hipDeviceGetPCIBusId(bus, (int)sizeof bus, dev) == hipSuccess && bus[0]) {
        std::string path = std::string("/sys/bus/pci/devices/") + bus + "/mem_info_vram_total";
        for (auto& ch : path) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (FILE* f = fopen(path.c_str(), "r")) {
            unsigned long long v = 0;
            const bool ok = fscanf(f, "%llu", &v) == 1;
            fclose(f);
            if (ok) return (uint64_t)v;
        }
    }
    (void)hipGetLastError();
    return have ? std::min<uint64_t>((uint64_t)tot, 4ull << 30) : 0;
#endif
}

// Expert tiering for cards that cannot hold Section 4: the hottest ranks (rank-major over the 41 layers, Section 4 is stored hot to cold) go to a device arena,
// every other expert goes to pinned, device-mapped host memory that the GPU reads directly (zero-copy over PCIe). Each expert's body_off is rewritten as the
// (wrapping) distance of its final address from g.d_sec4, so the kernels keep their `sec4 + body_off` addressing and need no change.
inline bool load_experts_tiered(GpuModel& g, const std::string& path, size_t vram_budget, bool cpu_mode, std::string& err) {
    const auto& h = g.rd.header();
    const auto& dir = g.rd.expert_directory();
    const size_t N = dir.size();
    auto al = [](uint64_t x) { return (x + 4095) & ~4095ull; };
    std::vector<uint8_t> tier(N, 1);
    std::vector<int> owner(N, -1);  // 0 = primary GPU, 1..ng-1 = peer GPU, -1 = host
    std::vector<uint64_t> off(N, 0);
    const size_t ng = 1 + g.peer_devs.size();
    std::vector<uint64_t> vcap(ng, 0), vb_gpu(ng, 0), nv_gpu(ng, 0);
    // Adaptive VRAM expert cache (single-GPU cpu_mode): when host RAM fits all experts (e.g. 64 GB+ Hero cards), use 100% dynamic slots;
    // when multi-GPU (--gpus 0,1...), distribute static experts across all GPUs (e.g. 2x V100 32 GB = 64 GB HBM2).
    bool cgroup_limited = false;
    const double lim_gb = ram_limit_gb(&cgroup_limited), avail_gb = ram_avail_gb();
    double ram_budget_gb = 0.0;
    {
        // Compute safe RAM budget on BOTH Windows and Linux so swap is 0 (#6556, #6528):
        // reserve OS + WDDM commit headroom + Vision + Engram LRU + ColdStore + host KV/bounce.
        if (const char* rb = getenv("HY4_RAM_BUDGET_GB") ? getenv("HY4_RAM_BUDGET_GB") : getenv("STRATA_HY4_RAM_GB")) {
            ram_budget_gb = std::max(0.0, atof(rb));
        } else {
            const double need = getenv("HY4_HOST_NEED_GB") ? atof(getenv("HY4_HOST_NEED_GB")) : 0.0;
            const double def_eng_mib = (lim_gb <= 20.0) ? 128.0 : (lim_gb <= 40.0 ? 256.0 : (lim_gb <= 72.0 ? 512.0 : 850.0));
            const double engram_gb = getenv("HY4_ENGRAM_CACHE_MIB") ? std::max(0.0, atof(getenv("HY4_ENGRAM_CACHE_MIB")) / 1024.0) : (def_eng_mib / 1024.0);
            const double vis_extra = g.has_vision ? 1.25 : 0.0;  // Vision shard (0.93 GB) + decode scratch
#ifdef _WIN32
            const double os_tot_res = std::max(4.5, 0.10 * lim_gb);
            const double os_avail_res = std::max(3.0, 0.06 * lim_gb);
            const double by_total = lim_gb - os_tot_res - need - engram_gb - 0.85 - vis_extra;
            const double by_avail = avail_gb - os_avail_res - need - engram_gb - 0.65 - vis_extra;
#else
            const double os_tot_res = std::max(5.5, 0.11 * lim_gb);
            const double os_avail_res = std::max(4.5, 0.08 * lim_gb);
            const double by_total = lim_gb - os_tot_res - need - engram_gb - 1.15 - vis_extra;
            const double by_avail = avail_gb - os_avail_res - need - engram_gb - 0.85 - vis_extra;
#endif
            ram_budget_gb = std::max(0.0, (avail_gb > 0.5) ? std::min(by_total, by_avail) : by_total);
        }
        if (g.ram_experts_gb_cap >= 0.0) {
            ram_budget_gb = std::min(ram_budget_gb, g.ram_experts_gb_cap);
        }
    }
    const uint64_t ram_budget_bytes = strata::platform::cgroup_mem::gib_to_bytes(ram_budget_gb);
    uint64_t all_al_bytes = 0;
    size_t max_body_sz = 0;
    for (size_t i = 0; i < N; ++i) {
        const uint64_t sz = al(dir[i].body_bytes);
        all_al_bytes += sz;
        max_body_sz = std::max<size_t>(max_body_sz, (size_t)sz);
    }
    // #6648: on unified memory (Strix Halo, 890M, 780M) the VRAM arena, the adaptive VRAM slots and the host-resident experts are ONE physical pool.
    // The arena takes at most the safe RAM budget, there are no adaptive slots (they copy experts that also sit in host RAM), and the host-resident
    // experts get what the arena leaves; the coldest ranks go to the SSD tier. A 128 GiB Strix Halo with SQ-128 at 128K took 97 GB of slots next to
    // a 106 GB host arena and was killed by the OOM killer.
    const bool uma_pool = ng == 1 && gpu_is_uma();
    const uint64_t dedicated_bytes = uma_pool ? uma_dedicated_bytes(g.primary_gpu) : 0;
    if (uma_pool) {
        const uint64_t capped = uma_vram_budget(true, vram_budget, ram_budget_bytes, dedicated_bytes);
        if (capped < vram_budget)
            fprintf(stderr, "[load] unified memory: GPU arena %.1f GB -> %.1f GB (%.1f GB dedicated + the safe RAM budget %.1f GB; GPU and host experts share one pool)\n",
                    vram_budget / 1e9, capped / 1e9, dedicated_bytes / 1e9, ram_budget_bytes / 1e9);
        vram_budget = (size_t)capped;
    }
    const uint64_t host_room_bytes = uma_host_room(uma_pool, ram_budget_bytes, vram_budget, dedicated_bytes, all_al_bytes);
    // Cross-platform (Windows + Linux + macOS) automatic SSD cold-expert tier (#6556, #6528):
    // whenever host experts exceed safe MemAvailable / ullAvailPhys, auto-enable cpu_mode so ColdStore streams cold tail from SSD with 0 swap!
    const uint64_t est_host_need = all_al_bytes > vram_budget ? (all_al_bytes - vram_budget) : 0;
    if (!cpu_mode && est_host_need > host_room_bytes) {
        cpu_mode = true;
        fprintf(stderr, "[load] host experts %.1f GB exceed safe RAM budget %.1f GB (avail %.1f / %.1f GiB); auto-enabling 4-tier CPU + SSD cold-expert streaming\n",
                est_host_need / 1e9, ram_budget_gb, avail_gb, lim_gb);
    }
    std::vector<uint64_t> tot_vcap(ng, 0);
    tot_vcap[0] = vram_budget;
    std::vector<bool> peer_p2p(g.peer_devs.size(), false);
    size_t preserve = (size_t)1024 << 20;
#if HY4_CUDA || HY4_HIP_PEERS
    const bool force_no_p2p = getenv("HY4_PEER_NO_P2P") && atoi(getenv("HY4_PEER_NO_P2P")) != 0;
    // Per-peer reserve covers exact moe_ws_bytes(Tc) + z_h/idx/w/zout + 41-layer CUDA Graph capture + driver context headroom
    const size_t chunk_ws = (size_t)std::max(g.planned_chunk, 1024) * 16ull * 1536ull * 6ull +
                            (size_t)std::max(g.planned_chunk, 1024) * 1536ull * 10ull + (512ull << 20);
    const char* reserve_mb = getenv("HY4_PEER_RESERVE_MB");
    preserve = (reserve_mb && atoi(reserve_mb) > 0)
        ? ((size_t)atoi(reserve_mb) << 20)
        : std::max<size_t>((size_t)1024 << 20, chunk_ws);
    for (size_t p = 0; p < g.peer_devs.size(); ++p) {
        const int pd = g.peer_devs[p];
        HCK(hipSetDevice(pd));
        size_t pfr = 0, ptot = 0;
        HCK(gpu_mem_info(&pfr, &ptot));
        tot_vcap[1 + p] = pfr > preserve ? (uint64_t)(pfr - preserve) : 0;
        if (tot_vcap[1 + p] == 0) {
            fprintf(stderr, "[load] peer GPU%d free %.2f GiB <= required reserve %.2f GiB (chunk=%d); placing 0 experts on GPU%d\n",
                    pd, pfr / 1073741824.0, preserve / 1073741824.0, g.planned_chunk, pd);
        }
        int can01 = 0, can10 = 0;
        if (!force_no_p2p &&
            hipDeviceCanAccessPeer(&can01, g.primary_gpu, pd) == hipSuccess && can01 &&
            hipDeviceCanAccessPeer(&can10, pd, g.primary_gpu) == hipSuccess && can10) {
            if (!p2p_topology_safe(g.primary_gpu, pd)) {
                fprintf(stderr,
                        "hy4: gpu %d <-> gpu %d: GPUs sit behind a PCIe host bridge (PHB/SYS, no shared PCIe switch or NVLink); "
                        "using portable host-pinned bounce (HY4_PEER_FORCE_P2P=1 overrides)\n",
                        g.primary_gpu, pd);
                peer_p2p[p] = false;
                continue;
            }
            HCK(hipSetDevice(g.primary_gpu));
            hipError_t e0 = hipDeviceEnablePeerAccess(pd, 0);
            if (e0 != hipSuccess) (void)hipGetLastError();
            HCK(hipSetDevice(pd));
            hipError_t e1 = hipDeviceEnablePeerAccess(g.primary_gpu, 0);
            if (e1 != hipSuccess) (void)hipGetLastError();
            // Treat both hipSuccess and PeerAccessAlreadyEnabled as P2P enabled, then verify data integrity
            const bool ok0 = (e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled);
            const bool ok1 = (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled);
            bool p2p_ok = ok0 && ok1;
            double p2p_ms = 0.0;
            if (p2p_ok && !p2p_probe_pair(g.primary_gpu, pd, &p2p_ms)) {
                fprintf(stderr,
                        "hy4: gpu %d <-> gpu %d: peer access enabled but round-trip async P2P probe failed "
                        "(%.2f ms; PCIe host bridge / ACS); falling back to portable host-pinned bounce\n",
                        g.primary_gpu, pd, p2p_ms);
                (void)hipSetDevice(g.primary_gpu);
                (void)hipDeviceDisablePeerAccess(pd);
                (void)hipGetLastError();
                (void)hipSetDevice(pd);
                (void)hipDeviceDisablePeerAccess(g.primary_gpu);
                (void)hipGetLastError();
                p2p_ok = false;
            }
            peer_p2p[p] = p2p_ok;
        }
    }
    HCK(hipSetDevice(g.primary_gpu));
#endif
    if (g.vram_experts_gb_cap >= 0.0) {
        const uint64_t total_cap_b = (uint64_t)(g.vram_experts_gb_cap * 1073741824.0);
        uint64_t sum_vcap = 0;
        for (size_t gi = 0; gi < ng; ++gi) sum_vcap += tot_vcap[gi];
        if (sum_vcap > total_cap_b) {
            const double scale = sum_vcap > 0 ? ((double)total_cap_b / (double)sum_vcap) : 0.0;
            for (size_t gi = 0; gi < ng; ++gi) {
                tot_vcap[gi] = (uint64_t)((double)tot_vcap[gi] * scale);
            }
            fprintf(stderr, "[load] --vram-experts-gb %.2f cap applied across %zu GPU(s):", g.vram_experts_gb_cap, ng);
            for (size_t gi = 0; gi < ng; ++gi) {
                const int dev = gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1];
                fprintf(stderr, " GPU%d<=%.2fGiB", dev, tot_vcap[gi] / 1073741824.0);
            }
            fprintf(stderr, "\n");
        }
        vram_budget = (size_t)tot_vcap[0];
    }
    uint64_t sum_vram_budget = 0;
    for (size_t gi = 0; gi < ng; ++gi) sum_vram_budget += tot_vcap[gi];

    // L4: Enable per-card adaptive VRAM expert cache on BOTH single-GPU AND multi-GPU whenever experts spill to host RAM!
    // If all experts already fit 100% in static multi-GPU VRAM (all_al_bytes <= sum_vram_budget), keep dyn_frac=0 (zero padding waste).
    double dyn_frac = 1.0;
    if (getenv("HY4_VCACHE_FRAC")) {
        dyn_frac = std::max(0.0, std::min(1.0, atof(getenv("HY4_VCACHE_FRAC"))));
    } else if (ng >= 2) {
        if (!cpu_mode || all_al_bytes <= sum_vram_budget) {
            dyn_frac = 0.0;  // 100% VRAM-resident across GPUs: no host misses to adaptively promote
        } else {
            const double avg_body_sz = N > 0 ? ((double)all_al_bytes / (double)N) : (double)max_body_sz;
            if (all_al_bytes > ram_budget_bytes && sum_vram_budget > 0) {
                const uint64_t overflow = all_al_bytes - ram_budget_bytes;
                const double static_share = std::min(0.75, (double)overflow / (double)sum_vram_budget);
                dyn_frac = std::max(0.25, 1.0 - static_share);
            } else if ((double)max_body_sz > 1.20 * avg_body_sz) {
                dyn_frac = 0.35;  // mixed-precision SQ pack: tight static hot core + 35% adaptive vcache per GPU
            } else {
                dyn_frac = 0.50;  // uniform pack: 50% static hot core + 50% adaptive vcache per GPU
            }
        }
    } else if (cpu_mode && all_al_bytes > ram_budget_bytes && vram_budget > 0) {
        const uint64_t overflow = all_al_bytes - ram_budget_bytes;
        const double static_share = std::min(0.75, (double)overflow / (double)vram_budget);
        dyn_frac = std::max(0.25, 1.0 - static_share);
    } else if (cpu_mode && N > 0 && vram_budget >= (3ull << 30)) {
        // #6614: Mixed-precision SQ packs (e.g. SQ-64: S6/S8 hot experts 3.7 MB vs avg 2.67 MB) waste ~25-39% VRAM when 100% uniform-slot vcache is used.
        // Lowering the threshold from 12 GiB to 3 GiB enables tight static VRAM (65%, 0% padding) + compact adaptive vcache slabs (35%, sized to tier-2 max)
        // on 16 GB discrete cards like RX 9070 XT (~6-8 GiB expert VRAM), adding ~25% more VRAM-resident experts and eliminating cold-start misses on rank 0..N.
        const double avg_body_sz = (double)all_al_bytes / (double)N;
        if ((double)max_body_sz > 1.20 * avg_body_sz) dyn_frac = 0.35;
    }
    // L3: When elastic growing KV is active on a 4-32 GB single card, guarantee reclaimable dynamic vcache slabs cover
    // at least the KV growth delta (up to 95% of vram_budget) so kv_grow_to() can smoothly shed slabs without OOM (#6693).
    if (ng == 1 && cpu_mode && !uma_pool && vram_budget > 0 && !getenv("HY4_VCACHE_FRAC")) {
        const double kv_delta_gb = getenv("HY4_KV_GROW_DELTA_GB") ? std::max(0.0, atof(getenv("HY4_KV_GROW_DELTA_GB"))) : 0.0;
        if (kv_delta_gb > 0.05) {
            // Reserve full elastic KV growth + single-layer kv_grow_to double-buffer + allocator headroom in evictable vcache.
            // On tight <= 16 GB cards (e.g. RX 6700 XT 12 GB Q3_K_S at 128K), never lock non-evictable static VRAM experts
            // ahead of 128K elastic KV headroom so kv_grow_to stays cleanly in VRAM (fixes >73K freeze).
            const double need_evict_gb = kv_delta_gb + 1.0;
            const double need_frac = std::min(1.0, (need_evict_gb * 1e9) / (double)vram_budget);
            if (dyn_frac < need_frac) dyn_frac = need_frac;
            if (vram_budget <= (6ull << 30)) dyn_frac = 1.0;
        }
    }
    dyn_frac = uma_dyn_frac(uma_pool, dyn_frac, vram_budget, dedicated_bytes);
    std::vector<int> dyn_slots_gpu(ng, 0);
    std::vector<size_t> dyn_bytes_gpu(ng, 0);
    for (size_t gi = 0; gi < ng; ++gi) {
        size_t s_bud = (size_t)tot_vcap[gi];
        if (cpu_mode && dyn_frac > 0.01 && tot_vcap[gi] >= 2 * max_body_sz && max_body_sz > 0) {
            const size_t want_dyn = (size_t)((double)tot_vcap[gi] * dyn_frac);
            dyn_slots_gpu[gi] = (int)(want_dyn / max_body_sz);
            dyn_bytes_gpu[gi] = (size_t)dyn_slots_gpu[gi] * max_body_sz;
            s_bud = (size_t)tot_vcap[gi] - dyn_bytes_gpu[gi];
        }
        vcap[gi] = s_bud;
    }
    int dyn_slots = dyn_slots_gpu[0];
    size_t dyn_bytes = dyn_bytes_gpu[0];
    // Compute optional --layer-split auto|K1,K2,... layer ownership across GPUs so each layer's experts stay contiguous
    // on one GPU (eliminating per-layer cross-EPYC-root synchronization barriers on non-NVLink / unequal multi-GPU rigs!).
    g.layer_split_counts.clear();
    g.layer_owner.clear();
    if (ng >= 2 && !g.layer_split_spec.empty()) {
        std::vector<int> counts(ng, 0);
        if (g.layer_split_spec == "auto") {
            std::vector<double> wt(ng, 1.0);
            double wsum = 0.0;
            for (size_t gi = 0; gi < ng; ++gi) {
                wt[gi] = std::max(0.25, (double)vcap[gi] / 1073741824.0);
                wsum += wt[gi];
            }
            int assigned = 0;
            for (size_t gi = 0; gi < ng; ++gi) {
                counts[gi] = std::max(1, (int)std::lround(42.0 * wt[gi] / std::max(wsum, 1e-6)));
                assigned += counts[gi];
            }
            while (assigned > 42) {
                size_t best = 0;
                for (size_t gi = 1; gi < ng; ++gi) if (counts[gi] > counts[best]) best = gi;
                if (counts[best] > 1) { --counts[best]; --assigned; } else break;
            }
            while (assigned < 42) {
                size_t best = 0;
                for (size_t gi = 1; gi < ng; ++gi) if (wt[gi] > wt[best]) best = gi;
                ++counts[best]; ++assigned;
            }
        } else {
            size_t pos = 0, gi = 0;
            int sum = 0;
            while (pos < g.layer_split_spec.size() && gi < ng) {
                int v = std::max(0, atoi(g.layer_split_spec.c_str() + pos));
                counts[gi++] = v;
                sum += v;
                size_t q = g.layer_split_spec.find(',', pos);
                if (q == std::string::npos) break;
                pos = q + 1;
            }
            if (gi != ng || sum != 42) {
                fprintf(stderr, "[load] --layer-split %s invalid for %zu GPUs (must sum to 42); ignoring\n", g.layer_split_spec.c_str(), ng);
                counts.clear();
            }
        }
        if (counts.size() == ng) {
            g.layer_split_counts = counts;
            g.layer_owner.assign(42, 0);
            int cur = 0;
            fprintf(stderr, "[load] --layer-split active across %zu GPUs:", ng);
            for (size_t gi = 0; gi < ng; ++gi) {
                const int dev = gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1];
                fprintf(stderr, " GPU%d=%d layers[%d..%d]", dev, counts[gi], cur, cur + counts[gi] - 1);
                for (int k = 0; k < counts[gi] && cur < 42; ++k) g.layer_owner[cur++] = (int)gi;
            }
            fprintf(stderr, "\n");
        }
    }
    uint64_t hb = 0;
    const bool use_layer_owner = (g.layer_owner.size() == 42);
    for (size_t r = 0; r < 512; ++r) {
        bool any_placed = false;
        for (size_t L = 0; L < N / 512; ++L) {
            size_t i = L * 512 + r;
            uint64_t sz = al(dir[i].body_bytes);
            int best_g = -1;
            if (use_layer_owner) {
                const int pref = g.layer_owner[L + 1];
                if (pref >= 0 && (size_t)pref < ng && vcap[pref] > 0 && vb_gpu[pref] + sz <= vcap[pref]) {
                    best_g = pref;
                }
            }
            if (best_g < 0 && !use_layer_owner) {
                double best_frac = -1.0;
                for (size_t gi = 0; gi < ng; ++gi) {
                    if (vcap[gi] > 0 && vb_gpu[gi] + sz <= vcap[gi]) {
                        const double frac = (double)(vcap[gi] - vb_gpu[gi]) / (double)vcap[gi];
                        if (frac > best_frac) { best_frac = frac; best_g = (int)gi; }
                    }
                }
            }
            if (best_g >= 0) {
                owner[i] = best_g;
                tier[i] = (best_g == 0) ? 0 : 4;  // 4 = peer-GPU resident
                off[i] = vb_gpu[best_g];
                vb_gpu[best_g] += sz;
                ++nv_gpu[best_g];
                any_placed = true;
            }
        }
        if (!any_placed && !use_layer_owner) break;
    }
    // Second pass for --layer-split: if any GPU still has free VRAM headroom after filling its owned layers, fill leftover hottest experts
    if (use_layer_owner) {
        for (size_t r = 0; r < 512; ++r) {
            bool any_placed = false;
            for (size_t L = 0; L < N / 512; ++L) {
                size_t i = L * 512 + r;
                if (owner[i] >= 0) continue;
                uint64_t sz = al(dir[i].body_bytes);
                int best_g = -1;
                double best_frac = -1.0;
                for (size_t gi = 0; gi < ng; ++gi) {
                    if (vcap[gi] > 0 && vb_gpu[gi] + sz <= vcap[gi]) {
                        const double frac = (double)(vcap[gi] - vb_gpu[gi]) / (double)vcap[gi];
                        if (frac > best_frac) { best_frac = frac; best_g = (int)gi; }
                    }
                }
                if (best_g >= 0) {
                    owner[i] = best_g;
                    tier[i] = (best_g == 0) ? 0 : 4;
                    off[i] = vb_gpu[best_g];
                    vb_gpu[best_g] += sz;
                    ++nv_gpu[best_g];
                    any_placed = true;
                }
            }
            if (!any_placed) break;
        }
    }
    uint64_t vb = vb_gpu[0];
    // Size adaptive vcache slots to the largest remaining non-VRAM (tier != 0 && tier != 4) expert so static S6/S8 hot experts do not bloat dynamic slot stride!
    size_t vcache_slot_sz = max_body_sz;
    if (cpu_mode && dyn_frac > 0.01) {
        size_t t2_max = 0;
        for (size_t i = 0; i < N; ++i)
            if (tier[i] != 0 && tier[i] != 4) t2_max = std::max<size_t>(t2_max, (size_t)al(dir[i].body_bytes));
        if (t2_max > 0 && t2_max < vcache_slot_sz) vcache_slot_sz = t2_max;
        for (size_t gi = 0; gi < ng; ++gi) {
            if (tot_vcap[gi] > vb_gpu[gi] && vcache_slot_sz > 0) {
                dyn_slots_gpu[gi] = (int)((tot_vcap[gi] - vb_gpu[gi]) / vcache_slot_sz);
                dyn_bytes_gpu[gi] = (size_t)dyn_slots_gpu[gi] * vcache_slot_sz;
            } else {
                dyn_slots_gpu[gi] = 0;
                dyn_bytes_gpu[gi] = 0;
            }
        }
        dyn_slots = dyn_slots_gpu[0];
        dyn_bytes = dyn_bytes_gpu[0];
    }
    uint64_t n_v = nv_gpu[0], n_h = 0, n_cold = 0, cold_bytes = 0;
    for (size_t i = 0; i < N; ++i) {
        if (tier[i] == 1 && cpu_mode) tier[i] = 2;
        if (tier[i] == 1) { off[i] = hb; hb += al(dir[i].body_bytes); ++n_h; }
        else if (tier[i] == 2) ++n_h;
    }
    if (cpu_mode) {
        // RAM budget for the host-resident experts: the cold tail (highest ranks, rank-major order) is not loaded and is read from the file on demand (SSD) instead
        uint64_t host_total = 0;
        for (size_t i = 0; i < N; ++i)
            if (tier[i] == 2) host_total += al(dir[i].body_bytes);
        const double budget_gb = ram_budget_gb;
        const uint64_t budget = host_room_bytes;
        if (host_total > budget) {
            uint64_t used2 = 0;
            bool cold = false;
            for (size_t r = 0; r < 512; ++r)
                for (size_t L = 0; L < N / 512; ++L) {
                    const size_t i = L * 512 + r;
                    if (tier[i] != 2) continue;
                    const uint64_t sz = al(dir[i].body_bytes);
                    if (!cold && used2 + sz > budget) cold = true;
                    if (cold) { tier[i] = 3; ++n_cold; cold_bytes += sz; --n_h; }
                    else used2 += sz;
                }
            fprintf(stderr, "[load] RAM budget %.1f GB for the host experts (%.1f GB wanted): %llu experts (%.2f GB, the coldest ranks) stay on the SSD\n", budget_gb, host_total / 1e9, (unsigned long long)n_cold,
                    cold_bytes / 1e9);
        }
    }
    HCK(hipSetDevice(g.primary_gpu));
    {
        const hipError_t se = hipMalloc((void**)&g.d_sec4, vb ? vb : 4096);
        if (se != hipSuccess && uma_pool && vb > (4ull << 30)) {
            // #6648: the whole static arena is one allocation (the kernels address `sec4 + body_off`); on a unified-memory chip it can still fail when the
            // pool is fragmented or the driver's limit is below what was asked. Plan again with a tenth less instead of ending the load.
            (void)hipGetLastError();
            fprintf(stderr, "[load] unified memory: the %.2f GB expert arena could not be allocated; planning again with %.2f GB\n", vb / 1e9, 0.9 * vb / 1e9);
            return load_experts_tiered(g, path, (size_t)(0.9 * (double)vb), cpu_mode, err);
        }
        HCK(se);
    }
    g.vcache_slabs.clear();
    g.vcache_slot_bytes = vcache_slot_sz;
    {
        size_t vf_s = 0, vt_s = 0;
        gpu_mem_avail(vf_s, vt_s);
        // Finer 64 MiB slabs on <= 13.5 GiB cards so KV growth / Vision reclaims only 64 MiB at a time and zero VRAM is lost to slab rounding!
        const size_t slab_bytes = (vt_s <= (size_t)(13.5 * 1073741824.0)) ? (64ull << 20) : (384ull << 20);
        g.vcache_slots_per_slab = vcache_slot_sz > 0 ? std::max(1, (int)(slab_bytes / vcache_slot_sz)) : 1;
    }
    int actual_dyn = 0;
    const double keep_res_gb = getenv("HY4_RESERVE_GB") ? std::max(0.0, atof(getenv("HY4_RESERVE_GB"))) : 0.0;
    const size_t keep_res_bytes = (keep_res_gb > 0.0 && !gpu_is_uma()) ? (size_t)(keep_res_gb * 1073741824.0) : 0u;
    while (actual_dyn < dyn_slots) {
        const int take = std::min(g.vcache_slots_per_slab, dyn_slots - actual_dyn);
        const size_t slab_b = (size_t)take * vcache_slot_sz;
        if (keep_res_bytes > 0) {
            size_t cur_fr = 0, cur_tot = 0;
            gpu_mem_avail(cur_fr, cur_tot);
            if (cur_fr <= slab_b + keep_res_bytes) {
                break;  // Never eat into reserved KV + workspace + VRAM safety headroom (#6693)
            }
        }
        uint8_t* slab = nullptr;
        if (hipMalloc((void**)&slab, slab_b) != hipSuccess) { (void)hipGetLastError(); break; }
        g.vcache_slabs.push_back(slab);
        actual_dyn += take;
    }
    dyn_slots = actual_dyn;
    dyn_bytes = (size_t)dyn_slots * vcache_slot_sz;
    g.vcache_nslots = dyn_slots;
    const uint64_t total_vram_arena = vb + dyn_bytes;
    g.peers.clear();
    g.peers.resize(g.peer_devs.size());
    for (size_t p = 0; p < g.peer_devs.size(); ++p) {
        g.peers[p].dev = g.peer_devs[p];
        g.peers[p].can_p2p = peer_p2p[p];
        g.peers[p].vram_bytes = vb_gpu[1 + p];
        g.peers[p].n_experts = nv_gpu[1 + p];
        g.peers[p].experts.assign(41 * 512, ExpertRef{0, 0, 0, 0, 4});
        HCK(hipSetDevice(g.peer_devs[p]));
        HCK(hipMalloc((void**)&g.peers[p].d_sec4, vb_gpu[1 + p] ? vb_gpu[1 + p] : 4096));
        // L4: allocate per-card dynamic vcache slabs on peer GPU p (respecting peer reserve!)
        g.peers[p].vcache_slabs.clear();
        g.peers[p].vcache_slot_bytes = vcache_slot_sz;
        const int want_pdyn = dyn_slots_gpu[1 + p];
        if (want_pdyn > 0 && vcache_slot_sz > 0) {
            size_t pf_s = 0, pt_s = 0;
            HCK(hipMemGetInfo(&pf_s, &pt_s));
            const size_t pslab_b = (pt_s <= (size_t)(13.5 * 1073741824.0)) ? (64ull << 20) : (384ull << 20);
            g.peers[p].vcache_slots_per_slab = std::max(1, (int)(pslab_b / vcache_slot_sz));
            int p_act = 0;
            while (p_act < want_pdyn) {
                const int take = std::min(g.peers[p].vcache_slots_per_slab, want_pdyn - p_act);
                const size_t sb = (size_t)take * vcache_slot_sz;
                size_t cur_fr = 0, cur_tot = 0;
                if (gpu_mem_info(&cur_fr, &cur_tot) == hipSuccess && cur_fr <= sb + preserve) break;
                uint8_t* sl = nullptr;
                if (hipMalloc((void**)&sl, sb) != hipSuccess) { (void)hipGetLastError(); break; }
                g.peers[p].vcache_slabs.push_back(sl);
                p_act += take;
            }
            g.peers[p].vcache_nslots = p_act;
            g.peers[p].vram_bytes += (uint64_t)p_act * vcache_slot_sz;
        }
    }
    HCK(hipSetDevice(g.primary_gpu));
    uint8_t* hbase = nullptr;
    uint8_t* hdev = nullptr;
    if (hb) {
        double t0 = now_s();
        if (hipHostMalloc((void**)&hbase, hb, hipHostMallocMapped) != hipSuccess) {
            (void)hipGetLastError();
            fprintf(stderr, "[load] pinned host arena %.2f GB failed (WDDM/commit limit); retrying with CPU-expert mode\n", hb / 1e9);
            if (g.d_sec4) { (void)hipFree(g.d_sec4); g.d_sec4 = nullptr; }
            for (auto* sl : g.vcache_slabs) if (sl) (void)hipFree(sl);
            g.vcache_slabs.clear();
            g.vcache_nslots = 0;
            for (auto& pr : g.peers) if (pr.d_sec4) { (void)hipSetDevice(pr.dev); (void)hipFree(pr.d_sec4); pr.d_sec4 = nullptr; }
            g.peers.clear();
            HCK(hipSetDevice(g.primary_gpu));
            return load_experts_tiered(g, path, vram_budget, true, err);
        }
        HCK(hipHostGetDevicePointer((void**)&hdev, hbase, 0));
        fprintf(stderr, "[load] pinned host arena %.2f GB in %.1f s\n", hb / 1e9, now_s() - t0);
    }
    g.h_arena = hbase;
    g.vram_expert_bytes = total_vram_arena;
    g.host_expert_bytes = hb;
    g.n_vram_experts = n_v;
    g.n_host_experts = n_h;
    g.expert_tier = tier;
    const int NT = 8;
    std::atomic<size_t> next{0};
    std::atomic<int> failed{0};
    double t0 = now_s();
    std::vector<std::thread> th;
    for (int t = 0; t < NT; ++t)
        th.emplace_back([&]() {
            AlignedFile f;
            if (!f.open(path, false)) { failed = 1; return; }
            f.set_drop_cache(true);
            void* stg = nullptr;
            HCK(hipSetDevice(g.primary_gpu));
            HCK(hipHostMalloc(&stg, 8u << 20, hipHostMallocDefault));
            std::vector<hipStream_t> sts(ng, nullptr);
            for (size_t gi = 0; gi < ng; ++gi) {
                HCK(hipSetDevice(gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1]));
                HCK(hipStreamCreate(&sts[gi]));
            }
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= N) break;
                const uint64_t fo = h.sections[4].file_offset + dir[i].body_offset;
                const size_t n = dir[i].body_bytes;
                if (tier[i] == 2 || tier[i] == 3) continue;  // loaded / read on demand by hy4_cpu_experts
                if (tier[i] == 1) {
                    if (f.read_at(fo, hbase + off[i], n) < n) { failed = 1; break; }
                } else {
                    const int gi = owner[i];
                    if (n > (8u << 20) || f.read_at(fo, stg, n) < n) { failed = 1; break; }
                    const int dev = gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1];
                    uint8_t* dst = (gi == 0 ? g.d_sec4 : g.peers[gi - 1].d_sec4) + off[i];
                    HCK(hipSetDevice(dev));
                    HCK(hipMemcpyAsync(dst, stg, n, hipMemcpyHostToDevice, sts[gi]));
                    HCK(hipStreamSynchronize(sts[gi]));
                }
            }
            for (size_t gi = 0; gi < ng; ++gi) {
                HCK(hipSetDevice(gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1]));
                HCK(hipStreamDestroy(sts[gi]));
            }
            HCK(hipSetDevice(g.primary_gpu));
            HCK(hipHostFree(stg));
        });
    for (auto& t : th) t.join();
    HCK(hipSetDevice(g.primary_gpu));
    if (failed) { err = "expert read failed"; return false; }
    if (cpu_mode && (n_h > 0 || n_cold > 0)) g.cpu_mask.assign(N / 512, std::vector<bool>(512, false));
    if (n_cold) g.cold_mask.assign(N / 512, std::vector<bool>(512, false));
    for (size_t i = 0; i < N; ++i) {
        const auto& e = dir[i];
        const size_t idx = (i / 512) * 512 + e.expert_id;
        ExpertRef& er = g.experts[idx];
        er.tier = tier[i];
        if (tier[i] == 2) { g.cpu_mask[i / 512][e.expert_id] = true; continue; }
        if (tier[i] == 3) { g.cold_mask[i / 512][e.expert_id] = true; continue; }
        if (tier[i] == 4) {
            const int p = owner[i] - 1;
            ExpertRef& pr = g.peers[p].experts[idx];
            pr.body_off = off[i];
            pr.dn_off = er.dn_off;
            pr.gu_code = er.gu_code;
            pr.dn_code = er.dn_code;
            pr.up_code = er.up_code;
            pr.tier = 0;
            er.body_off = 0;
            continue;
        }
        uint8_t* dst = tier[i] == 0 ? g.d_sec4 + off[i] : hdev + off[i];
        er.body_off = (uint64_t)(uintptr_t)dst - (uint64_t)(uintptr_t)g.d_sec4;
    }
    g.t_load_experts = now_s() - t0;
    if (g.peers.empty()) {
        const double ram_gb_shown = cpu_mode ? (double)(g.sec4_bytes > vb + cold_bytes ? g.sec4_bytes - vb - cold_bytes : 0) / 1e9 : hb / 1e9;
        fprintf(stderr, "[load] experts 4-tier: %llu static VRAM (%.2f GB) + %d adaptive VRAM slots (%.2f GB) = %.2f GB VRAM, %llu in %s (%.2f GB), %llu on SSD (%.2f GB), %.1f s\n",
                (unsigned long long)n_v, vb / 1e9, dyn_slots, dyn_bytes / 1e9, total_vram_arena / 1e9, (unsigned long long)n_h,
                cpu_mode ? "RAM (CPU)" : "pinned host (GPU)", ram_gb_shown, (unsigned long long)n_cold, cold_bytes / 1e9, g.t_load_experts);
    } else {
        uint64_t tot_vram_b = total_vram_arena, tot_vram_n = n_v + (uint64_t)dyn_slots;
        for (const auto& pr : g.peers) { tot_vram_b += pr.vram_bytes; tot_vram_n += pr.n_experts + (uint64_t)pr.vcache_nslots; }
        const double ram_gb_shown = (double)(g.sec4_bytes > tot_vram_b + cold_bytes ? g.sec4_bytes - tot_vram_b - cold_bytes : 0) / 1e9;
        fprintf(stderr, "[load] multi-GPU experts (%zu GPUs): total %llu in VRAM (%.2f GB: GPU%d=%llu+%ddyn/%.2fGB",
                ng, (unsigned long long)tot_vram_n, tot_vram_b / 1e9, g.primary_gpu, (unsigned long long)n_v, dyn_slots, total_vram_arena / 1e9);
        for (const auto& pr : g.peers) fprintf(stderr, ", GPU%d=%llu+%ddyn/%.2fGB", pr.dev, (unsigned long long)pr.n_experts, pr.vcache_nslots, pr.vram_bytes / 1e9);
        fprintf(stderr, "), %llu in RAM (%.2f GB), %llu on SSD (%.2f GB), %.1f s\n", (unsigned long long)n_h, ram_gb_shown, (unsigned long long)n_cold, cold_bytes / 1e9, g.t_load_experts);
    }
    return true;
}

// ---- GGUF-native model loader (2-shard AngelSlim Hy4.1-Flash: Q4_K_M, IQ2_AH, IQ2_CH, Q3_K, BF16) ----
inline bool load_experts_tiered_gguf(GpuModel& g, const std::string& path, size_t vram_budget, bool cpu_mode, std::string& err) {
    const auto& locs = g.gguf_expert_locs;
    const size_t N = locs.size();
    auto al = [](uint64_t x) { return (x + 4095ull) & ~4095ull; };
    auto ebytes = [&](size_t i) -> uint32_t { return locs[i].gate_bytes + locs[i].up_bytes + locs[i].down_bytes; };

    std::vector<uint8_t> tier(N, 1);
    std::vector<int> owner(N, -1);
    std::vector<uint64_t> off(N, 0);
    uint64_t masked_skip_bytes = 0;
    uint64_t masked_skip_cnt = 0;
    if (g.expert_mask.active()) {
        for (size_t i = 0; i < N; ++i) {
            if (g.expert_mask.is_masked((int)(i / 512), (int)(i % 512))) {
                tier[i] = 5;  // masked: skipped from VRAM, vcache, RAM, and SSD
                masked_skip_bytes += al(ebytes(i));
                ++masked_skip_cnt;
            }
        }
    }
    const size_t ng = 1 + g.peer_devs.size();
    std::vector<uint64_t> vcap(ng, 0), vb_gpu(ng, 0), nv_gpu(ng, 0);

    bool cgroup_limited = false;
    const double lim_gb = ram_limit_gb(&cgroup_limited), avail_gb = ram_avail_gb();
    double ram_budget_gb = 0.0;
    {
        if (const char* rb = getenv("HY4_RAM_BUDGET_GB") ? getenv("HY4_RAM_BUDGET_GB") : getenv("STRATA_HY4_RAM_GB")) {
            ram_budget_gb = std::max(0.0, atof(rb));
        } else {
            const double need = getenv("HY4_HOST_NEED_GB") ? atof(getenv("HY4_HOST_NEED_GB")) : 0.0;
            const double def_eng_mib = (lim_gb <= 20.0) ? 128.0 : (lim_gb <= 40.0 ? 256.0 : (lim_gb <= 72.0 ? 512.0 : 850.0));
            const double engram_gb = getenv("HY4_ENGRAM_CACHE_MIB") ? std::max(0.0, atof(getenv("HY4_ENGRAM_CACHE_MIB")) / 1024.0) : (def_eng_mib / 1024.0);
            const double vis_extra = g.has_vision ? 1.25 : 0.0;
#ifdef _WIN32
            const double os_tot_res = std::max(4.5, 0.10 * lim_gb);
            const double os_avail_res = std::max(3.0, 0.06 * lim_gb);
            const double by_total = lim_gb - os_tot_res - need - engram_gb - 0.85 - vis_extra;
            const double by_avail = avail_gb - os_avail_res - need - engram_gb - 0.65 - vis_extra;
#else
            const double os_tot_res = std::max(5.5, 0.11 * lim_gb);
            const double os_avail_res = std::max(4.5, 0.08 * lim_gb);
            const double by_total = lim_gb - os_tot_res - need - engram_gb - 1.15 - vis_extra;
            const double by_avail = avail_gb - os_avail_res - need - engram_gb - 0.85 - vis_extra;
#endif
            ram_budget_gb = std::max(0.0, (avail_gb > 0.5) ? std::min(by_total, by_avail) : by_total);
        }
        if (g.ram_experts_gb_cap >= 0.0) ram_budget_gb = std::min(ram_budget_gb, g.ram_experts_gb_cap);
    }
    const uint64_t ram_budget_bytes = strata::platform::cgroup_mem::gib_to_bytes(ram_budget_gb);
    uint64_t all_al_bytes = 0;
    size_t max_body_sz = 0;
    for (size_t i = 0; i < N; ++i) {
        if (tier[i] == 5) continue;
        const uint64_t sz = al(ebytes(i));
        all_al_bytes += sz;
        max_body_sz = std::max<size_t>(max_body_sz, (size_t)sz);
    }

    const bool uma_pool = ng == 1 && gpu_is_uma();
    const uint64_t dedicated_bytes = uma_pool ? uma_dedicated_bytes(g.primary_gpu) : 0;
    if (uma_pool) {
        const uint64_t capped = uma_vram_budget(true, vram_budget, ram_budget_bytes, dedicated_bytes);
        if (capped < vram_budget)
            fprintf(stderr, "[load] unified memory (GGUF): GPU arena %.1f GB -> %.1f GB (%.1f GB dedicated + safe RAM %.1f GB)\n",
                    vram_budget / 1e9, capped / 1e9, dedicated_bytes / 1e9, ram_budget_bytes / 1e9);
        vram_budget = (size_t)capped;
    }
    const uint64_t host_room_bytes = uma_host_room(uma_pool, ram_budget_bytes, vram_budget, dedicated_bytes, all_al_bytes);
    const uint64_t est_host_need = all_al_bytes > vram_budget ? (all_al_bytes - vram_budget) : 0;
    if (!cpu_mode && est_host_need > host_room_bytes) {
        cpu_mode = true;
        fprintf(stderr, "[load] GGUF host experts %.1f GB exceed safe RAM budget %.1f GB; auto-enabling 4-tier CPU + SSD streaming\n",
                est_host_need / 1e9, ram_budget_gb);
    }

    std::vector<uint64_t> tot_vcap(ng, 0);
    tot_vcap[0] = vram_budget;
    std::vector<bool> peer_p2p(g.peer_devs.size(), false);
    size_t preserve = (size_t)1024 << 20;
#if HY4_CUDA || HY4_HIP_PEERS
    const bool force_no_p2p = getenv("HY4_PEER_NO_P2P") && atoi(getenv("HY4_PEER_NO_P2P")) != 0;
    const size_t chunk_ws = (size_t)std::max(g.planned_chunk, 1024) * 16ull * 1536ull * 6ull +
                            (size_t)std::max(g.planned_chunk, 1024) * 1536ull * 10ull + (512ull << 20);
    const char* reserve_mb = getenv("HY4_PEER_RESERVE_MB");
    preserve = (reserve_mb && atoi(reserve_mb) > 0) ? ((size_t)atoi(reserve_mb) << 20) : std::max<size_t>((size_t)1024 << 20, chunk_ws);
    for (size_t p = 0; p < g.peer_devs.size(); ++p) {
        const int pd = g.peer_devs[p];
        HCK(hipSetDevice(pd));
        size_t pfr = 0, ptot = 0;
        HCK(gpu_mem_info(&pfr, &ptot));
        tot_vcap[1 + p] = pfr > preserve ? (uint64_t)(pfr - preserve) : 0;
        int can01 = 0, can10 = 0;
        if (!force_no_p2p &&
            hipDeviceCanAccessPeer(&can01, g.primary_gpu, pd) == hipSuccess && can01 &&
            hipDeviceCanAccessPeer(&can10, pd, g.primary_gpu) == hipSuccess && can10 &&
            p2p_topology_safe(g.primary_gpu, pd)) {
            HCK(hipSetDevice(g.primary_gpu));
            hipError_t e0 = hipDeviceEnablePeerAccess(pd, 0);
            if (e0 != hipSuccess) (void)hipGetLastError();
            HCK(hipSetDevice(pd));
            hipError_t e1 = hipDeviceEnablePeerAccess(g.primary_gpu, 0);
            if (e1 != hipSuccess) (void)hipGetLastError();
            const bool ok0 = (e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled);
            const bool ok1 = (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled);
            peer_p2p[p] = ok0 && ok1 && p2p_probe_pair(g.primary_gpu, pd);
        }
    }
    HCK(hipSetDevice(g.primary_gpu));
#endif
    if (g.vram_experts_gb_cap >= 0.0) {
        const uint64_t total_cap_b = (uint64_t)(g.vram_experts_gb_cap * 1073741824.0);
        uint64_t sum_vcap = 0;
        for (size_t gi = 0; gi < ng; ++gi) sum_vcap += tot_vcap[gi];
        if (sum_vcap > total_cap_b && sum_vcap > 0) {
            const double scale = (double)total_cap_b / (double)sum_vcap;
            for (size_t gi = 0; gi < ng; ++gi) tot_vcap[gi] = (uint64_t)((double)tot_vcap[gi] * scale);
        }
        vram_budget = (size_t)tot_vcap[0];
    }
    uint64_t sum_vram_budget = 0;
    for (size_t gi = 0; gi < ng; ++gi) sum_vram_budget += tot_vcap[gi];

    // L4: Enable per-card adaptive VRAM expert cache on BOTH single-GPU AND multi-GPU for GGUF models too!
    // Note: Unlike hotness-ranked .strata packs, GGUF files store experts in unsorted e=0..511 order;
    // silicon A/B on R9700 proved locking 65% static VRAM (dyn_frac=0.35) regressed unsorted GGUF TG by -22%
    // by shrinking adaptive vcache from ~5,200 to ~1,969 slots, so partial-VRAM single-GPU GGUF keeps dyn_frac=1.0
    // (100% adaptive vcache) unless SSD overflow requires pinning cold experts or the whole model fits in VRAM.
    double dyn_frac = 1.0;
    g.gguf_slot_guard_active = false;
    if (getenv("HY4_VCACHE_FRAC")) {
        dyn_frac = std::max(0.0, std::min(1.0, atof(getenv("HY4_VCACHE_FRAC"))));
    } else if (ng >= 2) {
        if (!cpu_mode || all_al_bytes <= sum_vram_budget) {
            dyn_frac = 0.0;
        } else if (all_al_bytes > ram_budget_bytes && sum_vram_budget > 0) {
            const uint64_t overflow = all_al_bytes - ram_budget_bytes;
            const double static_share = std::min(0.75, (double)overflow / (double)sum_vram_budget);
            dyn_frac = std::max(0.25, 1.0 - static_share);
        } else {
            dyn_frac = 0.50;
        }
    } else if (!cpu_mode || all_al_bytes <= vram_budget) {
        dyn_frac = 0.0;
    } else if (cpu_mode && all_al_bytes > ram_budget_bytes && vram_budget > 0) {
        const uint64_t overflow = all_al_bytes - ram_budget_bytes;
        const double static_share = std::min(0.75, (double)overflow / (double)vram_budget);
        dyn_frac = std::max(0.25, 1.0 - static_share);
    }
    if (ng == 1 && cpu_mode && !uma_pool && vram_budget > 0 && !getenv("HY4_VCACHE_FRAC")) {
        const double kv_delta_gb = getenv("HY4_KV_GROW_DELTA_GB") ? std::max(0.0, atof(getenv("HY4_KV_GROW_DELTA_GB"))) : 0.0;
        if (kv_delta_gb > 0.05) {
            // Reserve full elastic KV growth + single-layer kv_grow_to double-buffer + allocator headroom in evictable vcache.
            // On tight <= 16 GB cards (e.g. RX 6700 XT 12 GB Q3_K_S at 128K), never lock non-evictable static VRAM experts
            // ahead of 128K elastic KV headroom so kv_grow_to stays cleanly in VRAM (fixes >73K freeze).
            const double need_evict_gb = kv_delta_gb + 1.0;
            const double need_frac = std::min(1.0, (need_evict_gb * 1e9) / (double)vram_budget);
            if (dyn_frac < need_frac) dyn_frac = need_frac;
            if (vram_budget <= (6ull << 30)) dyn_frac = 1.0;
        }
    }
    dyn_frac = uma_dyn_frac(uma_pool, dyn_frac, vram_budget, dedicated_bytes);
    std::vector<int> dyn_slots_gpu(ng, 0);
    std::vector<size_t> dyn_bytes_gpu(ng, 0);
    for (size_t gi = 0; gi < ng; ++gi) {
        size_t s_bud = (size_t)tot_vcap[gi];
        if (cpu_mode && dyn_frac > 0.01 && tot_vcap[gi] >= 2 * max_body_sz && max_body_sz > 0) {
            const size_t want_dyn = (size_t)((double)tot_vcap[gi] * dyn_frac);
            dyn_slots_gpu[gi] = (int)(want_dyn / max_body_sz);
            dyn_bytes_gpu[gi] = (size_t)dyn_slots_gpu[gi] * max_body_sz;
            s_bud = (size_t)tot_vcap[gi] - dyn_bytes_gpu[gi];
        }
        vcap[gi] = s_bud;
    }
    int dyn_slots = dyn_slots_gpu[0];
    size_t dyn_bytes = dyn_bytes_gpu[0];

    uint64_t hb = 0;
    const size_t n_moe = N / 512;
    // A13: Build per-layer hot-to-cold expert ordering from STRP profile (or router weight/bias prior) instead of raw e=0..511!
    std::vector<std::vector<int>> rank_order(n_moe, std::vector<int>(512));
    for (size_t L = 0; L < n_moe; ++L) {
        for (int e = 0; e < 512; ++e) rank_order[L][(size_t)e] = e;
        if (g.expert_rank.size() == N) {
            std::stable_sort(rank_order[L].begin(), rank_order[L].end(), [&](int a, int b) {
                const int ra = g.expert_rank[L * 512 + (size_t)a];
                const int rb = g.expert_rank[L * 512 + (size_t)b];
                return ra != rb ? (ra < rb) : (a < b);
            });
        }
    }
    for (size_t r = 0; r < 512; ++r) {
        bool any_placed = false;
        for (size_t L = 0; L < n_moe; ++L) {
            const size_t e = (size_t)rank_order[L][r];
            const size_t i = L * 512 + e;
            if (tier[i] == 5) continue;
            const uint64_t sz = al(ebytes(i));
            int best_g = -1;
            double best_frac = -1.0;
            for (size_t gi = 0; gi < ng; ++gi) {
                if (vcap[gi] > 0 && vb_gpu[gi] + sz <= vcap[gi]) {
                    const double frac = (double)(vcap[gi] - vb_gpu[gi]) / (double)vcap[gi];
                    if (frac > best_frac) { best_frac = frac; best_g = (int)gi; }
                }
            }
            if (best_g >= 0) {
                owner[i] = best_g;
                tier[i] = (best_g == 0) ? 0 : 4;
                off[i] = vb_gpu[best_g];
                vb_gpu[best_g] += sz;
                ++nv_gpu[best_g];
                any_placed = true;
            }
        }
        if (!any_placed) break;
    }

    uint64_t vb = vb_gpu[0];
    // Size adaptive vcache slots to the largest remaining non-VRAM expert so static large experts do not bloat dynamic slot stride.
    size_t vcache_slot_sz = max_body_sz;
    if (cpu_mode && dyn_frac > 0.01 && vcache_slot_sz > 0) {
        size_t t2_max = 0;
        for (size_t i = 0; i < N; ++i)
            if (tier[i] != 0 && tier[i] != 4 && tier[i] != 5) t2_max = std::max<size_t>(t2_max, (size_t)al(ebytes(i)));
        if (t2_max > 0 && t2_max < vcache_slot_sz) vcache_slot_sz = t2_max;
        for (size_t gi = 0; gi < ng; ++gi) {
            if (tot_vcap[gi] > vb_gpu[gi]) {
                dyn_slots_gpu[gi] = (int)((tot_vcap[gi] - vb_gpu[gi]) / vcache_slot_sz);
                dyn_bytes_gpu[gi] = (size_t)dyn_slots_gpu[gi] * vcache_slot_sz;
            } else {
                dyn_slots_gpu[gi] = 0;
                dyn_bytes_gpu[gi] = 0;
            }
        }
        dyn_slots = dyn_slots_gpu[0];
        dyn_bytes = dyn_bytes_gpu[0];
    }
    uint64_t n_v = nv_gpu[0], n_h = 0, n_cold = 0, cold_bytes = 0;
    for (size_t i = 0; i < N; ++i) {
        if (tier[i] == 1 && cpu_mode) tier[i] = 2;
        if (tier[i] == 1) { off[i] = hb; hb += al(ebytes(i)); ++n_h; }
        else if (tier[i] == 2) ++n_h;
    }
    if (cpu_mode) {
        uint64_t host_total = 0;
        for (size_t i = 0; i < N; ++i) if (tier[i] == 2) host_total += al(ebytes(i));
        if (host_total > host_room_bytes) {
            uint64_t used2 = 0;
            bool cold = false;
            // A13: Place hottest-ranked experts in RAM (tier 2) and spill coldest-ranked tail to SSD (tier 3)!
            for (size_t r = 0; r < 512; ++r)
                for (size_t L = 0; L < n_moe; ++L) {
                    const size_t e = (size_t)rank_order[L][r];
                    const size_t i = L * 512 + e;
                    if (tier[i] != 2) continue;
                    const uint64_t sz = al(ebytes(i));
                    if (!cold && used2 + sz > host_room_bytes) cold = true;
                    if (cold) { tier[i] = 3; ++n_cold; cold_bytes += sz; --n_h; }
                    else used2 += sz;
                }
            fprintf(stderr, "[load] GGUF RAM budget %.1f GB (%.1f GB wanted, %s-ranked): %llu experts (%.2f GB) stay on SSD\n",
                    ram_budget_gb, host_total / 1e9,
                    g.expert_profile_loaded ? "strp-profile" : (g.expert_rank_by_profile ? "router-prior" : "index"),
                    (unsigned long long)n_cold, cold_bytes / 1e9);
        }
    }

    const double keep_res_gb = getenv("HY4_RESERVE_GB") ? std::max(0.0, atof(getenv("HY4_RESERVE_GB"))) : 0.0;
    HCK(hipSetDevice(g.primary_gpu));
    {
        const hipError_t se = hipMalloc((void**)&g.d_sec4, vb ? vb : 4096);
        if (se != hipSuccess && uma_pool && vb > (4ull << 30)) {
            (void)hipGetLastError();
            return load_experts_tiered_gguf(g, path, (size_t)(0.9 * (double)vb), cpu_mode, err);
        }
        HCK(se);
#ifdef _WIN32
        // On Windows WDDM UMA (e.g. 96 GiB BIOS carveout + small pagefile), hipMalloc(vb) can succeed
        // while draining OS commit charge to ~0 GiB, starving staging buffers, DFly2.1, KV, and CPU RAM.
        if (uma_pool && vb > (8ull << 30)) {
            MEMORYSTATUSEX ms_v{};
            ms_v.dwLength = sizeof(ms_v);
            const uint64_t need_post_vb = (uint64_t)(std::max(8.0, keep_res_gb + 4.0) * 1073741824.0);
            if (GlobalMemoryStatusEx(&ms_v) && ms_v.ullAvailPageFile < need_post_vb) {
                (void)hipFree(g.d_sec4);
                g.d_sec4 = nullptr;
                const uint64_t deficit = need_post_vb - ms_v.ullAvailPageFile;
                const size_t next_budget = (vb > deficit + (2ull << 30)) ? (size_t)(vb - deficit - (1ull << 30)) : (size_t)(0.8 * (double)vb);
                return load_experts_tiered_gguf(g, path, next_budget, cpu_mode, err);
            }
        }
#endif
    }
    g.vcache_slabs.clear();
    g.vcache_slot_bytes = vcache_slot_sz;
    {
        size_t vf_s = 0, vt_s = 0;
        gpu_mem_avail(vf_s, vt_s);
        const size_t slab_bytes = (vt_s <= (size_t)(13.5 * 1073741824.0)) ? (64ull << 20) : (384ull << 20);
        g.vcache_slots_per_slab = vcache_slot_sz > 0 ? std::max(1, (int)(slab_bytes / vcache_slot_sz)) : 1;
    }
    int actual_dyn = 0;
    const size_t keep_res_bytes = (keep_res_gb > 0.0 && !gpu_is_uma()) ? (size_t)(keep_res_gb * 1073741824.0) : 0u;
    bool vcache_hit_oom = false;
    while (actual_dyn < dyn_slots) {
        const int take = std::min(g.vcache_slots_per_slab, dyn_slots - actual_dyn);
        const size_t slab_b = (size_t)take * vcache_slot_sz;
        if (keep_res_bytes > 0) {
            size_t cur_fr = 0, cur_tot = 0;
            gpu_mem_avail(cur_fr, cur_tot);
            if (cur_fr <= slab_b + keep_res_bytes) break;
        }
        uint8_t* slab = nullptr;
        if (hipMalloc((void**)&slab, slab_b) != hipSuccess) {
            (void)hipGetLastError();
            vcache_hit_oom = true;
            break;
        }
        g.vcache_slabs.push_back(slab);
        actual_dyn += take;
    }
#ifdef _WIN32
    // On Windows WDDM (especially UMA APUs with a large BIOS carveout + small pagefile), hipMalloc reserves
    // OS commit charge. If vcache hit the commit/VRAM wall or left < 6 GiB of commit headroom, hand back trailing
    // slabs so KV cache, workspace, DFly2.1, and CPU-tier VirtualAlloc never exhaust Windows commit limit.
    if (gpu_is_uma() && !g.vcache_slabs.empty()) {
        const uint64_t min_commit = (uint64_t)(std::max(6.0, keep_res_gb + 2.5) * 1073741824.0);
        size_t reclaimed = 0;
        while (!g.vcache_slabs.empty()) {
            MEMORYSTATUSEX ms_r{};
            ms_r.dwLength = sizeof(ms_r);
            if (!vcache_hit_oom && GlobalMemoryStatusEx(&ms_r) && ms_r.ullAvailPageFile >= min_commit) break;
            if (vcache_hit_oom && reclaimed >= min_commit && GlobalMemoryStatusEx(&ms_r) && ms_r.ullAvailPageFile >= min_commit) break;
            const int rem_in_last = ((actual_dyn - 1) % g.vcache_slots_per_slab) + 1;
            const size_t sb = (size_t)rem_in_last * vcache_slot_sz;
            (void)hipFree(g.vcache_slabs.back());
            g.vcache_slabs.pop_back();
            actual_dyn -= rem_in_last;
            reclaimed += sb;
        }
        if (reclaimed > 0) {
            fprintf(stderr, "[load] GGUF Windows UMA commit guard: reclaimed %.2f GiB of vcache slabs for KV/DFly/RAM headroom (%d slots kept)\n",
                    reclaimed / 1073741824.0, actual_dyn);
        }
    }
#else
    (void)vcache_hit_oom;
#endif
    dyn_slots = actual_dyn;
    dyn_bytes = (size_t)dyn_slots * vcache_slot_sz;
    g.vcache_nslots = dyn_slots;
    const uint64_t total_vram_arena = vb + dyn_bytes;
#ifdef _WIN32
    // Verify remaining Windows commit charge before committing tier-2 CPU RAM experts; demote excess to tier-3 SSD ColdStore.
    if (cpu_mode && n_h > 0) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            const uint64_t commit_margin = (uint64_t)(std::max(5.0, keep_res_gb + 1.5) * 1073741824.0);
            const uint64_t safe_commit = (ms.ullAvailPageFile > commit_margin) ? (ms.ullAvailPageFile - commit_margin) : 0ull;
            uint64_t cur_ram_b = 0;
            for (size_t i = 0; i < N; ++i) if (tier[i] == 2) cur_ram_b += al(ebytes(i));
            if (cur_ram_b > safe_commit) {
                uint64_t used2 = 0;
                uint64_t demoted = 0;
                // A13: Demote coldest-ranked experts to SSD first under Windows commit guard!
                for (size_t r = 0; r < 512; ++r) {
                    for (size_t L = 0; L < n_moe; ++L) {
                        const size_t e = (size_t)rank_order[L][r];
                        const size_t i = L * 512 + e;
                        if (tier[i] != 2) continue;
                        const uint64_t sz = al(ebytes(i));
                        if (used2 + sz <= safe_commit) {
                            used2 += sz;
                        } else {
                            tier[i] = 3;
                            ++n_cold;
                            cold_bytes += sz;
                            --n_h;
                            ++demoted;
                        }
                    }
                }
                if (demoted > 0) {
                    fprintf(stderr, "[load] GGUF Windows commit guard: avail commit %.1f GiB -> capped RAM experts to %.2f GB (%llu in RAM, %llu on SSD)\n",
                            ms.ullAvailPageFile / 1073741824.0, used2 / 1e9, (unsigned long long)n_h, (unsigned long long)n_cold);
                }
            }
        }
    }
#endif

    g.peers.clear();
    g.peers.resize(g.peer_devs.size());
    for (size_t p = 0; p < g.peer_devs.size(); ++p) {
        g.peers[p].dev = g.peer_devs[p];
        g.peers[p].can_p2p = peer_p2p[p];
        g.peers[p].vram_bytes = vb_gpu[1 + p];
        g.peers[p].n_experts = nv_gpu[1 + p];
        g.peers[p].experts.assign(N, ExpertRef{0, 0, 0, 0, 4});
        HCK(hipSetDevice(g.peer_devs[p]));
        HCK(hipMalloc((void**)&g.peers[p].d_sec4, vb_gpu[1 + p] ? vb_gpu[1 + p] : 4096));
        g.peers[p].vcache_slabs.clear();
        g.peers[p].vcache_slot_bytes = vcache_slot_sz;
        const int want_pdyn = dyn_slots_gpu[1 + p];
        if (want_pdyn > 0 && vcache_slot_sz > 0) {
            size_t pf_s = 0, pt_s = 0;
            HCK(hipMemGetInfo(&pf_s, &pt_s));
            const size_t pslab_b = (pt_s <= (size_t)(13.5 * 1073741824.0)) ? (64ull << 20) : (384ull << 20);
            g.peers[p].vcache_slots_per_slab = std::max(1, (int)(pslab_b / vcache_slot_sz));
            int p_act = 0;
            while (p_act < want_pdyn) {
                const int take = std::min(g.peers[p].vcache_slots_per_slab, want_pdyn - p_act);
                const size_t sb = (size_t)take * vcache_slot_sz;
                size_t cur_fr = 0, cur_tot = 0;
                if (gpu_mem_info(&cur_fr, &cur_tot) == hipSuccess && cur_fr <= sb + preserve) break;
                uint8_t* sl = nullptr;
                if (hipMalloc((void**)&sl, sb) != hipSuccess) { (void)hipGetLastError(); break; }
                g.peers[p].vcache_slabs.push_back(sl);
                p_act += take;
            }
            g.peers[p].vcache_nslots = p_act;
            g.peers[p].vram_bytes += (uint64_t)p_act * vcache_slot_sz;
        }
    }
    HCK(hipSetDevice(g.primary_gpu));

    uint8_t* hbase = nullptr;
    uint8_t* hdev = nullptr;
    if (hb) {
        if (hipHostMalloc((void**)&hbase, hb, hipHostMallocMapped) != hipSuccess) {
            (void)hipGetLastError();
            if (g.d_sec4) { (void)hipFree(g.d_sec4); g.d_sec4 = nullptr; }
            for (auto* sl : g.vcache_slabs) if (sl) (void)hipFree(sl);
            g.vcache_slabs.clear();
            g.vcache_nslots = 0;
            for (auto& pr : g.peers) if (pr.d_sec4) { (void)hipSetDevice(pr.dev); (void)hipFree(pr.d_sec4); pr.d_sec4 = nullptr; }
            g.peers.clear();
            HCK(hipSetDevice(g.primary_gpu));
            return load_experts_tiered_gguf(g, path, vram_budget, true, err);
        }
        HCK(hipHostGetDevicePointer((void**)&hdev, hbase, 0));
    }
    g.h_arena = hbase;
    g.vram_expert_bytes = total_vram_arena;
    g.host_expert_bytes = hb;
    g.n_vram_experts = n_v;
    g.n_host_experts = n_h;
    g.expert_tier = tier;

    const int NT = 8;
    std::atomic<size_t> next{0};
    std::atomic<int> failed{0};
    const double t0 = now_s();
    std::vector<std::thread> th;
    for (int t = 0; t < NT; ++t) {
        th.emplace_back([&]() {
            AlignedFile f;
            if (!f.open(path, false)) { failed = 1; return; }
            f.set_drop_cache(true);
            void* stg = nullptr;
            HCK(hipSetDevice(g.primary_gpu));
            HCK(hipHostMalloc(&stg, std::max<size_t>(8u << 20, max_body_sz), hipHostMallocDefault));
            std::vector<hipStream_t> sts(ng, nullptr);
            for (size_t gi = 0; gi < ng; ++gi) {
                HCK(hipSetDevice(gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1]));
                HCK(hipStreamCreate(&sts[gi]));
            }
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= N || failed.load()) break;
                if (tier[i] == 2 || tier[i] == 3 || tier[i] == 5) continue;
                const GgufExpertLoc& loc = locs[i];
                const size_t n = (size_t)loc.gate_bytes + loc.up_bytes + loc.down_bytes;
                uint8_t* dst_buf = (tier[i] == 1) ? (hbase + off[i]) : (uint8_t*)stg;
                if (f.read_at(loc.gate_off, dst_buf, loc.gate_bytes) != loc.gate_bytes ||
                    f.read_at(loc.up_off, dst_buf + loc.gate_bytes, loc.up_bytes) != loc.up_bytes ||
                    f.read_at(loc.down_off, dst_buf + loc.gate_bytes + loc.up_bytes, loc.down_bytes) != loc.down_bytes) {
                    failed = 1;
                    break;
                }
                if (tier[i] != 1) {
                    const int gi = owner[i];
                    const int dev = gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1];
                    uint8_t* dst = (gi == 0 ? g.d_sec4 : g.peers[gi - 1].d_sec4) + off[i];
                    HCK(hipSetDevice(dev));
                    HCK(hipMemcpyAsync(dst, stg, n, hipMemcpyHostToDevice, sts[gi]));
                    HCK(hipStreamSynchronize(sts[gi]));
                }
            }
            for (size_t gi = 0; gi < ng; ++gi) {
                HCK(hipSetDevice(gi == 0 ? g.primary_gpu : g.peer_devs[gi - 1]));
                HCK(hipStreamDestroy(sts[gi]));
            }
            HCK(hipSetDevice(g.primary_gpu));
            HCK(hipHostFree(stg));
        });
    }
    for (auto& t : th) t.join();
    HCK(hipSetDevice(g.primary_gpu));
    if (failed) { err = "GGUF expert read failed"; return false; }

    if (cpu_mode && (n_h > 0 || n_cold > 0)) g.cpu_mask.assign(n_moe, std::vector<bool>(512, false));
    if (n_cold) g.cold_mask.assign(n_moe, std::vector<bool>(512, false));
    for (size_t i = 0; i < N; ++i) {
        const GgufExpertLoc& loc = locs[i];
        ExpertRef& er = g.experts[i];
        er.dn_off = loc.gate_bytes + loc.up_bytes;
        er.gu_code = loc.gu_code;
        er.dn_code = loc.dn_code;
        er.up_code = loc.up_code;
        er.tier = tier[i];
        if (tier[i] == 2) { g.cpu_mask[i / 512][i % 512] = true; continue; }
        if (tier[i] == 3) { g.cold_mask[i / 512][i % 512] = true; continue; }
        if (tier[i] == 5) { er.body_off = 0; continue; }
        if (tier[i] == 4) {
            const int p = owner[i] - 1;
            ExpertRef& pr = g.peers[p].experts[i];
            pr.body_off = off[i];
            pr.dn_off = er.dn_off;
            pr.gu_code = er.gu_code;
            pr.dn_code = er.dn_code;
            pr.up_code = er.up_code;
            pr.tier = 0;
            er.body_off = 0;
            continue;
        }
        uint8_t* dst = (tier[i] == 0) ? (g.d_sec4 + off[i]) : (hdev + off[i]);
        er.body_off = (uint64_t)(uintptr_t)dst - (uint64_t)(uintptr_t)g.d_sec4;
    }
    g.t_load_experts = now_s() - t0;
    const uint64_t active_bytes = all_al_bytes;
    const double ram_gb_shown = cpu_mode ? (double)(active_bytes > vb + cold_bytes ? active_bytes - vb - cold_bytes : 0) / 1e9 : hb / 1e9;
    if (masked_skip_cnt > 0) {
        fprintf(stderr, "[expert-mask] active=%llu masked=%llu (%.1f%%), skipped %.2f GB from VRAM/RAM/SSD\n",
                (unsigned long long)(N - masked_skip_cnt), (unsigned long long)masked_skip_cnt,
                100.0 * (double)masked_skip_cnt / (double)std::max<size_t>(1, N), masked_skip_bytes / 1e9);
    }
    fprintf(stderr, "[load] GGUF experts 4-tier: %llu static VRAM (%.2f GB) + %d vcache slots (%.2f GB), %llu in %s (%.2f GB), %llu on SSD (%.2f GB), %.1f s\n",
            (unsigned long long)n_v, vb / 1e9, dyn_slots, dyn_bytes / 1e9, (unsigned long long)n_h,
            cpu_mode ? "RAM (CPU)" : "pinned host (GPU)", ram_gb_shown, (unsigned long long)n_cold, cold_bytes / 1e9, g.t_load_experts);
    return true;
}

#if !HY4_CUDA
// NonCoherent GTT read-only weight allocation for AMD UMA / Strix Halo (bypasses coherent cache snooping -> 1.15-1.35x UMA BW).
// Set STRATA_UMA_COHERENT=1 to force legacy coherent GTT; zero edits to shared strata/hip_uma_guard.hpp.
inline bool hip_uma_alloc_ro_weights(GpuModel& g, uint8_t** d_out, uint8_t** h_out, uint64_t sz_al, bool force_gtt) {
    const bool force_coherent = getenv("STRATA_UMA_COHERENT") && atoi(getenv("STRATA_UMA_COHERENT")) != 0;
    if (!force_gtt) {
        strata::hip_uma::GpuBuffer b;
        if (strata::hip_uma::alloc_gpu_buffer(b, (size_t)sz_al, gpu_is_uma(), false) == hipSuccess) {
            if (!b.host_ptr || force_coherent) {
                *d_out = b.dev_ptr;
                if (h_out) *h_out = b.host_ptr;
                return true;
            }
            (void)hipHostFree(b.host_ptr);
            force_gtt = true;
        } else {
            (void)hipGetLastError();
            force_gtt = true;
        }
    }
#ifdef hipHostMallocNonCoherent
    if (force_gtt && !force_coherent) {
        void* hp = nullptr;
        if (hipHostMalloc(&hp, (size_t)sz_al, hipHostMallocMapped | hipHostMallocNonCoherent) == hipSuccess && hp) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, hp, 0) == hipSuccess && dp) {
                strata::hip_uma::advise_no_thp_linux(hp, (size_t)sz_al);
                *d_out = static_cast<uint8_t*>(dp);
                if (h_out) *h_out = static_cast<uint8_t*>(hp);
                g.uma_noncoherent_used = true;
                return true;
            }
            (void)hipHostFree(hp);
        }
        (void)hipGetLastError();
    }
#endif
    strata::hip_uma::GpuBuffer b;
    if (strata::hip_uma::alloc_gpu_buffer(b, (size_t)sz_al, gpu_is_uma(), true) != hipSuccess) return false;
    *d_out = b.dev_ptr;
    if (h_out) *h_out = b.host_ptr;
    return true;
}
#endif

inline bool load_gpu_model_gguf(GpuModel& g, const std::string& path, bool with_experts) {
    std::string err;
    g.path = path;
    g.is_gguf = true;
    const double t0 = now_s();
    GgufDoc doc;
    if (!parse_gguf_file(path, doc, err, false)) {
        fprintf(stderr, "open GGUF: %s\n", err.c_str());
        return false;
    }
    size_t fr0 = 0, tot0 = 0;
    gpu_mem_avail(fr0, tot0);
    const bool trunk_q8 = want_gguf_trunk_q8(tot0);
    std::vector<GgufTrunkCopy> copies;
    if (!populate_manifest_from_gguf(doc, g.man, g.gguf_expert_locs, copies, g.trunk_bytes, g.sec4_bytes, g.has_mtp, err, trunk_q8)) {
        fprintf(stderr, "parse GGUF: %s\n", err.c_str());
        return false;
    }
    g.gguf_shard2_path = find_companion_gguf_shard2(path);
    size_t n_q8_comp = 0;
    uint64_t q8_src_b = 0, q8_dst_b = 0;
    for (const auto& cp : copies) {
        if (cp.quantize_bf16_to_q8) {
            ++n_q8_comp;
            q8_src_b += cp.src_bytes;
            q8_dst_b += cp.dst_bytes;
        }
    }
    fprintf(stderr, "[load] GGUF manifest %.2f s: %zu trunk views (%.2f GB), %zu experts (%.2f GB)%s\n",
            now_s() - t0, g.man.T.size(), g.trunk_bytes / 1e9, g.gguf_expert_locs.size(), g.sec4_bytes / 1e9,
            g.has_mtp ? ", blk.42 MTP present" : "");
    g.trunk_q8_active = (n_q8_comp > 0);
    if (n_q8_comp > 0) {
        fprintf(stderr, "[load] GGUF tight-VRAM BF16->Q8_0 trunk compression: %zu projections %.2f -> %.2f GiB (saved %.2f GiB VRAM; lm_head/router/hc/sinks/indexer untouched)\n",
                n_q8_comp, q8_src_b / 1073741824.0, q8_dst_b / 1073741824.0, (q8_src_b - q8_dst_b) / 1073741824.0);
    }

    const bool uma_mapped = gpu_is_uma() && getenv("HY4_UMA_MAPPED") && atoi(getenv("HY4_UMA_MAPPED")) != 0;
    const uint64_t trunk_al = (g.trunk_bytes + 4095ull) & ~4095ull;
#if !HY4_CUDA
    auto hip_uma_alloc_or_malloc = [&](uint8_t** d_out, uint8_t** h_out, uint64_t sz_al, bool force_uma) -> bool {
        return hip_uma_alloc_ro_weights(g, d_out, h_out, sz_al, force_uma);
    };
#endif

    // Helper to copy GGUF trunk tensors into either host-accessible memory (UMA/host-mapped) or device VRAM
    auto upload_trunk = [&](uint8_t* dst, bool is_host_ptr, bool skip_embed, uint64_t shift_after_embed, double& secs_out) -> bool {
        const double tu0 = now_s();
        AlignedFile f;
        if (!f.open(path, false)) return false;
        size_t max_b = 0;
        for (const auto& cp : copies) max_b = std::max<size_t>(max_b, (size_t)std::max(cp.src_bytes, cp.dst_bytes));
        std::vector<uint8_t> raw(max_b);
        std::vector<float> ftmp;
        std::vector<float> mask_bias_tmp;
        std::vector<uint8_t> qtmp;
        for (const auto& cp : copies) {
            if (skip_embed && cp.runner_name == "model.embed_tokens.weight") continue;
            if (f.read_at(cp.file_off, raw.data(), (size_t)cp.src_bytes) != cp.src_bytes) return false;
            const uint8_t* src_p = raw.data();
            if (cp.upcast_to_f32) {
                const size_t n = (size_t)(cp.dst_bytes / 4u);
                ftmp.resize(n);
                const uint16_t* u16 = reinterpret_cast<const uint16_t*>(raw.data());
                if (cp.src_gtype == 30) {  // BF16 -> F32
                    for (size_t k = 0; k < n; ++k) ftmp[k] = gcpu::bf16_to_f32(u16[k]);
                } else {                   // F16 -> F32
                    for (size_t k = 0; k < n; ++k) ftmp[k] = gcpu::fp16_to_f32(u16[k]);
                }
                src_p = reinterpret_cast<const uint8_t*>(ftmp.data());
            } else if (cp.quantize_bf16_to_q8) {
                qtmp.resize((size_t)cp.dst_bytes);
                const size_t n_elems = (size_t)(cp.src_bytes / 2u);
                const size_t n_blks = n_elems / 32u;
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(raw.data());
                const unsigned nthr = (n_blks >= 8192) ? std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())) : 1u;
                if (nthr <= 1u) {
                    gcpu::quantize_bf16_to_q8_0(src16, n_elems, qtmp.data());
                } else {
                    uint8_t* dst_q = qtmp.data();
                    std::vector<std::thread> th;
                    th.reserve(nthr);
                    for (unsigned t = 0; t < nthr; ++t) {
                        const size_t b0 = (n_blks * t) / nthr;
                        const size_t b1 = (n_blks * (t + 1)) / nthr;
                        th.emplace_back([src16, dst_q, b0, b1]() {
                            gcpu::quantize_bf16_to_q8_0(src16 + b0 * 32u, (b1 - b0) * 32u, dst_q + b0 * 34u);
                        });
                    }
                    for (auto& x : th) x.join();
                }
                src_p = qtmp.data();
            }
            if (g.expert_mask.active() && cp.dst_bytes == 512u * 4u) {
                static const std::string kBiasSuffix = ".mlp.gate.e_score_correction_bias";
                static const std::string kLayerPrefix = "model.layers.";
                if (cp.runner_name.size() > kLayerPrefix.size() + kBiasSuffix.size() &&
                    cp.runner_name.compare(0, kLayerPrefix.size(), kLayerPrefix) == 0 &&
                    cp.runner_name.compare(cp.runner_name.size() - kBiasSuffix.size(), kBiasSuffix.size(), kBiasSuffix) == 0) {
                    const int il = atoi(cp.runner_name.c_str() + kLayerPrefix.size());
                    if (il >= 1 && il <= g.expert_mask.n_layers()) {
                        mask_bias_tmp.resize(512);
                        g.expert_mask.build_masked_bias_row(il - 1, reinterpret_cast<const float*>(src_p), mask_bias_tmp.data(), 512);
                        src_p = reinterpret_cast<const uint8_t*>(mask_bias_tmp.data());
                    }
                }
            }
            const uint64_t doff = (skip_embed && cp.dev_off >= shift_after_embed) ? (cp.dev_off - shift_after_embed) : cp.dev_off;
            if (is_host_ptr) std::memcpy(dst + doff, src_p, (size_t)cp.dst_bytes);
            else HCK(hipMemcpy(dst + doff, src_p, (size_t)cp.dst_bytes, hipMemcpyHostToDevice));
        }
        if (is_host_ptr && g.uma_noncoherent_used) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            HCK(hipDeviceSynchronize());
        }
        secs_out = now_s() - tu0;
        return true;
    };

    const bool want_host_embed = !uma_mapped && !gpu_is_uma() && !getenv("HY4_EMBED_VRAM") && (tot0 < (48ull << 30)) && g.man.T.count("model.embed_tokens.weight");
    bool loaded_host_embed = false;
    if (want_host_embed) {
        const TInfo emb = g.man.T.at("model.embed_tokens.weight");
        const uint64_t emb_al = (emb.bytes + 4095ull) & ~4095ull;
        const uint64_t new_trunk = (trunk_al > emb_al) ? (trunk_al - emb_al) : 4096ull;
        const uint64_t floor_b = (uint64_t)(wddm_vram_floor_gb(tot0) * 1e9);
        if (fr0 > new_trunk + floor_b + (256ull << 20) &&
            hipHostMalloc((void**)&g.h_embed, (size_t)emb_al, hipHostMallocMapped) == hipSuccess) {
            HCK(hipHostGetDevicePointer((void**)&g.d_embed_mapped, g.h_embed, 0));
            AlignedFile ef;
            if (ef.open(path, false) && !copies.empty() && ef.read_at(copies[0].file_off, g.h_embed, (size_t)emb.bytes) == emb.bytes &&
                hipMalloc((void**)&g.d_trunk, (size_t)new_trunk) == hipSuccess &&
                upload_trunk(g.d_trunk, false, true, emb_al, g.t_load_trunk)) {
                for (auto& kv : g.man.T)
                    if (kv.second.off >= emb_al) kv.second.off -= emb_al;
                g.trunk_bytes = new_trunk;
                loaded_host_embed = true;
                fprintf(stderr, "[load] GGUF embed_tokens (%.2f GB) in pinned mapped host RAM -> trunk VRAM %.2f GB\n", emb.bytes / 1e9, new_trunk / 1e9);
            } else {
                (void)hipGetLastError();
                if (g.d_trunk) { (void)hipFree(g.d_trunk); g.d_trunk = nullptr; }
                hipHostFree(g.h_embed);
                g.h_embed = nullptr;
                g.d_embed_mapped = nullptr;
            }
        }
    }
    if (!loaded_host_embed) {
#if !HY4_CUDA
        if (gpu_is_uma()) {
            uint8_t* hp = nullptr;
            if (!hip_uma_alloc_or_malloc(&g.d_trunk, &hp, trunk_al, uma_mapped)) {
                fprintf(stderr, "GGUF trunk UMA alloc failed (%.2f GB)\n", trunk_al / 1e9);
                return false;
            }
            if (!upload_trunk(hp ? hp : g.d_trunk, hp != nullptr, false, 0, g.t_load_trunk)) {
                fprintf(stderr, "GGUF trunk upload failed\n");
                return false;
            }
        } else
#endif
        {
            const uint64_t floor_b = (uint64_t)(wddm_vram_floor_gb(tot0) * 1e9);
            if (fr0 > trunk_al + floor_b + (256ull << 20) && hipMalloc((void**)&g.d_trunk, (size_t)trunk_al) == hipSuccess) {
                if (!upload_trunk(g.d_trunk, false, false, 0, g.t_load_trunk)) {
                    fprintf(stderr, "GGUF trunk upload failed\n");
                    return false;
                }
            } else {
                (void)hipGetLastError();
                void* hp = nullptr;
                if (hipHostMalloc(&hp, (size_t)trunk_al, hipHostMallocMapped) != hipSuccess) {
                    fprintf(stderr, "GGUF trunk alloc failed (%.2f GB)\n", trunk_al / 1e9);
                    return false;
                }
                g.h_trunk_mapped = (uint8_t*)hp;
                if (!upload_trunk(g.h_trunk_mapped, true, false, 0, g.t_load_trunk)) return false;
                HCK(hipHostGetDevicePointer((void**)&g.d_trunk, g.h_trunk_mapped, 0));
                fprintf(stderr, "[load] low-VRAM GPU: GGUF trunk (%.2f GB) in pinned mapped host RAM\n", trunk_al / 1e9);
            }
        }
    }

    // Initialize expert table + A13 routing-frequency profile / router-prior ranking
    const size_t N = g.gguf_expert_locs.size();
    const size_t n_moe = N / 512;
    g.experts.assign(N, ExpertRef{0, 0, 0, 0, 0});
    g.expert_rank.assign(N, 0);
    g.expert_heat.assign(N, 1.0f / 512.0f);
    g.expert_profile_loaded = false;
    g.expert_rank_by_profile = false;
    auto al = [](uint64_t x) { return (x + 4095ull) & ~4095ull; };
    uint64_t cur_off = 0;
    for (size_t i = 0; i < N; ++i) {
        const GgufExpertLoc& loc = g.gguf_expert_locs[i];
        const bool masked = g.expert_mask.active() && g.expert_mask.is_masked((int)(i / 512), (int)(i % 512));
        g.experts[i] = ExpertRef{masked ? 0ull : cur_off, loc.gate_bytes + loc.up_bytes, loc.gu_code, loc.dn_code, masked ? (uint8_t)5 : (uint8_t)0, loc.up_code};
        g.expert_rank[i] = (int)(i % 512);
        if (!masked) cur_off += al((uint64_t)loc.gate_bytes + loc.up_bytes + loc.down_bytes);
    }
    if (n_moe > 0 && N == n_moe * 512) {
        std::vector<std::string> prof_cands;
        if (!g.expert_profile_path.empty()) prof_cands.push_back(g.expert_profile_path);
        if (const char* ep_env = getenv("STRATA_EXPERT_PROFILE"); ep_env && ep_env[0]) prof_cands.push_back(ep_env);
        {
            prof_cands.push_back(path + ".profile");
            prof_cands.push_back(path + ".strp");
            const size_t dot = path.rfind('.');
            if (dot != std::string::npos) {
                prof_cands.push_back(path.substr(0, dot) + ".profile");
                prof_cands.push_back(path.substr(0, dot) + ".strp");
            }
            const size_t sl = path.find_last_of("/\\");
            const std::string dir = (sl == std::string::npos) ? std::string(".") : path.substr(0, sl);
            prof_cands.push_back(dir + "/hy41_expert_profile.strp");
            prof_cands.push_back(dir + "/expert_profile.strp");
        }
        for (const std::string& pc : prof_cands) {
            std::error_code ec;
            if (!std::filesystem::exists(pc, ec)) continue;
            strata::hy4_flash::ZipfExpertProfile zp;
            std::string perr;
            if (strata::hy4_flash::read_strp_profile(pc, (int32_t)n_moe, 512, zp, perr) && zp.valid()) {
                g.expert_heat = zp.p_hit;
                for (size_t L = 0; L < n_moe; ++L) {
                    std::vector<int> ord(512);
                    for (int e = 0; e < 512; ++e) ord[(size_t)e] = e;
                    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                        return g.expert_heat[L * 512 + (size_t)a] > g.expert_heat[L * 512 + (size_t)b];
                    });
                    for (int r = 0; r < 512; ++r) g.expert_rank[L * 512 + (size_t)ord[(size_t)r]] = r;
                }
                g.expert_profile_loaded = true;
                g.expert_rank_by_profile = true;
                fprintf(stderr, "[profile] loaded STRP v%u routing profile %s (%zu ranked pairs)\n",
                        zp.version, pc.c_str(), zp.ranked.size());
                break;
            } else if (!g.expert_profile_path.empty() && pc == g.expert_profile_path) {
                fprintf(stderr, "[profile] warning: failed loading %s (%s)\n", pc.c_str(), perr.c_str());
            }
        }
        // Zero-env A13 fallback when no .strp file exists: rank experts by real Hy4.1 router propensity
        // (e_score_correction_bias + normalized router row L2 norm from already-loaded trunk) instead of raw index 0..511!
        if (!g.expert_profile_loaded && g.d_trunk != nullptr) {
            std::vector<float> rb(512), rw;
            bool any_scored = false;
            for (size_t L = 0; L < n_moe; ++L) {
                const std::string pfx = "model.layers." + std::to_string(L + 1) + ".mlp.gate.";
                auto it_b = g.man.T.find(pfx + "e_score_correction_bias");
                auto it_w = g.man.T.find(pfx + "weight");
                if (it_b == g.man.T.end() && it_w == g.man.T.end()) continue;
                std::vector<float> sc(512, 0.0f);
                if (it_b != g.man.T.end() && it_b->second.bytes >= 512u * 4u) {
                    if (hipMemcpy(rb.data(), g.d_trunk + it_b->second.off, 512u * 4u, hipMemcpyDeviceToHost) == hipSuccess) {
                        for (int e = 0; e < 512; ++e) sc[(size_t)e] += std::isfinite(rb[(size_t)e]) ? rb[(size_t)e] : 0.0f;
                        any_scored = true;
                    } else { (void)hipGetLastError(); }
                }
                if (it_w != g.man.T.end() && it_w->second.fmt == F_F32 && it_w->second.rows() == 512 && it_w->second.cols() > 0) {
                    const size_t K = (size_t)it_w->second.cols();
                    rw.resize(512u * K);
                    if (hipMemcpy(rw.data(), g.d_trunk + it_w->second.off, 512u * K * 4u, hipMemcpyDeviceToHost) == hipSuccess) {
                        std::vector<float> norms(512, 0.0f);
                        double mean_n = 0.0;
                        for (int e = 0; e < 512; ++e) {
                            double ss = 0.0;
                            const float* rowp = rw.data() + (size_t)e * K;
                            for (size_t k = 0; k < K; ++k) ss += (double)rowp[k] * (double)rowp[k];
                            norms[(size_t)e] = (float)std::sqrt(ss);
                            mean_n += norms[(size_t)e];
                        }
                        mean_n /= 512.0;
                        const float inv_n = mean_n > 1e-6 ? (float)(1.0 / mean_n) : 0.0f;
                        for (int e = 0; e < 512; ++e) sc[(size_t)e] += 0.25f * (norms[(size_t)e] * inv_n - 1.0f);
                        any_scored = true;
                    } else { (void)hipGetLastError(); }
                }
                std::vector<int> ord(512);
                for (int e = 0; e < 512; ++e) ord[(size_t)e] = e;
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return sc[(size_t)a] != sc[(size_t)b] ? (sc[(size_t)a] > sc[(size_t)b]) : (a < b);
                });
                double z = 0.0;
                for (int r = 0; r < 512; ++r) {
                    const int e = ord[(size_t)r];
                    g.expert_rank[L * 512 + (size_t)e] = r;
                    const float w = (float)std::pow((double)(r + 1), -0.95);
                    g.expert_heat[L * 512 + (size_t)e] = w;
                    z += w;
                }
                if (z > 0.0) {
                    for (int e = 0; e < 512; ++e) g.expert_heat[L * 512 + (size_t)e] = (float)(g.expert_heat[L * 512 + (size_t)e] / z);
                }
            }
            if (any_scored) {
                g.expert_rank_by_profile = true;
                fprintf(stderr, "[profile] derived router-propensity prior across %zu MoE layers (pass --expert-profile <strp> for corpus-calibrated ranking)\n", n_moe);
            }
        }
    }

    if (with_experts) {
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        // gpu_mem_avail() is queried after d_trunk has been allocated and populated, so both
        // hipMemGetInfo and host memory counters already reflect trunk_al; do not double-subtract it.
        const double reserve_gb = getenv("HY4_RESERVE_GB") ? atof(getenv("HY4_RESERVE_GB")) : 6.0;
        double budget = (double)fr - reserve_gb * 1073741824.0;
        if (const char* vb = getenv("HY4_EXPERT_VRAM_GB") ? getenv("HY4_EXPERT_VRAM_GB") : getenv("STRATA_HY4_VRAM_GB"))
            budget = atof(vb) * 1073741824.0;
        if (g.peer_devs.empty() && g.vram_experts_gb_cap >= 0.0)
            budget = std::min(budget, g.vram_experts_gb_cap * 1073741824.0);
        if (g.h_trunk_mapped != nullptr) budget = 0.0;

        const uint64_t sec4_al = g.expert_mask.active() ? std::max<uint64_t>(4096ull, cur_off) : ((g.sec4_bytes + 4095ull) & ~4095ull);
        bool loaded_full = false;
        if (g.peer_devs.empty() && budget >= (double)sec4_al) {
            struct Sec4Chunk {
                size_t first_exp = 0, end_exp = 0;
                uint64_t bytes = 0;
                uint8_t* dev_ptr = nullptr;
                uint8_t* host_ptr = nullptr;
            };
            std::vector<Sec4Chunk> chunks;
            std::vector<uint32_t> exp_chunk(N, 0);
            std::vector<uint64_t> exp_local_off(N, 0);

            auto free_chunks = [&]() {
                for (auto& ch : chunks) {
                    if (ch.host_ptr) {
                        (void)hipHostFree(ch.host_ptr);
                    } else if (ch.dev_ptr) {
                        (void)hipFree(ch.dev_ptr);
                    }
                    ch.dev_ptr = nullptr;
                    ch.host_ptr = nullptr;
                }
                chunks.clear();
            };

            const uint64_t kMaxChunkBytes = 16ull << 30;  // 16 GiB avoids Windows WDDM/ROCm 64 GiB single-alloc cap & enables seamless carveout + GTT UMA fill
            bool alloc_ok = false;

            // Fast path: single allocation when non-UMA (or <= 16 GiB) fits in one buffer
            if (!gpu_is_uma() || sec4_al <= kMaxChunkBytes) {
                uint8_t* dp_single = nullptr;
                uint8_t* hp_single = nullptr;
#if !HY4_CUDA
                if (gpu_is_uma()) {
                    alloc_ok = hip_uma_alloc_or_malloc(&dp_single, &hp_single, sec4_al, uma_mapped);
                } else {
                    alloc_ok = (hipMalloc((void**)&dp_single, (size_t)sec4_al) == hipSuccess);
                    if (!alloc_ok) (void)hipGetLastError();
                }
#else
                alloc_ok = (hipMalloc((void**)&dp_single, (size_t)sec4_al) == hipSuccess);
                if (!alloc_ok) (void)hipGetLastError();
#endif
                if (alloc_ok) {
                    chunks.push_back(Sec4Chunk{0, N, sec4_al, dp_single, hp_single});
                    for (size_t i = 0; i < N; ++i) {
                        exp_chunk[i] = 0;
                        exp_local_off[i] = g.experts[i].body_off;
                    }
                }
            }

            // Multi-chunk path (<= 16 GiB per chunk): handles >64 GiB models (e.g. Q4_K_M 89.51 GB on Strix Halo 128 GB UMA)
            // and seamlessly splits across BIOS VRAM carveout + coherent GTT while preserving carveout headroom for KV/DFly2.1!
            if (!alloc_ok && sec4_al > kMaxChunkBytes) {
                size_t ci = 0;
                uint64_t coff = 0;
                chunks.push_back(Sec4Chunk{0, 0, 0, nullptr, nullptr});
                for (size_t i = 0; i < N; ++i) {
                    if (g.experts[i].tier == 5) continue;
                    const GgufExpertLoc& loc = g.gguf_expert_locs[i];
                    const uint64_t eb_al = al((uint64_t)loc.gate_bytes + loc.up_bytes + loc.down_bytes);
                    if (coff > 0 && coff + eb_al > kMaxChunkBytes) {
                        chunks[ci].end_exp = i;
                        chunks[ci].bytes = coff;
                        chunks.push_back(Sec4Chunk{i, 0, 0, nullptr, nullptr});
                        ++ci;
                        coff = 0;
                    }
                    exp_chunk[i] = (uint32_t)ci;
                    exp_local_off[i] = coff;
                    coff += eb_al;
                }
                chunks[ci].end_exp = N;
                chunks[ci].bytes = coff;

                const uint64_t carve_reserve = (uint64_t)(std::max(0.0, reserve_gb) * 1073741824.0);
                alloc_ok = true;
                for (auto& ch : chunks) {
                    bool ch_ok = false;
#if !HY4_CUDA
                    if (gpu_is_uma()) {
                        bool prefer_gtt = uma_mapped;
                        if (!prefer_gtt) {
                            size_t cfr = 0, ctot = 0;
                            if (hipMemGetInfo(&cfr, &ctot) == hipSuccess && cfr < ch.bytes + carve_reserve) {
                                prefer_gtt = true;
                            }
                        }
                        ch_ok = hip_uma_alloc_or_malloc(&ch.dev_ptr, &ch.host_ptr, ch.bytes, prefer_gtt);
                        if (!ch_ok && prefer_gtt && !uma_mapped) {
                            // If host GTT could not fit this chunk, retry carveout VRAM with minimal 256 MiB headroom.
                            ch_ok = hip_uma_alloc_or_malloc(&ch.dev_ptr, &ch.host_ptr, ch.bytes, false);
                        }
                    } else {
                        ch_ok = (hipMalloc((void**)&ch.dev_ptr, (size_t)ch.bytes) == hipSuccess);
                        if (!ch_ok) (void)hipGetLastError();
                    }
#else
                    ch_ok = (hipMalloc((void**)&ch.dev_ptr, (size_t)ch.bytes) == hipSuccess);
                    if (!ch_ok) (void)hipGetLastError();
#endif
                    if (!ch_ok) {
                        alloc_ok = false;
                        break;
                    }
                }
                if (!alloc_ok) {
                    free_chunks();
                }
            }

            if (alloc_ok && !chunks.empty()) {
                g.d_sec4 = chunks[0].dev_ptr;
                g.d_sec4_chunks.clear();
                g.h_sec4_chunks.clear();
                size_t n_vram_chunks = 0, n_gtt_chunks = 0;
                bool any_vram_chunk = false;
                for (const auto& ch : chunks) {
                    g.d_sec4_chunks.push_back(ch.dev_ptr);
                    g.h_sec4_chunks.push_back(ch.host_ptr);
                    if (ch.host_ptr) ++n_gtt_chunks;
                    else { ++n_vram_chunks; any_vram_chunk = true; }
                }
                const uint64_t base_addr = (uint64_t)(uintptr_t)g.d_sec4;
                for (size_t i = 0; i < N; ++i) {
                    if (g.experts[i].tier == 5) continue;
                    const uint64_t dev_addr = (uint64_t)(uintptr_t)(chunks[exp_chunk[i]].dev_ptr + exp_local_off[i]);
                    g.experts[i].body_off = dev_addr - base_addr;
                }

                const double te0 = now_s();
                std::atomic<size_t> next{0};
                std::atomic<int> failed{0};
                const int NT = 8;
                size_t max_eb = 0;
                for (size_t i = 0; i < N; ++i)
                    max_eb = std::max<size_t>(max_eb, (size_t)g.gguf_expert_locs[i].gate_bytes + g.gguf_expert_locs[i].up_bytes + g.gguf_expert_locs[i].down_bytes);
                std::vector<std::thread> th;
                for (int t = 0; t < NT; ++t) {
                    th.emplace_back([&]() {
                        AlignedFile f;
                        if (!f.open(path, false)) { failed = 1; return; }
                        void* stg = nullptr;
                        hipStream_t lst = nullptr;
                        if (any_vram_chunk) {
                            HCK(hipSetDevice(g.primary_gpu));
                            HCK(hipHostMalloc(&stg, std::max<size_t>(8u << 20, max_eb), hipHostMallocDefault));
                            HCK(hipStreamCreate(&lst));
                        }
                        for (;;) {
                            const size_t i = next.fetch_add(1);
                            if (i >= N || failed.load()) break;
                            if (g.experts[i].tier == 5) continue;
                            const GgufExpertLoc& loc = g.gguf_expert_locs[i];
                            const size_t eb = (size_t)loc.gate_bytes + loc.up_bytes + loc.down_bytes;
                            const Sec4Chunk& ch = chunks[exp_chunk[i]];
                            const uint64_t loff = exp_local_off[i];
                            uint8_t* dst_buf = ch.host_ptr ? (ch.host_ptr + loff) : (uint8_t*)stg;
                            if (f.read_at(loc.gate_off, dst_buf, loc.gate_bytes) != loc.gate_bytes ||
                                f.read_at(loc.up_off, dst_buf + loc.gate_bytes, loc.up_bytes) != loc.up_bytes ||
                                f.read_at(loc.down_off, dst_buf + loc.gate_bytes + loc.up_bytes, loc.down_bytes) != loc.down_bytes) {
                                failed = 1;
                                break;
                            }
                            if (!ch.host_ptr) {
                                HCK(hipMemcpyAsync(ch.dev_ptr + loff, stg, eb, hipMemcpyHostToDevice, lst));
                                HCK(hipStreamSynchronize(lst));
                            }
                        }
                        if (any_vram_chunk) {
                            HCK(hipStreamDestroy(lst));
                            HCK(hipHostFree(stg));
                        }
                    });
                }
                for (auto& t : th) t.join();
                if (failed.load()) {
                    fprintf(stderr, "GGUF full expert load failed\n");
                    return false;
                }
                if (n_gtt_chunks > 0 && g.uma_noncoherent_used) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    HCK(hipDeviceSynchronize());
                }
                g.h_arena = (chunks.size() == 1) ? chunks[0].host_ptr : nullptr;
                g.vram_expert_bytes = sec4_al;
                g.n_vram_experts = N;
                g.t_load_experts = now_s() - te0;
                loaded_full = true;
                const char* mem_kind = (n_gtt_chunks == 0) ? "VRAM" : (n_vram_chunks == 0 ? "UMA zero-copy" : "UMA VRAM+GTT");
                fprintf(stderr, "[load] GGUF 100%% resident (%s, %zu chunk%s: %zu VRAM + %zu GTT): %zu experts (%.2f GB) in %.1f s (%.2f GB/s)\n",
                        mem_kind, chunks.size(), chunks.size() == 1 ? "" : "s", n_vram_chunks, n_gtt_chunks,
                        N, sec4_al / 1e9, g.t_load_experts, sec4_al / 1e9 / std::max(g.t_load_experts, 1e-6));
            }
        }
        if (!loaded_full) {
            bool cpu_mode = false;
            {
                const double host_gb = (g.sec4_bytes - std::max(0.0, std::min(budget, (double)g.sec4_bytes))) / 1e9;
                const double mem_gb = host_mem_gb();
#ifdef _WIN32
                const bool default_cpu = (host_gb > 0.25 * mem_gb || host_gb > 12.0 || host_cpu_fast());
#else
                const bool default_cpu = (host_gb > 0.45 * mem_gb || host_cpu_fast());
#endif
                cpu_mode = getenv("HY4_CPU_EXPERTS") ? atoi(getenv("HY4_CPU_EXPERTS")) != 0 : default_cpu;
            }
            if (!load_experts_tiered_gguf(g, path, budget < 0 ? 0 : (size_t)budget, cpu_mode, err)) {
                fprintf(stderr, "GGUF experts: %s\n", err.c_str());
                return false;
            }
        }
    }
    fprintf(stderr, "[load] GGUF done: trunk %.2f GB in %.1f s, experts %.2f GB in %.1f s\n",
            g.trunk_bytes / 1e9, g.t_load_trunk, g.sec4_bytes / 1e9, g.t_load_experts);
    return true;
}

inline bool load_gpu_model(GpuModel& g, const std::string& path, bool with_experts) {
    if (is_gguf_file(path)) return load_gpu_model_gguf(g, path, with_experts);
    std::string err;
    g.path = path;
    double t0 = now_s();
    if (!g.rd.open(path, err)) {
        fprintf(stderr, "open: %s\n", err.c_str());
        return false;
    }
    parse_manifest(g.rd.manifest_json(), g.man);
    fprintf(stderr, "[load] manifest %.1f s: %zu trunk tensors\n", now_s() - t0, g.man.T.size());
    const auto& h = g.rd.header();
    g.trunk_bytes = h.sections[1].byte_length;
    g.sec4_bytes = h.sections[4].byte_length;
    const bool uma_mapped = gpu_is_uma() && getenv("HY4_UMA_MAPPED") && atoi(getenv("HY4_UMA_MAPPED")) != 0;
    const uint64_t trunk_al = (g.trunk_bytes + 4095) & ~4095ull;
    size_t fr0 = 0, tot0 = 0;
    gpu_mem_avail(fr0, tot0);
#if !HY4_CUDA
    // On UMA / iGPU (780M gfx1103, 890M gfx1150, Strix Halo gfx1151) with a small BIOS carveout (512 MB - 4 GB),
    // automatically allocate read-only trunk & experts via NonCoherent GTT (bypassing coherent cache snooping).
    auto hip_uma_alloc_or_malloc = [&](uint8_t** d_out, uint8_t** h_out, uint64_t sz_al, bool force_uma) -> bool {
        return hip_uma_alloc_ro_weights(g, d_out, h_out, sz_al, force_uma);
    };
#endif
    const bool want_host_embed = !uma_mapped && !getenv("HY4_EMBED_VRAM") && (tot0 < (48ull << 30)) && g.man.T.count("model.embed_tokens.weight");
    bool loaded_host_embed = false;
    if (want_host_embed) {
        const TInfo emb = g.man.T.at("model.embed_tokens.weight");
        const size_t emb_al = (size_t)((emb.bytes + 4095) & ~4095ull);
        if (hipHostMalloc((void**)&g.h_embed, emb_al, hipHostMallocMapped) == hipSuccess) {
            HCK(hipHostGetDevicePointer((void**)&g.d_embed_mapped, g.h_embed, 0));
            AlignedFile ef;
            if (ef.open(path, false) && ef.read_at(h.sections[1].file_offset + emb.off, g.h_embed, (size_t)emb.bytes) == emb.bytes) {
                const uint64_t e0 = emb.off, e1 = emb.off + emb.bytes;
                const uint64_t shift = emb.bytes & ~4095ull;  // multiple of 4 KiB preserves alignment of all tensors after embed_tokens
                const uint64_t p2_dst = e1 - shift;
                const uint64_t p2_len = g.trunk_bytes - e1;
                const uint64_t new_trunk = (p2_dst + p2_len + 4095) & ~4095ull;
                const uint64_t floor_b = (uint64_t)(wddm_vram_floor_gb(tot0) * 1e9);
                const bool trunk_fits_vram = (fr0 > new_trunk + floor_b + (256ull << 20));
                if (trunk_fits_vram && hipMalloc((void**)&g.d_trunk, new_trunk) == hipSuccess) {
                    double t1 = 0, t2 = 0;
                    if (e0 > 0) stream_to_device(path, h.sections[1].file_offset, e0, g.d_trunk, &t1, "trunk-a");
                    if (p2_len > 0) stream_to_device(path, h.sections[1].file_offset + e1, p2_len, g.d_trunk + p2_dst, &t2, "trunk");
                    for (auto& kv : g.man.T)
                        if (kv.second.off >= e1) kv.second.off -= shift;
                    g.trunk_bytes = new_trunk;
                    g.t_load_trunk = t1 + t2;
                    loaded_host_embed = true;
                    fprintf(stderr, "[load] embed_tokens (%.2f GB) in pinned mapped host RAM -> trunk VRAM %.2f GB\n", emb.bytes / 1e9, new_trunk / 1e9);
                } else {
                    (void)hipGetLastError();
                    hipHostFree(g.h_embed);
                    g.h_embed = nullptr;
                    g.d_embed_mapped = nullptr;
                }
            } else {
                hipHostFree(g.h_embed);
                g.h_embed = nullptr;
                g.d_embed_mapped = nullptr;
            }
        } else {
            (void)hipGetLastError();
        }
    }
    if (!loaded_host_embed) {
#if !HY4_CUDA
        if (gpu_is_uma()) {
            uint8_t* hp = nullptr;
            if (!hip_uma_alloc_or_malloc(&g.d_trunk, &hp, trunk_al, uma_mapped)) {
                fprintf(stderr, "trunk UMA alloc failed (%.2f GB)\n", trunk_al / 1e9);
                return false;
            }
            if (hp) {
                read_file_parallel(path, h.sections[1].file_offset, g.trunk_bytes, hp, &g.t_load_trunk,
                                   g.uma_noncoherent_used ? "trunk(uma-noncoherent)" : "trunk(uma-coherent)");
                if (g.uma_noncoherent_used) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    HCK(hipDeviceSynchronize());
                }
            } else {
                stream_to_device(path, h.sections[1].file_offset, g.trunk_bytes, g.d_trunk, &g.t_load_trunk, "trunk");
            }
        } else {
            const uint64_t floor_b = (uint64_t)(wddm_vram_floor_gb(tot0) * 1e9);
            if (fr0 > trunk_al + floor_b + (256ull << 20) && hipMalloc((void**)&g.d_trunk, trunk_al) == hipSuccess) {
                stream_to_device(path, h.sections[1].file_offset, g.trunk_bytes, g.d_trunk, &g.t_load_trunk, "trunk");
            } else {
                (void)hipGetLastError();
                void* hp = nullptr;
                if (hipHostMalloc(&hp, trunk_al, hipHostMallocMapped) != hipSuccess) {
                    (void)hipGetLastError();
                    fprintf(stderr, "trunk alloc failed (%.2f GB, free VRAM %.2f GiB)\n", trunk_al / 1e9, fr0 / 1073741824.0);
                    return false;
                }
                g.h_trunk_mapped = (uint8_t*)hp;
                read_file_parallel(path, h.sections[1].file_offset, g.trunk_bytes, g.h_trunk_mapped, &g.t_load_trunk, "trunk(host-mapped-4gb)");
                HCK(hipHostGetDevicePointer((void**)&g.d_trunk, g.h_trunk_mapped, 0));
                fprintf(stderr, "[load] low-VRAM GPU (%.1f GiB free): trunk (%.2f GB) in pinned mapped host RAM -> 0 VRAM expert slots\n",
                        fr0 / 1073741824.0, trunk_al / 1e9);
            }
        }
#else
        if (uma_mapped) {
            void* hp = nullptr;
            HCK(hipHostMalloc(&hp, trunk_al, hipHostMallocMapped));
            g.h_trunk_mapped = (uint8_t*)hp;
            read_file_parallel(path, h.sections[1].file_offset, g.trunk_bytes, (uint8_t*)hp, &g.t_load_trunk, "trunk(uma-mapped)");
            HCK(hipHostGetDevicePointer((void**)&g.d_trunk, hp, 0));
        } else {
            const uint64_t floor_b = (uint64_t)(wddm_vram_floor_gb(tot0) * 1e9);
            if (fr0 > trunk_al + floor_b + (256ull << 20) && hipMalloc((void**)&g.d_trunk, trunk_al) == hipSuccess) {
                stream_to_device(path, h.sections[1].file_offset, g.trunk_bytes, g.d_trunk, &g.t_load_trunk, "trunk");
            } else {
                (void)hipGetLastError();
                void* hp = nullptr;
                if (hipHostMalloc(&hp, trunk_al, hipHostMallocMapped) != hipSuccess) {
                    (void)hipGetLastError();
                    fprintf(stderr, "trunk alloc failed (%.2f GB, free VRAM %.2f GiB)\n", trunk_al / 1e9, fr0 / 1073741824.0);
                    return false;
                }
                g.h_trunk_mapped = (uint8_t*)hp;
                read_file_parallel(path, h.sections[1].file_offset, g.trunk_bytes, g.h_trunk_mapped, &g.t_load_trunk, "trunk(host-mapped-4gb)");
                HCK(hipHostGetDevicePointer((void**)&g.d_trunk, g.h_trunk_mapped, 0));
                fprintf(stderr, "[load] low-VRAM GPU (%.1f GiB free): trunk (%.2f GB) in pinned mapped host RAM -> 0 VRAM expert slots\n",
                        fr0 / 1073741824.0, trunk_al / 1e9);
            }
        }
#endif
    }
    if (!g.rd.read_section(2, g.seed, err)) {
        fprintf(stderr, "sec2: %s\n", err.c_str());
        return false;
    }
#ifdef STRATA_HY4_DISTRIBUTED
    if (g.expert_shard >= 0) {
        size_t free_bytes = 0, total = 0;
        gpu_mem_avail(free_bytes, total);
        const char* reserve = getenv("HY4_RESERVE_GB");
        const double budget = double(free_bytes) - (reserve ? atof(reserve) : 6.0) * 1073741824.0;
        if (load_expert_shard(g, path, budget > 0 ? size_t(budget) : 0, err)) return true;
        fprintf(stderr, "experts: %s\n", err.c_str());
        return false;
    }
#endif
    const auto& dir = g.rd.expert_directory();
    g.experts.assign(41 * 512, ExpertRef{0, 0, 0, 0});
    g.expert_rank.assign(41 * 512, 511);
    for (size_t i = 0; i < dir.size(); ++i) {
        const auto& e = dir[i];
        const size_t idx = (i / 512) * 512 + e.expert_id;
        g.experts[idx] = ExpertRef{e.body_offset, e.dn_offset, e.gu_code_id, e.dn_code_id};
        g.expert_rank[idx] = (int)(i % 512);
    }
    if (with_experts) {
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        if (gpu_is_uma() && fr > trunk_al) fr -= trunk_al;
        double reserve_gb = getenv("HY4_RESERVE_GB") ? atof(getenv("HY4_RESERVE_GB")) : 6.0;
        double budget = (double)fr - reserve_gb * 1073741824.0;
        if (const char* vb = getenv("HY4_EXPERT_VRAM_GB") ? getenv("HY4_EXPERT_VRAM_GB") : getenv("STRATA_HY4_VRAM_GB"))
            budget = atof(vb) * 1073741824.0;
        if (g.peer_devs.empty() && g.vram_experts_gb_cap >= 0.0) {
            budget = std::min(budget, g.vram_experts_gb_cap * 1073741824.0);
        }
        if (g.h_trunk_mapped != nullptr) {
            budget = 0.0;  // 4-6 GB discrete GPU with host-mapped trunk: clean 0 VRAM expert slots
        }
        const uint64_t sec4_al = (g.sec4_bytes + 4095) & ~4095ull;
        bool loaded_full = false;
        if (g.peer_devs.empty() && budget >= (double)sec4_al) {
#if !HY4_CUDA
            if (gpu_is_uma()) {
                uint8_t* hp = nullptr;
                if (hip_uma_alloc_or_malloc(&g.d_sec4, &hp, sec4_al, uma_mapped)) {
                    if (hp) {
                        read_file_parallel(path, h.sections[4].file_offset, g.sec4_bytes, hp, &g.t_load_experts,
                                           g.uma_noncoherent_used ? "experts(uma-noncoherent)" : "experts(uma-coherent)");
                        if (g.uma_noncoherent_used) {
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            HCK(hipDeviceSynchronize());
                        }
                        g.h_arena = hp;
                    } else {
                        stream_to_device(path, h.sections[4].file_offset, g.sec4_bytes, g.d_sec4, &g.t_load_experts, "experts");
                    }
                    loaded_full = true;
                }
            } else {
                if (hipMalloc((void**)&g.d_sec4, sec4_al) == hipSuccess) {
                    stream_to_device(path, h.sections[4].file_offset, g.sec4_bytes, g.d_sec4, &g.t_load_experts, "experts");
                    loaded_full = true;
                } else {
                    (void)hipGetLastError();
                    fprintf(stderr, "[load] full expert hipMalloc (%.2f GB) failed; falling back to tiered loading\n", sec4_al / 1e9);
                    size_t fr2 = 0, tot2 = 0;
                    gpu_mem_avail(fr2, tot2);
                    budget = (double)fr2 - reserve_gb * 1073741824.0;
                }
            }
#else
            if (uma_mapped) {
                void* hp = nullptr;
                if (hipHostMalloc(&hp, sec4_al, hipHostMallocMapped) == hipSuccess) {
                    read_file_parallel(path, h.sections[4].file_offset, g.sec4_bytes, (uint8_t*)hp, &g.t_load_experts, "experts(uma-mapped)");
                    HCK(hipHostGetDevicePointer((void**)&g.d_sec4, hp, 0));
                    g.h_arena = (uint8_t*)hp;
                    loaded_full = true;
                } else {
                    (void)hipGetLastError();
                }
            } else {
                if (hipMalloc((void**)&g.d_sec4, sec4_al) == hipSuccess) {
                    stream_to_device(path, h.sections[4].file_offset, g.sec4_bytes, g.d_sec4, &g.t_load_experts, "experts");
                    loaded_full = true;
                } else {
                    (void)hipGetLastError();
                    fprintf(stderr, "[load] full expert cudaMalloc (%.2f GB) failed; falling back to tiered loading\n", sec4_al / 1e9);
                    size_t fr2 = 0, tot2 = 0;
                    HCK(gpu_mem_info(&fr2, &tot2));
                    budget = (double)fr2 - reserve_gb * 1073741824.0;
                }
            }
#endif
        }
        if (!loaded_full) {
            // host-resident experts: pinned + read by the GPU (needs the RAM) or computed by the CPU. HY4_CPU_EXPERTS=1/0 forces;
            // default: CPU when they would use > 45% of RAM (or > 25% / > 12 GB on Windows WDDM) or the CPU has AVX-512 VBMI+VNNI.
            bool cpu_mode = false;
            {
                double host_gb = (g.sec4_bytes - std::max(0.0, std::min(budget, (double)g.sec4_bytes))) / 1e9, mem_gb = host_mem_gb();
#ifdef _WIN32
                const bool default_cpu = (host_gb > 0.25 * mem_gb || host_gb > 12.0 || host_cpu_fast());
#else
                const bool default_cpu = (host_gb > 0.45 * mem_gb || host_cpu_fast());
#endif
                cpu_mode = getenv("HY4_CPU_EXPERTS") ? atoi(getenv("HY4_CPU_EXPERTS")) != 0 : default_cpu;
            }
            if (!load_experts_tiered(g, path, budget < 0 ? 0 : (size_t)budget, cpu_mode, err)) {
                fprintf(stderr, "experts: %s\n", err.c_str());
                return false;
            }
        }
    }
    fprintf(stderr, "[load] done: trunk %.2f GB in %.1f s, experts %.2f GB in %.1f s\n", g.trunk_bytes / 1e9, g.t_load_trunk, g.sec4_bytes / 1e9, g.t_load_experts);
    return true;
}

// Overlay distilled DFly2 weights directly into `g.d_trunk` (never touches target model weights).
// Supports BOTH flat override formats: `DFLYOVR1` (uint16 nlen, uint64 blen, name, payload) and `DFOV0001` (uint32 nlen, name, uint64 blen, payload).
inline bool load_dfly_override(GpuModel& g, const std::string& path, std::string& err) {
    if (path.empty()) return true;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open dfly-override: " + path; return false; }
    char magic[8] = {};
    uint32_t count = 0;
    if (fread(magic, 1, 8, f) != 8 || fread(&count, 4, 1, f) != 1 || count == 0 || count > 2048) {
        fclose(f);
        err = "invalid dfly-override header (expected DFLYOVR1 or DFOV0001): " + path;
        return false;
    }
    const bool is_v1 = (std::memcmp(magic, "DFLYOVR1", 8) == 0);
    const bool is_dfov = (std::memcmp(magic, "DFOV0001", 8) == 0);
    if (!is_v1 && !is_dfov) {
        fclose(f);
        err = "invalid dfly-override magic (expected DFLYOVR1 or DFOV0001): " + path;
        return false;
    }
    double t0 = now_s();
    size_t applied = 0, total_bytes = 0;
    std::vector<uint8_t> buf;
    for (uint32_t i = 0; i < count; ++i) {
        std::string name;
        uint64_t blen = 0;
        if (is_v1) {
            uint16_t nlen = 0;
            if (fread(&nlen, 2, 1, f) != 1 || fread(&blen, 8, 1, f) != 1 || nlen == 0 || nlen > 1024) { fclose(f); err = "truncated DFLYOVR1 entry"; return false; }
            name.resize(nlen);
            if (fread(&name[0], 1, nlen, f) != nlen) { fclose(f); err = "truncated DFLYOVR1 name"; return false; }
        } else {
            uint32_t nlen = 0;
            if (fread(&nlen, 4, 1, f) != 1 || nlen == 0 || nlen > 1024) { fclose(f); err = "bad DFOV0001 name length"; return false; }
            name.resize(nlen);
            if (fread(&name[0], 1, nlen, f) != nlen || fread(&blen, 8, 1, f) != 1) { fclose(f); err = "truncated DFOV0001 entry"; return false; }
        }
        if (name.rfind("model.dfly_layers.", 0) != 0) {
            fclose(f);
            err = "refusing non-dfly tensor in override: " + name;
            return false;
        }
        buf.resize((size_t)blen);
        if (fread(buf.data(), 1, (size_t)blen, f) != (size_t)blen) { fclose(f); err = "truncated dfly-override payload for " + name; return false; }
        auto it = g.man.T.find(name);
        if (it == g.man.T.end()) {
            fclose(f);
            err = "dfly-override tensor not in manifest: " + name;
            return false;
        }
        if (it->second.bytes != blen) {
            fclose(f);
            err = "dfly-override byte mismatch for " + name + " (" + std::to_string(blen) + " vs " + std::to_string(it->second.bytes) + ")";
            return false;
        }
        HCK(hipMemcpy(g.d_trunk + it->second.off, buf.data(), (size_t)blen, hipMemcpyHostToDevice));
        ++applied;
        total_bytes += (size_t)blen;
    }
    fclose(f);
    fprintf(stderr, "[dfly-override] applied %zu/%u tensors (%.2f MB, %s) from %s in %.2f s\n",
            applied, count, total_bytes / 1e6, is_v1 ? "DFLYOVR1" : "DFOV0001", path.c_str(), now_s() - t0);
    return applied > 0;
}
inline bool apply_dfly_override(GpuModel& g, const std::string& path, std::string& err) { return load_dfly_override(g, path, err); }

}  // namespace hy4
