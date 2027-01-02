// =============================================================================
// engine/src/nemochonk/metal/nc_engine.mm
//
// NemoChonk-Nano-95B-A7B Apple Silicon Metal engine (`strata-nemochonk-metal`).
//   - `.strata v1.2/v3.1` pack mapped zero-copy (mmap -> newBufferWithBytesNoCopy, MTLStorageModeShared)
//   - 44-block forward: WideResidual, GDP P=3, NoPE Sparse-MQA + DSA top-2048, Latent-768 ShortcutMoE
//   - greedy decode, per-position top-64 logits dump for golden / KL checks
// =============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <map>
#include <pthread.h>
#include <mutex>
#include <random>
#include <sstream>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "strata/nemochonk/nemochonk_file.hpp"
#include "ncx_pack.hpp"
#include "ncx_vision.hpp"
#include "ncx_vision_cpu.hpp"
#include "nc_vision_metal.inc"

namespace iqtab {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.0.0"
#endif

namespace {

using namespace strata::nemochonk;
using Clock = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// GGUF & lossless repacked Metal kernel codec IDs (must match nc_kernels.metal)
enum : uint32_t {
    MC_IQ1_S      = 31,
    MC_IQ1_M      = 32,
    MC_IQ2_XXS    = 33,
    MC_IQ2_XS     = 34,
    MC_IQ2_S      = 35,
    MC_IQ3_XXS    = 36,
    MC_IQ3_S      = 37,
    MC_IQ4_XS     = 38,
    MC_Q4_K       = 39,
    MC_Q8_0       = 40,
    MC_RP_Q2      = 42,
    MC_RP_Q3      = 43,
    MC_RP_Q4_3S   = 44,
    MC_RP_Q4_3XXS = 45,
    MC_RP_Q8_0    = 46,
    MC_MXFP4      = 47,
    MC_BF16       = 100,
    MC_F32        = 101,
};

struct HostDeviceIqTables {
    uint64_t iq1s_grid[2048];
    uint64_t iq2s_grid[1024];
    uint64_t iq2xs_grid[512];
    uint64_t iq2xxs_grid[256];
    uint32_t iq3s_grid[512];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
    uint8_t  kmask_iq2xs[8];
    uint8_t  pad[8];
};
static_assert(sizeof(HostDeviceIqTables) == 33952, "HostDeviceIqTables layout mismatch");

static uint32_t gguf_type_to_metal_code(uint32_t gt) {
    switch (gt) {
        case 0:  return MC_F32;
        case 8:  return MC_Q8_0;
        case 12: return MC_Q4_K;
        case 16: return MC_IQ2_XXS;
        case 17: return MC_IQ2_XS;
        case 18: return MC_IQ3_XXS;
        case 19: return MC_IQ1_S;
        case 21: return MC_IQ3_S;
        case 22: return MC_IQ2_S;
        case 23: return MC_IQ4_XS;
        case 29: return MC_IQ1_M;
        case 30: return MC_BF16;
        case 39: return MC_MXFP4;
        default: return 0;
    }
}

static uint32_t metal_code_sbb(uint32_t c) {
    switch (c) {
        case MC_IQ1_S:      return 50;
        case MC_IQ1_M:      return 56;
        case MC_IQ2_XXS:    return 66;
        case MC_IQ2_XS:     return 74;
        case MC_IQ2_S:      return 82;
        case MC_IQ3_XXS:    return 98;
        case MC_IQ3_S:      return 110;
        case MC_IQ4_XS:     return 136;
        case MC_Q4_K:       return 144;
        case MC_Q8_0:       return 272;
        case MC_RP_Q2:      return 80;
        case MC_RP_Q3:      return 108;
        case MC_RP_Q4_3S:   return 136;
        case MC_RP_Q4_3XXS: return 136;
        case MC_RP_Q8_0:    return 272;
        case MC_MXFP4:      return 136;
        default:            return 0;
    }
}

static uint64_t metal_matrix_bytes(uint32_t c, uint64_t rows, uint64_t cols) {
    if (c == MC_F32)  return rows * cols * 4ull;
    if (c == MC_BF16) return rows * cols * 2ull;
    if (c == MC_Q8_0) return rows * (cols / 32ull) * 34ull;
    const uint32_t sbb = metal_code_sbb(c);
    return sbb ? rows * (cols / 256ull) * uint64_t(sbb) : 0ull;
}

static uint32_t repack_target_code(uint32_t c) {
    switch (c) {
        case MC_IQ1_S:
        case MC_IQ1_M:   return MC_RP_Q2;
        case MC_IQ2_XXS:
        case MC_IQ2_XS:
        case MC_IQ2_S:   return MC_RP_Q3;
        case MC_IQ3_S:   return MC_RP_Q4_3S;
        case MC_IQ3_XXS: return MC_RP_Q4_3XXS;
        case MC_Q8_0:    return MC_RP_Q8_0;
        default:         return 0;
    }
}

static int repack_priority(uint32_t c) {
    switch (c) {
        case MC_IQ1_S:   return 650;
        case MC_IQ1_M:   return 600;
        case MC_IQ2_XXS: return 500;
        case MC_IQ2_XS:  return 450;
        case MC_IQ2_S:   return 400;
        case MC_IQ3_XXS: return 350;
        case MC_IQ3_S:   return 300;
        default:         return 0;
    }
}

static bool is_gguf_fast_code(uint32_t c) {
    return (c >= MC_IQ4_XS && c <= MC_Q8_0) || (c >= MC_RP_Q2 && c <= MC_RP_Q8_0) || c == MC_BF16 || c == MC_F32;
}

static bool is_rp_exp_code(uint32_t c) {
    return c >= MC_RP_Q2 && c <= MC_RP_Q4_3XXS;
}

static uint32_t rd32_le(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64_le(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }

struct Tensor {
    uint64_t off = 0;  // within section 1
    uint32_t rows = 0, cols = 0;
    uint32_t code = 0;  // kernel code (3,4,6,7,8,9, 32..45 GGUF/RP, 100 = bf16, 101 = f32)
    bool fwht = false;
    bool ok = false;
};

struct GemvP {
    uint32_t rows, K, ldx, ldy, M, acc, code, pad;
};
struct ExpertP {
    uint32_t stage, moe_slot, nwork, pad;
};
struct ExpertGpuDesc {
    uint64_t w1_addr;
    uint64_t w2_addr;
    uint32_t w1_code;
    uint32_t w2_code;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(ExpertGpuDesc) == 32, "ExpertGpuDesc layout");

static uint32_t kernel_code(uint8_t id) {
    switch (id) {
        case CODEC_S3_K: return 3;
        case CODEC_S4_K: return 4;
        case CODEC_S6_K: return 6;
        case CODEC_S2_E8P: return 7;
        case CODEC_S8_K: return 8;
        case CODEC_MXFP4: return 9;
        case CODEC_BF16: return 100;
        case CODEC_F32: return 101;
        default: return 0;
    }
}

struct ExpertArena {
    struct Src { int fd; uint64_t off; uint64_t len; };
    struct Cut { uint64_t seq; uint32_t moe, tokens; };
    static constexpr double kHalfLifeTokens = 512.0;
    static constexpr int kReadThreads = 16;
    static constexpr double kSpinSeconds = 0.004;
    bool on = false;
    uint32_t nslots = 0;
    uint64_t w1_bytes = 0, w2_bytes = 0, w2_off = 0, slot_bytes = 0, chunk_slots = 0;
    std::vector<id<MTLBuffer>> chunks;
    std::vector<Src> src;
    std::vector<int32_t> slot_of, owner;
    std::vector<double> heat;
    std::vector<uint32_t> stamp;
    uint32_t cur_stamp = 0;
    double gain = 1.0;
    ExpertGpuDesc* dir = nullptr;
    const int32_t* picks = nullptr;
    id<MTLSharedEvent> ev = nil;
    uint64_t seq = 0;
    std::deque<Cut> cuts;
    std::mutex m;
    std::condition_variable cv;
    dispatch_queue_t io = nil;
    uint64_t hits = 0, lookups = 0, reads = 0;
    double read_s = 0.0;

    void start(id<MTLDevice> dev) {
        ev = [dev newSharedEvent];
        io = dispatch_queue_create("strata.experts", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0));
        std::thread([this]() { serve(); }).detach();
    }
    void push(uint32_t moe, uint32_t tokens) {
        std::lock_guard<std::mutex> g(m);
        cuts.push_back({seq - 1, moe, tokens});
        cv.notify_one();
    }
    void serve() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        for (;;) {
            Cut c;
            {
                std::unique_lock<std::mutex> g(m);
                cv.wait(g, [&] { return !cuts.empty(); });
                c = cuts.front();
                cuts.pop_front();
            }
            const double t0 = now_s();
            while (ev.signaledValue < c.seq) {
                if (now_s() - t0 > kSpinSeconds) { while (![ev waitUntilSignaledValue:c.seq timeoutMS:1000]) {} break; }
            }
            fill(c.moe, c.tokens);
            ev.signaledValue = c.seq + 1;
        }
    }
    void drop_chunk() {
        if (chunks.empty()) return;
        const uint32_t keep = uint32_t((chunks.size() - 1) * chunk_slots);
        for (uint32_t s = keep; s < nslots; ++s)
            if (owner[s] >= 0) slot_of[size_t(owner[s])] = -1;
        owner.resize(keep);
        nslots = keep;
        chunks.pop_back();
    }
    void add_chunk(id<MTLBuffer> b, uint32_t added_slots) {
        if (!b || added_slots == 0u) return;
        chunks.push_back(b);
        owner.resize(size_t(nslots) + size_t(added_slots), -1);
        nslots += added_slots;
    }
    void fill(uint32_t moe, uint32_t tokens) {
        ++cur_stamp;
        if (moe == 0) {
            gain *= std::exp2(double(tokens) / kHalfLifeTokens);
            if (gain > 1e100) { for (double& h : heat) h /= gain; gain = 1.0; }
        }
        std::vector<uint32_t> miss;
        const uint32_t n = tokens * 10u;
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t pk = picks[i];
            if (pk < 0 || pk >= 512) {
                fprintf(stderr, "invalid expert pick %d at moe %u (tokens %u)\n", pk, moe, tokens);
                exit(5);
            }
            const uint32_t e = moe * 512u + uint32_t(pk);
            heat[e] += gain;
            if (stamp[e] == cur_stamp) continue;
            stamp[e] = cur_stamp;
            ++lookups;
            if (slot_of[e] >= 0) ++hits;
            else miss.push_back(e);
        }
        if (miss.empty()) return;
        const double t0 = now_s();
        std::vector<uint32_t> victims;
        victims.reserve(nslots);
        for (uint32_t s = 0; s < nslots; ++s)
            if (owner[s] < 0 || stamp[size_t(owner[s])] != cur_stamp) victims.push_back(s);
        if (victims.size() < miss.size()) {
            fprintf(stderr, "expert arena too small: %zu misses vs %zu victims (nslots=%u)\n", miss.size(), victims.size(), nslots);
            exit(5);
        }
        auto cold = [&](uint32_t a, uint32_t b) {
            const double ha = owner[a] < 0 ? -1.0 : heat[size_t(owner[a])], hb = owner[b] < 0 ? -1.0 : heat[size_t(owner[b])];
            return ha < hb;
        };
        if (victims.size() > miss.size()) std::nth_element(victims.begin(), victims.begin() + long(miss.size()), victims.end(), cold);
        for (size_t i = 0; i < miss.size(); ++i) {
            const uint32_t s = victims[i];
            if (owner[s] >= 0) slot_of[size_t(owner[s])] = -1;
            owner[s] = int32_t(miss[i]);
            slot_of[miss[i]] = int32_t(s);
        }
        std::atomic<bool> ok{true};
        std::atomic<size_t> next{0};
        const size_t jobs = miss.size() * 2;
        const uint32_t* ms = miss.data();
        std::atomic<bool>* okp = &ok;
        std::atomic<size_t>* nextp = &next;
        dispatch_apply(std::min<size_t>(jobs, kReadThreads), io, ^(size_t) {
            for (size_t j; (j = nextp->fetch_add(1)) < jobs;) {
                const uint32_t e = ms[j / 2];
                const uint32_t s = uint32_t(slot_of[e]);
                uint8_t* dst = (uint8_t*)[chunks[s / chunk_slots] contents] + (s % chunk_slots) * slot_bytes + ((j & 1) ? w2_off : 0ull);
                const Src& r = src[size_t(e) * 2 + (j & 1)];
                uint64_t left = r.len, at = r.off;
                while (left > 0) {
                    const ssize_t got = pread(r.fd, dst, size_t(left), off_t(at));
                    if (got <= 0) {
                        if (got < 0 && errno == EINTR) continue;
                        fprintf(stderr, "pread failed: e=%u s=%u at=%llu left=%llu errno=%d (%s)\n", e, s, (unsigned long long)at, (unsigned long long)left, errno, strerror(errno));
                        okp->store(false);
                        return;
                    }
                    dst += got; at += uint64_t(got); left -= uint64_t(got);
                }
            }
        });
        if (!ok) { fprintf(stderr, "reading an expert from the model file failed\n"); exit(5); }
        for (uint32_t e : miss) {
            const uint32_t s = uint32_t(slot_of[e]);
            const uint64_t a = [chunks[s / chunk_slots] gpuAddress] + (s % chunk_slots) * slot_bytes;
            dir[e].w1_addr = a;
            dir[e].w2_addr = a + w2_off;
        }
        reads += miss.size();
        read_s += now_s() - t0;
    }
};

struct Engine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    std::map<std::string, id<MTLComputePipelineState>> pso;
    std::unordered_map<const char*, id<MTLComputePipelineState>> pso_ptr;

    NemoChonkPackReader reader;
    uint8_t* map = nullptr;
    size_t map_len = 0;
    struct Shard { uint64_t base, len; int fd; };
    std::vector<Shard> shards;
    const Shard& shard_of(uint64_t off) const {
        size_t i = shards.size() - 1;
        while (i > 0 && off < shards[i].base) --i;
        return shards[i];
    }
    ExpertArena xa;
    uint32_t arena_mib = 0;
    id<MTLBuffer> sec1 = nil, sec3 = nil;
    std::vector<id<MTLBuffer>> sec4_chunks;
    uint64_t sec1_off = 0;
    std::map<std::string, Tensor> tens;
    std::vector<uint32_t> moe_w1_code, moe_w2_code;
    static const char* gguf_exp_fused_k(uint32_t code) {
        switch (code) {
            case MC_IQ1_S: return "nc_moe_fused_iq1s";
            case MC_IQ1_M: return "nc_moe_fused_iq1m";
            case MC_IQ2_XXS: return "nc_moe_fused_iq2xxs";
            case MC_IQ2_XS: return "nc_moe_fused_iq2xs";
            case MC_IQ2_S: return "nc_moe_fused_iq2s";
            case MC_IQ3_XXS: return "nc_moe_fused_iq3xxs";
            case MC_IQ3_S: return "nc_moe_fused_iq3s";
            case MC_IQ4_XS: return "nc_moe_fused_iq4xs";
            case MC_MXFP4: return "nc_moe_fused_mxfp4";
            default: return nullptr;
        }
    }
    static const char* gguf_exp_dedup_k(uint32_t code) {
        switch (code) {
            case MC_IQ1_S: return "nc_moe_fused_dedup_iq1s";
            case MC_IQ1_M: return "nc_moe_fused_dedup_iq1m";
            case MC_IQ2_XXS: return "nc_moe_fused_dedup_iq2xxs";
            case MC_IQ2_XS: return "nc_moe_fused_dedup_iq2xs";
            case MC_IQ2_S: return "nc_moe_fused_dedup_iq2s";
            case MC_IQ3_XXS: return "nc_moe_fused_dedup_iq3xxs";
            case MC_IQ3_S: return "nc_moe_fused_dedup_iq3s";
            case MC_IQ4_XS: return "nc_moe_fused_dedup_iq4xs";
            case MC_MXFP4: return "nc_moe_fused_dedup_mxfp4";
            default: return nullptr;
        }
    }
    static const char* gguf_exp_mpp_k(uint32_t code, uint32_t ts, bool act_out_h, bool half_in) {
        const bool t64 = (ts == 64u);
        if (act_out_h) {
            switch (code) {
                case MC_IQ1_S:   return t64 ? "nc_expert_gemm_mpp_iq1s_64_acth"   : "nc_expert_gemm_mpp_iq1s_32_acth";
                case MC_IQ1_M:   return t64 ? "nc_expert_gemm_mpp_iq1m_64_acth"   : "nc_expert_gemm_mpp_iq1m_32_acth";
                case MC_IQ2_XXS: return t64 ? "nc_expert_gemm_mpp_iq2xxs_64_acth" : "nc_expert_gemm_mpp_iq2xxs_32_acth";
                case MC_IQ2_XS:  return t64 ? "nc_expert_gemm_mpp_iq2xs_64_acth"  : "nc_expert_gemm_mpp_iq2xs_32_acth";
                case MC_IQ2_S:   return t64 ? "nc_expert_gemm_mpp_iq2s_64_acth"   : "nc_expert_gemm_mpp_iq2s_32_acth";
                case MC_IQ3_XXS: return t64 ? "nc_expert_gemm_mpp_iq3xxs_64_acth" : "nc_expert_gemm_mpp_iq3xxs_32_acth";
                case MC_IQ3_S:   return t64 ? "nc_expert_gemm_mpp_iq3s_64_acth"   : "nc_expert_gemm_mpp_iq3s_32_acth";
                case MC_IQ4_XS:  return t64 ? "nc_expert_gemm_mpp_iq4xs_64_acth"  : "nc_expert_gemm_mpp_iq4xs_32_acth";
                case MC_MXFP4:   return t64 ? "nc_expert_gemm_mpp_mxfp4_64_acth"  : "nc_expert_gemm_mpp_mxfp4_32_acth";
                default: return nullptr;
            }
        }
        if (half_in) {
            switch (code) {
                case MC_IQ1_S:   return t64 ? "nc_expert_gemm_mpp_iq1s_64h"   : "nc_expert_gemm_mpp_iq1s_32h";
                case MC_IQ1_M:   return t64 ? "nc_expert_gemm_mpp_iq1m_64h"   : "nc_expert_gemm_mpp_iq1m_32h";
                case MC_IQ2_XXS: return t64 ? "nc_expert_gemm_mpp_iq2xxs_64h" : "nc_expert_gemm_mpp_iq2xxs_32h";
                case MC_IQ2_XS:  return t64 ? "nc_expert_gemm_mpp_iq2xs_64h"  : "nc_expert_gemm_mpp_iq2xs_32h";
                case MC_IQ2_S:   return t64 ? "nc_expert_gemm_mpp_iq2s_64h"   : "nc_expert_gemm_mpp_iq2s_32h";
                case MC_IQ3_XXS: return t64 ? "nc_expert_gemm_mpp_iq3xxs_64h" : "nc_expert_gemm_mpp_iq3xxs_32h";
                case MC_IQ3_S:   return t64 ? "nc_expert_gemm_mpp_iq3s_64h"   : "nc_expert_gemm_mpp_iq3s_32h";
                case MC_IQ4_XS:  return t64 ? "nc_expert_gemm_mpp_iq4xs_64h"  : "nc_expert_gemm_mpp_iq4xs_32h";
                case MC_MXFP4:   return t64 ? "nc_expert_gemm_mpp_mxfp4_64h"  : "nc_expert_gemm_mpp_mxfp4_32h";
                default: return nullptr;
            }
        }
        return nullptr;
    }
    std::vector<int> lids;
    std::map<int, int> moe_slot;
    uint64_t e8p_off = 0;
    id<MTLResidencySet> resset = nil;
    bool is_gguf = false;
    bool all_exp_repacked = false;
    bool all_trunk_fast = false;
    id<MTLBuffer> ONES768 = nil;

    // scratch
    static constexpr uint32_t kKvResidentMinCells = 4096u;  // 2x DSA top-k (2048) verify window floor
    uint32_t TMAX = getenv("NC_TMAX") ? uint32_t(atoi(getenv("NC_TMAX"))) : 4096u;
    uint32_t maxctx = 32768;
    uint32_t scores_bq = 256u;
    uint64_t est_base_bytes = 0;
    bool tight_ws = false;
    int kv_resident_arg = -1;       // -1 = auto, 0 = force eager full maxctx, >0 = bounded resident cells
    int kv_grow_arg = -1;           // -1 = auto, 0 = force off (--no-kv-grow), 1 = force lazy growth (--kv-grow)
    bool kv_lazy = false;           // true when lazy grow-on-demand + shrink-on-reset KV is active
    uint32_t kv_resident_cells = 0; // bounded active/initial KV pool cells when kv_lazy is true
    uint32_t kv_cap = 0;            // currently allocated KV & SCORES capacity in cells (<= maxctx)
    uint32_t kv_peak_cap = 0;       // peak allocated KV capacity observed
    uint32_t kv_grow_count = 0;     // number of lazy growth expansions
    uint32_t kv_shrink_count = 0;   // number of shrink-on-reset reclamations
    bool kv_pinned_in_resset = false;
    bool resset_committed = false;
    const char* kv_plan_reason = "full KV";
    std::vector<int> dsa_lids;

    // ---- GPU Keep-Alive (ported from engine/metal/src/mtl_rt.mm #6078) ----
    // Prevents macOS from dropping GPU allocation wiring after ~1-5s idle between serve turns (+475 ms TTFT stall).
    std::atomic<double> last_commit{0.0};
    std::atomic<bool> ka_stop{false};
    std::thread ka_thr;
    std::mutex ka_mu;
    std::mutex ka_buf_mu;
    std::vector<id<MTLBuffer>> ka_bufs;

    static double up_s() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9; }
    void touch_commit() { last_commit.store(up_s(), std::memory_order_relaxed); }
    void track_buf(id<MTLBuffer> b) {
        if (!b) return;
        std::lock_guard<std::mutex> lk(ka_buf_mu);
        ka_bufs.push_back(b);
    }
    void untrack_buf(id<MTLBuffer> b) {
        if (!b) return;
        std::lock_guard<std::mutex> lk(ka_buf_mu);
        ka_bufs.erase(std::remove(ka_bufs.begin(), ka_bufs.end(), b), ka_bufs.end());
    }
    static uint64_t available_bytes() {
        vm_statistics64_data_t v {};
        mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) != KERN_SUCCESS) return 0;
        // #10944: HOST_VM_INFO64 counts speculative file pages in free_count; count them once.
        const uint64_t ext = uint64_t(v.external_page_count);
        const uint64_t spec = uint64_t(v.speculative_count);
        const uint64_t other_file = ext - std::min(ext, spec);
        return (uint64_t(v.free_count) + uint64_t(v.purgeable_count) + std::min<uint64_t>(uint64_t(v.inactive_count), other_file)) * uint64_t(getpagesize());
    }
    void stream_cut(uint32_t moe, uint32_t T) {
        if (!xa.on) return;
        [E endEncoding];
        xa.seq += 2;
        [cur_cb encodeSignalEvent:xa.ev value:xa.seq - 1];
        [cur_cb encodeWaitForEvent:xa.ev value:xa.seq];
        E = new_encoder();
        xa.push(moe, T);
    }
    static bool under_pressure() {
        int lvl = 0;
        size_t len = sizeof(lvl);
        return sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &len, nullptr, 0) == 0 && lvl > 1;
    }
    void start_keepalive() {
        if (ka_thr.joinable()) return;
        const char* e = getenv("STRATA_METAL_KEEPALIVE_MS");
        const double ms = (e && *e) ? atof(e) : 250.0;
        if (!(ms > 0.0)) return;
        const char* w = getenv("STRATA_METAL_KEEPALIVE_WINDOW_S");
        const double win = (w && *w) ? atof(w) : 120.0;
        if (!(win > 0.0)) return;
        NSError* ne = nil;
        id<MTLLibrary> l = [dev newLibraryWithSource:@"kernel void strata_keepalive(device uint* b [[buffer(0)]]) { b[0] += 1u; }"
                                             options:nil error:&ne];
        id<MTLFunction> f = l ? [l newFunctionWithName:@"strata_keepalive"] : nil;
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&ne] : nil;
        id<MTLBuffer> one = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!p || !one) {
            fprintf(stderr, "[metal] GPU keep-alive kernel did not build; keep-alive off\n");
            return;
        }
        ka_stop.store(false, std::memory_order_relaxed);
        touch_commit();
        id<MTLCommandQueue> qq = q;
        ka_thr = std::thread([this, ms, win, p, one, qq]() {
            while (!ka_stop.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::microseconds((long long)(ms * 1000.0)));
                if (ka_stop.load(std::memory_order_relaxed)) break;
                const double idle = up_s() - last_commit.load(std::memory_order_relaxed);
                if (idle * 1000.0 < ms || idle > win || under_pressure()) continue;
                @autoreleasepool {
                    std::lock_guard<std::mutex> lk_ka(ka_mu);
                    if (ka_stop.load(std::memory_order_relaxed)) break;
                    std::vector<id<MTLResource>> res;
                    {
                        std::lock_guard<std::mutex> lk(ka_buf_mu);
                        res.reserve(ka_bufs.size());
                        for (id<MTLBuffer> x : ka_bufs) if (x) res.push_back(x);
                    }
                    id<MTLCommandBuffer> cb = [qq commandBuffer];
                    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                    [en setComputePipelineState:p];
                    [en setBuffer:one offset:0 atIndex:0];
                    if (!res.empty()) {
                        [en useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
                    }
                    [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [en endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
        });
        fprintf(stderr, "[metal] GPU keep-alive ON every %.0f ms for %.0f s (STRATA_METAL_KEEPALIVE_MS=0 disables)\n", ms, win);
    }
    void stop_keepalive() {
        ka_stop.store(true, std::memory_order_relaxed);
        if (ka_thr.joinable()) ka_thr.join();
    }
    ~Engine() { stop_keepalive(); }

    static uint64_t proc_phys_footprint_bytes() {
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
            return uint64_t(info.phys_footprint);
        }
        return 0ull;
    }
    static uint64_t proc_rss_bytes() {
        mach_task_basic_info_data_t info{};
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
            return uint64_t(info.resident_size);
        }
        return 0ull;
    }
    static uint32_t compute_scores_bq(uint32_t tmax, uint32_t cap) {
        const uint64_t max_q_for_256m = (256ull << 20) / std::max<uint64_t>(1ull, uint64_t(cap) * 4ull);
        return uint32_t(std::max<uint64_t>(1ull, std::min<uint64_t>({uint64_t(tmax), 256ull, max_q_for_256m})));
    }
    uint64_t kv_cache_alloc_bytes() const {
        uint64_t sum = 0;
        for (const auto& kv : kc) if (kv.second) sum += uint64_t([kv.second length]);
        for (const auto& kv : vc) if (kv.second) sum += uint64_t([kv.second length]);
        for (const auto& kv : ikc) if (kv.second) sum += uint64_t([kv.second length]);
        return sum;
    }
    uint64_t scores_alloc_bytes() const {
        return SCORES ? uint64_t([SCORES length]) : 0ull;
    }
    uint64_t kv_total_alloc_bytes() const {
        return kv_cache_alloc_bytes() + scores_alloc_bytes();
    }
    bool kv_q8 = false;
    uint64_t kv_row_bytes(uint32_t n) const { return kv_q8 ? uint64_t(n + n / 16u) : uint64_t(n) * 2ull; }
    uint64_t est_kv_plus_scores_bytes(uint32_t cap) const {
        const uint64_t n_dsa = dsa_lids.empty() ? 8ull : uint64_t(dsa_lids.size());
        const uint64_t kv_b = uint64_t(cap) * n_dsa * (2ull * kv_row_bytes(256) + kv_row_bytes(128));
        const uint64_t sc_b = uint64_t(compute_scores_bq(TMAX, cap)) * uint64_t(cap) * 4ull;
        return kv_b + sc_b;
    }
    void log_kv_startup() const {
        const uint64_t cur_tot = kv_total_alloc_bytes();
        const uint64_t cur_kv = kv_cache_alloc_bytes();
        const uint64_t cur_sc = scores_alloc_bytes();
        const uint64_t full_tot = est_kv_plus_scores_bytes(maxctx);
        const uint64_t saved = (full_tot > cur_tot) ? (full_tot - cur_tot) : 0ull;
        fprintf(stderr,
                "[nc-metal] kv-resident=%u (%s, kv=%s, maxctx=%u, kv_cap=%u, kv_alloc=%.1f MiB [kv=%.1f + scores=%.1f], "
                "full=%.1f MiB, saved=%.1f MiB, metal_alloc=%.1f MiB, footprint=%.1f MiB, rss=%.1f MiB)\n",
                kv_lazy ? kv_resident_cells : 0u, kv_plan_reason, kv_q8 ? "q8_0" : "fp16", maxctx, kv_cap,
                double(cur_tot) / 1048576.0, double(cur_kv) / 1048576.0, double(cur_sc) / 1048576.0,
                double(full_tot) / 1048576.0, double(saved) / 1048576.0,
                double([dev currentAllocatedSize]) / 1048576.0,
                double(proc_phys_footprint_bytes()) / 1048576.0,
                double(proc_rss_bytes()) / 1048576.0);
    }

    void plan_kv_mode(uint64_t model_bytes) {
        const uint64_t ws = effective_ws_bytes();
        int kr = kv_resident_arg;
        if (kr < 0) {
            if (const char* e = getenv("NC_KV_RESIDENT")) kr = atoi(e);
            else if (const char* e2 = getenv("NCX_KV_RESIDENT")) kr = atoi(e2);
        }
        int kg = kv_grow_arg;
        if (kg < 0) {
            if (const char* e = getenv("NC_KV_GROW")) kg = (atoi(e) != 0) ? 1 : 0;
            else if (const char* e2 = getenv("NCX_KV_GROW")) kg = (atoi(e2) != 0) ? 1 : 0;
        }
        kv_lazy = false;
        kv_resident_cells = 0;
        kv_cap = maxctx;
        kv_plan_reason = "full KV";

        if (maxctx <= kKvResidentMinCells) {
            kv_plan_reason = "ctx <= 4096 (full KV)";
            return;
        }
        if (kr == 0) {
            if (kg > 0) {
                kv_lazy = true;
                kv_resident_cells = kKvResidentMinCells;
                kv_cap = kv_resident_cells;
                kv_plan_reason = "explicit (--kv-grow)";
            } else {
                kv_plan_reason = "disabled (--kv-resident 0)";
            }
            return;
        }
        if (kr > 0) {
            const uint32_t rounded = (uint32_t(kr) + 255u) & ~255u;
            const uint32_t cells = std::min<uint32_t>(maxctx, std::max<uint32_t>(kKvResidentMinCells, rounded));
            if (cells < maxctx) {
                kv_lazy = true;
                kv_resident_cells = cells;
                kv_cap = cells;
                kv_plan_reason = "explicit (--kv-resident)";
            } else {
                kv_resident_cells = maxctx;
                kv_cap = maxctx;
                kv_plan_reason = "resident >= ctx (full KV)";
            }
            return;
        }
        if (kg > 0) {
            kv_lazy = true;
            kv_resident_cells = kKvResidentMinCells;
            kv_cap = kv_resident_cells;
            kv_plan_reason = "explicit (--kv-grow)";
            return;
        }
        if (kg == 0) {
            kv_plan_reason = "disabled (--no-kv-grow)";
            return;
        }
        // Auto OOTB: engage bounded lazy KV on long contexts (>= 128K) or tight working set (> 85% ws)
        const uint64_t need_full = model_bytes + est_scratch_bytes(TMAX, maxctx) + est_kv_bytes(maxctx);
        const bool tight_full = (ws > 0 && need_full > (ws * 85ull) / 100ull);
        if (maxctx >= 131072u || tight_full) {
            uint32_t cells = (ws > 0 && ws < (64ull << 30)) ? 8192u : 16384u;
            if (tight_full && maxctx <= 16384u) cells = kKvResidentMinCells;
            cells = std::min<uint32_t>(maxctx, std::max<uint32_t>(kKvResidentMinCells, cells));
            if (cells < maxctx) {
                kv_lazy = true;
                kv_resident_cells = cells;
                kv_cap = cells;
                kv_plan_reason = tight_full ? "auto (tight UMA)" : "auto (long-ctx UMA)";
            }
        }
    }

    void apply_memory_guard(uint64_t model_bytes) {
        plan_kv_mode(model_bytes);
        const uint64_t ws = effective_ws_bytes();
        const bool tmax_env = getenv("NC_TMAX") != nullptr;
        const uint32_t plan_kv_cells = kv_lazy ? kv_resident_cells : maxctx;
        uint64_t need = model_bytes + est_scratch_bytes(TMAX, plan_kv_cells) + est_kv_bytes(plan_kv_cells);
        if (ws > 0 && !tmax_env && need > (ws * 90ull) / 100ull) {
            const uint32_t old_t = TMAX;
            const uint32_t steps[] = {1024u, 512u, 256u};
            for (uint32_t cand : steps) {
                if (cand >= TMAX) continue;
                TMAX = cand;
                need = model_bytes + est_scratch_bytes(TMAX, plan_kv_cells) + est_kv_bytes(plan_kv_cells);
                if (need <= (ws * 90ull) / 100ull) break;
            }
            if (TMAX < old_t) {
                fprintf(stderr, "[metal] working set %.2f GiB (model %.2f GiB): stepping down prefill chunk TMAX %u -> %u to fit memory\n",
                        double(ws) / double(1ull << 30), double(model_bytes) / double(1ull << 30), old_t, TMAX);
            }
        }
        if (!kv_lazy && ws > 0 && need > (ws * 96ull) / 100ull && maxctx > 8192u) {
            const uint32_t old_ctx = maxctx;
            while (maxctx > 8192u && need > (ws * 96ull) / 100ull) {
                maxctx = std::max<uint32_t>(8192u, maxctx / 2u);
                need = model_bytes + est_scratch_bytes(TMAX, maxctx) + est_kv_bytes(maxctx);
            }
            kv_cap = maxctx;
            if (maxctx < old_ctx) {
                fprintf(stderr, "[metal] working set %.2f GiB: stepping down context %u -> %u to avoid Metal OOM\n",
                        double(ws) / double(1ull << 30), old_ctx, maxctx);
            }
        }
        est_base_bytes = need;
        tight_ws = (ws > 0 && need > (ws * 90ull) / 100ull);
        if (tight_ws) {
            fprintf(stderr, "[metal] tight working set (est %.2f GiB vs %.2f GiB recommended): skipping eager residency-set pinning\n",
                    double(need) / double(1ull << 30), double(ws) / double(1ull << 30));
        }
    }

    uint64_t effective_ws_bytes() const {
        uint64_t ws = uint64_t([dev recommendedMaxWorkingSetSize]);
        if (const char* v = getenv("NC_MAX_WS_GIB")) {
            const double g = atof(v);
            if (g > 0.0) ws = uint64_t(g * double(1ull << 30));
        }
        return ws;
    }
    static uint64_t est_scratch_bytes(uint32_t T, uint32_t ctx) {
        const uint64_t t = uint64_t(T);
        // Dominant per-token scratch buffers in alloc_scratch + alloc_fast (~768 KiB/tok) + SCORES (<=256 MiB) + GDP state (~30 MiB)
        const uint64_t per_tok = (3ull * 3072 * 2 + 3072 * 5 + 18528 + 16896 + 24 * 128 * 4 + 1536 * 3 + 4096 * 3 + 512 * 3 +
                                  2048 + 10 * 4096 * 3 + 10 * 768 + 12288 * 2 + 4096 * 2 + 4736 + 1280) * 4ull +
                                 (10ull * 4096 * 2) * 2ull;
        const uint64_t max_q = (256ull << 20) / std::max<uint64_t>(1ull, uint64_t(ctx) * 4ull);
        const uint64_t bq = std::max<uint64_t>(1ull, std::min<uint64_t>({t, 256ull, max_q}));
        return t * per_tok + bq * uint64_t(ctx) * 4ull + (96ull << 20);
    }
    uint64_t est_kv_bytes(uint32_t ctx) const {
        return uint64_t(ctx) * 8ull * (2ull * kv_row_bytes(256) + kv_row_bytes(128));  // 8 DSA layers
    }
    id<MTLBuffer> Sa, Sb, X, XH, XS, PROJ, CO, QN, KN, BETA, DECAY, OG, U, UH, UPD;
    id<MTLBuffer> QB, KB, VB, IKR, QIN, QI, WI, SEL, SCORES, ATT, ATTH;
    id<MTLBuffer> RL, IDX, WGT, ZIN, ZINH, HQ, AQ, AHQ, YQ, ZN, HD, HDH, SH, SHH, XSH, ZNH;
    static std::string attn_pf(int lid) { return lid < 0 ? std::string("mtp_layers.0.attention.") : "layers." + std::to_string(lid) + ".attention."; }
    id<MTLBuffer> IDS, LOGITS, PV, PI, OUTTOK, MCNT, MCUR, MOFF, MMETA, MTILES, MORD;
    uint32_t gemm_min_m = 16; uint32_t force_bm = 0;
    bool skip_e = false, skip_g = false, skip_a = false, skip_m = false, skip_h = false; int skm = 0;
    uint32_t er = getenv("NC_ER") ? uint32_t(atoi(getenv("NC_ER"))) : 1u;  // rows per simdgroup of the generic expert GEMV (1, 2, 4)
    uint32_t fr1 = getenv("NC_FR1") ? uint32_t(atoi(getenv("NC_FR1"))) : 2u, fr2 = getenv("NC_FR2") ? uint32_t(atoi(getenv("NC_FR2"))) : 2u;  // routed rows per simdgroup in the fused MoE kernel (1 or 2)
    bool xs_fuse = getenv("NC_NOXS3") == nullptr, xs_ready = false;  // shortcut read of the next MoE block computed inside the previous write_read
    bool mv3_on = getenv("NC_MV3") != nullptr;  // opt-in (no gain measured): shared expert w1 inside the gate/down GEMV dispatch (fused path)
    uint32_t rb_mpp = getenv("NC_RB") ? uint32_t(atoi(getenv("NC_RB"))) : 64u;
    bool gs8 = getenv("NC_NOGS8") == nullptr;  // 8-lane-per-row gdp scan
    int fuse_wr = getenv("NC_FWR") ? atoi(getenv("NC_FWR")) : 0;  // prefill: wide write + next wide read + rotation in one kernel (the decode path's nc_write_read)
    bool half_act = getenv("NC_NOHALFACT") == nullptr;  // prefill: stage-1 activations stored in half for the tensor-op stage 2
    id<MTLBuffer> AQH = nil, AHQH = nil;
    bool s1gen = getenv("NC_S1OLD") == nullptr;  // stage 1 through the generic expert GEMV + act kernel (faster than the 1024-thread fused s1)
    bool fused_moe = getenv("NC_NOFUSED") == nullptr;  // T == 1: routed stage + shared matrix in one dispatch
    bool moe_nodedup = getenv("NC_MOE_NODEDUP") ? (atoi(getenv("NC_MOE_NODEDUP")) != 0) : false;
    uint32_t dedup_r1 = getenv("NC_DEDUP_R1") ? uint32_t(atoi(getenv("NC_DEDUP_R1"))) : 4u;
    uint32_t dedup_r2 = getenv("NC_DEDUP_R2") ? uint32_t(atoi(getenv("NC_DEDUP_R2"))) : 2u;
    bool topk_par = getenv("NC_TOPK_PAR") ? (atoi(getenv("NC_TOPK_PAR")) != 0) : true;
    uint32_t fix_exp = getenv("NC_FIXEXP") ? uint32_t(atoi(getenv("NC_FIXEXP"))) : 0u;  // debug: route to experts 0..9 (memory-locality probe; wrong output)
    std::map<int, id<MTLBuffer>> kc, vc, ikc;
    std::map<int, int> gdp_idx;
    id<MTLBuffer> CONVALL = nil, RECALL = nil, CHIST = nil, RHIST = nil;
    // #11505 / #12663: macOS Metal Pixtral Vision encoder (Universal ALL-GPU Dynamic Elastic Metal Vision + 70%-capped CPU fallback)
    std::string vis_path;
    std::string vis_mode = "auto";
    bool vis_use_gpu = false;
    bool vis_ondemand = false;
    bool vis_warm_keep = false;
    size_t vis_est_weight_bytes = 0;
    std::unique_ptr<ncx::Pack> vis_pack;
    std::unique_ptr<ncxv::CpuVision> vis_cpu;
    std::unique_ptr<MetalVision> vis_mtl;
    bool vis_ok = false;
    id<MTLBuffer> IMG_EMB = nil, IMG_ROWS = nil;
    uint32_t img_patch_cap = 0, img_patch_n = 0;

    const char* vision_label() const {
        if (!vis_ok) return "off";
        if (!vis_use_gpu) return "cpu";
        return vis_ondemand ? "gpu-ondemand" : "gpu";
    }

    bool init_metal_only(const std::string& metallib, std::string& err) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { err = "no Metal device"; return false; }
        q = [dev newCommandQueue];
        NSError* ne = nil;
        NSURL* u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]];
        lib = [dev newLibraryWithURL:u error:&ne];
        if (!lib) { err = std::string("metallib load failed: ") + (ne ? [[ne localizedDescription] UTF8String] : ""); return false; }
        return true;
    }

    std::unique_ptr<MetalVision> make_metal_vision() {
        auto mv = std::make_unique<MetalVision>();
        mv->dev = dev;
        mv->q = q;
        mv->get_pso = [this](const char* nm) -> id<MTLComputePipelineState> { return this->try_pso(nm); };
        mv->alloc_buf = [this](size_t bytes) -> id<MTLBuffer> { return this->new_shared_buffer(bytes); };
        return mv;
    }

    bool load_cpu_vision_from_pack(const ncx::Pack& pk, std::string& err) {
        auto cpu = std::make_unique<ncxv::CpuVision>();
        cpu->cap_70_default = true;
        cpu->round_bf16 = false;  // match ncx default fp32_activations=true precision
        if (!cpu->load(pk, err)) return false;
        vis_cpu = std::move(cpu);
        return true;
    }

    bool load_vision(const std::string& path, const std::string& mode_in, std::string& err) {
        vis_ok = false;
        vis_use_gpu = false;
        vis_ondemand = false;
        vis_warm_keep = false;
        vis_est_weight_bytes = 0;
        vis_mtl.reset();
        vis_cpu.reset();
        vis_pack.reset();
        vis_path = path;

        std::string mode = mode_in;
        for (char& ch : mode) ch = char(std::tolower((unsigned char)ch));
        if (mode.empty()) mode = "auto";
        if (mode != "auto" && mode != "gpu" && mode != "cpu") {
            fprintf(stderr, "[metal] WARNING: unknown --vision-mode '%s'; defaulting to auto (Metal GPU)\n", mode_in.c_str());
            mode = "auto";
        }
        vis_mode = mode;

        ncx::Pack pk;
        if (!pk.open(path, err)) return false;
        if (!MetalVision::inspect_pack(pk, vis_est_weight_bytes, err)) return false;

        if (mode == "cpu") {
            if (!load_cpu_vision_from_pack(pk, err)) return false;
            vis_use_gpu = false;
            vis_ok = true;
            fprintf(stderr, "[metal] vision loaded: %s (CPU %.1f MiB, %d threads, mode=cpu)\n",
                    path.c_str(), double(vis_cpu->ram_bytes()) / 1048576.0, vis_cpu->pool ? vis_cpu->pool->size() : 1);
            return true;
        }

        // Universal ALL-GPU Dynamic Elastic Vision (#12663): default to Metal GPU for both auto and gpu.
        // Warm-keep weights on GPU only when ample working-set headroom exists (>= ViT + 1 GiB free and not streaming);
        // otherwise run Dynamic Elastic On-Demand (0.0 MiB idle, load/encode/unload per image turn).
        const bool force_ondemand = getenv("STRATA_VISION_ONDEMAND") && atoi(getenv("STRATA_VISION_ONDEMAND")) != 0;
        const uint64_t ws = effective_ws_bytes();
        const uint64_t cur_alloc = uint64_t([dev currentAllocatedSize]);
        const uint64_t avail_ws = (ws > cur_alloc) ? (ws - cur_alloc) : 0ull;
        const bool can_warm_keep = !force_ondemand && !xa.on && !tight_ws && (ws > 0) &&
                                   (avail_ws >= uint64_t(vis_est_weight_bytes) + (1ull << 30));

        if (can_warm_keep) {
            auto mv = make_metal_vision();
            std::string merr;
            if (mv->load(pk, merr)) {
                vis_mtl = std::move(mv);
                vis_use_gpu = true;
                vis_warm_keep = true;
                vis_ondemand = false;
                vis_ok = true;
                fprintf(stderr, "[metal] vision loaded: %s (Metal GPU %.1f MiB, warm-keep, mode=%s)\n",
                        path.c_str(), double(vis_mtl->resident_bytes()) / 1048576.0, mode.c_str());
                return true;
            }
            fprintf(stderr, "[metal] GPU vision warm-keep unavailable (%s); using on-demand dynamic elastic Metal GPU\n", merr.c_str());
        }

        // Verify all required Metal 3.2 vision PSOs exist before committing to GPU on-demand; fall back to CPU only if metallib lacks them.
        static const char* kVisPsos[11] = {
            "ncv_im2col", "ncv_rmsnorm", "ncv_rope2d", "ncv_softmax", "ncv_add",
            "ncv_swiglu", "ncv_gelu", "ncv_unfold", "ncv_bf16_to_f32", "ncv_f32_to_bf16",
            "ncv_decode_s8k_f32"
        };
        bool psos_ok = true;
        for (const char* kn : kVisPsos) { if (!try_pso(kn)) { psos_ok = false; break; } }
        if (!psos_ok) {
            fprintf(stderr, "[metal] WARNING: Metal vision kernels missing from metallib; falling back to CPU vision (70%% cap)\n");
            if (!load_cpu_vision_from_pack(pk, err)) return false;
            vis_use_gpu = false;
            vis_ok = true;
            fprintf(stderr, "[metal] vision loaded: %s (CPU fallback %.1f MiB, %d threads)\n",
                    path.c_str(), double(vis_cpu->ram_bytes()) / 1048576.0, vis_cpu->pool ? vis_cpu->pool->size() : 1);
            return true;
        }

        vis_use_gpu = true;
        vis_ondemand = true;
        vis_warm_keep = false;
        vis_ok = true;
        fprintf(stderr, "[metal] vision ready: %s (Metal GPU dynamic elastic on-demand, 0.0 MiB idle, est %.1f MiB on turn, mode=%s)\n",
                path.c_str(), double(vis_est_weight_bytes) / 1048576.0, mode.c_str());
        return true;
    }

    bool encode_vision_image(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err,
                             const std::function<bool()>& cancel_fn = {}) {
        err.clear();
        if (!vis_ok) { err = "vision encoder not loaded"; return false; }
        if (!vis_use_gpu) {
            if (!vis_cpu) {
                ncx::Pack pk;
                if (!pk.open(vis_path, err)) return false;
                if (!load_cpu_vision_from_pack(pk, err)) return false;
            }
            if (!vis_cpu->encode(chw, h, w, out, ms, err, cancel_fn)) return false;
            fprintf(stderr, "[metal] vision encode (CPU): %dx%d -> %zu tokens in %.1f ms (pre=%.1f vit=%.1f proj=%.1f)\n",
                    w, h, out.size() / 3072u, ms[3], ms[0], ms[1], ms[2]);
            return true;
        }

        // On-demand elastic shedding of streamed expert arena chunks (if active and tight) before GPU vision encode.
        std::vector<uint32_t> shed_slots;
        uint64_t shed_bytes = 0;
        const bool is_m1 = [dev supportsFamily:MTLGPUFamilyApple7] && ![dev supportsFamily:MTLGPUFamilyApple8];
        if (vis_ondemand && xa.on) {
            @autoreleasepool {
                id<MTLCommandBuffer> drain = [q commandBuffer];
                [drain commit];
                [drain waitUntilCompleted];
            }
            const uint64_t ws = effective_ws_bytes();
            const uint64_t cur_alloc = uint64_t([dev currentAllocatedSize]);
            const uint64_t avail_ws = (ws > cur_alloc) ? (ws - cur_alloc) : 0ull;
            const uint64_t need_vis = uint64_t(vis_est_weight_bytes) + uint64_t(MetalVision::estimate_act_bytes(h, w, is_m1)) + (256ull << 20);
            const uint64_t want_more = (need_vis > avail_ws) ? (need_vis - avail_ws) : 0ull;
            while (shed_bytes < want_more && xa.chunks.size() > 1 &&
                   uint64_t(xa.chunks.size() - 1) * xa.chunk_slots >= 512ull) {
                id<MTLBuffer> b = xa.chunks.back();
                const uint64_t bsz = uint64_t([b length]);
                const uint32_t keep = uint32_t((xa.chunks.size() - 1) * xa.chunk_slots);
                const uint32_t dropped = (xa.nslots > keep) ? (xa.nslots - keep) : 0u;
                xa.drop_chunk();
                if (!sec4_chunks.empty() && sec4_chunks.back() == b) sec4_chunks.pop_back();
                untrack_buf(b);
                if (@available(macOS 15.0, *)) { if (resset) [resset removeAllocation:b]; }
                shed_slots.push_back(dropped);
                shed_bytes += bsz;
            }
            if (shed_bytes > 0) {
                if (@available(macOS 15.0, *)) { if (resset && resset_committed) [resset commit]; }
                fprintf(stderr, "[metal] elastic vision: shed %.1f MiB streamed expert arena for %dx%d GPU encode (%u experts stay)\n",
                        double(shed_bytes) / 1048576.0, w, h, xa.nslots);
            }
        }

        auto restore_shed_chunks = [&]() {
            if (shed_slots.empty()) return;
            uint64_t restored = 0;
            for (auto it = shed_slots.rbegin(); it != shed_slots.rend(); ++it) {
                const uint32_t sc = *it;
                id<MTLBuffer> b = nb(size_t(sc) * xa.slot_bytes);
                if (!b) break;
                xa.add_chunk(b, sc);
                sec4_chunks.push_back(b);
                restored += uint64_t([b length]);
            }
            if (restored > 0) {
                if (@available(macOS 15.0, *)) { if (resset && resset_committed) [resset commit]; }
                fprintf(stderr, "[metal] elastic vision: restored %.1f MiB streamed expert arena (%u experts resident)\n",
                        double(restored) / 1048576.0, xa.nslots);
            }
            shed_slots.clear();
        };

        bool ok = false;
        std::string gerr;
        @autoreleasepool {
            if (!vis_mtl) {
                ncx::Pack pk;
                if (pk.open(vis_path, gerr)) {
                    auto mv = make_metal_vision();
                    if (mv->load(pk, gerr)) vis_mtl = std::move(mv);
                }
            }
            if (vis_mtl) {
                ok = vis_mtl->encode(chw, h, w, out, ms, gerr, cancel_fn);
                vis_mtl->release_act();  // always 0.0 MiB activation scratch held at idle
            }
            if (vis_ondemand) {
                vis_mtl.reset();  // 0.0 MiB GPU vision weights held at idle
            }
        }
        restore_shed_chunks();
        touch_commit();

        if (ok) {
            fprintf(stderr, "[metal] vision encode (Metal GPU%s): %dx%d -> %zu tokens in %.1f ms (pre=%.1f vit=%.1f proj=%.1f)\n",
                    vis_ondemand ? " on-demand" : "", w, h, out.size() / 3072u, ms[3], ms[0], ms[1], ms[2]);
            return true;
        }
        if (gerr == "cancelled") { err = gerr; return false; }

        // Automatic 70%-capped CPU fallback on GPU OOM/runtime error (disable via NCX_VISION_NO_CPU_FALLBACK=1)
        const bool no_cpu_fb = getenv("NCX_VISION_NO_CPU_FALLBACK") && atoi(getenv("NCX_VISION_NO_CPU_FALLBACK")) != 0;
        if (!no_cpu_fb && !vis_path.empty()) {
            fprintf(stderr, "[metal] GPU vision failed (%s); falling back to CPU vision (70%% cap) for %dx%d\n", gerr.c_str(), w, h);
            std::string cerr;
            ncx::Pack pk;
            if (pk.open(vis_path, cerr)) {
                ncxv::CpuVision tmp_cpu;
                tmp_cpu.cap_70_default = true;
                tmp_cpu.round_bf16 = false;
                if (tmp_cpu.load(pk, cerr) && tmp_cpu.encode(chw, h, w, out, ms, cerr, cancel_fn)) {
                    fprintf(stderr, "[metal] vision encode (CPU fallback): %dx%d -> %zu tokens in %.1f ms\n",
                            w, h, out.size() / 3072u, ms[3]);
                    return true;
                }
            }
            err = cerr.empty() ? gerr : cerr;
            return false;
        }
        err = gerr;
        return false;
    }

    void set_img_patches(const std::vector<float>& embs, const std::vector<uint32_t>& rows) {
        img_patch_n = uint32_t(rows.size());
        if (img_patch_n == 0) return;
        if (img_patch_n > img_patch_cap) {
            img_patch_cap = std::max<uint32_t>(img_patch_n, 256u);
            IMG_EMB = [dev newBufferWithLength:size_t(img_patch_cap) * 3072u * sizeof(float) options:MTLResourceStorageModeShared];
            IMG_ROWS = [dev newBufferWithLength:size_t(img_patch_cap) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        memcpy([IMG_EMB contents], embs.data(), size_t(img_patch_n) * 3072u * sizeof(float));
        memcpy([IMG_ROWS contents], rows.data(), size_t(img_patch_n) * sizeof(uint32_t));
    }

    bool init_e8f_and_iq_tables(const uint8_t* e8p_src_2048) {
        if (!E8F) E8F = nb(2048u + sizeof(HostDeviceIqTables));
        if (!E8F) return false;
        uint8_t* base = (uint8_t*)[E8F contents];
        if (e8p_src_2048) memcpy(base, e8p_src_2048, 2048);
        else memset(base, 0, 2048);
        HostDeviceIqTables htab{};
        memcpy(htab.iq1s_grid,     iqtab::iq1s_grid,     sizeof(htab.iq1s_grid));
        memcpy(htab.iq2s_grid,     iqtab::iq2s_grid,     sizeof(htab.iq2s_grid));
        memcpy(htab.iq2xs_grid,    iqtab::iq2xs_grid,    sizeof(htab.iq2xs_grid));
        memcpy(htab.iq2xxs_grid,   iqtab::iq2xxs_grid,   sizeof(htab.iq2xxs_grid));
        memcpy(htab.iq3s_grid,     iqtab::iq3s_grid,     sizeof(htab.iq3s_grid));
        memcpy(htab.iq3xxs_grid,   iqtab::iq3xxs_grid,   sizeof(htab.iq3xxs_grid));
        memcpy(htab.ksigns_iq2xs,  iqtab::ksigns_iq2xs,  sizeof(htab.ksigns_iq2xs));
        memcpy(htab.kvalues_iq4nl, iqtab::kvalues_iq4nl, sizeof(htab.kvalues_iq4nl));
        memcpy(htab.kmask_iq2xs,   iqtab::kmask_iq2xs,   sizeof(htab.kmask_iq2xs));
        memcpy(base + 2048u, &htab, sizeof(htab));
        return true;
    }

    bool init_ones768() {
        if (!ONES768) {
            ONES768 = nb(768u * 4u);
            if (!ONES768) return false;
            float* p = (float*)[ONES768 contents];
            for (int i = 0; i < 768; ++i) p[i] = 1.0f;
        }
        return true;
    }

    bool map_gguf_shards(const std::string& path, std::string& err) {
        shards.clear();
        std::vector<std::string> files{path};
        const size_t of = path.rfind("-of-");
        if (of != std::string::npos && of >= 6 && path.size() == of + 14 && path[of - 6] == '-') {
            const int n = atoi(path.substr(of + 4, 5).c_str());
            if (n >= 1 && n <= 99999) {
                files.clear();
                for (int i = 1; i <= n; ++i) {
                    char num[8];
                    snprintf(num, sizeof(num), "%05d", i);
                    files.push_back(path.substr(0, of - 5) + num + path.substr(of));
                }
            }
        }
        const uint64_t page = uint64_t(getpagesize());
        map_len = 0;
        for (const auto& f : files) {
            const int fd = ::open(f.c_str(), O_RDONLY);
            struct stat st {};
            if (fd < 0 || fstat(fd, &st) != 0) { err = "cannot open model part " + f; return false; }
            shards.push_back({uint64_t(map_len), uint64_t(st.st_size), fd});
            map_len += size_t((uint64_t(st.st_size) + page - 1) / page * page);
        }
        if (shards.empty()) { err = "no model parts"; return false; }
        void* p = mmap(nullptr, map_len, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) { err = "mmap failed"; return false; }
        map = (uint8_t*)p;
        for (const Shard& sh : shards)
            if (mmap(map + sh.base, sh.len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, sh.fd, 0) == MAP_FAILED) { err = "mmap failed"; return false; }
        return true;
    }

    bool load_gguf(std::string& err) {
        is_gguf = true;
        const double t0 = now_s();
        uint64_t pos = 0, pos_end = 0;
        auto need = [&](uint64_t n) -> bool {
            if (n > pos_end - pos) { err = "gguf truncated"; return false; }
            return true;
        };
        auto r32 = [&](uint32_t& out) -> bool { if (!need(4)) return false; out = rd32_le(map + pos); pos += 4; return true; };
        auto r64 = [&](uint64_t& out) -> bool { if (!need(8)) return false; out = rd64_le(map + pos); pos += 8; return true; };
        auto rstr = [&](std::string& out) -> bool {
            uint64_t len = 0;
            if (!r64(len) || !need(len)) return false;
            out.assign(reinterpret_cast<const char*>(map + pos), size_t(len));
            pos += len;
            return true;
        };
        std::function<bool(uint32_t)> skip_val = [&](uint32_t vt) -> bool {
            switch (vt) {
                case 0: case 1: case 7: return need(1) && ((pos += 1), true);
                case 2: case 3: return need(2) && ((pos += 2), true);
                case 4: case 5: case 6: return need(4) && ((pos += 4), true);
                case 10: case 11: case 12: return need(8) && ((pos += 8), true);
                case 8: { uint64_t len = 0; if (!r64(len) || !need(len)) return false; pos += len; return true; }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (!r32(et) || !r64(cnt)) return false;
                    if (et == 0 || et == 1 || et == 7) { if (!need(cnt)) return false; pos += cnt; return true; }
                    if (et == 2 || et == 3) { if (!need(cnt * 2)) return false; pos += cnt * 2; return true; }
                    if (et == 4 || et == 5 || et == 6) { if (!need(cnt * 4)) return false; pos += cnt * 4; return true; }
                    if (et == 10 || et == 11 || et == 12) { if (!need(cnt * 8)) return false; pos += cnt * 8; return true; }
                    for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et)) return false;
                    return true;
                }
                default: err = "gguf unknown kv type " + std::to_string(vt); return false;
            }
        };

        int n_blocks = 40, n_experts = 512;
        struct RawT {
            std::string name;
            std::vector<uint64_t> dims;
            uint32_t gtype = 0, code = 0;
            uint64_t rel_off = 0, off = 0, bytes = 0;
        };
        std::vector<RawT> raws;
        std::unordered_map<std::string, int> rmap;
        for (const Shard& sh : shards) {
            pos = sh.base + 4;
            pos_end = sh.base + sh.len;
            uint32_t ver = 0;
            uint64_t ntens = 0, nkv = 0, alignment = 32;
            if (sh.len < 24 || memcmp(map + sh.base, "GGUF", 4) != 0) { err = "a model part is not a gguf file"; return false; }
            if (!r32(ver) || !r64(ntens) || !r64(nkv)) return false;
            if (ver != 2 && ver != 3) { err = "unsupported gguf version " + std::to_string(ver); return false; }
            std::string arch;
            for (uint64_t i = 0; i < nkv; ++i) {
                std::string k; uint32_t vt = 0;
                if (!rstr(k) || !r32(vt)) return false;
                if (k == "general.architecture" && vt == 8) { if (!rstr(arch)) return false; continue; }
                if (k == "general.alignment" && (vt == 4 || vt == 5)) { uint32_t v = 0; if (!r32(v)) return false; if (v) alignment = v; continue; }
                if (k == "nemochonk.block_count" && (vt == 4 || vt == 5)) { uint32_t v = 0; if (!r32(v)) return false; n_blocks = int(v); continue; }
                if (k == "nemochonk.expert_count" && (vt == 4 || vt == 5)) { uint32_t v = 0; if (!r32(v)) return false; n_experts = int(v); continue; }
                if (!skip_val(vt)) return false;
            }
            if (&sh == &shards[0] && arch != "nemochonk") { err = "gguf general.architecture is not nemochonk (got '" + arch + "')"; return false; }
            const size_t first = raws.size();
            for (uint64_t i = 0; i < ntens; ++i) {
                RawT t;
                uint32_t nd = 0;
                if (!rstr(t.name) || !r32(nd) || !need(uint64_t(nd) * 8)) return false;
                t.dims.resize(nd);
                for (uint32_t d = 0; d < nd; ++d) if (!r64(t.dims[d])) return false;
                if (!r32(t.gtype) || !r64(t.rel_off)) return false;
                t.code = gguf_type_to_metal_code(t.gtype);
                rmap[t.name] = int(raws.size());
                raws.push_back(std::move(t));
            }
            const uint64_t data_start = sh.base + ((pos - sh.base + alignment - 1) / alignment) * alignment;
            for (size_t i = first; i < raws.size(); ++i) {
                RawT& t = raws[i];
                t.off = data_start + t.rel_off;
                if (t.code == 0) { err = "unsupported gguf dtype " + std::to_string(t.gtype) + " for " + t.name; return false; }
                const uint64_t cols = t.dims.empty() ? 1 : t.dims[0];
                uint64_t rows = 1;
                for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
                t.bytes = metal_matrix_bytes(t.code, rows, cols);
                if (t.off + t.bytes > pos_end) { err = "gguf tensor " + t.name + " exceeds file size"; return false; }
            }
        }
        auto find_raw = [&](const std::string& n) -> const RawT* {
            auto it = rmap.find(n);
            return it == rmap.end() ? nullptr : &raws[size_t(it->second)];
        };

        // Respect macOS recommendedMaxWorkingSetSize for GGUF (#10564, #11388, #12070):
        // Automatically stream experts from SSD when the full GGUF exceeds 90% of UMA working set (e.g. 24-32 GB Macs)
        // or when --expert-arena-mib is explicitly specified.
        bool auto_stream_gguf = (arena_mib > 0);
        {
            uint64_t gguf_model_bytes = 0, non_exp_bytes = 0;
            for (const auto& t : raws) {
                gguf_model_bytes += t.bytes;
                if (t.name.find("exps.weight") == std::string::npos) non_exp_bytes += t.bytes;
            }
            const uint64_t ws_cap_pre = (effective_ws_bytes() * 90ull) / 100ull;
            const uint64_t min_fit = gguf_model_bytes + est_scratch_bytes(256u, std::min(maxctx, kKvResidentMinCells)) +
                                     est_kv_bytes(std::min(maxctx, kKvResidentMinCells));
            if (ws_cap_pre > 0 && min_fit > ws_cap_pre) auto_stream_gguf = true;
            if (auto_stream_gguf) {
                // Keep scratch compact on <= 36 GiB working-set Macs so the expert streaming arena gets maximum RAM
                if (!getenv("NC_TMAX") && effective_ws_bytes() > 0 && effective_ws_bytes() < (40ull << 30)) {
                    TMAX = std::min<uint32_t>(TMAX, 512u);
                }
                apply_memory_guard(non_exp_bytes + (uint64_t(arena_mib) << 20));
                if (!kv_lazy && kv_resident_arg < 0 && kv_grow_arg < 0 && maxctx > 8192u) {
                    kv_lazy = true;
                    kv_resident_cells = 8192u;
                    kv_cap = kv_resident_cells;
                    kv_plan_reason = "auto (streaming GGUF)";
                }
            } else {
                apply_memory_guard(gguf_model_bytes);
            }
        }
        if (!tight_ws) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
                rd.initialCapacity = 256;
                NSError* e2 = nil;
                resset = [dev newResidencySetWithDescriptor:rd error:&e2];
            }
        }
        if (!init_e8f_and_iq_tables(nullptr) || !init_ones768()) {
            err = "failed to allocate GGUF lookup tables";
            return false;
        }

        // NC_REPACK: 0 = raw all, 1 (default) = repack trunk only (+0.2 GiB, faster decode/prefill, zero expert RAM bloat), 2 = repack trunk + experts within UMA budget
        const int repack_env = getenv("NC_REPACK") ? atoi(getenv("NC_REPACK")) : 1;
        const bool repack_trunk = (repack_env != 0);

        // Plan all trunk tensors into one 64B-aligned sec1 MTLBuffer
        struct TrunkItem {
            std::string dst_name;
            uint32_t rows = 0, cols = 0;
            uint32_t src_code = 0, dst_code = 0;
            uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
            bool perm_hh = false;
            int perm_H = 0, perm_nhh = 0, perm_D = 0;
            std::vector<uint8_t> synth;
        };
        std::vector<TrunkItem> titems;
        titems.reserve(1024);
        uint64_t sec1_cursor = 0;
        auto align64 = [](uint64_t v) -> uint64_t { return (v + 63ull) & ~63ull; };

        auto plan_raw = [&](const std::string& dst_name, const RawT* r, bool allow_repack = true,
                            bool perm_hh = false, int pH = 0, int pnhh = 0, int pD = 0) -> bool {
            if (!r) { err = "missing gguf tensor for " + dst_name; return false; }
            TrunkItem it{};
            it.dst_name = dst_name;
            it.cols = uint32_t(r->dims.empty() ? 1 : r->dims[0]);
            it.rows = uint32_t(r->dims.size() >= 2 ? r->dims[1] : 1);
            it.src_code = r->code;
            const bool can_rp = allow_repack || (r->code == MC_Q8_0 && dst_name != "tok_embeddings.weight");
            const uint32_t rp = (can_rp && repack_trunk && (it.cols & 255u) == 0u) ? repack_target_code(r->code) : 0u;
            it.dst_code = rp ? rp : r->code;
            it.src_off = r->off;
            it.src_bytes = r->bytes;
            it.dst_bytes = rp ? metal_matrix_bytes(rp, it.rows, it.cols) : r->bytes;
            it.dst_off = sec1_cursor;
            sec1_cursor = align64(sec1_cursor + it.dst_bytes);
            it.perm_hh = perm_hh; it.perm_H = pH; it.perm_nhh = pnhh; it.perm_D = pD;
            titems.push_back(std::move(it));
            return true;
        };
        auto plan_synth = [&](const std::string& dst_name, uint32_t code, uint32_t rows, uint32_t cols, std::vector<uint8_t> data) {
            TrunkItem it{};
            it.dst_name = dst_name;
            it.rows = rows; it.cols = cols;
            it.src_code = code; it.dst_code = code;
            it.dst_bytes = data.size();
            it.dst_off = sec1_cursor;
            sec1_cursor = align64(sec1_cursor + it.dst_bytes);
            it.synth = std::move(data);
            titems.push_back(std::move(it));
        };
        auto plan_hc_mix_diag = [&](const std::string& dst_name, const RawT* r) -> bool {
            if (!r || r->code != MC_F32 || r->bytes < 36) { err = "bad hc_mix for " + dst_name; return false; }
            std::vector<uint8_t> buf(12);
            const float* m = reinterpret_cast<const float*>(map + r->off);
            float d3[3] = {m[0], m[4], m[8]};
            memcpy(buf.data(), d3, 12);
            plan_synth(dst_name, MC_F32, 1, 3, std::move(buf));
            return true;
        };

        // Global trunk tensors
        if (!plan_raw("tok_embeddings.weight", find_raw("token_embd.weight"), false)) return false;
        if (!plan_raw("output.weight", find_raw("output.weight"), true)) return false;
        if (!plan_raw("norm.weight", find_raw("output_norm.weight"), false)) return false;
        if (!plan_raw("wide_residual_readout.read_logit", find_raw("hc_head_read.weight"), false)) return false;

        struct MoeLayerRaw {
            int lid;
            const RawT* eu;
            const RawT* ed;
        };
        std::vector<MoeLayerRaw> moe_raws;
        lids.clear();
        moe_slot.clear();
        for (int b = 0; b < n_blocks; ++b) {
            const std::string bp = "blk." + std::to_string(b) + ".";
            const std::string lp = "layers." + std::to_string(b) + ".";
            lids.push_back(b);

            if (const RawT* an = find_raw(bp + "attn_norm.weight")) {
                if (!plan_raw(lp + "attention_norm.weight", an, false)) return false;
                if (!plan_raw(lp + "attention_connection.reader.read_logit", find_raw(bp + "hc_attn_read.weight"), false)) return false;
                if (!plan_raw(lp + "attention_connection.writer.write_logit", find_raw(bp + "hc_attn_write.weight"), false)) return false;
                if (!plan_hc_mix_diag(lp + "attention_connection.writer.discount.retention_logit", find_raw(bp + "hc_attn_mix.weight"))) return false;

                if (const RawT* sa = find_raw(bp + "ssm_a.weight")) {
                    if (sa->code != MC_F32 || sa->bytes != 24 * 4) { err = "bad ssm_a in " + bp; return false; }
                    std::vector<uint8_t> alog_buf(24 * 4);
                    const float* saf = reinterpret_cast<const float*>(map + sa->off);
                    float* alf = reinterpret_cast<float*>(alog_buf.data());
                    for (int h = 0; h < 24; ++h) alf[h] = (saf[h] < 0.0f) ? std::log(-saf[h]) : saf[h];
                    plan_synth(lp + "attention.decay.A_log", MC_F32, 1, 24, std::move(alog_buf));
                    if (!plan_raw(lp + "attention.decay.dt_bias", find_raw(bp + "ssm_dt.bias"), false)) return false;
                    if (!plan_raw(lp + "attention.o_norm.weight", find_raw(bp + "ssm_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"), true)) return false;

                    // Permute ssm_conv1d [16896, 4] F32: Q untouched, K [3,24,128]->[24,3,128], V [3,24,64]->[24,3,64]
                    const RawT* cv = find_raw(bp + "ssm_conv1d.weight");
                    if (!cv || cv->code != MC_F32 || cv->bytes != 16896ull * 4 * 4) { err = "bad ssm_conv1d in " + bp; return false; }
                    std::vector<uint8_t> cv_buf(cv->bytes);
                    const uint8_t* cvs = map + cv->off;
                    constexpr size_t cv_rb = 16;
                    memcpy(cv_buf.data(), cvs, 3072 * cv_rb);
                    for (int h = 0; h < 24; ++h) {
                        for (int hh = 0; hh < 3; ++hh) {
                            memcpy(cv_buf.data() + (3072 + (h * 3 + hh) * 128) * cv_rb,
                                   cvs + (3072 + (hh * 24 + h) * 128) * cv_rb, 128 * cv_rb);
                            memcpy(cv_buf.data() + (12288 + (h * 3 + hh) * 64) * cv_rb,
                                   cvs + (12288 + (hh * 24 + h) * 64) * cv_rb, 64 * cv_rb);
                        }
                    }
                    plan_synth(lp + "attention.w_conv1d.weight", MC_F32, 16896, 4, std::move(cv_buf));
                    if (!plan_raw(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"), true, true, 24, 3, 128)) return false;
                    if (!plan_raw(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"), true, true, 24, 3, 64)) return false;
                    if (!plan_raw(lp + "attention.wgate.weight", find_raw(bp + "attn_gate.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.wdecay.weight", find_raw(bp + "ssm_alpha.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wbeta.weight", find_raw(bp + "ssm_beta.weight"), false, true, 24, 3, 1)) return false;
                } else {
                    if (!plan_raw(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.indexer.q_input_norm.weight", find_raw(bp + "indexer.q_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.q_input_norm.bias", find_raw(bp + "indexer.q_norm.bias"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.wq_b.weight", find_raw(bp + "indexer.attn_q_b.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.wk.weight", find_raw(bp + "indexer.attn_k.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.k_norm.weight", find_raw(bp + "indexer.k_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.k_norm.bias", find_raw(bp + "indexer.k_norm.bias"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.weights_proj.weight", find_raw(bp + "indexer.proj.weight"), false)) return false;
                }
            }

            if (const RawT* fn = find_raw(bp + "ffn_norm.weight")) {
                if (!plan_raw(lp + "ffn_norm.weight", fn, false)) return false;
                if (!plan_raw(lp + "ffn_connection.reader.read_logit", find_raw(bp + "hc_ffn_read.weight"), false)) return false;
                if (!plan_raw(lp + "ffn_connection.writer.write_logit", find_raw(bp + "hc_ffn_write.weight"), false)) return false;
                if (!plan_hc_mix_diag(lp + "ffn_connection.writer.discount.retention_logit", find_raw(bp + "hc_ffn_mix.weight"))) return false;

                if (const RawT* du = find_raw(bp + "ffn_up.weight")) {
                    if (!plan_raw(lp + "ffn.ffn.w1.weight", du, true)) return false;
                    if (!plan_raw(lp + "ffn.ffn.w2.weight", find_raw(bp + "ffn_down.weight"), true)) return false;
                } else if (const RawT* eu = find_raw(bp + "ffn_up_exps.weight")) {
                    const RawT* ed = find_raw(bp + "ffn_down_exps.weight");
                    if (!ed) { err = "missing ffn_down_exps in " + bp; return false; }
                    moe_slot[b] = int(moe_raws.size());
                    moe_raws.push_back({b, eu, ed});
                    if (!plan_raw(lp + "shortcut_moe_reader.read_logit", find_raw(bp + "hc_moe_read.weight"), false)) return false;
                    if (!plan_raw(lp + "shortcut_moe_pre_norm.weight", find_raw(bp + "ffn_pre_exp_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "gate.weight", find_raw(bp + "ffn_gate_inp.weight"), false)) return false;
                    if (!plan_raw(lp + "router_biases", find_raw(bp + "exp_probs_b.bias"), false)) return false;
                    if (!plan_raw(lp + "routed_expert_down_proj.weight", find_raw(bp + "ffn_latent_down.weight"), true)) return false;
                    if (!plan_raw(lp + "routed_expert_up_proj.weight", find_raw(bp + "ffn_latent_up.weight"), true)) return false;
                    if (const RawT* rn = find_raw(bp + "ffn_routed_norm.weight")) {
                        if (!plan_raw(lp + "routed_expert_norm.weight", rn, false)) return false;
                    }
                    if (!plan_raw(lp + "shared_experts.w1.weight", find_raw(bp + "ffn_up_shexp.weight"), true)) return false;
                    if (!plan_raw(lp + "shared_experts.w2.weight", find_raw(bp + "ffn_down_shexp.weight"), true)) return false;
                }
            }
        }

        // Allocate sec1 MTLBuffer and populate trunk (CPU copy/permute + batched GPU lossless repack!)
        sec1 = nb(size_t(sec1_cursor));
        if (!sec1) { err = "failed to allocate GGUF trunk buffer (" + std::to_string(sec1_cursor >> 20) + " MiB)"; return false; }
        uint8_t* sec1_ptr = (uint8_t*)[sec1 contents];

        struct RepackJob {
            id<MTLBuffer> src_buf;
            uint64_t src_off;
            id<MTLBuffer> dst_buf;
            uint64_t dst_off;
            uint32_t nsb;
            uint32_t src_code;
        };
        std::vector<RepackJob> trunk_rp_jobs;
        uint64_t rp_stage_bytes = 0;
        for (const auto& it : titems) {
            if (it.dst_code != it.src_code && it.dst_code != MC_RP_Q8_0) rp_stage_bytes = align64(rp_stage_bytes + it.src_bytes);
        }
        id<MTLBuffer> rp_stage = rp_stage_bytes ? [dev newBufferWithLength:size_t(rp_stage_bytes) options:MTLResourceStorageModeShared] : nil;
        uint8_t* stage_ptr = rp_stage ? (uint8_t*)[rp_stage contents] : nullptr;
        uint64_t stage_cur = 0;

        auto repack_q8_0_row = [](const uint8_t* s, uint8_t* d, uint32_t cols) {
            const uint32_t nsb = cols >> 8;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const uint8_t* sb_s = s + size_t(sb) * 272u;
                uint8_t* sb_d = d + size_t(sb) * 272u;
                for (uint32_t ib = 0u; ib < 8u; ++ib) {
                    const uint8_t* blk = sb_s + size_t(ib) * 34u;
                    memcpy(sb_d + size_t(ib) * 32u, blk + 2u, 32u);
                    memcpy(sb_d + 256u + size_t(ib) * 2u, blk, 2u);
                }
            }
        };

        all_trunk_fast = true;
        uint32_t n_trunk_repacked = 0;
        for (const auto& it : titems) {
            Tensor x{};
            x.off = it.dst_off; x.rows = it.rows; x.cols = it.cols; x.code = it.dst_code;
            x.fwht = false; x.ok = true;
            tens[it.dst_name] = x;
            if (!is_gguf_fast_code(x.code)) all_trunk_fast = false;

            if (!it.synth.empty()) {
                memcpy(sec1_ptr + it.dst_off, it.synth.data(), it.synth.size());
                continue;
            }
            const bool cpu_rp_q8 = (it.src_code == MC_Q8_0 && it.dst_code == MC_RP_Q8_0);
            const bool need_gpu_rp = (it.dst_code != it.src_code) && !cpu_rp_q8;
            const uint8_t* src = map + it.src_off;
            if (cpu_rp_q8) {
                uint8_t* dst = sec1_ptr + it.dst_off;
                const size_t rb = size_t(metal_matrix_bytes(MC_Q8_0, 1, it.cols));
                if (it.perm_hh) {
                    for (int h = 0; h < it.perm_H; ++h) {
                        for (int hh = 0; hh < it.perm_nhh; ++hh) {
                            const size_t sr0 = size_t(hh * it.perm_H + h) * size_t(it.perm_D);
                            const size_t dr0 = size_t(h * it.perm_nhh + hh) * size_t(it.perm_D);
                            for (int d = 0; d < it.perm_D; ++d)
                                repack_q8_0_row(src + (sr0 + size_t(d)) * rb, dst + (dr0 + size_t(d)) * rb, it.cols);
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < it.rows; ++r)
                        repack_q8_0_row(src + size_t(r) * rb, dst + size_t(r) * rb, it.cols);
                }
                ++n_trunk_repacked;
                continue;
            }
            uint8_t* copy_dst = need_gpu_rp ? (stage_ptr + stage_cur) : (sec1_ptr + it.dst_off);
            if (it.perm_hh) {
                const size_t rb = size_t(metal_matrix_bytes(it.src_code, 1, it.cols));
                for (int h = 0; h < it.perm_H; ++h) {
                    for (int hh = 0; hh < it.perm_nhh; ++hh) {
                        const size_t sr0 = size_t(hh * it.perm_H + h) * size_t(it.perm_D);
                        const size_t dr0 = size_t(h * it.perm_nhh + hh) * size_t(it.perm_D);
                        memcpy(copy_dst + dr0 * rb, src + sr0 * rb, size_t(it.perm_D) * rb);
                    }
                }
            } else {
                memcpy(copy_dst, src, size_t(it.src_bytes));
            }
            if (need_gpu_rp) {
                trunk_rp_jobs.push_back({rp_stage, stage_cur, sec1, it.dst_off,
                                         uint32_t((uint64_t(it.rows) * uint64_t(it.cols)) >> 8), it.src_code});
                stage_cur = align64(stage_cur + it.src_bytes);
                ++n_trunk_repacked;
            }
        }
        if (!trunk_rp_jobs.empty()) {
            struct RepackIqPH { uint32_t nsb, src_code, pad0, pad1; };
            run_cb([&]() {
                PSO_SET("nc_repack_iq");
                [E setBuffer:E8F offset:0 atIndex:2];
                for (const auto& j : trunk_rp_jobs) {
                    RepackIqPH rp{j.nsb, j.src_code, 0u, 0u};
                    [E setBuffer:j.src_buf offset:j.src_off atIndex:0];
                    [E setBuffer:j.dst_buf offset:j.dst_off atIndex:1];
                    [E setBytes:&rp length:sizeof(rp) atIndex:3];
                    [E dispatchThreads:MTLSizeMake(j.nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
        }
        rp_stage = nil;

        // Build MoE expert directory & chunks (with automatic UMA-headroom lossless GPU repacking!)
        const uint64_t page = uint64_t(getpagesize());
        const uint64_t dev_max = uint64_t([dev maxBufferLength]);
        const uint64_t ws = uint64_t([dev recommendedMaxWorkingSetSize]);
        auto align_up_page = [&](uint64_t v) -> uint64_t { return ((v + page - 1) / page) * page; };
        const uint64_t map_aligned_end = align_up_page(map_len);

        struct ExpTensorPlan {
            int slot;
            bool is_w1;
            const RawT* raw;
            uint32_t dst_code;
            uint64_t per_exp_raw;
            uint64_t per_exp_dst;
            uint64_t dst_total;
            int prio;
            bool do_repack;
            int chunk_id;
            uint64_t chunk_off;
        };
        std::vector<ExpTensorPlan> eplans;
        eplans.reserve(moe_raws.size() * 2);
        uint64_t tot_raw_exp = 0, tot_rp_exp = 0;
        for (size_t s = 0; s < moe_raws.size(); ++s) {
            for (int w = 0; w < 2; ++w) {
                const RawT* r = (w == 0) ? moe_raws[s].eu : moe_raws[s].ed;
                const uint64_t rows = (w == 0) ? 4096ull : 768ull;
                const uint64_t cols = (w == 0) ? 768ull : 4096ull;
                const uint32_t rpc = repack_target_code(r->code);
                const uint64_t pe_raw = metal_matrix_bytes(r->code, rows, cols);
                const uint64_t pe_rp = rpc ? metal_matrix_bytes(rpc, rows, cols) : pe_raw;
                ExpTensorPlan ep{};
                ep.slot = int(s); ep.is_w1 = (w == 0); ep.raw = r;
                ep.dst_code = r->code;
                ep.per_exp_raw = pe_raw; ep.per_exp_dst = pe_raw;
                ep.dst_total = pe_raw * uint64_t(n_experts);
                ep.prio = repack_priority(r->code);
                ep.do_repack = false; ep.chunk_id = -1; ep.chunk_off = 0;
                tot_raw_exp += pe_raw * uint64_t(n_experts);
                tot_rp_exp += pe_rp * uint64_t(n_experts);
                eplans.push_back(ep);
            }
        }

        // Decide which expert tensors to repack within UMA working-set budget
        // Note: repacked tensors drop their raw file mmap pages via MADV_DONTNEED, so net RSS is sum(dst_total) + sec1 + scratch (~6 GiB)
        const uint64_t reserve_bytes = sec1_cursor + (8ull << 30);
        const uint64_t exp_budget = (ws > reserve_bytes) ? (ws - reserve_bytes) : 0ull;
        if (repack_env >= 2 && !auto_stream_gguf) {
            std::vector<size_t> order(eplans.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return eplans[a].prio > eplans[b].prio; });
            uint64_t cur_exp_rss = tot_raw_exp;
            for (size_t idx : order) {
                auto& ep = eplans[idx];
                const uint32_t rpc = repack_target_code(ep.raw->code);
                if (!rpc) continue;
                const uint64_t rows = ep.is_w1 ? 4096ull : 768ull;
                const uint64_t cols = ep.is_w1 ? 768ull : 4096ull;
                const uint64_t pe_rp = metal_matrix_bytes(rpc, rows, cols);
                const uint64_t rp_tot = pe_rp * uint64_t(n_experts);
                const uint64_t raw_tot = ep.per_exp_raw * uint64_t(n_experts);
                const uint64_t new_rss = cur_exp_rss - raw_tot + rp_tot;
                if (repack_env >= 3 || new_rss <= exp_budget) {
                    ep.do_repack = true;
                    ep.dst_code = rpc;
                    ep.per_exp_dst = pe_rp;
                    ep.dst_total = rp_tot;
                    cur_exp_rss = new_rss;
                }
            }
        }

        sec4_chunks.clear();
        const uint64_t rp_chunk_cap = (std::min<uint64_t>(dev_max, 8ull << 30) / page) * page;
        const uint64_t raw_chunk_cap = (std::min<uint64_t>(dev_max, 16ull << 30) / page) * page;

        // 1) Allocate & GPU-repack repacked expert tensors in <=8 GiB chunks
        struct RpChunkBuild {
            std::vector<size_t> plan_idxs;
            uint64_t total_bytes = 0;
        };
        std::vector<RpChunkBuild> rp_chunks;
        for (size_t i = 0; i < eplans.size(); ++i) {
            if (!eplans[i].do_repack) continue;
            const uint64_t need_b = align64(eplans[i].dst_total);
            if (rp_chunks.empty() || rp_chunks.back().total_bytes + need_b > rp_chunk_cap) {
                rp_chunks.push_back({});
            }
            eplans[i].chunk_off = rp_chunks.back().total_bytes;
            rp_chunks.back().total_bytes += need_b;
            rp_chunks.back().plan_idxs.push_back(i);
        }
        uint64_t repacked_exp_bytes = 0;
        size_t n_exp_tensors_repacked = 0;
        struct RepackIqPH { uint32_t nsb, src_code, pad0, pad1; };
        for (const auto& rc : rp_chunks) {
            id<MTLBuffer> dst_buf = nb(size_t(rc.total_bytes));
            if (!dst_buf) { err = "failed to allocate repacked expert chunk"; return false; }
            const int cid = int(sec4_chunks.size());
            sec4_chunks.push_back(dst_buf);
            // GPU-repack each tensor in this chunk from zero-copy mmap, then MADV_DONTNEED raw mmap pages
            for (size_t pi : rc.plan_idxs) {
                auto& ep = eplans[pi];
                ep.chunk_id = cid;
                const uint64_t p_beg = (ep.raw->off / page) * page;
                const uint64_t p_end = std::min(map_aligned_end, align_up_page(ep.raw->off + ep.raw->bytes));
                const uint64_t rel = ep.raw->off - p_beg;
                id<MTLBuffer> src_wrap = [dev newBufferWithBytesNoCopy:map + p_beg length:size_t(p_end - p_beg)
                                                               options:MTLResourceStorageModeShared deallocator:nil];
                if (!src_wrap) { err = "newBufferWithBytesNoCopy failed during GGUF expert repack"; return false; }
                const uint32_t nsb = uint32_t((uint64_t(n_experts) * 4096ull * 768ull) >> 8);
                RepackIqPH rp{nsb, ep.raw->code, 0u, 0u};
                run_cb([&]() {
                    PSO_SET("nc_repack_iq");
                    [E setBuffer:src_wrap offset:rel atIndex:0];
                    [E setBuffer:dst_buf offset:ep.chunk_off atIndex:1];
                    [E setBuffer:E8F offset:0 atIndex:2];
                    [E setBytes:&rp length:sizeof(rp) atIndex:3];
                    [E dispatchThreads:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                src_wrap = nil;
                madvise(map + p_beg, size_t(p_end - p_beg), MADV_DONTNEED);
                repacked_exp_bytes += ep.dst_total;
                ++n_exp_tensors_repacked;
            }
        }

        // 2) Zero-copy mmap any remaining non-repacked expert tensors into page-aligned chunks,
        //    breaking across non-expert trunk gaps (> 1 page) so 1.5-1.8 GB of copied trunk bytes are NOT held
        //    in expert GPU buffers/residency sets, and releasing dead copied trunk pages via MADV_DONTNEED.
        std::vector<size_t> raw_idxs;
        const uint32_t plan_kv_cells = kv_lazy ? kv_resident_cells : maxctx;
        const uint64_t ws_cap = (effective_ws_bytes() * 90ull) / 100ull;
        const uint64_t fixed_bytes = sec1_cursor + est_scratch_bytes(TMAX, plan_kv_cells) + est_kv_bytes(plan_kv_cells);
        const bool need_stream = (repacked_exp_bytes == 0) && (auto_stream_gguf || (ws_cap > 0 && fixed_bytes + tot_raw_exp > ws_cap));
        if (need_stream) {
            uint64_t want = uint64_t(arena_mib) << 20;
            if (want == 0) {
                const uint64_t avail = available_bytes();
                const uint64_t room_ws = (ws_cap > 0) ? ws_cap : (sec1_cursor + avail);
                const uint64_t room_av = (avail > 0) ? (sec1_cursor + (avail * 85ull) / 100ull) : room_ws;
                const uint64_t room = std::min(room_ws, room_av);
                const uint64_t safety = (512ull << 20);
                want = (room > fixed_bytes + safety) ? (room - fixed_bytes - safety) : 0ull;
            }
            for (const auto& ep : eplans) {
                uint64_t& b = ep.is_w1 ? xa.w1_bytes : xa.w2_bytes;
                b = std::max(b, ep.per_exp_raw);
            }
            xa.w2_off = align_up_page(xa.w1_bytes);
            xa.slot_bytes = xa.w2_off + align_up_page(xa.w2_bytes);
            xa.chunk_slots = std::max<uint64_t>(1ull, std::min<uint64_t>(dev_max, 512ull << 20) / xa.slot_bytes);
            const uint64_t max_slots = uint64_t(moe_raws.size()) * uint64_t(n_experts);
            xa.nslots = uint32_t(std::min<uint64_t>(want / xa.slot_bytes, max_slots));
            // Ensure at least one full MoE layer (512 experts) fits if user/auto room was slightly tight
            if (xa.nslots < uint32_t(n_experts) && arena_mib == 0) {
                const uint64_t min_arena = uint64_t(n_experts) * xa.slot_bytes;
                if (ws_cap == 0 || fixed_bytes + min_arena <= effective_ws_bytes()) xa.nslots = uint32_t(n_experts);
            }
            if (xa.nslots < uint32_t(n_experts)) {
                err = "not enough free memory to stream the experts of this model (need >= " +
                      std::to_string((uint64_t(n_experts) * xa.slot_bytes) >> 20) + " MiB for 1 layer)";
                return false;
            }
            for (uint32_t s = 0; s < xa.nslots; s += uint32_t(xa.chunk_slots)) {
                id<MTLBuffer> b = nb(size_t(std::min<uint64_t>(xa.chunk_slots, uint64_t(xa.nslots - s)) * xa.slot_bytes));
                if (!b) { err = "failed to allocate the expert arena"; return false; }
                xa.chunks.push_back(b);
                sec4_chunks.push_back(b);
            }
            xa.on = true;
            madvise(map, map_len, MADV_DONTNEED);
        } else {
            for (size_t i = 0; i < eplans.size(); ++i) if (!eplans[i].do_repack) raw_idxs.push_back(i);
        }
        std::sort(raw_idxs.begin(), raw_idxs.end(), [&](size_t a, size_t b) { return eplans[a].raw->off < eplans[b].raw->off; });
        struct ByteSpan { uint64_t beg, end; };
        std::vector<ByteSpan> raw_spans;
        size_t rpos = 0;
        while (rpos < raw_idxs.size()) {
            const uint64_t c_start = (eplans[raw_idxs[rpos]].raw->off / page) * page;
            uint64_t c_end = std::min(map_aligned_end, align_up_page(eplans[raw_idxs[rpos]].raw->off + eplans[raw_idxs[rpos]].raw->bytes));
            const int cid = int(sec4_chunks.size());
            size_t r0 = rpos++;
            while (rpos < raw_idxs.size()) {
                const RawT* r = eplans[raw_idxs[rpos]].raw;
                const uint64_t r_start_pg = (r->off / page) * page;
                // Break chunk across non-expert trunk gaps (> 1 page) to exclude dead trunk pages
                if (r_start_pg > c_end + page) break;
                const uint64_t need_end = std::min(map_aligned_end, align_up_page(r->off + r->bytes));
                const uint64_t cand_end = std::max(c_end, need_end);
                if (cand_end - c_start > raw_chunk_cap || &shard_of(r->off) != &shard_of(c_start)) break;
                c_end = cand_end;
                ++rpos;
            }
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:map + c_start length:size_t(c_end - c_start)
                                                      options:MTLResourceStorageModeShared deallocator:nil];
            if (!buf) { err = "newBufferWithBytesNoCopy failed for GGUF raw expert chunk"; return false; }
            sec4_chunks.push_back(buf);
            track_buf(buf);
            raw_spans.push_back({c_start, c_end});
            if (@available(macOS 15.0, *)) { if (resset) [resset addAllocation:buf]; }
            for (size_t k = r0; k < rpos; ++k) {
                auto& ep = eplans[raw_idxs[k]];
                ep.chunk_id = cid;
                ep.chunk_off = ep.raw->off - c_start;
            }
        }
        // Release dead copied trunk pages in gaps outside all active raw expert spans
        if (!xa.on) {
            uint64_t cur = 0;
            uint64_t freed_dead = 0;
            for (const auto& sp : raw_spans) {
                if (sp.beg > cur) {
                    const uint64_t len = sp.beg - cur;
                    madvise(map + cur, size_t(len), MADV_DONTNEED);
                    freed_dead += len;
                }
                if (sp.end > cur) cur = sp.end;
            }
            if (map_len > cur) {
                const uint64_t tail_pg = (cur / page) * page;
                if (map_len > tail_pg) {
                    madvise(map + tail_pg, size_t(map_len - tail_pg), MADV_DONTNEED);
                    freed_dead += (map_len - tail_pg);
                }
            }
            (void)freed_dead;
        }

        // Populate GPU expert directory (sec3)
        const size_t total_exps = moe_raws.size() * size_t(n_experts);
        sec3 = nb(total_exps * sizeof(ExpertGpuDesc));
        if (!sec3) { err = "failed to allocate GGUF expert directory"; return false; }
        ExpertGpuDesc* edst = (ExpertGpuDesc*)[sec3 contents];
        memset(edst, 0, total_exps * sizeof(ExpertGpuDesc));
        moe_w1_code.assign(moe_raws.size(), 0u);
        moe_w2_code.assign(moe_raws.size(), 0u);
        all_exp_repacked = !eplans.empty();
        for (const auto& ep : eplans) {
            if (!is_rp_exp_code(ep.dst_code)) all_exp_repacked = false;
            if (ep.is_w1) moe_w1_code[size_t(ep.slot)] = ep.dst_code;
            else moe_w2_code[size_t(ep.slot)] = ep.dst_code;
            const uint64_t base_addr = xa.on ? 0ull : [sec4_chunks[size_t(ep.chunk_id)] gpuAddress] + ep.chunk_off;
            for (int e = 0; e < n_experts; ++e) {
                ExpertGpuDesc& d = edst[size_t(ep.slot) * size_t(n_experts) + size_t(e)];
                if (ep.is_w1) {
                    d.w1_addr = base_addr + uint64_t(e) * ep.per_exp_dst;
                    d.w1_code = ep.dst_code;
                } else {
                    d.w2_addr = base_addr + uint64_t(e) * ep.per_exp_dst;
                    d.w2_code = ep.dst_code;
                }
                d.flags = 0u;
                d.pad = 0u;
            }
        }

        if (xa.on) {
            xa.src.resize(total_exps * 2);
            for (const auto& ep : eplans) {
                const Shard& sh = shard_of(ep.raw->off);
                for (int e = 0; e < n_experts; ++e)
                    xa.src[(size_t(ep.slot) * size_t(n_experts) + size_t(e)) * 2 + (ep.is_w1 ? 0 : 1)] = {
                        sh.fd, ep.raw->off - sh.base + uint64_t(e) * ep.per_exp_raw, ep.per_exp_raw};
            }
            for (const Shard& sh : shards) fcntl(sh.fd, F_NOCACHE, 1);
            xa.slot_of.assign(total_exps, -1);
            xa.owner.assign(xa.nslots, -1);
            xa.heat.assign(total_exps, 0.0);
            xa.stamp.assign(total_exps, 0u);
            xa.dir = edst;
            xa.start(dev);
            fprintf(stderr, "[metal] experts streamed from the drive: %u of %zu fit in %.2f GiB (%zu chunks, TMAX=%u)\n",
                    xa.nslots, total_exps, double(uint64_t(xa.nslots) * xa.slot_bytes) / double(1ull << 30), xa.chunks.size(), TMAX);
        }
        fprintf(stderr, "[metal] GGUF loaded: %d blocks (%zu MoE x %d experts), trunk %.2f GiB (%u repacked, fast=%d), "
                        "experts %zu/%zu repacked (%.2f GiB rp / %.2f GiB raw, all_rp=%d, ws=%.1f GiB) across %zu chunks in %.2fs\n",
                n_blocks, moe_raws.size(), n_experts, double(sec1_cursor) / double(1ull << 30), n_trunk_repacked,
                all_trunk_fast ? 1 : 0, n_exp_tensors_repacked, eplans.size(),
                double(repacked_exp_bytes) / double(1ull << 30), double(tot_raw_exp) / double(1ull << 30),
                all_exp_repacked ? 1 : 0, double(ws) / double(1ull << 30), sec4_chunks.size(), now_s() - t0);

        if (is_gguf && !getenv("NC_FR1")) fr1 = 4u;
        if (!alloc_scratch(err)) return false;
        xa.picks = (const int32_t*)[IDX contents];
        if (!alloc_fast(err)) return false;
        if (resset) {
            [resset commit];
            [resset requestResidency];
            [q addResidencySet:resset];
            resset_committed = true;
        }
        log_kv_startup();
        return true;
    }

    bool load(const std::string& path, const std::string& metallib, uint32_t ctx, std::string& err) {
        maxctx = ctx;
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) { err = "no Metal device"; return false; }
            q = [dev newCommandQueue];
            NSError* ne = nil;
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&ne];
            if (!lib) { err = std::string("metallib: ") + (ne ? [[ne localizedDescription] UTF8String] : "?"); return false; }
        }
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open pack"; return false; }
        struct stat st {};
        fstat(fd, &st);
        map_len = size_t(st.st_size);
        void* p = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) { err = "mmap failed"; return false; }
        map = (uint8_t*)p;
        if (map_len >= 32 && memcmp(map, "GGUF", 4) == 0) {
            munmap(map, map_len);
            map = nullptr;
            return map_gguf_shards(path, err) && load_gguf(err);
        }
        if (!reader.open(path, err, /*metadata_only=*/true)) return false;
        const auto& h = reader.header();
        auto wrap = [&](int sid, id<MTLBuffer> __strong& out) -> bool {
            const auto& s = h.sections[sid];
            if (s.byte_length == 0) return true;
            out = [dev newBufferWithBytesNoCopy:map + s.file_offset length:s.byte_length
                                        options:MTLResourceStorageModeShared deallocator:nil];
            if (!out) { err = "newBufferWithBytesNoCopy failed for section " + std::to_string(sid); return false; }
            return true;
        };
        if (!wrap(1, sec1)) return false;
        if (!wrap(2, sec2)) return false;
        track_buf(sec1);
        track_buf(sec2);
        // Respect macOS recommendedMaxWorkingSetSize (#10564): step down TMAX / maxctx gracefully before pinning.
        {
            const uint64_t pack_bytes = uint64_t(h.sections[1].byte_length) + uint64_t(h.sections[2].byte_length) + uint64_t(h.sections[4].byte_length);
            apply_memory_guard(pack_bytes);
        }
        // residency (create early so build_chunked_sec4 and nb() register all allocations; skipped when tight_ws so macOS can page shared buffers cleanly)
        if (!tight_ws) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
                rd.initialCapacity = 256;
                NSError* e2 = nil;
                resset = [dev newResidencySetWithDescriptor:rd error:&e2];
                if (resset) {
                    [resset addAllocation:sec1];
                    if (sec2) [resset addAllocation:sec2];
                }
            }
        }
        if (!build_chunked_sec4(map, h, reader.experts(), sec3, sec4_chunks, "main", err)) return false;
        if (const auto* b1 = reader.find_section2_blob("draft32k_mxfp4_slab")) dh_slab_off = b1->offset;
        if (const auto* b2 = reader.find_section2_blob("draft32k_ids_i32")) dh_ids_off = b2->offset;
        sec1_off = h.sections[1].file_offset;
        for (const auto& t : reader.trunk_tensors()) {
            Tensor x;
            x.off = t.offset; x.rows = t.rows; x.cols = t.cols; x.code = kernel_code(t.code_id);
            x.fwht = t.fwht128; x.ok = true;
            if (const char* off = getenv("NC_FWHT_OFF")) {  // debug: e=embedding h=lm head t=trunk matrices
                if (t.name == "tok_embeddings.weight" && strchr(off, 'e')) x.fwht = false;
                else if (t.name == "output.weight" && strchr(off, 'h')) x.fwht = false;
                else if (t.name != "tok_embeddings.weight" && t.name != "output.weight" && strchr(off, 't')) x.fwht = false;
            }
            tens[t.name] = x;
        }
        if (!tens.count("sq.e8p_tables")) { err = "pack has no sq.e8p_tables"; return false; }
        e8p_off = tens["sq.e8p_tables"].off;
        if (!init_ones768()) { err = "failed to allocate normalization buffer"; return false; }
        const auto& m = reader.manifest_json();
        (void)m;
        // block lids from manifest
        lids = {0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
                36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 70, 71};
        const int ml[28] = {5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66};
        for (int i = 0; i < 28; ++i) moe_slot[ml[i]] = i;
        if (is_gguf && !getenv("NC_FR1")) fr1 = 4u;
        if (!alloc_scratch(err)) return false;
        if (!alloc_fast(err)) return false;
        if (resset) {
            [resset commit];
            [resset requestResidency];
            [q addResidencySet:resset];
            resset_committed = true;
        }
        log_kv_startup();
        return true;
    }

    // Split Section 4 across multiple page-aligned MTLBuffers (each <= min(maxBufferLength, 16 GiB)) so
    // Compact (30.72 GiB) and Ultra (42.21 GiB) load cleanly on 48 GB Macs (maxBufferLength 28.08 GiB, #10360)
    // as well as 128 GB Macs, with zero-overhead direct GPU pointers in the runtime expert directory.
    bool build_chunked_sec4(uint8_t* fbase, const StrataFileHeaderV12& h,
                            const std::vector<StrataExpertEntryV11>& exps,
                            id<MTLBuffer> __strong& out_dir, std::vector<id<MTLBuffer>>& out_chunks,
                            const char* tag, std::string& err, bool defer_registration = false) {
        const auto& s4 = h.sections[4];
        out_chunks.clear();
        if (exps.empty() || s4.byte_length == 0) { out_dir = nil; return true; }
        const uint64_t page = uint64_t(getpagesize());
        const uint64_t dev_max = uint64_t([dev maxBufferLength]);
        uint64_t chunk_cap = std::min<uint64_t>(dev_max, 16ull << 30);
        if (const char* env_mb = getenv("NC_SEC4_CHUNK_MB")) {
            const uint64_t req = uint64_t(std::max(64, atoi(env_mb))) << 20;
            chunk_cap = std::min<uint64_t>(chunk_cap, req);
        }
        chunk_cap = (chunk_cap / page) * page;
        if (chunk_cap < page) { err = "device maxBufferLength too small"; return false; }

        std::vector<size_t> order(exps.size());
        for (size_t i = 0; i < exps.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return exps[a].body_offset < exps[b].body_offset; });

        struct ChunkSpan { uint64_t start, end; };
        std::vector<ChunkSpan> spans;
        std::vector<uint32_t> exp_chunk(exps.size(), 0u);
        auto align_up_page = [&](uint64_t v) -> uint64_t { return ((v + page - 1) / page) * page; };

        size_t pos = 0;
        while (pos < order.size()) {
            const uint64_t c_start = (exps[order[pos]].body_offset / page) * page;
            uint64_t c_end = std::min<uint64_t>(s4.byte_length, align_up_page(exps[order[pos]].body_offset + exps[order[pos]].body_bytes));
            if (c_end - c_start > chunk_cap) {
                err = std::string("single expert slab exceeds chunk limit (") + tag + ")";
                return false;
            }
            const uint32_t cid = uint32_t(spans.size());
            exp_chunk[order[pos]] = cid;
            ++pos;
            while (pos < order.size()) {
                const auto& e = exps[order[pos]];
                const uint64_t need_end = std::min<uint64_t>(s4.byte_length, align_up_page(e.body_offset + e.body_bytes));
                const uint64_t cand_end = std::max(c_end, need_end);
                if (cand_end - c_start > chunk_cap) break;
                c_end = cand_end;
                exp_chunk[order[pos]] = cid;
                ++pos;
            }
            spans.push_back({c_start, c_end});
        }

        out_chunks.reserve(spans.size());
        for (size_t c = 0; c < spans.size(); ++c) {
            const uint64_t len = spans[c].end - spans[c].start;
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:fbase + s4.file_offset + spans[c].start
                                                       length:size_t(len)
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
            if (!buf) {
                err = "newBufferWithBytesNoCopy failed for section 4 chunk " + std::to_string(c) +
                      " (" + std::to_string(len >> 20) + " MiB, maxBufferLength=" + std::to_string(dev_max >> 20) + " MiB)";
                return false;
            }
            out_chunks.push_back(buf);
            if (!defer_registration) register_buffer(buf);
        }

        const size_t dir_bytes = exps.size() * sizeof(ExpertGpuDesc);
        out_dir = defer_registration ? new_shared_buffer(dir_bytes) : nb(dir_bytes);
        if (!out_dir) { err = "failed to allocate GPU expert directory"; return false; }
        ExpertGpuDesc* dst = (ExpertGpuDesc*)[out_dir contents];
        for (size_t i = 0; i < exps.size(); ++i) {
            const auto& e = exps[i];
            const uint32_t cid = exp_chunk[i];
            const uint64_t base_addr = [out_chunks[cid] gpuAddress];
            const uint64_t rel = e.body_offset - spans[cid].start;
            dst[i].w1_addr = base_addr + rel;
            dst[i].w2_addr = base_addr + rel + uint64_t(e.w2_offset);
            dst[i].w1_code = uint32_t(e.w1_code_id);
            dst[i].w2_code = uint32_t(e.w2_code_id);
            uint32_t fl = uint32_t(e.flags);
            if (e.w1_code_id == CODEC_MXFP4) fl &= ~1u;
            if (e.w2_code_id == CODEC_MXFP4) fl &= ~2u;
            dst[i].flags = fl;
            dst[i].pad = 0u;
        }
        fprintf(stderr, "[metal] sec4 (%s): %.2f GiB across %zu chunk(s) (cap %.2f GiB, dev max %.2f GiB)\n",
                tag, double(s4.byte_length) / double(1ull << 30), out_chunks.size(),
                double(chunk_cap) / double(1ull << 30), double(dev_max) / double(1ull << 30));
        return true;
    }

    std::vector<id<MTLBuffer>> on_boundary;  // see nb()
    id<MTLBuffer> new_shared_buffer(size_t bytes) {
        if (bytes == 0 || uint64_t(bytes) > uint64_t([dev maxBufferLength])) return nil;
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        // On M1, MPSMatrixMultiplication writes wrong rows where its result buffer crosses a 2 GiB boundary of the GPU address space.
        // Take another buffer then, and keep the rejected (never touched) one, so that nothing else is placed on the boundary.
        const bool m1 = [dev supportsFamily:MTLGPUFamilyApple7] && ![dev supportsFamily:MTLGPUFamilyApple8];
        const auto crosses_2g = [&](id<MTLBuffer> buf) {
            return m1 && buf && bytes <= (size_t(1) << 30) && ([buf gpuAddress] >> 31) != (([buf gpuAddress] + bytes - 1) >> 31);
        };
        for (int i = 0; i < 16 && crosses_2g(b); ++i) {
            on_boundary.push_back(b);
            b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        if (crosses_2g(b)) {
            on_boundary.push_back(b);
            fprintf(stderr, "M1 2 GiB GPU-address boundary could not be avoided for %zu-byte buffer\n", bytes);
            return nil;
        }
        // Metal shared buffers are kernel demand-zeroed on first page fault; skip eager memset on large
        // buffers (> 4 MiB, e.g. 128K-1M KV caches) so unused context pages do not force-fault physical RAM.
        if (b && bytes <= (4u << 20)) memset([b contents], 0, bytes);
        return b;
    }

    void register_buffer(id<MTLBuffer> b) {
        if (@available(macOS 15.0, *)) { if (resset) [resset addAllocation:b]; }
        track_buf(b);
    }

    id<MTLBuffer> nb(size_t bytes) {
        id<MTLBuffer> b = new_shared_buffer(bytes);
        if (b) register_buffer(b);
        return b;
    }

    id<MTLBuffer> alloc_kv_buf(size_t bytes) {
        if (bytes == 0 || uint64_t(bytes) > uint64_t([dev maxBufferLength])) return nil;
        return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }

    uint32_t kv_target_cap_for(uint32_t need_cells) const {
        if (!kv_lazy) return maxctx;
        uint32_t cap = std::max<uint32_t>(kv_resident_cells, kKvResidentMinCells);
        while (cap < need_cells && cap < maxctx) {
            const uint32_t step = std::min<uint32_t>(cap, 65536u);
            cap = (cap > maxctx - step) ? maxctx : (cap + step);
        }
        return std::min<uint32_t>(maxctx, cap);
    }

    bool kv_reallocate_to(uint32_t new_cap, uint32_t copy_cells, bool log_event, const char* tag) {
        if (new_cap == kv_cap && SCORES != nil && !kc.empty()) return true;
        if (new_cap == 0u || new_cap > maxctx) return false;
        const double t0 = now_s();
        const uint32_t old_cap = kv_cap;
        const uint64_t old_bytes = kv_total_alloc_bytes();
        const uint32_t new_scores_bq = compute_scores_bq(TMAX, new_cap);
        const size_t new_scores_bytes = size_t(new_scores_bq) * size_t(new_cap) * 4u;
        const size_t new_k_bytes = size_t(new_cap) * size_t(kv_row_bytes(256));
        const size_t new_v_bytes = size_t(new_cap) * size_t(kv_row_bytes(256));
        const size_t new_ik_bytes = size_t(new_cap) * size_t(kv_row_bytes(128));

        // 0) If expert streaming is active and KV is growing, drain queue and shed tail expert chunks first
        //    to make UMA room before allocating the larger KV buffers (#11388 + elastic KV invariant).
        if (xa.on && new_cap > old_cap && !kc.empty()) {
            @autoreleasepool {
                id<MTLCommandBuffer> drain = [q commandBuffer];
                [drain commit];
                [drain waitUntilCompleted];
            }
            const uint64_t want_more = est_kv_plus_scores_bytes(new_cap) > old_bytes ? (est_kv_plus_scores_bytes(new_cap) - old_bytes) : 0ull;
            uint64_t freed = 0;
            while (freed < want_more && xa.chunks.size() > 1 &&
                   uint64_t(xa.chunks.size() - 1) * xa.chunk_slots >= 512ull) {
                id<MTLBuffer> b = xa.chunks.back();
                const uint64_t bsz = uint64_t([b length]);
                xa.drop_chunk();
                if (!sec4_chunks.empty() && sec4_chunks.back() == b) sec4_chunks.pop_back();
                untrack_buf(b);
                if (@available(macOS 15.0, *)) { if (resset) [resset removeAllocation:b]; }
                freed += bsz;
            }
            if (freed > 0) {
                if (@available(macOS 15.0, *)) { if (resset && resset_committed) [resset commit]; }
                fprintf(stderr, "[nc-metal] shed %.1f MiB of streamed expert arena for KV growth (%u experts stay in memory)\n",
                        double(freed) / 1048576.0, xa.nslots);
            }
        }

        // 1) Allocate all replacement buffers first so failure leaves live buffers intact.
        id<MTLBuffer> new_scores = alloc_kv_buf(new_scores_bytes);
        if (!new_scores) return false;
        std::map<int, id<MTLBuffer>> new_kc, new_vc, new_ikc;
        for (int lid : dsa_lids) {
            id<MTLBuffer> bk = alloc_kv_buf(new_k_bytes);
            id<MTLBuffer> bv = alloc_kv_buf(new_v_bytes);
            id<MTLBuffer> bik = alloc_kv_buf(new_ik_bytes);
            if (!bk || !bv || !bik) return false;
            new_kc[lid] = bk;
            new_vc[lid] = bv;
            new_ikc[lid] = bik;
        }

        // 2) Copy valid prefix [0, ncopy) via GPU BlitCommandEncoder on the same command queue `q`.
        //    Submitting on `q` and waiting drains any in-flight pipelined decode CB (e.g. `prev` in submit_decode)
        //    strictly before copying or releasing old buffers — 100% race-free.
        const uint32_t ncopy = std::min<uint32_t>(copy_cells, std::min<uint32_t>(old_cap, new_cap));
        if (!kc.empty()) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (ncopy > 0u) {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    const size_t ck = size_t(ncopy) * size_t(kv_row_bytes(256));
                    const size_t cv = size_t(ncopy) * size_t(kv_row_bytes(256));
                    const size_t cik = size_t(ncopy) * size_t(kv_row_bytes(128));
                    for (int lid : dsa_lids) {
                        [bl copyFromBuffer:kc[lid] sourceOffset:0 toBuffer:new_kc[lid] destinationOffset:0 size:ck];
                        [bl copyFromBuffer:vc[lid] sourceOffset:0 toBuffer:new_vc[lid] destinationOffset:0 size:cv];
                        [bl copyFromBuffer:ikc[lid] sourceOffset:0 toBuffer:new_ikc[lid] destinationOffset:0 size:cik];
                    }
                    [bl endEncoding];
                }
                touch_commit();
                [cb commit];
                [cb waitUntilCompleted];
                touch_commit();
                if ([cb error]) {
                    fprintf(stderr, "[nc-metal] %s blit error: %s\n", tag, [[[cb error] localizedDescription] UTF8String]);
                    return false;
                }
            }
            cur_cb = nil;
        }

        // 3) Synchronize with keep-alive thread & residency set, swap buffers, and drop all old references
        //    so ARC immediately reclaims the old MTLBuffers.
        const bool pin_new = !tight_ws && (!kv_lazy || new_cap <= kv_resident_cells);
        @autoreleasepool {
            std::lock_guard<std::mutex> lk_ka(ka_mu);
            std::vector<id<MTLBuffer>> old_bufs;
            old_bufs.reserve(dsa_lids.size() * 3u + 1u);
            if (SCORES) old_bufs.push_back(SCORES);
            for (int lid : dsa_lids) {
                auto ik = kc.find(lid); if (ik != kc.end() && ik->second) old_bufs.push_back(ik->second);
                auto iv = vc.find(lid); if (iv != vc.end() && iv->second) old_bufs.push_back(iv->second);
                auto ii = ikc.find(lid); if (ii != ikc.end() && ii->second) old_bufs.push_back(ii->second);
            }

            if (@available(macOS 15.0, *)) {
                if (resset) {
                    if (kv_pinned_in_resset) {
                        for (id<MTLBuffer> ob : old_bufs) [resset removeAllocation:ob];
                    }
                    if (pin_new) {
                        [resset addAllocation:new_scores];
                        for (int lid : dsa_lids) {
                            [resset addAllocation:new_kc[lid]];
                            [resset addAllocation:new_vc[lid]];
                            [resset addAllocation:new_ikc[lid]];
                        }
                    }
                    if (resset_committed) {
                        [resset commit];
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(ka_buf_mu);
                if (!old_bufs.empty()) {
                    ka_bufs.erase(
                        std::remove_if(ka_bufs.begin(), ka_bufs.end(), [&](id<MTLBuffer> x) {
                            for (id<MTLBuffer> ob : old_bufs) if (x == ob) return true;
                            return false;
                        }),
                        ka_bufs.end());
                }
                if (pin_new) {
                    ka_bufs.push_back(new_scores);
                    for (int lid : dsa_lids) {
                        ka_bufs.push_back(new_kc[lid]);
                        ka_bufs.push_back(new_vc[lid]);
                        ka_bufs.push_back(new_ikc[lid]);
                    }
                }
            }

            SCORES = new_scores;
            scores_bq = new_scores_bq;
            kc.swap(new_kc);
            vc.swap(new_vc);
            ikc.swap(new_ikc);
            kv_cap = new_cap;
            kv_pinned_in_resset = (resset != nil) && pin_new;
            for (auto& fl : flayers) {
                if (fl.has_mix && !fl.is_gdp) {
                    fl.kc_b = kc[fl.lid];
                    fl.vc_b = vc[fl.lid];
                    fl.ikc_b = ikc[fl.lid];
                }
            }
            old_bufs.clear();
            new_kc.clear();
            new_vc.clear();
            new_ikc.clear();
            new_scores = nil;
        }

        if (log_event) {
            const uint64_t new_bytes = kv_total_alloc_bytes();
            const double delta_mib = (double(int64_t(new_bytes) - int64_t(old_bytes))) / 1048576.0;
            fprintf(stderr,
                    "[nc-metal] %s: %u -> %u cells (copied=%u, kv_alloc=%.1f MiB [%+.1f MiB], pinned=%s, "
                    "metal_alloc=%.1f MiB, footprint=%.1f MiB, %.2f ms)\n",
                    tag, old_cap, new_cap, ncopy, double(new_bytes) / 1048576.0, delta_mib,
                    kv_pinned_in_resset ? "yes" : "no",
                    double([dev currentAllocatedSize]) / 1048576.0,
                    double(proc_phys_footprint_bytes()) / 1048576.0,
                    (now_s() - t0) * 1e3);
        }
        return true;
    }

    bool ensure_kv_capacity(uint32_t need_cells, uint32_t valid_cells) {
        if (need_cells <= kv_cap) return true;
        if (need_cells > maxctx) {
            fprintf(stderr, "[nc-metal] ERROR: requested KV position %u exceeds maxctx=%u\n", need_cells, maxctx);
            return false;
        }
        const uint32_t new_cap = kv_target_cap_for(need_cells);
        if (!kv_reallocate_to(new_cap, valid_cells, /*log_event=*/true, "kv-grow")) {
            fprintf(stderr, "[nc-metal] ERROR: failed to grow KV cache %u -> %u cells (need=%u)\n", kv_cap, new_cap, need_cells);
            return false;
        }
        ++kv_grow_count;
        if (kv_cap > kv_peak_cap) kv_peak_cap = kv_cap;
        return true;
    }

    bool kv_prepare_for_restore(uint32_t use_len) {
        if (use_len > maxctx) return false;
        if (use_len > kv_cap) {
            return ensure_kv_capacity(use_len, 0u);
        }
        if (kv_lazy && kv_cap > kv_resident_cells) {
            const uint32_t target = kv_target_cap_for(use_len);
            if (target < kv_cap) {
                if (kv_reallocate_to(target, 0u, /*log_event=*/true, "kv-shrink")) {
                    ++kv_shrink_count;
                }
            }
        }
        return true;
    }

    bool alloc_scratch(std::string& err) {
        const size_t T = TMAX;
        Sa = nb(T * 3 * 3072 * 4); Sb = nb(T * 3 * 3072 * 4);
        X = nb(T * 3072 * 4); XH = nb(T * 3072 * 4); XS = nb(T * 3072 * 4);
        PROJ = nb(T * 18528 * 4); CO = nb(T * 16896 * 4);
        QN = nb(T * 24 * 128 * 4); KN = nb(T * 24 * 3 * 128 * 4); BETA = nb(T * 72 * 4); DECAY = nb(T * 24 * 4);
        OG = nb(T * 1536 * 4); U = nb(T * 1536 * 4); UH = nb(T * 1536 * 4); UPD = nb(T * 3072 * 4);
        QB = nb(T * 4096 * 4); KB = nb(T * 256 * 4); VB = nb(T * 256 * 4); IKR = nb(T * 128 * 4);
        QIN = nb(T * 3072 * 4); QI = nb(T * 512 * 4); WI = nb(T * 4 * 4);
        SEL = nb(T * 2048 * 4); ATT = nb(T * 4096 * 4); ATTH = nb(T * 4096 * 4);
        RL = nb(T * 512 * 4); IDX = nb(T * 10 * 4); WGT = nb(T * 10 * 4);
        ZIN = nb(T * 768 * 4); ZINH = nb(T * 768 * 4);
        HQ = nb((T * 10 + 8) * 4096 * 4); AQ = nb((T * 10 + 8) * 4096 * 4); AHQ = nb((T * 10 + 8) * 4096 * 4); YQ = nb(T * 10 * 768 * 4);
        AQH = nb((T * 10 + 8) * 4096 * 2); AHQH = nb((T * 10 + 8) * 4096 * 2);
        ZN = nb(T * 768 * 4); XSH = nb(T * 3072 * 4); ZNH = nb(T * 768 * 4); UPD2 = nb(T * 3072 * 4);
        HD = nb(T * 12288 * 4); HDH = nb(T * 12288 * 4); SH = nb(T * 4096 * 4); SHH = nb(T * 4096 * 4);
        MCNT = nb(512 * 4); MCUR = nb(512 * 4); MOFF = nb(513 * 4); MMETA = nb(16);
        MTILES = nb((size_t(512) + T * 10) * 16); MORD = nb(size_t(T) * 10 * 4);
        IDS = nb(T * 4); LOGITS = nb(size_t(8) * 262144 * 4); PV = nb(512 * 4); PI = nb(512 * 4); OUTTOK = nb(64);
        dsa_lids.clear();
        for (int lid : lids) {
            const std::string pf = attn_pf(lid);
            if (tens.count(pf + "w_gdp_in.weight") || tens.count(pf + "wgate.weight")) {
                gdp_idx[lid] = int(gdp_idx.size());
            } else if (tens.count(pf + "wq.weight")) {
                dsa_lids.push_back(lid);
            }
        }
        const uint32_t init_cap = (kv_cap > 0u) ? std::min<uint32_t>(kv_cap, maxctx) : maxctx;
        kv_cap = 0u;
        if (!kv_reallocate_to(init_cap, 0u, /*log_event=*/false, "kv-init")) {
            err = "KV/indexer cache allocation failed for kv_cap=" + std::to_string(init_cap);
            return false;
        }
        kv_peak_cap = kv_cap;
        CONVALL = nb(std::max<size_t>(1, gdp_idx.size()) * 16896 * 3 * 4);
        RECALL = nb(std::max<size_t>(1, gdp_idx.size()) * 196608 * 4);
        if (!Sa || !Sb || !X || !XH || !XS || !PROJ || !CO ||
            !QN || !KN || !BETA || !DECAY || !OG || !U || !UH || !UPD ||
            !QB || !KB || !VB || !IKR || !QIN || !QI || !WI ||
            !SEL || !SCORES || !ATT || !ATTH || !RL || !IDX || !WGT ||
            !ZIN || !ZINH || !HQ || !AQ || !AHQ || !YQ || !AQH || !AHQH ||
            !ZN || !XSH || !ZNH || !UPD2 || !HD || !HDH || !SH || !SHH ||
            !MCNT || !MCUR || !MOFF || !MMETA || !MTILES || !MORD ||
            !IDS || !LOGITS || !PV || !PI || !OUTTOK || !CONVALL || !RECALL) {
            err = "scratch allocation failed";
            return false;
        }
        return true;
    }

    void reset_for(uint32_t next_need_cells) {
        tok_slot = 0;
        chain_ids = false;
        memset([CONVALL contents], 0, [CONVALL length]);
        memset([RECALL contents], 0, [RECALL length]);
        if (next_need_cells > 0u) {
            (void)kv_prepare_for_restore(next_need_cells);
        } else if (kv_lazy && kv_cap > kv_resident_cells) {
            if (kv_reallocate_to(kv_resident_cells, 0u, /*log_event=*/true, "kv-shrink")) {
                ++kv_shrink_count;
            }
        }
    }

    void reset() { reset_for(0u); }

    id<MTLComputePipelineState> try_pso(const char* name) {
        auto pit = pso_ptr.find(name);
        if (pit != pso_ptr.end()) return pit->second;
        auto it = pso.find(name);
        if (it != pso.end()) {
            pso_ptr.emplace(name, it->second);
            return it->second;
        }
        if (!lib || !dev) return nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!f) return nil;
        NSError* ne = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&ne];
        if (!p) return nil;
        pso[name] = p;
        pso_ptr.emplace(name, p);
        return p;
    }
    id<MTLComputePipelineState> P(const char* name) {
        auto pit = pso_ptr.find(name);
        if (pit != pso_ptr.end()) return pit->second;
        auto it = pso.find(name);
        if (it != pso.end()) {
            pso_ptr.emplace(name, it->second);
            return it->second;
        }
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!f) { fprintf(stderr, "missing kernel %s\n", name); exit(2); }
        NSError* ne = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&ne];
        // These kernels are dispatched with 1024 threads per threadgroup, but on M1 (Apple7) they compile to a lower limit (512 to 896),
        // and dispatching above it gives undefined results. Ask the compiler for a 1024-thread build when the default one is smaller.
        static const std::set<std::string> tg1024 = {"nc_gdp_step", "nc_expert_s1", "nc_gemv_act_rot_1", "nc_gemv_act_rot_2",
                                                     "nc_gemv_act_rot_3", "nc_gemv_act_rot_4", "nc_gemv_act_rot_8",
                                                     "nc_dsa_topk", "nc_dsa_topk_p4", "nc_argmax1", "nc_argmax2"};
        if (p && [p maxTotalThreadsPerThreadgroup] < 1024 && tg1024.count(name)) {
            MTLComputePipelineDescriptor* pd = [[MTLComputePipelineDescriptor alloc] init];
            pd.computeFunction = f;
            pd.maxTotalThreadsPerThreadgroup = 1024;
            p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&ne];
            if (p && [p maxTotalThreadsPerThreadgroup] < 1024) {
                fprintf(stderr, "PSO %s maxTotalThreadsPerThreadgroup=%lu < 1024\n", name,
                        (unsigned long)[p maxTotalThreadsPerThreadgroup]);
                exit(2);
            }
        }
        if (!p) { fprintf(stderr, "PSO %s failed: %s\n", name, [[ne localizedDescription] UTF8String]); exit(2); }
        pso[name] = p;
        pso_ptr.emplace(name, p);
        if (getenv("NC_PSOINFO")) fprintf(stderr, "PSO %-26s maxThreads %4lu width %lu tgmem %lu\n", name, (unsigned long)[p maxTotalThreadsPerThreadgroup], (unsigned long)[p threadExecutionWidth], (unsigned long)[p staticThreadgroupMemoryLength]);
        return p;
    }

    const Tensor& T_(const std::string& n) {
        auto it = tens.find(n);
        if (it == tens.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(3); }
        return it->second;
    }
    bool has(const std::string& n) const { return tens.count(n) != 0; }

    // ---- encode helpers ----
    id<MTLComputeCommandEncoder> E = nil;
    bool conc = false;  // concurrent dispatch (explicit barriers; measured slower than the serial encoder, off by default) (independent kernels may overlap; hazards on tracked buffers are still ordered)
    void mark_sec4_used(id<MTLComputeCommandEncoder> enc) {
        if (!enc) return;
        const size_t n1 = sec4_chunks.size(), n2 = mtp.sec4_chunks.size();
        if (n1 + n2 == 0) return;
        id<MTLResource> stack_res[128];
        if (n1 + n2 <= 128) {
            size_t k = 0;
            for (id<MTLBuffer> b : sec4_chunks) stack_res[k++] = b;
            for (id<MTLBuffer> b : mtp.sec4_chunks) stack_res[k++] = b;
            [enc useResources:stack_res count:k usage:MTLResourceUsageRead];
        } else {
            std::vector<id<MTLResource>> res;
            res.reserve(n1 + n2);
            for (id<MTLBuffer> b : sec4_chunks) res.push_back(b);
            for (id<MTLBuffer> b : mtp.sec4_chunks) res.push_back(b);
            [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
        }
    }
    id<MTLComputeCommandEncoder> new_encoder() {
        id<MTLComputeCommandEncoder> enc = conc ? [cur_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cur_cb computeCommandEncoder];
        mark_sec4_used(enc);
        return enc;
    }

    // per-kernel profiling (NC_PROF=1): one encoder per dispatch with stage-boundary timestamps
    bool prof = false;
    id<MTLCounterSampleBuffer> csb = nil;
    std::vector<const char*> pnames;
    std::map<std::string, std::pair<int, double>> pagg;  // name -> (count, seconds)
    double ticks_per_s = 0;
    id<MTLCommandBuffer> cur_cb = nil;
    void prof_init() {
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> cs in [dev counterSets])
            if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
        if (!ts || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) { fprintf(stderr, "no timestamp counters\n"); return; }
        MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = 4096;
        NSError* ne = nil;
        csb = [dev newCounterSampleBufferWithDescriptor:d error:&ne];
        if (!csb) { fprintf(stderr, "counter buffer failed\n"); return; }
        MTLTimestamp c0 = 0, g0 = 0, c1 = 0, g1 = 0;
        [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
        usleep(100000);
        [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
        ticks_per_s = double(g1 - g0) / (double(c1 - c0) * 1e-9);
        prof = true;
    }
    void PSO_SET(const char* nm) {
        id<MTLComputePipelineState> p = P(nm);
        if (prof && cur_cb && pnames.size() < 2040) {
            [E endEncoding];
            MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
            d.sampleBufferAttachments[0].sampleBuffer = csb;
            d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * pnames.size();
            d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * pnames.size() + 1;
            pnames.push_back(nm);
            E = [cur_cb computeCommandEncoderWithDescriptor:d];
            mark_sec4_used(E);
        }
        if (conc && cur_cb && !prof) {
            if (!nobar) [E memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        nobar = false;
        [E setComputePipelineState:p];
    }
    bool nobar = false;  // next dispatch may overlap the previous one (independent work)
    void prof_collect() {
        if (!prof || pnames.empty()) return;
        NSData* data = [csb resolveCounterRange:NSMakeRange(0, 2 * pnames.size())];
        const MTLCounterResultTimestamp* r = (const MTLCounterResultTimestamp*)[data bytes];
        for (size_t i = 0; i < pnames.size(); ++i) {
            const uint64_t a = r[2 * i].timestamp, b = r[2 * i + 1].timestamp;
            if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
            auto& e = pagg[pnames[i]];
            e.first++;
            e.second += double(b - a) / ticks_per_s;
        }
        pnames.clear();
    }
    void prof_print(int ntok) {
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& kv : pagg) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; }
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "---- kernel profile (per token, %d tokens, sum of kernel times %.2f ms) ----\n", ntok, tot / ntok * 1e3);
        for (auto& e : v)
            fprintf(stderr, "%-24s %5.1f calls  %8.3f ms  (%4.1f%%)\n", e.second.c_str(), double(pagg[e.second].first) / ntok, e.first / ntok * 1e3,
                    100.0 * e.first / tot);
    }

    // ---- prefill dense GEMM on the GPU matrix units through MPS: dequantize W to fp16, A to fp16, fp32 result ----
    bool use_mps = true, use_mpp = true; uint32_t force_ts = 0, expert_t128 = 64;
    bool use_dense_mpp = getenv("NC_DENSE_MPP") != nullptr;
    uint32_t mps_min_m = 128;
    id<MTLBuffer> XHH = nil, WHH = nil;
    bool mps_half_failed = false, mps_float_failed = false;
    std::map<uint64_t, MPSMatrixMultiplication*> mps_cache;

    bool mps_gemm(const Tensor& w, id<MTLBuffer> x, uint32_t ldx, id<MTLBuffer> y, size_t yoff, uint32_t ldy, uint32_t M, bool acc) {
        if (mps_half_failed) return false;
        if (!XHH) {
            // Only retain the pair in the residency set and keepalive list once both exist.
            id<MTLBuffer> xh = new_shared_buffer(size_t(TMAX) * 12288 * 2);
            id<MTLBuffer> wh = xh ? new_shared_buffer(size_t(58) * 1000 * 1000 * 2) : nil;
            if (!wh) { mps_half_failed = true; return false; }
            XHH = xh;
            WHH = wh;
            register_buffer(XHH);
            register_buffer(WHH);
        }
        GemvP p{w.rows, w.cols, ldx, ldy, M, 0u, w.code, 0};
        PSO_SET("nc_f2h");
        [E setBuffer:x offset:0 atIndex:0];
        [E setBuffer:XHH offset:0 atIndex:1];
        [E setBytes:&p length:sizeof(p) atIndex:2];
        [E dispatchThreads:MTLSizeMake(size_t(M) * (w.cols / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PSO_SET("nc_dequant_h");
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:WHH offset:0 atIndex:1];
        [E setBytes:&p length:sizeof(p) atIndex:2];
        [E setBuffer:E8F offset:0 atIndex:3];
        [E dispatchThreads:MTLSizeMake(size_t(w.rows) * (w.cols / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [E endEncoding];
        const uint64_t key = (uint64_t(M) << 40) ^ (uint64_t(w.rows) << 20) ^ uint64_t(w.cols) ^ (acc ? (1ull << 62) : 0ull);
        MPSMatrixMultiplication* mm = mps_cache[key];
        if (!mm) {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M
                                                  resultColumns:w.rows interiorColumns:w.cols alpha:1.0 beta:(acc ? 1.0 : 0.0)];
            mps_cache[key] = mm;
        }
        MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.cols rowBytes:size_t(w.cols) * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* db = [MPSMatrixDescriptor matrixDescriptorWithRows:w.rows columns:w.cols rowBytes:size_t(w.cols) * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.rows rowBytes:size_t(ldy) * 4
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:XHH descriptor:da];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:WHH descriptor:db];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:y offset:yoff descriptor:dc];
        [mm encodeToCommandBuffer:cur_cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        E = new_encoder();
        return true;
    }

    id<MTLBuffer> WHF = nil;
    bool mps_gemm_f32(const Tensor& w, id<MTLBuffer> x, uint32_t ldx, id<MTLBuffer> y, uint32_t M) {
        if (mps_float_failed) return false;
        if (!WHF) WHF = nb(size_t(2) * 1000 * 1000 * 4);
        if (!WHF) { mps_float_failed = true; return false; }
        GemvP p{w.rows, w.cols, ldx, w.rows, M, 0u, w.code, 0};
        PSO_SET("nc_dequant_f");
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:WHF offset:0 atIndex:1];
        [E setBytes:&p length:sizeof(p) atIndex:2];
        [E setBuffer:E8F offset:0 atIndex:3];
        [E dispatchThreads:MTLSizeMake(size_t(w.rows) * (w.cols / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [E endEncoding];
        const uint64_t key = (1ull << 63) ^ (uint64_t(M) << 40) ^ (uint64_t(w.rows) << 20) ^ uint64_t(w.cols);
        MPSMatrixMultiplication* mm = mps_cache[key];
        if (!mm) {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M
                                                  resultColumns:w.rows interiorColumns:w.cols alpha:1.0 beta:0.0];
            mps_cache[key] = mm;
        }
        MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.cols rowBytes:size_t(ldx) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* db = [MPSMatrixDescriptor matrixDescriptorWithRows:w.rows columns:w.cols rowBytes:size_t(w.cols) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.rows rowBytes:size_t(w.rows) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:x descriptor:da];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:WHF descriptor:db];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:y descriptor:dc];
        [mm encodeToCommandBuffer:cur_cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        E = new_encoder();
        return true;
    }

    void gemv(const Tensor& w, id<MTLBuffer> x, size_t xoff, uint32_t ldx, id<MTLBuffer> y, size_t yoff, uint32_t ldy,
              uint32_t M, bool acc, bool exact = false) {
        if (use_mps && exact && !acc && cur_cb && M >= mps_min_m && xoff == 0 && yoff == 0 && w.code != 0 && ldy == w.rows &&
            (w.cols % 256u) == 0u && size_t(w.rows) * w.cols <= 2000000ull) {
            if (mps_gemm_f32(w, x, ldx, y, M)) return;
        }
        if (use_dense_mpp && use_mpp && !is_gguf && !exact && M >= gemm_min_m && w.code != 0 && (w.cols % 64u) == 0u) {
            const uint32_t bm = (M >= 64) ? 64u : 32u;
            PSO_SET(bm == 64u ? "nc_dense_gemm_mpp_64" : "nc_dense_gemm_mpp_32");
            [E setBuffer:sec1 offset:w.off atIndex:0];
            [E setBuffer:x offset:xoff atIndex:1];
            [E setBuffer:y offset:yoff atIndex:2];
            GemvP gp{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
            [E setBytes:&gp length:sizeof(gp) atIndex:3];
            [E setBuffer:E8F offset:0 atIndex:4];
            [E dispatchThreadgroups:MTLSizeMake((w.rows + rb_mpp - 1) / rb_mpp, (M + bm - 1) / bm, 1)
                 threadsPerThreadgroup:MTLSizeMake(rb_mpp * 2, 1, 1)];
            return;
        }
        if (use_mps && !exact && cur_cb && M >= mps_min_m && xoff == 0 && (yoff & 255u) == 0u && w.code != 0 &&
            w.rows >= 64u && (w.cols % 256u) == 0u && size_t(w.rows) * w.cols <= 58000000ull) {
            if (mps_gemm(w, x, ldx, y, yoff, ldy, M, acc)) return;
        }
        if (!exact && M >= gemm_min_m && w.code != 0) {
            const bool big = force_bm ? (force_bm == 64) : (M >= 64);
            if ((w.code == MC_F32 || w.code == MC_BF16) && big) {
                PSO_SET("nc_gemm_f32_64");
                [E setBuffer:sec1 offset:w.off atIndex:0];
                [E setBuffer:x offset:xoff atIndex:1];
                [E setBuffer:y offset:yoff atIndex:2];
                GemvP gp{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
                [E setBytes:&gp length:sizeof(gp) atIndex:3];
                [E dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            PSO_SET(big ? "nc_gemm_64" : "nc_gemm_32");
            [E setBuffer:sec1 offset:w.off atIndex:0];
            [E setBuffer:x offset:xoff atIndex:1];
            [E setBuffer:y offset:yoff atIndex:2];
            GemvP gp{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
            [E setBytes:&gp length:sizeof(gp) atIndex:3];
            [E setBuffer:E8F offset:0 atIndex:4];
            const uint32_t bm = big ? 64 : 32;
            [E dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, (M + bm - 1) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const uint32_t nt = (M == 1) ? 1 : (M == 2) ? 2 : (M == 3) ? 3 : (M == 4) ? 4 : 8;
        if ((w.code == 4u || w.code == 8u || w.code == MC_IQ4_XS || w.code == MC_Q4_K || w.code == MC_Q8_0 ||
             w.code == MC_RP_Q8_0 || w.code == MC_RP_Q3 || w.code == MC_RP_Q4_3S || w.code == MC_RP_Q4_3XXS) &&
            nt <= 4u && (w.rows & 1u) == 0u && M == nt) {
            const char* nm = nullptr;
            if (w.code == 4u) nm = (nt == 1) ? "nc_gemv_s4_1" : (nt == 2) ? "nc_gemv_s4_2" : (nt == 3) ? "nc_gemv_s4_3" : "nc_gemv_s4_4";
            else if (w.code == 8u) nm = (nt == 1) ? "nc_gemv_s8_1" : (nt == 2) ? "nc_gemv_s8_2" : (nt == 3) ? "nc_gemv_s8_3" : "nc_gemv_s8_4";
            else if (w.code == MC_IQ4_XS) nm = (nt == 1) ? "nc_gemv_iq4xs_1" : (nt == 2) ? "nc_gemv_iq4xs_2" : (nt == 3) ? "nc_gemv_iq4xs_3" : "nc_gemv_iq4xs_4";
            else if (w.code == MC_Q4_K) nm = (nt == 1) ? "nc_gemv_q4_k_1" : (nt == 2) ? "nc_gemv_q4_k_2" : (nt == 3) ? "nc_gemv_q4_k_3" : "nc_gemv_q4_k_4";
            else if (w.code == MC_RP_Q8_0) nm = (nt == 1) ? "nc_gemv_rp_q8_0_1" : (nt == 2) ? "nc_gemv_rp_q8_0_2" : (nt == 3) ? "nc_gemv_rp_q8_0_3" : "nc_gemv_rp_q8_0_4";
            else if (w.code == MC_Q8_0) nm = (nt == 1) ? "nc_gemv_q8_0_1" : (nt == 2) ? "nc_gemv_q8_0_2" : (nt == 3) ? "nc_gemv_q8_0_3" : "nc_gemv_q8_0_4";
            else if (w.code == MC_RP_Q3) nm = (nt == 1) ? "nc_gemv_rp_q3_1" : (nt == 2) ? "nc_gemv_rp_q3_2" : (nt == 3) ? "nc_gemv_rp_q3_3" : "nc_gemv_rp_q3_4";
            else if (w.code == MC_RP_Q4_3XXS) nm = (nt == 1) ? "nc_gemv_rp_q4_3xxs_1" : (nt == 2) ? "nc_gemv_rp_q4_3xxs_2" : (nt == 3) ? "nc_gemv_rp_q4_3xxs_3" : "nc_gemv_rp_q4_3xxs_4";
            else nm = (nt == 1) ? "nc_gemv_rp_q4_3s_1" : (nt == 2) ? "nc_gemv_rp_q4_3s_2" : (nt == 3) ? "nc_gemv_rp_q4_3s_3" : "nc_gemv_rp_q4_3s_4";
            PSO_SET(nm);
            [E setBuffer:sec1 offset:w.off atIndex:0];
            [E setBuffer:x offset:xoff atIndex:1];
            [E setBuffer:y offset:yoff atIndex:2];
            GemvP p{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
            [E setBytes:&p length:sizeof(p) atIndex:3];
            [E dispatchThreadgroups:MTLSizeMake((w.rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const char* nm = nullptr;
        if (is_gguf) {
            if (is_gguf_fast_code(w.code))
                nm = (nt == 1) ? "nc_gemv_gguf_1" : (nt == 2) ? "nc_gemv_gguf_2" : (nt == 3) ? "nc_gemv_gguf_3" : (nt == 4) ? "nc_gemv_gguf_4" : "nc_gemv_gguf_8";
            else
                nm = (nt == 1) ? "nc_gemv_iq_1" : (nt == 2) ? "nc_gemv_iq_2" : (nt == 3) ? "nc_gemv_iq_3" : (nt == 4) ? "nc_gemv_iq_4" : "nc_gemv_iq_8";
        } else {
            nm = (nt == 1) ? "nc_gemv_1" : (nt == 2) ? "nc_gemv_2" : (nt == 3) ? "nc_gemv_3" : (nt == 4) ? "nc_gemv_4" : "nc_gemv_8";
        }
        PSO_SET(nm);
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:x offset:xoff atIndex:1];
        [E setBuffer:y offset:yoff atIndex:2];
        GemvP p{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
        [E setBytes:&p length:sizeof(p) atIndex:3];
        [E setBuffer:E8F offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake((w.rows + 7) / 8, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // y = W.(x rotated if the tensor is stored rotated)
    void gemv_t(const Tensor& w, id<MTLBuffer> xr, id<MTLBuffer> xh, uint32_t ldx, id<MTLBuffer> y, uint32_t ldy, uint32_t M, bool acc) {
        gemv(w, w.fwht ? xh : xr, 0, ldx, y, 0, ldy, M, acc);
    }

    void fwht(id<MTLBuffer> in, id<MTLBuffer> out, uint32_t K, uint32_t M, bool relu2) {
        PSO_SET("nc_fwht128");
        [E setBuffer:in offset:0 atIndex:0];
        [E setBuffer:out offset:0 atIndex:1];
        [E setBytes:&K length:4 atIndex:2];
        uint32_t r = relu2 ? 1 : 0;
        [E setBytes:&r length:4 atIndex:3];
        [E dispatchThreads:MTLSizeMake(size_t(M) * (K / 128) * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void wide_read_rms(id<MTLBuffer> st, size_t stoff, const std::string& rl, const std::string& nw, id<MTLBuffer> out, size_t outoff,
                       uint32_t M) {
        PSO_SET("nc_wide_read_rms");
        [E setBuffer:st offset:stoff atIndex:0];
        [E setBuffer:sec1 offset:T_(rl).off atIndex:1];
        [E setBuffer:sec1 offset:T_(nw).off atIndex:2];
        [E setBuffer:out offset:outoff atIndex:3];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:4];
        set_u32(is_gguf ? 1u : 0u, 5);
        [E dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    float host_sigmoid(float v) const { return 1.0f / (1.0f + std::exp(-v)); }
    void wide_write(id<MTLBuffer> pre, id<MTLBuffer> out, const std::string& wl, const std::string& rt, uint32_t M) {
        PSO_SET("nc_wide_write4d");
        [E setBuffer:pre offset:0 atIndex:0];
        [E setBuffer:UPD offset:0 atIndex:1];
        [E setBuffer:sec1 offset:T_(wl).off atIndex:2];
        [E setBuffer:sec1 offset:T_(rt).off atIndex:3];
        [E setBuffer:out offset:0 atIndex:4];
        set_u32(is_gguf ? 1u : 0u, 5);
        const uint32_t n4 = M * 3 * 768;
        [E dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void relu2_inplace(id<MTLBuffer> buf, uint32_t n) {
        PSO_SET("nc_relu2");
        [E setBuffer:buf offset:0 atIndex:0];
        [E setBuffer:buf offset:0 atIndex:1];
        [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void set_u32(uint32_t v, int idx) { [E setBytes:&v length:4 atIndex:idx]; }

    // ---- one forward pass over T tokens at positions pos0.. ; logits for rows [lrow0, lrow0 + nlog) ----
    void encode_forward(uint32_t T, uint32_t pos0, uint32_t lrow0, uint32_t nlog, bool want_argmax) {
        // embedding
        {
            const Tensor& te = T_("tok_embeddings.weight");
            PSO_SET("nc_embed");
            [E setBuffer:sec1 offset:te.off atIndex:0];
            [E setBuffer:IDS offset:0 atIndex:1];
            [E setBuffer:Sa offset:0 atIndex:2];
            [E setBuffer:E8F offset:0 atIndex:3];
            set_u32(te.code, 4);
            set_u32(te.fwht ? 1 : 0, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        if (img_patch_n > 0 && IMG_EMB != nil && IMG_ROWS != nil) {
            PSO_SET("nc_embed_patch_img");
            [E setBuffer:IMG_EMB offset:0 atIndex:0];
            [E setBuffer:IMG_ROWS offset:0 atIndex:1];
            [E setBuffer:Sa offset:0 atIndex:2];
            [E dispatchThreadgroups:MTLSizeMake(img_patch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        id<MTLBuffer> a = Sa, b = Sb;
        int nblk = 0;
        bool x_ready = false;  // X / XH already hold the next block-input read (produced by the preceding write_read)
        auto first_read = [&](size_t i) -> std::pair<std::string, std::string> {
            const std::string pf = "layers." + std::to_string(lids[i]) + ".";
            if (has(pf + "attention_norm.weight")) return {pf + "attention_connection.reader.read_logit", pf + "attention_norm.weight"};
            return {pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight"};
        };
        for (size_t i = 0; i < lids.size(); ++i) {
            const int lid = lids[i];
            const std::string pf = "layers." + std::to_string(lid) + ".";
            id<MTLBuffer> cur = a;
            const bool has_ffn = has(pf + "ffn_norm.weight");
            if (has(pf + "attention_norm.weight")) {
                if (!x_ready) {
                    wide_read_rms(a, 0, pf + "attention_connection.reader.read_logit", pf + "attention_norm.weight", X, 0, T);
                    if (!is_gguf) fwht(X, XH, 3072, T, false);
                }
                x_ready = false;
                if (has(pf + "attention.w_gdp_in.weight") || has(pf + "attention.wgate.weight")) { if (!skip_g) encode_gdp(lid, T); }
                else { if (!skip_a) encode_dsa(lid, T, pos0); }
                if (has_ffn && (fuse_wr & 1)) {
                    // attention write + the ffn read of the new stream (+ its rotation) in one pass
                    write_read(a, b, pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit",
                               pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight", T);
                    x_ready = true;
                } else {
                    wide_write(a, b, pf + "attention_connection.writer.write_logit",
                               pf + "attention_connection.writer.discount.retention_logit", T);
                }
                cur = b;
            }
            if (has_ffn) {
                if (!x_ready) {
                    wide_read_rms(cur, 0, pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight", X, 0, T);
                    if (!is_gguf) fwht(X, XH, 3072, T, false);
                }
                x_ready = false;
                if (has(pf + "ffn.ffn.w1.weight")) {
                    const Tensor& dw1 = T_(pf + "ffn.ffn.w1.weight");
                    const Tensor& dw2 = T_(pf + "ffn.ffn.w2.weight");
                    gemv_t(dw1, X, XH, 3072, HD, 12288, T, false);
                    if (dw2.fwht) {
                        fwht(HD, HDH, 12288, T, true);
                        gemv_t(dw2, HDH, HDH, 12288, UPD, 3072, T, false);
                    } else {
                        relu2_inplace(HD, T * 12288u);
                        gemv(dw2, HD, 0, 12288, UPD, 0, 3072, T, false);
                    }
                } else {
                    encode_moe(lid, T, a);
                }
                if ((fuse_wr & 2) && i + 1 < lids.size()) {
                    // ffn write + the next block's first read in one pass
                    auto nx = first_read(i + 1);
                    write_read(cur, a, pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", nx.first,
                               nx.second, T);
                    x_ready = true;
                } else {
                    wide_write(cur, a, pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", T);
                }
            } else if (cur == b) {
                std::swap(a, b);
            }
            ++nblk;
            trace_flush(a, T);
            if (nblk >= max_blocks) return;
        }
        if (a != Sa) { /* streams ended in Sb: keep pointer */ }
        final_a = a;
        // final norm + lm head
        if (save_h) {
            wide_read_rms(a, 0, "wide_residual_readout.read_logit", "norm.weight", X, 0, T);
            copy_rows(X, 0, HFINP, 0, T * 3072 / 4);
        }
        if (nlog == 0) return;
        wide_read_rms(a, size_t(lrow0) * 3 * 3072 * 4, "wide_residual_readout.read_logit", "norm.weight", X, 0, nlog);
        const Tensor& lm = T_("output.weight");
        if (lm.fwht) fwht(X, XH, 3072, nlog, false);
        gemv(lm, lm.fwht ? XH : X, 0, 3072, LOGITS, 0, 262144, nlog, false);
        if (want_argmax) {
            PSO_SET("nc_argmax1");
            [E setBuffer:LOGITS offset:0 atIndex:0];
            [E setBuffer:PV offset:0 atIndex:1];
            [E setBuffer:PI offset:0 atIndex:2];
            set_u32(262144, 3);
            [E dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            PSO_SET("nc_argmax2");
            [E setBuffer:PV offset:0 atIndex:0];
            [E setBuffer:PI offset:0 atIndex:1];
            [E setBuffer:OUTTOK offset:0 atIndex:2];
            set_u32(256, 3);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
    }
    id<MTLBuffer> final_a = nil;

    void encode_gdp(int lid, uint32_t T) {
        const std::string pf = attn_pf(lid);
        if (has(pf + "w_gdp_in.weight")) {
            gemv_t(T_(pf + "w_gdp_in.weight"), X, XH, 3072, PROJ, 18528, T, false);
        } else {
            static const char* kParts[6] = {"wq.weight", "wk.weight", "wv.weight", "wgate.weight", "wdecay.weight", "wbeta.weight"};
            static const uint32_t kOffs[6] = {0u, 3072u, 12288u, 16896u, 18432u, 18456u};
            for (int p = 0; p < 6; ++p) {
                const Tensor& w = T_(pf + kParts[p]);
                gemv(w, w.fwht ? XH : X, 0, 3072, PROJ, size_t(kOffs[p]) * 4u, 18528, T, false);
            }
        }
        PSO_SET("nc_gdp_conv");
        [E setBuffer:PROJ offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_(pf + "w_conv1d.weight").off atIndex:1];
        [E setBuffer:CONVALL offset:size_t(gdp_idx[lid]) * 16896 * 3 * 4 atIndex:2];
        [E setBuffer:CO offset:0 atIndex:3];
        set_u32(T, 4);
        set_u32(is_gguf ? 1u : 0u, 5);
        [E dispatchThreads:MTLSizeMake(16896, (T + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        PSO_SET("nc_gdp_prep");
        [E setBuffer:CO offset:0 atIndex:0];
        [E setBuffer:PROJ offset:0 atIndex:1];
        [E setBuffer:sec1 offset:T_(pf + "decay.A_log").off atIndex:2];
        [E setBuffer:sec1 offset:T_(pf + "decay.dt_bias").off atIndex:3];
        [E setBuffer:QN offset:0 atIndex:4];
        [E setBuffer:KN offset:0 atIndex:5];
        [E setBuffer:BETA offset:0 atIndex:6];
        [E setBuffer:DECAY offset:0 atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(T, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        PSO_SET(gs8 ? "nc_gdp_scan8" : "nc_gdp_scan");
        [E setBuffer:QN offset:0 atIndex:0];
        [E setBuffer:KN offset:0 atIndex:1];
        [E setBuffer:CO offset:0 atIndex:2];
        [E setBuffer:BETA offset:0 atIndex:3];
        [E setBuffer:DECAY offset:0 atIndex:4];
        [E setBuffer:RECALL offset:size_t(gdp_idx[lid]) * 196608 * 4 atIndex:5];
        [E setBuffer:OG offset:0 atIndex:6];
        set_u32(T, 7);
        if (gs8) [E dispatchThreadgroups:MTLSizeMake(4, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else [E dispatchThreadgroups:MTLSizeMake(8, 24, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PSO_SET("nc_gdp_post");
        [E setBuffer:OG offset:0 atIndex:0];
        [E setBuffer:PROJ offset:0 atIndex:1];
        [E setBuffer:sec1 offset:T_(pf + "o_norm.weight").off atIndex:2];
        [E setBuffer:U offset:0 atIndex:3];
        [E dispatchThreadgroups:MTLSizeMake(T, 24, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        const Tensor& gwo = T_(pf + "wo.weight");
        if (gwo.fwht) fwht(U, UH, 1536, T, false);
        gemv_t(gwo, U, UH, 1536, UPD, 3072, T, false);
    }

    void encode_dsa(int lid, uint32_t T, uint32_t pos0) {
        const std::string pf = attn_pf(lid);
        gemv_t(T_(pf + "wq.weight"), X, XH, 3072, QB, 4096, T, false);
        gemv_t(T_(pf + "wk.weight"), X, XH, 3072, KB, 256, T, false);
        gemv_t(T_(pf + "wv.weight"), X, XH, 3072, VB, 256, T, false);
        gemv(T_(pf + "indexer.wk.weight"), X, 0, 3072, IKR, 0, 128, T, false);
        PSO_SET(kv_q8 ? "nc_dsa_kv_write_q8" : "nc_dsa_kv_write");
        [E setBuffer:KB offset:0 atIndex:0];
        [E setBuffer:VB offset:0 atIndex:1];
        [E setBuffer:IKR offset:0 atIndex:2];
        [E setBuffer:sec1 offset:T_(pf + "indexer.k_norm.weight").off atIndex:3];
        [E setBuffer:sec1 offset:T_(pf + "indexer.k_norm.bias").off atIndex:4];
        [E setBuffer:kc[lid] offset:0 atIndex:5];
        [E setBuffer:vc[lid] offset:0 atIndex:6];
        [E setBuffer:ikc[lid] offset:0 atIndex:7];
        set_u32(pos0, 8);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (pos0 + T > 2048u) {
            // indexer
            PSO_SET("nc_layernorm");
            [E setBuffer:X offset:0 atIndex:0];
            [E setBuffer:sec1 offset:T_(pf + "indexer.q_input_norm.weight").off atIndex:1];
            [E setBuffer:sec1 offset:T_(pf + "indexer.q_input_norm.bias").off atIndex:2];
            [E setBuffer:QIN offset:0 atIndex:3];
            set_u32(3072, 4);
            float eps = 1e-6f;
            [E setBytes:&eps length:4 atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gemv(T_(pf + "indexer.wq_b.weight"), QIN, 0, 3072, QI, 0, 512, T, false, true);
            gemv(T_(pf + "indexer.weights_proj.weight"), X, 0, 3072, WI, 0, 4, T, false, true);
            const uint32_t qfirst = (2048u > pos0 + 1u) ? (2048u - pos0 - 1u) : 0u;  // first chunk-local query with n > 2048
            const uint32_t nstride = kv_cap;
            for (uint32_t q0 = qfirst; q0 < T;) {
                const uint32_t bq = std::min<uint32_t>(T - q0, scores_bq);
                PSO_SET(kv_q8 ? "nc_dsa_scores_q8" : "nc_dsa_scores");
                [E setBuffer:QI offset:0 atIndex:0];
                [E setBuffer:WI offset:0 atIndex:1];
                [E setBuffer:ikc[lid] offset:0 atIndex:2];
                [E setBuffer:SCORES offset:0 atIndex:3];
                set_u32(pos0, 4);
                set_u32(q0, 5);
                set_u32(nstride, 6);
                const uint32_t nmax = pos0 + q0 + bq;
                [E dispatchThreadgroups:MTLSizeMake((nmax + 255) / 256, bq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                PSO_SET("nc_dsa_topk");
                [E setBuffer:SCORES offset:0 atIndex:0];
                [E setBuffer:SEL offset:0 atIndex:1];
                set_u32(pos0, 2);
                set_u32(q0, 3);
                set_u32(nstride, 4);
                [E dispatchThreadgroups:MTLSizeMake(bq, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                q0 += bq;
            }
        }
        PSO_SET(kv_q8 ? "nc_dsa_attn_q8" : "nc_dsa_attn");
        [E setBuffer:QB offset:0 atIndex:0];
        [E setBuffer:kc[lid] offset:0 atIndex:1];
        [E setBuffer:vc[lid] offset:0 atIndex:2];
        [E setBuffer:SEL offset:0 atIndex:3];
        [E setBuffer:ATT offset:0 atIndex:4];
        set_u32(pos0, 5);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        const Tensor& dwo = T_(pf + "wo.weight");
        if (dwo.fwht) fwht(ATT, ATTH, 4096, T, false);
        gemv_t(dwo, ATT, ATTH, 4096, UPD, 3072, T, false);
    }

    void encode_moe(int lid, uint32_t T, id<MTLBuffer> pre) {
        const std::string pf = "layers." + std::to_string(lid) + ".";
        const int slot = moe_slot[lid];
        // shortcut input comes from the block-input streams (pre)
        wide_read_rms(pre, 0, pf + "shortcut_moe_reader.read_logit", pf + "shortcut_moe_pre_norm.weight", XS, 0, T);
        moe_core(pf, slot, T);
    }

    // routed + shared MoE given the shortcut input XS and the post-mixer input X / XH
    void moe_core(const std::string& pf, int slot, uint32_t T) {
        gemv(T_(pf + "gate.weight"), XS, 0, 3072, RL, 0, 512, T, false, true);
        PSO_SET("nc_route");
        [E setBuffer:RL offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_(pf + "router_biases").off atIndex:1];
        [E setBuffer:IDX offset:0 atIndex:2];
        [E setBuffer:WGT offset:0 atIndex:3];
        float rs = 3.16f;
        [E setBytes:&rs length:4 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        stream_cut(uint32_t(slot), T);
        {
            const Tensor& dn = T_(pf + "routed_expert_down_proj.weight");
            if (dn.fwht) fwht(XS, XSH, 3072, T, false);
            gemv_t(dn, XS, XSH, 3072, ZIN, 768, T, false);
        }
        if (!is_gguf) fwht(ZIN, ZINH, 768, T, false);
        auto expert_stage = [&](uint32_t stage, id<MTLBuffer> xr, id<MTLBuffer> xh, id<MTLBuffer> y) {
            PSO_SET(is_gguf ? "nc_expert_gemv_iq" : "nc_expert_gemv");
            [E setBuffer:sec3 offset:0 atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:xr offset:0 atIndex:3];
            [E setBuffer:xh offset:0 atIndex:4];
            [E setBuffer:y offset:0 atIndex:5];
            ExpertP p{stage, uint32_t(slot), T * 10, 0};
            [E setBytes:&p length:sizeof(p) atIndex:6];
            [E setBuffer:E8F offset:0 atIndex:7];
            const uint32_t rows = (stage == 1) ? 4096 : 768;
            [E dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, T * 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        const bool grouped = (T >= gemm_min_m);
        const bool tile128 = (T * 10 / 512 >= 24);
        const uint32_t avg_tok = T * 10 / 512;
        uint32_t ts = use_mpp ? 32u : (tile128 ? 64u : 32u);
        if (force_ts) ts = force_ts;
        auto grouped_stage = [&](uint32_t stage, id<MTLBuffer> xr, id<MTLBuffer> xh, id<MTLBuffer> y, bool half_in = false, bool act_out_h = false) {
            const char* kname = nullptr;
            if (is_gguf && use_mpp) {
                const uint32_t ecode = (stage == 1u) ? moe_w1_code[size_t(slot)] : moe_w2_code[size_t(slot)];
                const bool stage_rp = all_exp_repacked || is_rp_exp_code(ecode);
                const bool t64 = (ts == 64u);
                if (stage_rp) {
                    kname = act_out_h ? (t64 ? "nc_expert_gemm_mpp_rp_64_acth" : "nc_expert_gemm_mpp_rp_32_acth")
                          : half_in   ? (t64 ? "nc_expert_gemm_mpp_rp_64h"     : "nc_expert_gemm_mpp_rp_32h")
                                      : (t64 ? "nc_expert_gemm_mpp_rp_64"      : "nc_expert_gemm_mpp_rp_32");
                } else {
                    kname = gguf_exp_mpp_k(ecode, ts, act_out_h, half_in);
                    if (!kname) {
                        kname = act_out_h ? (t64 ? "nc_expert_gemm_mpp_iq_64_acth" : "nc_expert_gemm_mpp_iq_32_acth")
                              : half_in   ? (t64 ? "nc_expert_gemm_mpp_iq_64h"     : "nc_expert_gemm_mpp_iq_32h")
                                          : (t64 ? "nc_expert_gemm_mpp_iq_64"      : "nc_expert_gemm_mpp_iq_32");
                    }
                }
            } else {
                kname = use_mpp ? (half_in ? "nc_expert_gemm_mpp_32h" : ts == 128 ? "nc_expert_gemm_mpp_128" : ts == 64 ? "nc_expert_gemm_mpp_64" : ts == 16 ? "nc_expert_gemm_mpp_16" : "nc_expert_gemm_mpp_32")
                                : (ts == 64 ? "nc_expert_gemm_64" : "nc_expert_gemm_32");
            }
            PSO_SET(kname);
            [E setBuffer:sec3 offset:0 atIndex:1];
            [E setBuffer:MTILES offset:0 atIndex:2];
            [E setBuffer:MMETA offset:0 atIndex:3];
            [E setBuffer:MORD offset:0 atIndex:4];
            [E setBuffer:xr offset:0 atIndex:5];
            [E setBuffer:xh offset:0 atIndex:6];
            [E setBuffer:y offset:0 atIndex:7];
            ExpertP p{stage, uint32_t(slot), T * 10, 0};
            [E setBytes:&p length:sizeof(p) atIndex:8];
            [E setBuffer:E8F offset:0 atIndex:9];
            const uint32_t rows = (stage == 1) ? 4096 : 768;
            const uint32_t maxtiles = std::min<uint32_t>(512, T * 10) + (T * 10 + ts - 1) / ts;
            const uint32_t rbh = use_mpp ? rb_mpp : 64u;  // row block of the tensor-op expert GEMM (must match the metallib NC_RB)
            [E dispatchThreadgroups:MTLSizeMake((rows + rbh - 1) / rbh, maxtiles, 1) threadsPerThreadgroup:MTLSizeMake(rbh * 2, 1, 1)];
        };
        const bool act_half = grouped && use_mpp && (ts == 32u || (is_gguf && ts == 64u)) && half_act;  // half activations into the tensor-op stage 2 (it converts to half anyway)
        const bool fuse_gguf_acth = is_gguf && act_half;
        if (grouped) {
            const uint32_t n = T * 10;
            PSO_SET("nc_moe_clear");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MCUR offset:0 atIndex:1];
            [E dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_count");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MCNT offset:0 atIndex:1];
            set_u32(n, 2);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_scan");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MTILES offset:0 atIndex:2];
            [E setBuffer:MMETA offset:0 atIndex:3];
            set_u32(ts, 4);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            PSO_SET("nc_moe_scatter");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MCUR offset:0 atIndex:2];
            [E setBuffer:MORD offset:0 atIndex:3];
            set_u32(n, 4);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!skip_e) {
                if (fuse_gguf_acth) grouped_stage(1, ZIN, ZINH, AQH, false, true);
                else grouped_stage(1, ZIN, ZINH, HQ);
            }
        } else {
            expert_stage(1, ZIN, ZINH, HQ);
        }
        if (!fuse_gguf_acth) {
            if (is_gguf && act_half) {
                PSO_SET("nc_expert_act_h_norot");
                [E setBuffer:HQ offset:0 atIndex:0];
                [E setBuffer:AQH offset:0 atIndex:1];
                [E dispatchThreads:MTLSizeMake(size_t(T) * 10 * 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                PSO_SET(act_half ? "nc_expert_act_h" : "nc_expert_act");
                [E setBuffer:HQ offset:0 atIndex:0];
                [E setBuffer:(act_half ? AQH : AQ) offset:0 atIndex:1];
                [E setBuffer:(act_half ? AHQH : AHQ) offset:0 atIndex:2];
                [E dispatchThreads:MTLSizeMake(size_t(T) * 10 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        if (grouped) { if (!skip_e) { if (act_half) grouped_stage(2, AQH, AHQH, YQ, true); else grouped_stage(2, AQ, AHQ, YQ); } }
        else expert_stage(2, AQ, AHQ, YQ);
        PSO_SET("nc_moe_combine");
        [E setBuffer:YQ offset:0 atIndex:0];
        [E setBuffer:WGT offset:0 atIndex:1];
        [E setBuffer:ZN offset:0 atIndex:2];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:3];
        if (has(pf + "routed_expert_norm.weight")) [E setBuffer:sec1 offset:T_(pf + "routed_expert_norm.weight").off atIndex:4];
        else [E setBuffer:ONES768 offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
        {
            const Tensor& up = T_(pf + "routed_expert_up_proj.weight");
            if (up.fwht) fwht(ZN, ZNH, 768, T, false);
            gemv_t(up, ZN, ZNH, 768, UPD, 3072, T, false);
        }
        // shared expert on the post-mixer (X / XH hold ffn_norm output)
        const Tensor& sw1 = T_(pf + "shared_experts.w1.weight");
        const Tensor& sw2 = T_(pf + "shared_experts.w2.weight");
        gemv_t(sw1, X, XH, 3072, SH, 4096, T, false);
        if (sw2.fwht) {
            fwht(SH, SHH, 4096, T, true);
            gemv_t(sw2, SHH, SHH, 4096, UPD, 3072, T, true);
        } else {
            relu2_inplace(SH, T * 4096u);
            gemv(sw2, SH, 0, 4096, UPD, 0, 3072, T, true);
        }
    }

    // ================= fused decode / small-batch path (T <= fuse_max_t) =================
    uint32_t fuse_max_t = 8;
    id<MTLBuffer> QKV = nil, MOEF = nil, QIW = nil, PACC = nil, PML = nil, SMGRP = nil, SMMETA = nil;
    id<MTLBuffer> TOPK_HIST = nil, TOPK_META = nil, TOPK_GT = nil, TOPK_EQ_K = nil, TOPK_EQ_I = nil;

    // E8P + DeviceIqTables buffer (2048 B E8P at +0, 33952 B DeviceIqTables at +2048)
    id<MTLBuffer> E8F = nil;
    struct FastLayer {
        int lid = 0, gdp_i = -1, mslot = -1;
        bool has_mix = false, is_gdp = false, gdp_split = false, has_ffn = false, is_dense_ffn = false;
        id<MTLBuffer> kc_b = nil, vc_b = nil, ikc_b = nil;
        // mixer
        Tensor w_gdp_in, gdp_parts[6], wo;
        uint64_t conv_off = 0, alog_off = 0, dtb_off = 0, onorm_off = 0;
        Tensor wq, wk, wv, idx_wk, idx_wqb, idx_wp;
        uint64_t idx_kn_w = 0, idx_kn_b = 0, idx_qn_w = 0, idx_qn_b = 0;
        uint64_t attn_wl = 0, attn_rt = 0, attn_nx_rl = 0, attn_nx_nw = 0;
        // ffn
        Tensor ffn_w1, ffn_w2;
        Tensor gate, down, up, sh_w1, sh_w2;
        uint64_t rbias_off = 0, sc_rl = 0, sc_nw = 0;
        bool has_lnorm = false;
        uint64_t lnorm_off = 0;
        uint64_t ffn_wl = 0, ffn_rt = 0, ffn_nx_rl = 0, ffn_nx_nw = 0;
        bool pre_xs = false;
        uint64_t pre_xs_rl = 0, pre_xs_nw = 0;
    };
    std::vector<FastLayer> flayers;
    Tensor t_embed, t_lm_head;
    uint64_t first_rl_off = 0, first_nw_off = 0;

    void build_fast_layers() {
        t_embed = T_("tok_embeddings.weight");
        t_lm_head = T_("output.weight");
        auto first_read_off = [&](size_t i) -> std::pair<uint64_t, uint64_t> {
            const std::string pf = "layers." + std::to_string(lids[i]) + ".";
            if (has(pf + "attention_norm.weight")) return {T_(pf + "attention_connection.reader.read_logit").off, T_(pf + "attention_norm.weight").off};
            return {T_(pf + "ffn_connection.reader.read_logit").off, T_(pf + "ffn_norm.weight").off};
        };
        auto next_after_off = [&](size_t i) -> std::pair<uint64_t, uint64_t> {
            if (i + 1 < lids.size()) return first_read_off(i + 1);
            return {T_("wide_residual_readout.read_logit").off, T_("norm.weight").off};
        };
        auto fr0 = first_read_off(0);
        first_rl_off = fr0.first;
        first_nw_off = fr0.second;
        flayers.clear();
        flayers.reserve(lids.size());
        for (size_t i = 0; i < lids.size(); ++i) {
            FastLayer fl{};
            const int lid = lids[i];
            const std::string pf = "layers." + std::to_string(lid) + ".";
            const std::string ap = pf + "attention.";
            fl.lid = lid;
            fl.has_mix = has(pf + "attention_norm.weight");
            fl.has_ffn = has(pf + "ffn_norm.weight");
            if (fl.has_mix) {
                fl.is_gdp = has(ap + "w_gdp_in.weight") || has(ap + "wgate.weight");
                fl.wo = T_(ap + "wo.weight");
                if (fl.is_gdp) {
                    fl.gdp_i = gdp_idx[lid];
                    if (has(ap + "w_gdp_in.weight")) {
                        fl.gdp_split = false;
                        fl.w_gdp_in = T_(ap + "w_gdp_in.weight");
                    } else {
                        fl.gdp_split = true;
                        fl.gdp_parts[0] = T_(ap + "wq.weight");
                        fl.gdp_parts[1] = T_(ap + "wk.weight");
                        fl.gdp_parts[2] = T_(ap + "wv.weight");
                        fl.gdp_parts[3] = T_(ap + "wgate.weight");
                        fl.gdp_parts[4] = T_(ap + "wdecay.weight");
                        fl.gdp_parts[5] = T_(ap + "wbeta.weight");
                    }
                    fl.conv_off = T_(ap + "w_conv1d.weight").off;
                    fl.alog_off = T_(ap + "decay.A_log").off;
                    fl.dtb_off = T_(ap + "decay.dt_bias").off;
                    fl.onorm_off = T_(ap + "o_norm.weight").off;
                } else {
                    fl.kc_b = kc[lid]; fl.vc_b = vc[lid]; fl.ikc_b = ikc[lid];
                    fl.wq = T_(ap + "wq.weight"); fl.wk = T_(ap + "wk.weight"); fl.wv = T_(ap + "wv.weight");
                    fl.idx_wk = T_(ap + "indexer.wk.weight");
                    fl.idx_kn_w = T_(ap + "indexer.k_norm.weight").off;
                    fl.idx_kn_b = T_(ap + "indexer.k_norm.bias").off;
                    fl.idx_qn_w = T_(ap + "indexer.q_input_norm.weight").off;
                    fl.idx_qn_b = T_(ap + "indexer.q_input_norm.bias").off;
                    fl.idx_wqb = T_(ap + "indexer.wq_b.weight");
                    fl.idx_wp = T_(ap + "indexer.weights_proj.weight");
                }
                fl.attn_wl = T_(pf + "attention_connection.writer.write_logit").off;
                fl.attn_rt = T_(pf + "attention_connection.writer.discount.retention_logit").off;
                auto nx = fl.has_ffn ? std::make_pair(T_(pf + "ffn_connection.reader.read_logit").off, T_(pf + "ffn_norm.weight").off)
                                     : next_after_off(i);
                fl.attn_nx_rl = nx.first;
                fl.attn_nx_nw = nx.second;
            }
            if (fl.has_ffn) {
                fl.is_dense_ffn = has(pf + "ffn.ffn.w1.weight");
                if (fl.is_dense_ffn) {
                    fl.ffn_w1 = T_(pf + "ffn.ffn.w1.weight");
                    fl.ffn_w2 = T_(pf + "ffn.ffn.w2.weight");
                } else {
                    fl.mslot = moe_slot[lid];
                    fl.sc_rl = T_(pf + "shortcut_moe_reader.read_logit").off;
                    fl.sc_nw = T_(pf + "shortcut_moe_pre_norm.weight").off;
                    fl.gate = T_(pf + "gate.weight");
                    fl.rbias_off = T_(pf + "router_biases").off;
                    fl.down = T_(pf + "routed_expert_down_proj.weight");
                    fl.up = T_(pf + "routed_expert_up_proj.weight");
                    fl.has_lnorm = has(pf + "routed_expert_norm.weight");
                    if (fl.has_lnorm) fl.lnorm_off = T_(pf + "routed_expert_norm.weight").off;
                    fl.sh_w1 = T_(pf + "shared_experts.w1.weight");
                    fl.sh_w2 = T_(pf + "shared_experts.w2.weight");
                }
                fl.ffn_wl = T_(pf + "ffn_connection.writer.write_logit").off;
                fl.ffn_rt = T_(pf + "ffn_connection.writer.discount.retention_logit").off;
                auto nx = next_after_off(i);
                fl.ffn_nx_rl = nx.first;
                fl.ffn_nx_nw = nx.second;
                if (xs_fuse && i + 1 < lids.size()) {
                    const std::string pn = "layers." + std::to_string(lids[i + 1]) + ".";
                    if (has(pn + "shortcut_moe_reader.read_logit") && has(pn + "shortcut_moe_pre_norm.weight") &&
                        !has(pn + "ffn.ffn.w1.weight") && has(pn + "ffn_norm.weight")) {
                        fl.pre_xs = true;
                        fl.pre_xs_rl = T_(pn + "shortcut_moe_reader.read_logit").off;
                        fl.pre_xs_nw = T_(pn + "shortcut_moe_pre_norm.weight").off;
                    }
                }
            }
            flayers.push_back(fl);
        }
    }

    bool alloc_fast(std::string& err) {
        if (!is_gguf && !init_e8f_and_iq_tables((const uint8_t*)[sec1 contents] + e8p_off)) {
            err = "failed to allocate expert lookup tables";
            return false;
        }
        const size_t T = TMAX;
        QKV = nb(T * (4096 + 256 + 256 + 128) * 4);
        MOEF = nb(T * (512 + 768) * 4);
        QIW = nb(T * (512 + 4) * 4);
        PACC = nb(size_t(64) * 8 * 16 * 256 * 4);
        PML = nb(size_t(64) * 8 * 16 * 2 * 4);
        SMGRP = nb(64 * 24);
        SMMETA = nb(16);
        TOPK_HIST = nb(16u * 2048u * 4u);
        TOPK_META = nb(16u * 32u);
        TOPK_GT   = nb(16u * 2048u * 4u);
        TOPK_EQ_K = nb(16u * 8192u * 4u);
        TOPK_EQ_I = nb(16u * 8192u * 4u);
        if (!QKV || !MOEF || !QIW || !PACC || !PML || !SMGRP || !SMMETA || !TOPK_HIST ||
            !TOPK_META || !TOPK_GT || !TOPK_EQ_K || !TOPK_EQ_I) {
            err = "failed to allocate fast layer buffers";
            return false;
        }
        build_fast_layers();
        return true;
    }

    void read2_off(id<MTLBuffer> st, uint64_t rl_off, uint64_t nw_off, uint32_t T, bool want_h, id<MTLBuffer> out, id<MTLBuffer> outh) {
        PSO_SET("nc_read_rms2");
        [E setBuffer:st offset:0 atIndex:0];
        [E setBuffer:sec1 offset:rl_off atIndex:1];
        [E setBuffer:sec1 offset:nw_off atIndex:2];
        [E setBuffer:out offset:0 atIndex:3];
        [E setBuffer:(outh ? outh : out) offset:0 atIndex:4];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:5];
        set_u32((want_h && !is_gguf) ? 1u : 0u, 6);
        set_u32(is_gguf ? 1u : 0u, 7);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void read2(id<MTLBuffer> st, const std::string& rl, const std::string& nw, uint32_t T, bool want_h, id<MTLBuffer> out,
               id<MTLBuffer> outh) {
        read2_off(st, T_(rl).off, T_(nw).off, T, want_h, out, outh);
    }

    id<MTLBuffer> UPD2 = nil;
    void write_read_off(id<MTLBuffer> pre, id<MTLBuffer> outst, uint64_t wl_off, uint64_t rt_off, uint64_t rl2_off, uint64_t nw2_off,
                        uint32_t T, bool two = false, bool has_rl3 = false, uint64_t rl3_off = 0, uint64_t nw3_off = 0) {
        PSO_SET("nc_write_read");
        [E setBuffer:pre offset:0 atIndex:0];
        [E setBuffer:UPD offset:0 atIndex:1];
        [E setBuffer:sec1 offset:wl_off atIndex:2];
        [E setBuffer:sec1 offset:rt_off atIndex:3];
        [E setBuffer:outst offset:0 atIndex:4];
        [E setBuffer:sec1 offset:rl2_off atIndex:5];
        [E setBuffer:sec1 offset:nw2_off atIndex:6];
        [E setBuffer:X offset:0 atIndex:7];
        [E setBuffer:XH offset:0 atIndex:8];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:9];
        [E setBuffer:(two ? UPD2 : UPD) offset:0 atIndex:10];
        set_u32(two ? 1 : 0, 11);
        [E setBuffer:(has_rl3 ? sec1 : X) offset:(has_rl3 ? rl3_off : 0) atIndex:12];
        [E setBuffer:(has_rl3 ? sec1 : X) offset:(has_rl3 ? nw3_off : 0) atIndex:13];
        [E setBuffer:(has_rl3 ? XS : X) offset:0 atIndex:14];
        set_u32(has_rl3 ? 1 : 0, 15);
        set_u32(is_gguf ? 1u : 0u, 16);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void write_read(id<MTLBuffer> pre, id<MTLBuffer> outst, const std::string& wl, const std::string& rt, const std::string& rl2,
                    const std::string& nw2, uint32_t T, bool two = false, const std::string* rl3 = nullptr, const std::string* nw3 = nullptr) {
        write_read_off(pre, outst, T_(wl).off, T_(rt).off, T_(rl2).off, T_(nw2).off, T, two, rl3 != nullptr,
                       rl3 ? T_(*rl3).off : 0, nw3 ? T_(*nw3).off : 0);
    }

    struct FJob {
        const Tensor* w;
        int xsel;
        uint32_t y_off, ldy;
        uint32_t act = 0u;
    };
    struct MJobH {
        uint32_t w_lo, w_hi, rows, K, code, xsel, y_off, ldy, tile0, pad0, pad1, pad2;
    };
    struct MultiPH {
        uint32_t njobs, M, ldx0, ldx1;
        MJobH jobs[4];
    };
    struct MultiP6H {
        uint32_t njobs, M, ldx0, ldx1;
        MJobH jobs[6];
    };

    void multi_gemv_arr(const FJob* jobs, uint32_t njobs, id<MTLBuffer> x0, size_t x0off, uint32_t ldx0, id<MTLBuffer> x1, uint32_t ldx1,
                        id<MTLBuffer> y, size_t yoff, uint32_t M) {
        const uint32_t nt = (M == 1) ? 1 : (M == 2) ? 2 : (M == 3) ? 3 : (M == 4) ? 4 : 8;
        if (is_gguf || njobs > 4u) {
            MultiP6H p{};
            p.njobs = njobs; p.M = M; p.ldx0 = ldx0; p.ldx1 = ldx1;
            uint32_t tiles = 0;
            bool fast = true;
            for (uint32_t i = 0; i < njobs; ++i) {
                MJobH& j = p.jobs[i];
                const uint64_t off = jobs[i].w->off;
                j.w_lo = uint32_t(off & 0xFFFFFFFFu);
                j.w_hi = uint32_t(off >> 32);
                j.rows = jobs[i].w->rows;
                j.K = jobs[i].w->cols;
                j.code = jobs[i].w->code;
                if (!is_gguf_fast_code(j.code)) fast = false;
                j.xsel = uint32_t(jobs[i].xsel);
                j.y_off = jobs[i].y_off;
                j.ldy = jobs[i].ldy;
                j.tile0 = tiles;
                j.pad0 = jobs[i].act;
                tiles += (j.rows + 7) / 8;
            }
            const char* nm = fast
                ? ((nt == 1) ? "nc_multi_gemv6_gguf_1" : (nt == 2) ? "nc_multi_gemv6_gguf_2" : (nt == 3) ? "nc_multi_gemv6_gguf_3" : (nt == 4) ? "nc_multi_gemv6_gguf_4" : "nc_multi_gemv6_gguf_8")
                : ((nt == 1) ? "nc_multi_gemv6_iq_1" : (nt == 2) ? "nc_multi_gemv6_iq_2" : (nt == 3) ? "nc_multi_gemv6_iq_3" : (nt == 4) ? "nc_multi_gemv6_iq_4" : "nc_multi_gemv6_iq_8");
            PSO_SET(nm);
            [E setBuffer:sec1 offset:0 atIndex:0];
            [E setBuffer:x0 offset:x0off atIndex:1];
            [E setBuffer:x1 offset:0 atIndex:2];
            [E setBuffer:y offset:yoff atIndex:3];
            [E setBytes:&p length:sizeof(p) atIndex:4];
            [E setBuffer:E8F offset:0 atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(tiles, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        MultiPH p{};
        p.njobs = njobs;
        p.M = M;
        p.ldx0 = ldx0;
        p.ldx1 = ldx1;
        uint32_t tiles = 0;
        for (uint32_t i = 0; i < njobs; ++i) {
            MJobH& j = p.jobs[i];
            const uint64_t off = jobs[i].w->off;
            j.w_lo = uint32_t(off & 0xFFFFFFFFu);
            j.w_hi = uint32_t(off >> 32);
            j.rows = jobs[i].w->rows;
            j.K = jobs[i].w->cols;
            j.code = jobs[i].w->code;
            j.xsel = uint32_t(jobs[i].xsel);
            j.y_off = jobs[i].y_off;
            j.ldy = jobs[i].ldy;
            j.tile0 = tiles;
            tiles += (j.rows + 7) / 8;
        }
        const char* nm = (nt == 1) ? "nc_multi_gemv_1" : (nt == 2) ? "nc_multi_gemv_2" : (nt == 3) ? "nc_multi_gemv_3" : (nt == 4) ? "nc_multi_gemv_4" : "nc_multi_gemv_8";
        PSO_SET(nm);
        [E setBuffer:sec1 offset:0 atIndex:0];
        [E setBuffer:x0 offset:x0off atIndex:1];
        [E setBuffer:x1 offset:0 atIndex:2];
        [E setBuffer:y offset:yoff atIndex:3];
        [E setBytes:&p length:sizeof(p) atIndex:4];
        [E setBuffer:E8F offset:0 atIndex:5];
        [E dispatchThreadgroups:MTLSizeMake(tiles, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void multi_gemv(const std::vector<FJob>& jobs, id<MTLBuffer> x0, size_t x0off, uint32_t ldx0, id<MTLBuffer> x1, uint32_t ldx1,
                    id<MTLBuffer> y, size_t yoff, uint32_t M) {
        multi_gemv_arr(jobs.data(), uint32_t(jobs.size()), x0, x0off, ldx0, x1, ldx1, y, yoff, M);
    }

    // y = rot(relu2(W x)) with 128 rows per threadgroup
    void gemv_act_rot(const Tensor& w, id<MTLBuffer> x, uint32_t ldx, id<MTLBuffer> y, uint32_t ldy, uint32_t M) {
        const uint32_t nt = (M == 1) ? 1 : (M == 2) ? 2 : (M == 3) ? 3 : (M == 4) ? 4 : 8;
        const char* nm = (nt == 1) ? "nc_gemv_act_rot_1" : (nt == 2) ? "nc_gemv_act_rot_2" : (nt == 3) ? "nc_gemv_act_rot_3" : (nt == 4) ? "nc_gemv_act_rot_4" : "nc_gemv_act_rot_8";
        PSO_SET(nm);
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:x offset:0 atIndex:1];
        [E setBuffer:y offset:0 atIndex:2];
        GemvP p{w.rows, w.cols, ldx, ldy, M, 0u, w.code, 0};
        [E setBytes:&p length:sizeof(p) atIndex:3];
        [E setBuffer:E8F offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(w.rows / 128, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    void dsa_select_buf(id<MTLBuffer> ikc_b, uint32_t T, uint32_t pos0, id<MTLBuffer> qi, size_t qioff, id<MTLBuffer> wi, size_t wioff) {
        const uint32_t qfirst = (2048u > pos0 + 1u) ? (2048u - pos0 - 1u) : 0u;
        const uint32_t nstride = kv_cap;
        for (uint32_t q0 = qfirst; q0 < T;) {
            const uint32_t bq = std::min<uint32_t>(T - q0, scores_bq);
            PSO_SET(kv_q8 ? "nc_dsa_scores_q8" : "nc_dsa_scores");
            [E setBuffer:qi offset:qioff atIndex:0];
            [E setBuffer:wi offset:wioff atIndex:1];
            [E setBuffer:ikc_b offset:0 atIndex:2];
            [E setBuffer:SCORES offset:0 atIndex:3];
            set_u32(pos0, 4);
            set_u32(q0, 5);
            set_u32(nstride, 6);
            const uint32_t nmax = pos0 + q0 + bq;
            [E dispatchThreadgroups:MTLSizeMake((nmax + 255) / 256, bq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (topk_par && bq <= 16u && nmax >= 16384u) {
                PSO_SET("nc_dsa_topk_p1");
                [E setBuffer:SCORES offset:0 atIndex:0];
                [E setBuffer:TOPK_HIST offset:0 atIndex:1];
                set_u32(pos0, 2);
                set_u32(q0, 3);
                set_u32(nstride, 4);
                [E dispatchThreadgroups:MTLSizeMake(32u, bq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                PSO_SET("nc_dsa_topk_p2");
                [E setBuffer:TOPK_HIST offset:0 atIndex:0];
                [E setBuffer:TOPK_META offset:0 atIndex:1];
                set_u32(pos0, 2);
                set_u32(q0, 3);
                [E dispatchThreadgroups:MTLSizeMake(bq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                PSO_SET("nc_dsa_topk_p3");
                [E setBuffer:SCORES offset:0 atIndex:0];
                [E setBuffer:TOPK_META offset:0 atIndex:1];
                [E setBuffer:TOPK_GT offset:0 atIndex:2];
                [E setBuffer:TOPK_EQ_K offset:0 atIndex:3];
                [E setBuffer:TOPK_EQ_I offset:0 atIndex:4];
                set_u32(pos0, 5);
                set_u32(q0, 6);
                set_u32(nstride, 7);
                [E dispatchThreadgroups:MTLSizeMake(32u, bq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                PSO_SET("nc_dsa_topk_p4");
                [E setBuffer:SCORES offset:0 atIndex:0];
                [E setBuffer:TOPK_META offset:0 atIndex:1];
                [E setBuffer:TOPK_GT offset:0 atIndex:2];
                [E setBuffer:TOPK_EQ_K offset:0 atIndex:3];
                [E setBuffer:TOPK_EQ_I offset:0 atIndex:4];
                [E setBuffer:SEL offset:0 atIndex:5];
                set_u32(pos0, 6);
                set_u32(q0, 7);
                set_u32(nstride, 8);
                [E dispatchThreadgroups:MTLSizeMake(bq, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            } else {
                PSO_SET("nc_dsa_topk");
                [E setBuffer:SCORES offset:0 atIndex:0];
                [E setBuffer:SEL offset:0 atIndex:1];
                set_u32(pos0, 2);
                set_u32(q0, 3);
                set_u32(nstride, 4);
                [E dispatchThreadgroups:MTLSizeMake(bq, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            q0 += bq;
        }
    }

    void fast_gdp(const FastLayer& fl, uint32_t T) {
        if (!fl.gdp_split) {
            gemv_t(fl.w_gdp_in, X, XH, 3072, PROJ, 18528, T, false);
        } else {
            const FJob j6[6] = {
                {&fl.gdp_parts[0], fl.gdp_parts[0].fwht ? 1 : 0, 0u,     18528u},
                {&fl.gdp_parts[1], fl.gdp_parts[1].fwht ? 1 : 0, 3072u,  18528u},
                {&fl.gdp_parts[2], fl.gdp_parts[2].fwht ? 1 : 0, 12288u, 18528u},
                {&fl.gdp_parts[3], fl.gdp_parts[3].fwht ? 1 : 0, 16896u, 18528u},
                {&fl.gdp_parts[4], fl.gdp_parts[4].fwht ? 1 : 0, 18432u, 18528u},
                {&fl.gdp_parts[5], fl.gdp_parts[5].fwht ? 1 : 0, 18456u, 18528u},
            };
            multi_gemv_arr(j6, 6, X, 0, 3072, XH, 3072, PROJ, 0, T);
        }
        PSO_SET("nc_gdp_step");
        [E setBuffer:PROJ offset:0 atIndex:0];
        [E setBuffer:sec1 offset:fl.conv_off atIndex:1];
        [E setBuffer:CONVALL offset:size_t(fl.gdp_i) * 16896 * 3 * 4 atIndex:2];
        [E setBuffer:RECALL offset:size_t(fl.gdp_i) * 196608 * 4 atIndex:3];
        [E setBuffer:sec1 offset:fl.alog_off atIndex:4];
        [E setBuffer:sec1 offset:fl.dtb_off atIndex:5];
        [E setBuffer:sec1 offset:fl.onorm_off atIndex:6];
        [E setBuffer:U offset:0 atIndex:7];
        set_u32(T, 8);
        [E setBuffer:(hist_on ? RHIST : X) offset:0 atIndex:9];
        [E setBuffer:(hist_on ? CHIST : X) offset:0 atIndex:10];
        set_u32(hist_on ? 1 : 0, 11);
        set_u32(uint32_t(fl.gdp_i), 12);
        set_u32(is_gguf ? 1u : 0u, 13);
        [E dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        if (fl.wo.fwht) fwht(U, UH, 1536, T, false);
        gemv_t(fl.wo, U, UH, 1536, UPD, 3072, T, false);
    }

    void fast_dsa(const FastLayer& fl, uint32_t T, uint32_t pos0) {
        const uint32_t oq = 0, ok = T * 4096, ov = ok + T * 256, oi = ov + T * 256;
        const FJob j4[4] = {{&fl.wq, fl.wq.fwht ? 1 : 0, oq, 4096}, {&fl.wk, fl.wk.fwht ? 1 : 0, ok, 256},
                            {&fl.wv, fl.wv.fwht ? 1 : 0, ov, 256}, {&fl.idx_wk, fl.idx_wk.fwht ? 1 : 0, oi, 128}};
        multi_gemv_arr(j4, 4, X, 0, 3072, XH, 3072, QKV, 0, T);
        PSO_SET(kv_q8 ? "nc_dsa_kv_write_q8" : "nc_dsa_kv_write");
        [E setBuffer:QKV offset:size_t(ok) * 4 atIndex:0];
        [E setBuffer:QKV offset:size_t(ov) * 4 atIndex:1];
        [E setBuffer:QKV offset:size_t(oi) * 4 atIndex:2];
        [E setBuffer:sec1 offset:fl.idx_kn_w atIndex:3];
        [E setBuffer:sec1 offset:fl.idx_kn_b atIndex:4];
        [E setBuffer:fl.kc_b offset:0 atIndex:5];
        [E setBuffer:fl.vc_b offset:0 atIndex:6];
        [E setBuffer:fl.ikc_b offset:0 atIndex:7];
        set_u32(pos0, 8);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (pos0 + T > 2048u) {
            PSO_SET("nc_layernorm");
            [E setBuffer:X offset:0 atIndex:0];
            [E setBuffer:sec1 offset:fl.idx_qn_w atIndex:1];
            [E setBuffer:sec1 offset:fl.idx_qn_b atIndex:2];
            [E setBuffer:QIN offset:0 atIndex:3];
            set_u32(3072, 4);
            float eps = 1e-6f;
            [E setBytes:&eps length:4 atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const FJob j2[2] = {{&fl.idx_wqb, 1, 0, 512}, {&fl.idx_wp, 0, T * 512, 4}};
            multi_gemv_arr(j2, 2, X, 0, 3072, QIN, 3072, QIW, 0, T);
            dsa_select_buf(fl.ikc_b, T, pos0, QIW, 0, QIW, size_t(T) * 512 * 4);
        }
        // Unified split count across T=1..8 for bit-exact M=1 vs M=2..4 verify summation parity (P12.2)
        const uint32_t nsplit = 32u;
        PSO_SET(kv_q8 ? "nc_dsa_attn_part_q8" : "nc_dsa_attn_part");
        [E setBuffer:QKV offset:0 atIndex:0];
        [E setBuffer:fl.kc_b offset:0 atIndex:1];
        [E setBuffer:fl.vc_b offset:0 atIndex:2];
        [E setBuffer:SEL offset:0 atIndex:3];
        [E setBuffer:PACC offset:0 atIndex:4];
        [E setBuffer:PML offset:0 atIndex:5];
        set_u32(pos0, 6);
        set_u32(nsplit, 7);
        [E dispatchThreadgroups:MTLSizeMake(T, nsplit, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        PSO_SET("nc_dsa_attn_merge");
        [E setBuffer:PACC offset:0 atIndex:0];
        [E setBuffer:PML offset:0 atIndex:1];
        [E setBuffer:ATT offset:0 atIndex:2];
        [E setBuffer:ATTH offset:0 atIndex:3];
        set_u32(nsplit, 4);
        set_u32(fl.wo.fwht ? 1u : 0u, 5);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        gemv_t(fl.wo, ATT, ATTH, 4096, UPD, 3072, T, false);
    }

    void fast_moe(const FastLayer& fl, uint32_t T, id<MTLBuffer> pre) {
        const int slot = fl.mslot;
        if (xs_ready) xs_ready = false;
        else read2_off(pre, fl.sc_rl, fl.sc_nw, T, false, XS, nil);
        const Tensor &gate = fl.gate, &down = fl.down;
        const Tensor &sw1 = fl.sh_w1, &sw2 = fl.sh_w2;
        const bool mv3 = (!is_gguf && T <= 2 && fused_moe && !skm && mv3_on);
        id<MTLBuffer> LG = mv3 ? HQ : MOEF;
        const size_t lgoff = mv3 ? size_t(T) * 11 * 4096 * 4 : 0;
        if (mv3) {
            const FJob j3[3] = {{&gate, 0, T * 4096, 512, 0u}, {&down, 0, T * 4096 + T * 512, 768, 0u}, {&sw1, 1, 0, 4096, 0u}};
            multi_gemv_arr(j3, 3, XS, 0, 3072, (sw1.fwht ? XH : X), 3072, HQ, size_t(T) * 10 * 4096 * 4, T);
        } else if (!(skm & 1)) {
            const FJob j2[2] = {{&gate, 0, 0, 512, 0u}, {&down, 0, T * 512, 768, 0u}};
            multi_gemv_arr(j2, 2, XS, 0, 3072, XS, 3072, MOEF, 0, T);
        }
        const bool dedup_small = (T >= 2 && T <= 4 && fused_moe && !skm && !(is_gguf && moe_nodedup));
        if (dedup_small) {
            PSO_SET("nc_route2_dedup");
            [E setBuffer:LG offset:lgoff atIndex:0];
            [E setBuffer:sec1 offset:fl.rbias_off atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:WGT offset:0 atIndex:3];
            float rs = 3.16f;
            [E setBytes:&rs length:4 atIndex:4];
            [E setBuffer:LG offset:lgoff + size_t(T) * 512 * 4 atIndex:5];
            [E setBuffer:ZINH offset:0 atIndex:6];
            set_u32(fix_exp, 7);
            [E setBuffer:SMGRP offset:0 atIndex:8];
            [E setBuffer:SMMETA offset:0 atIndex:9];
            set_u32(T, 10);
            set_u32(is_gguf ? 0u : 1u, 11);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (is_gguf) {
            PSO_SET("nc_route2_norot");
            [E setBuffer:LG offset:lgoff atIndex:0];
            [E setBuffer:sec1 offset:fl.rbias_off atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:WGT offset:0 atIndex:3];
            float rs = 3.16f;
            [E setBytes:&rs length:4 atIndex:4];
            set_u32(fix_exp, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            PSO_SET("nc_route2");
            [E setBuffer:LG offset:lgoff atIndex:0];
            [E setBuffer:sec1 offset:fl.rbias_off atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:WGT offset:0 atIndex:3];
            float rs = 3.16f;
            [E setBytes:&rs length:4 atIndex:4];
            [E setBuffer:LG offset:lgoff + size_t(T) * 512 * 4 atIndex:5];
            [E setBuffer:ZINH offset:0 atIndex:6];
            set_u32(fix_exp, 7);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        }
        stream_cut(uint32_t(slot), T);
        if (T <= 4 && fused_moe && !skm) {
            struct FusedPH { uint32_t stage, moe_slot, nrouted, T, sh_rows, sh_K, sh_code, R; };
            const size_t shoff = size_t(T) * 10 * 4096 * 4;
            id<MTLBuffer> s1_out = is_gguf ? AQ : HQ;
            if (T == 1 || (is_gguf && moe_nodedup)) {
                for (uint32_t st = 1; st <= 2; ++st) {
                    const Tensor& sw = (st == 1) ? sw1 : sw2;
                    const uint32_t ecode = is_gguf ? ((st == 1) ? moe_w1_code[size_t(slot)] : moe_w2_code[size_t(slot)]) : 0u;
                    const bool stage_rp = is_gguf && (all_exp_repacked || is_rp_exp_code(ecode));
                    const char* spec_k = (is_gguf && !stage_rp) ? gguf_exp_fused_k(ecode) : nullptr;
                    const char* fk = !is_gguf ? "nc_moe_fused"
                        : spec_k ? spec_k
                        : ((stage_rp && is_gguf_fast_code(sw.code)) ? "nc_moe_fused_rp" : "nc_moe_fused_iq");
                    PSO_SET(fk);
                    [E setBuffer:sec3 offset:0 atIndex:1];
                    [E setBuffer:IDX offset:0 atIndex:2];
                    [E setBuffer:(st == 1 ? LG : AQ) offset:(st == 1 ? lgoff + size_t(T) * 512 * 4 : 0) atIndex:3];
                    [E setBuffer:(st == 1 ? ZINH : AHQ) offset:0 atIndex:4];
                    [E setBuffer:(st == 1 ? s1_out : YQ) offset:0 atIndex:5];
                    const uint32_t fr = (st == 1) ? fr1 : fr2;
                    const uint32_t nrouted = T * 10u * ((st == 1) ? 4096u : 768u) / (4u * fr);
                    const uint32_t shr = (st == 1 && mv3) ? 0u : sw.rows;
                    FusedPH fp{st, uint32_t(slot), nrouted, T, shr, sw.cols, sw.code, fr};
                    [E setBytes:&fp length:sizeof(fp) atIndex:6];
                    [E setBuffer:E8F offset:0 atIndex:7];
                    [E setBuffer:sec1 offset:sw.off atIndex:8];
                    if (st == 1) [E setBuffer:(sw.fwht ? XH : X) offset:0 atIndex:9];
                    else [E setBuffer:(sw.fwht ? AHQ : AQ) offset:shoff atIndex:9];
                    [E setBuffer:(st == 1 ? s1_out : UPD2) offset:(st == 1 ? shoff : 0) atIndex:10];
                    const uint32_t sh_tgs = (shr + 7u) / 8u;
                    [E dispatchThreadgroups:MTLSizeMake(nrouted + sh_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (st == 1 && !is_gguf) {
                        PSO_SET("nc_expert_act");
                        [E setBuffer:HQ offset:0 atIndex:0];
                        [E setBuffer:AQ offset:0 atIndex:1];
                        [E setBuffer:AHQ offset:0 atIndex:2];
                        [E dispatchThreads:MTLSizeMake(size_t(T) * 11 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            } else {
                for (uint32_t st = 1; st <= 2; ++st) {
                    const Tensor& sw = (st == 1) ? sw1 : sw2;
                    const uint32_t ecode = is_gguf ? ((st == 1) ? moe_w1_code[size_t(slot)] : moe_w2_code[size_t(slot)]) : 0u;
                    const bool stage_rp = is_gguf && (all_exp_repacked || is_rp_exp_code(ecode));
                    const char* spec_k = (is_gguf && !stage_rp) ? gguf_exp_dedup_k(ecode) : nullptr;
                    const char* fk = !is_gguf ? "nc_moe_fused_dedup"
                        : spec_k ? spec_k
                        : ((stage_rp && is_gguf_fast_code(sw.code)) ? "nc_moe_fused_dedup_rp" : "nc_moe_fused_dedup_iq");
                    PSO_SET(fk);
                    [E setBuffer:sec3 offset:0 atIndex:1];
                    [E setBuffer:SMGRP offset:0 atIndex:2];
                    [E setBuffer:SMMETA offset:0 atIndex:3];
                    [E setBuffer:(st == 1 ? LG : AQ) offset:(st == 1 ? lgoff + size_t(T) * 512 * 4 : 0) atIndex:4];
                    [E setBuffer:(st == 1 ? ZINH : AHQ) offset:0 atIndex:5];
                    [E setBuffer:(st == 1 ? s1_out : YQ) offset:0 atIndex:6];
                    const uint32_t R = (st == 1) ? dedup_r1 : dedup_r2;
                    const uint32_t nrouted = T * 10u * ((st == 1) ? 4096u : 768u) / (4u * R);
                    const uint32_t shr = (st == 1 && mv3) ? 0u : sw.rows;
                    FusedPH fp{st, uint32_t(slot), nrouted, T, shr, sw.cols, sw.code, R};
                    [E setBytes:&fp length:sizeof(fp) atIndex:7];
                    [E setBuffer:E8F offset:0 atIndex:8];
                    [E setBuffer:sec1 offset:sw.off atIndex:9];
                    if (st == 1) [E setBuffer:(sw.fwht ? XH : X) offset:0 atIndex:10];
                    else [E setBuffer:(sw.fwht ? AHQ : AQ) offset:shoff atIndex:10];
                    [E setBuffer:(st == 1 ? s1_out : UPD2) offset:(st == 1 ? shoff : 0) atIndex:11];
                    [E dispatchThreadgroups:MTLSizeMake(nrouted + (shr + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (st == 1 && !is_gguf) {
                        PSO_SET("nc_expert_act");
                        [E setBuffer:HQ offset:0 atIndex:0];
                        [E setBuffer:AQ offset:0 atIndex:1];
                        [E setBuffer:AHQ offset:0 atIndex:2];
                        [E dispatchThreads:MTLSizeMake(size_t(T) * 11 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
        } else {
        if (!(skm & 2) && s1gen) {
            PSO_SET(is_gguf ? "nc_expert_gemv_iq" : "nc_expert_gemv");
            [E setBuffer:sec3 offset:0 atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:MOEF offset:size_t(T) * 512 * 4 atIndex:3];
            [E setBuffer:ZINH offset:0 atIndex:4];
            [E setBuffer:HQ offset:0 atIndex:5];
            ExpertP pg{1, uint32_t(slot), T * 10, 0};
            [E setBytes:&pg length:sizeof(pg) atIndex:6];
            [E setBuffer:E8F offset:0 atIndex:7];
            [E dispatchThreadgroups:MTLSizeMake(1024, T * 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            PSO_SET("nc_expert_act");
            [E setBuffer:HQ offset:0 atIndex:0];
            [E setBuffer:AQ offset:0 atIndex:1];
            [E setBuffer:AHQ offset:0 atIndex:2];
            [E dispatchThreads:MTLSizeMake(size_t(T) * 10 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            nobar = true;
        } else if (!(skm & 2)) {
        PSO_SET("nc_expert_s1");
        [E setBuffer:sec3 offset:0 atIndex:1];
        [E setBuffer:IDX offset:0 atIndex:2];
        [E setBuffer:MOEF offset:size_t(T) * 512 * 4 atIndex:3];
        [E setBuffer:ZINH offset:0 atIndex:4];
        [E setBuffer:AQ offset:0 atIndex:5];
        [E setBuffer:AHQ offset:0 atIndex:6];
        ExpertP p1{1, uint32_t(slot), T * 10, 0};
        [E setBytes:&p1 length:sizeof(p1) atIndex:7];
        [E setBuffer:E8F offset:0 atIndex:8];
        [E dispatchThreadgroups:MTLSizeMake(32, T * 10, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        nobar = true;
        }
        if (!(skm & 16)) {
            if (sw2.fwht) gemv_act_rot(sw1, sw1.fwht ? XH : X, 3072, SHH, 4096, T);
            else {
                gemv_t(sw1, X, XH, 3072, SH, 4096, T, false);
                relu2_inplace(SH, T * 4096u);
            }
        }
        if (!(skm & 4)) {
        PSO_SET(is_gguf ? "nc_expert_gemv_iq" : "nc_expert_gemv");
        [E setBuffer:sec3 offset:0 atIndex:1];
        [E setBuffer:IDX offset:0 atIndex:2];
        [E setBuffer:AQ offset:0 atIndex:3];
        [E setBuffer:AHQ offset:0 atIndex:4];
        [E setBuffer:YQ offset:0 atIndex:5];
        ExpertP p2{2, uint32_t(slot), T * 10, 0};
        [E setBytes:&p2 length:sizeof(p2) atIndex:6];
        [E setBuffer:E8F offset:0 atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(192, T * 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        nobar = true;
        }
        if (!(skm & 32)) gemv(sw2, sw2.fwht ? SHH : SH, 0, 4096, UPD2, 0, 3072, T, false, true);
        }
        if (skm & 8) return;
        PSO_SET("nc_up_combine");
        [E setBuffer:YQ offset:0 atIndex:0];
        [E setBuffer:WGT offset:0 atIndex:1];
        [E setBuffer:sec1 offset:fl.up.off atIndex:2];
        [E setBuffer:UPD offset:0 atIndex:3];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:4];
        [E setBuffer:E8F offset:0 atIndex:5];
        if (fl.has_lnorm) [E setBuffer:sec1 offset:fl.lnorm_off atIndex:6];
        else [E setBuffer:ONES768 offset:0 atIndex:6];
        set_u32(fl.up.code, 7);
        [E dispatchThreadgroups:MTLSizeMake(384, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_forward_fast(uint32_t T, uint32_t pos0, uint32_t lrow0, uint32_t nlog, bool want_argmax) {
        {
            PSO_SET("nc_embed");
            [E setBuffer:sec1 offset:t_embed.off atIndex:0];
            [E setBuffer:IDS offset:0 atIndex:1];
            [E setBuffer:Sa offset:0 atIndex:2];
            [E setBuffer:E8F offset:0 atIndex:3];
            set_u32(t_embed.code, 4);
            set_u32(t_embed.fwht ? 1 : 0, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        if (img_patch_n > 0 && IMG_EMB != nil && IMG_ROWS != nil) {
            PSO_SET("nc_embed_patch_img");
            [E setBuffer:IMG_EMB offset:0 atIndex:0];
            [E setBuffer:IMG_ROWS offset:0 atIndex:1];
            [E setBuffer:Sa offset:0 atIndex:2];
            [E dispatchThreadgroups:MTLSizeMake(img_patch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        id<MTLBuffer> a = Sa, b = Sb;
        const size_t nb_ = flayers.size();
        xs_ready = false;
        read2_off(a, first_rl_off, first_nw_off, T, true, X, XH);
        int nblk = 0;
        for (size_t i = 0; i < nb_; ++i) {
            const FastLayer& fl = flayers[i];
            id<MTLBuffer> cur = a;
            if (fl.has_mix) {
                if (fl.is_gdp) { if (!skip_g) fast_gdp(fl, T); }
                else { if (!skip_a) fast_dsa(fl, T, pos0); }
                write_read_off(a, b, fl.attn_wl, fl.attn_rt, fl.attn_nx_rl, fl.attn_nx_nw, T);
                cur = b;
            }
            if (fl.has_ffn) {
                if (fl.is_dense_ffn) {
                    if (fl.ffn_w2.fwht) {
                        gemv_act_rot(fl.ffn_w1, fl.ffn_w1.fwht ? XH : X, 3072, HDH, 12288, T);
                        gemv_t(fl.ffn_w2, HDH, HDH, 12288, UPD, 3072, T, false);
                    } else {
                        const uint32_t nt = (T == 1) ? 1 : (T == 2) ? 2 : (T == 3) ? 3 : (T == 4) ? 4 : 8;
                        const bool fast_ded = (nt <= 4u) && (fl.ffn_w1.code == MC_RP_Q8_0 || fl.ffn_w1.code == MC_Q8_0 ||
                                                             fl.ffn_w1.code == MC_IQ4_XS || fl.ffn_w1.code == MC_Q4_K ||
                                                             fl.ffn_w1.code == MC_RP_Q3 || fl.ffn_w1.code == MC_RP_Q4_3S ||
                                                             fl.ffn_w1.code == MC_RP_Q4_3XXS);
                        const char* nm = nullptr;
                        if (fast_ded) {
                            if (fl.ffn_w1.code == MC_RP_Q8_0) nm = (nt == 1) ? "nc_gemv_rp_q8_0_1" : (nt == 2) ? "nc_gemv_rp_q8_0_2" : (nt == 3) ? "nc_gemv_rp_q8_0_3" : "nc_gemv_rp_q8_0_4";
                            else if (fl.ffn_w1.code == MC_Q8_0) nm = (nt == 1) ? "nc_gemv_q8_0_1" : (nt == 2) ? "nc_gemv_q8_0_2" : (nt == 3) ? "nc_gemv_q8_0_3" : "nc_gemv_q8_0_4";
                            else if (fl.ffn_w1.code == MC_IQ4_XS) nm = (nt == 1) ? "nc_gemv_iq4xs_1" : (nt == 2) ? "nc_gemv_iq4xs_2" : (nt == 3) ? "nc_gemv_iq4xs_3" : "nc_gemv_iq4xs_4";
                            else if (fl.ffn_w1.code == MC_Q4_K) nm = (nt == 1) ? "nc_gemv_q4_k_1" : (nt == 2) ? "nc_gemv_q4_k_2" : (nt == 3) ? "nc_gemv_q4_k_3" : "nc_gemv_q4_k_4";
                            else if (fl.ffn_w1.code == MC_RP_Q3) nm = (nt == 1) ? "nc_gemv_rp_q3_1" : (nt == 2) ? "nc_gemv_rp_q3_2" : (nt == 3) ? "nc_gemv_rp_q3_3" : "nc_gemv_rp_q3_4";
                            else if (fl.ffn_w1.code == MC_RP_Q4_3XXS) nm = (nt == 1) ? "nc_gemv_rp_q4_3xxs_1" : (nt == 2) ? "nc_gemv_rp_q4_3xxs_2" : (nt == 3) ? "nc_gemv_rp_q4_3xxs_3" : "nc_gemv_rp_q4_3xxs_4";
                            else nm = (nt == 1) ? "nc_gemv_rp_q4_3s_1" : (nt == 2) ? "nc_gemv_rp_q4_3s_2" : (nt == 3) ? "nc_gemv_rp_q4_3s_3" : "nc_gemv_rp_q4_3s_4";
                        } else {
                            nm = (nt == 1) ? "nc_gemv_act_gguf_1" : (nt == 2) ? "nc_gemv_act_gguf_2" : (nt == 3) ? "nc_gemv_act_gguf_3" : (nt == 4) ? "nc_gemv_act_gguf_4" : "nc_gemv_act_gguf_8";
                        }
                        PSO_SET(nm);
                        [E setBuffer:sec1 offset:fl.ffn_w1.off atIndex:0];
                        [E setBuffer:X offset:0 atIndex:1];
                        [E setBuffer:HD offset:0 atIndex:2];
                        GemvP p{fl.ffn_w1.rows, fl.ffn_w1.cols, 3072u, 12288u, T, 0u, fl.ffn_w1.code, 1u};
                        [E setBytes:&p length:sizeof(p) atIndex:3];
                        if (!fast_ded) [E setBuffer:E8F offset:0 atIndex:4];
                        [E dispatchThreadgroups:MTLSizeMake((fl.ffn_w1.rows + 7u) / 8u, (T + nt - 1u) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        gemv(fl.ffn_w2, HD, 0, 12288, UPD, 0, 3072, T, false);
                    }
                } else {
                    if (!skip_m) fast_moe(fl, T, a);
                }
                write_read_off(cur, a, fl.ffn_wl, fl.ffn_rt, fl.ffn_nx_rl, fl.ffn_nx_nw, T, !fl.is_dense_ffn,
                               fl.pre_xs, fl.pre_xs_rl, fl.pre_xs_nw);
                xs_ready = fl.pre_xs;
            } else if (cur == b) {
                std::swap(a, b);
            }
            ++nblk;
            trace_flush(a, T);
            if (nblk >= max_blocks) return;
        }
        if (save_h) {
            copy_rows(X, 0, HFINP, 0, T * 3072u / 4u);
        } else if (save_h_slot >= 0 && !spec_rows) {
            copy_rows(X, 0, HFINP, size_t(save_h_slot) * 3072u * 4u, 3072u / 4u);
        }
        if (nlog == 0) return;
        if (skip_h) return;
        gemv(t_lm_head, t_lm_head.fwht ? XH : X, size_t(lrow0) * 3072 * 4, 3072, LOGITS, 0, 262144, nlog, false, true);
        if (spec_rows) {
            copy_rows(X, 0, HROWS, 0, nlog * 3072 / 4);
            if (spec_want_argmax) {
                for (uint32_t r = 0; r < nlog; ++r) {
                    PSO_SET("nc_argmax1");
                    [E setBuffer:LOGITS offset:size_t(r) * 262144 * 4 atIndex:0];
                    [E setBuffer:PV offset:0 atIndex:1];
                    [E setBuffer:PI offset:0 atIndex:2];
                    set_u32(262144, 3);
                    [E dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                    PSO_SET("nc_argmax2");
                    [E setBuffer:PV offset:0 atIndex:0];
                    [E setBuffer:PI offset:0 atIndex:1];
                    [E setBuffer:OUTTOK offset:size_t(r) * 4 atIndex:2];
                    set_u32(256, 3);
                    [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                }
            }
        } else if (want_argmax) {
            PSO_SET("nc_argmax1");
            [E setBuffer:LOGITS offset:0 atIndex:0];
            [E setBuffer:PV offset:0 atIndex:1];
            [E setBuffer:PI offset:0 atIndex:2];
            set_u32(262144, 3);
            [E dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            PSO_SET("nc_argmax2");
            [E setBuffer:PV offset:0 atIndex:0];
            [E setBuffer:PI offset:0 atIndex:1];
            [E setBuffer:OUTTOK offset:size_t(tok_slot) * 4 atIndex:2];
            set_u32(256, 3);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            if (chain_ids) {  // feed the next token's embedding without a host round trip
                PSO_SET("nc_tok_to_ids");
                [E setBuffer:OUTTOK offset:size_t(tok_slot) * 4 atIndex:0];
                [E setBuffer:IDS offset:0 atIndex:1];
                [E dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
        }
    }

    // ================= DMTP-5 / Fast Partial-MTP drafter (speculative decoding) =================
    // Wider 32,768 base draft vocab + 512 dynamic context slots = 33,280 rows (1,040 tiles, ~32.4 MiB)
    static constexpr uint32_t PROXY_BASE = 32768u;
    static constexpr uint32_t PROXY_PROMPT = 384u;
    static constexpr uint32_t PROXY_REPLY = 128u;
    static constexpr uint32_t PROXY_CTX = PROXY_PROMPT + PROXY_REPLY;  // 512
    static constexpr uint32_t PROXY_ROWS = PROXY_BASE + PROXY_CTX;     // 33280
    static constexpr uint32_t PROXY_TILES = PROXY_ROWS / 32u;          // 1040

    struct MtpProxyResultH {
        int32_t tok;
        float prob;
        float logit;
        int32_t row;
    };

    struct PackSlot {
        id<MTLBuffer> sec1 = nil, sec3 = nil;
        std::vector<id<MTLBuffer>> sec4_chunks;
        std::map<std::string, Tensor> tens;
        uint64_t e8p_off = 0;
        bool is_gguf = false;
        bool all_exp_repacked = false;
        bool all_trunk_fast = false;
    };
    PackSlot mtp;
    NemoChonkPackReader mtp_reader;
    uint8_t* mtp_map = nullptr;
    size_t mtp_len = 0;
    bool mtp_ok = false;
    id<MTLBuffer> sec2 = nil;                 // main pack section 2 (STRP tables + 32K MXFP4 draft head)
    uint64_t dh_slab_off = 0, dh_ids_off = 0;
    id<MTLBuffer> PAIR = nil, PAIRH = nil, U0 = nil, U1 = nil, HM = nil, HROWS = nil, HFINP = nil, DLG = nil, IDSM = nil, MBUF = nil, DTOKS = nil;
    // Fast Partial-MTP state: Hot-64 MXFP4 mask, bounded INT8 NoPE KV ring, 2-bit unshrunk proxy draft head
    uint32_t mtp_hot_experts = 64u, mtp_topk = 6u, mtp_router_mode = 0u, mtp_W = 16384u, mtp_mpos_lo = 0u;
    bool mtp_need_rot = false, mtp_use_proxy = true;
    float mtp_dcut = 0.0f;
    id<MTLBuffer> MTP_RES_MASK = nil;
    id<MTLBuffer> MTP_KC = nil, MTP_VC = nil, MTP_KS = nil, MTP_VS = nil;
    id<MTLBuffer> PROXY_DVOCAB = nil, PROXY_CODES = nil, PROXY_SCALES = nil;
    id<MTLBuffer> PROXY_XROT = nil, PROXY_XH = nil, PROXY_XSUM = nil;
    id<MTLBuffer> PROXY_TM = nil, PROXY_TZ = nil, PROXY_CVAL = nil, PROXY_CROW = nil, PROXY_OUT = nil;
    id<MTLBuffer> PROXY_CTX_ROWS = nil, PROXY_CTX_TOKS = nil;
    std::vector<uint8_t> proxy_in_sub;
    std::vector<int32_t> proxy_ctx_ids, proxy_pend_rows, proxy_pend_toks;
    uint32_t proxy_ctx_prompt_used = 0u, proxy_ctx_reply_cursor = 0u;
    bool save_h = false;      // prefill: keep the final-normed hidden rows of every token (for the drafter)
    int save_h_slot = -1;     // decode: when >= 0, copy single-row X into HFINP[save_h_slot] (for backoff recovery)
    bool spec_rows = false;   // verify: logits (+ optional argmax) for every row, hidden rows copied to HROWS, GDP state history
    bool spec_want_argmax = true;
    bool hist_on = false;

    void swap_pack() {
        std::swap(sec1, mtp.sec1);
        std::swap(sec3, mtp.sec3);
        std::swap(sec4_chunks, mtp.sec4_chunks);
        std::swap(tens, mtp.tens);
        std::swap(e8p_off, mtp.e8p_off);
        std::swap(is_gguf, mtp.is_gguf);
        std::swap(all_exp_repacked, mtp.all_exp_repacked);
        std::swap(all_trunk_fast, mtp.all_trunk_fast);
    }

    bool load_mtp(const std::string& path, std::string& err) {
        const size_t boundary = on_boundary.size();
        @autoreleasepool {
            if (load_mtp_buffers(path, err)) return true;
            // The base model stays live on failure. Drop the no-copy views
            // and partial scratch before releasing the file mapping.
            mtp_ok = false;
            mtp = {};
            PAIR = PAIRH = U0 = U1 = HM = HROWS = HFINP = DLG = IDSM = MBUF = DTOKS = nil;
            RHIST = CHIST = MTP_RES_MASK = MTP_KC = MTP_VC = MTP_KS = MTP_VS = nil;
            PROXY_DVOCAB = PROXY_CODES = PROXY_SCALES = PROXY_XROT = PROXY_XH = PROXY_XSUM = nil;
            PROXY_TM = PROXY_TZ = PROXY_CVAL = PROXY_CROW = PROXY_OUT = PROXY_CTX_ROWS = PROXY_CTX_TOKS = nil;
            on_boundary.resize(boundary);
        }
        if (mtp_map) munmap(mtp_map, mtp_len);
        mtp_map = nullptr;
        mtp_len = 0;
        return false;
    }

    bool load_mtp_buffers(const std::string& path, std::string& err) {
        const double t0 = now_s();
        if (!mtp_reader.open(path, err, true)) return false;
        const auto& h = mtp_reader.header();
        const uint64_t ws = effective_ws_bytes();
        // Auto-drop DMTP-5 when adding drafter weights + history + scratch would exceed the Metal working set (#10564).
        {
            const uint64_t mtp_pack_bytes = uint64_t(h.sections[1].byte_length) + uint64_t(h.sections[4].byte_length);
            const uint64_t mtp_scratch_bytes = uint64_t(TMAX) * (6144ull * 2ull + 3072ull * 4ull) * 4ull +
                                               (size_t(8) * 32 * (196608 + 16896 * 3) * 4ull) + (32ull << 20);
            const uint64_t mtp_total = mtp_pack_bytes + mtp_scratch_bytes;
            if (ws > 0 && !getenv("NC_MTP_FORCE") && (tight_ws || est_base_bytes + mtp_total > (ws * 95ull) / 100ull)) {
                fprintf(stderr,
                        "[metal] working set %.2f GiB too tight for DMTP-5 (+%.2f GiB on top of %.2f GiB model); "
                        "auto-disabling DMTP-5 and running plain decode (NC_MTP_FORCE=1 overrides)\n",
                        double(ws) / double(1ull << 30), double(mtp_total) / double(1ull << 30), double(est_base_bytes) / double(1ull << 30));
                mtp_ok = false;
                return true;
            }
        }
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open drafter pack"; return false; }
        struct stat st {};
        fstat(fd, &st);
        mtp_len = size_t(st.st_size);
        void* p = mmap(nullptr, mtp_len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) { err = "mmap failed (drafter)"; return false; }
        mtp_map = (uint8_t*)p;
        auto wrap = [&](int sid, id<MTLBuffer> __strong& out) -> bool {
            const auto& s = h.sections[sid];
            if (s.byte_length == 0) return true;
            out = [dev newBufferWithBytesNoCopy:mtp_map + s.file_offset length:s.byte_length
                                        options:MTLResourceStorageModeShared deallocator:nil];
            if (!out) { err = "newBufferWithBytesNoCopy failed (drafter)"; return false; }
            return true;
        };
        if (!wrap(1, mtp.sec1)) return false;

        // Fast Partial-MTP configuration:
        // On unified-memory >= 36 GiB Macs, zero-copy mmap of all 512 MTP experts uses LESS RSS than copying 64 experts
        // and yields +65% higher draft acceptance; smaller Macs default to Hot-64 MXFP4-only + top-6 resident-masked routing.
        mtp_hot_experts = getenv("NC_MTP_HOT_EXPERTS") ? uint32_t(atoi(getenv("NC_MTP_HOT_EXPERTS")))
                                                       : ((ws >= (36ull << 30)) ? 512u : 64u);
        if (mtp_hot_experts == 0u || mtp_hot_experts >= 512u) mtp_hot_experts = 512u;
        mtp_router_mode = getenv("NC_MTP_ROUTER_MODE") ? uint32_t(atoi(getenv("NC_MTP_ROUTER_MODE"))) : 0u;
        mtp_topk = getenv("NC_MTP_TOPK") ? uint32_t(std::max(1, std::min(10, atoi(getenv("NC_MTP_TOPK")))))
                                         : (mtp_router_mode == 1u || mtp_hot_experts >= 512u ? 10u : 6u);
        mtp_use_proxy = (getenv("NC_MTP_NO_PROXY") == nullptr);
        if (const char* dc = getenv("NC_MTP_DCUT")) mtp_dcut = float(atof(dc));
        {
            uint32_t w_req = getenv("NC_MTP_WINDOW") ? uint32_t(atoi(getenv("NC_MTP_WINDOW")))
                                                     : ((ws >= (36ull << 30)) ? 16384u : 8192u);
            w_req = std::max(1024u, std::min(32768u, w_req));
            uint32_t wp2 = 1024u;
            while ((wp2 << 1) <= w_req) wp2 <<= 1;
            mtp_W = wp2;
        }

        // Zero-copy mmap of MTP Section 4 (chunked); for Hot-64 mode, mask router to Hot-64 MXFP4 experts so cold experts never page-fault
        const auto& mexps = mtp_reader.experts();
        if (mexps.size() != 512u) { err = "drafter pack expected 512 experts"; return false; }
        if (!build_chunked_sec4(mtp_map, h, mexps, mtp.sec3, mtp.sec4_chunks, "mtp", err, true)) return false;
        // Keep the optional drafter out of the keep-alive and residency sets
        // until all fallible allocations have succeeded.
        std::vector<id<MTLBuffer>> scratch;
        auto allocate = [&](size_t bytes) {
            id<MTLBuffer> buf = new_shared_buffer(bytes);
            if (buf) scratch.push_back(buf);
            return buf;
        };
        auto publish = [&]() {
            if (mtp.sec1) register_buffer(mtp.sec1);
            if (mtp.sec3) register_buffer(mtp.sec3);
            for (auto buf : mtp.sec4_chunks) register_buffer(buf);
            for (auto buf : scratch) register_buffer(buf);
            if (resset) { [resset commit]; [resset requestResidency]; }
        };
        MTP_RES_MASK = allocate(512);
        if (!MTP_RES_MASK) { err = "failed to allocate drafter mask"; return false; }
        uint8_t* rmask = (uint8_t*)[MTP_RES_MASK contents];
        mtp_need_rot = false;
        size_t mtp_exp_bytes = 0;
        uint32_t n_loaded_exp = 0;
        if (mtp_hot_experts < 512u) {
            std::vector<uint32_t> keep;
            keep.reserve(mtp_hot_experts);
            for (uint32_t i = 0; i < 512u && keep.size() < mtp_hot_experts; ++i) {
                if (mexps[i].w1_code_id == CODEC_MXFP4 && mexps[i].w2_code_id == CODEC_MXFP4) keep.push_back(i);
            }
            if (keep.empty()) {
                for (uint32_t i = 0; i < 512u && keep.size() < mtp_hot_experts; ++i) keep.push_back(i);
            }
            for (uint32_t ei : keep) {
                rmask[ei] = 1u;
                mtp_exp_bytes += size_t(mexps[ei].body_bytes);
                if (mexps[ei].w1_code_id != CODEC_MXFP4 && (mexps[ei].flags & 1u)) mtp_need_rot = true;
            }
            n_loaded_exp = uint32_t(keep.size());
        } else {
            memset(rmask, 1, 512);
            mtp_need_rot = true;
            n_loaded_exp = 512u;
            mtp_exp_bytes = size_t(h.sections[4].byte_length);
        }

        for (const auto& t : mtp_reader.trunk_tensors()) {
            Tensor x;
            x.off = t.offset; x.rows = t.rows; x.cols = t.cols; x.code = kernel_code(t.code_id);
            x.fwht = t.fwht128; x.ok = true;
            mtp.tens[t.name] = x;
        }
        if (!mtp.tens.count("sq.e8p_tables") || !mtp.tens.count("mtp_linear.weight")) { err = "drafter pack lacks tensors"; return false; }
        mtp.e8p_off = mtp.tens["sq.e8p_tables"].off;
        if (is_gguf) {
            // Populate E8P table at E8F[0..2047] from DMTP5.strata (while preserving DeviceIqTables at E8F[2048..])
            memcpy([E8F contents], (const uint8_t*)[mtp.sec1 contents] + mtp.e8p_off, 2048);
        }
        const size_t T = TMAX;
        PAIR = allocate(T * 6144 * 4); PAIRH = allocate(T * 6144 * 4); U0 = allocate(T * 3072 * 4); U1 = allocate(T * 3072 * 4); HM = allocate(T * 3072 * 4);
        HROWS = allocate(16 * 3072 * 4); HFINP = allocate(T * 3072 * 4); DLG = allocate(32768 * 4); IDSM = allocate(T * 4); MBUF = allocate(16); DTOKS = allocate(16 * 4);
        RHIST = allocate(size_t(8) * 32 * 196608 * 4);
        CHIST = allocate(size_t(8) * 32 * 16896 * 3 * 4);
        // Bounded symmetric-INT8 NoPE KV ring (~8.1 MiB @ 16K, replaces ~160 MiB @ 128K full FP16+indexer cache)
        MTP_KC = allocate(size_t(mtp_W) * 256u);
        MTP_VC = allocate(size_t(mtp_W) * 256u);
        MTP_KS = allocate(size_t(mtp_W) * 4u);
        MTP_VS = allocate(size_t(mtp_W) * 4u);
        if (!PAIR || !PAIRH || !U0 || !U1 || !HM || !HROWS || !HFINP || !DLG || !IDSM || !MBUF || !DTOKS ||
            !RHIST || !CHIST || !MTP_KC || !MTP_VC || !MTP_KS || !MTP_VS) {
            err = "failed to allocate drafter scratch";
            return false;
        }

        // Cleanroom 2-bit unshrunk least-squares proxy draft head (16,384 base + 512 dynamic context = 16,896 rows)
        const bool have_ids32k = (sec2 != nil && dh_ids_off != 0) || is_gguf;
        if (mtp_use_proxy ? !have_ids32k : (!sec2 || !dh_ids_off || !dh_slab_off)) {
            err = "draft head unavailable";
            return false;
        }
        if (mtp_use_proxy) {
            std::vector<int32_t> gguf_ids32k;
            const int32_t* ids32k = nullptr;
            if (sec2 != nil && dh_ids_off != 0) {
                ids32k = (const int32_t*)((const uint8_t*)[sec2 contents] + dh_ids_off);
            } else {
                // Tekken v15 vocabulary ids are frequency-ordered (0..999 control, 1000+ BPE by rank):
                // 0..32767 provides the exact top-32K base draft vocabulary for GGUF models.
                gguf_ids32k.resize(32768);
                for (int32_t i = 0; i < 32768; ++i) gguf_ids32k[size_t(i)] = i;
                ids32k = gguf_ids32k.data();
            }
            proxy_in_sub.assign(262144u, 0u);
            proxy_ctx_ids.assign(PROXY_CTX, -1);
            std::vector<int32_t> base_toks;
            base_toks.reserve(PROXY_BASE);
            for (uint32_t i = 0; i < 32768u && base_toks.size() < PROXY_BASE; ++i) {
                const int32_t id = ids32k[i];
                if (id >= 0 && id < 5096 && !proxy_in_sub[size_t(id)]) {
                    proxy_in_sub[size_t(id)] = 1u;
                    base_toks.push_back(id);
                }
            }
            for (uint32_t i = 0; i < 32768u && base_toks.size() < PROXY_BASE; ++i) {
                const int32_t id = ids32k[i];
                if (id >= 0 && id < 262144 && !proxy_in_sub[size_t(id)]) {
                    proxy_in_sub[size_t(id)] = 1u;
                    base_toks.push_back(id);
                }
            }
            while (base_toks.size() < PROXY_BASE) base_toks.push_back(-1);

            PROXY_DVOCAB = allocate(size_t(PROXY_ROWS) * 4u);
            PROXY_CODES = allocate(size_t(PROXY_TILES) * 48u * 32u * 16u);
            PROXY_SCALES = allocate(size_t(PROXY_TILES) * 48u * 32u * 4u);
            PROXY_XROT = allocate(3072u * 4u);
            PROXY_XH = allocate(3072u * 2u);
            PROXY_XSUM = allocate(96u * 4u);
            PROXY_TM = allocate(size_t(PROXY_TILES) * 4u);
            PROXY_TZ = allocate(size_t(PROXY_TILES) * 4u);
            PROXY_CVAL = allocate(size_t(PROXY_TILES) * 4u * 4u);
            PROXY_CROW = allocate(size_t(PROXY_TILES) * 4u * 4u);
            PROXY_OUT = allocate(sizeof(MtpProxyResultH));
            PROXY_CTX_ROWS = allocate(size_t(PROXY_CTX) * 4u);
            PROXY_CTX_TOKS = allocate(size_t(PROXY_CTX) * 4u);
            if (!PROXY_DVOCAB || !PROXY_CODES || !PROXY_SCALES || !PROXY_XROT || !PROXY_XH || !PROXY_XSUM ||
                !PROXY_TM || !PROXY_TZ || !PROXY_CVAL || !PROXY_CROW || !PROXY_OUT || !PROXY_CTX_ROWS || !PROXY_CTX_TOKS) {
                err = "failed to allocate drafter proxy buffers";
                return false;
            }

            int32_t* dv = (int32_t*)[PROXY_DVOCAB contents];
            for (uint32_t i = PROXY_BASE; i < PROXY_ROWS; ++i) dv[i] = -1;
            id<MTLBuffer> base_buf = allocate(size_t(PROXY_BASE) * 4u);
            if (!base_buf) { err = "failed to allocate drafter proxy tokens"; return false; }
            memcpy([base_buf contents], base_toks.data(), size_t(PROXY_BASE) * 4u);
            publish();

            const Tensor& lm = T_("output.weight");
            struct PackP { uint32_t lm_rows, lm_code, has_rows, pad; };
            PackP pp{lm.rows, lm.code, 0u, 0u};
            run_cb([&]() {
                PSO_SET("nc_mtp_proxy_pack_rows");
                [E setBuffer:sec1 offset:lm.off atIndex:0];
                [E setBuffer:E8F offset:0 atIndex:1];
                [E setBuffer:base_buf offset:0 atIndex:2];
                [E setBuffer:base_buf offset:0 atIndex:3];
                [E setBuffer:PROXY_DVOCAB offset:0 atIndex:4];
                [E setBuffer:PROXY_CODES offset:0 atIndex:5];
                [E setBuffer:PROXY_SCALES offset:0 atIndex:6];
                [E setBytes:&pp length:sizeof(pp) atIndex:7];
                [E dispatchThreadgroups:MTLSizeMake(PROXY_BASE, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
            });
            fprintf(stderr, "[metal] Fast Partial-MTP loaded: %u/512 experts (%.1f MiB, top_k=%u, rmode=%u), 2b proxy %u+512 (%.1f MiB, lm_code=%u), INT8 KV ring W=%u (%.1f MiB), dcut=%.2f in %.2fs\n",
                    n_loaded_exp, double(mtp_exp_bytes) / 1048576.0, mtp_topk, mtp_router_mode, PROXY_BASE,
                    double(size_t(PROXY_TILES) * 48u * 32u * 20u) / 1048576.0, lm.code,
                    mtp_W, double(size_t(mtp_W) * (512u + 8u)) / 1048576.0, mtp_dcut, now_s() - t0);
        } else {
            publish();
            fprintf(stderr, "[metal] Fast Partial-MTP loaded (legacy 32K head): %u/512 experts (%.1f MiB, top_k=%u), INT8 KV ring W=%u (%.1f MiB) in %.2fs\n",
                    n_loaded_exp, double(mtp_exp_bytes) / 1048576.0, mtp_topk,
                    mtp_W, double(size_t(mtp_W) * (512u + 8u)) / 1048576.0, now_s() - t0);
        }
        mtp_ok = true;
        return true;
    }

    void mtp_reset_ring(uint32_t pos_lo = 0u) { mtp_mpos_lo = pos_lo; }

    void mtp_begin_request(const int* prompt, uint32_t n) {
        if (!mtp_ok || !mtp_use_proxy) return;
        for (uint32_t i = 0; i < PROXY_CTX; ++i) {
            if (proxy_ctx_ids[i] >= 0) {
                proxy_in_sub[size_t(proxy_ctx_ids[i])] = 0u;
                proxy_ctx_ids[i] = -1;
            }
        }
        proxy_ctx_prompt_used = 0u;
        proxy_ctx_reply_cursor = 0u;
        proxy_pend_rows.clear();
        proxy_pend_toks.clear();
        int32_t* dv = (int32_t*)[PROXY_DVOCAB contents];
        for (uint32_t i = PROXY_BASE; i < PROXY_ROWS; ++i) dv[i] = -1;
        for (int i = int(n) - 1; i >= 0 && proxy_ctx_prompt_used < PROXY_PROMPT; --i) {
            const int tok = prompt[i];
            if (tok < 0 || tok >= 262144 || proxy_in_sub[size_t(tok)] != 0u) continue;
            const uint32_t slot = proxy_ctx_prompt_used++;
            proxy_in_sub[size_t(tok)] = 2u;
            proxy_ctx_ids[slot] = tok;
            proxy_pend_rows.push_back(int32_t(PROXY_BASE + slot));
            proxy_pend_toks.push_back(tok);
        }
        if (!proxy_pend_rows.empty()) run_cb([&]() { encode_mtp_flush_ctx(); });
    }

    void mtp_note_tokens(const int* toks, uint32_t n) {
        if (!mtp_ok || !mtp_use_proxy) return;
        for (uint32_t i = 0; i < n; ++i) {
            const int tok = toks[i];
            if (tok < 0 || tok >= 262144 || proxy_in_sub[size_t(tok)] != 0u) continue;
            const uint32_t slot = PROXY_PROMPT + (proxy_ctx_reply_cursor++ & (PROXY_REPLY - 1u));
            if (proxy_ctx_ids[slot] >= 0) proxy_in_sub[size_t(proxy_ctx_ids[slot])] = 0u;
            proxy_in_sub[size_t(tok)] = 2u;
            proxy_ctx_ids[slot] = tok;
            proxy_pend_rows.push_back(int32_t(PROXY_BASE + slot));
            proxy_pend_toks.push_back(tok);
        }
    }

    void encode_mtp_flush_ctx() {
        if (!mtp_ok || !mtp_use_proxy || proxy_pend_rows.empty()) return;
        const uint32_t n = uint32_t(std::min<size_t>(proxy_pend_rows.size(), size_t(PROXY_CTX)));
        memcpy([PROXY_CTX_ROWS contents], proxy_pend_rows.data(), size_t(n) * 4u);
        memcpy([PROXY_CTX_TOKS contents], proxy_pend_toks.data(), size_t(n) * 4u);
        const Tensor& lm = T_("output.weight");
        struct PackP { uint32_t lm_rows, lm_code, has_rows, pad; };
        PackP pp{lm.rows, lm.code, 1u, 0u};
        PSO_SET("nc_mtp_proxy_pack_rows");
        [E setBuffer:sec1 offset:lm.off atIndex:0];
        [E setBuffer:E8F offset:0 atIndex:1];
        [E setBuffer:PROXY_CTX_ROWS offset:0 atIndex:2];
        [E setBuffer:PROXY_CTX_TOKS offset:0 atIndex:3];
        [E setBuffer:PROXY_DVOCAB offset:0 atIndex:4];
        [E setBuffer:PROXY_CODES offset:0 atIndex:5];
        [E setBuffer:PROXY_SCALES offset:0 atIndex:6];
        [E setBytes:&pp length:sizeof(pp) atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
        proxy_pend_rows.clear();
        proxy_pend_toks.clear();
    }

    void copy_rows(id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst, size_t doff, uint32_t n4) {
        PSO_SET("nc_copy_rows");
        [E setBuffer:src offset:soff atIndex:0];
        [E setBuffer:dst offset:doff atIndex:1];
        set_u32(n4, 2);
        [E dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void rms_rot(id<MTLBuffer> in, const std::string& nw, id<MTLBuffer> out, id<MTLBuffer> outh, uint32_t T) {
        PSO_SET("nc_rms_rot");
        [E setBuffer:in offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_(nw).off atIndex:1];
        [E setBuffer:out offset:0 atIndex:2];
        [E setBuffer:outh offset:0 atIndex:3];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void add2(id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> o, uint32_t n) {
        PSO_SET("nc_add2");
        [E setBuffer:a offset:0 atIndex:0];
        [E setBuffer:b offset:0 atIndex:1];
        [E setBuffer:o offset:0 atIndex:2];
        [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Fast Partial-MTP layer on T pairs (embed(IDSM[i]), hidden row i of hbuf) at ring positions pos0 .. -> HM [T,3072]
    // Uses indexer-free symmetric-INT8 NoPE MQA ring (W_mtp) + Hot-64 MXFP4 top-K ShortcutMoE.
    void encode_mtp(uint32_t T, uint32_t pos0, id<MTLBuffer> hbuf, size_t hoff, bool commit_ring = true) {
        {
            const Tensor& te = T_("tok_embeddings.weight");
            PSO_SET("nc_embed");
            [E setBuffer:sec1 offset:te.off atIndex:0];
            [E setBuffer:IDSM offset:0 atIndex:1];
            [E setBuffer:Sb offset:0 atIndex:2];
            [E setBuffer:E8F offset:0 atIndex:3];
            set_u32(te.code, 4);
            set_u32(te.fwht ? 1 : 0, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        swap_pack();
        const std::string mp = "mtp_layers.0.";
        const std::string ap = mp + "attention.";
        float eps = 1e-5f;
        PSO_SET("nc_mtp_pair");
        [E setBuffer:Sb offset:0 atIndex:0];
        [E setBuffer:hbuf offset:hoff atIndex:1];
        [E setBuffer:sec1 offset:T_("mtp_norm_e.weight").off atIndex:2];
        [E setBuffer:sec1 offset:T_("mtp_norm_h.weight").off atIndex:3];
        [E setBuffer:PAIR offset:0 atIndex:4];
        [E setBuffer:PAIRH offset:0 atIndex:5];
        [E setBytes:&eps length:4 atIndex:6];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gemv_t(T_("mtp_linear.weight"), PAIR, PAIRH, 6144, U0, 3072, T, false);
        rms_rot(U0, mp + "attention_norm.weight", X, XH, T);

        // Indexer-free bounded INT8 NoPE MQA ring attention
        const Tensor &wq = T_(ap + "wq.weight"), &wk = T_(ap + "wk.weight"), &wv = T_(ap + "wv.weight");
        id<MTLBuffer> q_buf = QB, k_buf = KB, v_buf = VB;
        size_t k_off = 0, v_off = 0;
        if (T <= fuse_max_t) {
            const uint32_t oq = 0, ok = T * 4096u, ov = ok + T * 256u;
            multi_gemv({{&wq, wq.fwht ? 1 : 0, oq, 4096}, {&wk, wk.fwht ? 1 : 0, ok, 256}, {&wv, wv.fwht ? 1 : 0, ov, 256}},
                       X, 0, 3072, XH, 3072, QKV, 0, T);
            q_buf = QKV; k_buf = QKV; v_buf = QKV;
            k_off = size_t(ok) * 4u; v_off = size_t(ov) * 4u;
        } else {
            gemv_t(wq, X, XH, 3072, QB, 4096, T, false);
            gemv_t(wk, X, XH, 3072, KB, 256, T, false);
            gemv_t(wv, X, XH, 3072, VB, 256, T, false);
        }
        const uint32_t eff_lo = std::max(mtp_mpos_lo, (pos0 + T > mtp_W) ? (pos0 + T - mtp_W) : 0u);
        const uint32_t kv_len = std::max<uint32_t>(1u, std::min<uint32_t>(mtp_W, (pos0 + T) - eff_lo));
        const uint32_t nsplit = (T <= 4u) ? ((kv_len <= 128u) ? 1u : std::min<uint32_t>(32u, (kv_len + 63u) / 64u)) : 1u;
        struct MtpRingPH { uint32_t pos0, pos_lo, W_mtp, nsplit; };
        MtpRingPH rp{pos0, eff_lo, mtp_W, nsplit};
        PSO_SET("nc_mtp_kv_ring_append_i8");
        [E setBuffer:k_buf offset:k_off atIndex:0];
        [E setBuffer:v_buf offset:v_off atIndex:1];
        [E setBuffer:MTP_KC offset:0 atIndex:2];
        [E setBuffer:MTP_VC offset:0 atIndex:3];
        [E setBuffer:MTP_KS offset:0 atIndex:4];
        [E setBuffer:MTP_VS offset:0 atIndex:5];
        [E setBytes:&rp length:sizeof(rp) atIndex:6];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PSO_SET("nc_mtp_mqa_ring_part_i8");
        [E setBuffer:q_buf offset:0 atIndex:0];
        [E setBuffer:MTP_KC offset:0 atIndex:1];
        [E setBuffer:MTP_VC offset:0 atIndex:2];
        [E setBuffer:MTP_KS offset:0 atIndex:3];
        [E setBuffer:MTP_VS offset:0 atIndex:4];
        [E setBuffer:PACC offset:0 atIndex:5];
        [E setBuffer:PML offset:0 atIndex:6];
        [E setBuffer:ATT offset:0 atIndex:7];
        [E setBuffer:ATTH offset:0 atIndex:8];
        [E setBytes:&rp length:sizeof(rp) atIndex:9];
        [E dispatchThreadgroups:MTLSizeMake(T, nsplit, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        if (nsplit > 1u) {
            PSO_SET("nc_dsa_attn_merge");
            [E setBuffer:PACC offset:0 atIndex:0];
            [E setBuffer:PML offset:0 atIndex:1];
            [E setBuffer:ATT offset:0 atIndex:2];
            [E setBuffer:ATTH offset:0 atIndex:3];
            set_u32(nsplit, 4);
            set_u32(1u, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        if (commit_ring) mtp_mpos_lo = eff_lo;
        gemv_t(T_(ap + "wo.weight"), ATT, ATTH, 4096, UPD, 3072, T, false);
        add2(U0, UPD, U1, T * 3072);

        // Hot-64 MXFP4 + top-K ShortcutMoE
        rms_rot(U0, mp + "shortcut_moe_pre_norm.weight", XS, XSH, T);
        rms_rot(U1, mp + "ffn_norm.weight", X, XH, T);
        const Tensor &gate = T_(mp + "gate.weight"), &down = T_(mp + "routed_expert_down_proj.weight");
        const Tensor &sw1 = T_(mp + "shared_experts.w1.weight"), &sw2 = T_(mp + "shared_experts.w2.weight");
        const Tensor &up = T_(mp + "routed_expert_up_proj.weight");
        struct MtpRoutePH { uint32_t K, mode, has_mask; float rscale; };
        MtpRoutePH rtp{mtp_topk, mtp_router_mode, (mtp_hot_experts < 512u) ? 1u : 0u, 3.16f};
        if (T <= 4u) {
            multi_gemv({{&gate, gate.fwht ? 1 : 0, 0, 512}, {&down, down.fwht ? 1 : 0, T * 512u, 768}}, XS, 0, 3072, XSH, 3072, MOEF, 0, T);
            PSO_SET("nc_mtp_route");
            [E setBuffer:MOEF offset:0 atIndex:0];
            [E setBuffer:sec1 offset:T_(mp + "router_biases").off atIndex:1];
            [E setBuffer:MTP_RES_MASK offset:0 atIndex:2];
            [E setBuffer:IDX offset:0 atIndex:3];
            [E setBuffer:WGT offset:0 atIndex:4];
            [E setBytes:&rtp length:sizeof(rtp) atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const size_t zin_off = size_t(T) * 512u * 4u;
            if (mtp_need_rot) {
                PSO_SET("nc_fwht128");
                [E setBuffer:MOEF offset:zin_off atIndex:0];
                [E setBuffer:ZINH offset:0 atIndex:1];
                set_u32(768u, 2);
                set_u32(0u, 3);
                [E dispatchThreads:MTLSizeMake(size_t(T) * (768u / 128u) * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const size_t shoff = size_t(T) * mtp_topk * 4096u * 4u;
            struct MtpFusedPH { uint32_t stage, nrouted, T, K_exp, sh_rows, sh_K, sh_code, pad; };
            for (uint32_t st = 1u; st <= 2u; ++st) {
                const Tensor& sw = (st == 1u) ? sw1 : sw2;
                const uint32_t nrouted = T * mtp_topk * ((st == 1u) ? 4096u : 768u) / 8u;
                MtpFusedPH fp{st, nrouted, T, mtp_topk, sw.rows, sw.cols, sw.code, 0u};
                PSO_SET("nc_mtp_moe_fused");
                [E setBuffer:sec3 offset:0 atIndex:1];
                [E setBuffer:IDX offset:0 atIndex:2];
                [E setBuffer:(st == 1u ? MOEF : AQ) offset:(st == 1u ? zin_off : 0) atIndex:3];
                [E setBuffer:(st == 1u ? ZINH : AHQ) offset:0 atIndex:4];
                [E setBuffer:(st == 1u ? HQ : YQ) offset:0 atIndex:5];
                [E setBytes:&fp length:sizeof(fp) atIndex:6];
                [E setBuffer:E8F offset:0 atIndex:7];
                [E setBuffer:sec1 offset:sw.off atIndex:8];
                if (st == 1u) [E setBuffer:(sw.fwht ? XH : X) offset:0 atIndex:9];
                else [E setBuffer:AHQ offset:shoff atIndex:9];
                [E setBuffer:(st == 1u ? HQ : UPD2) offset:(st == 1u ? shoff : 0) atIndex:10];
                [E dispatchThreadgroups:MTLSizeMake(nrouted + (sw.rows + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (st == 1u) {
                    PSO_SET("nc_expert_act");
                    [E setBuffer:HQ offset:0 atIndex:0];
                    [E setBuffer:AQ offset:0 atIndex:1];
                    [E setBuffer:AHQ offset:0 atIndex:2];
                    [E dispatchThreads:MTLSizeMake(size_t(T) * (mtp_topk + 1u) * 32u * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            struct MtpUpPH { uint32_t K_exp, up_code, up_fwht; float eps; };
            MtpUpPH upp{mtp_topk, up.code, up.fwht ? 1u : 0u, eps};
            PSO_SET("nc_mtp_up_combine_res");
            [E setBuffer:YQ offset:0 atIndex:0];
            [E setBuffer:WGT offset:0 atIndex:1];
            [E setBuffer:sec1 offset:up.off atIndex:2];
            [E setBuffer:U1 offset:0 atIndex:3];
            [E setBuffer:UPD2 offset:0 atIndex:4];
            [E setBuffer:U1 offset:0 atIndex:5];
            [E setBytes:&upp length:sizeof(upp) atIndex:6];
            [E setBuffer:E8F offset:0 atIndex:7];
            [E dispatchThreadgroups:MTLSizeMake(384, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // Batched tail prefill (T > 4)
            gemv(gate, XS, 0, 3072, RL, 0, 512, T, false, true);
            PSO_SET("nc_mtp_route");
            [E setBuffer:RL offset:0 atIndex:0];
            [E setBuffer:sec1 offset:T_(mp + "router_biases").off atIndex:1];
            [E setBuffer:MTP_RES_MASK offset:0 atIndex:2];
            [E setBuffer:IDX offset:0 atIndex:3];
            [E setBuffer:WGT offset:0 atIndex:4];
            [E setBytes:&rtp length:sizeof(rtp) atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (down.fwht) fwht(XS, XSH, 3072, T, false);
            gemv_t(down, XS, XSH, 3072, ZIN, 768, T, false);
            if (mtp_need_rot) fwht(ZIN, ZINH, 768, T, false);
            const uint32_t n = T * mtp_topk;
            const uint32_t ts = 32u;
            PSO_SET("nc_moe_clear");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MCUR offset:0 atIndex:1];
            [E dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_count");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MCNT offset:0 atIndex:1];
            set_u32(n, 2);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_scan");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MTILES offset:0 atIndex:2];
            [E setBuffer:MMETA offset:0 atIndex:3];
            set_u32(ts, 4);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            PSO_SET("nc_moe_scatter");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MCUR offset:0 atIndex:2];
            [E setBuffer:MORD offset:0 atIndex:3];
            set_u32(n, 4);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const uint32_t maxtiles = std::min<uint32_t>(512u, n) + (n + ts - 1u) / ts;
            {
                const uint32_t rbm = use_mpp ? rb_mpp : 64u;
                PSO_SET(use_mpp ? "nc_mtp_expert_gemm_mpp_32" : "nc_mtp_expert_gemm_32");
                [E setBuffer:sec3 offset:0 atIndex:1];
                [E setBuffer:MTILES offset:0 atIndex:2];
                [E setBuffer:MMETA offset:0 atIndex:3];
                [E setBuffer:MORD offset:0 atIndex:4];
                [E setBuffer:ZIN offset:0 atIndex:5];
                [E setBuffer:ZINH offset:0 atIndex:6];
                [E setBuffer:HQ offset:0 atIndex:7];
                ExpertP p1{1u, 0u, n, mtp_topk};
                [E setBytes:&p1 length:sizeof(p1) atIndex:8];
                [E setBuffer:E8F offset:0 atIndex:9];
                [E dispatchThreadgroups:MTLSizeMake((4096u + rbm - 1u) / rbm, maxtiles, 1) threadsPerThreadgroup:MTLSizeMake(rbm * 2u, 1, 1)];
            }
            PSO_SET("nc_expert_act");
            [E setBuffer:HQ offset:0 atIndex:0];
            [E setBuffer:AQ offset:0 atIndex:1];
            [E setBuffer:AHQ offset:0 atIndex:2];
            [E dispatchThreads:MTLSizeMake(size_t(n) * 32u * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            {
                const uint32_t rbm = use_mpp ? rb_mpp : 64u;
                PSO_SET(use_mpp ? "nc_mtp_expert_gemm_mpp_32" : "nc_mtp_expert_gemm_32");
                [E setBuffer:sec3 offset:0 atIndex:1];
                [E setBuffer:MTILES offset:0 atIndex:2];
                [E setBuffer:MMETA offset:0 atIndex:3];
                [E setBuffer:MORD offset:0 atIndex:4];
                [E setBuffer:AQ offset:0 atIndex:5];
                [E setBuffer:AHQ offset:0 atIndex:6];
                [E setBuffer:YQ offset:0 atIndex:7];
                ExpertP p2{2u, 0u, n, 1u};
                [E setBytes:&p2 length:sizeof(p2) atIndex:8];
                [E setBuffer:E8F offset:0 atIndex:9];
                [E dispatchThreadgroups:MTLSizeMake((768u + rbm - 1u) / rbm, maxtiles, 1) threadsPerThreadgroup:MTLSizeMake(rbm * 2u, 1, 1)];
            }
            PSO_SET("nc_mtp_combine");
            [E setBuffer:YQ offset:0 atIndex:0];
            [E setBuffer:WGT offset:0 atIndex:1];
            [E setBuffer:ZN offset:0 atIndex:2];
            set_u32(mtp_topk, 3);
            [E setBytes:&eps length:4 atIndex:4];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
            if (up.fwht) fwht(ZN, ZNH, 768, T, false);
            gemv_t(up, ZN, ZNH, 768, UPD, 3072, T, false);
            gemv_t(sw1, X, XH, 3072, SH, 4096, T, false);
            fwht(SH, SHH, 4096, T, true);
            gemv_t(sw2, SHH, SHH, 4096, UPD, 3072, T, true);
            add2(U1, UPD, U1, T * 3072);
        }

        PSO_SET("nc_rmsnorm");
        [E setBuffer:U1 offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_("mtp_norm.weight").off atIndex:1];
        [E setBuffer:HM offset:0 atIndex:2];
        set_u32(3072, 3);
        [E setBytes:&eps length:4 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        swap_pack();
    }

    // Draft head on one hidden row -> writes drafted token id to ids_a[slot_a], ids_b[slot_b] and PROXY_OUT (prob)
    void encode_draft_head(id<MTLBuffer> hbuf, size_t hoff, id<MTLBuffer> ids_a, uint32_t slot_a, id<MTLBuffer> ids_b, uint32_t slot_b) {
        if (mtp_use_proxy && PROXY_CODES != nil) {
            const Tensor& lm = T_("output.weight");
            PSO_SET("nc_mtp_proxy_prep_x");
            [E setBuffer:hbuf offset:hoff atIndex:0];
            [E setBuffer:PROXY_XROT offset:0 atIndex:1];
            [E setBuffer:PROXY_XH offset:0 atIndex:2];
            [E setBuffer:PROXY_XSUM offset:0 atIndex:3];
            set_u32(lm.fwht ? 1u : 0u, 4);
            [E dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            PSO_SET("nc_mtp_proxy_score");
            [E setBuffer:PROXY_XH offset:0 atIndex:0];
            [E setBuffer:PROXY_XSUM offset:0 atIndex:1];
            [E setBuffer:PROXY_DVOCAB offset:0 atIndex:2];
            [E setBuffer:PROXY_CODES offset:0 atIndex:3];
            [E setBuffer:PROXY_SCALES offset:0 atIndex:4];
            [E setBuffer:PROXY_TM offset:0 atIndex:5];
            [E setBuffer:PROXY_TZ offset:0 atIndex:6];
            [E setBuffer:PROXY_CVAL offset:0 atIndex:7];
            [E setBuffer:PROXY_CROW offset:0 atIndex:8];
            [E dispatchThreadgroups:MTLSizeMake(PROXY_TILES, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            struct RescoreP { uint32_t n_tiles, lm_rows, lm_code, slot_a, slot_b, write_ids; };
            RescoreP rp{PROXY_TILES, lm.rows, lm.code, slot_a, slot_b, 1u};
            PSO_SET("nc_mtp_proxy_rescore");
            [E setBuffer:PROXY_XROT offset:0 atIndex:0];
            [E setBuffer:sec1 offset:lm.off atIndex:1];
            [E setBuffer:E8F offset:0 atIndex:2];
            [E setBuffer:PROXY_DVOCAB offset:0 atIndex:3];
            [E setBuffer:PROXY_TM offset:0 atIndex:4];
            [E setBuffer:PROXY_TZ offset:0 atIndex:5];
            [E setBuffer:PROXY_CVAL offset:0 atIndex:6];
            [E setBuffer:PROXY_CROW offset:0 atIndex:7];
            [E setBuffer:PROXY_OUT offset:0 atIndex:8];
            [E setBuffer:ids_a offset:0 atIndex:9];
            [E setBuffer:ids_b offset:0 atIndex:10];
            [E setBytes:&rp length:sizeof(rp) atIndex:11];
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            return;
        }
        PSO_SET("nc_gemv_1");
        [E setBuffer:sec2 offset:dh_slab_off atIndex:0];
        [E setBuffer:hbuf offset:hoff atIndex:1];
        [E setBuffer:DLG offset:0 atIndex:2];
        GemvP gp{32768, 3072, 3072, 32768, 1, 0, 9, 0};
        [E setBytes:&gp length:sizeof(gp) atIndex:3];
        [E setBuffer:E8F offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(32768 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        PSO_SET("nc_argmax1");
        [E setBuffer:DLG offset:0 atIndex:0];
        [E setBuffer:PV offset:0 atIndex:1];
        [E setBuffer:PI offset:0 atIndex:2];
        set_u32(32768, 3);
        [E dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        PSO_SET("nc_argmax2");
        [E setBuffer:PV offset:0 atIndex:0];
        [E setBuffer:PI offset:0 atIndex:1];
        [E setBuffer:DTOKS offset:0 atIndex:2];
        set_u32(32, 3);
        [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        for (int w = 0; w < 2; ++w) {
            PSO_SET("nc_map_token");
            [E setBuffer:DTOKS offset:0 atIndex:0];
            [E setBuffer:sec2 offset:dh_ids_off atIndex:1];
            [E setBuffer:(w == 0 ? ids_a : ids_b) offset:0 atIndex:2];
            set_u32(w == 0 ? slot_a : slot_b, 3);
            [E dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }

    void encode_restore_state() {
        PSO_SET("nc_restore_state");
        [E setBuffer:RHIST offset:0 atIndex:0];
        [E setBuffer:RECALL offset:0 atIndex:1];
        [E setBuffer:CHIST offset:0 atIndex:2];
        [E setBuffer:CONVALL offset:0 atIndex:3];
        [E setBuffer:MBUF offset:0 atIndex:4];
        const size_t n4 = size_t(32) * (196608 / 4) + size_t(32) * (16896 * 3 / 4);
        [E dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_verify_batch(uint32_t k_actual, uint32_t pos, bool want_argmax = true) {
        spec_rows = true;
        spec_want_argmax = want_argmax;
        hist_on = true;
        encode_forward_fast(k_actual + 1u, pos, 0, k_actual + 1u, false);
        spec_rows = false;
        spec_want_argmax = true;
        hist_on = false;
    }

    // One suffix-lookup verify round (zero MTP draft-head cost!): restores GDP state, optionally catches up MTP KV ring,
    // and verifies IDS[0..k_look] in a single zero-sync command buffer.
    void run_lookup_verify_round(uint32_t Tc, uint32_t Lm, uint32_t pos, uint32_t k_look, bool catchup_mtp, bool want_argmax = true) {
        if (!ensure_kv_capacity(pos + k_look + 1u, pos)) exit(6);
        run_cb([&]() {
            if (catchup_mtp) encode_mtp_flush_ctx();
            encode_restore_state();
            if (catchup_mtp && Tc > 0u) encode_mtp(Tc, Lm, HROWS, 0, true);
            encode_verify_batch(k_look, pos, want_argmax);
        });
    }

    // One speculative round (returns actual draft depth k_actual in 1..max_k).
    // Uses D-Cut calibrated confidence gating when max_k >= 2 && mtp_dcut > 0 && mtp_use_proxy;
    // otherwise fuses catch-up + drafts + verify into a single zero-sync command buffer!
    uint32_t run_spec_round(uint32_t Tc, uint32_t Lm, uint32_t pos, uint32_t max_k, int eos_id = 2, bool want_argmax = true) {
        max_k = std::max(1u, std::min(max_k, 3u));
        if (!ensure_kv_capacity(pos + max_k + 1u, pos)) exit(6);
        const bool adaptive = (max_k >= 2u && mtp_dcut > 0.0f && mtp_use_proxy && PROXY_CODES != nil);
        if (!adaptive) {
            run_cb([&]() {
                encode_mtp_flush_ctx();
                encode_restore_state();
                encode_mtp(Tc, Lm, HROWS, 0, true);
                encode_draft_head(HM, size_t(Tc - 1u) * 3072u * 4u, IDS, 1u, IDSM, 0u);
                for (uint32_t j = 2u; j <= max_k; ++j) {
                    const size_t hrow = (j == 2u) ? size_t(Tc - 1u) : 0u;
                    encode_mtp(1u, pos + (j - 2u), HM, hrow * 3072u * 4u, false);
                    encode_draft_head(HM, 0u, IDS, j, IDSM, 0u);
                }
                encode_verify_batch(max_k, pos, want_argmax);
            });
            return max_k;
        }
        // Adaptive D-Cut depth 1..3: sync after draft 1 (and draft 2 if max_k==3); fuse final draft into verify CB!
        run_cb([&]() {
            encode_mtp_flush_ctx();
            encode_restore_state();
            encode_mtp(Tc, Lm, HROWS, 0, true);
            encode_draft_head(HM, size_t(Tc - 1u) * 3072u * 4u, IDS, 1u, IDSM, 0u);
        });
        const MtpProxyResultH pr1 = *(const MtpProxyResultH*)[PROXY_OUT contents];
        if (pr1.tok == eos_id || pr1.prob < mtp_dcut) {
            run_cb([&]() { encode_verify_batch(1u, pos, want_argmax); });
            return 1u;
        }
        if (max_k == 2u) {
            run_cb([&]() {
                encode_mtp(1u, pos, HM, size_t(Tc - 1u) * 3072u * 4u, false);
                encode_draft_head(HM, 0u, IDS, 2u, IDSM, 0u);
                encode_verify_batch(2u, pos, want_argmax);
            });
            return 2u;
        }
        // max_k == 3
        run_cb([&]() {
            encode_mtp(1u, pos, HM, size_t(Tc - 1u) * 3072u * 4u, false);
            encode_draft_head(HM, 0u, IDS, 2u, IDSM, 0u);
        });
        const MtpProxyResultH pr2 = *(const MtpProxyResultH*)[PROXY_OUT contents];
        if (pr2.tok == eos_id || pr2.prob < mtp_dcut) {
            run_cb([&]() { encode_verify_batch(2u, pos, want_argmax); });
            return 2u;
        }
        run_cb([&]() {
            encode_mtp(1u, pos + 1u, HM, 0u, false);
            encode_draft_head(HM, 0u, IDS, 3u, IDSM, 0u);
            encode_verify_batch(3u, pos, want_argmax);
        });
        return 3u;
    }

    // tracing (debug): dump the stream state after every block, one command buffer per block
    FILE* trace_f = nullptr;
    int max_blocks = 1000;
    void trace_flush(id<MTLBuffer> st, uint32_t T) {
        if (!trace_f) return;
        [E endEncoding];
        [cur_cb commit];
        [cur_cb waitUntilCompleted];
        if ([cur_cb error]) {
            fprintf(stderr, "command buffer error (trace): %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
            exit(5);
        }
        fwrite([st contents], 1, size_t(T) * 3 * 3072 * 4, trace_f);
        cur_cb = [q commandBuffer];
        E = new_encoder();
    }

    // run an arbitrary encode function in one command buffer, synchronously
    double run_cb(const std::function<void()>& f) {
        @autoreleasepool {
            cur_cb = [q commandBuffer];
            E = new_encoder();
            f();
            [E endEncoding];
            E = nil;
            touch_commit();
            const double t0 = now_s();
            [cur_cb commit];
            [cur_cb waitUntilCompleted];
            touch_commit();
            if ([cur_cb error]) {
                fprintf(stderr, "command buffer error: %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
                exit(5);
            }
            cur_cb = nil;
            prof_collect();
            return now_s() - t0;
        }
    }

    // pipelined decode: encode + commit one token forward without waiting (the token ids chain on the GPU)
    int tok_slot = 0;
    bool chain_ids = false;
    id<MTLCommandBuffer> submit_decode(uint32_t pos0, int slot) {
        if (!ensure_kv_capacity(pos0 + 1u, pos0)) exit(6);
        @autoreleasepool {
            tok_slot = slot;
            chain_ids = true;
            cur_cb = [q commandBuffer];
            E = new_encoder();
            encode_forward_fast(1, pos0, 0, 1, true);
            [E endEncoding];
            E = nil;
            chain_ids = false;
            id<MTLCommandBuffer> cb = cur_cb;
            cur_cb = nil;
            touch_commit();
            [cb commit];
            return cb;
        }
    }

    // run one forward pass synchronously
    double run(uint32_t T, uint32_t pos0, uint32_t lrow0, uint32_t nlog, bool want_argmax) {
        if (!ensure_kv_capacity(pos0 + T, pos0)) exit(6);
        @autoreleasepool {
            cur_cb = [q commandBuffer];
            E = new_encoder();
            if (T <= fuse_max_t) encode_forward_fast(T, pos0, lrow0, nlog, want_argmax);
            else encode_forward(T, pos0, lrow0, nlog, want_argmax);
            [E endEncoding];
            E = nil;
            touch_commit();
            const double t0 = now_s();
            [cur_cb commit];
            [cur_cb waitUntilCompleted];
            touch_commit();
            if ([cur_cb error]) {
                fprintf(stderr, "command buffer error: %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
                exit(5);
            }
            cur_cb = nil;
            prof_collect();
            return now_s() - t0;
        }
    }
};

// micro-benchmark of one weight matrix: M tokens, `iters` back-to-back launches, GPU time from the command buffer
// dispatch overhead probe: N dependent tiny dispatches (each reads and writes the same buffer, so hazard tracking serializes)
static void bench_dispatch(Engine& eng, int n) {
    for (int rep = 0; rep < 3; ++rep) {
        id<MTLCommandBuffer> cb = [eng.q commandBuffer];
        eng.E = [cb computeCommandEncoder];
        for (int i = 0; i < n; ++i) {
            [eng.E setComputePipelineState:eng.P("nc_relu2")];
            [eng.E setBuffer:eng.X offset:0 atIndex:0];
            [eng.E setBuffer:eng.X offset:0 atIndex:1];
            [eng.E dispatchThreads:MTLSizeMake(3072, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [eng.E endEncoding];
        eng.E = nil;
        [cb commit];
        [cb waitUntilCompleted];
        printf("dispatch-chain %d dependent tiny dispatches: %.3f ms (%.2f us each)\n", n, ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3,
               ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6 / n);
    }
}

static void bench_matrix(Engine& eng, const std::string& name, uint32_t M, int iters) {
    if (name == "dispatch") { bench_dispatch(eng, 1000); return; }
    const Tensor& w = eng.T_(name);
    struct Mode { const char* nm; uint32_t gemm_min; uint32_t bm; };
    const Mode modes[] = {{"gemv", 1u << 30, 0}, {"gemm32", 1, 32}, {"gemm64", 1, 64}};
    for (const Mode& md : modes) {
        eng.gemm_min_m = md.gemm_min;
        eng.force_bm = md.bm;
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            id<MTLCommandBuffer> cb = [eng.q commandBuffer];
            eng.E = [cb computeCommandEncoder];
            for (int i = 0; i < iters; ++i) eng.gemv(w, eng.XH, 0, w.cols, eng.PROJ, 0, w.rows, M, false);
            [eng.E endEncoding];
            eng.E = nil;
            [cb commit];
            [cb waitUntilCompleted];
            best = std::min(best, ([cb GPUEndTime] - [cb GPUStartTime]) / iters);
        }
        const double macs = double(w.rows) * w.cols * M;
        printf("bench %-48s code %u %ux%u M=%u %-7s %8.3f ms  %7.2f TFLOPS  %7.1f Gweights-decoded/s(if once)\n", name.c_str(), w.code,
               w.rows, w.cols, M, md.nm, best * 1e3, 2 * macs / best / 1e12, double(w.rows) * w.cols / best / 1e9);
    }
    eng.gemm_min_m = 16;
    eng.force_bm = 0;
}

struct PosOut {
    std::vector<int> ids;
    std::vector<float> vals;
    float lse;
};

static PosOut top64(const float* lg) {
    std::vector<int> idx(262144);
    for (int i = 0; i < 262144; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    PosOut o;
    float m = lg[idx[0]];
    double s = 0;
    for (int i = 0; i < 262144; ++i) s += std::exp(double(lg[i]) - m);
    o.lse = float(m + std::log(s));
    for (int i = 0; i < 64; ++i) { o.ids.push_back(idx[i]); o.vals.push_back(lg[idx[i]]); }
    return o;
}

}  // namespace

// teacher-forced golden run: for every <id>.tids.bin (n, seq[n], teacher top-64 ids[n][64]) write <id>.bin with, for every
// position, the engine's logsumexp, its own top-64 ids/logits and its logits at the teacher's top-64 ids
#include <dirent.h>
static void run_golden(Engine& eng, const std::string& indir, const std::string& outdir, uint32_t chunk = 8u) {
    chunk = std::max(1u, std::min(chunk, 8u));
    DIR* d = opendir(indir.c_str());
    if (!d) { fprintf(stderr, "cannot open %s\n", indir.c_str()); return; }
    std::vector<std::string> files;
    while (dirent* e = readdir(d)) {
        std::string nm = e->d_name;
        if (nm.size() > 9 && nm.substr(nm.size() - 9) == ".tids.bin") files.push_back(nm);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    mkdir(outdir.c_str(), 0755);
    struct Rec { float lse; int ids[64]; float vals[64]; float at[64]; };
    static_assert(sizeof(Rec) == 772, "record layout");
    for (const std::string& fn : files) {
        FILE* f = fopen((indir + "/" + fn).c_str(), "rb");
        int32_t n = 0;
        if (fread(&n, 4, 1, f) != 1) { fclose(f); continue; }
        std::vector<int32_t> seq(n), tids(size_t(n) * 64);
        if (fread(seq.data(), 4, n, f) != size_t(n) || fread(tids.data(), 4, tids.size(), f) != tids.size()) { fclose(f); continue; }
        fclose(f);
        eng.reset();
        std::vector<Rec> out(n);
        const double t0 = now_s();
        for (int pos = 0; pos < n; pos += int(chunk)) {
            const uint32_t s = uint32_t(std::min<int>(int(chunk), n - pos));
            memcpy([eng.IDS contents], seq.data() + pos, s * 4);
            eng.run(s, uint32_t(pos), 0, s, false);
            const float* lg = (const float*)[eng.LOGITS contents];
            for (uint32_t r = 0; r < s; ++r) {
                const float* l = lg + size_t(r) * 262144;
                Rec& rec = out[pos + r];
                PosOut p = top64(l);
                rec.lse = p.lse;
                for (int k = 0; k < 64; ++k) { rec.ids[k] = p.ids[k]; rec.vals[k] = p.vals[k]; rec.at[k] = l[tids[size_t(pos + r) * 64 + k]]; }
            }
        }
        const std::string id = fn.substr(0, fn.size() - 9);
        FILE* o = fopen((outdir + "/" + id + ".bin").c_str(), "wb");
        fwrite(&n, 4, 1, o);
        fwrite(out.data(), sizeof(Rec), n, o);
        fclose(o);
        fprintf(stderr, "[golden chunk=%u] %s: %d positions in %.1fs\n", chunk, id.c_str(), n, now_s() - t0);
    }
}

// speculative (Fast Partial-MTP / DMTP-5) greedy generation: MTP drafter chain + k+1 token verification per round
static void run_spec(Engine& eng, const std::string& name, const std::vector<int>& ids, int gen, uint32_t k, FILE* fo,
                     bool quiet = false, double* round_ms = nullptr) {
    eng.reset();
    const uint32_t saved_fuse = eng.fuse_max_t;
    eng.fuse_max_t = 0;
    const uint32_t n = uint32_t(ids.size());
    const uint32_t first_cell = (n > 1u + eng.mtp_W) ? (n - 1u - eng.mtp_W) : 0u;
    eng.mtp_reset_ring(first_cell);
    uint32_t pos = 0;
    double t0 = now_s();
    while (pos < n) {
        const uint32_t T = std::min<uint32_t>(n - pos, eng.TMAX);
        memcpy([eng.IDS contents], ids.data() + pos, T * 4);
        const bool last = (pos + T == n);
        const uint32_t chunk_end = last ? (pos + T - 1u) : (pos + T);
        const bool need_mtp = (chunk_end > first_cell) || last;
        eng.save_h = need_mtp;
        eng.run(T, pos, last ? T - 1 : 0, last ? 1 : 0, last);
        if (chunk_end > first_cell) {
            const uint32_t run_beg = std::max(pos, first_cell);
            const uint32_t run_end = chunk_end;
            const uint32_t Tm = run_end - run_beg;
            if (Tm > 0u) {
                memcpy([eng.IDSM contents], ids.data() + run_beg + 1u, Tm * 4u);
                const size_t h_off = size_t(run_beg - pos) * 3072u * 4u;
                eng.run_cb([&]() { eng.encode_mtp(Tm, run_beg, eng.HFINP, h_off, true); });
            }
        }
        if (last) eng.run_cb([&]() { eng.copy_rows(eng.HFINP, size_t(T - 1) * 3072 * 4, eng.HROWS, 0, 3072 / 4); });
        pos += T;
    }
    eng.save_h = false;
    eng.fuse_max_t = saved_fuse;
    eng.mtp_begin_request(ids.data(), n);
    std::vector<int> out;
    int cur = ((int*)[eng.OUTTOK contents])[0];
    out.push_back(cur);
    eng.mtp_note_tokens(&cur, 1u);
    const double tp = now_s() - t0;
    fprintf(stderr, "[%s] prefill (main + drafter) %u tokens in %.2fs (%.1f tok/s)\n", name.c_str(), n, tp, n / tp);
    if (eng.prof) eng.pagg.clear();
    uint32_t Lm = n - 1, ppos = n, Tc = 1;
    ((int*)[eng.IDSM contents])[0] = cur;
    ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
    int rounds = 0, acc_total = 0, drafted_total = 0;
    t0 = now_s();
    while (int(out.size()) < gen) {
        ((int*)[eng.IDS contents])[0] = cur;
        const uint32_t max_k = std::min<uint32_t>(k, uint32_t(std::max(1, gen - int(out.size()))));
        const uint32_t ak = eng.run_spec_round(Tc, Lm, ppos, max_k, 2);
        const int* g = (const int*)[eng.OUTTOK contents];
        const int* d = (const int*)[eng.IDS contents];
        uint32_t m = 0;
        while (m < ak && d[m + 1] == g[m]) ++m;
        if (getenv("NC_SPEC_DEBUG")) {
            const float* hm = (const float*)[eng.HM contents];
            const float* u0 = (const float*)[eng.U0 contents];
            const float* u1 = (const float*)[eng.U1 contents];
            const float* att = (const float*)[eng.ATT contents];
            const float* yq = (const float*)[eng.YQ contents];
            const float* upd2 = (const float*)[eng.UPD2 contents];
            const float* hr = (const float*)[eng.HROWS contents];
            fprintf(stderr, "round %d pos %u Tc %u cur %d ak %u | hr=%.4g u0=%.4g att=%.4g yq=%.4g upd2=%.4g u1=%.4g hm=%.4g | drafts",
                    rounds, ppos, Tc, cur, ak, hr[0], u0[0], att[0], yq[0], upd2[0], u1[0], hm[0]);
            for (uint32_t j = 1; j <= ak; ++j) fprintf(stderr, " %d", d[j]);
            fprintf(stderr, " | main");
            for (uint32_t j = 0; j <= ak; ++j) fprintf(stderr, " %d", g[j]);
            fprintf(stderr, " | m=%u\n", m);
        }
        std::vector<int> nxt_tokens;  // tokens of the next catch-up
        for (uint32_t j = 0; j < m; ++j) {
            out.push_back(d[j + 1]);
            nxt_tokens.push_back(d[j + 1]);
        }
        out.push_back(g[m]);
        nxt_tokens.push_back(g[m]);
        eng.mtp_note_tokens(nxt_tokens.data(), uint32_t(nxt_tokens.size()));
        ++rounds;
        drafted_total += int(ak);
        acc_total += int(m);
        Lm = ppos;
        ppos += m + 1;
        Tc = m + 1;
        cur = g[m];
        memcpy([eng.IDSM contents], nxt_tokens.data(), nxt_tokens.size() * 4);
        ((uint32_t*)[eng.MBUF contents])[0] = (m < ak) ? m : 0xFFFFFFFFu;
    }
    const double td = now_s() - t0;
    if (eng.prof) eng.prof_print(rounds);
    const int produced = int(out.size()) - 1;
    if (round_ms) *round_ms = rounds ? td / rounds * 1e3 : 0.0;
    if (quiet) return;
    fprintf(stderr, "[%s] spec decode (k=%u): %d tokens in %.2fs (%.2f tok/s), %d rounds, %.2f drafts accepted/round, %.2f tokens/round (avg depth %.2f)\n",
            name.c_str(), k, produced, td, produced / td, rounds, double(acc_total) / rounds, double(produced) / rounds,
            rounds ? double(drafted_total) / rounds : 0.0);
    printf("%s spec-gen:", name.c_str());
    for (int i = 0; i < std::min<int>(gen, int(out.size())); ++i) printf(" %d", out[i]);
    printf("\n");
    fflush(stdout);
    (void)fo;
}

// ---------------------------------------------------------------------------------------------
// `--serve`: the line protocol serve/server.py speaks to strata-nemochonk (token ids in, token ids out)
//   stdin : GEN <max_new> [temperature=T|temp=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [prefill=1] <id>,<id>,...   STOP   QUIT|EXIT
//   stdout: INFO ...   READY <max_ctx> stop   [RESUME n]  PP <done> <total> <ms> <tok/s>  T <id> ...  DONE <made> <prompt_tokens>
//           <prompt_ms> <decode_ms> <finish> <mtp_accepted> <mtp_drafted> <reused>      ERR <text>
// Greedy unless temperature > 0. With `--spec-pack DMTP5.strata` (k=1 chain drafter; NC_SERVE_K=1 + --draft-k N for k>1) greedy
// requests draft + verify, output identical to plain greedy; DONE reports accepted/drafted. A start-up calibration measures
// round cost vs a pipelined plain step and a request backs off to plain when its windowed tokens/round fall below
// 1.0 x break-even (round cost over a plain step) (NC_SPEC_MIN_TPR overrides, NC_SPEC_OFF=1 disables, NC_SERVE_STATS=1 logs per request).
// The conversation cache keeps the state of the last request: a prompt that continues it
// (same token prefix) only reads the new tokens.
// ---------------------------------------------------------------------------------------------
#include "strata/core/serve_stop_bound.hpp"

namespace {
struct SamplerCfg {
    double temperature = 0.0, top_p = 1.0, min_p = 0.005;
    int top_k = 0;
    uint64_t seed = 0;
    bool has_seed = false;
};

static uint64_t nc_metal_random_seed() {
    static std::atomic<uint64_t> counter{0};
    uint64_t x = 0;
    try {
        std::random_device rd;
        x = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    const uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    x ^= t ^ (seq * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static int sample_token(const float* lg, const SamplerCfg& c, Rng& rng) {
    constexpr int V = 262144;
    if (c.temperature <= 0.0) {
        int bi = 0;
        float bv = lg[0];
        for (int i = 1; i < V; ++i)
            if (lg[i] > bv) { bv = lg[i]; bi = i; }
        return bi;
    }
    const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;
    // Fast exact threshold pre-filter ahead of FP64 top-k/min-p/top-p sampling (P12.3):
    // 1) 8-wide max scan finds lmax_f in ~0.04 ms (zero heap allocations).
    // 2) Any token with logit < lmax_f + T * log(min_p) - 1e-4 is mathematically guaranteed to fail min_p.
    //    Typically 5..200 tokens pass instead of partial-sorting all 262,144 entries (~12x faster, 100% bit-exact FP64).
    float m0 = lg[0], m1 = lg[1], m2 = lg[2], m3 = lg[3], m4 = lg[4], m5 = lg[5], m6 = lg[6], m7 = lg[7];
    for (int i = 8; i < V; i += 8) {
        if (lg[i + 0] > m0) m0 = lg[i + 0];
        if (lg[i + 1] > m1) m1 = lg[i + 1];
        if (lg[i + 2] > m2) m2 = lg[i + 2];
        if (lg[i + 3] > m3) m3 = lg[i + 3];
        if (lg[i + 4] > m4) m4 = lg[i + 4];
        if (lg[i + 5] > m5) m5 = lg[i + 5];
        if (lg[i + 6] > m6) m6 = lg[i + 6];
        if (lg[i + 7] > m7) m7 = lg[i + 7];
    }
    const float lmax_f = std::max({std::max(m0, m1), std::max(m2, m3), std::max(m4, m5), std::max(m6, m7)});

    static thread_local std::vector<int> cand;
    cand.clear();
    if (cand.capacity() < 8192) cand.reserve(8192);
    auto cmp = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };

    if (c.min_p > 0.0 && c.min_p <= 1.0) {
        const double thr_d = double(lmax_f) + c.temperature * std::log(c.min_p) - 1e-4;
        const float thr = float(thr_d);
        for (int i = 0; i < V; ++i) {
            if (lg[i] >= thr) cand.push_back(i);
        }
    } else {
        // min_p == 0: fast progressive cutoff that guarantees at least ncand top elements without sorting 262K
        for (float gap : {12.0f, 24.0f}) {
            cand.clear();
            const float thr = lmax_f - gap;
            for (int i = 0; i < V; ++i) {
                if (lg[i] >= thr) cand.push_back(i);
            }
            if (int(cand.size()) >= ncand) break;
        }
        if (int(cand.size()) < ncand) {
            cand.resize(V);
            for (int i = 0; i < V; ++i) cand[i] = i;
        }
    }
    if (cand.empty()) {
        int bi = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[bi]) bi = i;
        return bi;
    }
    const int use_n = std::min<int>(int(cand.size()), ncand);
    if (int(cand.size()) > ncand) {
        std::partial_sort(cand.begin(), cand.begin() + use_n, cand.end(), cmp);
    } else {
        std::sort(cand.begin(), cand.end(), cmp);
    }

    const double lmax = double(lg[cand[0]]);
    static thread_local std::vector<double> p;
    p.resize(size_t(use_n));
    for (int i = 0; i < use_n; ++i) {
        p[size_t(i)] = std::exp((double(lg[cand[size_t(i)]]) - lmax) / c.temperature);
    }
    // min_p (relative to the best), then top_p over the renormalized rest (identical FP64 arithmetic)
    int keep = use_n;
    for (int i = 0; i < use_n; ++i)
        if (p[size_t(i)] / p[0] < c.min_p) { keep = i; break; }
    keep = std::max(keep, 1);
    double ksum = 0.0;
    for (int i = 0; i < keep; ++i) ksum += p[size_t(i)];
    if (c.top_p < 1.0) {
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += p[size_t(i)] / ksum;
            if (acc >= c.top_p) { keep = i + 1; break; }
        }
        ksum = 0.0;
        for (int i = 0; i < keep; ++i) ksum += p[size_t(i)];
    }
    double r = rng.uniform() * ksum;
    for (int i = 0; i < keep; ++i) {
        r -= p[size_t(i)];
        if (r <= 0.0) return cand[size_t(i)];
    }
    return cand[size_t(keep - 1)];
}

// Cleanroom dual-table stateful cursor SuffixDrafter (ported from engine/src/nemochonk/ncx/ncx_spec2.inc).
struct MetalSuffixDrafter {
    static constexpr int MAX_SLOTS = 4;
    static constexpr int LONG_ORDER = 8;
    struct PosList {
        int pos[MAX_SLOTS];
        uint8_t count = 0;
        uint8_t head = 0;
        void push(int p) {
            pos[head] = p;
            head = uint8_t((head + 1) & (MAX_SLOTS - 1));
            if (count < MAX_SLOTS) ++count;
        }
    };
    int n = 3;
    std::unordered_map<uint64_t, PosList> prompt_idx;
    std::unordered_map<uint64_t, PosList> gen_idx;
    std::unordered_map<uint64_t, PosList> prompt_long_idx;
    std::unordered_map<uint64_t, PosList> gen_long_idx;
    size_t prompt_len = 0;
    size_t gen_done = 0;
    int cur_pos = -1;
    int cur_len = 0;

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        return x;
    }
    static uint64_t key_n(const int* p, int order) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < order; ++i) h = mix(h ^ uint32_t(p[i])) + uint64_t(i);
        return h;
    }
    void reset(const std::vector<int>& prompt, int look_min = 3) {
        n = std::max(2, look_min);
        prompt_idx.clear();
        gen_idx.clear();
        prompt_long_idx.clear();
        gen_long_idx.clear();
        prompt_len = prompt.size();
        gen_done = prompt_len;
        cur_pos = -1;
        cur_len = 0;
        if (prompt_len >= size_t(n)) {
            prompt_idx.reserve(prompt_len);
            for (size_t i = size_t(n - 1); i < prompt_len; ++i) {
                prompt_idx[key_n(prompt.data() + i + 1 - size_t(n), n)].push(int(i));
                if (i + 1 >= size_t(LONG_ORDER)) {
                    prompt_long_idx[key_n(prompt.data() + i + 1 - size_t(LONG_ORDER), LONG_ORDER)].push(int(i));
                }
            }
        }
    }
    void sync_gen(const std::vector<int>& h, size_t upto) {
        for (; gen_done <= upto && gen_done < h.size(); ++gen_done) {
            if (int(gen_done) + 1 >= n) gen_idx[key_n(h.data() + gen_done + 1 - size_t(n), n)].push(int(gen_done));
            if (int(gen_done) + 1 >= LONG_ORDER) gen_long_idx[key_n(h.data() + gen_done + 1 - size_t(LONG_ORDER), LONG_ORDER)].push(int(gen_done));
        }
    }
    void note_committed(const std::vector<int>& h, int tok) {
        if (cur_pos >= 0 && cur_pos + 1 < int(h.size()) && h[size_t(cur_pos)] == tok) {
            ++cur_pos;
            cur_len = std::min(64, cur_len + 1);
            return;
        }
        cur_pos = -1;
        cur_len = 0;
    }
    int find(const std::vector<int>& h, int& match_len) {
        match_len = 0;
        if (int(h.size()) < n) return -1;
        if (cur_pos >= 1 && cur_pos < int(h.size()) - 1 && cur_len >= n) {
            const int end = cur_pos - 1;
            if (h[size_t(end)] == h.back()) {
                match_len = cur_len;
                return end;
            }
            cur_pos = -1;
            cur_len = 0;
        }
        int best_end = -1, best_len = 0;
        auto scan = [&](const std::unordered_map<uint64_t, PosList>& tbl, uint64_t k) {
            auto it = tbl.find(k);
            if (it == tbl.end()) return;
            const PosList& pl = it->second;
            for (int c = 0; c < int(pl.count); ++c) {
                const int end = pl.pos[c];
                if (end < 0 || end + 1 >= int(h.size())) continue;
                int L = 0;
                while (L < 64 && end - L >= 0 && int(h.size()) - 1 - L >= 0 &&
                       h[size_t(end - L)] == h[h.size() - 1 - size_t(L)]) ++L;
                if (L < n) continue;
                if (L > best_len || (L == best_len && end > best_end)) {
                    best_len = L;
                    best_end = end;
                }
            }
        };
        if (int(h.size()) >= LONG_ORDER) {
            const uint64_t lk = key_n(h.data() + h.size() - size_t(LONG_ORDER), LONG_ORDER);
            scan(gen_long_idx, lk);
            scan(prompt_long_idx, lk);
        }
        const uint64_t k = key_n(h.data() + h.size() - size_t(n), n);
        scan(gen_idx, k);
        scan(prompt_idx, k);
        if (best_end >= 0) {
            cur_pos = best_end + 1;
            cur_len = best_len;
            match_len = best_len;
        }
        return best_end;
    }
};

// UMA-safe automatic host-RAM conversation cache sizing on macOS (P09):
// 25% of available host RAM above a 4 GiB parking floor, capped at 8192 MiB, stepped by 256 MiB, off below 1024 MiB or when tight_ws.
static int auto_metal_conv_cache_mib(const Engine& eng) {
    if (eng.tight_ws || eng.xa.on) return 0;
    vm_size_t page_size = 0;
    mach_port_t host = mach_host_self();
    if (host_page_size(host, &page_size) != KERN_SUCCESS || page_size == 0) page_size = vm_size_t(getpagesize());
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS) return 0;
    const uint64_t avail_bytes = (uint64_t(vm.free_count) + uint64_t(vm.inactive_count)) * uint64_t(page_size);
    const int64_t avail_mib = int64_t(avail_bytes >> 20);
    constexpr int64_t min_free_mib = 4096;
    const int64_t usable = avail_mib - min_free_mib;
    if (usable <= 0) return 0;
    int64_t mib = usable / 4;
    if (mib > 8192) mib = 8192;
    mib -= mib % 256;
    return mib >= 1024 ? int(mib) : 0;
}

struct LineQueue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    void push(std::string s) {
        std::lock_guard<std::mutex> g(m);
        q.push_back(std::move(s));
        cv.notify_all();
    }
    bool pop(std::string& out, bool wait) {
        std::unique_lock<std::mutex> g(m);
        if (wait) cv.wait(g, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
    // true when a STOP is waiting (consumed); other queued lines stay
    bool take_stop() {
        std::lock_guard<std::mutex> g(m);
        for (auto it = q.begin(); it != q.end(); ++it)
            if (*it == "STOP") { q.erase(it); return true; }
        return false;
    }
};
}  // namespace

// DMTP5 inside --serve (greedy requests only). The MTP layer's cache holds the pair (embed(tok[p+1]), hidden[p]) at position p.
// After a request the pairs of positions [Lm, Lm+Tc) are still pending (their hidden rows sit in HROWS, their next tokens in
// IDSM; the last one is patched with the real next prompt token on resume), so a conversation that continues the cache
// can go on drafting. Any request that does not keep the drafter in step (sampled, back-off) invalidates it.
struct ServeSpec {
    bool valid = false;  // pairs of positions < Lm + Tc are in the MTP cache or pending as described below
    uint32_t Lm = 0, Tc = 0, next = 0;  // next == number of main-model tokens processed (== cached.size()) when valid
};

struct MetalImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

static bool metal_imgs_prefix_match(const std::vector<MetalImgSig>& c_imgs,
                                    const std::vector<uint64_t>& req_h,
                                    const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

static bool metal_imgs_match_live(const std::vector<MetalImgSig>& c_imgs,
                                  const std::vector<MetalImgSig>& live_imgs) {
    if (c_imgs.size() > live_imgs.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != live_imgs[i].hash || c_imgs[i].bytes != live_imgs[i].bytes ||
            c_imgs[i].n_tokens != live_imgs[i].n_tokens) return false;
    }
    return true;
}

static bool metal_imgs_equal(const std::vector<MetalImgSig>& a, const std::vector<MetalImgSig>& b) {
    return a.size() == b.size() && metal_imgs_match_live(a, b);
}

// In-session prefix checkpoint (#11148, #12886): DSA KV/indexer caches are position-indexed in unified memory, so
// rewinding to any earlier prefix position only requires restoring the compact GDP recurrent state (~35 MiB) and
// optionally the MTP ring state (~4 MiB). Also tracks complete image signatures for multimodal prefix reuse and
// explicit `pin=` protection (#12268).
struct MetalCkpt {
    std::vector<int> toks;
    std::vector<MetalImgSig> imgs;
    std::vector<uint8_t> conv;
    std::vector<uint8_t> rec;
    bool has_mtp = false;
    bool pinned = false;
    ServeSpec ss;
    uint32_t mtp_mpos_lo = 0;
    std::vector<uint8_t> mtp_kc, mtp_vc, mtp_ks, mtp_vs, hrows, idsm;
    uint64_t used = 0;
    size_t total_bytes() const {
        return toks.size() * sizeof(int) + conv.size() + rec.size() +
               mtp_kc.size() + mtp_vc.size() + mtp_ks.size() + mtp_vs.size() + hrows.size() + idsm.size();
    }
};

// Host-RAM conversation cache (#11148, #12886): parks a conversation's active DSA KV slice [0..toks.size()) plus its
// GDP checkpoints and image signatures when an intervening session (e.g. subagent or title request) runs, then
// restores it on return.
struct MetalParkedConv {
    std::vector<int> toks;
    std::vector<MetalImgSig> imgs;
    int prompt_len = 0;
    std::vector<uint8_t> kv_blob;
    std::vector<uint8_t> live_conv;
    std::vector<uint8_t> live_rec;
    bool live_has_mtp = false;
    ServeSpec live_ss;
    uint32_t live_mtp_mpos_lo = 0;
    std::vector<uint8_t> live_mtp_kc, live_mtp_vc, live_mtp_ks, live_mtp_vs, live_hrows, live_idsm;
    std::vector<MetalCkpt> ckpts;
    uint64_t used = 0;
    size_t total_bytes() const {
        size_t b = toks.size() * sizeof(int) + kv_blob.size() + live_conv.size() + live_rec.size() +
                   live_mtp_kc.size() + live_mtp_vc.size() + live_mtp_ks.size() + live_mtp_vs.size() +
                   live_hrows.size() + live_idsm.size();
        for (const auto& c : ckpts) b += c.total_bytes();
        return b;
    }
};

static size_t metal_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    const size_t m = std::min({a.size(), b.size(), lim});
    size_t i = 0;
    while (i < m && a[i] == b[i]) ++i;
    return i;
}

static size_t metal_kv_bytes_per_tok(const Engine& eng) {
    return eng.kc.size() * size_t(2ull * eng.kv_row_bytes(256) + eng.kv_row_bytes(128));
}

static void metal_ckpt_save(const Engine& eng, MetalCkpt& c, const ServeSpec& ss, bool save_mtp) {
    @autoreleasepool {
    const size_t cbytes = size_t([eng.CONVALL length]);
    const size_t rbytes = size_t([eng.RECALL length]);
    c.conv.resize(cbytes);
    c.rec.resize(rbytes);
    memcpy(c.conv.data(), [eng.CONVALL contents], cbytes);
    memcpy(c.rec.data(), [eng.RECALL contents], rbytes);
    c.has_mtp = save_mtp && eng.mtp_ok && ss.valid && ss.next == c.toks.size() &&
                eng.MTP_KC != nil && eng.MTP_VC != nil && eng.MTP_KS != nil && eng.MTP_VS != nil;
    if (c.has_mtp) {
        c.ss = ss;
        c.mtp_mpos_lo = eng.mtp_mpos_lo;
        auto cp_buf = [](id<MTLBuffer> buf, size_t nbytes, std::vector<uint8_t>& dst) {
            dst.resize(nbytes);
            if (nbytes > 0) memcpy(dst.data(), [buf contents], nbytes);
        };
        cp_buf(eng.MTP_KC, size_t([eng.MTP_KC length]), c.mtp_kc);
        cp_buf(eng.MTP_VC, size_t([eng.MTP_VC length]), c.mtp_vc);
        cp_buf(eng.MTP_KS, size_t([eng.MTP_KS length]), c.mtp_ks);
        cp_buf(eng.MTP_VS, size_t([eng.MTP_VS length]), c.mtp_vs);
        const size_t hb = std::min(size_t([eng.HROWS length]), size_t(ss.Tc) * 3072u * 4u);
        const size_t ib = std::min(size_t([eng.IDSM length]), size_t(ss.Tc) * 4u);
        cp_buf(eng.HROWS, hb, c.hrows);
        cp_buf(eng.IDSM, ib, c.idsm);
    } else {
        c.mtp_kc.clear(); c.mtp_vc.clear(); c.mtp_ks.clear(); c.mtp_vs.clear(); c.hrows.clear(); c.idsm.clear();
    }
    }
}

static void metal_ckpt_restore(Engine& eng, const MetalCkpt& c, ServeSpec& ss) {
    @autoreleasepool {
    eng.tok_slot = 0;
    eng.chain_ids = false;
    memcpy([eng.CONVALL contents], c.conv.data(), std::min(c.conv.size(), size_t([eng.CONVALL length])));
    memcpy([eng.RECALL contents], c.rec.data(), std::min(c.rec.size(), size_t([eng.RECALL length])));
    if (c.has_mtp && eng.mtp_ok && eng.MTP_KC != nil) {
        ss = c.ss;
        eng.mtp_mpos_lo = c.mtp_mpos_lo;
        memcpy([eng.MTP_KC contents], c.mtp_kc.data(), std::min(c.mtp_kc.size(), size_t([eng.MTP_KC length])));
        memcpy([eng.MTP_VC contents], c.mtp_vc.data(), std::min(c.mtp_vc.size(), size_t([eng.MTP_VC length])));
        memcpy([eng.MTP_KS contents], c.mtp_ks.data(), std::min(c.mtp_ks.size(), size_t([eng.MTP_KS length])));
        memcpy([eng.MTP_VS contents], c.mtp_vs.data(), std::min(c.mtp_vs.size(), size_t([eng.MTP_VS length])));
        if (!c.hrows.empty()) memcpy([eng.HROWS contents], c.hrows.data(), std::min(c.hrows.size(), size_t([eng.HROWS length])));
        if (!c.idsm.empty()) memcpy([eng.IDSM contents], c.idsm.data(), std::min(c.idsm.size(), size_t([eng.IDSM length])));
    } else {
        ss.valid = false;
    }
    }
}

static size_t metal_park_save(const Engine& eng, MetalParkedConv& p, const std::vector<int>& live,
                              const std::vector<MetalImgSig>& live_imgs,
                              const std::vector<MetalCkpt>& cks, const ServeSpec& ss) {
    size_t saved_bytes = 0;
    @autoreleasepool {
    const size_t len = live.size();
    p.toks = live;
    p.imgs = live_imgs;
    const size_t k_b = len * size_t(eng.kv_row_bytes(256));
    const size_t v_b = len * size_t(eng.kv_row_bytes(256));
    const size_t ik_b = len * size_t(eng.kv_row_bytes(128));
    const size_t kv_tot = eng.kc.size() * (k_b + v_b + ik_b);
    p.kv_blob.resize(kv_tot);
    size_t off = 0;
    for (const auto& kv : eng.kc) {
        const int lid = kv.first;
        memcpy(p.kv_blob.data() + off, [kv.second contents], k_b); off += k_b;
        memcpy(p.kv_blob.data() + off, [eng.vc.at(lid) contents], v_b); off += v_b;
        memcpy(p.kv_blob.data() + off, [eng.ikc.at(lid) contents], ik_b); off += ik_b;
    }
    const size_t cbytes = size_t([eng.CONVALL length]);
    const size_t rbytes = size_t([eng.RECALL length]);
    p.live_conv.resize(cbytes);
    p.live_rec.resize(rbytes);
    memcpy(p.live_conv.data(), [eng.CONVALL contents], cbytes);
    memcpy(p.live_rec.data(), [eng.RECALL contents], rbytes);
    p.live_has_mtp = eng.mtp_ok && ss.valid && ss.next == len &&
                     eng.MTP_KC != nil && eng.MTP_VC != nil && eng.MTP_KS != nil && eng.MTP_VS != nil;
    if (p.live_has_mtp) {
        p.live_ss = ss;
        p.live_mtp_mpos_lo = eng.mtp_mpos_lo;
        auto cp_buf = [](id<MTLBuffer> buf, size_t nbytes, std::vector<uint8_t>& dst) {
            dst.resize(nbytes);
            if (nbytes > 0) memcpy(dst.data(), [buf contents], nbytes);
        };
        cp_buf(eng.MTP_KC, size_t([eng.MTP_KC length]), p.live_mtp_kc);
        cp_buf(eng.MTP_VC, size_t([eng.MTP_VC length]), p.live_mtp_vc);
        cp_buf(eng.MTP_KS, size_t([eng.MTP_KS length]), p.live_mtp_ks);
        cp_buf(eng.MTP_VS, size_t([eng.MTP_VS length]), p.live_mtp_vs);
        const size_t hb = std::min(size_t([eng.HROWS length]), size_t(ss.Tc) * 3072u * 4u);
        const size_t ib = std::min(size_t([eng.IDSM length]), size_t(ss.Tc) * 4u);
        cp_buf(eng.HROWS, hb, p.live_hrows);
        cp_buf(eng.IDSM, ib, p.live_idsm);
    } else {
        p.live_mtp_kc.clear(); p.live_mtp_vc.clear(); p.live_mtp_ks.clear(); p.live_mtp_vs.clear();
        p.live_hrows.clear(); p.live_idsm.clear();
    }
    p.ckpts.clear();
    for (const auto& c : cks) {
        if (c.toks.size() <= len && metal_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
            metal_imgs_match_live(c.imgs, live_imgs)) {
            p.ckpts.push_back(c);
        }
    }
    saved_bytes = p.total_bytes();
    }
    return saved_bytes;
}

static size_t metal_park_restore(Engine& eng, const MetalParkedConv& p, const MetalCkpt* ck, ServeSpec& ss) {
    size_t copied = 0;
    @autoreleasepool {
    const size_t total_len = p.toks.size();
    const size_t use_len = ck ? ck->toks.size() : total_len;
    if (!eng.kv_prepare_for_restore(uint32_t(use_len))) {
        fprintf(stderr, "[nc-metal] ERROR: failed to prepare KV capacity for parked conv restore (%zu tokens)\n", use_len);
        return 0;
    }
    const size_t src_k = total_len * size_t(eng.kv_row_bytes(256));
    const size_t src_v = total_len * size_t(eng.kv_row_bytes(256));
    const size_t src_ik = total_len * size_t(eng.kv_row_bytes(128));
    const size_t dst_k = use_len * size_t(eng.kv_row_bytes(256));
    const size_t dst_v = use_len * size_t(eng.kv_row_bytes(256));
    const size_t dst_ik = use_len * size_t(eng.kv_row_bytes(128));
    size_t off = 0;
    for (const auto& kv : eng.kc) {
        const int lid = kv.first;
        memcpy([kv.second contents], p.kv_blob.data() + off, dst_k); off += src_k; copied += dst_k;
        memcpy([eng.vc.at(lid) contents], p.kv_blob.data() + off, dst_v); off += src_v; copied += dst_v;
        memcpy([eng.ikc.at(lid) contents], p.kv_blob.data() + off, dst_ik); off += src_ik; copied += dst_ik;
    }
    if (ck) {
        metal_ckpt_restore(eng, *ck, ss);
        copied += ck->conv.size() + ck->rec.size();
    } else {
        eng.tok_slot = 0;
        eng.chain_ids = false;
        memcpy([eng.CONVALL contents], p.live_conv.data(), std::min(p.live_conv.size(), size_t([eng.CONVALL length])));
        memcpy([eng.RECALL contents], p.live_rec.data(), std::min(p.live_rec.size(), size_t([eng.RECALL length])));
        if (p.live_has_mtp && eng.mtp_ok && eng.MTP_KC != nil) {
            ss = p.live_ss;
            eng.mtp_mpos_lo = p.live_mtp_mpos_lo;
            memcpy([eng.MTP_KC contents], p.live_mtp_kc.data(), std::min(p.live_mtp_kc.size(), size_t([eng.MTP_KC length])));
            memcpy([eng.MTP_VC contents], p.live_mtp_vc.data(), std::min(p.live_mtp_vc.size(), size_t([eng.MTP_VC length])));
            memcpy([eng.MTP_KS contents], p.live_mtp_ks.data(), std::min(p.live_mtp_ks.size(), size_t([eng.MTP_KS length])));
            memcpy([eng.MTP_VS contents], p.live_mtp_vs.data(), std::min(p.live_mtp_vs.size(), size_t([eng.MTP_VS length])));
            if (!p.live_hrows.empty()) memcpy([eng.HROWS contents], p.live_hrows.data(), std::min(p.live_hrows.size(), size_t([eng.HROWS length])));
            if (!p.live_idsm.empty()) memcpy([eng.IDSM contents], p.live_idsm.data(), std::min(p.live_idsm.size(), size_t([eng.IDSM length])));
            copied += p.live_mtp_kc.size() + p.live_mtp_vc.size() + p.live_mtp_ks.size() + p.live_mtp_vs.size();
        } else {
            ss.valid = false;
        }
        copied += p.live_conv.size() + p.live_rec.size();
    }
    }
    return copied;
}

static int run_serve_protocol(Engine& eng, uint32_t ctx, int eos_id, const std::string& pack_name,
                              bool spec_on = false, uint32_t spec_k = 1, bool user_draft_k = false,
                              bool prefix_cache = true, int max_ckpts = 16,
                              int conv_cache_mib = -1, int conv_cache_slots = 12, int conv_min_tokens = 1024) {
    LineQueue& lq = *new LineQueue;  // outlives the detached reader thread (no destructor race at exit)
    ServeSpec ss_;
    if (conv_cache_mib < 0) {
        conv_cache_mib = auto_metal_conv_cache_mib(eng);
    }
    eng.start_keepalive();
    // Speculative drafting policy (P12.3 + P12.4):
    // - Calibrate pipelined plain greedy, plain sampled (T=1.0), k=1 round, and k=2 round once at startup.
    // - Auto-select k=1 vs k=2 from measured round-cost ratio unless --draft-k was explicitly passed.
    // - Keep greedy and sampled break-evens and statistics separate; allow recoverable backoff.
    const bool spec_force_off = getenv("NC_SPEC_OFF") != nullptr;
    const bool spec_sampled_on = !getenv("NC_SPEC_SAMPLED") || atoi(getenv("NC_SPEC_SAMPLED")) != 0;
    const bool lookup_on = !getenv("NC_LOOKUP") || atoi(getenv("NC_LOOKUP")) != 0;
    const int retry_toks_base = getenv("NC_SPEC_RETRY_TOKS") ? std::max(64, atoi(getenv("NC_SPEC_RETRY_TOKS"))) : 256;

    uint32_t k_greedy = spec_k, k_sampled = spec_k;
    double be_greedy[4] = {1.0, 1.40, 1.70, 2.05};
    double be_sampled[4] = {1.0, 1.40, 1.70, 2.05};
    struct ModeSpecStats {
        uint64_t rounds = 0, drafted = 0, accepted = 0, lookup_rounds = 0, backoffs = 0, recoveries = 0;
    };
    ModeSpecStats st_greedy{}, st_sampled{};

    if (spec_on && !spec_force_off) {
        std::vector<int> cal;
        cal.push_back(1); cal.push_back(3);
        for (int i = 0; i < 10; ++i) cal.push_back(1000 + 997 * i);
        // Best of passes 1..2 (pass 0 warms pipelines + GPU clock ramp)
        double tp_ms = 1e30, ts_ms = 1e30, tr_ms[4] = {1e30, 1e30, 1e30, 1e30};
        for (int rep = 0; rep < 3; ++rep) {
            eng.reset();
            eng.tok_slot = 0;
            memcpy([eng.IDS contents], cal.data(), cal.size() * 4);
            eng.run(uint32_t(cal.size()), 0, uint32_t(cal.size()) - 1, 1, true);
            ((int*)[eng.IDS contents])[0] = ((const int*)[eng.OUTTOK contents])[0];
            uint32_t cp = uint32_t(cal.size());
            const int NCAL = 28;
            id<MTLCommandBuffer> prev = nil;
            double tc0 = 0.0;
            for (int g = 1; g <= NCAL; ++g) {
                id<MTLCommandBuffer> cb = eng.submit_decode(cp, g & 7);
                ++cp;
                if (prev) [prev waitUntilCompleted];
                prev = cb;
                if (g == 8) tc0 = now_s();
            }
            [prev waitUntilCompleted];
            const double pm = (now_s() - tc0) / (NCAL - 7) * 1e3;
            eng.tok_slot = 0;

            // Measure plain sampled step time (with fast exact pre-filter sampler)
            double sm = pm;
            {
                eng.reset();
                memcpy([eng.IDS contents], cal.data(), cal.size() * 4);
                eng.run(uint32_t(cal.size()), 0, uint32_t(cal.size()) - 1, 1, false);
                SamplerCfg sc_cal; sc_cal.temperature = 1.0; sc_cal.min_p = 0.005;
                Rng rng_cal(12345ull);
                int tok_s = sample_token((const float*)[eng.LOGITS contents], sc_cal, rng_cal);
                uint32_t sp = uint32_t(cal.size());
                double ts0 = 0.0;
                const int NSCAL = 14;
                for (int g = 1; g <= NSCAL; ++g) {
                    if (g == 5) ts0 = now_s();
                    ((int*)[eng.IDS contents])[0] = tok_s;
                    eng.run(1, sp, 0, 1, false);
                    ++sp;
                    tok_s = sample_token((const float*)[eng.LOGITS contents], sc_cal, rng_cal);
                }
                sm = (now_s() - ts0) / (NSCAL - 4) * 1e3;
            }

            double r1 = 0.0, r2 = 0.0, r3 = 0.0;
            run_spec(eng, "calib-k1", cal, 24, 1u, nullptr, true, &r1);
            run_spec(eng, "calib-k2", cal, 24, 2u, nullptr, true, &r2);
            if (user_draft_k && spec_k >= 3u) run_spec(eng, "calib-k3", cal, 24, 3u, nullptr, true, &r3);
            if (rep > 0) {
                tp_ms = std::min(tp_ms, pm);
                ts_ms = std::min(ts_ms, sm);
                if (r1 > 0.0) tr_ms[1] = std::min(tr_ms[1], r1);
                if (r2 > 0.0) tr_ms[2] = std::min(tr_ms[2], r2);
                if (r3 > 0.0) tr_ms[3] = std::min(tr_ms[3], r3);
            }
        }
        eng.reset();
        if (tr_ms[3] > 1e20) tr_ms[3] = tr_ms[2] * 1.25;
        for (int k = 1; k <= 3; ++k) {
            be_greedy[k]  = (tp_ms > 0.0 && tr_ms[k] < 1e20) ? (tr_ms[k] / tp_ms) : (1.0 + 0.38 * k);
            be_sampled[k] = (ts_ms > 0.0 && tr_ms[k] < 1e20) ? (tr_ms[k] / ts_ms) : (1.0 + 0.38 * k);
        }
        if (const char* e = getenv("NC_SPEC_MIN_TPR")) {
            const double ov = atof(e);
            for (int k = 1; k <= 3; ++k) { be_greedy[k] = ov; be_sampled[k] = ov; }
        }
        if (!user_draft_k) {
            const double ratio21 = (tr_ms[1] > 0.0) ? (tr_ms[2] / tr_ms[1]) : 1.30;
            // k=2 beats k=1 when (1+p+p^2)/(1+p) > tr2/tr1 -> 1.225 at p=0.60 (greedy), 1.167 at p=0.50 (sampled)
            k_greedy  = (ratio21 < 1.225) ? 2u : 1u;
            k_sampled = (ratio21 < 1.167) ? 2u : 1u;
        }
        fprintf(stderr,
                "[serve spec] calibration: plain %.2f ms (sampled %.2f ms), k=1 %.2f ms (be %.2f/%.2f), k=2 %.2f ms (be %.2f/%.2f), "
                "depth greedy=%u sampled=%u (auto=%d, sampled_spec=%d, lookup=%d)\n",
                tp_ms, ts_ms, tr_ms[1], be_greedy[1], be_sampled[1], tr_ms[2], be_greedy[2], be_sampled[2],
                k_greedy, k_sampled, user_draft_k ? 0 : 1, spec_sampled_on ? 1 : 0, lookup_on ? 1 : 0);
    }
    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            lq.push(line);
        }
        std::lock_guard<std::mutex> g(lq.m);
        lq.eof = true;
        lq.cv.notify_all();
    });
    reader.detach();
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    if (conv_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
        fprintf(stderr, "[metal] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                conv_cache_mib, conv_cache_slots, conv_min_tokens);
    }
    std::string spec_label = "off";
    if (spec_on && !spec_force_off) {
        spec_label = "dmtp5-k" + std::to_string(k_greedy) + (spec_sampled_on ? "-sampled" : "-greedy");
        if (lookup_on) spec_label += "+lookup";
    }
    printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=metal gpus=1 blocks=%zu vocab=262144 chunk=%u vram_experts=%u/%zu mtp=%d spec=%s pack=%s images=%d vision=%s prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d kv_resident=%u\n",
           eng.lids.size(), eng.TMAX, eng.xa.on ? eng.xa.nslots : 14336u, eng.xa.on ? (eng.xa.src.size() / 2) : size_t(14336),
           (spec_on && !spec_force_off) ? 1 : 0, spec_label.c_str(), pack_name.c_str(),
           eng.vis_ok ? 1 : 0, eng.vision_label(), prefix_cache ? 1 : 0, conv_on ? conv_cache_mib : 0, conv_on ? conv_cache_slots : 0,
           eng.kv_lazy ? eng.kv_resident_cells : 0u);
    printf("READY %u stop hold\n", ctx);
    fflush(stdout);
    struct MetalImgEmbEntry {
        uint64_t hash = 0, bytes = 0, used = 0;
        int n_tokens = 0;
        std::vector<uint16_t> emb;
    };
    std::vector<MetalImgEmbEntry> img_cache;
    size_t img_cache_bytes = 0;
    uint64_t img_cache_clock = 0;
    auto pct_decode = [](const std::string& s) -> std::string {
        std::string out;
        out.reserve(s.size());
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '%' && i + 2 < s.size()) {
                int hi = hex(s[i + 1]), lo = hex(s[i + 2]);
                if (hi >= 0 && lo >= 0) { out.push_back(char((hi << 4) | lo)); i += 2; continue; }
            }
            out.push_back(s[i]);
        }
        return out;
    };
    auto hash_file = [](const std::string& path, uint64_t& h, uint64_t& nbytes) -> bool {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        h = 14695981039346656037ull;
        nbytes = 0;
        uint8_t buf[65536];
        size_t r = 0;
        while ((r = fread(buf, 1, sizeof(buf), f)) > 0) {
            nbytes += r;
            for (size_t i = 0; i < r; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
        }
        fclose(f);
        return true;
    };
    std::vector<int> cached;  // tokens whose effect is in the engine state
    std::vector<MetalImgSig> live_imgs;  // complete images encoded inside `cached`
    int live_prompt_len = 0;
    std::vector<MetalCkpt> cks;
    uint64_t ck_clock = 0;
    const size_t conv_cache_bytes = conv_on ? size_t(conv_cache_mib) * 1048576ull : 0ull;
    std::vector<std::unique_ptr<MetalParkedConv>> parked;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0;
    auto imgs_for_prefix = [&](const std::vector<int>& toks, size_t pos_len, const std::vector<MetalImgSig>& src_imgs,
                               std::vector<MetalImgSig>& out_imgs) -> bool {
        out_imgs.clear();
        int n_img_tok = 0;
        for (size_t i = 0; i < pos_len; ++i) if (toks[i] == 10) ++n_img_tok;
        if (n_img_tok == 0) return true;
        int acc = 0;
        for (const auto& im : src_imgs) {
            if (acc >= n_img_tok) break;
            if (acc + im.n_tokens > n_img_tok) return false;  // boundary lands inside an image
            out_imgs.push_back(im);
            acc += im.n_tokens;
        }
        return acc == n_img_tok;
    };
    // #12886: stratified multi-scale checkpoint eviction so 177K+ prompts retain checkpoints across [4K..end]
    // instead of sliding-tail LRU dropping everything below 114K. Protects pinned checkpoints, the 4 most-recently
    // used checkpoints, and the earliest anchor, evicting the unpinned interior checkpoint with smallest neighbor gap.
    auto evict_one_ckpt = [&]() {
        if (cks.empty()) return;
        const size_t nc = cks.size();
        std::vector<size_t> by_pos(nc);
        for (size_t i = 0; i < nc; ++i) by_pos[i] = i;
        std::sort(by_pos.begin(), by_pos.end(), [&](size_t a, size_t b) {
            return cks[a].toks.size() < cks[b].toks.size();
        });
        std::vector<size_t> by_used = by_pos;
        std::sort(by_used.begin(), by_used.end(), [&](size_t a, size_t b) {
            return cks[a].used > cks[b].used;
        });
        std::vector<bool> keep(nc, false);
        for (size_t i = 0; i < nc; ++i) if (cks[i].pinned) keep[i] = true;
        const size_t keep_recent = std::min<size_t>(4u, nc);
        for (size_t r = 0; r < keep_recent; ++r) keep[by_used[r]] = true;
        if (nc >= 4u) keep[by_pos.front()] = true;  // keep earliest anchor for early edits/subagent branching
        size_t victim = nc;
        size_t best_gap = ~size_t(0);
        for (size_t k = 0; k < nc; ++k) {
            const size_t idx = by_pos[k];
            if (keep[idx]) continue;
            size_t gap = ~size_t(0);
            if (k > 0 && k + 1 < nc) {
                gap = cks[by_pos[k + 1]].toks.size() - cks[by_pos[k - 1]].toks.size();
            } else if (k + 1 < nc) {
                gap = cks[by_pos[k + 1]].toks.size();
            } else if (k > 0) {
                gap = cks[idx].toks.size() - cks[by_pos[k - 1]].toks.size();
            }
            if (victim == nc || gap < best_gap || (gap == best_gap && cks[idx].used < cks[victim].used)) {
                victim = idx;
                best_gap = gap;
            }
        }
        if (victim == nc) {
            for (size_t i = 0; i < nc; ++i) {
                if (cks[i].pinned) continue;
                if (victim == nc || cks[i].used < cks[victim].used) victim = i;
            }
            if (victim == nc) {
                victim = 0;
                for (size_t i = 1; i < nc; ++i) if (cks[i].used < cks[victim].used) victim = i;
            }
        }
        cks.erase(cks.begin() + long(victim));
    };
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (metal_lcp(cks[i].toks, cached, cks[i].toks.size()) < cks[i].toks.size() ||
                !metal_imgs_match_live(cks[i].imgs, live_imgs))
                cks.erase(cks.begin() + long(i));
            else ++i;
        }
    };
    auto add_ckpt = [&](size_t pos_len, bool save_mtp, bool pin_ckpt = false) {
        if (!prefix_cache || max_ckpts <= 0 || pos_len < 16 || cached.size() < pos_len) return;
        std::vector<MetalImgSig> c_imgs;
        if (!imgs_for_prefix(cached, pos_len, live_imgs, c_imgs)) return;
        for (auto& c : cks) {
            if (c.toks.size() == pos_len && metal_lcp(c.toks, cached, pos_len) == pos_len &&
                metal_imgs_equal(c.imgs, c_imgs)) {
                if (save_mtp && !c.has_mtp) metal_ckpt_save(eng, c, ss_, true);
                if (pin_ckpt) c.pinned = true;
                c.used = ++ck_clock;
                return;
            }
        }
        while (int(cks.size()) >= max_ckpts) evict_one_ckpt();
        MetalCkpt c;
        c.toks.assign(cached.begin(), cached.begin() + long(pos_len));
        c.imgs = std::move(c_imgs);
        c.pinned = pin_ckpt;
        metal_ckpt_save(eng, c, ss_, save_mtp);
        c.used = ++ck_clock;
        cks.push_back(std::move(c));
    };
    auto park_live = [&](const MetalParkedConv* protect = nullptr) {
        if (!conv_on || int(cached.size()) < conv_min_tokens) return;
        const size_t len = cached.size();
        for (auto& pp : parked) {
            if (pp->toks.size() == len && metal_lcp(pp->toks, cached, len) == len &&
                metal_imgs_equal(pp->imgs, live_imgs)) {
                pp->used = ++park_clock;
                return;
            }
        }
        for (size_t i = 0; i < parked.size();) {
            const bool imgs_ok = metal_imgs_match_live(parked[i]->imgs, live_imgs);
            const bool strict_full = imgs_ok && parked[i]->toks.size() < len &&
                                     metal_lcp(parked[i]->toks, cached, parked[i]->toks.size()) == parked[i]->toks.size();
            const size_t plen = (parked[i]->prompt_len > 0) ? size_t(parked[i]->prompt_len) : 0;
            const bool strict_prompt = imgs_ok && plen > 0 && plen < len && plen <= parked[i]->toks.size() &&
                                       metal_lcp(parked[i]->toks, cached, plen) == plen;
            if (parked[i].get() != protect && (strict_full || strict_prompt)) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + long(i));
            } else {
                ++i;
            }
        }
        size_t need = len * metal_kv_bytes_per_tok(eng) + size_t([eng.CONVALL length]) + size_t([eng.RECALL length]) + len * sizeof(int);
        if (eng.mtp_ok && ss_.valid && ss_.next == len && eng.MTP_KC != nil && eng.MTP_VC != nil && eng.MTP_KS != nil && eng.MTP_VS != nil) {
            need += size_t([eng.MTP_KC length]) + size_t([eng.MTP_VC length]) + size_t([eng.MTP_KS length]) + size_t([eng.MTP_VS length]) +
                    std::min(size_t([eng.HROWS length]), size_t(ss_.Tc) * 3072u * 4u) + std::min(size_t([eng.IDSM length]), size_t(ss_.Tc) * 4u);
        }
        for (const auto& c : cks) {
            if (c.toks.size() <= len && metal_lcp(c.toks, cached, c.toks.size()) == c.toks.size() &&
                metal_imgs_match_live(c.imgs, live_imgs)) need += c.total_bytes();
        }
        if (need > conv_cache_bytes) return;
        while (int(parked.size()) >= conv_cache_slots || parked_bytes + need > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + long(victim));
            ++park_evictions;
        }
        const double tp0 = now_s();
        std::unique_ptr<MetalParkedConv> p(new MetalParkedConv());
        const size_t pb = metal_park_save(eng, *p, cached, live_imgs, cks, ss_);
        p->prompt_len = (live_prompt_len > 0 && size_t(live_prompt_len) <= len) ? live_prompt_len : int(len);
        p->used = ++park_clock;
        const size_t n_ck = p->ckpts.size();
        parked_bytes += pb;
        parked.push_back(std::move(p));
        fprintf(stderr, "[metal] conv-cache: parked %zu tokens (%zu ckpts, %.1f MiB) in %.1f ms; slots=%zu/%d used=%.1f/%d MiB evictions=%llu\n",
                len, n_ck, pb / 1048576.0, (now_s() - tp0) * 1000.0, parked.size(), conv_cache_slots,
                parked_bytes / 1048576.0, conv_cache_mib, (unsigned long long)park_evictions);
    };
    std::string line;
    while (lq.pop(line, true)) {
        @autoreleasepool {
        if (line == "QUIT" || line == "EXIT") break;
        if (line == "STOP" || line.empty()) continue;
        if (line.rfind("GEN", 0) != 0) { printf("ERR unknown command\n"); fflush(stdout); continue; }
        std::istringstream ss(line);
        std::string tok;
        ss >> tok;  // GEN / GENI
        int max_new = 0;
        ss >> max_new;
        SamplerCfg sc;
        int hold_n = -1, hold_id = -1;
        long long req_pin = 0;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string idstr;
        auto parse_hold = [](const std::string& val, int& out_n, int& out_id) -> bool {
            const size_t colon = val.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= val.size()) return false;
            auto parse_nn = [](const std::string& str, int& out) -> bool {
                if (str.empty()) return false;
                long long acc = 0;
                for (char c : str) {
                    if (c < '0' || c > '9') return false;
                    acc = acc * 10 + (c - '0');
                    if (acc > 2147483647LL) return false;
                }
                out = int(acc);
                return true;
            };
            int hn = -1, hid = -1;
            if (!parse_nn(val.substr(0, colon), hn) || !parse_nn(val.substr(colon + 1), hid)) return false;
            if (hn <= 0 || hid < 0) return false;
            out_n = hn;
            out_id = hid;
            return true;
        };
        while (ss >> tok) {
            auto eq = tok.find('=');
            if (eq == std::string::npos) { idstr = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") sc.temperature = atof(v.c_str());
            else if (k == "top_p") sc.top_p = atof(v.c_str());
            else if (k == "min_p") sc.min_p = atof(v.c_str());
            else if (k == "top_k") sc.top_k = atoi(v.c_str());
            else if (k == "seed" && !v.empty()) {
                char* endp = nullptr;
                const unsigned long long uv = strtoull(v.c_str(), &endp, 10);
                if (endp != v.c_str() && *endp == '\0') { sc.seed = uint64_t(uv); sc.has_seed = true; }
            }
            else if (k == "prefill") prefill_only = atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(pct_decode(v));
            else if (k == "hold") parse_hold(v, hold_n, hold_id);
            else if (k == "pin") req_pin = atoll(v.c_str());
        }
        std::vector<int> ids;
        {
            const char* p = idstr.c_str();
            char* e = nullptr;
            while (*p) {
                long v = strtol(p, &e, 10);
                if (e == p) break;
                ids.push_back(int(v));
                p = (*e == ',') ? e + 1 : e;
                if (e == p && *p != 0 && *p != ',') break;
            }
        }
        const uint32_t n = uint32_t(ids.size());
        if (n == 0) { printf("ERR empty prompt\n"); fflush(stdout); continue; }
        if (n + 1 >= ctx) { printf("ERR prompt of %u tokens does not fit the %u-token context\n", n, ctx); fflush(stdout); continue; }
        max_new = std::min<int>(max_new, int(ctx) - int(n) - 1);
        // Hash image files upfront so prefix & conversation-cache matching works seamlessly for multimodal histories (#12886).
        const bool has_img = !image_paths.empty();
        std::vector<uint64_t> req_img_h, req_img_b;
        if (has_img) {
            if (!eng.vis_ok) {
                printf("ERR images_not_enabled (start with --vision PACK)\n");
                fflush(stdout);
                continue;
            }
            req_img_h.assign(image_paths.size(), 0);
            req_img_b.assign(image_paths.size(), 0);
            for (size_t k = 0; k < image_paths.size(); ++k) {
                if (!hash_file(image_paths[k], req_img_h[k], req_img_b[k])) {
                    req_img_h[k] = 0;
                    req_img_b[k] = 0;
                }
            }
        }
        // Prefix reuse (#11148, #12886): pick the longest matching state among live KV, in-session GDP checkpoints,
        // and host-RAM parked conversations (including multimodal image histories, leaving >= 1 token for logits).
        uint32_t reused = 0;
        size_t live_match = 0;
        if (prefix_cache && !cached.empty() && cached.size() < ids.size()) {
            if (metal_lcp(cached, ids, cached.size()) == cached.size() &&
                metal_imgs_prefix_match(live_imgs, req_img_h, req_img_b)) {
                live_match = cached.size();
            }
        }
        MetalCkpt* best_ck = nullptr;
        MetalParkedConv* best_parked = nullptr;
        const MetalCkpt* best_parked_ck = nullptr;
        size_t best_parked_len = 0;
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (metal_lcp(c.toks, ids, pc) < pc) continue;
                if (!metal_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best_ck || pc > best_ck->toks.size()) best_ck = &c;
            }
            if (conv_on) {
                for (auto& pp : parked) {
                    if (pp->toks.size() < ids.size() && pp->toks.size() > best_parked_len &&
                        metal_lcp(pp->toks, ids, pp->toks.size()) == pp->toks.size() &&
                        metal_imgs_prefix_match(pp->imgs, req_img_h, req_img_b)) {
                        best_parked = pp.get();
                        best_parked_ck = nullptr;
                        best_parked_len = pp->toks.size();
                    }
                    for (const auto& c : pp->ckpts) {
                        const size_t pc = c.toks.size();
                        if (pc >= ids.size() || pc < best_parked_len) continue;
                        if (metal_lcp(c.toks, ids, pc) < pc) continue;
                        if (!metal_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                        // #11800: on an equal-length match for the same parked conversation, prefer an aligned end checkpoint carrying valid MTP state
                        const bool eq_upgrade = (pc == best_parked_len && best_parked == pp.get() &&
                                                 best_parked_ck == nullptr && c.has_mtp && c.ss.valid && c.ss.next == pc);
                        if (pc > best_parked_len || eq_upgrade) {
                            best_parked = pp.get();
                            best_parked_ck = &c;
                            best_parked_len = pc;
                        }
                    }
                }
            }
        }
        const size_t ck_len = best_ck ? best_ck->toks.size() : 0;
        enum class ReuseKind { Cold, Live, ActiveCkpt, Parked };
        ReuseKind rkind = ReuseKind::Cold;
        size_t planned_reused = 0;
        const std::vector<MetalImgSig>* matched_imgs_ptr = nullptr;
        if (live_match > 0 && live_match >= ck_len && live_match >= best_parked_len) {
            rkind = ReuseKind::Live;
            planned_reused = live_match;
            matched_imgs_ptr = &live_imgs;
        } else if (best_ck && ck_len >= best_parked_len) {
            rkind = ReuseKind::ActiveCkpt;
            planned_reused = ck_len;
            matched_imgs_ptr = &best_ck->imgs;
        } else if (best_parked && best_parked_len > 0) {
            rkind = ReuseKind::Parked;
            planned_reused = best_parked_len;
            matched_imgs_ptr = best_parked_ck ? &best_parked_ck->imgs : &best_parked->imgs;
        }
        // #11505 / #12886: encode ONLY trailing images not already inside the matched prefix before touching engine state.
        std::vector<uint16_t> all_img_bf16;
        std::vector<int> img_slot_of_pos;
        std::vector<MetalImgSig> new_live_imgs;
        bool has_new_img_tokens = false;
        eng.img_patch_n = 0;
        if (has_img) {
            const size_t img_skip = matched_imgs_ptr ? matched_imgs_ptr->size() : 0;
            if (matched_imgs_ptr) new_live_imgs = *matched_imgs_ptr;
            bool img_cancelled = false, img_failed = false;
            std::string img_err;
            auto cancel_cb = [&]() -> bool {
                if (lq.take_stop()) { img_cancelled = true; return true; }
                return img_cancelled;
            };
            int total_new_img_toks = 0;
            for (size_t k = img_skip; k < image_paths.size(); ++k) {
                if (cancel_cb()) break;
                const std::string& ipath = image_paths[k];
                const uint64_t fh = req_img_h[k], fb = req_img_b[k];
                const bool have_h = (fb > 0);
                bool hit = false;
                if (have_h) {
                    for (auto& ce : img_cache) {
                        if (ce.hash == fh && ce.bytes == fb) {
                            ce.used = ++img_cache_clock;
                            all_img_bf16.insert(all_img_bf16.end(), ce.emb.begin(), ce.emb.end());
                            total_new_img_toks += ce.n_tokens;
                            new_live_imgs.push_back(MetalImgSig{fh, fb, ce.n_tokens});
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) continue;
                std::vector<float> chw;
                int ih = 0, iw = 0;
                if (!ncx_load_image_rgb(ipath, 0, 0, chw, &ih, &iw, 1540)) {
                    img_failed = true; img_err = "cannot_decode_image"; break;
                }
                std::vector<uint16_t> out_bf16;
                double ms[4] = {};
                if (!eng.encode_vision_image(chw.data(), ih, iw, out_bf16, ms, img_err, cancel_cb)) {
                    if (!img_cancelled) img_failed = true;
                    break;
                }
                const int n_tok = int(out_bf16.size() / 3072u);
                total_new_img_toks += n_tok;
                new_live_imgs.push_back(MetalImgSig{fh, fb, n_tok});
                all_img_bf16.insert(all_img_bf16.end(), out_bf16.begin(), out_bf16.end());
                if (have_h && !out_bf16.empty()) {
                    const size_t eb = out_bf16.size() * sizeof(uint16_t);
                    while ((img_cache.size() >= 16u || img_cache_bytes + eb > (128ull << 20)) && !img_cache.empty()) {
                        size_t vic = 0;
                        for (size_t i = 1; i < img_cache.size(); ++i)
                            if (img_cache[i].used < img_cache[vic].used) vic = i;
                        img_cache_bytes -= img_cache[vic].emb.size() * sizeof(uint16_t);
                        img_cache.erase(img_cache.begin() + long(vic));
                    }
                    if (eb <= (128ull << 20)) {
                        MetalImgEmbEntry ce;
                        ce.hash = fh; ce.bytes = fb; ce.used = ++img_cache_clock;
                        ce.n_tokens = n_tok; ce.emb = std::move(out_bf16);
                        img_cache_bytes += eb;
                        img_cache.push_back(std::move(ce));
                    }
                }
            }
            if (img_cancelled) {
                printf("DONE 0 %u 0.0 0.0 stopped 0 0 0\n", n);
                fflush(stdout);
                continue;
            }
            if (img_failed) {
                printf("ERR image_failed: %s\n", img_err.empty() ? "encode_error" : img_err.c_str());
                fflush(stdout);
                continue;
            }
            img_slot_of_pos.assign(n, -1);
            int cur_img_tok = 0;
            for (uint32_t i = uint32_t(planned_reused); i < n; ++i) {
                if (ids[i] == 10) img_slot_of_pos[i] = cur_img_tok++;
            }
            if (cur_img_tok != total_new_img_toks) {
                printf("ERR image_token_mismatch (prompt=%d encoded=%d)\n", cur_img_tok, total_new_img_toks);
                fflush(stdout);
                continue;
            }
            has_new_img_tokens = (total_new_img_toks > 0);
        }
        const bool greedy = sc.temperature <= 0.0;
        static const bool prefix_debug = getenv("NC_PREFIX_DEBUG") != nullptr && atoi(getenv("NC_PREFIX_DEBUG")) != 0;
        if (prefix_debug) {
            const size_t live_lcp = metal_lcp(cached, ids, ids.size());
            size_t parked_lcp = 0;
            if (conv_on) {
                for (const auto& pp : parked) parked_lcp = std::max(parked_lcp, metal_lcp(pp->toks, ids, ids.size()));
            }
            const char* sel = "cold";
            size_t sel_len = planned_reused;
            const char* has_mtp_str = "n/a";
            if (rkind == ReuseKind::Live) {
                sel = "live";
                has_mtp_str = (ss_.valid && ss_.next == live_match) ? "1" : "0";
            } else if (rkind == ReuseKind::ActiveCkpt) {
                sel = "active-ckpt";
                has_mtp_str = best_ck->has_mtp ? "1" : "0";
            } else if (rkind == ReuseKind::Parked) {
                sel = best_parked_ck ? "parked-ckpt" : "parked";
                has_mtp_str = best_parked_ck ? (best_parked_ck->has_mtp ? "1" : "0") : (best_parked->live_has_mtp ? "1" : "0");
            }
            fprintf(stderr, "[metal] prefix-debug: prefix_cache=%d conv_on=%d ids=%zu cached=%zu live_lcp=%zu parked_lcp=%zu active_ckpt=%zu best_parked=%zu imgs=%zu/%zu pin=%lld selected=%s reused=%zu ckpt_has_mtp=%s\n",
                    prefix_cache ? 1 : 0, conv_on ? 1 : 0, ids.size(), cached.size(), live_lcp, parked_lcp, ck_len, best_parked_len,
                    image_paths.size(), live_imgs.size(), req_pin, sel, sel_len, has_mtp_str);
        }
        if (rkind == ReuseKind::Live) {
            reused = uint32_t(live_match);
        } else if (rkind == ReuseKind::ActiveCkpt) {
            if (conv_on && cached.size() > ck_len && int(cached.size() - metal_lcp(cached, ids, cached.size())) >= conv_min_tokens)
                park_live();
            metal_ckpt_restore(eng, *best_ck, ss_);
            reused = uint32_t(ck_len);
            best_ck->used = ++ck_clock;
            cached.resize(reused);
            live_imgs = best_ck->imgs;
            prune();
        } else if (rkind == ReuseKind::Parked) {
            best_parked->used = ++park_clock;
            park_live(best_parked);
            const double tr0 = now_s();
            const size_t cp_bytes = metal_park_restore(eng, *best_parked, best_parked_ck, ss_);
            reused = uint32_t(best_parked_len);
            cached.assign(best_parked->toks.begin(), best_parked->toks.begin() + long(reused));
            live_imgs = best_parked_ck ? best_parked_ck->imgs : best_parked->imgs;
            cks.clear();
            for (const auto& c : best_parked->ckpts) {
                if (c.toks.size() <= reused && metal_lcp(c.toks, cached, c.toks.size()) == c.toks.size() &&
                    metal_imgs_match_live(c.imgs, live_imgs)) {
                    MetalCkpt copy = c;
                    copy.used = ++ck_clock;
                    cks.push_back(std::move(copy));
                }
            }
            while (int(cks.size()) > max_ckpts) evict_one_ckpt();
            fprintf(stderr, "[metal] conv-cache: restored %u tokens (%.1f MiB) in %.1f ms\n",
                    reused, cp_bytes / 1048576.0, (now_s() - tr0) * 1000.0);
        } else {
            park_live();
            // #12886: size KV directly for the incoming prompt `n` instead of shrinking to 16,384 and immediately
            // growing 4x back to 196,608 on every cold request.
            eng.reset_for(n);
            cached.clear();
            live_imgs.clear();
            cks.clear();
            live_prompt_len = 0;
            ss_.valid = false;
        }
        if (has_img) live_imgs = std::move(new_live_imgs);
        // #12886: pre-size KV capacity ONCE for the full known prompt length `n` (single blit if growing, zero
        // repeated doubling copies during the 4K prefill loop).
        if (!eng.ensure_kv_capacity(n, reused)) {
            printf("ERR kv_oom\n");
            fflush(stdout);
            continue;
        }
        // Speculative drafting: enabled for both greedy (T=0) and sampled (T>0, Target Direct Sample Match) when
        // context has verify-window headroom. If reused > 0 and MTP state was invalidated (e.g., prior turn ended
        // during backoff cooldown or at final plain token, #11800), recover the MTP sliding ring over the new
        // prompt suffix [reused, n) during prefill instead of permanently disabling drafting.
        const uint32_t req_k = greedy ? k_greedy : k_sampled;
        const char* skip_reason = nullptr;
        if (!spec_on) skip_reason = "no_drafter";
        else if (spec_force_off) skip_reason = "NC_SPEC_OFF";
        else if (!greedy && !spec_sampled_on) skip_reason = "NC_SPEC_SAMPLED=0";
        else if (prefill_only) skip_reason = "prefill_only";
        else if (max_new <= 0) skip_reason = "max_new<=0";
        else if (uint64_t(n) + uint64_t(max_new) + 4u + 2u >= uint64_t(ctx)) skip_reason = "ctx_tight";
        const bool mtp_recover = (skip_reason == nullptr && reused > 0 && !(ss_.valid && ss_.next == reused));
        const bool use_spec = (skip_reason == nullptr);
        if (spec_on && !use_spec && !prefill_only && max_new > 0) {
            fprintf(stderr, "[serve spec] skipped drafting (T=%.2f, reused=%u): %s\n", sc.temperature, reused, skip_reason);
        }
        if (!use_spec) ss_.valid = false;
        if (reused > 0) { printf("RESUME %u\n", reused); fflush(stdout); }
        eng.tok_slot = 0;
        const double t0 = now_s();
        uint32_t pos = reused;
        bool stopped = false;
        const uint32_t saved_fuse = eng.fuse_max_t;
        const uint32_t first_cell = (use_spec && (reused == 0 || mtp_recover))
            ? ((n - reused > 1u + eng.mtp_W) ? (n - 1u - eng.mtp_W) : reused)
            : 0u;
        if (use_spec && (reused == 0 || mtp_recover)) {
            eng.mtp_reset_ring(first_cell);
            if (mtp_recover && (prefix_debug || getenv("NC_SERVE_STATS"))) {
                fprintf(stderr, "[serve spec] recovering MTP ring over %u new prompt tokens (reused=%u, ring_lo=%u)\n",
                        n - reused, reused, first_cell);
            }
        }
        if (use_spec) ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
        if (use_spec && reused > 0 && !mtp_recover && ss_.Tc > 0) {
            // the pairs left pending by the previous request: the last one's next token is the first token of this prompt
            ((int*)[eng.IDSM contents])[ss_.Tc - 1] = ids[reused];
            eng.run_cb([&]() { eng.encode_mtp(ss_.Tc, ss_.Lm, eng.HROWS, 0, true); });
        }
        live_prompt_len = int(n);
        const uint32_t pin_pos = (prefix_cache && req_pin >= 16 && req_pin < (long long)n) ? uint32_t(req_pin) : 0u;
        if (pin_pos > 0u && pin_pos <= reused) {
            for (auto& c : cks) {
                if (c.toks.size() == pin_pos) c.pinned = true;
            }
        }
        uint32_t pre_tail = 0;
        if (prefix_cache && n >= 18) {
            uint32_t pt = n;
            if (pt > 0 && ids[size_t(pt - 1)] == 35) --pt;
            if (pt > 0 && ids[size_t(pt - 1)] == 34) --pt;
            if (pt < n && pt > reused && pt >= 16) pre_tail = pt;
        }
        while (pos < n) {
            uint32_t T = std::min<uint32_t>(n - pos, eng.TMAX);
            if (pin_pos > pos && pos + T > pin_pos) T = pin_pos - pos;
            if (pre_tail > pos && pos + T > pre_tail) T = pre_tail - pos;
            if (prefix_cache) {
                const uint32_t to4k = 4096u - (pos % 4096u);
                if (to4k < T) T = to4k;
            }
            memcpy([eng.IDS contents], ids.data() + pos, T * 4);
            if (has_new_img_tokens) {
                std::vector<float> patch_embs;
                std::vector<uint32_t> patch_rows;
                for (uint32_t r = 0; r < T; ++r) {
                    const int slot = img_slot_of_pos[pos + r];
                    if (slot >= 0) {
                        patch_rows.push_back(r);
                        const uint16_t* src = all_img_bf16.data() + size_t(slot) * 3072u;
                        const size_t base = patch_embs.size();
                        patch_embs.resize(base + 3072u);
                        for (size_t e = 0; e < 3072u; ++e) patch_embs[base + e] = ncxv::bf16_to_f(src[e]);
                    }
                }
                eng.set_img_patches(patch_embs, patch_rows);
            } else {
                eng.img_patch_n = 0;
            }
            const bool last = (pos + T == n);
            const bool is_pin = (pin_pos > 0u && pos + T == pin_pos);
            const bool ckpt_here = prefix_cache && !last && (((pos + T) % 4096u == 0u) || is_pin || (pre_tail > 0u && pos + T == pre_tail));
            const bool ckpt_mtp_ok = use_spec && ckpt_here && (pos + T - 1u >= first_cell);
            const bool split_pair = last || ckpt_mtp_ok;
            const uint32_t chunk_end = split_pair ? (pos + T - 1u) : (pos + T);
            eng.save_h = use_spec && ((chunk_end > first_cell) || split_pair);
            eng.run(T, pos, last ? T - 1 : 0, last ? 1 : 0, last && greedy);
            if (use_spec) {
                if (chunk_end > first_cell) {
                    const uint32_t run_beg = std::max(pos, first_cell);
                    const uint32_t Tm = chunk_end - run_beg;
                    if (Tm > 0u) {
                        memcpy([eng.IDSM contents], ids.data() + run_beg + 1u, Tm * 4u);
                        const size_t h_off = size_t(run_beg - pos) * 3072u * 4u;
                        eng.run_cb([&]() { eng.encode_mtp(Tm, run_beg, eng.HFINP, h_off, true); });
                    }
                }
                if (split_pair) {
                    eng.run_cb([&]() { eng.copy_rows(eng.HFINP, size_t(T - 1) * 3072 * 4, eng.HROWS, 0, 3072 / 4); });
                }
            }
            pos += T;
            if (ckpt_here) {
                cached.assign(ids.begin(), ids.begin() + long(pos));
                if (ckpt_mtp_ok) {
                    ss_.valid = true;
                    ss_.Lm = pos - 1u;
                    ss_.Tc = 1u;
                    ss_.next = pos;
                    add_ckpt(pos, true, is_pin);
                    // Feed the held boundary pair (ids[pos], HROWS[0]) so prefill continues with complete MTP cache
                    ((int*)[eng.IDSM contents])[0] = ids[pos];
                    eng.run_cb([&]() { eng.encode_mtp(1u, pos - 1u, eng.HROWS, 0, true); });
                } else {
                    add_ckpt(pos, false, is_pin);
                }
            }
            const double el = now_s() - t0;
            printf("PP %u %u %.1f %.1f\n", pos - reused, n - reused, el * 1e3, (pos - reused) / std::max(el, 1e-9));
            fflush(stdout);
            if (!last && lq.take_stop()) { stopped = true; break; }
        }
        eng.img_patch_n = 0;
        if (use_spec) {
            eng.save_h = false;
            eng.fuse_max_t = saved_fuse;
            if (stopped) { ss_.valid = true; ss_.Lm = pos; ss_.Tc = 0; ss_.next = pos; }  // whole chunks only: every pair is in
            else { ss_.valid = true; ss_.Lm = n - 1; ss_.Tc = 1; ss_.next = n; }          // last pair waits for its next token
        }
        const double prompt_ms = (now_s() - t0) * 1e3;
        cached.assign(ids.begin(), ids.begin() + long(pos));
        if (!stopped) add_ckpt(cached.size(), use_spec && ss_.valid);  // end of prompt checkpoint (#11148)
        std::string finish = "length";
        int made = 0, mtp_acc = 0, mtp_drafted = 0;
        double decode_ms = 0.0;
        auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
        if (stopped) {
            finish = "stopped";
        } else if (prefill_only || max_new <= 0) {
            finish = prefill_only ? "stop" : "length";
        } else {
            const double td0 = now_s();
            Rng rng(sc.has_seed ? sc.seed : nc_metal_random_seed());
            int acc_total = 0, drafted = 0, rounds = 0, look_rounds = 0, backoffs_req = 0, recoveries_req = 0;
            auto emit = [&](int t) -> bool {
                printf("T %d\n", t);
                fflush(stdout);
                ++made;
                strata::core::slot_hold_emitted(hold, t);
                if (t == eos_id) { finish = "stop"; return true; }
                if (made >= max_new) { finish = "length"; return true; }
                if (strata::core::slot_hold_reached(hold, made, max_new)) { finish = "hold"; return true; }
                if (lq.take_stop()) { finish = "stopped"; return true; }
                return false;
            };
            // Plain decode chunk (max_steps <= 0 means run to completion):
            // - greedy: 2-in-flight GPU-chained pipeline
            // - sampled: fast exact threshold pre-filter CPU FP64 sampler (skipping unused argmax kernels)
            // When refill_n > 0 and chunk completes without finishing the request, saves last refill_n hidden rows
            // into HFINP[0..refill_n-1] and returns the next unprocessed token in `next_tok_out` + `hist` updated.
            auto run_plain_chunk = [&](int first, uint32_t& p, int max_steps, int refill_n,
                                       std::vector<int>* hist_p, MetalSuffixDrafter* look_p,
                                       int& next_tok_out, std::vector<int>& refill_nexts) -> bool {
                refill_nexts.clear();
                next_tok_out = first;
                if (greedy) {
                    const int made0 = made;
                    const int lim = (max_steps > 0) ? max_steps : 1000000000;
                    const int rbeg = (refill_n > 0 && max_steps > 0) ? std::max(0, max_steps - refill_n) : 1000000000;
                    std::vector<int> E{first};
                    ((int*)[eng.IDS contents])[0] = first;
                    id<MTLCommandBuffer> prev = nil;
                    int prev_slot = 0, g = 0; double gpu_s = 0.0; const double tw0 = now_s();
                    bool fin = false;
                    for (;;) {
                        const int cap_steps = std::min(int(strata::core::slot_cap(max_new, hold)) - made0, lim);
                        const bool can_submit = (g < cap_steps) && (!hold.on || !prev || g + 1 < cap_steps);
                        id<MTLCommandBuffer> cb = nil;
                        int slot = 0;
                        if (can_submit) {
                            const int step_idx = g;
                            eng.save_h_slot = (step_idx >= rbeg) ? (step_idx - rbeg) : -1;
                            ++g; slot = g & 7; cb = eng.submit_decode(p, slot); ++p;
                            eng.save_h_slot = -1;
                        }
                        if (prev) {
                            [prev waitUntilCompleted];
                            gpu_s += [prev GPUEndTime] - [prev GPUStartTime];
                            if ([prev error]) { fprintf(stderr, "command buffer error (serve pipeline)\n"); exit(5); }
                            const int t = ((const int*)[eng.OUTTOK contents])[prev_slot];
                            E.push_back(t);
                            if (hist_p) { hist_p->push_back(t); if (look_p) look_p->note_committed(*hist_p, t); }
                            fin = emit(t);
                        }
                        prev = cb;
                        prev_slot = slot;
                        if (fin) {
                            if (cb) { [cb waitUntilCompleted]; if ([cb error]) { fprintf(stderr, "command buffer error (serve pipeline)\n"); exit(5); } }
                            break;
                        }
                        if (!cb) {
                            const int new_cap = std::min(int(strata::core::slot_cap(max_new, hold)) - made0, lim);
                            if (g < new_cap) continue;
                            break;
                        }
                    }
                    if (getenv("NC_SERVE_STATS")) fprintf(stderr, "[serve plain] %d steps wall %.2f ms/step gpu %.2f ms/step\n", g, (now_s() - tw0) * 1e3 / std::max(g, 1), gpu_s * 1e3 / std::max(g - 1, 1));
                    for (int i = 0; i < g; ++i) cached.push_back(E[size_t(i)]);
                    eng.tok_slot = 0;
                    if (!fin && g > rbeg && int(E.size()) > g) {
                        for (int s = rbeg; s < g; ++s) refill_nexts.push_back(E[size_t(s + 1)]);
                        next_tok_out = E[size_t(g)];
                    }
                    return fin;
                } else {
                    const int lim = (max_steps > 0) ? max_steps : 1000000000;
                    const int rbeg = (refill_n > 0 && max_steps > 0) ? std::max(0, max_steps - refill_n) : 1000000000;
                    int tokn = first;
                    bool fin = false;
                    const double tw0 = now_s();
                    int g = 0;
                    for (; g < lim; ++g) {
                        ((int*)[eng.IDS contents])[0] = tokn;
                        eng.save_h_slot = (g >= rbeg) ? (g - rbeg) : -1;
                        eng.run(1, p, 0, 1, false);
                        eng.save_h_slot = -1;
                        cached.push_back(tokn);
                        ++p;
                        tokn = sample_token((const float*)[eng.LOGITS contents], sc, rng);
                        if (hist_p) { hist_p->push_back(tokn); if (look_p) look_p->note_committed(*hist_p, tokn); }
                        if (g >= rbeg) refill_nexts.push_back(tokn);
                        fin = emit(tokn);
                        if (fin) break;
                    }
                    if (getenv("NC_SERVE_STATS") && g > 0) fprintf(stderr, "[serve plain sampled] %d steps wall %.2f ms/step\n", g, (now_s() - tw0) * 1e3 / g);
                    next_tok_out = tokn;
                    return fin;
                }
            };

            int cur = greedy ? ((const int*)[eng.OUTTOK contents])[0]
                             : sample_token((const float*)[eng.LOGITS contents], sc, rng);
            if (!use_spec) {
                if (!emit(cur)) {
                    int dummy_next = 0;
                    std::vector<int> dummy_refill;
                    run_plain_chunk(cur, pos, 0, 0, nullptr, nullptr, dummy_next, dummy_refill);
                }
            } else {
                uint32_t cur_k = req_k;
                const double* be_tbl = greedy ? be_greedy : be_sampled;
                ModeSpecStats& mstat = greedy ? st_greedy : st_sampled;
                if (reused == 0 || mtp_recover) eng.mtp_begin_request(ids.data(), n);
                else eng.mtp_note_tokens(ids.data() + reused, n - reused);
                std::vector<int> hist = ids;
                MetalSuffixDrafter look;
                if (lookup_on) look.reset(ids, 3);
                uint32_t Lm = n - 1, ppos = n, Tc = 1;
                ((int*)[eng.IDSM contents])[0] = cur;
                eng.mtp_note_tokens(&cur, 1u);
                hist.push_back(cur);
                if (lookup_on) look.note_committed(hist, cur);
                bool fin = emit(cur);
                int win_r = 0, win_a = 0;
                int cooldown = retry_toks_base;
                const bool stats = getenv("NC_SERVE_STATS") != nullptr;
                double tr_sum = 0.0;
                auto restore_now = [&]() {
                    if (((const uint32_t*)[eng.MBUF contents])[0] == 0xFFFFFFFFu) return;
                    eng.run_cb([&]() { eng.encode_restore_state(); });
                    ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
                };
                bool mtp_live_valid = true;
                while (!fin) {
                    ((int*)[eng.IDS contents])[0] = cur;
                    const int64_t hold_rem = strata::core::slot_cap(max_new, hold) - made;
                    const uint32_t max_rem_k = uint32_t(std::max<int64_t>(0, hold_rem - 1));
                    if (max_rem_k == 0u) {
                        // Last token of budget: run 1-row step cleanly without drafting past max_new/hold
                        restore_now();
                        int next_t = 0; std::vector<int> dummy_rf;
                        fin = run_plain_chunk(cur, ppos, 1, 0, &hist, lookup_on ? &look : nullptr, next_t, dummy_rf);
                        mtp_live_valid = false;
                        break;
                    }
                    const double tr0 = now_s();
                    uint32_t ak = 0u;
                    bool used_lookup = false;
                    if (lookup_on) {
                        if (hist.size() >= 2) look.sync_gen(hist, hist.size() - 2);
                        int match_len = 0;
                        const int end_pos = look.find(hist, match_len);
                        if (end_pos >= 0 && match_len >= 5) {
                            const uint32_t k_lim = std::min<uint32_t>(3u, max_rem_k);
                            int* idsp = (int*)[eng.IDS contents];
                            uint32_t kl = 0u;
                            while (kl < k_lim && size_t(end_pos + 1 + int(kl)) < hist.size() - 1u) {
                                const int dt = hist[size_t(end_pos + 1 + int(kl))];
                                idsp[1u + kl] = dt;
                                ++kl;
                                if (dt == eos_id) break;
                            }
                            if (kl > 0u) {
                                eng.run_lookup_verify_round(Tc, Lm, ppos, kl, true, greedy);
                                ak = kl;
                                used_lookup = true;
                                ++look_rounds;
                                ++mstat.lookup_rounds;
                            }
                        }
                    }
                    if (!used_lookup) {
                        const uint32_t rk = std::max(1u, std::min(cur_k, max_rem_k));
                        ak = eng.run_spec_round(Tc, Lm, ppos, rk, eos_id, greedy);
                    }
                    tr_sum += now_s() - tr0;
                    const int* d = (const int*)[eng.IDS contents];
                    uint32_t m = 0;
                    int E[8];
                    if (greedy) {
                        const int* g = (const int*)[eng.OUTTOK contents];
                        while (m < ak && d[m + 1] == g[m] && d[m + 1] != eos_id) ++m;
                        for (uint32_t j = 0; j < m; ++j) E[j] = d[j + 1];
                        E[m] = g[m];
                    } else {
                        // Lossless Target Direct Sample Match: evaluate target sampler on each verified row in order,
                        // consuming 1 RNG draw per emitted token and stopping at first mismatch or EOS.
                        const float* lg_all = (const float*)[eng.LOGITS contents];
                        for (uint32_t r = 0; r <= ak; ++r) {
                            const int ts = sample_token(lg_all + size_t(r) * 262144u, sc, rng);
                            E[r] = ts;
                            if (r < ak && ts == d[r + 1] && ts != eos_id) {
                                ++m;
                            } else {
                                break;
                            }
                        }
                    }
                    ++rounds;
                    drafted += int(ak);
                    acc_total += int(m);
                    ++mstat.rounds;
                    mstat.drafted += uint64_t(ak);
                    mstat.accepted += uint64_t(m);
                    if (!used_lookup) {
                        win_r++;
                        win_a += int(m);
                    }
                    uint32_t e = 0;
                    while (e <= m) {
                        hist.push_back(E[e]);
                        if (lookup_on) look.note_committed(hist, E[e]);
                        fin = emit(E[e]);
                        ++e;
                        if (fin) break;
                    }
                    eng.mtp_note_tokens(E, e);
                    cached.push_back(cur);
                    for (uint32_t j = 0; j + 1 < e; ++j) cached.push_back(E[j]);
                    Lm = ppos;
                    Tc = e;
                    ppos += e;
                    cur = E[e - 1];
                    memcpy([eng.IDSM contents], E, e * 4);
                    ((uint32_t*)[eng.MBUF contents])[0] = (e - 1 < ak) ? (e - 1) : 0xFFFFFFFFu;

                    // Adaptive step-down (k=2 -> k=1) and recoverable backoff (cooldown plain tokens + MTP ring refill)
                    if (!fin && !used_lookup && win_r >= 20) {
                        const double win_tpr = 1.0 + double(win_a) / win_r;
                        const double be = be_tbl[std::min<uint32_t>(cur_k, 3u)];
                        if (win_tpr < be) {
                            if (cur_k >= 2u && !user_draft_k) {
                                cur_k = 1u;
                                win_r = win_a = 0;
                                if (stats) fprintf(stderr, "[serve spec] stepping down draft depth 2 -> 1 (win_tpr %.2f < be %.2f)\n", win_tpr, be);
                            } else {
                                ++backoffs_req;
                                ++mstat.backoffs;
                                restore_now();
                                constexpr int REFILL_N = 32;
                                int next_after = cur;
                                std::vector<int> refill_nexts;
                                if (stats) fprintf(stderr, "[serve spec] recoverable backoff %d for %d plain tokens (T=%.2f, k=%u, win_tpr %.2f < be %.2f)\n",
                                                   backoffs_req, cooldown, sc.temperature, cur_k, win_tpr, be);
                                fin = run_plain_chunk(cur, ppos, cooldown, REFILL_N, &hist, lookup_on ? &look : nullptr, next_after, refill_nexts);
                                if (fin) {
                                    mtp_live_valid = false;
                                    break;
                                }
                                // Refill drafter KV ring from the last REFILL_N plain steps' saved hidden rows (HFINP)
                                const uint32_t nr = uint32_t(refill_nexts.size());
                                if (nr >= 1u) {
                                    const uint32_t rpos0 = ppos - nr;
                                    eng.mtp_reset_ring(rpos0);
                                    if (nr >= 2u) {
                                        memcpy([eng.IDSM contents], refill_nexts.data(), size_t(nr - 1u) * 4u);
                                        eng.run_cb([&]() { eng.encode_mtp(nr - 1u, rpos0, eng.HFINP, 0, true); });
                                    }
                                    eng.run_cb([&]() { eng.copy_rows(eng.HFINP, size_t(nr - 1u) * 3072u * 4u, eng.HROWS, 0, 3072u / 4u); });
                                    cur = next_after;
                                    Lm = ppos - 1u;
                                    Tc = 1u;
                                    ((int*)[eng.IDSM contents])[0] = cur;
                                    ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
                                    eng.mtp_note_tokens(refill_nexts.data(), nr);
                                    win_r = win_a = 0;
                                    cooldown = std::min(512, cooldown * 2);
                                    ++recoveries_req;
                                    ++mstat.recoveries;
                                } else {
                                    mtp_live_valid = false;
                                    break;
                                }
                            }
                        } else {
                            win_r = win_a = 0;
                        }
                    }
                }
                restore_now();
                pos = ppos;
                if (mtp_live_valid) {
                    ss_.valid = true;
                    ss_.Lm = Lm;
                    ss_.Tc = Tc;
                    ss_.next = ppos;
                } else {
                    ss_.valid = false;
                }
                if (stats) fprintf(stderr, "[serve spec %s] rounds %d (lookup %d), accepted %d/%d (%.2f tok/round), %.2f ms/round, k=%u, backoffs %d, recoveries %d\n",
                                   greedy ? "greedy" : "sampled", rounds, look_rounds, acc_total, drafted,
                                   rounds ? 1.0 + double(acc_total) / rounds : 0.0, rounds ? tr_sum / rounds * 1e3 : 0.0,
                                   cur_k, backoffs_req, recoveries_req);
            }
            decode_ms = (now_s() - td0) * 1e3;
            mtp_acc = acc_total;
            mtp_drafted = drafted;
        }
        if (!stopped && made > 0 && finish != "hold" && finish != "stopped") {
            add_ckpt(cached.size(), use_spec && ss_.valid);
        }
        printf("DONE %d %u %.1f %.1f %s %d %d %u\n", made, n, prompt_ms, decode_ms, finish.c_str(), mtp_acc, mtp_drafted, reused);
        fflush(stdout);
        }
    }
    eng.stop_keepalive();
    return 0;
}

int main(int argc, char** argv) {
    std::string model, metallib, prompts, outf;
    int gen = 16;
    uint32_t ctx = 32768, arena_mib = 0;
    bool all_logits = false, kv_q8 = false;
    std::string trace_path, bench_name, vision_test_img; int max_blocks = 1000; uint32_t gemm_min = 16, bench_m = 512, fuse_max = 8, draft_k = 2, golden_chunk = 8; bool user_draft_k = false; std::string spec_pack, vision_pack, vision_mode = "auto"; bool no_mps = false, no_mpp = false, no_pipe = false, no_spec = false, no_vision = false; std::string golden_in, golden_out; bool serve = false; int eos_id = 2; int prefix_cache_arg = 1, max_ckpts_arg = 16, conv_cache_mib_arg = -1, conv_cache_slots_arg = 12, conv_cache_min_tokens_arg = 1024; int kv_resident_arg = -1, kv_grow_arg = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--version") { printf("strata-nemochonk %s (metal)\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--help" || a == "-h") { printf("strata-nemochonk %s (metal)\nusage: strata-nemochonk --model PACK [--metallib LIB] (--serve | --prompts FILE) [--gen N] [--ctx N] [--kv bf16|q8_0] [--expert-arena-mib N] [--kv-resident N] [--kv-grow | --no-kv-grow]\n  --serve  the line protocol of serve/server.py on stdin / stdout\n  --kv q8_0  K/V cache in 8 bits\n  --expert-arena-mib N  GGUF: keep N MiB of routed experts in memory and stream the rest from SSD (auto when GGUF exceeds working set)\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--model") model = nx();
        else if (a == "--metallib") metallib = nx();
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") outf = nx();
        else if (a == "--gen") gen = atoi(nx().c_str());
        else if (a == "--ctx") ctx = uint32_t(strtoull(nx().c_str(), nullptr, 10));
        else if (a == "--kv-resident") kv_resident_arg = atoi(nx().c_str());
        else if (a == "--kv-grow") kv_grow_arg = 1;
        else if (a == "--no-kv-grow") kv_grow_arg = 0;
        else if (a == "--all-logits") all_logits = true;
        else if (a == "--trace") trace_path = nx();
        else if (a == "--max-blocks") max_blocks = atoi(nx().c_str());
        else if (a == "--bench") bench_name = nx();
        else if (a == "--bench-m") bench_m = uint32_t(atoi(nx().c_str()));
        else if (a == "--gemm-min") gemm_min = uint32_t(atoi(nx().c_str()));
        else if (a == "--fuse-max") fuse_max = uint32_t(atoi(nx().c_str()));
        else if (a == "--no-mps") no_mps = true;
        else if (a == "--no-pipe") no_pipe = true;
        else if (a == "--no-spec") no_spec = true;
        else if (a == "--serve") serve = true;
        else if (a == "--eos") eos_id = atoi(nx().c_str());
        else if (a == "--golden-in") golden_in = nx();
        else if (a == "--golden-out") golden_out = nx();
        else if (a == "--golden-chunk") golden_chunk = uint32_t(atoi(nx().c_str()));
        else if (a == "--no-mpp") no_mpp = true;
        else if (a == "--spec-pack") spec_pack = nx();
        else if (a == "--expert-arena-mib") arena_mib = uint32_t(atoi(nx().c_str()));
        else if (a == "--kv") {
            const std::string v = nx();
            if (v != "bf16" && v != "fp16" && v != "f16" && v != "q8_0") { fprintf(stderr, "--kv takes bf16 or q8_0\n"); return 1; }
            kv_q8 = (v == "q8_0");
        }
        else if (a == "--vision") vision_pack = nx();
        else if (a == "--vision-mode") vision_mode = nx();
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--vision-test") vision_test_img = nx();
        else if (a == "--draft-k") { draft_k = uint32_t(atoi(nx().c_str())); user_draft_k = true; }
        else if (a == "--prefix-cache") prefix_cache_arg = atoi(nx().c_str());
        else if (a == "--max-ckpts") max_ckpts_arg = atoi(nx().c_str());
        else if (a == "--conversation-cache-mib" || a == "--conv-cache") conv_cache_mib_arg = atoi(nx().c_str());
        else if (a == "--conversation-cache-slots") conv_cache_slots_arg = atoi(nx().c_str());
        else if (a == "--conversation-cache-min-tokens") conv_cache_min_tokens_arg = atoi(nx().c_str());
    }
    if (serve && spec_pack.empty() && !no_spec && !getenv("NC_SPEC_OFF") && !model.empty()) {
        std::error_code ec;
        auto mdir = std::filesystem::path(model).parent_path();
        const std::filesystem::path cands[2] = {
            mdir / "NemoChonk-Nano-95B-A7B-DMTP5.strata",
            mdir.parent_path() / "NemoChonk-Nano-95B-A7B-DMTP5.strata"
        };
        for (const auto& c : cands) {
            if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
                spec_pack = c.string();
                break;
            }
        }
    }
    if (serve && vision_pack.empty() && !no_vision && !model.empty()) {
        std::error_code ec;
        auto mdir = std::filesystem::path(model).parent_path();
        const std::filesystem::path vcands[2] = {
            mdir / "NemoChonk-Nano-95B-A7B-Vision.strata",
            mdir.parent_path() / "NemoChonk-Nano-95B-A7B-Vision.strata"
        };
        for (const auto& c : vcands) {
            if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
                vision_pack = c.string();
                break;
            }
        }
    }
    if (metallib.empty()) {  // the metallib sits next to the executable
        char buf[4096];
        uint32_t sz = sizeof(buf);
        if (_NSGetExecutablePath(buf, &sz) == 0) {
            std::string exe = std::filesystem::path(buf).lexically_normal().string();
            metallib = (std::filesystem::path(exe).parent_path() / "nc_kernels.metallib").string();
        }
    }
    if (!vision_test_img.empty()) {
        if (vision_pack.empty() || metallib.empty()) {
            fprintf(stderr, "--vision-test requires --vision PACK [--metallib LIB]\n");
            return 1;
        }
        Engine eng;
        std::string err;
        if (!eng.init_metal_only(metallib, err)) { fprintf(stderr, "Metal init failed: %s\n", err.c_str()); return 1; }
        std::vector<float> chw;
        int ih = 0, iw = 0;
        if (!ncx_load_image_rgb(vision_test_img, 0, 0, chw, &ih, &iw, 1540)) {
            fprintf(stderr, "cannot load image: %s\n", vision_test_img.c_str());
            return 1;
        }
        const uint64_t alloc0 = uint64_t([eng.dev currentAllocatedSize]);
        if (!eng.load_vision(vision_pack, vision_mode, err)) { fprintf(stderr, "load_vision failed: %s\n", err.c_str()); return 1; }
        const uint64_t alloc_loaded = uint64_t([eng.dev currentAllocatedSize]);
        std::vector<uint16_t> g_out, c_out;
        double gms[4] = {}, cms[4] = {};
        if (!eng.encode_vision_image(chw.data(), ih, iw, g_out, gms, err)) { fprintf(stderr, "GPU vision encode failed: %s\n", err.c_str()); return 1; }
        const uint64_t alloc_after = uint64_t([eng.dev currentAllocatedSize]);
        double gms2[4] = {};
        if (!eng.encode_vision_image(chw.data(), ih, iw, g_out, gms2, err)) { fprintf(stderr, "GPU vision encode 2 failed: %s\n", err.c_str()); return 1; }
        const uint64_t alloc_after2 = uint64_t([eng.dev currentAllocatedSize]);
        ncx::Pack pk;
        if (!pk.open(vision_pack, err)) { fprintf(stderr, "open vision pack failed: %s\n", err.c_str()); return 1; }
        ncxv::CpuVision ref;
        ref.cap_70_default = true;
        ref.round_bf16 = false;
        if (!ref.load(pk, err) || !ref.encode(chw.data(), ih, iw, c_out, cms, err)) {
            fprintf(stderr, "CPU ref vision failed: %s\n", err.c_str());
            return 1;
        }
        auto bf_to_f = [](uint16_t u) { uint32_t x = uint32_t(u) << 16; float f; memcpy(&f, &x, 4); return f; };
        double dot = 0, ng = 0, nc = 0, mad = 0, maxd = 0;
        size_t exact = 0;
        const size_t N = std::min(g_out.size(), c_out.size());
        for (size_t i = 0; i < N; ++i) {
            if (g_out[i] == c_out[i]) ++exact;
            const double a = bf_to_f(g_out[i]), b = bf_to_f(c_out[i]);
            dot += a * b; ng += a * a; nc += b * b;
            const double d = std::abs(a - b);
            mad += d; if (d > maxd) maxd = d;
        }
        const double cos_sim = (ng > 0 && nc > 0) ? (dot / (std::sqrt(ng) * std::sqrt(nc))) : 0.0;
        printf("VISION_TEST device=%s mode=%s label=%s img=%dx%d tokens=%zu\n",
               [[eng.dev name] UTF8String], vision_mode.c_str(), eng.vision_label(), iw, ih, N / 3072u);
        printf("VISION_TIMING gpu_run1_ms=%.1f gpu_run2_ms=%.1f (pre=%.1f vit=%.1f proj=%.1f) cpu_ms=%.1f speedup=%.2fx\n",
               gms[3], gms2[3], gms2[0], gms2[1], gms2[2], cms[3], gms2[3] > 0 ? cms[3] / gms2[3] : 0.0);
        printf("VISION_PARITY cos=%.8f max_abs=%.6f mean_abs=%.7f bf16_exact=%.2f%%\n",
               cos_sim, maxd, N ? mad / double(N) : 0.0, N ? 100.0 * double(exact) / double(N) : 0.0);
        printf("VISION_MEM alloc0=%.1fMiB loaded=%.1fMiB after1=%.1fMiB after2=%.1fMiB\n",
               double(alloc0) / 1048576.0, double(alloc_loaded) / 1048576.0, double(alloc_after) / 1048576.0, double(alloc_after2) / 1048576.0);
        return (cos_sim >= 0.9999) ? 0 : 2;
    }
    if (model.empty() || metallib.empty() || (prompts.empty() && !serve && bench_name.empty() && golden_in.empty())) {
        fprintf(stderr, "usage: %s --model PACK --metallib LIB --prompts FILE [--gen N] [--out F] [--ctx N] [--all-logits]\n", argv[0]);
        return 1;
    }
    Engine eng;
    eng.kv_q8 = kv_q8;
    eng.arena_mib = arena_mib;
    eng.kv_resident_arg = kv_resident_arg;
    eng.kv_grow_arg = kv_grow_arg;
    std::string err;
    double t0 = now_s();
    if (!eng.load(model, metallib, ctx, err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    fprintf(stderr, "loaded in %.2fs (device %s)\n", now_s() - t0, [[eng.dev name] UTF8String]);
    if (const char* e = getenv("NC_TS")) eng.force_ts = uint32_t(atoi(e));
    if (getenv("NC_CONC")) eng.conc = true;
    bool gpu_has_metal4 = false;
    if (@available(macOS 26.0, *)) { gpu_has_metal4 = [eng.dev supportsFamily:MTLGPUFamilyMetal4]; }
    eng.max_blocks = max_blocks; eng.gemm_min_m = gemm_min; eng.fuse_max_t = fuse_max; eng.use_mps = !no_mps; eng.use_mpp = !no_mpp && gpu_has_metal4;
    if (getenv("NC_PROF")) eng.prof_init();
    if (const char* sk = getenv("NC_SKIP")) { eng.skip_e = strchr(sk, 'e'); eng.skip_g = strchr(sk, 'g'); eng.skip_a = strchr(sk, 'a'); eng.skip_m = strchr(sk, 'm'); eng.skip_h = strchr(sk, 'h'); }
    if (const char* sm = getenv("NC_SKIPM")) { /* fast_moe parts: g gate+down, 1 stage 1, 2 stage 2, u up_combine, w shared w1, v shared w2 */
        if (strchr(sm, 'g')) eng.skm |= 1; if (strchr(sm, '1')) eng.skm |= 2; if (strchr(sm, '2')) eng.skm |= 4; if (strchr(sm, 'u')) eng.skm |= 8;
        if (strchr(sm, 'w')) eng.skm |= 16; if (strchr(sm, 'v')) eng.skm |= 32; }
    if (!trace_path.empty()) eng.trace_f = fopen(trace_path.c_str(), "wb");
    if (!bench_name.empty()) { bench_matrix(eng, bench_name, bench_m, 20); return 0; }
    if (!golden_in.empty()) { run_golden(eng, golden_in, golden_out, golden_chunk); return 0; }
    if (!spec_pack.empty() && !eng.load_mtp(spec_pack, err)) {
        fprintf(stderr, "[nc] WARNING: drafter failed to load (%s: %s); continuing without speculative drafting\n",
                spec_pack.c_str(), err.c_str());
    }
    if (!vision_pack.empty() && !no_vision) {
        std::string verr;
        if (!eng.load_vision(vision_pack, vision_mode, verr)) {
            fprintf(stderr, "[metal] WARNING: vision pack failed to load (%s: %s); continuing without vision\n",
                    vision_pack.c_str(), verr.c_str());
        }
    }
    if (serve) return run_serve_protocol(eng, eng.maxctx, eos_id, std::filesystem::path(model).filename().string(), eng.mtp_ok, std::min<uint32_t>(draft_k > 0 ? draft_k : 2u, 3u), user_draft_k, prefix_cache_arg != 0, max_ckpts_arg, conv_cache_mib_arg, conv_cache_slots_arg, conv_cache_min_tokens_arg);
    std::ifstream pf_file;
    if (!serve) pf_file.open(prompts);
    std::istream& pf = serve ? std::cin : static_cast<std::istream&>(pf_file);
    std::string line;
    FILE* fo = outf.empty() ? nullptr : fopen(outf.c_str(), "w");
    while (std::getline(pf, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string name;
        ss >> name;
        std::vector<int> ids;
        int v;
        while (ss >> v) ids.push_back(v);
        if (eng.mtp_ok) { run_spec(eng, name, ids, gen, draft_k, fo); continue; }
        eng.reset();
        const uint32_t n = uint32_t(ids.size());
        std::vector<PosOut> outs;
        std::vector<int> gentoks;
        double tp = 0;
        uint32_t pos = 0;
        t0 = now_s();
        while (pos < n) {
            const uint32_t T = std::min<uint32_t>(n - pos, eng.TMAX);
            memcpy([eng.IDS contents], ids.data() + pos, T * 4);
            const bool last = (pos + T == n);
            const uint32_t lrow0 = last ? T - 1 : 0, nlog = last ? 1 : 0;
            if (!all_logits) {
                eng.run(T, pos, lrow0, nlog, last);
            } else {
                // need all rows: run the body once with row 0..7, then extra passes would redo the body; instead
                // run the body per 8-token slice (positions are contiguous so state stays valid)
                uint32_t done = 0;
                while (done < T) {
                    const uint32_t s = std::min<uint32_t>(T - done, 8);
                    memcpy([eng.IDS contents], ids.data() + pos + done, s * 4);
                    eng.run(s, pos + done, 0, s, false);
                    const float* lg = (const float*)[eng.LOGITS contents];
                    for (uint32_t r = 0; r < s; ++r) {
                        outs.push_back(fo ? top64(lg + size_t(r) * 262144) : PosOut{{int(std::max_element(lg + size_t(r) * 262144, lg + size_t(r + 1) * 262144) - (lg + size_t(r) * 262144))}, {}, 0.0f});
                    }
                    done += s;
                }
            }
            if (!all_logits && last) {
                const float* lg = (const float*)[eng.LOGITS contents];
                if (fo) outs.push_back(top64(lg));
                gentoks.push_back(((int*)[eng.OUTTOK contents])[0]);
                if (serve) { printf("tok %d\n", gentoks.back()); fflush(stdout); }
            }
            pos += T;
        }
        if (all_logits) {
            gentoks.push_back(outs.back().ids[0]);
        }
        tp = now_s() - t0;
        fprintf(stderr, "[%s] prefill %u tokens in %.2fs (%.1f tok/s)\n", name.c_str(), n, tp, n / tp);
        if (eng.prof) { eng.prof_print(1); eng.pagg.clear(); }
        t0 = now_s(); double t8 = t0;
        if (!fo && !eng.prof && !no_pipe && !serve && n > 0 && gen > 1) {
            // pipelined plain decode: CPU encodes token g while the GPU runs token g-1
            ((int*)[eng.IDS contents])[0] = gentoks.back();
            id<MTLCommandBuffer> prev = nil;
            int prev_slot = 0;
            for (int g = 1; g < gen; ++g) {
                const int slot = g & 7;
                id<MTLCommandBuffer> cb = eng.submit_decode(pos, slot);
                ++pos;
                if (prev) {
                    [prev waitUntilCompleted];
                    gentoks.push_back(((int*)[eng.OUTTOK contents])[prev_slot]);
                    if (g - 1 == 8) t8 = now_s();
                }
                prev = cb;
                prev_slot = slot;
            }
            [prev waitUntilCompleted];
            if ([prev error]) { fprintf(stderr, "command buffer error (pipeline)\n"); exit(5); }
            gentoks.push_back(((int*)[eng.OUTTOK contents])[prev_slot]);
        } else
        for (int g = 1; g < gen; ++g) {
            ((int*)[eng.IDS contents])[0] = gentoks.back();
            eng.run(1, pos, 0, 1, true);
            ++pos;
            if (fo) outs.push_back(top64((const float*)[eng.LOGITS contents]));
            if (g == 8) t8 = now_s();
            gentoks.push_back(((int*)[eng.OUTTOK contents])[0]);
            if (serve) {
                printf("tok %d\n", gentoks.back());
                fflush(stdout);
                if (gentoks.back() == eos_id) break;
            }
        }
        const double td = now_s() - t0;
        if (eng.xa.on)
            fprintf(stderr, "[%s] experts: %.2f%% of %llu lookups in memory, %llu read (%.2f s)\n", name.c_str(),
                    100.0 * double(eng.xa.hits) / double(std::max<uint64_t>(1, eng.xa.lookups)), eng.xa.lookups, eng.xa.reads, eng.xa.read_s);
        if (eng.prof) eng.prof_print(gen - 1);
        if (gen > 1)
            fprintf(stderr, "[%s] decode %d tokens in %.2fs (%.2f tok/s; steady after 8: %.2f tok/s)\n", name.c_str(), gen - 1, td,
                    (gen - 1) / td, (gen > 9) ? (gen - 9) / (now_s() - t8) : 0.0);
        if (serve) {
            printf("done %s prompt_tokens=%u generated=%zu prefill_tok_s=%.1f decode_tok_s=%.2f\n", name.c_str(), n, gentoks.size(), n / tp,
                   gentoks.size() > 1 ? double(gentoks.size() - 1) / td : 0.0);
            fflush(stdout);
            continue;
        }
        printf("%s gen:", name.c_str());
        for (int t : gentoks) printf(" %d", t);
        printf("\n");
        fflush(stdout);
        if (fo) {
            fprintf(fo, "{\"name\":\"%s\",\"gen\":[", name.c_str());
            for (size_t i = 0; i < gentoks.size(); ++i) fprintf(fo, "%s%d", i ? "," : "", gentoks[i]);
            fprintf(fo, "],\"pos\":[");
            for (size_t i = 0; i < outs.size(); ++i) {
                fprintf(fo, "%s{\"lse\":%.6f,\"ids\":[", i ? "," : "", outs[i].lse);
                for (int k = 0; k < 64; ++k) fprintf(fo, "%s%d", k ? "," : "", outs[i].ids[k]);
                fprintf(fo, "],\"vals\":[");
                for (int k = 0; k < 64; ++k) fprintf(fo, "%s%.5f", k ? "," : "", outs[i].vals[k]);
                fprintf(fo, "]}");
            }
            fprintf(fo, "]}\n");
            fflush(fo);
        }
    }
    if (fo) fclose(fo);
    return 0;
}
