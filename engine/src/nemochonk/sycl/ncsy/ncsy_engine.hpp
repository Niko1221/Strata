#pragma once
// =============================================================================
// ncsy_engine.hpp - NemoChonk-Nano-95B-A7B forward pass on Intel SYCL (Arc / Battlemage), from .strata v3.1 packs.
// Trunk weights live in VRAM; routed experts are VRAM-resident when they fit (hottest first by the pack's p_hit),
// the rest are streamed from the memory-mapped pack (page cache / SSD) into scratch slots on a miss.
// =============================================================================
#include "ncsy_kernels.hpp"
#include "ncsy_iq_esimd.hpp"
#include "ncsy_xe2.hpp"
#include "ncsy_kv_stream.hpp"
#include "ncsy_xmx.hpp"
#include "ncsy_xmx_i8.hpp"
#include "ncsy_cpu_moe.hpp"
#include "ncsy_mtp.hpp"
#include "../../ncx/ncx_vision_cpu.hpp"  // ncxv::CpuVision: CPU Pixtral encoder shared with ncx (host-only)

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ncx { struct Pack; }

namespace ncsy {

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline int code_of(const std::string& f) {
    if (f == "S8_K") return C_S8K;
    if (f == "S6_K") return C_S6K;
    if (f == "S5_K") return C_S5K;
    if (f == "S4_K") return C_S4K;
    if (f == "S3_K") return C_S3K;
    if (f == "S2_K") return C_S2K;
    if (f == "S2_E8P") return C_E8P;
    if (f == "MXFP4") return C_MXFP4;
    if (f == "BF16") return C_BF16;
    if (f == "F32") return C_F32;
    if (f == "U8") return 21;
    if (f == "IQ1_S") return C_IQ1_S;
    if (f == "IQ1_M") return C_IQ1_M;
    if (f == "IQ2_XXS") return C_IQ2_XXS;
    if (f == "IQ2_XS") return C_IQ2_XS;
    if (f == "IQ2_S") return C_IQ2_S;
    if (f == "IQ3_XXS") return C_IQ3_XXS;
    if (f == "IQ3_S") return C_IQ3_S;
    if (f == "IQ4_XS") return C_IQ4_XS;
    if (f == "Q4_K") return C_Q4_K;
    if (f == "Q8_0") return C_Q8_0;
    return -1;
}

struct Tensor {
    std::string name;
    int code = -1, rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;  // off: relative to section 1 start
    bool fwht = false;
    bool repack = false;  // S8_K repacked at load into C_S8R/C_S8T (t.code / t.bytes already describe the device layout)
    const uint8_t* host = nullptr;
    uint8_t* dev = nullptr;
};

struct ExpertEntry {  // 32 B, same as StrataExpertEntryV11
    uint16_t expert_id;
    uint8_t w1_code, w2_code;
    uint16_t cluster, flags;
    uint64_t body_off;
    uint32_t body_bytes, w2_off, aux0, aux1;
};
static_assert(sizeof(ExpertEntry) == 32);

struct MappedFile {
    const uint8_t* p = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE hf = INVALID_HANDLE_VALUE, hm = nullptr;
#endif
    bool open(const std::string& path) {
#ifdef _WIN32
        hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz;
        GetFileSizeEx(hf, &sz);
        size = static_cast<uint64_t>(sz.QuadPart);
        hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) return false;
        p = static_cast<const uint8_t*>(MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0));
        return p != nullptr;
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        fstat(fd, &st);
        size = static_cast<uint64_t>(st.st_size);
        void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        p = static_cast<const uint8_t*>(m);
        return true;
#endif
    }
};

struct Opts {
    std::string pack, idx, dmtp5, vision;
    bool vision_gpu = false;    // --vision-mode gpu requested (ncsy implements CPU vision only; falls back with a warning)
    int max_ctx = 32768;
    int chunk = 1024;
    double ram_gib = -1;          // pinned RAM tier for non-resident experts (-1: auto)
    double reserve_gib = 1.0;     // VRAM kept free beside the pool (activations and KV are allocated before it): runtime + driver headroom
    double pool_gib = -1;         // expert pool cap (-1: all that fits)
    double vram_gib = 0;          // total VRAM budget cap (0: the whole card): the expert pool gets what is left of it after the trunk and state
    bool prof = false;
    bool spec = false;            // speculative decoding with Fast Partial-MTP (auto-enabled when --dmtp5 is given unless --spec 0)
    bool alloc_rb = false;        // allocate GDP rollback history without loading drafter weights (GPU 0 in dual-GPU MTP)
    int mtp_depth = 0;            // chained MTP depth 1..3 (0 = default 3)
    float dcut = -1.f;            // confidence threshold for chaining depth 2..3 (<0 = default 0.45)
    int dev_idx = 0;              // Level Zero GPU index (single-GPU or pipeline stage)
    int layer_begin = 0;          // inclusive block index owned by this Engine stage
    int layer_end = -1;           // exclusive block index (-1 = all blocks)
    int parallel = 1;             // concurrent conversation slots (1..8, --parallel N)
    int kv_resident = -1;         // --kv-resident <cells>: -1=auto, 0=off, >0=VRAM resident hot window (floor 4096)
    int kv_grow = -1;             // --kv-grow (1) / --no-kv-grow (0) / auto (-1): elastic growable VRAM DSA KV
};

struct Prof {
    std::map<std::string, double> t;
    std::map<std::string, long> n;
};

// small persistent thread pool: run(n, f) calls f(0..n-1) on the workers and the caller, returns when all are done
struct Pool {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    std::function<void(int)> fn;
    std::atomic<int> next{0};
    int n = 0, active = 0;
    uint64_t gen = 0;
    bool stop = false;
    explicit Pool(int nthreads) {
        for (int i = 0; i < nthreads; ++i) th.emplace_back([this] { loop(); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; ++gen; }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    void work() {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n) break;
            fn(i);
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
            }
            work();
            {
                std::lock_guard<std::mutex> lk(mu);
                --active;
            }
            cv_done.notify_all();
        }
    }
    void run(int count, std::function<void(int)> f) {
        if (count <= 0) return;
        if (count == 1) { f(0); return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(f);
            n = count;
            next.store(0);
            active = static_cast<int>(th.size());  // every worker acknowledges every run
            ++gen;
        }
        cv.notify_all();
        work();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return active == 0; });
    }
};

class Engine {
public:
    static std::vector<sycl::device> enumerate_l0_gpus();
    sycl::queue q;
    int dev_idx = 0;
    int layer_begin = 0;
    int layer_end = -1;
    bool owns_layer_idx(int bi) const {
        return bi >= layer_begin && (layer_end < 0 || bi < layer_end);
    }
    Opts o;
    MappedFile mf;
    std::unique_ptr<ncx::Pack> gpack;   // kept alive for GGUF (owns mmap + synth_bufs + split expert pread)
    bool is_gguf = false;
    bool bmg = false;
    bool native_bmg = false;
    bool bmg_mx4 = false;
    bool has_e8p = false;
    // Staged GGUF can share the pinned layout with CPU miss workers
    // while keeping explicit transfers and the original route selection.
    bool gguf_dma_soa = false;
    bool exp_host_soa = false;          // true when GGUF Tier-1 pinned exp_host slabs are pre-transposed to SOA-16
    IqTables iq_tbl{};                  // 33 KB device USM GGUF IQ* codebook tables
    Xe2State xe2{};                     // Wave-3 Intel Arc Pro B70/B580 ESIMD adapters (strictly A/B-gated)
    Q81Blk* iq_qraw = nullptr;          // quantized activations for ESIMD IQ* decode/verify MoE
    Q81Tile8* iq_qt8 = nullptr;         // 8-row XMX tiles for ESIMD IQ* dense + bucketed prefill MoE (aliases iq_qraw arena)
    Q81Tile8Split* iq_qsp8 = nullptr;   // unused (in-register in_halves DPAS)
    size_t iq_moe_qt8_cap = 0;          // max Q81Tile8 entries in shared iq_moe_qt8 scratch arena
    std::vector<int> layer_w1_code;     // per MoE slot [0..27]: GPU device codec (C_SOA_* or C_R4_*)
    std::vector<int> layer_w2_code;
    std::vector<uint32_t> layer_w2_off; // per MoE slot [0..27]: GPU device w2 offset
    std::vector<uint32_t> layer_gpu_bytes; // per MoE slot [0..27]: GPU device slab size
    uint64_t sec[6][2]{};
    std::vector<int> lids, moe_lids;
    std::unordered_map<std::string, Tensor> tens;
    std::vector<ExpertEntry> ents;  // [28*512]
    std::vector<float> prior;       // residency prior per expert (STRP prior, Section 2)
    std::string manifest_text;      // Section 0 JSON (manifest path only)
    const uint8_t* sec4 = nullptr;
    uint8_t* e8p = nullptr;
    int D = 3072, V = 262144;
    Prof prof;

    // expert residency
    std::vector<uint8_t*> exp_dev;  // per (slot*512+e): device pointer or null
    static constexpr int kScratch = 64;  // two banks of 32 expert slots (prefill rounds) / the first 10 slots (decode)
    uint8_t* scratch[kScratch] = {};
    uint8_t* pin[kScratch] = {};         // pinned host staging, one slot per scratch slot
    sycl::queue qc;                      // copy queue (host -> VRAM expert streaming)
    Tile* tiles_d = nullptr;
    static constexpr int kPfring = 2;
    Tile* tiles_ring_h[kPfring] = {};
    int32_t* rows_ring_h[kPfring] = {};
    int32_t* pos_ring_h[kPfring] = {};
    uint8_t* rf1_ring_pf_h[kPfring] = {};
    uint8_t* rf2_ring_pf_h[kPfring] = {};
    sycl::event pf_ring_ev[kPfring];
    bool pf_ring_used[kPfring] = {};
    int pf_ring_idx = 0;
    bool pinned_grid = false;
    StageCopy* stage_list = nullptr;
    StageCopy* stage_host = nullptr;
    sycl::event pf_bank_q_ev[2];
    sycl::event pf_bank_qc_ev[2];
    bool pf_bank_used[2] = {};
    sycl::event ev_pf_route;
    bool pf_early_active = false;
    float *y1 = nullptr, *xall = nullptr;
    sycl::half *xh = nullptr, *xall_h = nullptr, *y1_h = nullptr;
    // matrix product Y[M][N] = X[M][K] . W[N][K]^T: Wave-3 Xe2 IQX/IQA, Wave-2 ESIMD Xe2 INT8 XMX, XMX (int8/fp16 DPAS), vectorized GEMV
    void read_state(const float* st, float a0, float a1, float a2, const float* w, float* out, int rows, int width, float eps) {
        if (native_bmg && width == 3072 && w)
            return compact_read(q, st, a0, a1, a2, w, out, rows, eps);
        wide_read_rms(q, st, a0, a1, a2, w, out, rows, width, eps);
    }
    void mm(int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
        if (is_xe2_iq(code)) {
            if (xe2.iq_gemm(q, code, W, X, Y, M, N, K)) return;
            throw std::runtime_error("xe2 iq_gemm failed for code " + std::to_string(code));
        }
        if (is_r4_soa(code) || is_native_soa(code)) {
            if (M == 1) {
                iq_quant_x(q, X, 1, K, iq_qraw, nullptr, nullptr);
                if (iq_esimd_dense(q, code, W, N, K, 1, iq_qraw, nullptr, nullptr, Y, iq_tbl, bmg)) return;
            } else {
                iq_quant_x(q, X, M, K, nullptr, iq_qt8, nullptr);
                if (iq_esimd_dense(q, code, W, N, K, M, nullptr, iq_qt8, nullptr, Y, iq_tbl, bmg)) return;
            }
            throw std::runtime_error("iq_esimd_dense failed for code " + std::to_string(code));
        }
        if (code == C_F32 && N >= 1 && (K & 63) == 0) {
            if (f32_esimd_dense(q, reinterpret_cast<const float*>(W), N, K, M, X, Y)) return;
        }
        if (code == C_BF16 && N >= 1 && (K & 63) == 0) {
#ifndef NCSY_DG2
            // The native mixer and router projections use at most 4096 input
            // channels. Both workspaces are private to this in-order queue.
            if (native_bmg && !no_xmx && i8pf && xh && xq8 && M >= 512 && M <= CH &&
                M % 32 == 0 && N % 128 == 0 && K > 0 && K <= 4096 &&
                size_t(N) * K * sizeof(BfWord) <= (size_t(CH) + 64) * 12288) {
                auto* weights = reinterpret_cast<BfWord*>(xq8);
                auto* input = reinterpret_cast<BfWord*>(xh);
                compact_bf_weights(q, reinterpret_cast<const uint16_t*>(W), weights, N, K);
                compact_bf_input(q, X, input, size_t(M) * K);
                return compact_bf_product<4, 2>(q, weights, N, K, input, Y, M);
            }
#endif
            if (bf16_esimd_dense(q, reinterpret_cast<const uint16_t*>(W), N, K, M, X, Y, native_bmg)) return;
        }
#ifndef NCSY_DG2
        // Only a native S8_K trunk projection with 16-row panels and
        // 256-aligned K can carry this internal code. The pack is unchanged.
        if (code == C_S8T) {
            if (M < 32) return gemv_s8t(q, W, N, K, X, Y, M);
            quant_rows64<true>(q, X, xq8, sx8, M, K);
            return gemm_s8t(q, W, N, K, xq8, sx8, Y, M);
        }
#endif
        if (M >= 32 && !no_xmx && N % 16 == 0 && K % 32 == 0 && code != C_F32 && code != C_S2K) {
            if ((code == C_S8R || code == C_S4R) && i8pf && xq8 && K % 64 == 0 && K <= 12288) {
                quant_rows64(q, X, xq8, sx8, M, K);
                if (code == C_S8R) gemm_i8(q, W, N, K, xq8, sx8, Y, M);
                else gemm_i8_s4r(q, W, N, K, xq8, sx8, Y, M);
                return;
            }
            to_half(q, X, xh, static_cast<size_t>(M) * K);
            if (gemm_xmx(q, code, W, N, K, xh, Y, M, e8p)) return;
        }
        // DMTP5 reads the linear output matrix directly. Keep its layout,
        // but share each input load across four outputs in wide verification.
        if (native_bmg && code == C_S8R && N == V && N % 4 == 0 && K == D && K % 256 == 0) {
            switch (M) {
                case 5: return gemv_s8r_mb_launch<5, 4>(q, W, N, K, X, Y, 0, M);
                case 6: return gemv_s8r_mb_launch<6, 4>(q, W, N, K, X, Y, 0, M);
                case 7: return gemv_s8r_mb_launch<7, 4>(q, W, N, K, X, Y, 0, M);
                case 8: return gemv_s8r_mb_launch<8, 4>(q, W, N, K, X, Y, 0, M);
            }
        }
        gemv(q, code, W, N, K, X, Y, M, e8p);
    }
    // Fuse the projection input transform with the existing INT8
    // quantization. The caller never reuses the transformed FP32 input.
    void project_trunk(const Tensor& t, float* x, float* y, int rows, bool activate = false) {
        // Preserve the rounding of the clipped ReLU square before FWHT.
        if (activate) relu2(q, x, static_cast<size_t>(rows) * t.cols);
#ifndef NCSY_DG2
        if (t.fwht && rows >= 32 && t.code == C_S8T) {
            trunk_quant(q, x, xq8, sx8, rows, t.cols);
            gemm_s8t(q, t.dev, t.rows, t.cols, xq8, sx8, y, rows);
            return;
        }
#endif
        if (t.fwht) fwht128(q, x, static_cast<size_t>(rows) * (t.cols / 128));
        mm(t.code, t.dev, t.rows, t.cols, x, y, rows);
    }
    bool no_xmx = false;
    bool i8pf = false;           // int8 XMX prefill GEMMs for the S8R trunk (NCSY_I8PF)
    int8_t* xq8 = nullptr;       // quantized activations [CH + 64][12288]
    uint8_t* i8tab_d = nullptr;  // E8P magnitudes / negatives and MXFP4 byte -> 2 x int8 tables of the int8 expert tiles
    int8_t *xq_all = nullptr, *y1q = nullptr;  // int8 activations of the grouped expert GEMMs (w1 input [CH*10+64][768], w2 input [CH*10+64][4096])
    float *sx_all = nullptr, *y1s = nullptr;   // their scales per 64
    float* sx8 = nullptr;        // their scales per 64 values
    uint8_t *rf1_d = nullptr, *rf2_d = nullptr;
    size_t tiles_cap = 0;
    struct Pool* pool = nullptr;
    void stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, int first_slot, sycl::event* done);
    size_t scratch_bytes = 0;
    int scratch_next = 0;
    bool uniform_flags = false;
    MultiItem *items_d = nullptr, *items_h = nullptr;
    BatchMultiItem *bitems_d = nullptr, *bitems_h = nullptr;
    int32_t* d_nuniq = nullptr;
    float *xin10 = nullptr, *h10 = nullptr;
    long n_hit = 0, n_miss = 0, n_ram_hit = 0, n_disk_hit = 0;
    // no-sync decode (every non-resident expert is in pinned host RAM): device table, flags and hit counters
    ExpDev* ed_d = nullptr;
    uint8_t *f1_d = nullptr, *f2_d = nullptr;
    unsigned long long* cnt_d = nullptr;
    bool async_ok = false;
    void fold_counters();
    size_t pool_bytes = 0, trunk_bytes = 0, ram_bytes = 0, page_bytes = 0;
    int n_ram = 0, n_page = 0;
    std::vector<uint8_t*> exp_host;  // Tier 1: pinned RAM copy or null
    std::vector<uint8_t*> exp_page;  // Tier 2: pageable RAM copy or null
    std::vector<uint8_t*> page_chunks;
    int n_resident = 0;

    // Dynamic size-class LRU/freq VRAM cache + async promotion overlapped with lm_head
    // Replacement scans only the suffix after these stable slots.
    static size_t fixed_slots(size_t count) { return count * 3 / 4; }
    struct VramSlot {
        uint8_t* ptr = nullptr;
        int owner = -1;
        uint64_t last_use = 0;
        uint32_t hits = 0;
    };
    struct PromoReq {
        int cand = -1;
        uint32_t cls_key = 0;
    };
    struct ActivePromo {
        int cand = -1;
        int victim = -1;
        uint32_t cls_key = 0;
        int slot_idx = -1;
        sycl::event ev;
    };
    std::unordered_map<uint32_t, std::vector<VramSlot>> vram_classes;
    std::unordered_map<uint32_t, size_t> vram_clock;
    std::vector<int> exp_slot_idx;
    std::vector<uint32_t> exp_miss_cnt;
    std::vector<uint8_t> exp_in_promo;
    std::vector<PromoReq> pending_promos;
    std::vector<ActivePromo> active_promos;
    uint64_t cache_tick = 1;
    bool dyn_cache = true;
    long n_promotions = 0;
    struct SavedVramSlot {
        uint32_t cls_key = 0;
        int slot_idx = -1;
        size_t off = 0;
        int orig_owner = -1;
    };
    struct ExpPoolChunk {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        bool trimmed = false;
        std::vector<SavedVramSlot> saved_slots;
    };
    std::vector<ExpPoolChunk> exp_pool_chunks;
    bool trim_one_expert_chunk();
    void restore_trimmed_expert_chunks();
    uint32_t slab_class(int i) const {
        const uint32_t bb = is_gguf ? layer_gpu_bytes[static_cast<size_t>(i / 512)] : ents[static_cast<size_t>(i)].body_bytes;
        return static_cast<uint32_t>((bb + 15u) & ~15u);
    }
    const uint8_t* expert_host_ptr(int i, int* tier_out = nullptr) const {
        if (exp_host[i]) { if (tier_out) *tier_out = 1; return exp_host[i]; }
        if (exp_page[i]) { if (tier_out) *tier_out = 2; return exp_page[i]; }
        if (tier_out) *tier_out = 3;
        return sec4 + ents[i].body_off;
    }
    void touch_vram_expert(int i);
    void record_miss_expert(int i);
    void launch_pending_promos();
    void complete_active_promos();

    // Adaptive expert cache (#11874, NCSY_ADAPTIVE_CACHE=0 restores the hits/tail policy above): every routed expert collects a
    // decaying use count ("heat", half-life in tokens) seeded from the pack prior. After each decode pass the hottest
    // missed experts replace colder resident ones; after a prompt one bulk exchange fits VRAM to what the prompt used.
    bool adaptive_cache = true;
    double heat_half = 2048.0;           // half-life in tokens (NCSY_HEAT_HALF)
    int promo_step = 8;                  // swaps per decode pass, <= kPromoPin (NCSY_PROMO_STEP)
    int promo_bulk = 512;                // swaps after a prompt (NCSY_PROMO_BULK)
    std::vector<double> exp_heat;        // scaled by heat_gain, so an unused entry needs no update
    double heat_gain = 1.0;              // weight of a use now: 2^(tokens / heat_half), renormalised before it overflows
    double heat_time = 0.0;              // tokens since the last renormalisation
    std::vector<int> miss_list;          // distinct experts missed in this pass
    std::vector<uint8_t> miss_seen;
    bool bulk_due = false;               // a prompt chunk ran since the last bulk exchange
    static constexpr int kPromoPin = 16;
    uint8_t* promo_pin[kPromoPin] = {};  // staging of candidates without a device-layout pinned copy
    // Exchange (native packs): the victim is copied out into a spare pinned slab and the promoted expert's slab becomes the
    // next spare, so the RAM tier does not grow. A GGUF expert has another layout in VRAM and needs its RAM copy instead.
    std::unordered_map<uint32_t, std::vector<uint8_t*>> spare_slabs;  // per size class
    bool backed(int i) const { return exp_host[static_cast<size_t>(i)] != nullptr || exp_page[static_cast<size_t>(i)] != nullptr; }
    long n_bulk = 0, n_cpu_jobs = 0, n_staged = 0;
    bool adaptive_on() const { return adaptive_cache && dyn_cache && !async_ok && !exp_heat.empty(); }
    void heat_init();
    void heat_advance(int tokens);
    void heat_add(int i, double uses) { if (!exp_heat.empty()) exp_heat[static_cast<size_t>(i)] += uses * heat_gain; }
    struct Swap { int cand; int slot_idx; uint32_t cls_key; double gain; };
    void pick_swaps(std::vector<int>& cands, size_t max_n, bool idle, std::vector<Swap>& out);
    sycl::event start_swap(const Swap& s, uint8_t* staged);
    std::vector<uint8_t> moved;      // experts that changed place (NCSY_CACHE_VERIFY)
    void verify_cache();             // compares every moved expert with the pack, byte by byte
    std::vector<std::pair<uint32_t, uint8_t*>> swapped_out;  // slabs of promoted experts, spare again when their copy is done
    void bulk_exchange();

    // Concurrent CPU miss compute + ring-buffered pinned host staging (zero q.wait() across verify/decode layers!)
    CpuMoePool* cpu_moe = nullptr;
    bool cpu_moe_on = true;
    float* xsc = nullptr;           // [8 * D] device buffer for early ShortcutMoE norm output (T=1..8)
    int32_t* idx_h = nullptr;       // pinned host [CH * 10]
    float* zin_h = nullptr;         // pinned host [8 * 768]
    static constexpr int kVring = 4;
    MultiItem* items_ring_h[kVring] = {};        // 4-slot ring of pinned MultiItem[20] for T=1 zero-wait
    BatchMultiItem* bitems_ring_h[kVring] = {};  // 4-slot ring of pinned BatchMultiItem[160]
    uint8_t* rf1_ring_h[kVring] = {};            // 4-slot ring of pinned uint8_t[80]
    uint8_t* rf2_ring_h[kVring] = {};            // 4-slot ring of pinned uint8_t[80]
    float* eo_cpu_ring_h[kVring] = {};           // 4-slot ring of pinned float[32 * 768]
    sycl::event vring_ev[kVring];
    bool vring_used[kVring] = {};
    int vring_idx = 0;
    sycl::event vbank_ev[2];
    bool vbank_used[2] = {};
    int vbank_idx = 0;
    int32_t* am_h = nullptr;        // pinned host [16]
    ExpDev* ed_upd_h = nullptr;     // pinned host [2 * kPromoPin] for dynamic ed_d updates

    // Borrowed pp-pool (CH_PP = 4096/2048 from tail VRAM expert slab during >=2048-token prefills, restored before decode!)
    int pp_chunk = 0;
    uint8_t* pp_arena = nullptr;
    size_t pp_arena_bytes = 0;
    bool pp_borrowed = false;
    std::vector<std::pair<int, uint8_t*>> pp_saved_exps;
    struct PpSavedPtrs {
        int CH = 0;
        size_t tiles_cap = 0;
        float *st_a, *st_b, *st_m, *st_m_base, *xa, *xb, *xt, *proj, *co, *qn, *kn, *beta, *decay, *gout, *gu;
        float *qd, *ikr, *ato, *kd_tmp, *vd_tmp, *ik_tmp, *glog, *wts, *zin, *eo, *zr, *zn;
        float *ur, *us, *um, *uf, *hbuf, *xin, *obuf, *emb, *hfin, *hfin_raw, *qin, *qi, *wi;
        float *y1, *xall, *sx_all, *y1s, *sx8;
        sycl::half* xh;
        int8_t *xq_all, *y1q, *xq8;
        int32_t *ids_d, *idx_d, *rows_d, *pos_d, *sel_d;
        uint8_t *rf1_d, *rf2_d, *emb_raw_d;
        Tile* tiles_d;
    } pp_saved;
    size_t pp_bind_arena(uint8_t* base, int C, bool bind);
    bool pp_borrow_begin(int prompt_len);
    void pp_borrow_end();

    // Early ShortcutMoE state for overlapped GPU/CPU miss compute during mixer+shared (T=1..8)
    struct EarlyMoeState {
        bool active = false;
        bool has_ev_idx = false;
        int slot = 0;
        int Tn = 1;
        sycl::event ev_idx;
        sycl::event ev_route;
        CpuMoeJob jobs[32];
        alignas(32) float z_rot[8][768]{};
    } early_moe;
    void moe_early_start(int lid, int Tn);
    void moe_early_finish(int lid, int Tn);

    // state
    static constexpr int kMaxParallel = 8;
    struct SlotState {
        int past = 0;
        std::vector<float*> gdp_S;
        std::vector<float*> gdp_prev;
        std::vector<uint16_t*> kc, vc, ikc;
    };
    int past = 0;
    std::vector<float*> gdp_S, gdp_prev;
    std::vector<uint16_t*> kc, vc, ikc;  // BF16 per DSA layer (10 KiB/tok -> 5 GiB @ 512K, 10 GiB @ 1M)
    std::unordered_map<int, int> gdp_idx, dsa_idx;
    std::vector<SlotState> slots;        // per-conversation state (slots[0] aliases default buffers)
    int num_slots = 1;
    int bound_slot = 0;
    const int* multi_slots = nullptr;    // non-null during batched multi-slot decode (1 token per slot)
    int multi_B = 0;

    // Streamed host-pinned DSA KV (--kv-resident) & elastic growable VRAM KV (--kv-grow)
    bool kv_stream_on = false;
    bool kv_host_dma = true;
    bool kv_host_lazy = true;
    int kv_resident_cells = 0;
    int kv_stream_high = 0;
    uint64_t kv_host_pin_cap = 0;
    size_t kv_stream_host_bytes = 0;
    size_t kv_stream_vram_bytes = 0;
    std::vector<KvStreamLayer> kv_stream;
    KvStreamStage kv_stage;

    bool kv_grow_on = false;
    bool kv_grow_paused_async = false;
    bool kv_grow_prev_cpu_moe = false;
    int kv_cap_cells = 0;
    int kv_grow_init_cells = kKvGrowMinCells;
    size_t kv_vram_bytes = 0;
    std::vector<int> kv_k_cap, kv_v_cap, kv_ik_cap;

    bool kv_ensure_capacity(int need_cells);
    bool kv_stream_ensure_host(int need_cells);
    bool kv_grow_ensure(int need_cells);
    void kv_grow_shrink_reset();
    void kv_stream_rewind(int new_past);

    // Fast Partial-MTP (DMTP-5) state & unrotated final hidden buffer
    MtpState mtp;
    bool record_hist = false;
    float* hfin_raw = nullptr;

    // Host-resident tok_embeddings.weight gather buffers (reclaims ~786 MiB VRAM for hot experts!)
    size_t emb_row_bytes = 0;
    uint8_t* emb_raw_d = nullptr;
    uint8_t* emb_raw_h = nullptr;  // pinned [CH * emb_row_bytes]
    void gather_embed(const int32_t* ids, int n, float* dst_emb);

    // CPU Pixtral vision (optional, --vision PACK): encoder + per-request embedding splice state.
    // img_rows are consumed in order by gather_embed at [IMG] (token 10) positions of the prompt
    // being forwarded; serve sets them per image request and disables prefix-cache reuse and
    // speculative decode for such requests (v1 semantics, mirrors ncx).
    std::unique_ptr<ncxv::CpuVision> vis;
    const uint16_t* img_rows = nullptr;
    size_t img_total = 0, img_next = 0;
    std::vector<float> img_stage;  // persistent staging for the splice copies (async memcpy sources must outlive the queue work)
    bool has_vision() const { return vis != nullptr; }

    // activation buffers
    int CH = 1024;
    int scores_rows = 1;
    TopkScratch topk_sc{};
    float *qin, *qi, *wi, *scores, *dpart, *dsc;
    float *kd_tmp = nullptr, *vd_tmp = nullptr, *ik_tmp = nullptr;
    float *st_a, *st_b, *st_m, *st_m_base = nullptr, *xa, *xb, *xt, *proj, *co, *qn, *kn, *beta, *decay, *gout, *gu, *qd, *ikr, *ato, *glog, *wts, *zin, *eo, *zr, *zn, *ur, *us, *um, *uf, *hbuf, *xin, *obuf, *emb, *hfin, *logits;
    int32_t *ids_d, *idx_d, *rows_d, *pos_d, *am_d, *sel_d;

    // Position-independent Target Trunk SYCL command_graph cache (captures GDP+MoE+readout+lm_head segments between DSA layers for T=1..8!)
    struct TrunkGraphs;
    std::unique_ptr<TrunkGraphs> tgraphs;
    bool trunk_graph_on = true;
    void run_block_pre_dsa(int bi, int Tn);
    void run_block_post_dsa(int bi, int Tn);
    void run_readout_logits(int n, int nlog);
    bool prefill_chunk_graphed(const int32_t* ids, int n);

    static sycl::property_list make_qprops() {
        // NEVER enable_profiling() in production (PR #10207: ~7.3x launch overhead on oneAPI + Level Zero V2)
        if (std::getenv("NCSY_NO_IMM_CL")) return sycl::property_list{sycl::property::queue::in_order()};
        return sycl::property_list{sycl::property::queue::in_order(), sycl::ext::intel::property::queue::immediate_command_list()};
    }
    Engine();
    Engine(const sycl::device& dev, int dev_idx, int layer_begin, int layer_end);
    ~Engine();

    template <class T>
    T* dalloc(size_t n) {
        const size_t bytes = n * sizeof(T);
        void* p = bytes > 0 ? sycl::aligned_alloc_device(64, bytes, q) : sycl::malloc_device(64, q);
        if (!p) throw std::runtime_error("device allocation failed (" + std::to_string(bytes / 1048576) + " MiB)");
        tracked_bytes += bytes;
        return static_cast<T*>(p);
    }

    template <typename T>
    T* halloc(size_t n) {
        const size_t bytes = n * sizeof(T);
        void* p = sycl::malloc_host(bytes > 0 ? bytes : 64u, q);
        if (!p) throw std::runtime_error("host pinned allocation failed (" + std::to_string((bytes + 1048575u) / 1048576u) + " MiB)");
        return static_cast<T*>(p);
    }

    // 1-launch Wave-3 fused F32 router (when NCSY_XE2_ROUTER=1) or standard 2-launch gate + moe_route
    void route_moe(const std::string& pf, const float* x_in, int Tn) {
        const Tensor& tg = T(pf + "gate.weight");
        const float* bias_d = reinterpret_cast<const float*>(T(pf + "router_biases").dev);
        if (xe2.router_on && tg.code == C_F32 && !tg.fwht &&
            xe2.fused_router_f32(q, reinterpret_cast<const float*>(tg.dev), x_in, bias_d, glog, idx_d, wts,
                                 Tn, tg.rows, tg.cols, 10, 3.16f)) {
            return;
        }
        mm(tg.code, tg.dev, tg.rows, tg.cols, x_in, glog, Tn);
        if (native_bmg && tg.rows == 512) {
            if (Tn <= 8) return compact_route<256>(q, glog, bias_d, idx_d, wts, Tn, 3.16f);
            return compact_route<64>(q, glog, bias_d, idx_d, wts, Tn, 3.16f);
        }
        moe_route(q, glog, bias_d, idx_d, wts, Tn, 3.16f);
    }

    size_t tracked_bytes = 0;   // device bytes allocated through dalloc
    size_t vram_cap_bytes = 0;  // physical VRAM cap (o.vram_gib or global_mem - reserve) enforced by kv-grow trim/restore
    double free_gib() {
        double by_count = q.get_device().get_info<sycl::info::device::global_mem_size>() / 1073741824.0 - tracked_bytes / 1073741824.0 - 0.3;
        try {
            if (q.get_device().has(sycl::aspect::ext_intel_free_memory)) {
                const double d = q.get_device().get_info<sycl::ext::intel::info::device::free_memory>() / 1073741824.0;
                if (d > 0.5) return std::min(d, by_count);
            }
        } catch (...) {}
        return by_count;
    }

    const Tensor& T(const std::string& n) const {
        auto it = tens.find(n);
        if (it == tens.end()) throw std::runtime_error("missing tensor " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return tens.count(n) != 0; }

    float hostf(const std::string& n, int i) const { return reinterpret_cast<const float*>(T(n).host)[i]; }
    bool is_gdp_layer(int lid) const {
        const std::string pf = "layers." + std::to_string(lid) + ".attention.";
        return has(pf + "w_gdp_in.weight") || has(pf + "wgate.weight");
    }
    float hc_read(const std::string& n, int s) const {
        const double v = static_cast<double>(hostf(n, s));
        return is_gguf ? static_cast<float>(v) : static_cast<float>(1.0 / (1.0 + std::exp(-v)));
    }
    void gguf_transpose_expert(int ei, const uint8_t* w1_src, const uint8_t* w2_src, uint8_t* dst) const;
    void gguf_stage_expert_host(int ei, uint8_t* dst) const;
    void gguf_split_ptrs(int ei, const uint8_t*& w1_out, const uint8_t*& w2_out) const;

    void load(const Opts& op);
    void alloc_state();
    void alloc_extra_slots();
    void reset();
    void bind_slot(int s);
    void reset_slot(int s);
    // returns logits of the last `nlog` positions (host, [nlog][V]) when out != nullptr
    void forward(const int32_t* ids, int n, std::vector<float>* out, int nlog);
    void forward_stage0(const int32_t* ids, int n, float* host_cur_out);
    void forward_stage1(const float* host_cur_in, int n, std::vector<float>* out, int nlog, bool want_logits = true);
    void forward_multi(const int* slot_ids, const int32_t* ids, int B);
    void forward_stage0_multi(const int* slot_ids, const int32_t* ids, int B, float* host_cur_out);
    void forward_stage1_multi(const int* slot_ids, const float* host_cur_in, int B);
    void forward_prompt_mtp(const int32_t* ids, int n);  // prefill prompt + populate MTP 8K KV ring tail + 512 context arena
    int32_t next_token_greedy();  // argmax of the last logits row (device)
    int32_t next_token_greedy_from(const float* l) const {
        int b = 0;
        for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i;
        return b;
    }
    void prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog);
    std::function<void(const float* logits, int pos0, int nrows)> all_cb;  // when set, forward() returns the logits of every position through it

    uint8_t* expert_slab(int slot, int e, const ExpertEntry*& en, int scratch_slot = -1);
    void sync() { q.wait(); }

    void run_block(int bi, int T, int pos0);
    void gdp_layer(int lid, int T);
    void dsa_layer(int lid, int T);
    void moe_layer(int lid, int T);
    void moe_layer_simple(int lid, int T);
    void dense_ffn(int lid, int T);

    float* cur;  // state buffer currently holding the residual streams
    float* alt;
    long long dev_ops = 0;
    void tick(const char* name, double t0) {
        if (!o.prof) return;
        q.wait();
        const double dt = now_s() - t0;
        prof.t[name] += dt;
        prof.n[name] += 1;
    }
};

}  // namespace ncsy
