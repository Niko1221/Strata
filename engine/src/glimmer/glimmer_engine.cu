// engine/src/glimmer/glimmer_engine.cu - Muse-Glimmer 1.5 GGUF + DFlash-2 CUDA engine

#include "glimmer_engine.hpp"
#include "glimmer_model.hpp"
#include "glimmer_plan.hpp"
#include "glimmer_dp4a_pp.cuh"
#include "glimmer_dp4a_t16.cuh"
#include "glimmer_kernels.cuh"
#include "glimmer_suffix.hpp"
#include "glimmer_tc16.cuh"
#include "glimmer_vision.hpp"
#include "nc_image_ids.hpp"
#include "nc_kernels.cuh"

#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct VmmBuffer {
    int dev = 0;
    CUdeviceptr base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    std::vector<CUmemGenericAllocationHandle> handles;

    bool init(int device, size_t max_bytes, size_t initial_bytes) {
        dev = device;
        cuInit(0);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        reserved_bytes = ((max_bytes + gran - 1) / gran) * gran;
        if (cuMemAddressReserve(&base, reserved_bytes, gran, 0, 0) != CUDA_SUCCESS) {
            base = 0;
            reserved_bytes = 0;
            return false;
        }
        return ensure_mapped(initial_bytes);
    }

    bool ensure_mapped(size_t needed_bytes) {
        if (!base) return false;
        size_t target = ((needed_bytes + gran - 1) / gran) * gran;
        if (target > reserved_bytes) return false;
        if (target <= mapped_bytes) return true;
        const size_t add = target - mapped_bytes;
        handles.reserve(handles.size() + 1);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUmemGenericAllocationHandle h{};
        if (cuMemCreate(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
        if (cuMemMap(base + mapped_bytes, add, 0, h, 0) != CUDA_SUCCESS) {
            cuMemRelease(h);
            return false;
        }
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = dev;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(base + mapped_bytes, add, &desc, 1) != CUDA_SUCCESS) {
            cuMemUnmap(base + mapped_bytes, add);
            cuMemRelease(h);
            return false;
        }
        handles.push_back(h);
        mapped_bytes = target;
        return true;
    }

    void release() {
        if (!base) return;
        if (mapped_bytes > 0) {
            const CUresult r = cuMemUnmap(base, mapped_bytes);
            if (r != CUDA_SUCCESS) std::fprintf(stderr, "[glimmer] cuMemUnmap failed: %d\n", static_cast<int>(r));
        }
        for (auto h : handles) {
            const CUresult r = cuMemRelease(h);
            if (r != CUDA_SUCCESS) std::fprintf(stderr, "[glimmer] cuMemRelease failed: %d\n", static_cast<int>(r));
        }
        handles.clear();
        const CUresult rf = cuMemAddressFree(base, reserved_bytes);
        if (rf != CUDA_SUCCESS) std::fprintf(stderr, "[glimmer] cuMemAddressFree failed: %d\n", static_cast<int>(rf));
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
    }
};

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(size_t count, unsigned flags = cudaHostAllocPortable) {
        reset();
        GLIMMER_CUDA_CHECK(cudaHostAlloc(&ptr, count * sizeof(T), flags));
    }

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
        }
    }

    T* get() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    int dev = -1;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;

    void create(int device, unsigned flags = cudaEventDefault) {
        reset();
        GLIMMER_CUDA_CHECK(cudaSetDevice(device));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev, flags));
        dev = device;
    }

    void reset() {
        if (ev) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaEventDestroy(ev);
            ev = nullptr;
            dev = -1;
        }
    }

    cudaEvent_t get() const { return ev; }
    explicit operator bool() const { return ev != nullptr; }
};

enum class ActBufFormat { Invalid, Fp16, Bf16, Fp8 };

struct DeviceWorkspace {
    int dev = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    cudaStream_t stream = nullptr;
    CudaEventGuard ev_emb_h2d;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (max of target 256 and draft 1024)
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    float* logits = nullptr;    // [max_draft_t, V]
    int32_t* argmax_ids = nullptr; // [max_draft_t]
    kernels::DraftCand* topk_part = nullptr; // [15 * 16 * 16] scratch for 2-stage argmax & topk16 (30 KiB)
    uint8_t* topk_part_cnt = nullptr;        // [15 * 16] valid candidate counts per topk16 split
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // [max_t, max(I, 5*H) / 32 * 36]
    __half* x_f16 = nullptr;    // [max_t, I]
    void* pf_scratch = nullptr; // dense_i8_tc_prefill scratch
    uint8_t* nc_act_img = nullptr;
    __nv_bfloat16* nc_deq_scratch = nullptr;
    size_t nc_deq_elems = 0;
    bool q8_1_valid = false;
    bool nc_img_valid = false;
    bool pf_q8_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;

    // DFlash-2 tap & scratch buffers (only on tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [max_t, 5 * H] (nullptr when taps stored in BF16)
    __nv_bfloat16* taps_bf16 = nullptr; // [max_t, 5 * H] when GLIMMER_TAPS_BF16=1
    size_t arena_a_floats = 0;
    size_t arena_b_floats = 0;
    bool logits_aliased = false;
    bool kv_part_o_aliased = false;
    // Itemized byte counters for GLIMMER_VRAM_REPORT=1 (sum == alloc_bytes)
    size_t bytes_lt_ws = 0;
    size_t bytes_res = 0;
    size_t bytes_x_norm = 0;
    size_t bytes_arena_a = 0;
    size_t bytes_arena_b = 0;
    size_t bytes_shared_act = 0;
    size_t bytes_pf_scratch = 0;
    size_t bytes_nc_deq = 0;
    size_t bytes_target_kv = 0;
    size_t bytes_draft_kv = 0;
    size_t bytes_kv_part_o = 0;
    size_t bytes_logits = 0;
    size_t bytes_taps = 0;
    size_t bytes_draft_scratch = 0;
    size_t bytes_misc = 0;
    float* df_ctx = nullptr;    // [max_t, H]
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_mask_emb = nullptr; // [H] pre-uploaded mask token embedding
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, 256]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    uint8_t* df_cand_cnt = nullptr; // [15] valid candidate counts per draft row
    float* df_cand_q = nullptr; // [15, 16] softmax proposal probs
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16] Leviathan accept flags
    int32_t* df_anchor = nullptr; // [1] device anchor for graph_draft
    int* df_d_kv_len = nullptr; // [1] total KV len for non-causal draft attention
    int32_t* d_tree_pos = nullptr;   // [16] relative depth for tree RoPE/ZE
    uint16_t* d_tree_mask = nullptr; // [16] ancestor bitmask (parent < node)
    int32_t* d_tree_path = nullptr;  // [16] accepted tree path indices

    // KV caches per layer on this device
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    // Split-KV + GQA-16 Q8_0 scratch (allocated only when kv_mode == Q8_0 && use_kv_split)
    static constexpr int kMaxKvSplits = 64;
    float* kv_part_o = nullptr; // [kMaxDraft, n_head, kMaxKvSplits, head_dim] (16.0 MiB)
    size_t kv_part_o_floats = 0;
    float* kv_part_m = nullptr; // [kMaxDraft, n_head, kMaxKvSplits]           (128 KiB)
    float* kv_part_l = nullptr; // [kMaxDraft, n_head, kMaxKvSplits]           (128 KiB)
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        ptrs_.reserve(ptrs_.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    ~DeviceWorkspace() { free_all(); }

    void free_all() {
        if (stream || cublas || lt || ev_emb_h2d || !ptrs_.empty() || !vmm_k.empty() || !vmm_v.empty()) {
            cudaSetDevice(dev);
        }
        ev_emb_h2d.reset();
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

private:
    std::vector<void*> ptrs_;
};

inline bool is_iq_type(int gt) {
    return gt == 16 || gt == 17 || gt == 18 || gt == 19 || gt == 21 || gt == 22 || gt == 23;
}

inline cudaDataType_t ggml_to_cuda_dtype(int gt) {
    if (gt == 0) return CUDA_R_32F;
    if (gt == 1) return CUDA_R_16F;
    if (gt == 30) return CUDA_R_16BF;
    throw std::runtime_error("Unsupported float matrix type for cuBLAS: " + std::to_string(gt));
}

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (vocab <= 0) return 0;
    const bool greedy = (opts.temperature < 1e-5f);
    if (greedy) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab; ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            if (v > best_v) { best_v = v; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(opts.top_k > 0 ? std::min(opts.top_k, vocab) : 256);

    float max_l = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && v > max_l) max_l = v;
    }
    if (!std::isfinite(max_l)) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab; ++i) {
            const float v = logits[i];
            if (!std::isnan(v) && v > best_v) { best_v = v; best = i; }
        }
        return best;
    }

    const float inv_t = 1.0f / std::max(1e-5f, opts.temperature);
    for (int i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v)) {
            cands.push_back({i, (v - max_l) * inv_t});
        }
    }
    if (cands.empty()) return 0;
    auto cand_better = [](const Cand& a, const Cand& b) {
        return (a.p > b.p) || (a.p == b.p && a.id < b.id);
    };
    if (opts.top_k > 0 && static_cast<size_t>(opts.top_k) < cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(), cand_better);
        cands.resize(static_cast<size_t>(opts.top_k));
    }
    std::sort(cands.begin(), cands.end(), cand_better);

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        if (!std::isfinite(c.p)) c.p = 0.0f;
        sum += c.p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return cands.front().id;
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double surviving_mass = 0.0;
        for (const auto& c : cands) surviving_mass += c.p;
        const double p_cut = static_cast<double>(opts.top_p) * surviving_mass;
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= p_cut) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    if (!(final_sum > 0.0)) return cands.front().id;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    double r = dist(rng);
    double acc = 0.0;
    int last_pos = cands.front().id;
    for (const auto& c : cands) {
        if (c.p > 0.0f) {
            last_pos = c.id;
            acc += c.p;
            if (acc > r) return c.id;
        }
    }
    return last_pos;
}

} // namespace

struct GlimmerEngine::Impl {
    GlimmerModelData model;
    int max_batch = 1;
    int slot_global_cap = 4096;
    int slot_swa_cap = 2048;
    int* d_slot_pos[2] = {nullptr, nullptr};
    size_t* d_slot_gbase[2] = {nullptr, nullptr};
    size_t* d_slot_sbase[2] = {nullptr, nullptr};
    int max_ctx = 4096;
    KvMode kv_mode = KvMode::Fp16;
    bool elastic = false;
    bool use_kv_split = true;
    GlimmerRuntimeFlags runtime_flags;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;
    static bool init_low_vram(int low_vram_override) {
        if (low_vram_override >= 0) return low_vram_override != 0;
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t k17GiB = 17ull * 1024ull * 1024ull * 1024ull;
            return total_b <= k17GiB;
        }
        return false;
    }
    static int init_max_chunk(int low_vram_override) {
        const char* e = std::getenv("GLIMMER_PREFILL_CHUNK");
        if (e && *e) return std::max(256, std::min(8192, std::atoi(e)));
        if (low_vram_override >= 0) return (low_vram_override != 0) ? 256 : 1024;
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t k13GiB = 13ull * 1024ull * 1024ull * 1024ull;
            constexpr size_t k17GiB = 17ull * 1024ull * 1024ull * 1024ull;
            if (total_b <= k13GiB) return 256;
            if (total_b <= k17GiB) return 512;
        }
        return 1024;
    }
    const bool low_vram = init_low_vram(runtime_flags.low_vram_override);
    const bool use_int8_pf = runtime_flags.int8_prefill;
    const bool taps_bf16 = [this]() {
        const char* e = std::getenv("GLIMMER_TAPS_BF16");
        if (e && *e) return std::atoi(e) != 0;
        return low_vram;
    }();
    const bool vram_report = (std::getenv("GLIMMER_VRAM_REPORT") != nullptr &&
                              std::atoi(std::getenv("GLIMMER_VRAM_REPORT")) != 0);
    const int kMaxChunk = init_max_chunk(runtime_flags.low_vram_override);
    const int kv_splits_t1 = []() {
        const char* e = std::getenv("GLIMMER_KV_SPLITS_T1");
        return (e && *e) ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e))) : 64;
    }();
    const int kv_splits_t16 = []() {
        const char* e = std::getenv("GLIMMER_KV_SPLITS_T16");
        return (e && *e) ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e))) : 0;
    }();
    const bool use_fuse_s2_gate = (std::getenv("GLIMMER_FUSE_S2_GATE") == nullptr ||
                                   std::atoi(std::getenv("GLIMMER_FUSE_S2_GATE")) != 0);
    const bool use_fuse_ffn_gu = (std::getenv("GLIMMER_FUSE_FFN_GU") == nullptr ||
                                  std::atoi(std::getenv("GLIMMER_FUSE_FFN_GU")) != 0);
    const bool use_kv_tc_split = (std::getenv("GLIMMER_KV_TC_SPLIT") == nullptr ||
                                  std::atoi(std::getenv("GLIMMER_KV_TC_SPLIT")) != 0);
    const bool use_fast_exp2 = (std::getenv("GLIMMER_FAST_EXP2") != nullptr &&
                                std::atoi(std::getenv("GLIMMER_FAST_EXP2")) != 0);
    const bool disable_tc16 = (std::getenv("GLIMMER_NO_TC16") != nullptr &&
                               std::atoi(std::getenv("GLIMMER_NO_TC16")) != 0);
    const bool tap_pinned = (std::getenv("GLIMMER_TAP_PINNED") != nullptr &&
                             std::atoi(std::getenv("GLIMMER_TAP_PINNED")) != 0);
    const bool enable_kv_flash_fp32 = (std::getenv("GLIMMER_KV_FLASH_FP32") != nullptr &&
                                       std::atoi(std::getenv("GLIMMER_KV_FLASH_FP32")) != 0);
    const bool enable_sm61_dp4a = (std::getenv("GLIMMER_SM61_DP4A") != nullptr &&
                                   std::atoi(std::getenv("GLIMMER_SM61_DP4A")) != 0);
    bool allow_sm61_dp4a(const DeviceWorkspace& w) const {
        return enable_sm61_dp4a && ((w.sm_major == 6 && w.sm_minor >= 1) || w.sm_major >= 7);
    }
    const bool use_suffix = (std::getenv("GLIMMER_SUFFIX") != nullptr &&
                             std::atoi(std::getenv("GLIMMER_SUFFIX")) != 0);
    const bool use_ze_spec = []() {
        const char* e = std::getenv("GLIMMER_SPEC_MODE");
        return e && (std::strcmp(e, "ze") == 0 || std::strcmp(e, "ZE") == 0);
    }();
    const bool use_dflash_tree = (std::getenv("GLIMMER_DFLASH_TREE") != nullptr &&
                                  std::atoi(std::getenv("GLIMMER_DFLASH_TREE")) != 0);
    bool tree_active = false;
    int32_t h_tree_parent[16] = {};
    int32_t h_tree_pos[16] = {};
    uint16_t h_tree_mask[16] = {};
    SuffixDrafter suffix;
    const bool prof_ops = (std::getenv("GLIMMER_PROFILE_OPS") != nullptr &&
                           std::atoi(std::getenv("GLIMMER_PROFILE_OPS")) != 0);
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[8];          // 0=qkvg, 1=attn, 2=wo, 3=ffn_gu, 4=ffn_dn, 5=lm_head, 6=norm_misc, 7=draft
    OpStat qtype_stats[64];      // indexed by ggml_type (0..63)
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;   // record ops when T == prof_op_t_filter (updated in generate)
    bool prof_ops_active = false;
    CudaEventGuard ev_op0;
    CudaEventGuard ev_op1;
    static constexpr int kMaxDraft = 16;

    // Normalized logical sliding windows (0 == full context) and physical ring capacities
    // (0 == linear addressing without wraparound; >0 == ring capacity >= sw_win + max_write_t,
    // power-of-two by default or 256-aligned tight ring when runtime_flags.swa_ring_tight is true).
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;

    DeviceWorkspace ws[2];
    PinnedBuf<float> h_emb;
    PinnedBuf<float> h_batch_logits;
    size_t h_batch_logits_cap = 0;
    PinnedBuf<int32_t> h_out_ids;
    PinnedBuf<int32_t> h_out_acc;
    bool h_emb_busy = false;
    int h_emb_busy_dev = 0;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    float* d_pen_rep = nullptr;
    float* d_pen_freq = nullptr;
    float* d_pen_pres = nullptr;
    size_t pen_cap = 0;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;
    std::vector<int32_t> cached_prompt;
    bool kv_corrupted = false;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() {
            if (active && impl) impl->invalidate_cache();
        }
        void disarm() { active = false; }
    };

    void invalidate_cache() {
        cached_prompt.clear();
        kv_valid_end = 0;
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = true;
        if (!slot_states.empty()) {
            slot_states[0].cached_prompt.clear();
            slot_states[0].target_swa_oldest = 0;
            slot_states[0].pos = 0;
            slot_states[0].kv_corrupted = true;
        }
    }
    int kv_valid_end = 0;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;
    bool draft_kv_dirty = false;
    struct SlotState {
        std::vector<int32_t> cached_prompt;
        int64_t target_swa_oldest = 0;
        int pos = 0;
        bool kv_corrupted = false;
    };
    std::vector<SlotState> slot_states;
    PinnedBuf<float> h_stage_res;
    bool p2p_ok = false;
    CudaEventGuard ev_tap[2];
    CudaEventGuard ev_tap_done;
    CudaEventGuard ev_draft_out;
    CudaEventGuard ev_stage_h2d[2];
    int stage_h2d_dev = -1;
    CudaEventGuard ev_peer_done;
    bool stage_h2d_pending = false;
    bool peer_done_pending = false;
    bool peer_direct_signal = false;
    PinnedBuf<float> h_peer_res;
    PinnedBuf<uint32_t> h_peer_flag;
    float* d_peer_res_dev0 = nullptr;
    float* d_peer_res_dev1 = nullptr;
    uint32_t* d_peer_flag_dev0 = nullptr;
    uint32_t* d_peer_flag_dev1 = nullptr;
    struct DevIntGuard {
        int* ptr = nullptr;
        int dev = 0;
        ~DevIntGuard() { reset(); }
        void alloc(int d) {
            reset();
            dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaMalloc(&ptr, sizeof(int)));
            GLIMMER_CUDA_CHECK(cudaMemset(ptr, 0, sizeof(int)));
        }
        void reset() {
            if (ptr) {
                cudaSetDevice(dev);
                cudaFree(ptr);
                ptr = nullptr;
            }
        }
        int* get() const { return ptr; }
    };
    DevIntGuard d_peer_blk_fin;
    uint32_t peer_seq = 0;
    cudaGraphExec_t graph_t1 = nullptr;
    bool graph_t1_tried = false;
    cudaGraphExec_t graph_t16 = nullptr;
    bool graph_t16_tried = false;
    cudaGraphExec_t graph_draft = nullptr;
    bool graph_draft_tried = false;

    static bool is_tc16_type(int gt) {
        return gt == 8 || gt == 10 || gt == 11 || gt == 12 || gt == 13 || gt == 16 ||
               gt == 17 || gt == 18 || gt == 19 || gt == 21 || gt == 22 || gt == 23 ||
               gt == 29 || gt == 42 || strata::kernels::dense_i8_tc_type_ok(gt);
    }

    static bool is_native_mmvq_type(int gt) {
        return gt == 2 || gt == 6 || gt == 8 || gt == 11 || gt == 12 || gt == 13 ||
               gt == 14 || gt == 19 || gt == 23 || gt == 42 || is_iq_type(gt);
    }

    // Must stay in sync with nc_kquant_kernels.cu:nc_dequant_t_supports(qt).
    static bool nc_dequant_supported(strata::nemochonk::NcQuantType qt) noexcept {
        using QT = strata::nemochonk::NcQuantType;
        switch (qt) {
            case QT::Q8_0:
            case QT::Q2_0:
            case QT::Q4_K:
            case QT::Q6_K:
            case QT::Q5_K:
            case QT::Q3_K:
            case QT::Q2_K:
            case QT::IQ2_XXS:
            case QT::IQ2_XS:
            case QT::IQ2_S:
            case QT::IQ3_XXS:
            case QT::IQ3_S:
            case QT::IQ4_XS:
            case QT::IQ1_S:
            case QT::IQ1_M:
                return true;
            default:
                return false;
        }
    }

    bool will_consume_q8_1(const DeviceWorkspace& w, const GpuMatrix& mat, int T) const {
        if (T <= 0 || T > 16) return false;
        const int gt = mat.ggml_type;
        if (gt == 0 || gt == 1 || gt == 30) return false;
        if (is_native_mmvq_type(gt)) return true;
        // For TC16-only types not covered by native/iq MMVQ, only claim Q8_1
        // consumption when launch_tc16_ext preconditions are guaranteed to hold;
        // otherwise a runtime rejection can fall through to the DP4A F32/BF16 path.
        if (allow_tc16(w) && T >= 4 && (gt == 10 || gt == 29) &&
            (mat.n_in & 255) == 0 && mat.d_ptr != nullptr &&
            (reinterpret_cast<uintptr_t>(mat.d_ptr) & 3u) == 0) {
            return true;
        }
        strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
        if (strata::nemochonk::nc_qtype_from_gguf(gt, nc_qt) &&
            nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
            return false;
        }
        return true;
    }

    bool allow_tc16(const DeviceWorkspace& w) const {
        return w.sm_major >= 8 && !disable_tc16;
    }

    bool allow_fp8_tc(const DeviceWorkspace& w) const {
        return w.sm_major > 8 || (w.sm_major == 8 && w.sm_minor >= 9);
    }

    void wait_h_emb() {
        if (!h_emb_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[h_emb_busy_dev].ev_emb_h2d.get()));
        h_emb_busy = false;
    }

    void note_target_kv_write(int pos0, int T) {
        if (target_swa_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - target_swa_ring_cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    template <typename Fn>
    bool run_or_capture_graph(int dev, cudaStream_t stream,
                              cudaGraphExec_t& exec, bool& tried, Fn&& body) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        if (!tried) {
            tried = true;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    body();
                } catch (...) {
                    cudaStreamEndCapture(stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                    const cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (inst_err != cudaSuccess) {
                        cudaGetLastError();
                        exec = nullptr;
                    } else if (exec) {
                        const cudaError_t up_err = cudaGraphUpload(exec, stream);
                        if (up_err != cudaSuccess) {
                            cudaGetLastError();
                            cudaSetDevice(dev);
                            cudaGraphExecDestroy(exec);
                            exec = nullptr;
                        }
                    }
                } else {
                    cudaGetLastError();
                    if (g) cudaGraphDestroy(g);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec, stream) == cudaSuccess) {
                return true;
            }
            cudaGetLastError();
            cudaSetDevice(dev);
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        return false;
    }

    static void compute_swa_ring_caps(int max_ctx, int sw_win, int max_write_t,
                                      int& out_alloc_cap, int& out_ring_cap,
                                      bool tight = false) {
        if (sw_win <= 0 || sw_win >= max_ctx) {
            out_alloc_cap = max_ctx;
            out_ring_cap = 0;
            return;
        }
        const int64_t min_need = static_cast<int64_t>(sw_win) + max_write_t;
        if (min_need >= max_ctx) {
            out_alloc_cap = max_ctx;
            out_ring_cap = 0;
            return;
        }
        int64_t cap = 1;
        if (tight) {
            // Round up to a 256-row multiple so 2048+256=2304, 2048+512=2560, 2048+1024=3072 are exact.
            cap = ((min_need + 255) / 256) * 256;
        } else {
            while (cap < min_need && cap < max_ctx) cap <<= 1;
        }
        if (cap >= max_ctx) {
            out_alloc_cap = max_ctx;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(cap);
            out_ring_cap = static_cast<int>(cap);
        }
    }

    Impl(const std::string& target_gguf, const std::string& draft_gguf, int gpus, int max_context,
         KvMode kv, bool use_elastic, int init_tokens, const std::string& mmproj, bool mmproj_ram,
         int image_cache_mib, const std::string& image_cache_dir,
         int image_cache_disk_mib, int image_cache_disk_days, int split_override, int batch_n = 1)
        : max_batch(std::max(1, std::min(64, batch_n))),
          max_ctx(std::max(64, max_context)), kv_mode(kv),
          elastic(use_elastic),
          use_kv_split(std::getenv("GLIMMER_KV_SPLIT") == nullptr ||
                       std::atoi(std::getenv("GLIMMER_KV_SPLIT")) != 0),
          runtime_flags(GlimmerRuntimeFlags::from_lookup([](const char* k) { return std::getenv(k); })),
          kv_init_tokens(std::max(256, std::min(max_ctx, init_tokens))),
          mmproj_path(mmproj), mmproj_keep_ram(mmproj_ram) {
        const PlanCheck batch_chk = validate_batch_policy(batch_n, kv, use_elastic);
        if (!batch_chk) {
            throw std::invalid_argument(batch_chk.reason);
        }
        if (image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on CPU/RAM: %s (image_size=%d, proj_dim=%d)\n",
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!image_cache_dir.empty() && image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    image_cache_dir, ident,
                    static_cast<size_t>(image_cache_disk_mib) * 1024ULL * 1024ULL,
                    image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }
        model.load(target_gguf, draft_gguf, gpus, split_override);

        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 ||
            static_cast<int>(model.layers.size()) != cfg.n_layers ||
            static_cast<int>(cfg.sw_pattern.size()) != cfg.n_layers) {
            throw std::runtime_error("strata-glimmer invalid target layer count/pattern");
        }
        if (cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_embd divisible by 32 (got " +
                                     std::to_string(cfg.n_embd) + ")");
        }
        if (cfg.n_ff <= 0 || (cfg.n_ff % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_ff divisible by 32 (got " +
                                     std::to_string(cfg.n_ff) + ")");
        }
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            throw std::runtime_error("strata-glimmer invalid target head counts (n_head=" +
                                     std::to_string(cfg.n_head) + ", n_kv=" + std::to_string(cfg.n_kv) + ")");
        }
        if (cfg.n_kv * cfg.head_dim > 1024) {
            throw std::runtime_error("strata-glimmer requires target n_kv * head_dim <= 1024 (got " +
                                     std::to_string(cfg.n_kv * cfg.head_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("strata-glimmer requires positive vocab_size (got " +
                                     std::to_string(cfg.vocab_size) + ")");
        }
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window (got " +
                                     std::to_string(cfg.sliding_window) + ")");
        }
        if (model.output_weight.n_in != cfg.n_embd || model.output_weight.n_out != cfg.vocab_size) {
            throw std::runtime_error("strata-glimmer output_weight shape mismatch");
        }
        const size_t expected_emb_row_bytes =
            (model.tok_embd.ggml_type >= 0)
                ? row_byte_size(static_cast<uint32_t>(model.tok_embd.ggml_type), cfg.n_embd)
                : 0;
        if (model.tok_embd.n_embd != cfg.n_embd || model.tok_embd.vocab_size != cfg.vocab_size ||
            expected_emb_row_bytes == 0 || model.tok_embd.row_bytes != expected_emb_row_bytes ||
            model.tok_embd.data.size() % expected_emb_row_bytes != 0 ||
            model.tok_embd.data.size() / expected_emb_row_bytes != static_cast<size_t>(cfg.vocab_size)) {
            throw std::runtime_error("strata-glimmer token_embd shape/stride/payload mismatch");
        }
        {
            std::vector<float> emb_probe(static_cast<size_t>(cfg.n_embd));
            convert_to_f32(static_cast<uint32_t>(model.tok_embd.ggml_type),
                           model.tok_embd.data.data(), emb_probe.data(), cfg.n_embd);
        }
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            if (dc.block_size != kMaxDraft) {
                throw std::runtime_error("strata-glimmer requires draft block_size == 16 (got " +
                                         std::to_string(dc.block_size) + ")");
            }
            if (dc.n_layers <= 0 || static_cast<int>(model.df_layers.size()) != dc.n_layers) {
                throw std::runtime_error("strata-glimmer invalid draft layer count");
            }
            if (dc.n_embd != cfg.n_embd) {
                throw std::runtime_error("strata-glimmer requires draft n_embd == target n_embd (got " +
                                         std::to_string(dc.n_embd) + " vs " + std::to_string(cfg.n_embd) + ")");
            }
            if (dc.conv_kernel != 2 || dc.conv_groups != 16 ||
                (dc.n_embd % dc.conv_groups) != 0 || (dc.n_embd / dc.conv_groups) != 416) {
                throw std::runtime_error("strata-glimmer requires draft conv_kernel==2, conv_groups==16, n_embd==6656 (got kernel=" +
                                         std::to_string(dc.conv_kernel) + ", groups=" + std::to_string(dc.conv_groups) +
                                         ", n_embd=" + std::to_string(dc.n_embd) + ")");
            }
            if (dc.n_ff <= 0 || dc.n_ff > cfg.n_ff || (dc.n_ff % 32) != 0) {
                throw std::runtime_error("strata-glimmer invalid draft n_ff (got " + std::to_string(dc.n_ff) + ")");
            }
            if (dc.head_dim != 128) {
                throw std::runtime_error("strata-glimmer requires draft head_dim == 128 (got " +
                                         std::to_string(dc.head_dim) + ")");
            }
            if (dc.n_head <= 0 || dc.n_kv <= 0 || (dc.n_head % dc.n_kv) != 0 ||
                dc.n_kv * dc.head_dim > 1024 ||
                dc.n_head * dc.head_dim > cfg.n_head * cfg.head_dim) {
                throw std::runtime_error("strata-glimmer invalid draft attention head dimensions");
            }
            if (dc.sliding_window < 0) {
                throw std::runtime_error("strata-glimmer requires non-negative draft sliding_window (got " +
                                         std::to_string(dc.sliding_window) + ")");
            }
            if (dc.target_layers.size() != 5) {
                throw std::runtime_error("strata-glimmer requires exactly 5 draft target_layers (got " +
                                         std::to_string(dc.target_layers.size()) + ")");
            }
            for (size_t i = 0; i < dc.target_layers.size(); ++i) {
                const int tl = dc.target_layers[i];
                if (tl < 1 || tl > cfg.n_layers || (i > 0 && tl <= dc.target_layers[i - 1])) {
                    throw std::runtime_error("strata-glimmer invalid/unsorted draft target_layers");
                }
            }
            if (dc.selector_rank <= 0 || dc.selector_topk != 16) {
                throw std::runtime_error("strata-glimmer requires positive selector_rank and selector_topk == 16");
            }
            if (dc.mask_id < 0 || dc.mask_id >= cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer draft mask_id out of vocab range");
            }
            if (model.df_fc.n_in != 5 * dc.n_embd || model.df_fc.n_out != dc.n_embd ||
                model.df_sel_hidden.n_in != dc.n_embd || model.df_sel_hidden.n_out != dc.selector_rank ||
                model.df_sel_pred.n_in != dc.selector_rank || model.df_sel_pred.n_out != cfg.vocab_size ||
                model.df_sel_succ.n_in != dc.selector_rank || model.df_sel_succ.n_out != cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer draft projection/selector matrix shape mismatch");
            }
            const size_t min_sel_bytes = static_cast<size_t>(dc.selector_rank) *
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(__nv_bfloat16);
            if (model.df_sel_pred.ggml_type != 30 || model.df_sel_succ.ggml_type != 30 ||
                model.df_sel_pred.bytes < min_sel_bytes || model.df_sel_succ.bytes < min_sel_bytes) {
                throw std::runtime_error("strata-glimmer requires BF16 (type 30) draft selector tables");
            }
            for (int l = 0; l < dc.n_layers; ++l) {
                const auto& dl = model.df_layers[l];
                if (dl.attn_conv_proj.n_in != dc.n_embd || dl.attn_conv_proj.n_out != 1664 ||
                    dl.ffn_conv_proj.n_in != dc.n_embd || dl.ffn_conv_proj.n_out != 1664 ||
                    dl.attn_conv_base.len < static_cast<size_t>(4) * dc.n_embd ||
                    dl.ffn_conv_base.len < static_cast<size_t>(4) * dc.n_embd) {
                    throw std::runtime_error("strata-glimmer draft conv tensor shape mismatch on layer " +
                                             std::to_string(l));
                }
            }
        }

        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        compute_swa_ring_caps(max_ctx, target_sw_win, max_write_t,
                              target_swa_alloc_cap, target_swa_ring_cap,
                              runtime_flags.swa_ring_tight);
        slot_global_cap = (max_batch > 1) ? std::max(64, max_ctx / max_batch) : max_ctx;
        slot_swa_cap = target_swa_alloc_cap;
        slot_states.resize(max_batch);
        if (max_batch > 1) {
            std::fprintf(stderr, "[glimmer] continuous batching enabled: max_batch=%d slot_global_cap=%d slot_swa_cap=%d\n",
                         max_batch, slot_global_cap, slot_swa_cap);
        }
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0)
                               ? std::min(max_ctx, model.df_cfg.sliding_window)
                               : 0;
            compute_swa_ring_caps(max_ctx, draft_sw_win, max_write_t,
                                  draft_kv_alloc_cap, draft_kv_ring_cap,
                                  runtime_flags.swa_ring_tight);
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, cfg.n_embd * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        if (max_k > INT32_MAX - 31) {
            throw std::runtime_error("strata-glimmer max_k overflow");
        }
        max_k = (max_k + 31) & ~31;

        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            ev_tap[0].create(0, cudaEventDisableTiming);
            ev_tap[1].create(1, cudaEventDisableTiming);
            ev_tap_done.create(model.draft_device, cudaEventDisableTiming);
            ev_draft_out.create(model.draft_device, cudaEventDisableTiming);
            if (tap_pinned && model.df_cfg.enabled && model.draft_device == 0) {
                ev_stage_h2d[0].create(0, cudaEventDisableTiming);
            }
            ev_stage_h2d[1].create(1, cudaEventDisableTiming);
            ev_peer_done.create(1, cudaEventDisableTiming);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_stage_res.alloc(static_cast<size_t>(kMaxChunk) * H);
            const char* env_pds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
            peer_direct_signal = (env_pds != nullptr && std::atoi(env_pds) != 0);
            if (peer_direct_signal) {
                h_peer_res.alloc(static_cast<size_t>(kMaxChunk) * H);
                h_peer_flag.alloc(1);
                *h_peer_flag.get() = 0;
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_peer_res_dev0),
                                                            h_peer_res.get(), 0));
                GLIMMER_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_peer_flag_dev0),
                                                            h_peer_flag.get(), 0));
                d_peer_blk_fin.alloc(0);
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_peer_res_dev1),
                                                            h_peer_res.get(), 0));
                GLIMMER_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_peer_flag_dev1),
                                                            h_peer_flag.get(), 0));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            }
        }

        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaDeviceGetAttribute(&w.sm_major, cudaDevAttrComputeCapabilityMajor, d));
            GLIMMER_CUDA_CHECK(cudaDeviceGetAttribute(&w.sm_minor, cudaDevAttrComputeCapabilityMinor, d));
            GLIMMER_CUDA_CHECK(cudaDeviceGetAttribute(&w.sm_count, cudaDevAttrMultiProcessorCount, d));
            if (w.sm_major >= 8) {
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_q8t_async,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_q8_q8t_async,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
            }
            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            w.ev_emb_h2d.create(d, cudaEventDisableTiming);
            if (cublasCreate(&w.cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasCreate failed");
            }
            cublasSetStream(w.cublas, w.stream);
            if (cublasLtCreate(&w.lt) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasLtCreate failed");
            }
            auto track_alloc = [&](size_t& bucket, size_t before) {
                bucket += (w.alloc_bytes - before);
            };
            size_t b0 = w.alloc_bytes;
            w.lt_ws = w.alloc<uint8_t>(8 * 1024 * 1024);
            track_alloc(w.bytes_lt_ws, b0);

            b0 = w.alloc_bytes;
            w.d_pos     = w.alloc<int>(1);
            track_alloc(w.bytes_misc, b0);

            b0 = w.alloc_bytes;
            w.res       = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
            track_alloc(w.bytes_res, b0);

            b0 = w.alloc_bytes;
            w.x_norm    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
            track_alloc(w.bytes_x_norm, b0);

            // Lifetime-aliased activation arenas:
            // Arena A: {q, k, v, attn_gate, attn_out} during attention; {ffn_g == ffn_act} during FFN.
            // Arena B: {branch} during attention/FFN-down; {ffn_u} during FFN-up/SwiGLU; {df_ctx} during tap ingest.
            const size_t q_dim = static_cast<size_t>(cfg.n_head) * cfg.head_dim;
            w.arena_a_floats = static_cast<size_t>(kMaxChunk) *
                               std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            w.arena_b_floats = static_cast<size_t>(kMaxChunk) *
                               std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            b0 = w.alloc_bytes;
            float* arena_a = w.alloc<float>(w.arena_a_floats);
            track_alloc(w.bytes_arena_a, b0);
            b0 = w.alloc_bytes;
            float* arena_b = w.alloc<float>(w.arena_b_floats);
            track_alloc(w.bytes_arena_b, b0);
            w.q         = arena_a;
            w.k         = w.q + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v         = w.k + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.ffn_u     = arena_b;
            if (model.num_gpus == 2 && d != model.draft_device && model.df_cfg.enabled) {
                b0 = w.alloc_bytes;
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
                track_alloc(w.bytes_misc, b0);
            }

            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const size_t act_scratch = std::max({
                q8_blocks * 36u,
                static_cast<size_t>(kMaxChunk) * max_k * sizeof(__half)});
            b0 = w.alloc_bytes;
            uint8_t* shared_act = w.alloc<uint8_t>(act_scratch);
            track_alloc(w.bytes_shared_act, b0);
            w.q8_1       = shared_act;
            w.x_f16      = reinterpret_cast<__half*>(shared_act);
            // Dedicated non-overlapping 6-row staging buffer for Nemochonk DP4A so
            // nc_quant_bf16_to_act_img never overwrites BF16 inputs held in w.x_f16.
            b0 = w.alloc_bytes;
            w.nc_act_img = w.alloc<uint8_t>(
                6u * strata::nemochonk::nc_act_img_col_bytes(max_k));
            track_alloc(w.bytes_shared_act, b0);
            if (use_int8_pf) {
                const size_t pf_sc = strata::kernels::dense_i8_tc_prefill_scratch_bytes(kMaxChunk, max_k);
                if (pf_sc > 0) {
                    b0 = w.alloc_bytes;
                    w.pf_scratch = w.alloc<uint8_t>(pf_sc);
                    track_alloc(w.bytes_pf_scratch, b0);
                }
            }
            const bool need_kv_split = use_kv_split &&
                                       cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128;
            const size_t kv_part_o_need = need_kv_split
                ? (static_cast<size_t>(kMaxDraft) * cfg.n_head * DeviceWorkspace::kMaxKvSplits * cfg.head_dim)
                : 0u;
            // Tiled-N prefill scratch: GLIMMER_NC_DEQ_MIB=0 keeps full I*H*2 B; default 64 MiB (48 MiB in low_vram).
            const size_t full_deq_elems = static_cast<size_t>(I) * H;
            size_t target_deq_elems = full_deq_elems;
            if (const char* e_deq = std::getenv("GLIMMER_NC_DEQ_MIB")) {
                const int mib = std::atoi(e_deq);
                if (mib > 0) {
                    target_deq_elems = static_cast<size_t>(mib) * 1024u * 1024u / sizeof(__nv_bfloat16);
                }
            } else {
                const size_t default_mib = low_vram ? 48u : 64u;
                target_deq_elems = default_mib * 1024u * 1024u / sizeof(__nv_bfloat16);
            }
            w.nc_deq_elems = std::min(full_deq_elems, std::max(target_deq_elems, kv_part_o_need * 2u));
            b0 = w.alloc_bytes;
            w.nc_deq_scratch = w.alloc<__nv_bfloat16>(w.nc_deq_elems);
            track_alloc(w.bytes_nc_deq, b0);

            // KV cache for layers owned by this device
            w.cache_k.resize(cfg.n_layers, nullptr);
            w.cache_v.resize(cfg.n_layers, nullptr);
            w.cache_k8.resize(cfg.n_layers, nullptr);
            w.cache_v8.resize(cfg.n_layers, nullptr);
            w.vmm_k.resize(cfg.n_layers);
            w.vmm_v.resize(cfg.n_layers);
            const size_t row_bytes = (kv_mode == KvMode::Q8_0)
                                         ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                                     : (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)
                                         ? static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0))
                                         : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);
            b0 = w.alloc_bytes;
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (model.layers[l].device != d) continue;
                const bool is_full = (cfg.sw_pattern[l] == 0);
                const size_t base_cap = static_cast<size_t>(is_full ? slot_global_cap : slot_swa_cap);
                if (base_cap > std::numeric_limits<size_t>::max() / static_cast<size_t>(max_batch)) {
                    throw std::overflow_error("KV cache row count overflow on layer " + std::to_string(l));
                }
                size_t cap = base_cap * static_cast<size_t>(max_batch);
                if (is_full && static_cast<size_t>(max_ctx) > cap) {
                    cap = static_cast<size_t>(max_ctx);
                }
                if (row_bytes > 0 && cap > std::numeric_limits<size_t>::max() / row_bytes) {
                    throw std::overflow_error("KV cache byte size overflow on layer " + std::to_string(l));
                }
                const size_t total_bytes = cap * row_bytes;
                if (elastic && is_full) {
                    const size_t init_bytes = std::min<size_t>(cap, static_cast<size_t>(kv_init_tokens)) * row_bytes;
                    if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                        !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                        throw std::runtime_error("CUDA VMM elastic KV allocation failed on layer " + std::to_string(l));
                    }
                    w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                    void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                    void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                    if (kv_mode == KvMode::Fp16) {
                        w.cache_k[l] = static_cast<__half*>(pk);
                        w.cache_v[l] = static_cast<__half*>(pv);
                    } else {
                        w.cache_k8[l] = static_cast<int8_t*>(pk);
                        w.cache_v8[l] = static_cast<int8_t*>(pv);
                    }
                } else if (kv_mode == KvMode::Q8_0 || kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0) {
                    w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                    w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                } else {
                    const size_t elems = cap * static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
                    w.cache_k[l] = w.alloc<__half>(elems);
                    w.cache_v[l] = w.alloc<__half>(elems);
                }
            }
            track_alloc(w.bytes_target_kv, b0);
            if (max_batch > 1) {
                b0 = w.alloc_bytes;
                d_slot_pos[d]   = w.alloc<int>(kMaxDraft);
                d_slot_gbase[d] = w.alloc<size_t>(kMaxDraft);
                d_slot_sbase[d] = w.alloc<size_t>(kMaxDraft);
                track_alloc(w.bytes_misc, b0);
            }
            if (elastic) kv_mapped_tokens = std::min(max_ctx, kv_init_tokens);
            if (need_kv_split) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * cfg.n_head * DeviceWorkspace::kMaxKvSplits;
                w.kv_part_o_floats = n_ml * cfg.head_dim;
                // kv_part_o is strictly T<=16 while nc_deq_scratch is strictly T>16 (never live together).
                if (w.nc_deq_elems * sizeof(__nv_bfloat16) >= w.kv_part_o_floats * sizeof(float)) {
                    w.kv_part_o = reinterpret_cast<float*>(w.nc_deq_scratch);
                    w.kv_part_o_aliased = true;
                } else {
                    b0 = w.alloc_bytes;
                    w.kv_part_o = w.alloc<float>(w.kv_part_o_floats);
                    track_alloc(w.bytes_kv_part_o, b0);
                }
                b0 = w.alloc_bytes;
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
                track_alloc(w.bytes_misc, b0);
            }

            const bool is_tail  = (d == model.num_gpus - 1);
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            if (is_tail || is_draft) {
                const size_t logit_floats = static_cast<size_t>(kMaxDraft) * cfg.vocab_size;
                // w.res is dead after final layer's residual_rmsnorm (lm_head reads x_norm, ingest_draft_taps leaves res untouched).
                if (static_cast<size_t>(kMaxChunk) * H >= logit_floats) {
                    w.logits = w.res;
                    w.logits_aliased = true;
                } else {
                    b0 = w.alloc_bytes;
                    w.logits = w.alloc<float>(logit_floats);
                    track_alloc(w.bytes_logits, b0);
                }
            }
            if (is_tail) {
                b0 = w.alloc_bytes;
                w.argmax_ids = w.alloc<int32_t>(kMaxDraft);
                if (model.df_cfg.enabled && !is_draft) {
                    // Mirror buffers on tail_dev for k_verify_leviathan / verify_tokens_ze
                    w.df_cands  = w.alloc<kernels::DraftCand>(15 * 16);
                    w.df_cand_q = w.alloc<float>(15 * 16);
                    w.df_ids    = w.alloc<int32_t>(kMaxDraft);
                    w.df_accept = w.alloc<int32_t>(kMaxDraft);
                }
                track_alloc(w.bytes_misc, b0);
            }
            if (is_draft) {
                b0 = w.alloc_bytes;
                w.topk_part  = w.alloc<kernels::DraftCand>(15 * 16 * 16);
                w.topk_part_cnt = w.alloc<uint8_t>(15 * 16);
                track_alloc(w.bytes_misc, b0);
                {
                    const auto& dc = model.df_cfg;
                    b0 = w.alloc_bytes;
                    if (taps_bf16) {
                        w.taps_bf16 = w.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxChunk) * 5 * H);
                    } else {
                        w.taps = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5 * H);
                    }
                    track_alloc(w.bytes_taps, b0);
                    w.df_ctx   = w.branch; // aliases Arena B (non-overlapping with attention/FFN; k/v live in Arena A)
                    b0 = w.alloc_bytes;
                    w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664);
                    w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_mask_emb = w.alloc<float>(H);
                    w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_gate  = w.alloc<float>(15 * dc.selector_rank);
                    w.df_cands = w.alloc<kernels::DraftCand>(15 * 16);
                    w.df_cand_cnt = w.alloc<uint8_t>(15);
                    w.df_cand_q = w.alloc<float>(15 * 16);
                    w.df_ids   = w.alloc<int32_t>(kMaxDraft);
                    w.df_accept = w.alloc<int32_t>(kMaxDraft);
                    w.df_anchor = w.alloc<int32_t>(1);
                    w.df_d_kv_len = w.alloc<int>(1);
                    w.d_tree_pos = w.alloc<int32_t>(kMaxDraft);
                    w.d_tree_mask = w.alloc<uint16_t>(kMaxDraft);
                    w.d_tree_path = w.alloc<int32_t>(kMaxDraft);
                    track_alloc(w.bytes_draft_scratch, b0);
                    w.df_cache_k.resize(dc.n_layers, nullptr);
                    w.df_cache_v.resize(dc.n_layers, nullptr);
                    const int dcap = draft_kv_alloc_cap;
                    b0 = w.alloc_bytes;
                    for (int l = 0; l < dc.n_layers; ++l) {
                        const size_t elems = static_cast<size_t>(dcap) * dc.n_kv * dc.head_dim;
                        w.df_cache_k[l] = w.alloc<__half>(elems);
                        w.df_cache_v[l] = w.alloc<__half>(elems);
                    }
                    track_alloc(w.bytes_draft_kv, b0);
                }
            }
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        h_emb.alloc(static_cast<size_t>(kMaxChunk) * H);
        h_out_ids.alloc(static_cast<size_t>(kMaxDraft));
        h_out_acc.alloc(static_cast<size_t>(kMaxDraft));
        if (model.df_cfg.enabled) {
            const int32_t mask_tok = model.df_cfg.mask_id;
            model.dequant_embeddings_to_f32(&mask_tok, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ws[model.draft_device].df_mask_emb, h_emb.get(),
                                          static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        h_logits.resize(cfg.vocab_size);
        h_ids.resize(kMaxDraft);
        if (prof_ops && model.num_gpus == 1) {
            ev_op0.create(0);
            ev_op1.create(0);
        }
        if (vram_report) {
            print_vram_report();
        }
    }

    void print_vram_report() const {
        auto mib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
        for (int d = 0; d < model.num_gpus; ++d) {
            const auto& w = ws[d];
            const size_t draft_w = (model.df_cfg.enabled && d == model.draft_device) ? model.draft_weight_bytes : 0u;
            const size_t target_w = (model.vram_bytes[d] >= draft_w) ? (model.vram_bytes[d] - draft_w) : 0u;
            const size_t sel_host_b = (model.df_cfg.enabled && d == model.draft_device)
                ? ((model.sel_pred_host ? model.df_sel_pred.bytes : 0u) +
                   (model.sel_succ_host ? model.df_sel_succ.bytes : 0u))
                : 0u;
            const size_t sel_dev_b = (model.df_cfg.enabled && d == model.draft_device)
                ? ((model.sel_pred_host ? 0u : model.df_sel_pred.bytes) +
                   (model.sel_succ_host ? 0u : model.df_sel_succ.bytes))
                : 0u;
            const size_t total = model.vram_bytes[d] + w.alloc_bytes;
            std::fprintf(stderr, "[vram_report] dev=%d kMaxChunk=%d low_vram=%d taps_bf16=%d sel_host=%d\n",
                         d, kMaxChunk, low_vram ? 1 : 0, taps_bf16 ? 1 : 0, model.sel_on_host ? 1 : 0);
            std::fprintf(stderr, "[vram_report]   target_weights : %12zu B (%8.2f MiB)\n", target_w, mib(target_w));
            std::fprintf(stderr, "[vram_report]   draft_weights  : %12zu B (%8.2f MiB) [selectors: %.2f MiB host-mapped, %.2f MiB device]\n",
                         draft_w, mib(draft_w), mib(sel_host_b), mib(sel_dev_b));
            std::fprintf(stderr, "[vram_report]   target_kv      : %12zu B (%8.2f MiB)\n", w.bytes_target_kv, mib(w.bytes_target_kv));
            std::fprintf(stderr, "[vram_report]   draft_kv       : %12zu B (%8.2f MiB)\n", w.bytes_draft_kv, mib(w.bytes_draft_kv));
            std::fprintf(stderr, "[vram_report]   nc_deq_scratch : %12zu B (%8.2f MiB)\n", w.bytes_nc_deq, mib(w.bytes_nc_deq));
            std::fprintf(stderr, "[vram_report]   pf_scratch     : %12zu B (%8.2f MiB)\n", w.bytes_pf_scratch, mib(w.bytes_pf_scratch));
            std::fprintf(stderr, "[vram_report]   taps           : %12zu B (%8.2f MiB)\n", w.bytes_taps, mib(w.bytes_taps));
            std::fprintf(stderr, "[vram_report]   shared_act     : %12zu B (%8.2f MiB)\n", w.bytes_shared_act, mib(w.bytes_shared_act));
            std::fprintf(stderr, "[vram_report]   arena_a        : %12zu B (%8.2f MiB)\n", w.bytes_arena_a, mib(w.bytes_arena_a));
            std::fprintf(stderr, "[vram_report]   arena_b        : %12zu B (%8.2f MiB)\n", w.bytes_arena_b, mib(w.bytes_arena_b));
            std::fprintf(stderr, "[vram_report]   res            : %12zu B (%8.2f MiB)\n", w.bytes_res, mib(w.bytes_res));
            std::fprintf(stderr, "[vram_report]   x_norm         : %12zu B (%8.2f MiB)\n", w.bytes_x_norm, mib(w.bytes_x_norm));
            std::fprintf(stderr, "[vram_report]   logits         : %12zu B (%8.2f MiB)%s\n",
                         w.bytes_logits, mib(w.bytes_logits), w.logits_aliased ? " [aliased->res]" : "");
            std::fprintf(stderr, "[vram_report]   kv_part_o      : %12zu B (%8.2f MiB)%s\n",
                         w.bytes_kv_part_o, mib(w.bytes_kv_part_o), w.kv_part_o_aliased ? " [aliased->nc_deq]" : "");
            std::fprintf(stderr, "[vram_report]   draft_scratch  : %12zu B (%8.2f MiB)\n", w.bytes_draft_scratch, mib(w.bytes_draft_scratch));
            std::fprintf(stderr, "[vram_report]   lt_ws          : %12zu B (%8.2f MiB)\n", w.bytes_lt_ws, mib(w.bytes_lt_ws));
            std::fprintf(stderr, "[vram_report]   misc           : %12zu B (%8.2f MiB)\n", w.bytes_misc, mib(w.bytes_misc));
            std::fprintf(stderr, "[vram_report]   total_device   : %12zu B (%8.2f MiB, %.3f GiB)\n",
                         total, mib(total), static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    ~Impl() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
        }
        if (graph_t1) { cudaSetDevice(0); cudaGraphExecDestroy(graph_t1); graph_t1 = nullptr; }
        if (graph_t16) { cudaSetDevice(0); cudaGraphExecDestroy(graph_t16); graph_t16 = nullptr; }
        if (graph_draft) { cudaSetDevice(model.draft_device); cudaGraphExecDestroy(graph_draft); graph_draft = nullptr; }
        if (d_pen_rows || d_pen_ids || d_pen_cnts || d_pen_rep || d_pen_freq || d_pen_pres) {
            cudaSetDevice(model.num_gpus - 1);
            if (d_pen_rows) { cudaFree(d_pen_rows); d_pen_rows = nullptr; }
            if (d_pen_ids) { cudaFree(d_pen_ids); d_pen_ids = nullptr; }
            if (d_pen_cnts) { cudaFree(d_pen_cnts); d_pen_cnts = nullptr; }
            if (d_pen_rep) { cudaFree(d_pen_rep); d_pen_rep = nullptr; }
            if (d_pen_freq) { cudaFree(d_pen_freq); d_pen_freq = nullptr; }
            if (d_pen_pres) { cudaFree(d_pen_pres); d_pen_pres = nullptr; }
            pen_cap = 0;
        }
        ev_op0.reset();
        ev_op1.reset();
        ev_tap[0].reset();
        ev_tap[1].reset();
        ev_tap_done.reset();
        ev_draft_out.reset();
        ev_stage_h2d[0].reset();
        ev_stage_h2d[1].reset();
        ev_peer_done.reset();
        h_emb.reset();
        h_batch_logits.reset();
        h_batch_logits_cap = 0;
        h_out_ids.reset();
        h_out_acc.reset();
        h_stage_res.reset();
        d_peer_blk_fin.reset();
        h_peer_res.reset();
        h_peer_flag.reset();
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false) {
        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 &&
                               prof_op_cat >= 0 && prof_op_cat < 8 && T == prof_op_t_filter;
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
        project_inner(w, mat, x_f32, y_f32, T, reuse_q8_1);
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            op_stats[prof_op_cat].ms += ms;
            op_stats[prof_op_cat].calls += 1;
            op_stats[prof_op_cat].bytes += static_cast<double>(mat.bytes);
            if (mat.ggml_type >= 0 && mat.ggml_type < 64 && prof_op_cat != 7) {
                qtype_stats[mat.ggml_type].ms += ms;
                qtype_stats[mat.ggml_type].calls += 1;
                qtype_stats[mat.ggml_type].bytes += static_cast<double>(mat.bytes);
            }
        }
    }

    void project_inner(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                       int T, bool reuse_q8_1 = false) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.nc_img_valid = false;
            w.pf_q8_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        if (mat.ggml_type == 0 || mat.ggml_type == 1 || mat.ggml_type == 30) {
            // F32 / F16 / BF16 via cuBLAS
            const float alpha = 1.0f, beta = 0.0f;
            const void* a_ptr = mat.d_ptr;
            const void* b_ptr = x_f32;
            cudaDataType_t dt_a = ggml_to_cuda_dtype(mat.ggml_type);
            cudaDataType_t dt_b = CUDA_R_32F;
            if (mat.ggml_type == 1) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16F;
            } else if (mat.ggml_type == 30) {
                if (w.x_f16_fmt != ActBufFormat::Bf16) {
                    kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                        x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                    w.x_f16_fmt = ActBufFormat::Bf16;
                    w.q8_1_valid = false;
                }
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16BF;
            }
            auto st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, T, K, &alpha,
                         a_ptr, dt_a, K,
                         b_ptr, dt_b, K,
                         &beta, y_f32, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw CudaError("cublasGemmEx failed status=" + std::to_string(int(st)) +
                                " type=" + std::to_string(mat.ggml_type) +
                                " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        auto quantize_q8_chunks = [&](int n_cols) {
            const int64_t total = static_cast<int64_t>(K) * static_cast<int64_t>(n_cols);
            if (total <= 0 || total > static_cast<int64_t>(INT_MAX)) {
                throw std::overflow_error("Q8_1 activation count overflow");
            }
            const int n_total = static_cast<int>(total);
            const unsigned blocks = static_cast<unsigned>((static_cast<uint64_t>(n_total) + 255u) / 256u);
            kernels::k_quantize_q8_1<<<blocks, 256, 0, w.stream>>>(
                x_f32, static_cast<kernels::Q81BlockRaw*>(w.q8_1), n_total);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
        };

        const int tc16_bm_mode = runtime_flags.tc16_bm_mode;
        if (allow_tc16(w) && T >= 4 && T <= 16 && is_tc16_type(mat.ggml_type)) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (mat.ggml_type == 12 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                tc16::launch_tc16_q4k_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                             K, N, T, w.stream, 0, 0, runtime_flags.tc16_q4k_gm)) {
                return;
            }
            if (tc16_bm_mode != 16 &&
                tc16::launch_tc16_wide(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream,
                                       tc16_bm_mode, runtime_flags.tc16_q4k_gm)) {
                return;
            }
            if (mat.ggml_type == 12 &&
                tc16::launch_tc16_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 13 &&
                tc16::launch_tc16_q5k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 22 &&
                tc16::launch_tc16_iq2s(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if ((mat.ggml_type == 18 || mat.ggml_type == 21) &&
                tc16::launch_tc16_iq3(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 8 && mat.n_out <= 1024 && w.kv_part_o != nullptr &&
                tc16::launch_tc16_q8_0_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, K, N, T, w.stream)) {
                return;
            }
            if (tc16::launch_tc16_ext(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (strata::kernels::dense_i8_tc_type_ok(mat.ggml_type) &&
                strata::kernels::dense_i8_tc_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
        }

        if (allow_sm61_dp4a(w) && mat.ggml_type == 12 && (K & 255) == 0 &&
            (reinterpret_cast<std::uintptr_t>(mat.d_ptr) & 15u) == 0u &&
            T >= 2 && T <= 16) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (dp4a_sm61::launch_dp4a_t16_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if (allow_sm61_dp4a(w) && mat.ggml_type == 12 && (K & 255) == 0 &&
            (reinterpret_cast<std::uintptr_t>(mat.d_ptr) & 15u) == 0u &&
            T > 16) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (dp4a_sm61::launch_dp4a_prefill_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }

        // Prefill T > 16: BF16-TC dequant+cuBLAS is faster than dense_i8_tc_prefill_from_q8 (203ms vs 241ms on 5080)
        if (use_int8_pf && w.pf_scratch != nullptr && w.sm_major >= 8 && T > 16 &&
            strata::kernels::dense_i8_tc_type_ok(mat.ggml_type)) {
            const size_t sc_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(kMaxChunk, max_k);
            if (!w.pf_q8_valid) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                if (strata::kernels::dense_i8_tc_prefill_quantize_x(
                        reinterpret_cast<const uint16_t*>(w.x_f16), T, K, w.pf_scratch, sc_bytes, w.stream) ==
                    strata::kernels::DenseI8PrefillStatus::Submitted) {
                    w.pf_q8_valid = true;
                }
            }
            if (w.pf_q8_valid) {
                const auto st = strata::kernels::dense_i8_tc_prefill_from_q8(
                    w.pf_scratch, mat.ggml_type, mat.d_ptr, y_f32, T, N, K, N, 0.0f, w.stream);
                if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
            }
        }

        if (T > 16) {
            strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
            if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
                nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
                const bool use_bf16_pf = runtime_flags.bf16_prefill;
                const bool fp8_deq_ok = (mat.ggml_type == 8 || mat.ggml_type == 10 || mat.ggml_type == 11 ||
                                         mat.ggml_type == 12 || mat.ggml_type == 13 || mat.ggml_type == 14 ||
                                         mat.ggml_type == 16 || mat.ggml_type == 17 || mat.ggml_type == 18 ||
                                         mat.ggml_type == 19 || mat.ggml_type == 21 || mat.ggml_type == 22 ||
                                         mat.ggml_type == 23 || mat.ggml_type == 29 || mat.ggml_type == 42);
                const size_t fp8_cap = w.nc_deq_elems * 2u;
                if (!use_bf16_pf && allow_fp8_tc(w) && fp8_deq_ok && (K & 15) == 0 && (N & 15) == 0) {
                    const int max_tile_n = static_cast<int>(
                        std::min<size_t>(static_cast<size_t>(N), fp8_cap / static_cast<size_t>(K))) & ~15;
                    if (max_tile_n >= 16) {
                        const int n_tiles = (N + max_tile_n - 1) / max_tile_n;
                        const int tile_n = (n_tiles == 1)
                            ? N
                            : std::min(max_tile_n, ((N + n_tiles - 1) / n_tiles + 15) & ~15);
                        auto* a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.x_f16);
                        auto* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.nc_deq_scratch);
                        if (w.x_f16_fmt != ActBufFormat::Fp8) {
                            tc16::k_f32_to_fp8<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, a_fp8, T * K);
                            w.x_f16_fmt = ActBufFormat::Fp8;
                            w.q8_1_valid = false;
                        }
                        const size_t w_row_bytes = row_byte_size(static_cast<uint32_t>(mat.ggml_type), K);
                        bool fp8_ok = true;
                        for (int n0 = 0; n0 < N; n0 += tile_n) {
                            const int nt = std::min(tile_n, N - n0);
                            const uint8_t* w_src = static_cast<const uint8_t*>(mat.d_ptr) +
                                                   static_cast<size_t>(n0) * w_row_bytes;
                            strata::nemochonk::nc_dequant_to_fp8(
                                nc_qt, w_src, w_fp8, static_cast<int64_t>(nt) * K, w.stream);
                            if (!tc16::fp8_lt_gemm(w.lt, w.lt_ws, w.bytes_lt_ws, w_fp8, a_fp8,
                                                   y_f32 + n0, T, nt, K, w.stream, N)) {
                                fp8_ok = false;
                                break;
                            }
                        }
                        if (fp8_ok) return;
                    }
                }
                const bool has_bf16_tc = strata::nemochonk::nc_device_has_bf16_tc(w.dev);
                const bool fp32_pf = strata::nemochonk::nc_use_fp32_prefill(w.dev);
                const size_t act_need = has_bf16_tc
                    ? 0u
                    : (fp32_pf ? 2u * static_cast<size_t>(T) * K : static_cast<size_t>(T) * K);
                const size_t w_cap_elems = (w.nc_deq_elems > act_need)
                    ? (fp32_pf ? (w.nc_deq_elems - act_need) / 2u : (w.nc_deq_elems - act_need))
                    : 0u;
                const int raw_max_tile = static_cast<int>(
                    std::min<size_t>(static_cast<size_t>(N), w_cap_elems / static_cast<size_t>(K)));
                const bool tiled_ok = (raw_max_tile >= N) || (raw_max_tile >= 16 && fp8_deq_ok);
                // Guard on nc_dequant_supported so types without a dequant kernel (e.g. Q4_0)
                // fall through to the 6-row tiled DP4A path instead of passing M>6 to nc_act_img.
                if (nc_dequant_supported(nc_qt) && tiled_ok) {
                    const int eff_max = (raw_max_tile >= N) ? N : (raw_max_tile & ~15);
                    const int n_tiles = (N + eff_max - 1) / eff_max;
                    const int tile_n = (n_tiles == 1)
                        ? N
                        : std::min(eff_max, ((N + n_tiles - 1) / n_tiles + 15) & ~15);
                    auto* nc_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
                    if (w.x_f16_fmt != ActBufFormat::Bf16) {
                        kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, nc_bf16, T * K);
                        w.x_f16_fmt = ActBufFormat::Bf16;
                        w.q8_1_valid = false;
                    }
                    const size_t w_row_bytes = (n_tiles > 1)
                        ? row_byte_size(static_cast<uint32_t>(mat.ggml_type), K) : 0u;
                    for (int n0 = 0; n0 < N; n0 += tile_n) {
                        const int nt = std::min(tile_n, N - n0);
                        strata::nemochonk::NcLinearWeight nc_w;
                        nc_w.qtype = nc_qt;
                        nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr) + static_cast<size_t>(n0) * w_row_bytes;
                        nc_w.N     = nt;
                        nc_w.K     = K;
                        strata::nemochonk::nc_kquant_linear_f32(
                            w.cublas, nc_bf16, nullptr, nc_w, y_f32 + n0, T,
                            w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems, N);
                    }
                    return;
                }
            }
        }

        // Decode / verify T <= 16: strata_kernels (8-col MMVQ) for supported IQ/native types
        const bool native_ok = is_native_mmvq_type(mat.ggml_type);
        if (native_ok && T <= 8) {
            if (!w.q8_1_valid) {
                strata::kernels::native_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (is_iq_type(mat.ggml_type)) {
                strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
            strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (native_ok && T <= 16) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int nt = std::min(8, T - t0);
                const void* qt = static_cast<const uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes;
                float* yt = y_f32 + static_cast<size_t>(t0) * N;
                if (is_iq_type(mat.ggml_type)) {
                    strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
                } else {
                    strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
                }
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            }
            return;
        }

        // Nemochonk roofline DP4A fallback for all remaining GGUF types (IQ1_S/M, IQ2_XXS/XS, Q2_K, Q4_1, Q5_1, MXFP4)
        strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
        if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
            nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
            auto* nc_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            strata::nemochonk::NcLinearWeight nc_w;
            nc_w.qtype = nc_qt;
            nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr);
            nc_w.N     = N;
            nc_w.K     = K;
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, nc_bf16, T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            if (T <= 6) {
                if (!w.nc_img_valid) {
                    strata::nemochonk::nc_quant_bf16_to_act_img(nc_bf16, w.nc_act_img, T, K, w.stream);
                    w.nc_img_valid = true;
                }
                strata::nemochonk::nc_kquant_linear_f32(
                    w.cublas, nc_bf16, w.nc_act_img, nc_w, y_f32,
                    T, w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems);
            } else {
                // w.nc_act_img holds 6 rows; quantize and consume each slice immediately.
                w.nc_img_valid = false;
                for (int t0 = 0; t0 < T; t0 += 6) {
                    const int nt = std::min(6, T - t0);
                    strata::nemochonk::nc_quant_bf16_to_act_img(
                        nc_bf16 + static_cast<size_t>(t0) * K, w.nc_act_img, nt, K, w.stream);
                    strata::nemochonk::nc_kquant_linear_f32(
                        w.cublas,
                        nc_bf16 + static_cast<size_t>(t0) * K,
                        w.nc_act_img,
                        nc_w,
                        y_f32 + static_cast<size_t>(t0) * N,
                        nt, w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems);
                }
            }
            return;
        }

        // Slice by 8 tokens (STRATA_VERIFY_MAX_T) fallback
        if (!w.q8_1_valid) {
            quantize_q8_chunks(T);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            const void* qt = static_cast<const uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes;
            float* yt = y_f32 + static_cast<size_t>(t0) * N;
            if (is_iq_type(mat.ggml_type)) {
                strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
            } else {
                strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
        }
    }

    void forward_target_body(int T, bool compute_logits, bool capture_taps, int pos0 = -1) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::launch_rmsnorm(
            ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, T, H, cfg.rms_eps, ws[0].stream);

        // Tap layer indices (0-based): dflash.target_layers are 1-based [2, 14, 26, 38, 50] -> post-layer 1, 13, 25, 37, 49
        int tap_idx = 0;

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const int n_floats = T * H;
                const size_t bytes = static_cast<size_t>(n_floats) * sizeof(float);
                if (peer_direct_signal && d_peer_res_dev0 && d_peer_res_dev1) {
                    const uint32_t seq = ++peer_seq;
                    const int n4 = n_floats >> 2;
                    int blocks = ((n4 > 0 ? n4 : n_floats) + 255) / 256;
                    if (blocks < 1) blocks = 1;
                    if (blocks > 32) blocks = 32;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    if (peer_done_pending) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_peer_done.get(), 0));
                        peer_done_pending = false;
                    }
                    kernels::k_peer_copy_and_signal<<<blocks, 256, 0, ws[0].stream>>>(
                        ws[0].res, d_peer_res_dev0, n_floats, d_peer_blk_fin.get(), d_peer_flag_dev0, seq);
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    kernels::k_wait_flag_ge<<<1, 1, 0, ws[1].stream>>>(d_peer_flag_dev1, seq);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, d_peer_res_dev1, bytes,
                                                       cudaMemcpyDeviceToDevice, ws[1].stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_peer_done.get(), ws[1].stream));
                    peer_done_pending = true;
                    kernels::launch_rmsnorm(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, ws[1].stream);
                } else {
                    // Pipeline transfer via pinned host staging (safe under Windows WDDM peer=0).
                    // Wait for the previous H2D read from h_stage_res before overwriting it.
                    if (stage_h2d_pending) {
                        if (stage_h2d_dev != 1) {
                            GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                        }
                        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), ws[0].res, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    try {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res.get(), bytes, cudaMemcpyHostToDevice, ws[1].stream));
                        GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[1].get(), ws[1].stream));
                        stage_h2d_dev = 1;
                        stage_h2d_pending = true;
                    } catch (...) {
                        (void)cudaSetDevice(1);
                        (void)cudaStreamSynchronize(ws[1].stream);
                        stage_h2d_pending = false;
                        throw;
                    }
                    kernels::launch_rmsnorm(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, ws[1].stream);
                }
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            // Skip unread final-layer attention output and FFN on non-final prefill chunks.
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];
            if (last_layer && !compute_logits && !is_tap_layer) {
                project(w, lw.wk, w.x_norm, w.k, T, false);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                const bool use_rope = (cfg.sw_pattern[l] != 0);
                const int kv_cap = use_rope ? target_swa_ring_cap : 0;
                if (kv_mode == KvMode::Q8_0) {
                    kernels::k_qk_norm_rope_kv8<<<dim3(cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                        nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k8[l], w.cache_v8[l], w.d_pos,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                } else if (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0) {
                    auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                    auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                    if (kv_mode == KvMode::Q5_0) {
                        kernels::k_qk_norm_rope_kvq<true><<<dim3(cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                            nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                            cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    } else {
                        kernels::k_qk_norm_rope_kvq<false><<<dim3(cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                            nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                            cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    }
                } else {
                    kernels::k_qk_norm_rope_kv<<<dim3(cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                        nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                }
                break;
            }
            // Q, K, V, Gate (reuse x_norm quantization; fuse uniform Q4_K into 1 launch when T in 4..16 on sm_80+)
            prof_op_cat = 0;
            if (allow_tc16(w) && T >= 4 && T <= 16 &&
                lw.wq.ggml_type == 12 && lw.wk.ggml_type == 12 &&
                lw.wv.ggml_type == 12 && lw.wgate.ggml_type == 12) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                const int n_total = lw.wq.n_in * T;
                kernels::k_quantize_q8_1<<<static_cast<unsigned>((static_cast<size_t>(n_total) + 255u) / 256u), 256, 0, w.stream>>>(
                    w.x_norm, static_cast<kernels::Q81BlockRaw*>(w.q8_1), n_total);
                w.q8_1_valid = true;
                w.nc_img_valid = false;
                w.pf_q8_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                if (!tc16::launch_tc16_q4k_multi(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wk, w.x_norm, w.k, T, true);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wk.bytes + lw.wv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms;
                    op_stats[0].calls += 4;
                    op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms;
                    qtype_stats[12].calls += 4;
                    qtype_stats[12].bytes += btot;
                }
            } else {
                project(w, lw.wq, w.x_norm, w.q, T, false);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            const bool time_attn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_attn) cudaEventRecord(ev_op0.get(), w.stream);
            const bool fuse_q8_epi = runtime_flags.fuse_q8_epi;
            const bool wo_q8 = will_consume_q8_1(w, lw.wo, T);
            const bool can_fuse_wo = fuse_q8_epi && wo_q8 && T <= 16 && ((q_dim & 31) == 0);
            bool did_fuse_s2_gate = false;
            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            if (kv_mode == KvMode::Q8_0) {
                kernels::k_qk_norm_rope_kv8<<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);

                if (w.sm_major >= 8 && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const bool pf_q8_q8tile = runtime_flags.pf_q8_q8tile;
                    if (pf_q8_q8tile) {
                        kernels::k_gqa_flash_tc_prefill_q8_q8t_async<<<dim3((T + 7) / 8, cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_q8<<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_prefill_q8<<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const bool use_tc = use_kv_tc_split && w.sm_major >= 8 && T >= 4;
                    const int base_s16 = (kv_splits_t16 > 0)
                        ? kv_splits_t16
                        : (use_tc && w.sm_count > 0
                               ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                      w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                               : 32);
                    const int splits = (T == 1) ? kv_splits_t1 : ((sw_win > 0 && sw_win <= 2048) ? std::min(base_s16, 16) : base_s16); // fixed per CUDA Graph (T=1, T=16)
                    if (use_tc) {
                        const dim3 g1(cfg.n_kv, (T + 7) / 8, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_q8_tc_split_s1<8, true><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k8[l], w.cache_v8[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_q8_tc_split_s1<8, false><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k8[l], w.cache_v8[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    } else {
                        const dim3 g1(cfg.n_kv, (T + 1) / 2, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_q8_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k8[l], w.cache_v8[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k8[l], w.cache_v8[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    }
                    if (use_fuse_s2_gate && can_fuse_wo) {
                        kernels::k_gqa_attention_split_s2_gate_q8_1<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_gate,
                            reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), cfg.n_head, splits);
                        w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                        did_fuse_s2_gate = true;
                    } else {
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            cfg.n_head, cfg.head_dim, splits);
                    }
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
            } else if (kv_mode == KvMode::Q5_0) {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                kernels::k_qk_norm_rope_kvq<true><<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                if (w.sm_major >= 8 && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    if (runtime_flags.kvq_tc_split && runtime_flags.pf_kvq_q8tile) {
                        kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<true><<<dim3((T + 7) / 8, cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_kvq<true><<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const bool use_tc = use_kv_tc_split && runtime_flags.kvq_tc_split && w.sm_major >= 8 && T >= 4;
                    const int base_s16 = (kv_splits_t16 > 0)
                        ? kv_splits_t16
                        : (use_tc && w.sm_count > 0
                               ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                      w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                               : 32);
                    const int splits = (T == 1) ? kv_splits_t1 : ((sw_win > 0 && sw_win <= 2048) ? std::min(base_s16, 16) : base_s16);
                    if (use_tc) {
                        const dim3 g1(cfg.n_kv, (T + 7) / 8, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, true><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, false><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    } else {
                        const dim3 g1(cfg.n_kv, (T + 1) / 2, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_split_s1<true, 2, true><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    }
                    if (runtime_flags.kvq_fuse_s2_gate && use_fuse_s2_gate && can_fuse_wo) {
                        kernels::k_gqa_attention_split_s2_gate_q8_1<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_gate,
                            reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), cfg.n_head, splits);
                        w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                        did_fuse_s2_gate = true;
                    } else {
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            cfg.n_head, cfg.head_dim, splits);
                    }
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
            } else if (kv_mode == KvMode::Q4_0) {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                kernels::k_qk_norm_rope_kvq<false><<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                if (w.sm_major >= 8 && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const bool pf_kvq_q8tile = runtime_flags.pf_kvq_q8tile;
                    if (pf_kvq_q8tile) {
                        kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<false><<<dim3((T + 7) / 8, cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_kvq<false><<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const bool use_tc = use_kv_tc_split && runtime_flags.kvq_tc_split && w.sm_major >= 8 && T >= 4;
                    const int base_s16 = (kv_splits_t16 > 0)
                        ? kv_splits_t16
                        : (use_tc && w.sm_count > 0
                               ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                      w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                               : 32);
                    const int splits = (T == 1) ? kv_splits_t1 : ((sw_win > 0 && sw_win <= 2048) ? std::min(base_s16, 16) : base_s16);
                    if (use_tc) {
                        const dim3 g1(cfg.n_kv, (T + 7) / 8, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, true><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, false><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    } else {
                        const dim3 g1(cfg.n_kv, (T + 1) / 2, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_split_s1<false, 2, true><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    }
                    if (runtime_flags.kvq_fuse_s2_gate && use_fuse_s2_gate && can_fuse_wo) {
                        kernels::k_gqa_attention_split_s2_gate_q8_1<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_gate,
                            reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), cfg.n_head, splits);
                        w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                        did_fuse_s2_gate = true;
                    } else {
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            cfg.n_head, cfg.head_dim, splits);
                    }
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
            } else {
                kernels::k_qk_norm_rope_kv<<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap,
                    true, tree_active ? w.d_tree_pos : nullptr);

                if (T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    if (w.sm_major >= 8) {
                        const bool pf_q8tile = runtime_flags.pf_q8tile;
                        if (pf_q8tile) {
                            kernels::k_gqa_flash_tc_prefill_q8t_async<<<dim3((T + 7) / 8, cfg.n_kv), 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                        } else {
                            kernels::k_gqa_flash_tc_prefill<<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                        }
                    } else {
                        kernels::k_gqa_flash_prefill<<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const bool use_tc = use_kv_tc_split && !tree_active && w.sm_major >= 8 && T >= 4;
                    const int base_s16 = (kv_splits_t16 > 0)
                        ? kv_splits_t16
                        : (use_tc && w.sm_count > 0
                               ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                      w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                               : 32);
                    const int splits = (T == 1) ? kv_splits_t1 : ((sw_win > 0 && sw_win <= 2048) ? std::min(base_s16, 16) : base_s16);
                    if (use_tc) {
                        const dim3 g1(cfg.n_kv, (T + 7) / 8, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_fp16_tc_split_s1<8, true><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_fp16_tc_split_s1<8, false><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    } else {
                        const dim3 g1(cfg.n_kv, (T + 1) / 2, splits);
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_fp16_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits,
                                tree_active ? w.d_tree_pos : nullptr, tree_active ? w.d_tree_mask : nullptr);
                        } else {
                            kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l],
                                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits,
                                tree_active ? w.d_tree_pos : nullptr, tree_active ? w.d_tree_mask : nullptr);
                        }
                    }
                    if (use_fuse_s2_gate && can_fuse_wo) {
                        kernels::k_gqa_attention_split_s2_gate_q8_1<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_gate,
                            reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), cfg.n_head, splits);
                        w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                        did_fuse_s2_gate = true;
                    } else {
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            cfg.n_head, cfg.head_dim, splits);
                    }
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
            }

            if (!did_fuse_s2_gate) {
                if (can_fuse_wo) {
                    kernels::k_attn_gate_quant_q8_1<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(
                        w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim);
                    w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
                }
            }
            if (time_attn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, T, can_fuse_wo);

            kernels::launch_residual_rmsnorm(
                w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm, T, H, cfg.rms_eps, w.stream);

            // FFN: gate, up, SwiGLU (in-place into ffn_g == ffn_act), down
            const bool fuse_q8_epi_ffn = runtime_flags.fuse_q8_epi;
            const bool dn_q8 = will_consume_q8_1(w, lw.wffn_down, T);
            const bool can_fuse_dn = fuse_q8_epi_ffn && dn_q8 && T <= 16 && ((I & 31) == 0);
            bool did_fuse_ffn_gu = false;
            if (use_fuse_ffn_gu && can_fuse_dn && allow_tc16(w) &&
                T >= 4 && T <= 16 && lw.wffn_gate.ggml_type == 12 && lw.wffn_up.ggml_type == 12 &&
                ((H & 255) == 0) && ((I & 31) == 0)) {
                const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
                const int n_total = H * T;
                // Stage input Q8_1 into unused w.ffn_g (never alias input & output w.q8_1 across CTAs).
                kernels::k_quantize_q8_1<<<static_cast<unsigned>((static_cast<size_t>(n_total) + 255u) / 256u), 256, 0, w.stream>>>(
                    w.x_norm, reinterpret_cast<kernels::Q81BlockRaw*>(w.ffn_g), n_total);
                if (tc16::launch_tc16_q4k_ffn_gu_swiglu_q8_1(
                        lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.ffn_g, w.q8_1,
                        H, I, T, w.stream)) {
                    w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                    did_fuse_ffn_gu = true;
                    if (time_gu) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                        op_stats[3].ms += ms;
                        op_stats[3].calls += 2;
                        op_stats[3].bytes += btot;
                        qtype_stats[12].ms += ms;
                        qtype_stats[12].calls += 2;
                        qtype_stats[12].bytes += btot;
                    }
                }
            }
            if (!did_fuse_ffn_gu) {
                prof_op_cat = 3;
                project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, false);
                project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true);
                if (can_fuse_dn) {
                    kernels::k_swiglu_quant_q8_1<<<(T * I + 255) / 256, 256, 0, w.stream>>>(
                        w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * I, /*write_f32=*/false);
                    w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::k_swiglu_inplace<<<(((T * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, T * I);
                }
            }
            prof_op_cat = 4;
            project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_fuse_dn);
            prof_op_cat = -1;

            const bool last = (l == cfg.n_layers - 1);
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last ? model.output_norm.d_ptr
                                       : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            kernels::launch_residual_rmsnorm(
                w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm, T, H, cfg.rms_eps, w.stream);

            if (capture_taps && model.df_cfg.enabled &&
                tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                (l + 1) == model.df_cfg.target_layers[tap_idx]) {
                auto& tw = ws[model.draft_device];
                const dim3 strided_grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(T));
                if (d == model.draft_device) {
                    if (taps_bf16) {
                        kernels::k_f32_to_bf16_strided<<<strided_grid, 256, 0, w.stream>>>(
                            w.res, tw.taps_bf16 + tap_idx * H, T, H, static_cast<size_t>(5) * H);
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                            tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                            w.res, static_cast<size_t>(H) * sizeof(float),
                            static_cast<size_t>(H) * sizeof(float), T,
                            cudaMemcpyDeviceToDevice, w.stream));
                    }
                } else if (tap_pinned) {
                    // Opt-in pinned-host bounce avoids the ~49 ms P2P DMA stall observed on
                    // dual TITAN Xp (sm_61 NODE, driver 580.196.07). Handles both BF16 and FP32 taps
                    // and either draft_device (0 or tail).
                    if (stage_h2d_pending) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    if (taps_bf16) {
                        auto* stage_bf16 = reinterpret_cast<__nv_bfloat16*>(w.tap_stage);
                        const size_t bytes = static_cast<size_t>(T) * H * sizeof(__nv_bfloat16);
                        kernels::k_f32_to_bf16<<<(T * H + 255) / 256, 256, 0, w.stream>>>(
                            w.res, stage_bf16, T * H);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            h_stage_res.get(), stage_bf16, bytes,
                            cudaMemcpyDeviceToHost, w.stream));
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                        try {
                            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                                tw.taps_bf16 + tap_idx * H, 5ULL * H * sizeof(__nv_bfloat16),
                                h_stage_res.get(), static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                                static_cast<size_t>(H) * sizeof(__nv_bfloat16), T,
                                cudaMemcpyHostToDevice, tw.stream));
                            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.draft_device].get(), tw.stream));
                            stage_h2d_dev = model.draft_device;
                            stage_h2d_pending = true;
                        } catch (...) {
                            (void)cudaSetDevice(model.draft_device);
                            (void)cudaStreamSynchronize(tw.stream);
                            stage_h2d_pending = false;
                            throw;
                        }
                    } else {
                        const size_t bytes = static_cast<size_t>(T) * H * sizeof(float);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            h_stage_res.get(), w.res, bytes,
                            cudaMemcpyDeviceToHost, w.stream));
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                        try {
                            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                                tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                                h_stage_res.get(), static_cast<size_t>(H) * sizeof(float),
                                static_cast<size_t>(H) * sizeof(float), T,
                                cudaMemcpyHostToDevice, tw.stream));
                            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.draft_device].get(), tw.stream));
                            stage_h2d_dev = model.draft_device;
                            stage_h2d_pending = true;
                        } catch (...) {
                            (void)cudaSetDevice(model.draft_device);
                            (void)cudaStreamSynchronize(tw.stream);
                            stage_h2d_pending = false;
                            throw;
                        }
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done.get(), 0));
                    }
                    if (taps_bf16) {
                        auto* stage_bf16 = reinterpret_cast<__nv_bfloat16*>(w.tap_stage);
                        kernels::k_f32_to_bf16<<<(T * H + 255) / 256, 256, 0, w.stream>>>(
                            w.res, stage_bf16, T * H);
                        GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                        GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                            tw.taps_bf16 + tap_idx * H, 5ULL * H * sizeof(__nv_bfloat16),
                            stage_bf16, static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                            static_cast<size_t>(H) * sizeof(__nv_bfloat16), T,
                            cudaMemcpyDefault, tw.stream));
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            w.tap_stage, w.res, static_cast<size_t>(T) * H * sizeof(float),
                            cudaMemcpyDeviceToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                        GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                            tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                            w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                            static_cast<size_t>(H) * sizeof(float), T,
                            cudaMemcpyDefault, tw.stream));
                    }
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done.get(), tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            auto& w = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const bool all_logits = (capture_taps && T <= kMaxDraft);
            const int logit_rows = all_logits ? T : 1;
            const float* logit_x = w.x_norm + (all_logits ? 0 : static_cast<size_t>(T - 1) * H);
            prof_op_cat = 5;
            project(w, model.output_weight, logit_x, w.logits, logit_rows, false);
            prof_op_cat = -1;
            kernels::k_softcap_scale<<<(logit_rows * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                w.logits, logit_rows * cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0, bool compute_logits, bool capture_taps) {
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32,
                                           static_cast<size_t>(T) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        note_target_kv_write(pos0, T);
        forward_target_body(T, compute_logits, capture_taps, pos0);
    }

    void shift_kv_for_slot(int slot, int sign) {
        if (slot == 0) return;
        const auto& cfg = model.cfg;
        const size_t row_bytes_q8 = static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim));
        const size_t row_elems_f16 = static_cast<size_t>(cfg.n_kv) * cfg.head_dim;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int d = model.layers[l].device;
            const bool is_full = (cfg.sw_pattern[l] == 0);
            const size_t rows = static_cast<size_t>(slot) *
                                static_cast<size_t>(is_full ? slot_global_cap : slot_swa_cap);
            if (kv_mode == KvMode::Q8_0) {
                const ptrdiff_t delta = static_cast<ptrdiff_t>(rows * row_bytes_q8) * sign;
                ws[d].cache_k8[l] += delta;
                ws[d].cache_v8[l] += delta;
            } else {
                const ptrdiff_t delta = static_cast<ptrdiff_t>(rows * row_elems_f16) * sign;
                ws[d].cache_k[l] += delta;
                ws[d].cache_v[l] += delta;
            }
        }
    }

    void forward_target(const int32_t* token_ids, int T, int pos0, bool compute_logits, bool capture_taps,
                        bool allow_graph = true) {
        const int H = model.cfg.n_embd;
        wait_h_emb();
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(),
                                           static_cast<size_t>(T) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
        h_emb_busy = true;
        h_emb_busy_dev = 0;
        note_target_kv_write(pos0, T);

        if (allow_graph && !prof_ops_active && model.num_gpus == 1 && T == 1 && compute_logits && !capture_taps) {
            if (run_or_capture_graph(0, ws[0].stream, graph_t1, graph_t1_tried, [&]() {
                    forward_target_body(1, true, false);
                })) {
                return;
            }
        }
        if (allow_graph && !tree_active && !prof_ops_active && model.num_gpus == 1 && T == 16 && compute_logits && capture_taps) {
            if (run_or_capture_graph(0, ws[0].stream, graph_t16, graph_t16_tried, [&]() {
                    forward_target_body(16, true, true);
                })) {
                return;
            }
        }
        forward_target_body(T, compute_logits, capture_taps, pos0);
    }

    // One-step multi-slot decode across B <= kMaxDraft active sequences.
    void forward_batch_step(const int32_t* tok_ids, const int* positions, const int* slot_ids,
                            const SampleOptions* const* opts, std::mt19937_64* const* rngs,
                            const std::vector<int32_t>* const* pen_hists,
                            int B, int32_t* out_next) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        wait_h_emb();
        model.dequant_embeddings_to_f32(tok_ids, B, h_emb.get(), true);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(),
                                           static_cast<size_t>(B) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
        h_emb_busy = true;
        h_emb_busy_dev = 0;

        std::vector<size_t> h_gbase(B), h_sbase(B);
        int max_p = 0;
        for (int r = 0; r < B; ++r) {
            h_gbase[r] = static_cast<size_t>(slot_ids[r]) * static_cast<size_t>(slot_global_cap);
            h_sbase[r] = static_cast<size_t>(slot_ids[r]) * static_cast<size_t>(slot_swa_cap);
            if (positions[r] > max_p) max_p = positions[r];
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_slot_pos[d], positions, B * sizeof(int),
                                               cudaMemcpyHostToDevice, ws[d].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_slot_gbase[d], h_gbase.data(), B * sizeof(size_t),
                                               cudaMemcpyHostToDevice, ws[d].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_slot_sbase[d], h_sbase.data(), B * sizeof(size_t),
                                               cudaMemcpyHostToDevice, ws[d].stream));
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::launch_rmsnorm(ws[0].res, model.layers[0].attn_norm.d_ptr,
                                ws[0].x_norm, B, H, cfg.rms_eps, ws[0].stream);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const int n_floats = B * H;
                const size_t bytes = static_cast<size_t>(n_floats) * sizeof(float);
                if (peer_direct_signal && d_peer_res_dev0 && d_peer_res_dev1) {
                    const uint32_t seq = ++peer_seq;
                    const int n4 = n_floats >> 2;
                    int blocks = ((n4 > 0 ? n4 : n_floats) + 255) / 256;
                    if (blocks < 1) blocks = 1;
                    if (blocks > 32) blocks = 32;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    if (peer_done_pending) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_peer_done.get(), 0));
                        peer_done_pending = false;
                    }
                    kernels::k_peer_copy_and_signal<<<blocks, 256, 0, ws[0].stream>>>(
                        ws[0].res, d_peer_res_dev0, n_floats, d_peer_blk_fin.get(), d_peer_flag_dev0, seq);
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    kernels::k_wait_flag_ge<<<1, 1, 0, ws[1].stream>>>(d_peer_flag_dev1, seq);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, d_peer_res_dev1, bytes,
                                                       cudaMemcpyDeviceToDevice, ws[1].stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_peer_done.get(), ws[1].stream));
                    peer_done_pending = true;
                } else {
                    if (stage_h2d_pending) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), ws[0].res, bytes,
                                                       cudaMemcpyDeviceToHost, ws[0].stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res.get(), bytes,
                                                       cudaMemcpyHostToDevice, ws[1].stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[1].get(), ws[1].stream));
                    stage_h2d_dev = 1;
                    stage_h2d_pending = true;
                }
                kernels::launch_rmsnorm(ws[1].res, lw.attn_norm.d_ptr,
                                        ws[1].x_norm, B, H, cfg.rms_eps, ws[1].stream);
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            if (allow_tc16(w) && B >= 4 && B <= 16 &&
                lw.wq.ggml_type == 12 && lw.wk.ggml_type == 12 &&
                lw.wv.ggml_type == 12 && lw.wgate.ggml_type == 12) {
                const int n_total = lw.wq.n_in * B;
                kernels::k_quantize_q8_1<<<static_cast<unsigned>((static_cast<size_t>(n_total) + 255u) / 256u), 256, 0, w.stream>>>(
                    w.x_norm, static_cast<kernels::Q81BlockRaw*>(w.q8_1), n_total);
                w.q8_1_valid = true;
                w.nc_img_valid = false;
                w.pf_q8_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                if (!tc16::launch_tc16_q4k_multi(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, B, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, B, true);
                    project(w, lw.wk, w.x_norm, w.k, B, true);
                    project(w, lw.wv, w.x_norm, w.v, B, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true);
                }
            } else {
                project(w, lw.wq, w.x_norm, w.q, B, false);
                project(w, lw.wk, w.x_norm, w.k, B, true);
                project(w, lw.wv, w.x_norm, w.v, B, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true);
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const size_t* d_base = use_rope ? d_slot_sbase[d] : d_slot_gbase[d];
            const int eff_len = (sw_win > 0) ? std::min(max_p + 1, sw_win) : (max_p + 1);
            const int swa_sp_b = (kv_splits_t16 > 0) ? std::min(kv_splits_t16, 16) : 16;
            const int max_sp_b = (sw_win > 0 && sw_win <= 2048)
                                     ? swa_sp_b
                                     : std::min(kv_splits_t1, DeviceWorkspace::kMaxKvSplits);
            const int splits = std::max(1, std::min(max_sp_b, (eff_len + 127) / 128));
            const bool do_split = use_kv_split && w.kv_part_o != nullptr &&
                                  eff_len >= 128 && splits > 1 && B >= 1 && B <= kMaxDraft &&
                                  cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128;

            if (kv_mode == KvMode::Q8_0) {
                kernels::k_qk_norm_rope_kv8_batch<<<dim3(cfg.n_head + cfg.n_kv, B), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], d_slot_pos[d], d_base,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                if (do_split) {
                    const dim3 g1(cfg.n_kv, B, splits);
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q8_batch_split_s1<true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            d_slot_pos[d], d_base, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q8_batch_split_s1<false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            d_slot_pos[d], d_base, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, splits);
                    }
                    kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, B), 128, 0, w.stream>>>(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        cfg.n_head, cfg.head_dim, splits);
                } else {
                    kernels::k_gqa_attention_q8_batch_w<<<dim3(cfg.n_head, B), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        d_slot_pos[d], d_base, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                }
            } else {
                kernels::k_qk_norm_rope_kv_batch<<<dim3(cfg.n_head + cfg.n_kv, B), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], d_slot_pos[d], d_base,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                if (do_split) {
                    const dim3 g1(cfg.n_kv, B, splits);
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_fp16_batch_split_s1<true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            d_slot_pos[d], d_base, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_fp16_batch_split_s1<false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            d_slot_pos[d], d_base, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, splits);
                    }
                    kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, B), 128, 0, w.stream>>>(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        cfg.n_head, cfg.head_dim, splits);
                } else {
                    kernels::k_gqa_attention_fp16_batch_w<<<dim3(cfg.n_head, B), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        d_slot_pos[d], d_base, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                }
            }

            const bool fuse_q8_epi = runtime_flags.fuse_q8_epi;
            const bool can_fuse_wo = fuse_q8_epi && will_consume_q8_1(w, lw.wo, B) && ((q_dim & 31) == 0);
            if (can_fuse_wo) {
                kernels::k_attn_gate_quant_q8_1<<<(B * q_dim + 255) / 256, 256, 0, w.stream>>>(
                    w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B * q_dim);
                w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                project(w, lw.wo, w.attn_out, w.branch, B, true);
            } else {
                kernels::k_attn_gate<<<(B * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, B * q_dim);
                project(w, lw.wo, w.attn_out, w.branch, B, false);
            }
            kernels::launch_residual_rmsnorm(
                w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);

            project(w, lw.wffn_gate, w.x_norm, w.ffn_g, B, false);
            project(w, lw.wffn_up, w.x_norm, w.ffn_u, B, true);
            const bool can_fuse_dn = fuse_q8_epi && will_consume_q8_1(w, lw.wffn_down, B) && ((I & 31) == 0);
            if (can_fuse_dn) {
                kernels::k_swiglu_quant_q8_1<<<(B * I + 255) / 256, 256, 0, w.stream>>>(
                    w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B * I, false);
                w.q8_1_valid = true; w.nc_img_valid = false; w.pf_q8_valid = false; w.x_f16_fmt = ActBufFormat::Invalid;
                project(w, lw.wffn_down, w.ffn_act, w.branch, B, true);
            } else {
                kernels::k_swiglu_inplace<<<(((B * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, B * I);
                project(w, lw.wffn_down, w.ffn_act, w.branch, B, false);
            }
            const bool last = (l == cfg.n_layers - 1);
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last ? model.output_norm.d_ptr
                                       : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            kernels::launch_residual_rmsnorm(
                w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm, B, H, cfg.rms_eps, w.stream);
        }

        const int td = model.num_gpus - 1;
        auto& tw = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        project(tw, model.output_weight, tw.x_norm, tw.logits, B, false);
        kernels::k_softcap_scale<<<(B * cfg.vocab_size + 255) / 256, 256, 0, tw.stream>>>(
            tw.logits, B * cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap);

        if (runtime_flags.batch_sync_consolidate) {
            bool any_sampled = false;
            bool any_greedy = false;
            bool any_pen = false;
            for (int r = 0; r < B; ++r) {
                const SampleOptions* ro = (opts && opts[r]) ? opts[r] : nullptr;
                if (ro && ro->temperature >= 1e-5f) any_sampled = true;
                else any_greedy = true;
                if (ro && ro->penalties_active() && pen_hists && pen_hists[r]) any_pen = true;
            }
            if (any_pen) {
                apply_penalties_batch_gpu(opts, pen_hists, B);
            }
            if (any_greedy) {
                if ((cfg.vocab_size & 3) == 0 && tw.topk_part != nullptr) {
                    const int splits = (B <= 4) ? 32 : 20;
                    kernels::k_argmax_s1<<<dim3(splits, B), 256, 0, tw.stream>>>(
                        tw.logits, tw.topk_part, cfg.vocab_size, splits);
                    kernels::k_argmax_s2<<<B, 32, 0, tw.stream>>>(
                        tw.topk_part, tw.argmax_ids, splits, cfg.vocab_size);
                } else {
                    kernels::k_argmax<<<B, 256, 0, tw.stream>>>(tw.logits, tw.argmax_ids, cfg.vocab_size);
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_out_ids.get(), tw.argmax_ids, static_cast<size_t>(B) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
            }
            if (any_sampled) {
                const size_t need_floats = static_cast<size_t>(B) * static_cast<size_t>(cfg.vocab_size);
                if (h_batch_logits_cap < need_floats) {
                    const size_t alloc_floats = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(cfg.vocab_size);
                    h_batch_logits.alloc(alloc_floats);
                    h_batch_logits_cap = alloc_floats;
                }
                for (int r = 0; r < B; ++r) {
                    if (opts && opts[r] && opts[r]->temperature >= 1e-5f) {
                        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cfg.vocab_size);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            h_batch_logits.get() + off,
                            tw.logits + off,
                            static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, tw.stream));
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
            for (int r = 0; r < B; ++r) {
                if (opts && opts[r] && opts[r]->temperature >= 1e-5f) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cfg.vocab_size);
                    out_next[r] = sample_from_logits(h_batch_logits.get() + off, cfg.vocab_size, *opts[r], *rngs[r]);
                } else {
                    out_next[r] = h_out_ids.get()[r];
                }
            }
        } else {
            bool any_sampled = false;
            int pen_calls = 0;
            for (int r = 0; r < B; ++r) {
                if (opts && opts[r]) {
                    if (opts[r]->temperature >= 1e-5f) any_sampled = true;
                    if (opts[r]->penalties_active() && pen_hists && pen_hists[r]) {
                        if (pen_calls > 0) {
                            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
                        }
                        apply_penalties_gpu(r, 1, *pen_hists[r], nullptr, *opts[r]);
                        ++pen_calls;
                    }
                }
            }
            if (!any_sampled) {
                auto toks = verify_tokens_greedy(B);
                for (int r = 0; r < B; ++r) out_next[r] = toks[r];
            } else {
                auto greedy_toks = verify_tokens_greedy(B);
                for (int r = 0; r < B; ++r) {
                    if (opts && opts[r] && opts[r]->temperature >= 1e-5f) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            h_logits.data(),
                            tw.logits + static_cast<size_t>(r) * cfg.vocab_size,
                            static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, tw.stream));
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
                        out_next[r] = sample_from_logits(h_logits.data(), cfg.vocab_size, *opts[r], *rngs[r]);
                    } else {
                        out_next[r] = greedy_toks[r];
                    }
                }
            }
        }
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t row_bytes = (kv_mode == KvMode::Q8_0)
                                     ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                                 : (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)
                                     ? static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0))
                                     : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * row_bytes;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev_k = w.vmm_k[l].mapped_bytes;
            if (!w.vmm_k[l].ensure_mapped(need_bytes)) {
                throw std::runtime_error("CUDA VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t delta_k = w.vmm_k[l].mapped_bytes - prev_k;
            w.alloc_bytes += delta_k;
            w.bytes_target_kv += delta_k;
            const size_t prev_v = w.vmm_v[l].mapped_bytes;
            if (!w.vmm_v[l].ensure_mapped(need_bytes)) {
                throw std::runtime_error("CUDA VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t delta_v = w.vmm_v[l].mapped_bytes - prev_v;
            w.alloc_bytes += delta_v;
            w.bytes_target_kv += delta_v;
        }
        kv_mapped_tokens = target_tokens;
    }

    void ensure_pen_buf(int td, size_t need) {
        constexpr size_t kMaxEntries = static_cast<size_t>(INT_MAX) - 255u;
        if (need > kMaxEntries) {
            throw std::overflow_error("penalty entry count exceeds launch range");
        }
        if (need <= pen_cap) return;
        const size_t doubled = (pen_cap == 0)
                                   ? 1024u
                                   : ((pen_cap <= kMaxEntries / 2u) ? (pen_cap * 2u) : kMaxEntries);
        const size_t new_cap = std::max(need, doubled);
        if (new_cap > kMaxEntries) {
            throw std::overflow_error("penalty buffer capacity exceeds launch range");
        }
        const size_t bytes = new_cap * sizeof(int32_t);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaIntGuard {
            int32_t* p = nullptr;
            ~CudaIntGuard() { if (p) cudaFree(p); }
            int32_t* release() { int32_t* out = p; p = nullptr; return out; }
        };
        CudaIntGuard nr, ni, nc;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ni.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nc.p, bytes));
        if (d_pen_rows) cudaFree(d_pen_rows);
        if (d_pen_ids) cudaFree(d_pen_ids);
        if (d_pen_cnts) cudaFree(d_pen_cnts);
        d_pen_rows = nr.release();
        d_pen_ids = ni.release();
        d_pen_cnts = nc.release();
        pen_cap = new_cap;
    }

    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                               ? 0
                               : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>((win_end - win_start) + static_cast<size_t>(n_rows), 4096u));
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        const size_t est = std::min<size_t>(counts.size() * static_cast<size_t>(n_rows) + static_cast<size_t>(n_rows), 65536u);
        h_pen_rows.reserve(est);
        h_pen_ids.reserve(est);
        h_pen_cnts.reserve(est);
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end()) {
                            if (--it->second <= 0) counts.erase(it);
                        }
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    void ensure_pen_row_params(int td) {
        if (d_pen_rep && d_pen_freq && d_pen_pres) return;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = static_cast<size_t>(kMaxDraft) * sizeof(float);
        struct CudaFloatGuard {
            float* p = nullptr;
            ~CudaFloatGuard() { if (p) cudaFree(p); }
            float* release() { float* out = p; p = nullptr; return out; }
        };
        CudaFloatGuard nr, nf, np;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nf.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&np.p, bytes));
        d_pen_rep = nr.release();
        d_pen_freq = nf.release();
        d_pen_pres = np.release();
    }

    void apply_penalties_batch_gpu(const SampleOptions* const* opts,
                                   const std::vector<int32_t>* const* hists,
                                   int B) {
        const int vocab = model.cfg.vocab_size;
        float h_rep[kMaxDraft] = {};
        float h_freq[kMaxDraft] = {};
        float h_pres[kMaxDraft] = {};
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        std::unordered_map<int32_t, int32_t> counts;
        for (int r = 0; r < B; ++r) {
            h_rep[r] = 1.0f;
            h_freq[r] = 0.0f;
            h_pres[r] = 0.0f;
            if (!opts || !opts[r] || !opts[r]->penalties_active() || !hists || !hists[r]) continue;
            const auto& ro = *opts[r];
            validate_penalties(ro);
            h_rep[r] = ro.penalty_repeat;
            h_freq[r] = ro.penalty_freq;
            h_pres[r] = ro.penalty_present;
            const auto& hist = *hists[r];
            const int last_n = ro.penalty_last_n;
            const size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                                         ? 0
                                         : (hist.size() - static_cast<size_t>(last_n));
            counts.clear();
            counts.reserve(std::min<size_t>(hist.size() - win_start + 16u, 4096u));
            for (size_t i = win_start; i < hist.size(); ++i) {
                const int32_t id = hist[i];
                if (id >= 0 && id < vocab) ++counts[id];
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        ensure_pen_row_params(td);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const size_t pbytes = static_cast<size_t>(B) * sizeof(float);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rep, h_rep, pbytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_freq, h_freq, pbytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_pres, h_pres, pbytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse_per_row<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            d_pen_rep, d_pen_freq, d_pen_pres);
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature < 1e-5f) {
            if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
                constexpr int kSplits = 32;
                kernels::k_argmax_s1<<<dim3(kSplits, 1), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size,
                    w.topk_part, model.cfg.vocab_size, kSplits);
                kernels::k_argmax_s2<<<1, 32, 0, w.stream>>>(
                    w.topk_part, w.argmax_ids, kSplits, model.cfg.vocab_size);
            } else {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size, w.argmax_ids, model.cfg.vocab_size);
            }
            int32_t tok = 0;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, w.argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return tok;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(),
                                           w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size,
                                           static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
            const int splits = (count <= 4) ? 32 : 20;
            kernels::k_argmax_s1<<<dim3(splits, count), 256, 0, w.stream>>>(
                w.logits, w.topk_part, model.cfg.vocab_size, splits);
            kernels::k_argmax_s2<<<count, 32, 0, w.stream>>>(
                w.topk_part, w.argmax_ids, splits, model.cfg.vocab_size);
        } else {
            kernels::k_argmax<<<count, 256, 0, w.stream>>>(w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        kernels::k_verify_leviathan<<<count, 256, 0, w.stream>>>(
            w.logits, w.df_ids, w.df_cands, w.df_cand_q,
            w.argmax_ids, w.df_accept, vocab, inv_temp,
            opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_ze(int count, const int32_t* h_draft_ids,
                                          const SampleOptions& opts, uint64_t ze_seed,
                                          uint64_t abs_pos0, int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const int32_t* d_draft = nullptr;
        if (h_draft_ids != nullptr) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids, count * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            d_draft = w.df_ids;
        }
        kernels::k_verify_exp_race<<<count, 256, 0, w.stream>>>(
            w.logits, d_draft, w.argmax_ids, h_draft_ids ? w.df_accept : nullptr,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p, ze_seed, abs_pos0,
            tree_active ? w.d_tree_pos : nullptr);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        if (h_draft_ids) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept, count * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        if (h_draft_ids) {
            while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    void project_from_bf16_taps(DeviceWorkspace& w, const GpuMatrix& mat,
                                const __nv_bfloat16* x_bf16, float* y_f32, int T) {
        const int K = mat.n_in;
        const int N = mat.n_out;
        w.q8_1_valid = false;
        w.nc_img_valid = false;
        w.pf_q8_valid = false;
        w.x_f16_fmt = ActBufFormat::Invalid;
        if (T > 16) {
            strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
            if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
                nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
                const bool use_bf16_pf = runtime_flags.bf16_prefill;
                const bool fp8_deq_ok = (mat.ggml_type == 8 || mat.ggml_type == 10 || mat.ggml_type == 11 ||
                                         mat.ggml_type == 12 || mat.ggml_type == 13 || mat.ggml_type == 14 ||
                                         mat.ggml_type == 16 || mat.ggml_type == 17 || mat.ggml_type == 18 ||
                                         mat.ggml_type == 19 || mat.ggml_type == 21 || mat.ggml_type == 22 ||
                                         mat.ggml_type == 23 || mat.ggml_type == 29 || mat.ggml_type == 42);
                const size_t fp8_cap = w.nc_deq_elems * 2u;
                if (!use_bf16_pf && allow_fp8_tc(w) && fp8_deq_ok && (K & 15) == 0 && (N & 15) == 0) {
                    const int max_tile_n = static_cast<int>(
                        std::min<size_t>(static_cast<size_t>(N), fp8_cap / static_cast<size_t>(K))) & ~15;
                    if (max_tile_n >= 16) {
                        const int n_tiles = (N + max_tile_n - 1) / max_tile_n;
                        const int tile_n = (n_tiles == 1)
                            ? N
                            : std::min(max_tile_n, ((N + n_tiles - 1) / n_tiles + 15) & ~15);
                        auto* a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.x_f16);
                        auto* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.nc_deq_scratch);
                        tc16::k_bf16_to_fp8<<<(static_cast<int64_t>(T) * K + 255) / 256, 256, 0, w.stream>>>(
                            x_bf16, a_fp8, static_cast<int64_t>(T) * K);
                        w.x_f16_fmt = ActBufFormat::Fp8;
                        const size_t w_row_bytes = row_byte_size(static_cast<uint32_t>(mat.ggml_type), K);
                        bool fp8_ok = true;
                        for (int n0 = 0; n0 < N; n0 += tile_n) {
                            const int nt = std::min(tile_n, N - n0);
                            const uint8_t* w_src = static_cast<const uint8_t*>(mat.d_ptr) +
                                                   static_cast<size_t>(n0) * w_row_bytes;
                            strata::nemochonk::nc_dequant_to_fp8(
                                nc_qt, w_src, w_fp8, static_cast<int64_t>(nt) * K, w.stream);
                            if (!tc16::fp8_lt_gemm(w.lt, w.lt_ws, w.bytes_lt_ws, w_fp8, a_fp8,
                                                   y_f32 + n0, T, nt, K, w.stream, N)) {
                                fp8_ok = false;
                                break;
                            }
                        }
                        if (fp8_ok) return;
                    }
                }
                const bool has_bf16_tc = strata::nemochonk::nc_device_has_bf16_tc(w.dev);
                const bool fp32_pf = strata::nemochonk::nc_use_fp32_prefill(w.dev);
                const size_t act_need = has_bf16_tc
                    ? 0u
                    : (fp32_pf ? 2u * static_cast<size_t>(T) * K : static_cast<size_t>(T) * K);
                const size_t w_cap_elems = (w.nc_deq_elems > act_need)
                    ? (fp32_pf ? (w.nc_deq_elems - act_need) / 2u : (w.nc_deq_elems - act_need))
                    : 0u;
                const int raw_max_tile = static_cast<int>(
                    std::min<size_t>(static_cast<size_t>(N), w_cap_elems / static_cast<size_t>(K)));
                const bool tiled_ok = (raw_max_tile >= N) || (raw_max_tile >= 16 && fp8_deq_ok);
                if (nc_dequant_supported(nc_qt) && tiled_ok) {
                    const int eff_max = (raw_max_tile >= N) ? N : (raw_max_tile & ~15);
                    const int n_tiles = (N + eff_max - 1) / eff_max;
                    const int tile_n = (n_tiles == 1)
                        ? N
                        : std::min(eff_max, ((N + n_tiles - 1) / n_tiles + 15) & ~15);
                    const size_t w_row_bytes = (n_tiles > 1)
                        ? row_byte_size(static_cast<uint32_t>(mat.ggml_type), K) : 0u;
                    for (int n0 = 0; n0 < N; n0 += tile_n) {
                        const int nt = std::min(tile_n, N - n0);
                        strata::nemochonk::NcLinearWeight nc_w;
                        nc_w.qtype = nc_qt;
                        nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr) + static_cast<size_t>(n0) * w_row_bytes;
                        nc_w.N     = nt;
                        nc_w.K     = K;
                        strata::nemochonk::nc_kquant_linear_f32(
                            w.cublas, x_bf16, nullptr, nc_w, y_f32 + n0, T,
                            w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems, N);
                    }
                    return;
                }
            }
        }
        // T <= 16 (or fallback): unpack BF16 taps into arena_a in row tiles bounded by arena_a_floats / K.
        const int max_tile_rows = static_cast<int>(w.arena_a_floats / static_cast<size_t>(K));
        if (max_tile_rows < 1) {
            throw std::runtime_error("BF16 tap unpack exceeds arena_a capacity");
        }
        for (int t0 = 0; t0 < T; t0 += max_tile_rows) {
            const int nt = std::min(max_tile_rows, T - t0);
            const size_t total = static_cast<size_t>(nt) * K;
            kernels::k_bf16_to_f32<<<static_cast<unsigned>((total + 255u) / 256u), 256, 0, w.stream>>>(
                x_bf16 + static_cast<size_t>(t0) * K, w.ffn_act, static_cast<int>(total));
            project(w, mat, w.ffn_act, y_f32 + static_cast<size_t>(t0) * N, nt, false);
        }
    }

    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        if (taps_bf16) {
            project_from_bf16_taps(w, model.df_fc, w.taps_bf16, w.df_ctx, T);
        } else {
            project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        }
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);
        const int dcap = draft_kv_ring_cap;
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
            project(w, dl.wv, w.df_ctx, w.v, T, true);
            // Append K (with k_norm + RoPE) and V to draft KV cache (q=nullptr skips dummy Q head work)
            kernels::k_qk_norm_rope_kv<<<dim3(dc.n_kv, T), dc.head_dim / 2, 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        // Only dequantize & upload row 0 (anchor); rows 1..M-1 are filled on-GPU from w.df_mask_emb inside graph_draft.
        wait_h_emb();
        model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), false);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.get(),
                                           static_cast<size_t>(H) * sizeof(float),
                                           cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
        h_emb_busy = true;
        h_emb_busy_dev = model.draft_device;

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        auto draft_propose_body = [&]() {
            kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
                w.df_x, w.df_mask_emb, M, H);
            const dim3 conv_grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(M));
            for (int l = 0; l < dc.n_layers; ++l) {
                const auto& dl = model.df_layers[l];
                kernels::launch_rmsnorm(w.df_x, dl.attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);
                project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
                kernels::k_dflash_conv<<<conv_grid, 256, 0, w.stream>>>(
                    w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr, w.df_prep, M, H, 0);

                if (allow_tc16(w) && dl.wq.ggml_type == 12 && dl.wk.ggml_type == 12 && dl.wv.ggml_type == 12 && M >= 4 && M <= 16) {
                    const int n_total = dl.wq.n_in * M;
                    kernels::k_quantize_q8_1<<<static_cast<unsigned>((static_cast<size_t>(n_total) + 255u) / 256u), 256, 0, w.stream>>>(
                        w.df_prep, static_cast<kernels::Q81BlockRaw*>(w.q8_1), n_total);
                    w.q8_1_valid = true;
                    w.nc_img_valid = false;
                    w.pf_q8_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    if (!tc16::launch_tc16_q4k_multi(
                            dl.wq.d_ptr, w.q, dl.wq.n_out,
                            dl.wk.d_ptr, w.k, dl.wk.n_out,
                            dl.wv.d_ptr, w.v, dl.wv.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, dl.wq.n_in, M, w.stream)) {
                        project(w, dl.wq, w.df_prep, w.q, M, true);
                        project(w, dl.wk, w.df_prep, w.k, M, true);
                        project(w, dl.wv, w.df_prep, w.v, M, true);
                    }
                } else {
                    project(w, dl.wq, w.df_prep, w.q, M, false);
                    project(w, dl.wk, w.df_prep, w.k, M, true);
                    project(w, dl.wv, w.df_prep, w.v, M, true);
                }

                kernels::k_qk_norm_rope_kv<<<dim3(dc.n_head + dc.n_kv, M), dc.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                    w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                    dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);

                if (use_kv_split && w.kv_part_o != nullptr &&
                    dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                    constexpr int kDfSplits = 8;
                    const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                    if (use_fast_exp2) {
                        kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits);
                    } else {
                        kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits);
                    }
                    kernels::k_gqa_attention_q8_split_s2<<<dim3(dc.n_head, M), 128, 0, w.stream>>>(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        dc.n_head, dc.head_dim, kDfSplits);
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(dc.n_head, M), 256, 0, w.stream>>>(
                        w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                        w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, false, attn_scale);
                }

                project(w, dl.wo, w.attn_out, w.branch, M, false);
                kernels::k_dflash_conv<<<conv_grid, 256, 0, w.stream>>>(
                    w.branch, w.df_delta, dl.attn_conv_base.d_ptr, w.df_prep, M, H, 1);
                kernels::k_add<<<(M * H + 255) / 256, 256, 0, w.stream>>>(w.df_x, w.df_prep, M * H);

                // FFN
                kernels::launch_rmsnorm(w.df_x, dl.ffn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);
                project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
                kernels::k_dflash_conv<<<conv_grid, 256, 0, w.stream>>>(
                    w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr, w.df_prep, M, H, 0);

                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, false);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);
                kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, M * I);
                project(w, dl.wffn_down, w.ffn_act, w.branch, M, false);

                kernels::k_dflash_conv<<<conv_grid, 256, 0, w.stream>>>(
                    w.branch, w.df_delta, dl.ffn_conv_base.d_ptr, w.df_prep, M, H, 1);
                kernels::k_add<<<(M * H + 255) / 256, 256, 0, w.stream>>>(w.df_x, w.df_prep, M * H);
            }

            // Norm rows 1..15 with DFlash-2's output_norm (dc.rms_eps) and score against target output_weight.
            // Only apply logit_scale / softcap if the draft GGUF specifies them (avoids Hyperflare trap + saves 12 MB pass).
            kernels::launch_rmsnorm(
                w.df_x + H, model.df_output_norm.d_ptr, w.df_norm, 15, H, dc.rms_eps, w.stream);
            project(w, model.output_weight_draft, w.df_norm, w.logits, 15, false);
            if (dc.logit_softcap > 0.0f || dc.logit_scale != 1.0f) {
                kernels::k_softcap_scale<<<(15 * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                    w.logits, 15 * cfg.vocab_size, dc.logit_scale, dc.logit_softcap);
            }

            if ((cfg.vocab_size & 3) == 0 && w.topk_part != nullptr && w.topk_part_cnt != nullptr) {
                constexpr int kTopkSplits = 16;
                kernels::k_topk16_s1<<<dim3(kTopkSplits, 15), 256, 0, w.stream>>>(
                    w.logits, w.topk_part, w.topk_part_cnt, cfg.vocab_size, kTopkSplits);
                kernels::k_topk16_s2<<<15, 32, 0, w.stream>>>(
                    w.topk_part, w.topk_part_cnt, w.df_cands, kTopkSplits, cfg.vocab_size, w.df_cand_cnt);
            } else {
                kernels::k_topk16<<<15, 256, 0, w.stream>>>(w.logits, w.df_cands, cfg.vocab_size, w.df_cand_cnt);
            }
            project(w, model.df_sel_hidden, w.df_norm, w.df_gate, 15, false);
        };

        if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft, graph_draft_tried, draft_propose_body)) {
            draft_propose_body();
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, &anchor_id, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
        kernels::k_dflash_selector_chain15<<<1, 512, 0, w.stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
            reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
            w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor, dc.selector_rank, cfg.vocab_size,
            w.df_cand_cnt);

        if (model.num_gpus == 2 && model.draft_device != model.num_gpus - 1) {
            auto& tw = ws[model.num_gpus - 1];
            const size_t b_ids = static_cast<size_t>(M) * sizeof(int32_t);
            const size_t b_cands = 15u * 16u * sizeof(kernels::DraftCand);
            const size_t b_cand_q = 15u * 16u * sizeof(float);
            if (tap_pinned) {
                if (stage_h2d_pending) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                    GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                    stage_h2d_pending = false;
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                auto* st_bytes = reinterpret_cast<uint8_t*>(h_stage_res.get());
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(st_bytes, w.df_ids, b_ids, cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(st_bytes + b_ids, w.df_cands, b_cands, cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(st_bytes + b_ids + b_cands, w.df_cand_q, b_cand_q, cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
                try {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, st_bytes, b_ids, cudaMemcpyHostToDevice, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, st_bytes + b_ids, b_cands, cudaMemcpyHostToDevice, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, st_bytes + b_ids + b_cands, b_cand_q, cudaMemcpyHostToDevice, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.num_gpus - 1].get(), tw.stream));
                    stage_h2d_dev = model.num_gpus - 1;
                    stage_h2d_pending = true;
                } catch (...) {
                    (void)cudaSetDevice(model.num_gpus - 1);
                    (void)cudaStreamSynchronize(tw.stream);
                    stage_h2d_pending = false;
                    throw;
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            } else {
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_draft_out.get(), w.stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_draft_out.get(), 0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, w.df_ids, b_ids,
                                                   cudaMemcpyDefault, tw.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, w.df_cands, b_cands,
                                                   cudaMemcpyDefault, tw.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, w.df_cand_q, b_cand_q,
                                                   cudaMemcpyDefault, tw.stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            }
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.df_ids, M * sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + M);
    }
};

GlimmerEngine::GlimmerEngine(const GlimmerLaunchConfig& cfg) {
    const PlanCheck chk = validate_launch_config(cfg);
    if (!chk) {
        throw std::invalid_argument(chk.reason);
    }
    impl_ = std::make_unique<Impl>(cfg.target_gguf, cfg.draft_gguf, cfg.gpus, cfg.max_context, cfg.kv_mode,
                                   cfg.elastic, cfg.kv_init_tokens, cfg.mmproj_path, cfg.mmproj_keep_ram,
                                   cfg.image_cache_mib, cfg.image_cache_dir,
                                   cfg.image_cache_disk_mib, cfg.image_cache_disk_days, cfg.split_layer,
                                   cfg.max_batch);
}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer,
                             int max_batch, HipOptions hip)
    : GlimmerEngine(GlimmerLaunchConfig{
          target_gguf, draft_gguf, gpus, max_context, kv_mode, elastic, kv_init_tokens,
          mmproj_path, mmproj_keep_ram, image_cache_mib, image_cache_dir,
          image_cache_disk_mib, image_cache_disk_days, split_layer, max_batch, hip}) {}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
int GlimmerEngine::max_batch() const { return impl_->max_batch; }
int GlimmerEngine::slot_capacity() const { return impl_->slot_global_cap; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }
int GlimmerEngine::vision_image_size() const { return (impl_->vision && impl_->vision->loaded()) ? impl_->vision->image_size() : 0; }
int GlimmerEngine::vision_patch_size() const { return (impl_->vision && impl_->vision->loaded()) ? impl_->vision->patch_size() : 0; }
int GlimmerEngine::vision_merge_size() const { return (impl_->vision && impl_->vision->loaded()) ? impl_->vision->merge_size() : 0; }

void GlimmerEngine::invalidate_cache() {
    impl_->invalidate_cache();
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk) {
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    if (impl_->kv_corrupted && pos0 > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }
    uint64_t hash = 0;
    const bool have_hash = nc_file_hash(image_path, hash);
    const int dim = impl_->vision->proj_dim();
    if (have_hash) {
        const int dh0 = impl_->image_cache.disk_hits;
        if (const auto* hit = impl_->image_cache.get(hash)) {
            if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
                hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
                std::vector<float> emb(hit->bf16.size());
                for (size_t i = 0; i < hit->bf16.size(); ++i) {
                    uint32_t bits = static_cast<uint32_t>(hit->bf16[i]) << 16;
                    std::memcpy(&emb[i], &bits, sizeof(float));
                }
                const bool from_disk = (impl_->image_cache.disk_hits > dh0);
                std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                             from_disk ? "disk" : "ram",
                             static_cast<unsigned long long>(hash), hit->tokens);
                if (!ingest_embeddings(emb.data(), hit->tokens, pos0, on_chunk)) {
                    out_tokens = 0;
                    err = "cancelled";
                    return false;
                }
                out_tokens = hit->tokens;
                return true;
            }
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_file(image_path, res, err)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (res.n_tokens > 0 && !res.emb.empty()) {
        std::vector<uint16_t> bf16(res.emb.size());
        for (size_t i = 0; i < res.emb.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &res.emb[i], sizeof(float));
            bf16[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
            // Round cold ingest to BF16 as well so cold and cached logits match identically.
            const uint32_t rounded_bits = static_cast<uint32_t>(bf16[i]) << 16;
            std::memcpy(&res.emb[i], &rounded_bits, sizeof(float));
        }
        if (have_hash) {
            impl_->image_cache.put(hash, bf16, res.n_tokens, true);
        }
    }
    if (!ingest_embeddings(res.emb.data(), res.n_tokens, pos0, on_chunk)) {
        out_tokens = 0;
        err = "cancelled";
        return false;
    }
    out_tokens = res.n_tokens;
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens pos0 must be >= 0");
    if (pos0 > 0) {
        const PlanCheck swa_chk = validate_swa_resume(
            impl_->target_swa_ring_cap, impl_->target_sw_win, impl_->target_swa_oldest,
            pos0, impl_->kv_valid_end, impl_->kv_corrupted);
        if (!swa_chk) {
            throw std::runtime_error(swa_chk.reason);
        }
    }
    const int64_t end_pos = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (end_pos > static_cast<int64_t>(impl_->max_ctx)) {
        throw std::runtime_error("prefill_tokens exceeds max_context");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (!impl_->slot_states.empty()) {
        impl_->slot_states[0].cached_prompt.clear();
        impl_->slot_states[0].target_swa_oldest = 0;
        impl_->slot_states[0].pos = 0;
        impl_->slot_states[0].kv_corrupted = true;
    }
    if (impl_->max_batch > 1) {
        for (int s = 1; s < impl_->max_batch; ++s) {
            if (end_pos > static_cast<int64_t>(s) * impl_->slot_global_cap) {
                impl_->slot_states[s].cached_prompt.clear();
                impl_->slot_states[s].target_swa_oldest = 0;
                impl_->slot_states[s].pos = 0;
                impl_->slot_states[s].kv_corrupted = true;
            }
        }
    }
    if (pos0 == 0) {
        impl_->kv_valid_end = 0;
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    impl_->ensure_kv_mapped(static_cast<int>(end_pos));
    for (int off = 0; off < T; off += impl_->kMaxChunk) {
        const int chunk = std::min(impl_->kMaxChunk, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, false, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) {
                return; // inv_guard invalidates cache and sets kv_corrupted = true
            }
        }
    }
    impl_->kv_valid_end = static_cast<int>(end_pos);
    impl_->kv_corrupted = false;
    inv_guard.disarm();
}

bool GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return true;
    if (pos0 < 0) throw std::invalid_argument("ingest_embeddings pos0 must be >= 0");
    if (pos0 > 0) {
        const PlanCheck swa_chk = validate_swa_resume(
            impl_->target_swa_ring_cap, impl_->target_sw_win, impl_->target_swa_oldest,
            pos0, impl_->kv_valid_end, impl_->kv_corrupted);
        if (!swa_chk) {
            throw std::runtime_error(swa_chk.reason);
        }
    }
    const int64_t end_pos = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (end_pos > static_cast<int64_t>(impl_->max_ctx)) {
        throw std::runtime_error("ingest_embeddings exceeds max_context");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (!impl_->slot_states.empty()) {
        impl_->slot_states[0].cached_prompt.clear();
        impl_->slot_states[0].target_swa_oldest = 0;
        impl_->slot_states[0].pos = 0;
        impl_->slot_states[0].kv_corrupted = true;
    }
    if (impl_->max_batch > 1) {
        for (int s = 1; s < impl_->max_batch; ++s) {
            if (end_pos > static_cast<int64_t>(s) * impl_->slot_global_cap) {
                impl_->slot_states[s].cached_prompt.clear();
                impl_->slot_states[s].target_swa_oldest = 0;
                impl_->slot_states[s].pos = 0;
                impl_->slot_states[s].kv_corrupted = true;
            }
        }
    }
    if (pos0 == 0) {
        impl_->kv_valid_end = 0;
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    impl_->ensure_kv_mapped(static_cast<int>(end_pos));
    for (int off = 0; off < T; off += impl_->kMaxChunk) {
        const int chunk = std::min(impl_->kMaxChunk, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * impl_->model.cfg.n_embd,
            chunk, pos0 + off, false, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) {
                return false; // inv_guard invalidates cache and sets kv_corrupted = true
            }
        }
    }
    impl_->kv_valid_end = static_cast<int>(end_pos);
    impl_->kv_corrupted = false;
    inv_guard.disarm();
    return true;
}

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    if (max_tokens < 1) {
        throw std::invalid_argument("max_tokens must be >= 1");
    }
    if (prompt_ids.empty() || prompt_ids.size() > static_cast<size_t>(INT32_MAX)) {
        throw std::invalid_argument("prompt_ids length out of range");
    }
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    const bool use_dflash = impl_->model.df_cfg.enabled;
    const int64_t end_pos = static_cast<int64_t>(start_pos) + n_prompt + max_tokens;
    if (end_pos > static_cast<int64_t>(impl_->max_ctx)) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    const int64_t inv_end_pos = end_pos + (use_dflash ? static_cast<int64_t>(Impl::kMaxDraft) : 0);
    if (impl_->max_batch > 1) {
        for (int s = 1; s < impl_->max_batch; ++s) {
            if (inv_end_pos > static_cast<int64_t>(s) * impl_->slot_global_cap) {
                impl_->slot_states[s].cached_prompt.clear();
                impl_->slot_states[s].target_swa_oldest = 0;
                impl_->slot_states[s].pos = 0;
                impl_->slot_states[s].kv_corrupted = true;
            }
        }
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }
    if (pos0_override > 0) {
        const PlanCheck swa_chk = validate_swa_resume(
            impl_->target_swa_ring_cap, impl_->target_sw_win, impl_->target_swa_oldest,
            pos0_override, impl_->kv_valid_end, impl_->kv_corrupted);
        if (!swa_chk) {
            throw std::runtime_error(swa_chk.reason);
        }
    }
    impl_->ensure_kv_mapped(static_cast<int>(std::min<int64_t>(impl_->max_ctx, inv_end_pos)));

    int cached = 0;
    if (!impl_->kv_corrupted && !(use_dflash && impl_->draft_kv_dirty) &&
        pos0_override < 0 && reuse_prefix && !impl_->cached_prompt.empty()) {
        const int lim = std::min(n_prompt - 1, static_cast<int>(impl_->cached_prompt.size()));
        while (cached < lim && impl_->cached_prompt[cached] == prompt_ids[cached]) ++cached;
        // Rebuild prefix if target SWA history was evicted from the physical ring buffer.
        if (cached > 0 && impl_->target_swa_ring_cap > 0 && impl_->target_swa_oldest > 0) {
            const int64_t earliest_target = std::max<int64_t>(
                0, static_cast<int64_t>(cached) + 1 - impl_->target_sw_win);
            if (earliest_target < impl_->target_swa_oldest) cached = 0;
        }
        // Track draft KV eviction and skipped-tap coverage independently from target SWA.
        if (cached > 0 && use_dflash) {
            const int64_t earliest_df = (impl_->draft_sw_win > 0)
                ? std::max<int64_t>(0, static_cast<int64_t>(n_prompt) + impl_->model.df_cfg.block_size - impl_->draft_sw_win)
                : 0;
            const int64_t df_floor = std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            if (earliest_df < df_floor) cached = 0;
        }
    }
    if (cached == 0 && start_pos == 0) {
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->draft_kv_dirty = false;
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    Impl::CacheInvalidateGuard inv_guard(impl_.get());

    // Prefill remaining prompt tokens in chunks of kMaxChunk (computing logits only on the last token).
    // Skip DFlash-2 tap capture/ingestion for chunks strictly outside a bounded drafter sliding window.
    const bool prof = impl_->runtime_flags.profile;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    int last_T = 0;
    const int tap_start_pos = (use_dflash && impl_->draft_sw_win > 0)
        ? std::max(0, start_pos + n_prompt - impl_->draft_sw_win)
        : 0;
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; off += impl_->kMaxChunk) {
        const int chunk = std::min(impl_->kMaxChunk, n_prompt - off);
        last_T = chunk;
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, is_last, need_taps);
        if (prof) {
            cudaSetDevice(impl_->model.num_gpus - 1);
            cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) impl_->ingest_draft_taps(chunk, pos);
        if (prof && need_taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        if (on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
            if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                return {}; // inv_guard invalidates cache and sets kv_corrupted = true
            }
        }
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;

    const bool pen_on = opts.penalties_active();
    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (opts.pen_from >= 0) {
            const std::vector<int32_t>& src =
                (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                    ? *penalty_prompt_override
                    : prompt_ids;
            if (static_cast<size_t>(opts.pen_from) > src.size()) {
                throw std::invalid_argument("pen_from exceeds prompt length");
            }
            pen_hist.assign(src.begin() + opts.pen_from, src.end());
        } else {
            const bool counts_prompt = impl_->runtime_flags.penalty_prompt;
            if (counts_prompt) {
                if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
                    pen_hist = *penalty_prompt_override;
                } else {
                    pen_hist = prompt_ids;
                }
            } else if (!prompt_ids.empty()) {
                pen_hist.push_back(prompt_ids.back());
            }
        }
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const uint64_t ze_seed = opts.seed ? opts.seed : 42ULL;
    const int last_logit_row = (use_dflash && last_T > 0 && last_T <= Impl::kMaxDraft) ? (last_T - 1) : 0;
    if (pen_on) {
        impl_->apply_penalties_gpu(last_logit_row, 1, pen_hist, nullptr, opts);
    }
    int32_t tok = 0;
    if (impl_->use_ze_spec && opts.temperature >= 1e-5f) {
        const int td = impl_->model.num_gpus - 1;
        auto& w = impl_->ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
            w.logits + static_cast<size_t>(last_logit_row) * cfg.vocab_size,
            nullptr, w.argmax_ids, nullptr,
            cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
            ze_seed, static_cast<uint64_t>(pos - 1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, w.argmax_ids, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
    } else {
        tok = impl_->next_token(last_logit_row, opts, rng);
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    generated.push_back(tok);
    stats.rounds = 1;

    bool delta_cancelled = false;
    auto is_stop_tok = [&](int32_t id) -> bool {
        return !opts.ignore_eos && (id == cfg.eos_id || id == cfg.eot_id);
    };
    if (on_delta && !on_delta({tok})) {
        delta_cancelled = true;
        if (pos0_override < 0) {
            impl_->cached_prompt = prompt_ids;
            impl_->kv_valid_end = pos;
            impl_->slot_states[0].cached_prompt = impl_->cached_prompt;
            impl_->slot_states[0].target_swa_oldest = impl_->target_swa_oldest;
            impl_->slot_states[0].pos = static_cast<int>(impl_->cached_prompt.size());
            impl_->slot_states[0].kv_corrupted = false;
        } else {
            impl_->cached_prompt.clear();
            impl_->kv_valid_end = pos;
            impl_->slot_states[0].cached_prompt.clear();
            impl_->slot_states[0].target_swa_oldest = 0;
            impl_->slot_states[0].pos = 0;
            impl_->slot_states[0].kv_corrupted = false;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (impl_->prof_ops && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = use_dflash ? impl_->model.df_cfg.block_size : 1;
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;
    int suffix_rounds = 0, suffix_accepted = 0;
    const bool suffix_active = use_dflash && impl_->use_suffix &&
                               (opts.temperature < 1e-5f || impl_->use_ze_spec);
    if (suffix_active) {
        // TODO: SuffixDrafter runs the 128K incremental SAM + cursor directly on token IDs today.
        // ShadowCodec JSON/Diff/Line-number shadow views stay dormant until a tokenizer callback
        // is bound via impl_->suffix.set_shadow_codec(...).
        impl_->suffix.reset(prompt_ids, tok);
    }
    if (use_dflash) {
        bool hit_eos_outer = is_stop_tok(tok);
        while (!delta_cancelled && !hit_eos_outer &&
               static_cast<int>(generated.size()) < max_tokens &&
               pos + impl_->model.df_cfg.block_size <= impl_->max_ctx) {
            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            if (suffix_active && impl_->suffix.try_draft(tok, impl_->model.df_cfg.block_size, draft_ids)) {
                from_suffix = true;
                ++suffix_rounds;
            } else {
                draft_ids = impl_->draft_propose(tok, pos);
            }
            const bool do_tree = !from_suffix && impl_->use_dflash_tree &&
                                 impl_->kv_mode == KvMode::Fp16 &&
                                 impl_->model.num_gpus == 1 &&
                                 impl_->model.df_cfg.block_size == 16 &&
                                 impl_->use_kv_split &&
                                 impl_->ws[0].kv_part_o != nullptr &&
                                 cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128 &&
                                 !opts.penalties_active() &&
                                 (opts.temperature < 1e-5f || impl_->use_ze_spec);
            if (do_tree) {
                auto& tw = impl_->ws[0];
                kernels::DraftCand h_cands[15 * 16];
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_cands, tw.df_cands, sizeof(h_cands),
                                                   cudaMemcpyDeviceToHost, tw.stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
                // Build a deterministic topologically sorted 16-node tree:
                // node 0: root (anchor_id, depth 0)
                // depth 1: primary draft[1] (node 1) + alt cand (node 2)
                // depth 2: draft[2] (node 3, parent 1) + alt cand (node 4, parent 1)
                // depth 3..13: main chain extension off parent=prev
                int32_t parent[16] = {};
                int32_t depth[16] = {};
                uint16_t mask[16] = {};
                std::vector<int32_t> t_ids(16, draft_ids[0]);
                parent[0] = -1; depth[0] = 0; mask[0] = 1u;
                auto add_node = [&](int idx, int par, int32_t tok_id) {
                    parent[idx] = par;
                    depth[idx] = depth[par] + 1;
                    mask[idx] = static_cast<uint16_t>(mask[par] | (1u << idx));
                    t_ids[idx] = tok_id;
                };
                int32_t alt1 = (h_cands[0 * 16 + 0].id != draft_ids[1]) ? h_cands[0 * 16 + 0].id : h_cands[0 * 16 + 1].id;
                int32_t alt2 = (h_cands[1 * 16 + 0].id != draft_ids[2]) ? h_cands[1 * 16 + 0].id : h_cands[1 * 16 + 1].id;
                if (alt1 < 0 || alt1 >= cfg.vocab_size) alt1 = draft_ids[1];
                if (alt2 < 0 || alt2 >= cfg.vocab_size) alt2 = draft_ids[2];
                add_node(1, 0, draft_ids[1]);
                add_node(2, 0, alt1);
                add_node(3, 1, draft_ids[2]);
                add_node(4, 1, alt2);
                int prev = 3;
                for (int i = 5; i < 16; ++i) {
                    const int src_d = std::min(15, depth[prev] + 1);
                    add_node(i, prev, draft_ids[src_d]);
                    prev = i;
                }
                for (int i = 0; i < 16; ++i) {
                    impl_->h_tree_parent[i] = parent[i];
                    impl_->h_tree_pos[i] = depth[i];
                    impl_->h_tree_mask[i] = mask[i];
                }
                draft_ids.swap(t_ids);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.d_tree_pos, impl_->h_tree_pos, 16 * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, tw.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.d_tree_mask, impl_->h_tree_mask, 16 * sizeof(uint16_t),
                                                   cudaMemcpyHostToDevice, tw.stream));
                impl_->tree_active = true;
            }
            const double t1 = prof ? now_sec() : 0.0;
            impl_->ensure_kv_mapped(pos + impl_->model.df_cfg.block_size);
            impl_->forward_target(draft_ids.data(), impl_->model.df_cfg.block_size, pos, true, true);
            if (pen_on) {
                impl_->apply_penalties_gpu(0, impl_->model.df_cfg.block_size, pen_hist, draft_ids.data(), opts);
            }
            int accepted = 0;
            std::vector<int32_t> verified;
            if (opts.temperature < 1e-5f) {
                verified = impl_->verify_tokens_greedy(impl_->model.df_cfg.block_size);
                if (!do_tree) {
                    while (accepted < impl_->model.df_cfg.block_size - 1 &&
                           verified[accepted] == draft_ids[accepted + 1]) {
                        ++accepted;
                    }
                }
            } else if (impl_->use_ze_spec) {
                verified = impl_->verify_tokens_ze(
                    impl_->model.df_cfg.block_size, draft_ids.data(), opts,
                    ze_seed, static_cast<uint64_t>(pos), accepted);
            } else {
                verified = impl_->verify_tokens_leviathan(
                    impl_->model.df_cfg.block_size, opts, rng, static_cast<uint32_t>(stats.rounds), accepted);
            }
            if (do_tree) {
                impl_->tree_active = false;
                // Exact tree acceptance walk starting from root 0.
                int32_t path[16] = {0};
                int path_len = 1;
                int u = 0;
                const int B = impl_->model.df_cfg.block_size;
                while (path_len < B) {
                    const int32_t next_tok = verified[u];
                    int match_child = -1;
                    for (int c = u + 1; c < B; ++c) {
                        if (impl_->h_tree_parent[c] == u && draft_ids[c] == next_tok) {
                            match_child = c;
                            break;
                        }
                    }
                    if (match_child < 0) break;
                    path[path_len++] = match_child;
                    u = match_child;
                }
                accepted = path_len - 1;
                // Remap draft_ids[1..accepted] and verified[accepted] to linear committed order
                std::vector<int32_t> lin_draft(B, draft_ids[0]);
                for (int i = 1; i < path_len; ++i) lin_draft[i] = draft_ids[path[i]];
                verified[accepted] = verified[u];
                draft_ids.swap(lin_draft);
                // Compact KV and taps in-place (path[i] >= i invariant).
                if (path_len > 1) {
                    auto& tw = impl_->ws[0];
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.d_tree_path, path, path_len * sizeof(int32_t),
                                                       cudaMemcpyHostToDevice, tw.stream));
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        const int kv_cap = (cfg.sw_pattern[l] != 0) ? impl_->target_swa_ring_cap : 0;
                        kernels::k_compact_tree_kv_fp16<<<cfg.n_kv, cfg.head_dim, 0, tw.stream>>>(
                            tw.cache_k[l], tw.cache_v[l], tw.d_tree_path, pos, path_len,
                            cfg.n_kv, cfg.head_dim, kv_cap);
                    }
                    if (impl_->taps_bf16) {
                        const int row_elems = 5 * cfg.n_embd;
                        const unsigned n_vec = static_cast<unsigned>(
                            ((row_elems & 7) == 0) ? (row_elems >> 3) : row_elems);
                        kernels::k_compact_tree_taps_bf16<<<(n_vec + 255u) / 256u, 256, 0, tw.stream>>>(
                            tw.taps_bf16, tw.d_tree_path, cfg.n_embd, path_len);
                    } else {
                        kernels::k_compact_tree_taps_f32<<<((5 * cfg.n_embd) / 4 + 255) / 256, 256, 0, tw.stream>>>(
                            tw.taps, tw.d_tree_path, cfg.n_embd, path_len);
                    }
                }
            }
            if (from_suffix) suffix_accepted += accepted;
            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1; // draft[1..accepted] + verified[accepted]
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(impl_->model.df_cfg.block_size - 1,
                                           std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                int32_t t = (i < accepted) ? draft_ids[i + 1] : verified[accepted];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (is_stop_tok(t)) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (suffix_active && !step_tokens.empty()) {
                impl_->suffix.append_tokens(step_tokens.data(), static_cast<int>(step_tokens.size()),
                                            from_suffix, accepted);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) {
                delta_cancelled = true;
                break;
            }
            if (hit_eos) { hit_eos_outer = true; break; }
        }
        // Finish remaining tokens near max_ctx via 1-token target decode when < block_size remains.
        while (!delta_cancelled && !hit_eos_outer &&
               static_cast<int>(generated.size()) < max_tokens &&
               !is_stop_tok(tok) &&
               pos < impl_->max_ctx) {
            impl_->draft_kv_dirty = true;
            impl_->ensure_kv_mapped(pos + 1);
            impl_->forward_target(&tok, 1, pos, true, false);
            ++pos;
            if (pen_on) {
                impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            }
            if (impl_->use_ze_spec && opts.temperature >= 1e-5f) {
                const int td = impl_->model.num_gpus - 1;
                auto& w = impl_->ws[td];
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                    w.logits, nullptr, w.argmax_ids, nullptr,
                    cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                    ze_seed, static_cast<uint64_t>(pos - 1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, w.argmax_ids, sizeof(int32_t),
                                                   cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            } else {
                tok = impl_->next_token(0, opts, rng);
            }
            generated.push_back(tok);
            if (pen_on) pen_hist.push_back(tok);
            ++stats.rounds;
            if (on_delta && !on_delta({tok})) { delta_cancelled = true; break; }
            if (is_stop_tok(tok)) { hit_eos_outer = true; break; }
        }
    } else {
        while (!delta_cancelled &&
               static_cast<int>(generated.size()) < max_tokens &&
               !is_stop_tok(tok)) {
            impl_->forward_target(&tok, 1, pos, true, false);
            ++pos;
            if (pen_on) {
                impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            }
            tok = impl_->next_token(0, opts, rng);
            generated.push_back(tok);
            if (pen_on) pen_hist.push_back(tok);
            ++stats.rounds;
            if (on_delta && !on_delta({tok})) { delta_cancelled = true; break; }
        }
    }
    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[8] = {"qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head", "misc", "draft"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d rounds=%.0f lm_head_gt=%d\n",
                     impl_->prof_op_t_filter, r, impl_->model.output_weight.ggml_type);
        for (int i = 0; i < 6; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r\n", sum_ms);
        for (int gt = 0; gt < 64; ++gt) {
            const auto& s = impl_->qtype_stats[gt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   gt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         gt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target_t16=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         suffix_rounds, r, suffix_accepted,
                         suffix_rounds > 0 ? static_cast<double>(suffix_accepted) / suffix_rounds : 0.0);
        }
    }

    if (pos0_override < 0) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = pos;
        impl_->slot_states[0].cached_prompt = impl_->cached_prompt;
        impl_->slot_states[0].target_swa_oldest = impl_->target_swa_oldest;
        impl_->slot_states[0].pos = static_cast<int>(impl_->cached_prompt.size());
        impl_->slot_states[0].kv_corrupted = false;
    } else {
        impl_->cached_prompt.clear();
        impl_->kv_valid_end = pos;
        impl_->slot_states[0].cached_prompt.clear();
        impl_->slot_states[0].target_swa_oldest = 0;
        impl_->slot_states[0].pos = 0;
        impl_->slot_states[0].kv_corrupted = false;
    }
    impl_->kv_corrupted = false;
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::prefill_slot(
    int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    std::mt19937_64& rng, std::vector<int32_t>& pen_hist,
    int32_t& out_first_tok, int& out_cached, int& out_fresh,
    double& out_pp_ms,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_chunk,
    const std::vector<int32_t>* penalty_prompt_override) {
    auto& im = *impl_;
    if (slot < 0 || slot >= im.max_batch) {
        throw std::invalid_argument("BGEN: invalid batch slot " + std::to_string(slot));
    }
    if (im.kv_mode != KvMode::Fp16 && im.kv_mode != KvMode::Q8_0) {
        throw std::runtime_error("BGEN: batched slots require --kv fp16 or --kv q8_0");
    }
    const int n_p = static_cast<int>(prompt_ids.size());
    if (n_p <= 0 || max_tokens < 1 ||
        static_cast<int64_t>(n_p) + max_tokens > im.slot_global_cap) {
        throw std::runtime_error("BGEN: prompt + max_tokens exceeds slot capacity (" +
                                 std::to_string(im.slot_global_cap) + ")");
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }

    auto& st = im.slot_states[slot];
    const auto t_pp0 = std::chrono::steady_clock::now();
    int cached = 0;
    if (reuse_prefix && !st.kv_corrupted && !st.cached_prompt.empty()) {
        const int lim = std::min(n_p - 1, static_cast<int>(st.cached_prompt.size()));
        while (cached < lim && st.cached_prompt[cached] == prompt_ids[cached]) ++cached;
        if (cached > 0 && im.target_swa_ring_cap > 0 && st.target_swa_oldest > 0) {
            const int64_t earliest_target = std::max<int64_t>(
                0, static_cast<int64_t>(cached) + 1 - im.target_sw_win);
            if (earliest_target < st.target_swa_oldest) cached = 0;
        }
    }
    if (cached == 0) st.target_swa_oldest = 0;
    out_cached = cached;
    out_fresh = n_p - cached;

    if (slot == 0) {
        im.draft_kv_dirty = true;
        im.cached_prompt.clear();
        im.kv_valid_end = 0;
        im.kv_corrupted = true;
    } else {
        const size_t solo_extent = std::max(im.cached_prompt.size(),
                                            static_cast<size_t>(std::max(0, im.kv_valid_end)));
        if (solo_extent > static_cast<size_t>(slot) * static_cast<size_t>(im.slot_global_cap)) {
            im.cached_prompt.clear();
            im.kv_valid_end = 0;
            im.kv_corrupted = true;
            im.target_swa_oldest = 0;
            im.draft_kv_dirty = true;
            im.slot_states[0].cached_prompt.clear();
            im.slot_states[0].target_swa_oldest = 0;
            im.slot_states[0].pos = 0;
            im.slot_states[0].kv_corrupted = true;
        }
    }
    st.kv_corrupted = true;
    st.cached_prompt.clear();
    if (im.elastic) {
        im.ensure_kv_mapped(n_p);
    }

    struct SlotShiftGuard {
        Impl* im;
        int slot;
        bool active = true;
        SlotShiftGuard(Impl* p, int s) : im(p), slot(s) { im->shift_kv_for_slot(slot, +1); }
        ~SlotShiftGuard() { if (active) im->shift_kv_for_slot(slot, -1); }
    };

    const int td = im.model.num_gpus - 1;
    bool cancelled = false;
    int last_done = 0;
    for (int off = cached; off < n_p; off += im.kMaxChunk) {
        const int chunk = std::min(im.kMaxChunk, n_p - off);
        const bool is_last = (off + chunk == n_p);
        {
            const int64_t saved_swa_oldest = im.target_swa_oldest;
            im.target_swa_oldest = st.target_swa_oldest;
            SlotShiftGuard sg(&im, slot);
            try {
                // Disable CUDA graphs for slot prefill so shifted KV pointers are never captured/reused.
                im.forward_target(prompt_ids.data() + off, chunk, off, is_last, false, false);
            } catch (...) {
                st.target_swa_oldest = im.target_swa_oldest;
                if (slot != 0) im.target_swa_oldest = saved_swa_oldest;
                throw;
            }
            st.target_swa_oldest = im.target_swa_oldest;
            if (slot != 0) im.target_swa_oldest = saved_swa_oldest;
        }
        // Shift and slot-0 SWA watermark are restored before on_chunk so callbacks may safely call batch_decode_step.
        last_done = off + chunk;
        if (on_chunk && !is_last) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(im.ws[td].stream));
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_pp0).count();
            if (!on_chunk(last_done, n_p, elapsed_ms)) {
                cancelled = true;
                break;
            }
        }
    }
    if (cancelled) {
        out_pp_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pp0).count();
        return false;
    }

    // Build penalty history BEFORE touching logits (matches generate()).
    pen_hist.clear();
    if (opts.penalties_active()) {
        if (opts.pen_from >= 0) {
            const std::vector<int32_t>& src =
                (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                    ? *penalty_prompt_override
                    : prompt_ids;
            if (static_cast<size_t>(opts.pen_from) > src.size()) {
                throw std::invalid_argument("pen_from exceeds prompt length");
            }
            pen_hist.assign(src.begin() + opts.pen_from, src.end());
        } else {
            const bool counts_prompt = impl_->runtime_flags.penalty_prompt;
            if (counts_prompt) {
                if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
                    pen_hist = *penalty_prompt_override;
                } else {
                    pen_hist = prompt_ids;
                }
            } else if (!prompt_ids.empty()) {
                pen_hist.push_back(prompt_ids.back());
            }
        }
        im.apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
    }
    out_first_tok = im.next_token(0, opts, rng);
    if (opts.penalties_active()) pen_hist.push_back(out_first_tok);

    out_pp_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pp0).count();
    if (on_chunk) {
        if (!on_chunk(n_p, n_p, out_pp_ms)) {
            st.kv_corrupted = true;
            st.cached_prompt.clear();
            if (slot == 0) {
                im.cached_prompt.clear();
                im.kv_corrupted = true;
            }
            return false;
        }
    }
    st.cached_prompt = prompt_ids;
    st.pos = n_p;
    st.kv_corrupted = false;
    if (slot == 0) {
        im.cached_prompt = prompt_ids;
        im.kv_valid_end = n_p;
        im.kv_corrupted = false;
    }
    return true;
}

void GlimmerEngine::batch_decode_step(const std::vector<BatchStepSlot>& slots,
                                      std::vector<int32_t>& out_next) {
    out_next.resize(slots.size());
    if (slots.empty()) return;
    auto& im = *impl_;
    if (im.max_batch <= 1 || !im.d_slot_pos[0]) {
        throw std::runtime_error("batch_decode_step requires --batch > 1");
    }
    if (im.kv_mode != KvMode::Fp16 && im.kv_mode != KvMode::Q8_0) {
        throw std::runtime_error("batch_decode_step requires --kv fp16 or --kv q8_0");
    }
    std::vector<uint8_t> seen_slot(static_cast<size_t>(im.max_batch), 0);
    for (const auto& s : slots) {
        if (s.slot < 0 || s.slot >= im.max_batch) {
            throw std::invalid_argument("batch_decode_step: invalid slot " + std::to_string(s.slot));
        }
        if (seen_slot[static_cast<size_t>(s.slot)]) {
            throw std::invalid_argument("batch_decode_step: duplicate slot " + std::to_string(s.slot));
        }
        seen_slot[static_cast<size_t>(s.slot)] = 1;
        const auto& st = im.slot_states[s.slot];
        if (st.kv_corrupted) {
            throw std::runtime_error("batch_decode_step: slot " + std::to_string(s.slot) + " KV is corrupted");
        }
        if (s.pos < 0 || s.pos >= im.slot_global_cap) {
            throw std::runtime_error("batch_decode_step: slot position out of range");
        }
        if (s.pos != st.pos) {
            throw std::runtime_error("batch_decode_step: slot " + std::to_string(s.slot) +
                                     " position mismatch (got " + std::to_string(s.pos) +
                                     ", expected " + std::to_string(st.pos) + ")");
        }
        if (s.opts && s.opts->temperature >= 1e-5f && !s.rng) {
            throw std::invalid_argument("batch_decode_step: sampled slot requires non-null rng");
        }
        if (s.opts && s.opts->penalties_active()) {
            Impl::validate_penalties(*s.opts);
        }
    }
    for (const auto& s : slots) {
        const size_t solo_extent = std::max(im.cached_prompt.size(),
                                            static_cast<size_t>(std::max(0, im.kv_valid_end)));
        if (s.slot > 0 &&
            solo_extent > static_cast<size_t>(s.slot) * static_cast<size_t>(im.slot_global_cap)) {
            im.cached_prompt.clear();
            im.kv_valid_end = 0;
            im.kv_corrupted = true;
            im.target_swa_oldest = 0;
            im.draft_kv_dirty = true;
            im.slot_states[0].cached_prompt.clear();
            im.slot_states[0].target_swa_oldest = 0;
            im.slot_states[0].pos = 0;
            im.slot_states[0].kv_corrupted = true;
            break;
        }
    }
    std::vector<int32_t> b_tok(Impl::kMaxDraft), b_next(Impl::kMaxDraft);
    std::vector<int> b_pos(Impl::kMaxDraft), b_slot(Impl::kMaxDraft);
    std::vector<const SampleOptions*> b_opts(Impl::kMaxDraft);
    std::vector<std::mt19937_64*> b_rng(Impl::kMaxDraft);
    std::vector<const std::vector<int32_t>*> b_pen(Impl::kMaxDraft);

    for (size_t off = 0; off < slots.size(); off += Impl::kMaxDraft) {
        const int B = static_cast<int>(std::min<size_t>(Impl::kMaxDraft, slots.size() - off));
        for (int r = 0; r < B; ++r) {
            const auto& s = slots[off + r];
            b_tok[r] = s.tok;
            b_pos[r] = s.pos;
            b_slot[r] = s.slot;
            b_opts[r] = s.opts;
            b_rng[r] = s.rng;
            b_pen[r] = s.pen_hist;
        }
        im.forward_batch_step(b_tok.data(), b_pos.data(), b_slot.data(),
                              b_opts.data(), b_rng.data(), b_pen.data(),
                              B, b_next.data());
        for (int r = 0; r < B; ++r) {
            const auto& s = slots[off + r];
            auto& st = im.slot_states[s.slot];
            if (s.pos == static_cast<int>(st.cached_prompt.size())) {
                st.cached_prompt.push_back(s.tok);
            }
            st.pos = s.pos + 1;
            if (im.target_swa_ring_cap > 0) {
                const int64_t evicted = static_cast<int64_t>(s.pos) + 1 - im.target_swa_ring_cap;
                if (evicted > st.target_swa_oldest) st.target_swa_oldest = evicted;
            }
            if (s.slot == 0) {
                im.draft_kv_dirty = true;
                im.target_swa_oldest = st.target_swa_oldest;
                im.kv_valid_end = s.pos + 1;
                if (s.pos == static_cast<int>(im.cached_prompt.size())) {
                    im.cached_prompt.push_back(s.tok);
                }
            }
            out_next[off + r] = b_next[r];
        }
    }
}

std::vector<BatchResult> GlimmerEngine::generate_batch(const std::vector<BatchReq>& reqs) {
    std::vector<BatchResult> results(reqs.size());
    if (reqs.empty()) return results;
    auto& im = *impl_;
    const bool kv_batch_ok = (im.max_batch > 1 &&
                              (im.kv_mode == KvMode::Fp16 || im.kv_mode == KvMode::Q8_0));
    const bool use_slots = kv_batch_ok && (reqs.size() >= 2 || reqs[0].slot > 0);
    if (!use_slots) {
        for (const auto& r : reqs) {
            if (r.prompt_ids.empty() || r.max_tokens < 1 ||
                static_cast<int64_t>(r.prompt_ids.size()) + r.max_tokens > im.max_ctx) {
                throw std::runtime_error("generate_batch: prompt + max_tokens exceeds max_context");
            }
            if (r.opts.penalties_active()) Impl::validate_penalties(r.opts);
        }
        for (size_t i = 0; i < reqs.size(); ++i) {
            results[i].slot = reqs[i].slot;
            results[i].ids = generate(reqs[i].prompt_ids, reqs[i].max_tokens, reqs[i].opts,
                                      reqs[i].reuse_prefix, results[i].stats);
        }
        return results;
    }

    const auto& cfg = im.model.cfg;
    const size_t n_req = reqs.size();
    if (n_req > static_cast<size_t>(im.max_batch)) {
        throw std::runtime_error("Batch size (" + std::to_string(n_req) +
                                 ") exceeds configured --batch slot count (" +
                                 std::to_string(im.max_batch) + ")");
    }
    // Preflight all requests (slot bounds, uniqueness, capacity, penalties) before writing any KV.
    std::vector<uint8_t> seen_slot(static_cast<size_t>(im.max_batch), 0);
    std::vector<int> req_slots(n_req, 0);
    for (size_t i = 0; i < n_req; ++i) {
        const auto& r = reqs[i];
        const int slot_id = r.slot;
        if (slot_id < 0 || slot_id >= im.max_batch) {
            throw std::invalid_argument("generate_batch: invalid slot " + std::to_string(slot_id));
        }
        if (seen_slot[static_cast<size_t>(slot_id)]) {
            throw std::invalid_argument("generate_batch: duplicate slot " + std::to_string(slot_id));
        }
        seen_slot[static_cast<size_t>(slot_id)] = 1;
        req_slots[i] = slot_id;
        if (r.prompt_ids.empty() || r.max_tokens < 1 ||
            static_cast<int64_t>(r.prompt_ids.size()) + r.max_tokens > im.slot_global_cap) {
            throw std::runtime_error("generate_batch: prompt + max_tokens exceeds slot capacity (" +
                                     std::to_string(im.slot_global_cap) + ")");
        }
        if (r.opts.penalties_active()) {
            Impl::validate_penalties(r.opts);
        }
    }

    struct ActiveSlot {
        size_t req_idx = 0;
        int slot_id = 0;
        int pos = 0;
        int32_t last_tok = 0;
        bool done = false;
        std::mt19937_64 rng;
        std::vector<int32_t> pen_hist;
    };

    const auto t_wall0 = std::chrono::steady_clock::now();
    std::vector<ActiveSlot> active;
    active.reserve(n_req);
    const auto t_pp0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n_req; ++i) {
        const auto& r = reqs[i];
        const int slot_id = req_slots[i];
        results[i].slot = slot_id;
        results[i].stats.prompt_tokens = static_cast<int>(r.prompt_ids.size());
        ActiveSlot as;
        as.req_idx = i;
        as.slot_id = slot_id;
        as.rng.seed(r.opts.seed ? r.opts.seed : 42ULL);
        int32_t first_tok = 0;
        int cached = 0, fresh = 0;
        double slot_pp_ms = 0.0;
        prefill_slot(slot_id, r.prompt_ids, r.max_tokens, r.opts, r.reuse_prefix,
                     as.rng, as.pen_hist, first_tok, cached, fresh, slot_pp_ms);
        results[i].stats.cached_tokens = cached;
        results[i].ids.push_back(first_tok);
        as.pos = static_cast<int>(r.prompt_ids.size());
        as.last_tok = first_tok;
        as.done = (first_tok == cfg.eos_id || first_tok == cfg.eot_id || r.max_tokens <= 1);
        active.push_back(std::move(as));
    }
    const double pp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pp0).count();

    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<BatchStepSlot> step_slots;
    std::vector<size_t> live_idx;
    std::vector<int32_t> next_toks;
    int rounds = 0;
    while (true) {
        step_slots.clear();
        live_idx.clear();
        for (size_t a = 0; a < active.size(); ++a) {
            if (!active[a].done) {
                const auto& s = active[a];
                const auto& r = reqs[s.req_idx];
                step_slots.push_back({s.slot_id, s.pos, s.last_tok, &r.opts, &active[a].rng, &s.pen_hist});
                live_idx.push_back(a);
            }
        }
        if (step_slots.empty()) break;
        batch_decode_step(step_slots, next_toks);
        for (size_t k = 0; k < live_idx.size(); ++k) {
            auto& s = active[live_idx[k]];
            const int32_t tok = next_toks[k];
            results[s.req_idx].ids.push_back(tok);
            if (reqs[s.req_idx].opts.penalties_active()) s.pen_hist.push_back(tok);
            s.last_tok = tok;
            s.pos += 1;
            if (tok == cfg.eos_id || tok == cfg.eot_id ||
                static_cast<int>(results[s.req_idx].ids.size()) >= reqs[s.req_idx].max_tokens) {
                s.done = true;
            }
        }
        ++rounds;
    }
    const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    for (size_t i = 0; i < n_req; ++i) {
        auto& st = results[i].stats;
        st.generated_tokens = static_cast<int>(results[i].ids.size());
        st.rounds = rounds;
        st.pp_s = pp_s;
        st.decode_s = dec_s;
        st.wall_s = wall_s;
        st.tok_s = (dec_s > 0.0) ? (st.generated_tokens / dec_s) : 0.0;
    }
    return results;
}

} // namespace strata::glimmer
