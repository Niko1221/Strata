// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_strata.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <cerrno>
#include "nc_dflash2.cuh"

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}

// The grouped MXFP4 TC kernels (k_mxfp4_w{1,2}_tc_grouped) additionally carry an fp16 WMMA branch that
// compiles from sm_70 (Volta): BF16 WMMA needs sm_80+, but fp16 WMMA works there, so those two kernels
// extend the TC expert path down to Volta. Everything else (bf16 WMMA strata/DSA kernels) stays sm_80+.
// STRATA_NC_FP16_TC=0 forces the generic grouped path back on (kill switch / A-B baseline).
static inline bool nc_fp16_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    static const int env_fp16_tc = []() {
        const char* e = std::getenv("STRATA_NC_FP16_TC");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    return env_fp16_tc != 0 && sm >= 70;
#endif
}

// On HIP the grouped MXFP4 WMMA TC kernels are compiled out, but the generic grouped kernels run
// groups of up to 8 tokens. That is enough to stream cold host-RAM MXFP4 experts over PCIe during
// prefill (STRATA_PCIE_COLD_PREFILL=1); the K-quant grouped path stays CUDA-only.
static inline bool nc_hip_generic_cold_ok(bool is_kquant) {
#if defined(STRATA_USE_HIP)
    return !is_kquant;
#else
    (void)is_kquant; return false;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

// Routed-expert tensors are host-resident unless promoted into a VRAM LRU slot; everything else uploaded to the GPU
// is dense. token_embd.weight is also host-resident (staged per prompt token), so it does not consume VRAM either.
static inline bool nc_gguf_is_routed_expert_tensor(const std::string& name) {
    return name.find("ffn_up_exps.") != std::string::npos ||
           name.find("ffn_down_exps.") != std::string::npos ||
           name.find("ffn_gate_exps.") != std::string::npos;
}

// Split a GGUF directory's tensor bytes into resident dense weights and routed-expert bodies. MXFP4_BLK dense
// linears are converted to BF16 at upload, so count their BF16 footprint for the prefill-chunk VRAM headroom.
static void nc_gguf_account_vram(const NcGgufDir& src, size_t& dense_bytes, size_t& expert_bytes,
                                 bool skip_output = false) {
    for (const auto& kv : src.tensors()) {
        const GgufTensorInfo& ti = kv.second;
        if (nc_gguf_is_routed_expert_tensor(kv.first)) {
            expert_bytes += (size_t)ti.nbytes;
            continue;
        }
        if (kv.first == "token_embd.weight") continue;
        // An external MTP GGUF shares the trunk's output head; its own output.weight is never uploaded.
        if (skip_output && kv.first == "output.weight") continue;
        size_t nb = (size_t)ti.nbytes;
        if (ti.qtype == NcQuantType::MXFP4_BLK && ti.dims.size() >= 2) {
            const size_t K = (size_t)ti.dims[0];
            const size_t N = (size_t)ti.dims[1];
            if (K > 0 && N > 0) {
                const size_t bf16_b = N * K * 2u;
                if (bf16_b > nb) nb = bf16_b;
            }
        }
        dense_bytes += nb;
    }
}

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

// Exact E4M3FN bits of a value that is already representable in E4M3FN (output of host_e4m3fn_roundtrip).
static inline uint8_t host_e4m3fn_bits(float r) {
    const uint8_t sgn = (r < 0.0f) ? 0x80u : 0x00u;
    const float a = std::fabs(r);
    if (a == 0.0f) return sgn;
    if (a < 0.015625f) return (uint8_t)(sgn | (uint8_t)std::lrintf(a * 512.0f));           // subnormal: m * 2^-9
    int e = 0;
    const float f = std::frexp(a, &e);                                                     // a = f * 2^e, f in [0.5, 1)
    const int E = e - 1 + 7;
    const int m = (int)std::lrintf((f * 2.0f - 1.0f) * 8.0f);
    return (uint8_t)(sgn | (uint8_t)(E << 3) | (uint8_t)m);
}

// Opt-in load-time conversion of BF16 dense linears (decode reads every dense byte per token):
//   STRATA_NC_DENSE_FP8=1 : weights trained with a power-of-two `.qscale_weight` (FP8 QAT) -> FP8_B32, bit-exact with
//                           the BF16 path, which already rounds them through E4M3 at load.
//   STRATA_NC_DENSE_Q8=1  : other BF16 linears -> Q8_0 (llama.cpp reference rounding). Router gates stay BF16.
static inline bool nc_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && std::atoi(v) > 0;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, Strata S_K, or .strata v3.1 mixed!)
    ExpertBytes eb;
    bool is_kquant = false;
    bool is_strata_mixed = false;
    const NcStrataFile* strata_src = nullptr;
    int strata_moe_layer_idx = -1;
    std::vector<uint8_t>  strata_w1_code;
    std::vector<uint8_t>  strata_w2_code;
    std::vector<uint32_t> strata_dn_off;
    std::vector<uint32_t> strata_body_b;
    std::vector<size_t>   strata_vram_off;
    std::vector<size_t>   strata_slot_off;
    std::vector<size_t>   strata_slot_cap;
    std::vector<size_t>   strata_peer_off;
    std::vector<size_t>   strata_host_off;
    size_t strata_vram_bytes = 0;
    size_t strata_peer_bytes = 0;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    size_t numa_off = SIZE_MAX;         // STRATA_NC_NUMA_SPLIT: host slices at or past this offset live on node 1
    bool numa_rows = false;             // STRATA_NC_NUMA_ROWS: each expert's first half of rows on node 0, second on node 1
    bool host_arena_pinned = false;     // STRATA_NC_PIN_COLD=1: cudaHostRegister'ed, cold PCIe prefill DMAs straight from it
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const {
        return (is_strata_mixed && !strata_slot_off.empty())
            ? (d_expert_pool + strata_slot_off[(size_t)slot])
            : (d_expert_pool + (size_t)slot * eb.total());
    }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
    // Optional DMTP-5 4-slot LoRA rank-64 adapters for draft steps d=1..4
    bool has_dmtp5 = false;
    int dmtp5_rank = 64;
    int dmtp5_slots = 4;
    __nv_bfloat16* d_dmtp5_lora_A = nullptr;   // [4, 64, 6144]
    __nv_bfloat16* d_dmtp5_lora_B = nullptr;   // [4, 3072, 64]
    float*         d_dmtp5_pos_emb = nullptr;  // [4, 3072]
    __nv_bfloat16* d_dmtp5_tmp = nullptr;      // [64]
    __nv_bfloat16* d_dmtp5_delta = nullptr;    // [3072]
};

struct alignas(16) StrataTaskPacket {
    static constexpr int MAX_K = 16;
    NcStrataMoeTask tasks[MAX_K];
};

struct alignas(16) StrataGroupPacket {
    static constexpr int MAX_TASKS = 64;
    NcStrataMoeGroup groups[MAX_TASKS];
    int32_t          tok_idx[MAX_TASKS];
    float            weights[MAX_TASKS];
};

struct ExpertHit {
    int32_t tok;
    int32_t slot;   // t * K + k: unique router slot for deterministic slot-ordered MoE combine
    float   wt;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    int32_t        slot_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    int32_t        slot_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    NcBlockQ8_1_G64*   d_strata_lat_q8 = nullptr;
    NcBlockQ8_1_G64*   d_strata_inter_q8 = nullptr;
    NcStrataMoeGroup*  d_strata_groups = nullptr;
    NcStrataMoeGroup*  h_strata_groups = nullptr;
    StrataTaskPacket*  d_strata_task_pkt = nullptr;
    StrataTaskPacket*  h_strata_task_pkt = nullptr;
    StrataTaskPacket*  dm_strata_task_pkt = nullptr;
    StrataGroupPacket* d_strata_group_pkt = nullptr;
    StrataGroupPacket* h_strata_group_pkt = nullptr;
    StrataGroupPacket* dm_strata_group_pkt = nullptr;
    uint8_t*           d_draft32k_w = nullptr;
    uint8_t*           d_draft32k_s = nullptr;
    int32_t*           d_draft32k_ids = nullptr;
    int                draft32k_n = 0;
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_slot[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_slot[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_moe_slot_out = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    int32_t*        d_task_slot = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    int32_t* h_task_slot = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    // STRATA_NC_KCOPY: device views of the mapped router-out and group-packet buffers; the small copies run on the SMs.
    uint8_t*        dm_router_d2h = nullptr;
    GpuGroupPacket* dm_group_pkt = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    // STRATA_NC_CPU_SIGNAL: the CPU pool raises this mapped flag; the stream waits on it on the GPU (no host round trip).
    uint32_t*      h_cpu_flag = nullptr;
    uint32_t*      d_cpu_flag = nullptr;
    uint32_t*      d_cpu_flag_to = nullptr;
    uint32_t       cpu_flag_seq = 0;
    // STRATA_NC_CPU_ZEROCOPY: device view of the mapped ring. At decode the add kernel reads the CPU experts' output
    // straight over PCIe, instead of a 3 KB H2D that queues behind a 3.3 MB expert promotion on the copy engine.
    float*         d_latent_cpu_ring_map[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_df2_taps_tmp = nullptr;    // --gpus 2 remote DFlash2 tap staging [max_ingest_chunk, 5*H]
    float*         d_df2_readout_tmp = nullptr; // --gpus 2 copy of gl.d_readout_logit [R]
    cudaEvent_t    ev_df2_tap = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;
    int32_t*       h_cand_cnt = nullptr;
    float*         h_cand_val = nullptr;
    int32_t*       h_cand_id = nullptr;
    float*         h_spec_logits = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_slot[i])     { cudaFreeHost(h_cold_slot[i]); h_cold_slot[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_slot[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_slot); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        free_host(h_strata_groups);
        free_host(h_strata_task_pkt);
        free_host(h_strata_group_pkt);
        d_strata_lat_q8 = nullptr; d_strata_inter_q8 = nullptr;
        d_strata_groups = nullptr; d_strata_task_pkt = nullptr; d_strata_group_pkt = nullptr;
        dm_strata_task_pkt = nullptr; dm_strata_group_pkt = nullptr;
        dm_router_d2h = nullptr; dm_group_pkt = nullptr;
        d_draft32k_w = nullptr; d_draft32k_s = nullptr; d_draft32k_ids = nullptr; draft32k_n = 0;
        free_host(h_cand_cnt);
        free_host(h_cand_val);
        free_host(h_cand_id);
        free_host(h_spec_logits);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; d_latent_cpu_ring_map[i] = nullptr; }
            if (i == 0 && h_cpu_flag) { cudaFreeHost(h_cpu_flag); h_cpu_flag = nullptr; d_cpu_flag = d_cpu_flag_to = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (d_rb_desc) { cudaFree(d_rb_desc); d_rb_desc = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        if (ev_df2_tap) { cudaEventDestroy(ev_df2_tap); ev_df2_tap = nullptr; }
        d_df2_taps_tmp = nullptr;
        d_df2_readout_tmp = nullptr;
        h2d_groups_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    float* d_latent_in_f32 = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    float* d_moe_slot_out = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    NcBlockQ8_1_G64* d_strata_lat_q8 = nullptr;
    NcBlockQ8_1_G64* d_strata_inter_q8 = nullptr;
    NcStrataMoeGroup* d_strata_groups = nullptr;
    StrataTaskPacket* d_strata_task_pkt = nullptr;
    StrataGroupPacket* d_strata_group_pkt = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    int32_t* d_task_slot = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    float*         h_latent_in_f32_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    int32_t* h_task_slot = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;
    NcStrataMoeGroup* h_strata_groups = nullptr;
    StrataTaskPacket* h_strata_task_pkt = nullptr;
    StrataGroupPacket* h_strata_group_pkt = nullptr;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t* d_wait_timed_out = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_in_f32_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_slot); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_strata_groups); free_host(h_strata_task_pkt); free_host(h_strata_group_pkt);
        d_latent_in_f32 = nullptr; d_strata_lat_q8 = nullptr; d_strata_inter_q8 = nullptr;
        d_strata_groups = nullptr; d_strata_task_pkt = nullptr; d_strata_group_pkt = nullptr;
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        d_wait_timed_out = nullptr;
        seq = 0;
        dev_id = -1;
    }
};


struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcStrataFile strata_file;
    NcStrataFile mtp_strata_file;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool is_strata = false;
    double pcie_frac = 1.0;   // --pcie-frac: share of cold experts streamed over PCIe (needs cold staging on)
    double pcie_frac_now = -1.0;   // effective share for this request (adaptive: set in forward_input_impl)
    int  mix_chunk = 0;   // STRATA_NC_MIX_CHUNK: prefill sub-chunk for mixer / dense FFN / shared expert (0 = whole chunk)
    bool has_mtp_gguf = false;
    bool has_mtp_strata = false;
    bool tok_emb_fwht128 = false;
    std::vector<float> strata_strp_prior; // [28 * 512] from Section 2
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;
    NcDFlash2 dflash2;
    // DFlash2 adaptive depth: measured wall-clock cost (ms, EMA) of one verify pass of n tokens, and of one draft pass.
    double df2_vcost[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double df2_draft_ms = 0.0;
    bool df2_measured() const {
        for (int i = 1; i <= 7; ++i) if (df2_vcost[i] > 0) return true;
        return false;
    }
    // Verify cost of n tokens: the measured EMA when there is one, else a line fitted to the measured points
    // (no hardcoded constant: before the first verify there is no estimate and the caller keeps the full depth).
    double df2_vcost_at(int n) const {
        if (n < 1) n = 1;
        if (n <= 7 && df2_vcost[n] > 0) return df2_vcost[n];
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int pts = 0;
        for (int i = 1; i <= 7; ++i) {
            if (df2_vcost[i] <= 0) continue;
            sx += i; sy += df2_vcost[i]; sxx += (double)i * i; sxy += i * df2_vcost[i]; ++pts;
        }
        if (pts == 0) return 0.0;
        if (pts == 1) {
            const int m = (int)sx;
            return df2_vcost[m] * (double)n / (double)m;
        }
        const double den = pts * sxx - sx * sx;
        double slope = den > 0 ? (pts * sxy - sx * sy) / den : 0.0;
        if (slope < 0) slope = 0.0;
        double icpt = (sy - slope * sx) / pts;
        if (icpt < 0) icpt = 0.0;
        return icpt + slope * (double)n;
    }
    // k in [0..kmax] maximizing expected tokens/ms; probs[i] = P(draft i accepted | previous accepted)
    int df2_pick_k(const float* probs, int kmax) const {
        int best_k = 0;
        double best = 1.0 / (df2_draft_ms + df2_vcost_at(1));
        double reach = 1.0, ev = 0.0;
        for (int k = 1; k <= kmax; ++k) {
            reach *= (double)probs[k - 1];
            ev += reach;
            const double tps = (1.0 + ev) / (df2_draft_ms + df2_vcost_at(k + 1));
            if (tps > best) { best = tps; best_k = k; }
        }
        return best_k;
    }
    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    // Tree-DFlash2 verify step: for one forward_tokens call, the device parent row of each verify row
    // (nullptr = no tree). The GDP recurrence, the DSA attention and the DSA indexer read it.
    const int32_t* df2_tree_parent = nullptr;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    bool check_peer_wait(std::string& err) const {
        if (!peer.active() || peer.h_done_flag == nullptr || peer.h_done_flag[1] == 0u) return true;
        err = "Peer GPU direct-signal wait timed out or aborted";
        return false;
    }
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, std::string& err, size_t keep_free_b = 0) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            // Honour --vram-reserve-gb while the context grows: once a new chunk would eat into the
            // reserve (kept free for the vision encoder and cuBLAS workspaces), take the chunk from the
            // expert pool instead of from free VRAM.
            if (stats && keep_free_b) {
                size_t fb = 0, tb = 0;
                int prev_dev = -1;
                cudaGetDevice(&prev_dev);
                const bool got = cudaSetDevice(g.dev_id) == cudaSuccess && cudaMemGetInfo(&fb, &tb) == cudaSuccess;
                if (prev_dev >= 0 && prev_dev != g.dev_id) cudaSetDevice(prev_dev);
                if (got && fb < keep_free_b + gran) {
                    if (auto h = borrow_expert_chunk(g, *stats)) return h;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            const size_t keep_free_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, err, keep_free_b)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;

    // ---- Host-RAM conversation cache (--conversation-cache-mib) ----
    // The VRAM checkpoints above hold only GDP state: once another conversation overwrites the DSA K/V rows,
    // they are invalidated and the next turn of the first conversation is prefilled again from token 0.
    // Each RamConv keeps a host copy of the DSA K/V and indexer-K rows [0, tokens.size()) of one
    // conversation plus its checkpoints (pos <= tokens.size()). A prompt that matches a RamConv checkpoint
    // further than any VRAM checkpoint gets the rows copied back, and the checkpoint joins the VRAM ring.
    // A growing conversation copies only its new rows. Off with MTP (its KV is not kept) and for prompts
    // with images (their placeholder token ids do not identify the picture).
    struct RamConv {
        std::vector<int> tokens;
        std::vector<std::vector<uint8_t>> k, v, idx;  // per DSA cache (dsa_idx)
        std::vector<int> mtp_tokens;
        std::vector<uint8_t> mtp_k, mtp_v, mtp_idx;   // MTP DSA cache when mtp.loaded
        std::vector<PrefixCheckpoint> cps;
        uint64_t last_use = 0;
        size_t bytes = 0;
    };
    static constexpr size_t kRamCpsPerConv = 8;
    std::vector<RamConv> ram_convs;
    uint64_t ram_clock = 0;
    uint64_t ram_evictions = 0;

    static size_t ram_cp_bytes(const PrefixCheckpoint& c) {
        size_t b = (c.tokens.size() + c.mtp_tokens.size()) * sizeof(int) + c.saved_last_h.size() * 2;
        for (const auto& s : c.gdp) b += s.q_conv.size() + s.k_conv.size() + s.v_conv.size() + s.ssm.size();
        return b;
    }
    static void ram_recount(RamConv& c) {
        size_t b = (c.tokens.size() + c.mtp_tokens.size()) * sizeof(int);
        for (const auto& x : c.k) b += x.size();
        for (const auto& x : c.v) b += x.size();
        for (const auto& x : c.idx) b += x.size();
        b += c.mtp_k.size() + c.mtp_v.size() + c.mtp_idx.size();
        for (const auto& cp : c.cps) b += ram_cp_bytes(cp);
        c.bytes = b;
    }
    size_t ram_total_bytes() const {
        size_t b = 0;
        for (const auto& c : ram_convs) b += c.bytes;
        return b;
    }

    // Copy rows [r0, r1) of every DSA cache between VRAM and `c` (to_host grows c's buffers to r1 rows).
    bool ram_copy_rows(RamConv& c, int r0, int r1, bool to_host, size_t kv_row_b, size_t idx_row_b, std::string& err) {
        if (r1 <= r0) return true;
        const size_t n_dsa = dsa_caches.size();
        if (to_host) {
            c.k.resize(n_dsa); c.v.resize(n_dsa); c.idx.resize(n_dsa);
            for (size_t d = 0; d < n_dsa; ++d) {
                c.k[d].resize((size_t)r1 * kv_row_b);
                c.v[d].resize((size_t)r1 * kv_row_b);
                c.idx[d].resize((size_t)r1 * idx_row_b);
            }
        } else if (c.k.size() != n_dsa) {
            err = "conversation cache: entry does not match the DSA layout";
            return false;
        }
        const size_t ko = (size_t)r0 * kv_row_b, kn = (size_t)(r1 - r0) * kv_row_b;
        const size_t io = (size_t)r0 * idx_row_b, in = (size_t)(r1 - r0) * idx_row_b;
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            const int d = bw.spec.dsa_idx;
            auto& g = gpus[(size_t)bw.gpu_slot];
            auto& dc = dsa_caches[(size_t)d];
            if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "conversation cache: cudaSetDevice failed"; return false; }
            uint8_t* dk = static_cast<uint8_t*>(dc.k_cache) + ko;
            uint8_t* dv = static_cast<uint8_t*>(dc.v_cache) + ko;
            uint8_t* di = reinterpret_cast<uint8_t*>(dc.idx_k_cache) + io;
            uint8_t* hk = c.k[(size_t)d].data() + ko;
            uint8_t* hv = c.v[(size_t)d].data() + ko;
            uint8_t* hi = c.idx[(size_t)d].data() + io;
            cudaError_t e = to_host
                ? cudaMemcpyAsync(hk, dk, kn, cudaMemcpyDeviceToHost, g.stream)
                : cudaMemcpyAsync(dk, hk, kn, cudaMemcpyHostToDevice, g.stream);
            if (e == cudaSuccess) e = to_host
                ? cudaMemcpyAsync(hv, dv, kn, cudaMemcpyDeviceToHost, g.stream)
                : cudaMemcpyAsync(dv, hv, kn, cudaMemcpyHostToDevice, g.stream);
            if (e == cudaSuccess) e = to_host
                ? cudaMemcpyAsync(hi, di, in, cudaMemcpyDeviceToHost, g.stream)
                : cudaMemcpyAsync(di, hi, in, cudaMemcpyHostToDevice, g.stream);
            if (e != cudaSuccess) { err = std::string("conversation cache copy: ") + cudaGetErrorString(e); return false; }
        }
        for (auto& g : gpus) {
            cudaSetDevice(g.dev_id);
            const cudaError_t e = cudaStreamSynchronize(g.stream);
            if (e != cudaSuccess) { err = std::string("conversation cache sync: ") + cudaGetErrorString(e); return false; }
        }
        return true;
    }

    // Copy rows [r0, r1) of the MTP DSA cache between VRAM and `c`.
    bool ram_copy_mtp_rows(RamConv& c, int r0, int r1, bool to_host, size_t kv_row_b, size_t idx_row_b, std::string& err) {
        if (!mtp.loaded || r1 <= r0) return true;
        if (to_host) {
            c.mtp_k.resize((size_t)r1 * kv_row_b);
            c.mtp_v.resize((size_t)r1 * kv_row_b);
            c.mtp_idx.resize((size_t)r1 * idx_row_b);
        } else if (c.mtp_k.size() < (size_t)r1 * kv_row_b || c.mtp_v.size() < (size_t)r1 * kv_row_b ||
                   c.mtp_idx.size() < (size_t)r1 * idx_row_b) {
            err = "conversation cache: MTP entry shorter than checkpoint";
            return false;
        }
        auto& g = gpus[(size_t)mtp.gpu_slot];
        if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "conversation cache: MTP cudaSetDevice failed"; return false; }
        const size_t ko = (size_t)r0 * kv_row_b, kn = (size_t)(r1 - r0) * kv_row_b;
        const size_t io = (size_t)r0 * idx_row_b, in = (size_t)(r1 - r0) * idx_row_b;
        uint8_t* dk = static_cast<uint8_t*>(mtp.cache.k_cache) + ko;
        uint8_t* dv = static_cast<uint8_t*>(mtp.cache.v_cache) + ko;
        uint8_t* di = reinterpret_cast<uint8_t*>(mtp.cache.idx_k_cache) + io;
        uint8_t* hk = c.mtp_k.data() + ko;
        uint8_t* hv = c.mtp_v.data() + ko;
        uint8_t* hi = c.mtp_idx.data() + io;
        cudaError_t e = to_host
            ? cudaMemcpyAsync(hk, dk, kn, cudaMemcpyDeviceToHost, g.stream)
            : cudaMemcpyAsync(dk, hk, kn, cudaMemcpyHostToDevice, g.stream);
        if (e == cudaSuccess) e = to_host
            ? cudaMemcpyAsync(hv, dv, kn, cudaMemcpyDeviceToHost, g.stream)
            : cudaMemcpyAsync(dv, hv, kn, cudaMemcpyHostToDevice, g.stream);
        if (e == cudaSuccess) e = to_host
            ? cudaMemcpyAsync(hi, di, in, cudaMemcpyDeviceToHost, g.stream)
            : cudaMemcpyAsync(di, hi, in, cudaMemcpyHostToDevice, g.stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(g.stream);
        if (e != cudaSuccess) { err = std::string("conversation cache MTP copy: ") + cudaGetErrorString(e); return false; }
        return true;
    }

    static int vec_lcp(const std::vector<int>& a, const std::vector<int>& b) {
        const int n = std::min((int)a.size(), (int)b.size());
        int l = 0;
        while (l < n && a[(size_t)l] == b[(size_t)l]) ++l;
        return l;
    }

    // Called with every new VRAM checkpoint `cp` (the DSA rows [0, cp.pos) are resident and match cp.tokens).
    void ram_save(const PrefixCheckpoint& cp, const NcConfig& cfg, const NcEngineOpts& opts) {
        if (opts.conv_cache_mib <= 0 || cp.pos <= 0 || cp.pos < opts.conv_cache_min_tokens || (int)cp.tokens.size() != cp.pos) return;
        for (int t : cp.tokens) if (t < 0) return;
        if (mtp.loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return;
            for (int t : cp.mtp_tokens) if (t < 0) return;
        }
        const size_t budget = (size_t)opts.conv_cache_mib * 1048576u;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, opts.kv_type);
        const size_t idx_row_b = (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
        const int P = cp.pos;
        const int MP = mtp.loaded ? cp.mtp_pos : 0;
        const auto t0 = std::chrono::steady_clock::now();

        int bi = -1, blcp = 0;
        for (size_t i = 0; i < ram_convs.size(); ++i) {
            const auto& t = ram_convs[i].tokens;
            const int n = std::min((int)t.size(), P);
            int l = 0;
            while (l < n && t[(size_t)l] == cp.tokens[(size_t)l]) ++l;
            if (l > blcp) { blcp = l; bi = (int)i; }
        }
        std::string err;
        int copied = 0;
        size_t ci = 0;
        bool new_entry = false;
        if (bi >= 0 && blcp == (int)ram_convs[(size_t)bi].tokens.size()) {
            // The same conversation, grown: copy only the new rows.
            ci = (size_t)bi;
            RamConv& c = ram_convs[ci];
            if (P > blcp) {
                if (!ram_copy_rows(c, blcp, P, true, kv_row_b, idx_row_b, err)) {
                    std::fprintf(stderr, "[nc] conversation cache: save failed (%s), entry dropped\n", err.c_str());
                    ram_convs.erase(ram_convs.begin() + bi);
                    return;
                }
                copied = P - blcp;
                c.tokens = cp.tokens;
            }
            if (mtp.loaded) {
                const int ml = vec_lcp(c.mtp_tokens, cp.mtp_tokens);
                if (ml < (int)c.mtp_tokens.size()) {
                    c.mtp_k.resize((size_t)ml * kv_row_b);
                    c.mtp_v.resize((size_t)ml * kv_row_b);
                    c.mtp_idx.resize((size_t)ml * idx_row_b);
                    c.mtp_tokens.resize((size_t)ml);
                    c.cps.erase(std::remove_if(c.cps.begin(), c.cps.end(), [&](const PrefixCheckpoint& x) { return x.mtp_pos > ml; }),
                                c.cps.end());
                }
                if (MP > ml) {
                    if (!ram_copy_mtp_rows(c, ml, MP, true, kv_row_b, idx_row_b, err)) {
                        std::fprintf(stderr, "[nc] conversation cache: save failed (%s), entry dropped\n", err.c_str());
                        ram_convs.erase(ram_convs.begin() + bi);
                        return;
                    }
                    c.mtp_tokens = cp.mtp_tokens;
                }
            }
        } else if (bi >= 0 && blcp >= 256 &&
                   (int)ram_convs[(size_t)bi].tokens.size() - blcp <= 32768 &&
                   2 * ((int)ram_convs[(size_t)bi].tokens.size() - blcp) <= blcp) {
            // The next turn of the same conversation: the client sent the last answer back in a different form
            // (without its reasoning, say), so only a short generated tail differs. Cut the tail and grow in place
            // instead of keeping a second copy of the whole conversation.
            ci = (size_t)bi;
            RamConv& c = ram_convs[ci];
            for (auto& x : c.k) x.resize((size_t)blcp * kv_row_b);
            for (auto& x : c.v) x.resize((size_t)blcp * kv_row_b);
            for (auto& x : c.idx) x.resize((size_t)blcp * idx_row_b);
            c.tokens.resize((size_t)blcp);
            int ml = 0;
            if (mtp.loaded) {
                ml = vec_lcp(c.mtp_tokens, cp.mtp_tokens);
                c.mtp_k.resize((size_t)ml * kv_row_b);
                c.mtp_v.resize((size_t)ml * kv_row_b);
                c.mtp_idx.resize((size_t)ml * idx_row_b);
                c.mtp_tokens.resize((size_t)ml);
            }
            c.cps.erase(std::remove_if(c.cps.begin(), c.cps.end(), [&](const PrefixCheckpoint& x) {
                return x.pos > blcp || (mtp.loaded && x.mtp_pos > ml);
            }), c.cps.end());
            if (!ram_copy_rows(c, blcp, P, true, kv_row_b, idx_row_b, err) ||
                (mtp.loaded && !ram_copy_mtp_rows(c, ml, MP, true, kv_row_b, idx_row_b, err))) {
                std::fprintf(stderr, "[nc] conversation cache: save failed (%s), entry dropped\n", err.c_str());
                ram_convs.erase(ram_convs.begin() + bi);
                return;
            }
            copied = P - blcp;
            c.tokens = cp.tokens;
            if (mtp.loaded) c.mtp_tokens = cp.mtp_tokens;
        } else {
            // A new conversation, or a branch of a cached one that keeps its own long tail (a sub-agent sharing
            // the system prompt, an edited earlier turn): the common rows are copied host-side, the rest from VRAM.
            RamConv nc;
            int r0 = 0;
            int mr0 = 0;
            if (bi >= 0 && blcp >= 256) {
                const RamConv& src = ram_convs[(size_t)bi];
                const size_t n_dsa = src.k.size();
                nc.k.resize(n_dsa); nc.v.resize(n_dsa); nc.idx.resize(n_dsa);
                for (size_t d = 0; d < n_dsa; ++d) {
                    nc.k[d].assign(src.k[d].begin(), src.k[d].begin() + (size_t)blcp * kv_row_b);
                    nc.v[d].assign(src.v[d].begin(), src.v[d].begin() + (size_t)blcp * kv_row_b);
                    nc.idx[d].assign(src.idx[d].begin(), src.idx[d].begin() + (size_t)blcp * idx_row_b);
                }
                if (mtp.loaded) {
                    mr0 = vec_lcp(src.mtp_tokens, cp.mtp_tokens);
                    if (mr0 > 0) {
                        nc.mtp_k.assign(src.mtp_k.begin(), src.mtp_k.begin() + (size_t)mr0 * kv_row_b);
                        nc.mtp_v.assign(src.mtp_v.begin(), src.mtp_v.begin() + (size_t)mr0 * kv_row_b);
                        nc.mtp_idx.assign(src.mtp_idx.begin(), src.mtp_idx.begin() + (size_t)mr0 * idx_row_b);
                    }
                }
                for (const auto& sc : src.cps) {
                    if (sc.pos <= blcp && (!mtp.loaded || sc.mtp_pos <= mr0)) nc.cps.push_back(sc);
                }
                r0 = blcp;
            }
            nc.tokens = cp.tokens;
            if (mtp.loaded) nc.mtp_tokens = cp.mtp_tokens;
            if (!ram_copy_rows(nc, r0, P, true, kv_row_b, idx_row_b, err) ||
                (mtp.loaded && !ram_copy_mtp_rows(nc, mr0, MP, true, kv_row_b, idx_row_b, err))) {
                std::fprintf(stderr, "[nc] conversation cache: save failed (%s)\n", err.c_str());
                return;
            }
            copied = P - r0;
            ram_convs.push_back(std::move(nc));
            ci = ram_convs.size() - 1;
            new_entry = true;
        }

        RamConv& c = ram_convs[ci];
        bool replaced = false;
        for (auto& x : c.cps) {
            if (x.pos == P) { x = cp; replaced = true; break; }
        }
        if (!replaced) {
            if (c.cps.size() >= kRamCpsPerConv) c.cps.erase(c.cps.begin());
            c.cps.push_back(cp);
        }
        c.last_use = ++ram_clock;
        ram_recount(c);
        const uint64_t keep = c.last_use;

        // Least recently used conversations go first; the one just saved only if it alone is over budget.
        size_t total = ram_total_bytes();
        int evicted = 0;
        while (total > budget && !ram_convs.empty()) {
            size_t lru = ram_convs.size();
            for (size_t i = 0; i < ram_convs.size(); ++i) {
                if (ram_convs[i].last_use == keep) continue;
                if (lru == ram_convs.size() || ram_convs[i].last_use < ram_convs[lru].last_use) lru = i;
            }
            if (lru == ram_convs.size()) {
                for (size_t i = 0; i < ram_convs.size(); ++i) if (ram_convs[i].last_use == keep) lru = i;
            }
            total -= ram_convs[lru].bytes;
            ram_convs.erase(ram_convs.begin() + (std::ptrdiff_t)lru);
            ++evicted;
        }
        ram_evictions += (uint64_t)evicted;
        if (copied > 0 || evicted > 0) {
            // The server's Monitor card counts "conversation cache: parked N tokens ... parked=P bytes=B evictions=E"
            // lines as parks: only a new entry is one. A conversation's entry growing with its next checkpoints (three
            // or four times a request) is logged as "grown", which the card does not count.
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[nc] conversation cache: %s %d tokens (%d new rows, %.1f ms) parked=%zu bytes=%zu evictions=%llu\n",
                         new_entry ? "parked" : "grown", P, copied, ms, ram_convs.size(), total,
                         (unsigned long long)ram_evictions);
        }
    }

    // Before the VRAM checkpoint search: when a RAM checkpoint matches `ids` further than every VRAM checkpoint,
    // copy its rows back (only those VRAM does not already hold) and add the checkpoint to the VRAM ring.
    void ram_restore(const int* ids, int max_match, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (opts.conv_cache_mib <= 0 || ram_convs.empty()) return;
        const int vi = prefix_kv.find_best_checkpoint_idx(ids, max_match, mtp.loaded, checkpoints);
        int best = vi >= 0 ? checkpoints[(size_t)vi].pos : 0;
        int ci = -1, cpi = -1;
        for (size_t i = 0; i < ram_convs.size(); ++i) {
            const auto& t = ram_convs[i].tokens;
            const int n = std::min((int)t.size(), max_match);
            int l = 0;
            while (l < n && t[(size_t)l] == ids[l]) ++l;
            if (l <= best) continue;
            const auto& cps = ram_convs[i].cps;
            for (size_t j = 0; j < cps.size(); ++j) {
                if (cps[j].pos <= best || cps[j].pos > l) continue;
                if (mtp.loaded) {
                    const int mp = cps[j].mtp_pos;
                    if (mp < 0 || (int)cps[j].mtp_tokens.size() != mp || (int)ram_convs[i].mtp_tokens.size() < mp) continue;
                    if (!std::equal(cps[j].mtp_tokens.begin(), cps[j].mtp_tokens.end(), ram_convs[i].mtp_tokens.begin())) continue;
                }
                best = cps[j].pos; ci = (int)i; cpi = (int)j;
            }
        }
        if (ci < 0) return;
        RamConv& c = ram_convs[(size_t)ci];
        const PrefixCheckpoint& cp = c.cps[(size_t)cpi];
        const int P = cp.pos;
        const int MP = mtp.loaded ? cp.mtp_pos : 0;
        const auto t0 = std::chrono::steady_clock::now();
        int r0 = 0;
        {
            const int n = std::min((int)prefix_kv.kv_tokens.size(), P);
            while (r0 < n && prefix_kv.kv_tokens[(size_t)r0] == c.tokens[(size_t)r0]) ++r0;
        }
        int mr0 = 0;
        if (mtp.loaded && MP > 0) {
            const int mn = std::min((int)prefix_kv.mtp_kv_tokens.size(), MP);
            while (mr0 < mn && prefix_kv.mtp_kv_tokens[(size_t)mr0] == cp.mtp_tokens[(size_t)mr0]) ++mr0;
        }
        std::string err;
        if (!ensure_kv_mapped(std::max(P, MP), cfg, opts, stats, err)) {
            std::fprintf(stderr, "[nc] conversation cache: restore skipped (%s)\n", err.c_str());
            return;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, opts.kv_type);
        const size_t idx_row_b = (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
        if (r0 < P) {
            if (!ram_copy_rows(c, r0, P, false, kv_row_b, idx_row_b, err)) {
                std::fprintf(stderr, "[nc] conversation cache: restore failed (%s)\n", err.c_str());
                prefix_kv.on_trunk_write(r0, nullptr, P - r0, checkpoints);  // rows [r0, P) are now unknown
                return;
            }
            prefix_kv.on_trunk_write(r0, c.tokens.data() + r0, P - r0, checkpoints);
        }
        if (mtp.loaded && mr0 < MP) {
            if (!ram_copy_mtp_rows(c, mr0, MP, false, kv_row_b, idx_row_b, err)) {
                std::fprintf(stderr, "[nc] conversation cache: MTP restore failed (%s)\n", err.c_str());
                prefix_kv.on_mtp_write(mr0, nullptr, MP - mr0, false, checkpoints);
                return;
            }
            prefix_kv.on_mtp_write(mr0, cp.mtp_tokens.data() + mr0, MP - mr0, false, checkpoints);
        }
        PrefixCheckpoint copy = cp;
        bool replaced = false;
        for (auto& x : checkpoints) {
            if (x.pos == P && x.tokens == copy.tokens) { x = std::move(copy); replaced = true; break; }
        }
        if (!replaced) {
            if (checkpoints.size() >= kMaxCheckpoints) checkpoints.erase(checkpoints.begin());
            checkpoints.push_back(std::move(copy));
        }
        c.last_use = ++ram_clock;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[nc] conversation cache: restored %d tokens (%d rows copied back, %.1f ms) parked=%zu bytes=%zu evictions=%llu\n",
                     P, P - r0, ms, ram_convs.size(), ram_total_bytes(), (unsigned long long)ram_evictions);
    }
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else if (tok_emb_qtype == NcQuantType::S6_K || tok_emb_qtype == NcQuantType::S8_K) {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            const auto skc = (tok_emb_qtype == NcQuantType::S6_K) ? strata::quant::sk::SkCode::S6_K
                                                                  : strata::quant::sk::SkCode::S8_K;
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                strata::quant::sk::dequant_sk_row(tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                                  skc, tok_emb_f32_tmp.data(), (size_t)H);
                if (tok_emb_fwht128) {
                    nc_fwht128_f32_cpu(tok_emb_f32_tmp.data(), tok_emb_f32_tmp.data(), (size_t)H);
                }
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<ExpertHit>> gpu_buckets;
    std::vector<std::vector<ExpertHit>> peer_buckets;
    std::vector<std::vector<ExpertHit>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;
    // STRATA_NC_NUMA_SPLIT="<node0 cpus>:<node1 cpus>" (e.g. 0-22:24-46): the upper half of each layer's host experts
    // is bound to node 1 and computed there by cpu_pool1, so only the latent and the partial output cross UPI.
    std::unique_ptr<CpuMxfp4Pool> cpu_pool1;
    std::vector<CpuExpertGroup> numa_groups0, numa_groups1;
    std::vector<float> numa_out1;
    std::unique_ptr<NcRowSplit> numa_rs;   // STRATA_NC_NUMA_ROWS: shared intermediate + barrier of the two pools
    struct NumaSplit { bool on = false, rows = false; std::vector<int> c0, c1; };
    static const NumaSplit& numa_split() {
        static const NumaSplit ns = []() {
            NumaSplit r; const char* v = std::getenv("STRATA_NC_NUMA_SPLIT");
            if (!v || !std::strchr(v, ':')) return r;
            auto parse = [](const std::string& s) { std::vector<int> c; size_t i = 0;
                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size();
                    const std::string t = s.substr(i, j - i); const size_t d = t.find('-');
                    const int a = std::atoi(t.c_str()), b = d == std::string::npos ? a : std::atoi(t.c_str() + d + 1);
                    for (int x = a; x <= b; ++x) c.push_back(x);
                    i = j + 1; }
                return c; };
            const std::string s(v); const size_t k = s.find(':');
            r.c0 = parse(s.substr(0, k)); r.c1 = parse(s.substr(k + 1)); r.on = !r.c0.empty() && !r.c1.empty();
            r.rows = r.on && std::getenv("STRATA_NC_NUMA_ROWS") && std::atoi(std::getenv("STRATA_NC_NUMA_ROWS")) > 0;
            return r; }();
        return ns;
    }
    // Bind [lo, hi) of an untouched arena to one node (page-aligned inward). Best effort: a failure only costs locality.
    static void numa_bind(uint8_t* lo, uint8_t* hi, int node) {
#if defined(__linux__)
        const uintptr_t pg = 4096, a = ((uintptr_t)lo + pg - 1) & ~(pg - 1), b = (uintptr_t)hi & ~(pg - 1);
        if (b <= a) return;
        unsigned long mask = 1UL << node;
        if (syscall(SYS_mbind, (void*)a, (size_t)(b - a), 2 /*MPOL_BIND*/, &mask, 64UL, 2 /*MPOL_MF_MOVE*/) != 0)
            std::fprintf(stderr, "[nc] STRATA_NC_NUMA_SPLIT: mbind to node %d failed (errno %d)\n", node, errno);
#else
        (void)lo; (void)hi; (void)node;
#endif
    }

    ~Impl() {
        // Stop primary CPU pool before partner pool and shared NcRowSplit state.
        cpu_pool.reset();
        cpu_pool1.reset();
        numa_rs.reset();
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    // 0 = keep BF16, 1 = FP8_B32 (exact, needs qscale on every row), 2 = Q8_0
    static int dense_conv_mode(bool all_qscale, int K, const std::string& first_name) {
        if ((K & 31) != 0) return 0;
        if (all_qscale && nc_env_on("STRATA_NC_DENSE_FP8")) return 1;
        const bool router_gate = first_name.size() >= 12 &&
                                 first_name.compare(first_name.size() - 12, 12, ".gate.weight") == 0 &&
                                 first_name.find("shared") == std::string::npos;
        if (!router_gate && nc_env_on("STRATA_NC_DENSE_Q8")) return 2;
        return 0;
    }

    // E8M0 block exponents of a power-of-two F32 `.qscale_weight` [N, K/32]
    bool read_qscale_e8m0(const std::string& weight_name, int N, int K, uint8_t* dst, std::string& err) {
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc || sloc->dtype != "F32") { err = weight_name + ": qscale missing or not F32"; return false; }
        const size_t n = (size_t)N * (size_t)(K / 32);
        std::vector<float> sf(n);
        if (!st.read_into(*sloc, sf.data(), n * 4, err)) return false;
        return nc_f32_scales_to_e8m0(sf.data(), n, dst, weight_name, err);
    }

    // Upload a host BF16 [N, K] matrix converted per `mode` (see dense_conv_mode). For mode 1, `w` must already carry
    // the qscale rounding (apply_qscale_if_present) and `e8m0` holds the [N, K/32] block exponents.
    bool upload_converted_linear(GpuCtx& g, const uint16_t* w, const uint8_t* e8m0, int N, int K, int mode,
                                 NcLinearWeight& out, std::string& err, bool track_prefill_deq) {
        const int nb = K / 32;
        if (mode == 1) {
            std::vector<uint8_t> q((size_t)N * (size_t)K);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t ex = e8m0[(size_t)r * nb + b];
                    const size_t o = (size_t)r * K + (size_t)b * 32;
                    if (ex == 0) { std::memset(q.data() + o, 0, 32); continue; }
                    uint32_t sb = (uint32_t)ex << 23; float sc; std::memcpy(&sc, &sb, 4);
                    const float inv = 1.0f / sc;
                    for (int j = 0; j < 32; ++j) q[o + j] = host_e4m3fn_bits(host_bf16_to_f32(w[o + j]) * inv);
                }
            }
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            out.fp8  = g.dev_alloc<uint8_t>(q.size(), err);
            out.e8m0 = g.dev_alloc<uint8_t>((size_t)N * nb, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, q.data(), q.size(), cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0, (size_t)N * nb, cudaMemcpyHostToDevice));
            return true;
        }
        // mode 2: Q8_0 blocks {fp16 d; int8 qs[32]}, d = amax / 127 (quantize_row_q8_0_ref)
        const size_t row_b = nc_qtype_row_bytes(NcQuantType::Q8_0, K);
        std::vector<uint8_t> q((size_t)N * row_b);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint16_t* x = w + (size_t)r * K + (size_t)b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(host_bf16_to_f32(x[j])));
                const float d = amax / 127.0f;
                const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
                uint8_t* blk = q.data() + (size_t)r * row_b + (size_t)b * 34;
                const __half hd = __float2half(d);
                std::memcpy(blk, &hd, 2);
                for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(int8_t)std::lrintf(host_bf16_to_f32(x[j]) * id);
            }
        }
        out.qtype = NcQuantType::Q8_0;
        out.is_fp8 = false;
        kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        out.raw = g.dev_alloc<uint8_t>(q.size(), err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, q.data(), q.size(), cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (const int mode = dense_conv_mode(find_qscale_tensor(weight_name) != nullptr, K, weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                std::vector<uint8_t> e8((mode == 1) ? (size_t)N * (size_t)(K / 32) : 0u);
                if (mode == 1 && !read_qscale_e8m0(weight_name, N, K, e8.data(), err)) return false;
                return upload_converted_linear(g, buf.data(), e8.data(), N, K, mode, out, err, track_prefill_deq);
            }
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                if (!nc_f32_scales_to_e8m0(sf32.data(), sbytes, e8m0.data(), weight_name, err)) return false;
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            bool all_q = true;
            for (const auto& it : items) all_q = all_q && (find_qscale_tensor(it.first) != nullptr);
            if (const int mode = dense_conv_mode(all_q, K, items[0].first)) {
                std::vector<uint8_t> e8((mode == 1) ? (size_t)total_N * (size_t)(K / 32) : 0u);
                if (mode == 1) {
                    size_t ro = 0;
                    for (const auto& it : items) {
                        if (!read_qscale_e8m0(it.first, it.second, K, e8.data() + ro * (size_t)(K / 32), err)) return false;
                        ro += (size_t)it.second;
                    }
                }
                if (!upload_converted_linear(g, buf.data(), e8.data(), total_N, K, mode, out, err, true)) return false;
                stacked = true;
                return true;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    if (!nc_f32_scales_to_e8m0(sf32.data(), sb, sdst, it.first, err)) return false;
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0 && numa_split().rows) {
            // STRATA_NC_NUMA_ROWS: page-aligned slices (expert parts are whole pages), or every boundary leaves a
            // page with the default policy, i.e. one more VMA, and the binds run out of vm.max_map_count.
            m.host_arena.reset(new uint8_t[cur_off + 4096]);
            m.host_arena_bytes = cur_off + 4096;   // the pinned registration covers the shifted slices
            const size_t pad = (4096u - ((uintptr_t)m.host_arena.get() & 4095u)) & 4095u;
            for (int e = 0; e < E; ++e) {
                auto& sl = m.slices[(size_t)e];
                if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                sl.w1_off += pad; sl.s1_off += pad; sl.w2_off += pad; sl.s2_off += pad;
            }
        } else if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);
        if (cur_off > 0 && numa_split().rows) {   // STRATA_NC_NUMA_ROWS: halves of every expert's rows, before first touch
            uint8_t* base = m.host_arena.get();
            for (int e = 0; e < E; ++e) {
                const auto& sl = m.slices[(size_t)e];
                if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram) || sl.fmt != ExpertFmt::MXFP4) continue;
                // Node 0 = lower w1 rows + upper w2 rows (pool part 0), node 1 = the rest, so an expert reads
                // 0 | 1 (w1 hi, s1, w2 lo) | 0 (w2 hi, s2) and merges with the next expert's w1 lo: 2 VMAs per expert.
                // A plain half/half of each part makes 8, past vm.max_map_count's default 65530 with all 14K experts
                // in RAM. Pool 0 reads s1 and pool 1 reads s2 across UPI, ~3 % of their bytes.
                numa_bind(base + sl.w1_off, base + sl.w1_off + eb.w1_packed / 2, 0);
                numa_bind(base + sl.w1_off + eb.w1_packed / 2, base + sl.w2_off + eb.w2_packed / 2, 1);
                numa_bind(base + sl.w2_off + eb.w2_packed / 2, base + sl.s2_off + eb.w2_scale, 0);
            }
            m.numa_rows = true;
        } else if (cur_off > 0 && numa_split().on) {   // before the loaders first-touch it
            size_t split = cur_off;
            for (int e = E / 2; e < E; ++e) {
                const auto& sl = m.slices[(size_t)e];
                if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                split = sl.w1_off; break;
            }
            m.numa_off = split;
            numa_bind(m.host_arena.get(), m.host_arena.get() + split, 0);
            numa_bind(m.host_arena.get() + split, m.host_arena.get() + cur_off, 1);
        }

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native Zero-GGML GGUF Loaders (Weights Kept Quantized in VRAM!) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant_expert(q1) && nc_qtype_is_kquant_expert(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    // ---- Native .strata v3.1 (Ultra / Compact / DMTP5) Loaders ----
    bool strata_upload_bf16(const NcStrataFile& sf, GpuCtx& g, const std::string& name, size_t elems,
                            __nv_bfloat16*& dst, std::string& err) {
        std::vector<uint16_t> h(elems);
        if (!sf.read_trunk_as_bf16(name, h.data(), elems, err)) return false;
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, h.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool strata_upload_f32(const NcStrataFile& sf, GpuCtx& g, const std::string& name, size_t elems,
                           float*& dst, std::string& err) {
        std::vector<float> h;
        if (!sf.read_trunk_as_f32(name, h, elems, err)) return false;
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, h.data(), elems * 4, cudaMemcpyHostToDevice));
        return true;
    }

    bool strata_upload_linear(const NcStrataFile& sf, GpuCtx& g, const std::string& name, int N, int K,
                              NcLinearWeight& out, std::string& err, bool track_prefill_deq = true) {
        const auto* t = sf.find_trunk(name);
        if (!t) { err = "missing .strata linear tensor: " + name; return false; }
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        out.is_fp8 = false;
        out.fwht128 = t->fwht128;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
        g.max_linear_io = std::max(g.max_linear_io, (size_t)std::max(N, K));
        if (t->format == "S8_K") {
            const size_t nb = (size_t)N * (size_t)(K / 256) * 262u;
            std::vector<uint8_t> h(nb);
            if (!sf.read_trunk_raw(name, h.data(), nb, err)) return false;
            out.raw = g.dev_alloc<uint8_t>(nb, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, h.data(), nb, cudaMemcpyHostToDevice));
            out.qtype = NcQuantType::S8_K;
            out.bf16 = nullptr;
            if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
            kquant_linear_count++;
            return true;
        }
        out.qtype = NcQuantType::BF16;
        out.raw = nullptr;
        out.fwht128 = false;
        return strata_upload_bf16(sf, g, name, (size_t)N * (size_t)K, out.bf16, err);
    }

    bool strata_load_wide_conn(const NcStrataFile& sf, GpuCtx& g, const std::string& prefix,
                               WideConnWeights& w, std::string& err) {
        if (!strata_upload_f32(sf, g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!strata_upload_f32(sf, g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!strata_upload_f32(sf, g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool strata_load_gdp(const NcStrataFile& sf, GpuCtx& g, const std::string& ap, const NcConfig& cfg,
                         GdpWeights& w, std::string& err) {
        const int H  = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;
        const int total_in = dq + dk + dv + dg + dd + db;
        w.fused_in_mode = 6;
        if (!strata_upload_linear(sf, g, ap + ".w_gdp_in.weight", total_in, H, w.w_fused_in, err)) return false;
        __nv_bfloat16* conv_all = nullptr;
        if (!strata_upload_bf16(sf, g, ap + ".w_conv1d.weight", (size_t)(dq + dk + dv) * 4u, conv_all, err)) return false;
        w.q_conv1d = conv_all;
        w.k_conv1d = conv_all + (size_t)dq * 4u;
        w.v_conv1d = conv_all + (size_t)(dq + dk) * 4u;
        if (!strata_upload_f32(sf, g, ap + ".decay.A_log", dd, w.A_log, err)) return false;
        if (!strata_upload_f32(sf, g, ap + ".decay.dt_bias", dd, w.dt_bias, err)) return false;
        if (!strata_upload_bf16(sf, g, ap + ".o_norm.weight", dg, w.o_norm, err)) return false;
        if (!strata_upload_linear(sf, g, ap + ".wo.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool strata_try_upload_linear_stacked(const NcStrataFile& sf, GpuCtx& g,
                                          const std::vector<std::pair<std::string, int>>& items,
                                          int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const auto* t0 = sf.find_trunk(items[0].first);
        if (!t0) return true;
        const std::string fmt0 = t0->format;
        const bool fwht0 = t0->fwht128;
        if (fmt0 != "S8_K" && fmt0 != "BF16") return true;
        int total_N = 0;
        for (const auto& it : items) {
            const auto* ti = sf.find_trunk(it.first);
            if (!ti || ti->format != fmt0 || ti->fwht128 != fwht0) return true;
            total_N += it.second;
        }
        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.is_fp8 = false;
        out.fwht128 = fwht0;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io = std::max(g.max_linear_io, (size_t)std::max(total_N, K));
        if (fmt0 == "S8_K") {
            const size_t row_b = (size_t)(K / 256) * 262u;
            const size_t tot_b = (size_t)total_N * row_b;
            std::vector<uint8_t> h(tot_b);
            size_t off = 0;
            for (const auto& it : items) {
                const size_t nb = (size_t)it.second * row_b;
                if (!sf.read_trunk_raw(it.first, h.data() + off, nb, err)) return false;
                off += nb;
            }
            out.raw = g.dev_alloc<uint8_t>(tot_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, h.data(), tot_b, cudaMemcpyHostToDevice));
            out.qtype = NcQuantType::S8_K;
            out.bf16 = nullptr;
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
            kquant_linear_count++;
        } else {
            const size_t tot_el = (size_t)total_N * (size_t)K;
            std::vector<uint16_t> h(tot_el);
            size_t off = 0;
            for (const auto& it : items) {
                const size_t el = (size_t)it.second * (size_t)K;
                if (!sf.read_trunk_as_bf16(it.first, h.data() + off, el, err)) return false;
                off += el;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>(tot_el, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, h.data(), tot_el * 2, cudaMemcpyHostToDevice));
            out.qtype = NcQuantType::BF16;
            out.raw = nullptr;
            out.fwht128 = false;
        }
        stacked = true;
        return true;
    }

    bool strata_load_dsa(const NcStrataFile& sf, GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                         DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;
        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", idx_w_dim},
        };
        if (!strata_try_upload_linear_stacked(sf, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4qkv = {
                {prefix + ".wq.weight", q_dim},
                {prefix + ".wk.weight", kv_dim},
                {prefix + ".wv.weight", kv_dim},
                {prefix + ".indexer.wk.weight", idx_k_dim},
            };
            if (!strata_try_upload_linear_stacked(sf, g, items4qkv, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 3;
                if (!strata_upload_linear(sf, g, prefix + ".indexer.weights_proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!strata_upload_linear(sf, g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
                if (!strata_upload_linear(sf, g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
                if (!strata_upload_linear(sf, g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
                if (!strata_upload_linear(sf, g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!strata_upload_linear(sf, g, prefix + ".indexer.weights_proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!strata_upload_linear(sf, g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!strata_upload_bf16(sf, g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!strata_upload_bf16(sf, g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!strata_upload_linear(sf, g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!strata_upload_bf16(sf, g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!strata_upload_bf16(sf, g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool strata_load_moe_dense_only(const NcStrataFile& sf, GpuCtx& g, const std::string& prefix,
                                    const NcConfig& cfg, bool has_wide_shortcut, int moe_layer_idx,
                                    MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.is_strata_mixed = true;
        m.strata_src = &sf;
        m.strata_moe_layer_idx = moe_layer_idx;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!strata_upload_f32(sf, g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (sf.has_trunk(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!strata_upload_bf16(sf, g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!strata_upload_linear(sf, g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!strata_upload_f32(sf, g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!strata_upload_linear(sf, g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (sf.expert_norm_absorbed() || !sf.has_trunk(prefix + ".routed_expert_norm.weight")) {
            std::vector<uint16_t> ones((size_t)L, 0x3F80u); // 1.0f in BF16 (norm already absorbed into up_proj)
            m.latent_norm = g.dev_alloc<__nv_bfloat16>((size_t)L, err);
            if (!m.latent_norm) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.latent_norm, ones.data(), (size_t)L * 2u, cudaMemcpyHostToDevice));
        } else {
            if (!strata_upload_bf16(sf, g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        }
        if (!strata_upload_linear(sf, g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!strata_upload_linear(sf, g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!strata_upload_linear(sf, g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        const size_t base_dir = (size_t)moe_layer_idx * (size_t)E;
        if (base_dir + (size_t)E > sf.experts().size()) {
            err = "Section 3 expert directory too short for MoE layer " + std::to_string(moe_layer_idx);
            return false;
        }
        m.strata_w1_code.resize((size_t)E);
        m.strata_w2_code.resize((size_t)E);
        m.strata_dn_off.resize((size_t)E);
        m.strata_body_b.resize((size_t)E);
        m.slices.resize((size_t)E);
        size_t max_strata_eb = 0;
        for (int e = 0; e < E; ++e) {
            const auto& ent = sf.experts()[base_dir + (size_t)e];
            m.strata_w1_code[(size_t)e] = ent.gu_code_id;
            m.strata_w2_code[(size_t)e] = ent.dn_code_id;
            m.strata_dn_off[(size_t)e]  = ent.dn_offset;
            m.strata_body_b[(size_t)e]  = ent.body_bytes;
            m.slices[(size_t)e].fmt     = ExpertFmt::STRATA_MIXED;
            m.slices[(size_t)e].nbytes  = ent.body_bytes;
            if ((size_t)ent.body_bytes > max_strata_eb) max_strata_eb = (size_t)ent.body_bytes;
            if (ent.gu_code_id != NC_STRATA_CODE_MXFP4 || ent.dn_code_id != NC_STRATA_CODE_MXFP4) {
                sk_expert_count++;
            }
        }
        if (max_strata_eb > m.eb.total()) {
            m.eb.w1_packed = max_strata_eb;
            m.eb.w1_scale = m.eb.w2_packed = m.eb.w2_scale = 0;
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    size_t strata_layer_total_expert_bytes(const MoeLayerWeights& m) const {
        size_t sum = 0;
        for (uint32_t b : m.strata_body_b) sum += ((size_t)b + 63u) & ~63u;
        return sum;
    }

    bool strata_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                        size_t vram_budget, int promote_thresh, std::string& err,
                                        PeerCtx* peer_p = nullptr, size_t peer_budget = 0,
                                        const float* strp_prior = nullptr,
                                        const std::vector<int>* hot_ids = nullptr) {
        const int E = cfg.num_experts;
        const NcStrataFile& sf = *m.strata_src;
        auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~63u; };

        std::vector<int> order((size_t)E);
        std::iota(order.begin(), order.end(), 0);
        const bool has_priority = (strp_prior != nullptr) || (hot_ids != nullptr && !hot_ids->empty());
        if (strp_prior != nullptr) {
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return strp_prior[a] > strp_prior[b];
            });
        } else if (hot_ids != nullptr && !hot_ids->empty()) {
            std::vector<uint8_t> is_hot((size_t)E, 0);
            for (int id : *hot_ids) if (id >= 0 && id < E) is_hot[(size_t)id] = 1;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                if (is_hot[(size_t)a] != is_hot[(size_t)b]) return is_hot[(size_t)a] > is_hot[(size_t)b];
                return a < b;
            });
        }

        m.strata_vram_off.assign((size_t)E, SIZE_MAX);
        m.strata_slot_off.clear();
        m.strata_slot_cap.clear();
        m.strata_peer_off.assign((size_t)E, SIZE_MAX);
        m.strata_host_off.assign((size_t)E, SIZE_MAX);
        m.expert_to_slot.assign((size_t)E, -1);
        m.slot_to_expert.clear();
        m.slot_last_use.clear();
        m.peer_expert_to_slot.assign((size_t)E, -1);

        size_t vram_used = 0, peer_used = 0, host_used = 0;
        int vram_cnt = 0, peer_cnt = 0;
        const bool has_peer = (peer_p != nullptr && peer_p->active() && peer_budget > 0);
        // Asymmetric Peer-Weighted placement on trunk MoE layers when peer GPU is same-class or faster:
        // GPU 0 executes 100% of dense trunk + GDP/DSA + shared FFN while Peer GPU 1 is idle, so a 3:1
        // peer:main ratio overlaps ~70% of routed MoE behind GPU 0's trunk AND frees VRAM on GPU 0 for the
        // full BF16 dense prefill cache while keeping both GPUs balanced in prefill (beats 1:1 on every pp & tg).
        // Override with STRATA_PEER_BIAS (e.g. 512 for pure peer-first decode-max, 2 for prefill-max).
        // Keep 1:1 balanced split for the 1-layer MTP draft head (strp_prior == nullptr) or weaker peer GPUs.
        int peer_bias = 1; // 1 = 1:1 balanced, N = N:1 peer:main, >=512 = peer-first
        if (has_peer && strp_prior != nullptr) {
            int mp_main = 0, mp_peer = 0;
            cudaDeviceGetAttribute(&mp_main, cudaDevAttrMultiProcessorCount, g.dev_id);
            cudaDeviceGetAttribute(&mp_peer, cudaDevAttrMultiProcessorCount, peer_p->dev_id);
            if (mp_peer > 0 && mp_main > 0 && mp_peer * 4 >= mp_main * 3) {
                peer_bias = 3; // 3:1 peer:main Pareto optimum (beats 1:1 on both pp and tg)
            }
            if (const char* pb_env = std::getenv("STRATA_PEER_BIAS")) {
                const int v = std::atoi(pb_env);
                if (v >= 1) peer_bias = v;
            }
        }
        int peer_streak = 0;

        for (int idx = 0; idx < E; ++idx) {
            const int e = order[(size_t)idx];
            const size_t eb_aligned = align64((size_t)m.strata_body_b[(size_t)e]);
            const bool fits_vram = (vram_used + eb_aligned <= vram_budget);
            const bool fits_peer = has_peer && (peer_used + eb_aligned <= peer_budget);
            if (fits_vram && fits_peer) {
                const bool go_peer = (peer_bias >= E) ? true : (peer_streak < peer_bias);
                if (!go_peer) {
                    const int sl = (int)m.strata_slot_off.size();
                    m.strata_slot_off.push_back(vram_used);
                    m.strata_slot_cap.push_back(eb_aligned);
                    m.strata_vram_off[(size_t)e] = vram_used;
                    m.expert_to_slot[(size_t)e] = sl;
                    m.slot_to_expert.push_back(e);
                    m.slot_last_use.push_back(has_priority ? (uint64_t)(E - idx) : 1ull);
                    vram_used += eb_aligned;
                    ++vram_cnt;
                    peer_streak = 0;
                } else {
                    m.strata_peer_off[(size_t)e] = peer_used;
                    m.peer_expert_to_slot[(size_t)e] = e;
                    peer_used += eb_aligned;
                    ++peer_cnt;
                    ++peer_streak;
                }
            } else if (fits_vram) {
                const int sl = (int)m.strata_slot_off.size();
                m.strata_slot_off.push_back(vram_used);
                m.strata_slot_cap.push_back(eb_aligned);
                m.strata_vram_off[(size_t)e] = vram_used;
                m.expert_to_slot[(size_t)e] = sl;
                m.slot_to_expert.push_back(e);
                m.slot_last_use.push_back(has_priority ? (uint64_t)(E - idx) : 1ull);
                vram_used += eb_aligned;
                ++vram_cnt;
            } else if (fits_peer) {
                m.strata_peer_off[(size_t)e] = peer_used;
                m.peer_expert_to_slot[(size_t)e] = e;
                peer_used += eb_aligned;
                ++peer_cnt;
            }
        }
        m.lru_clock = has_priority ? (uint64_t)E : 1ull;

        // Empirical tests on real prompts (Compact.strata) show dynamic LRU promotion dramatically increases
        // VRAM expert hit rates (+34 pts solo, +13..15 pts peer) and decode speed (+16.6%..+47.2%), at the cost
        // of ~8.4 GiB extra host RAM to retain evictable copies. Enable by default unless STRATA_STRATA_LRU=0.
        const char* strata_lru_env = std::getenv("STRATA_STRATA_LRU");
        const bool disable_strata_lru = (strata_lru_env != nullptr && std::atoi(strata_lru_env) == 0);
        const bool skip_host_for_vram = (vram_cnt + peer_cnt >= E) || (promote_thresh <= 0) ||
                                        (strp_prior != nullptr && disable_strata_lru);
        m.pinned_mxfp4_no_host = skip_host_for_vram;
        for (int e = 0; e < E; ++e) {
            const bool in_vram = (m.expert_to_slot[(size_t)e] >= 0);
            const bool in_peer = (m.strata_peer_off[(size_t)e] != SIZE_MAX);
            if (in_peer || (in_vram && skip_host_for_vram)) {
                m.slices[(size_t)e].w1_off = m.slices[(size_t)e].w2_off = 0;
                continue;
            }
            const size_t eb_aligned = align64((size_t)m.strata_body_b[(size_t)e]);
            m.strata_host_off[(size_t)e] = host_used;
            m.slices[(size_t)e].w1_off = host_used;
            m.slices[(size_t)e].w2_off = host_used + (size_t)m.strata_dn_off[(size_t)e];
            host_used += eb_aligned;
        }

        m.vram_slots = vram_cnt;
        m.peer_vram_slots = peer_cnt;
        m.strata_vram_bytes = vram_used;
        m.strata_peer_bytes = peer_used;
        m.host_arena_bytes = host_used;

        std::vector<uint8_t> vram_stage(vram_used);
        std::vector<uint8_t> peer_stage(peer_used);
        if (host_used > 0) m.host_arena.reset(new uint8_t[host_used]);

        // Sequential disk read across all E experts in Section 4 order -> 1 H2D memcpy per GPU!
        const size_t base_dir = (size_t)m.strata_moe_layer_idx * (size_t)E;
        for (int e = 0; e < E; ++e) {
            const size_t nb = (size_t)m.strata_body_b[(size_t)e];
            const int sl = m.expert_to_slot[(size_t)e];
            if (m.strata_host_off[(size_t)e] != SIZE_MAX) {
                uint8_t* hdst = m.host_arena.get() + m.strata_host_off[(size_t)e];
                if (!sf.read_expert_body(base_dir + (size_t)e, hdst, nb, err)) return false;
                if (sl >= 0) std::memcpy(vram_stage.data() + m.strata_slot_off[(size_t)sl], hdst, nb);
            } else if (sl >= 0) {
                if (!sf.read_expert_body(base_dir + (size_t)e, vram_stage.data() + m.strata_slot_off[(size_t)sl], nb, err)) return false;
            } else if (m.strata_peer_off[(size_t)e] != SIZE_MAX) {
                if (!sf.read_expert_body(base_dir + (size_t)e, peer_stage.data() + m.strata_peer_off[(size_t)e], nb, err)) return false;
            }
        }

        if (vram_used > 0) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (!(m.d_expert_pool = g.dev_alloc<uint8_t>(vram_used, err))) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.d_expert_pool, vram_stage.data(), vram_used, cudaMemcpyHostToDevice));
        }
        if (peer_used > 0 && has_peer) {
            NC_CUDA_CHECK(cudaSetDevice(peer_p->dev_id));
            if (!(m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>(peer_used, err))) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.d_peer_expert_pool, peer_stage.data(), peer_used, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        }
        return true;
    }

    static bool strata_s8k_group_fwht(std::initializer_list<const NcLinearWeight*> ws, bool& fwht_out) {
        bool found = false;
        for (const NcLinearWeight* w : ws) {
            if (!w) continue;
            if (nc_qtype_is_kquant(w->qtype)) return false;
            if (w->qtype == NcQuantType::S8_K) {
                if (!found) {
                    fwht_out = w->fwht128;
                    found = true;
                } else if (w->fwht128 != fwht_out) {
                    return false;
                }
            }
        }
        return found;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        } else if (!x_q8 && T <= 6 && g.d_act_q8 != nullptr && (cfg.dim & 127) == 0) {
            bool s8k_fwht = false;
            if (strata_s8k_group_fwht({&d.w_fused_in, &d.wq, &d.wk, &d.wv, &d.idx_wk, &d.idx_w_proj}, s8k_fwht)) {
                nc_fwht128_quant_q8_1_bf16_gpu(x_in, reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                                               T, cfg.dim, g.stream, s8k_fwht);
                x_q8 = g.d_act_q8;
            }
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 3) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q + q_dim;
                p_v  = p_k + kv_dim;
                p_ik = p_v + kv_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_dsa_v, kv_dim, g.d_idx_k, idx_k_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0 || d.fused_in_mode == 3) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version),
                                    df2_tree_parent ? dflash2.d_tree_anc : nullptr);
            }
            sparse_ptr = g.d_idx_topk;
        }

        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T <= 8);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version),
                         df2_tree_parent ? dflash2.d_tree_inb : nullptr, df2_tree_parent ? T : 0);
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        } else if (!x_q8 && T <= 6 && g.d_act_q8 != nullptr && (cfg.dim & 127) == 0) {
            bool s8k_fwht = false;
            if (strata_s8k_group_fwht({&w.w_fused_in, &w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta}, s8k_fwht)) {
                nc_fwht128_quant_q8_1_bf16_gpu(x_in, reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                                               T, cfg.dim, g.stream, s8k_fwht);
                x_q8 = g.d_act_q8;
            }
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr,
                               rec ? df2_tree_parent : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // With precomputed-scalar 4-row/warp k_gdp_recurrence_warp128x4r_prepped, register-resident recurrence
        // beats FP32 WY on Turing/Ampere/Ada through 4096-token chunks (+23% pp2K/4K/16K on 2x RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 8192);
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer,
                              g.d_gdp_wy, g.gdp_wy_bytes, rec ? df2_tree_parent : nullptr);
        }

        uint8_t* onorm_q8 = nullptr;
        if (T <= 6 && w.wo.qtype == NcQuantType::S8_K && g.d_act_q8 != nullptr &&
            cfg.gdp_v_head_dim == 64 && (cfg.gdp_n_v_heads & 1) == 0) {
            nc_strata_gdp_o_norm_gated_q8_gpu(
                g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8), w.wo.fwht128,
                T, cfg.gdp_n_v_heads, cfg.norm_eps, g.stream);
            onorm_q8 = g.d_act_q8;
        } else {
            onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
            nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                                T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);
        }

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        uint32_t cpu_signal_seq = 0;   // STRATA_NC_CPU_SIGNAL: flag value the GPU stream waits for (0 = host waits)
        bool strata_gpu_any_w2_fwht = false;
        bool strata_peer_any_w1_fwht = false;
        bool strata_peer_any_w2_fwht = false;
        bool strata_use_tc_g = false;
        bool strata_use_tc_p = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<ExpertHit>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const bool strata_tc_g = (T >= 32 && nc_tc_ok(g.sm_version) && (L & 127) == 0 &&
                                  (cfg.expert_hidden_dim & 127) == 0 && g.d_latent_in != nullptr &&
                                  g.d_strata_inter_q8 != nullptr);
        const bool strata_fused_d2h = single_d2h && (g.dm_router_d2h != nullptr) &&
                                      m.is_strata_mixed && (g.d_strata_lat_q8 != nullptr) &&
                                      !strata_tc_g && ((L & 127) == 0);
        int32_t* d_tids = strata_fused_d2h ? reinterpret_cast<int32_t*>(g.dm_router_d2h)
                          : (single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids);
        float*   d_twts = strata_fused_d2h ? reinterpret_cast<float*>(g.dm_router_d2h + ids_b)
                          : (single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts);
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;
        const bool need_host_f32 = (m.host_arena != nullptr);
        float*   dm_latf = (strata_fused_d2h && need_host_f32)
                           ? reinterpret_cast<float*>(g.dm_router_d2h + ids_b + wts_b) : nullptr;
        __nv_bfloat16* dm_lat_bf16 = (strata_fused_d2h && !need_host_f32 && peer.active())
                                     ? reinterpret_cast<__nv_bfloat16*>(g.dm_router_d2h + ids_b + wts_b) : nullptr;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream, strata_fused_d2h);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        bool accum_zeroed = false;
        if (m.is_strata_mixed && g.d_strata_lat_q8 != nullptr && !strata_tc_g && (L & 127) == 0) {
            nc_strata_bf16_to_f32_and_fwht128_q8_gpu(g.d_latent_in, d_latf, g.d_strata_lat_q8, T, L, g.stream, true,
                                                     g.d_latent_accum, dm_latf, dm_lat_bf16);
            accum_zeroed = true;
        } else {
            uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
            nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);
            if (m.is_strata_mixed && g.d_strata_lat_q8 != nullptr && !strata_tc_g) {
                nc_fwht128_quant_q8_1_bf16_gpu(g.d_latent_in, g.d_strata_lat_q8, T, L, g.stream);
            }
        }

        if (strata_fused_d2h) {
            // topk ids/wts and latent f32 (when needed) were written directly to mapped host memory above.
        } else if (single_d2h) {
            if (g.dm_router_d2h)   // STRATA_NC_KCOPY
                nc_copy_bytes_sm(g.dm_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float), g.stream);
            else
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        if (!accum_zeroed) {
            cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
        }
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = nullptr;
        if (T <= 6 && m.shared_w2.qtype == NcQuantType::S8_K && g.d_act_q8 != nullptr && (I & 127) == 0) {
            nc_strata_clamped_relu2_q8_gpu(
                g.d_shared_inter, reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8), m.shared_w2.fwht128,
                T, I, cfg.clamp_scale, g.stream);
            sh_q8 = g.d_act_q8;
        } else {
            sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
            nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        }
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // NC_PROF_HOST=1: per decode token (T == 1), host time spent waiting on the router event and on the CPU experts.
    struct HostProf { double router_us = 0, cpu_us = 0, dispatch_us = 0; long calls = 0, gpu_behind = 0;
                      std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(); };
    static HostProf& host_prof() { static HostProf hp; return hp; }
    static bool host_prof_on() { static const bool on = std::getenv("NC_PROF_HOST") != nullptr; return on; }
    void host_prof_tick(int n_moe) {
        auto& hp = host_prof();
        if (++hp.calls % ((long)n_moe * 256) != 0) return;
        const auto now = std::chrono::steady_clock::now();
        const double tok = 256.0, wall = std::chrono::duration<double, std::micro>(now - hp.t0).count();
        std::fprintf(stderr, "[nc] host prof /token: wall %.0f us | router wait %.0f | dispatch %.0f | cpu experts wait %.0f us"
                             " | gpu busy at cpu done %.0f%%\n",
                     wall / tok, hp.router_us / tok, hp.dispatch_us / tok, hp.cpu_us / tok,
                     100.0 * hp.gpu_behind / ((double)n_moe * tok));
        hp.router_us = hp.cpu_us = hp.dispatch_us = 0; hp.gpu_behind = 0; hp.t0 = now;
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        const bool hprof = host_prof_on() && T == 1;
        const auto hp0 = hprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cudaEventSynchronize(g.ev_router);
        if (hprof) host_prof().router_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hp0).count();

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;
        plan.strata_gpu_any_w2_fwht = false;
        plan.strata_peer_any_w1_fwht = false;
        plan.strata_peer_any_w2_fwht = false;
        plan.strata_use_tc_g = false;
        plan.strata_use_tc_p = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (m.is_strata_mixed) {
            if (!plan.use_grouped_gpu) {
                int gcnt = 0, pcnt = 0;
                const int pkt_slot = g.task_pkt_cur;
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
                StrataTaskPacket* hsp = g.h_strata_task_pkt + pkt_slot;
                StrataTaskPacket* psp = nullptr;
                if (peer.active() && peer.h_strata_task_pkt != nullptr) {
                    const int pslot_pkt = peer.task_pkt_cur;
                    peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                    plan.peer_pkt_slot = pslot_pkt;
                    psp = peer.h_strata_task_pkt + pslot_pkt;
                }
                for (int k = 0; k < K; ++k) {
                    const int e = h_tids[k];
                    if (e < 0 || e >= E) continue;
                    const float wt = h_twts[k];
                    stats.total_expert_lookups++;
                    m.expert_hits[(size_t)e]++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    const uint8_t c1 = m.strata_w1_code[(size_t)e];
                    const uint8_t c2 = m.strata_w2_code[(size_t)e];
                    const size_t dn_off = (size_t)m.strata_dn_off[(size_t)e];
                    const int slot = m.expert_to_slot[(size_t)e];
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        const uint8_t* base = m.d_expert_pool + m.strata_slot_off[(size_t)slot];
                        hsp->tasks[gcnt++] = NcStrataMoeTask{base, base + dn_off, 0, wt, c1, c2, 0};
                        if (c2 != NC_STRATA_CODE_MXFP4) plan.strata_gpu_any_w2_fwht = true;
                    } else if (psp != nullptr && m.strata_peer_off[(size_t)e] != SIZE_MAX) {
                        stats.peer_expert_hits++;
                        const uint8_t* base = m.d_peer_expert_pool + m.strata_peer_off[(size_t)e];
                        psp->tasks[pcnt++] = NcStrataMoeTask{base, base + dn_off, 0, wt, c1, c2, 0};
                        if (c1 != NC_STRATA_CODE_MXFP4) plan.strata_peer_any_w1_fwht = true;
                        if (c2 != NC_STRATA_CODE_MXFP4) plan.strata_peer_any_w2_fwht = true;
                    } else {
                        stats.cpu_expert_misses++;
                        CpuExpertGroup cg;
                        cg.fmt       = ExpertFmt::STRATA_MIXED;
                        cg.w1_code   = c1;
                        cg.w2_code   = c2;
                        cg.e8p_table = m.strata_src->e8p_table();
                        cg.w1_packed = m.host_arena.get() + m.strata_host_off[(size_t)e];
                        cg.w1_scale  = nullptr;
                        cg.w2_packed = cg.w1_packed + dn_off;
                        cg.w2_scale  = nullptr;
                        cg.count     = 1;
                        cg.token_idx[0] = 0;
                        cg.weight[0]    = wt;
                        plan.cpu_groups.push_back(cg);
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                            plan.promote_candidates.push_back(e);
                        }
                    }
                }
                plan.n_gpu_tasks = gcnt;
                plan.n_peer_tasks = pcnt;
                if (gcnt > 0) {
                    if (g.dm_strata_task_pkt) {
                        nc_copy_bytes_sm(g.d_strata_task_pkt + pkt_slot, g.dm_strata_task_pkt + pkt_slot,
                                         (size_t)gcnt * sizeof(NcStrataMoeTask), g.stream, false);
                    } else {
                        cudaMemcpyAsync(g.d_strata_task_pkt + pkt_slot, hsp,
                                        (size_t)gcnt * sizeof(NcStrataMoeTask),
                                        cudaMemcpyHostToDevice, g.stream);
                    }
                }
            } else {
                const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= StrataGroupPacket::MAX_TASKS && g.h_strata_group_pkt != nullptr);
                if (!can_grp_pkt) {
                    if (g.h2d_groups_pending) {
                        cudaEventSynchronize(g.ev_h2d_groups);
                        g.h2d_groups_pending = false;
                    }
                    if (peer.active() && peer.h2d_groups_pending) {
                        cudaSetDevice(peer.dev_id);
                        cudaEventSynchronize(peer.ev_h2d_groups);
                        peer.h2d_groups_pending = false;
                        cudaSetDevice(g.dev_id);
                    }
                }
                const bool sparse_touch = (T <= 6 && T * K <= 64);
                int touched[64];
                int n_touched = 0;
                bool any_cpu_miss = false;
                if (!sparse_touch) {
                    for (int e = 0; e < E; ++e) {
                        gpu_buckets[(size_t)e].clear();
                        if (peer.active()) peer_buckets[(size_t)e].clear();
                        cpu_buckets[(size_t)e].clear();
                    }
                }
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < K; ++k) {
                        const int e = h_tids[t * K + k];
                        if (e < 0 || e >= E) continue;
                        const float wt = h_twts[t * K + k];
                        stats.total_expert_lookups++;
                        if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                        const int slot = m.expert_to_slot[(size_t)e];
                        if (slot >= 0) {
                            stats.vram_expert_hits++;
                            m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                            auto& gb = gpu_buckets[(size_t)e];
                            if (sparse_touch && gb.empty()) touched[n_touched++] = e;
                            gb.push_back(ExpertHit{t, t * K + k, wt});
                        } else if (peer.active() && m.strata_peer_off[(size_t)e] != SIZE_MAX) {
                            stats.peer_expert_hits++;
                            auto& pb = peer_buckets[(size_t)e];
                            if (sparse_touch && pb.empty()) touched[n_touched++] = e;
                            pb.push_back(ExpertHit{t, t * K + k, wt});
                        } else {
                            stats.cpu_expert_misses++;
                            any_cpu_miss = true;
                            auto& cb = cpu_buckets[(size_t)e];
                            if (sparse_touch && cb.empty()) touched[n_touched++] = e;
                            cb.push_back(ExpertHit{t, t * K + k, wt});
                            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                                m.expert_hits[(size_t)e]++;
                            }
                        }
                    }
                }
                if (sparse_touch && n_touched > 1) {
                    std::sort(touched, touched + n_touched);
                }
                if (any_cpu_miss && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                    std::vector<std::pair<uint32_t, int>> hot;
                    const uint32_t min_h = (T >= 32) ? std::max<uint32_t>(2, (uint32_t)promote_thresh) : (uint32_t)promote_thresh;
                    const int scan_n = sparse_touch ? n_touched : E;
                    for (int si = 0; si < scan_n; ++si) {
                        const int e = sparse_touch ? touched[si] : si;
                        if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                            m.strata_peer_off[(size_t)e] == SIZE_MAX &&
                            m.expert_hits[(size_t)e] >= min_h) {
                            hot.push_back({m.expert_hits[(size_t)e], e});
                        }
                    }
                    if (!hot.empty()) {
                        std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                        const int take = std::min<int>((int)hot.size(), MoeLayerWeights::MAX_PROMO_BATCH);
                        for (int i = 0; i < take; ++i) plan.promote_candidates.push_back(hot[(size_t)i].second);
                    }
                }
                StrataGroupPacket* hsg = nullptr;
                StrataGroupPacket* psg = nullptr;
                if (can_grp_pkt) {
                    const int gslot = g.group_pkt_cur;
                    g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                    plan.grp_pkt_slot = gslot;
                    plan.use_group_pkt = true;
                    hsg = g.h_strata_group_pkt + gslot;
                    if (peer.active() && peer.h_strata_group_pkt != nullptr) {
                        const int pslot_g = peer.group_pkt_cur;
                        peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                        plan.peer_grp_pkt_slot = pslot_g;
                        plan.use_peer_group_pkt = true;
                        psg = peer.h_strata_group_pkt + pslot_g;
                    }
                }
                NcStrataMoeGroup* g_grps_dst = hsg ? hsg->groups  : g.h_strata_groups;
                int32_t*          g_toks_dst = hsg ? hsg->tok_idx : g.h_task_tok;
                float*            g_wts_dst  = hsg ? hsg->weights : g.h_task_wt;
                NcStrataMoeGroup* p_grps_dst = psg ? psg->groups  : peer.h_strata_groups;
                int32_t*          p_toks_dst = psg ? psg->tok_idx : peer.h_task_tok;
                float*            p_wts_dst  = psg ? psg->weights : peer.h_task_wt;

                const bool strata_tc_shape = (T >= 32 && (L & 127) == 0 && (cfg.expert_hidden_dim & 127) == 0);
                plan.strata_use_tc_g = (strata_tc_shape && nc_tc_ok(g.sm_version) &&
                                        g.d_latent_in != nullptr && g.d_strata_inter_q8 != nullptr);
                plan.strata_use_tc_p = (strata_tc_shape && peer.active() && nc_tc_ok(peer.sm_version) &&
                                        peer.d_latent_in != nullptr && peer.d_strata_inter_q8 != nullptr);
                const size_t max_sg  = plan.strata_use_tc_g ? 64u : 8u;
                const size_t max_spg = plan.strata_use_tc_p ? 64u : 8u;

                const bool use_pcie_cold_strata = plan.strata_use_tc_g && (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0;
                int tok_off = 0, grp_cnt = 0;
                int p_tok_off = 0, p_grp_cnt = 0;
                const int scan_n = sparse_touch ? n_touched : E;
                for (int si = 0; si < scan_n; ++si) {
                    const int e = sparse_touch ? touched[si] : si;
                    const uint8_t c1 = m.strata_w1_code[(size_t)e];
                    const uint8_t c2 = m.strata_w2_code[(size_t)e];
                    const size_t dn_off = (size_t)m.strata_dn_off[(size_t)e];
                    auto& gb = gpu_buckets[(size_t)e];
                    if (!gb.empty()) {
                        const int slot = m.expert_to_slot[(size_t)e];
                        const uint8_t* base = m.d_expert_pool + m.strata_slot_off[(size_t)slot];
                        if (c2 != NC_STRATA_CODE_MXFP4) plan.strata_gpu_any_w2_fwht = true;
                        for (size_t i = 0; i < gb.size(); i += max_sg) {
                            const int c = (int)std::min<size_t>(max_sg, gb.size() - i);
                            g_grps_dst[grp_cnt++] = NcStrataMoeGroup{base, base + dn_off, tok_off, c, c1, c2, 0};
                            for (int j = 0; j < c; ++j) {
                                g_toks_dst[tok_off + j] = gb[i + j].tok;
                                g_wts_dst[tok_off + j]  = gb[i + j].wt;
                            }
                            tok_off += c;
                        }
                        gb.clear();
                    }
                    if (peer.active()) {
                        auto& pb = peer_buckets[(size_t)e];
                        if (!pb.empty()) {
                            const uint8_t* base = m.d_peer_expert_pool + m.strata_peer_off[(size_t)e];
                            if (c1 != NC_STRATA_CODE_MXFP4) plan.strata_peer_any_w1_fwht = true;
                            if (c2 != NC_STRATA_CODE_MXFP4) plan.strata_peer_any_w2_fwht = true;
                            for (size_t i = 0; i < pb.size(); i += max_spg) {
                                const int c = (int)std::min<size_t>(max_spg, pb.size() - i);
                                p_grps_dst[p_grp_cnt++] = NcStrataMoeGroup{base, base + dn_off, p_tok_off, c, c1, c2, 0};
                                for (int j = 0; j < c; ++j) {
                                    p_toks_dst[p_tok_off + j] = pb[i + j].tok;
                                    p_wts_dst[p_tok_off + j]  = pb[i + j].wt;
                                }
                                p_tok_off += c;
                            }
                            pb.clear();
                        }
                    }
                    auto& cb = cpu_buckets[(size_t)e];
                    if (!cb.empty()) {
                        if (use_pcie_cold_strata && cb.size() >= 2u) {
                            plan.cold_pcie.push_back({e, cb});
                            cb.clear();
                            continue;
                        }
                        const uint8_t* base = m.host_arena.get() + m.strata_host_off[(size_t)e];
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            const int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = ExpertFmt::STRATA_MIXED;
                            cg.w1_code   = c1;
                            cg.w2_code   = c2;
                            cg.e8p_table = m.strata_src->e8p_table();
                            cg.w1_packed = base;
                            cg.w1_scale  = nullptr;
                            cg.w2_packed = base + dn_off;
                            cg.w2_scale  = nullptr;
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].tok;
                                cg.weight[j]    = cb[i + j].wt;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                        cb.clear();
                    }
                }
                plan.n_gpu_tasks = tok_off;
                plan.n_gpu_groups = grp_cnt;
                plan.n_peer_tasks = p_tok_off;
                plan.n_peer_groups = p_grp_cnt;
                if (grp_cnt > 0) {
                    if (hsg && g.dm_strata_group_pkt) {
                        nc_copy_bytes_sm(g.d_strata_group_pkt + plan.grp_pkt_slot,
                                         g.dm_strata_group_pkt + plan.grp_pkt_slot,
                                         sizeof(StrataGroupPacket), g.stream, false);
                    } else if (hsg) {
                        cudaMemcpyAsync(g.d_strata_group_pkt + plan.grp_pkt_slot, hsg,
                                        sizeof(StrataGroupPacket), cudaMemcpyHostToDevice, g.stream);
                    } else {
                        cudaMemcpyAsync(g.d_strata_groups, g.h_strata_groups, (size_t)grp_cnt * sizeof(NcStrataMoeGroup), cudaMemcpyHostToDevice, g.stream);
                        cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                        cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                        cudaEventRecord(g.ev_h2d_groups, g.stream);
                        g.h2d_groups_pending = true;
                    }
                }
            }
        } else if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->slot_idx[gcnt] = k;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_slot[gcnt] = k;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->slot_idx[pcnt] = k;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_slot[pcnt] = k;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_slot, g.h_task_slot, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back(ExpertHit{t, t * K + k, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back(ExpertHit{t, t * K + k, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back(ExpertHit{t, t * K + k, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const bool kq_tc_shape = m.is_kquant && nc_kquant_grouped_tc_supported(m.w1_qtype, m.w2_qtype,
                                                                                    cfg.expert_latent_dim, cfg.expert_hidden_dim);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            const bool tc64_gpu  = (T >= 32) && ((kq_tc_shape && nc_tc_ok(g.sm_version)) ||
                                                 (mxfp4_tc_shape && nc_fp16_tc_ok(g.sm_version)));
            const bool tc64_peer = (T >= 32 && peer.active()) && ((kq_tc_shape && nc_tc_ok(peer.sm_version)) ||
                                                 (mxfp4_tc_shape && nc_fp16_tc_ok(peer.sm_version)));
            const size_t max_gpu_g  = tc64_gpu ? 64 : base_gpu_g;
            const size_t max_peer_g = tc64_peer ? 64 : base_gpu_g;

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            int32_t*        g_slts_dst = hgp ? hgp->slot_idx : g.h_task_slot;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            int32_t*        p_slts_dst = php ? php->slot_idx : peer.h_task_slot;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 &&
                (nc_tc_ok(g.sm_version) || nc_hip_generic_cold_ok(m.is_kquant)) &&
                (m.host_arena != nullptr) && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].tok;
                            g_slts_dst[tok_off + j] = gb[i + j].slot;
                            g_wts_dst[tok_off + j]  = gb[i + j].wt;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].tok;
                                p_slts_dst[p_tok_off + j] = pb[i + j].slot;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].wt;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    if (use_pcie_cold && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
                        // K-quant AVX-512 rows decode each weight tile once for the whole token batch, so batch up to
                        // 32 CPU hits per expert instead of 8 (less host weight traffic and unpack work on prefill).
                        const size_t cpu_group_step =
                            (m.slices[(size_t)e].fmt == ExpertFmt::KQUANT && nc_cpu_has_avx512()) ? (size_t)NC_KQUANT_MAX_GROUP : 8u;
                        for (size_t i = 0; i < cb.size(); i += cpu_group_step) {
                            int c = (int)std::min<size_t>(cpu_group_step, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].tok;
                                cg.weight[j]    = cb[i + j].wt;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            const double frac_sel = (pcie_frac_now >= 0.0) ? pcie_frac_now : pcie_frac;
            if (use_pcie_cold && frac_sel < 0.9999 && !plan.cold_pcie.empty()) {
                // --pcie-frac: a share of the cold experts goes over PCIe to the GPU, the rest stays on the CPU
                // pool; both run at the same time (Flash-Next prompt-path split). The GPU takes the experts with
                // the most tokens: staging costs bytes per expert, the CPU costs time per token.
                size_t n_gpu = (size_t)(frac_sel * (double)plan.cold_pcie.size() + 0.5);
                if (frac_sel > 0.0 && n_gpu == 0 && !plan.cold_pcie.empty()) n_gpu = 1;
                std::stable_sort(plan.cold_pcie.begin(), plan.cold_pcie.end(),
                                 [](const std::pair<int, std::vector<ExpertHit>>& a,
                                    const std::pair<int, std::vector<ExpertHit>>& b) {
                                     return a.second.size() > b.second.size();
                                 });
                for (size_t i = n_gpu; i < plan.cold_pcie.size(); ++i) {
                    const int e = plan.cold_pcie[i].first;
                    const auto& cbl = plan.cold_pcie[i].second;
                    const size_t cpu_group_step =
                        (m.slices[(size_t)e].fmt == ExpertFmt::KQUANT && nc_cpu_has_avx512()) ? (size_t)NC_KQUANT_MAX_GROUP : 8u;
                    for (size_t j = 0; j < cbl.size(); j += cpu_group_step) {
                        int c = (int)std::min<size_t>(cpu_group_step, cbl.size() - j);
                        CpuExpertGroup cg;
                        cg.fmt       = m.slices[(size_t)e].fmt;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = c;
                        for (int k2 = 0; k2 < c; ++k2) {
                            cg.token_idx[k2] = cbl[j + k2].tok;
                            cg.weight[k2]    = cbl[j + k2].wt;
                        }
                        plan.cpu_groups.push_back(cg);
                    }
                }
                plan.cold_pcie.resize(n_gpu);
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (hgp && g.dm_group_pkt) {   // STRATA_NC_KCOPY
                    nc_copy_bytes_sm(g.d_group_pkt + plan.grp_pkt_slot, g.dm_group_pkt + (hgp - g.h_group_pkt),
                                     sizeof(GpuGroupPacket), g.stream, false);
                } else if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_slot, g.h_task_slot, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            if (m.is_strata_mixed) {
                uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
                const bool host_has_bf16 = single_d2h && (g.dm_router_d2h != nullptr) &&
                                           (g.d_strata_lat_q8 != nullptr) && ((L & 127) == 0) &&
                                           (m.host_arena == nullptr);
                if (host_has_bf16) {
                    std::memcpy(dst_bf16, h_latf, (size_t)n_lat * sizeof(uint16_t));
                } else {
                    nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);
                }
                cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
                cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, peer.stream);
                cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
                peer.in_ring_busy[islot] = true;
                if (!plan.strata_use_tc_p && plan.strata_peer_any_w1_fwht) {
                    nc_fwht128_quant_q8_1_bf16_gpu(peer.d_latent_in, peer.d_strata_lat_q8, T, L, peer.stream);
                }
                if (!plan.use_grouped_gpu) {
                    cudaMemcpyAsync(peer.d_strata_task_pkt + plan.peer_pkt_slot,
                                    peer.h_strata_task_pkt + plan.peer_pkt_slot,
                                    (size_t)plan.n_peer_tasks * sizeof(NcStrataMoeTask),
                                    cudaMemcpyHostToDevice, peer.stream);
                    nc_strata_moe_tasks_gpu(
                        peer.d_strata_task_pkt[plan.peer_pkt_slot].tasks, plan.n_peer_tasks,
                        nullptr, peer.d_strata_lat_q8,
                        reinterpret_cast<float*>(peer.d_moe_inter), peer.d_strata_inter_q8,
                        peer.d_latent_accum, L, cfg.expert_hidden_dim, cfg.clamp_scale,
                        plan.strata_peer_any_w2_fwht, peer.stream, peer.d_latent_in);
                } else {
                    const NcStrataMoeGroup* p_sgrps = peer.d_strata_groups;
                    const int32_t*          p_stoks = peer.d_task_tok;
                    const float*            p_swts  = peer.d_task_wt;
                    if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                        cudaMemcpyAsync(peer.d_strata_group_pkt + plan.peer_grp_pkt_slot,
                                        peer.h_strata_group_pkt + plan.peer_grp_pkt_slot,
                                        sizeof(StrataGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                        p_sgrps = peer.d_strata_group_pkt[plan.peer_grp_pkt_slot].groups;
                        p_stoks = peer.d_strata_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                        p_swts  = peer.d_strata_group_pkt[plan.peer_grp_pkt_slot].weights;
                    } else {
                        cudaMemcpyAsync(peer.d_strata_groups, peer.h_strata_groups, (size_t)plan.n_peer_groups * sizeof(NcStrataMoeGroup), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                        cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                        peer.h2d_groups_pending = true;
                    }
                    nc_strata_moe_grouped_gpu(
                        p_sgrps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_stoks, p_swts, nullptr, peer.d_strata_lat_q8,
                        reinterpret_cast<float*>(peer.d_moe_inter), peer.d_strata_inter_q8,
                        peer.d_latent_accum, L, cfg.expert_hidden_dim, cfg.clamp_scale,
                        plan.strata_peer_any_w2_fwht, peer.stream,
                        T, peer.d_latent_in, plan.strata_use_tc_p, false, true);
                }
            } else {
                uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
                nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

                cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
                cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, peer.stream);
                cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
                peer.in_ring_busy[islot] = true;

                if (!plan.use_grouped_gpu) {
                    const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                    const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                    const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                    const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                    const int32_t*        pp_tk = peer.d_task_tok;
                    const int32_t*        pp_sl = peer.d_task_slot;
                    const float*          pp_wt = peer.d_task_wt;
                    if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                        cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                        peer.h_task_pkt + plan.peer_pkt_slot,
                                        sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                        pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                        pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                        pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                        pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                        pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                        pp_sl = peer.d_task_pkt[plan.peer_pkt_slot].slot_idx;
                        pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                    } else {
                        int pcnt = plan.n_peer_tasks;
                        cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_slot, peer.h_task_slot, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    }
                    if (m.is_kquant) {
                        nc_kquant_experts_gpu_batched(
                            m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                            pp_w1, pp_w2, pp_tk, pp_wt,
                            peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                            plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                    } else {
                        nc_mxfp4_experts_gpu_batched(
                            peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                            peer.d_moe_inter, peer.d_latent_accum,
                            plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                            peer.d_moe_slot_out, pp_sl, T, cfg.num_experts_per_tok);
                    }
                } else {
                    const GpuExpertGroup* p_grps = peer.d_groups;
                    const int32_t*        p_toks = peer.d_task_tok;
                    const int32_t*        p_slts = peer.d_task_slot;
                    const float*          p_wts  = peer.d_task_wt;
                    if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                        cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                        peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                        sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                        p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                        p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                        p_slts = peer.d_group_pkt[plan.peer_grp_pkt_slot].slot_idx;
                        p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                    } else {
                        cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_slot, peer.h_task_slot, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                        cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                        peer.h2d_groups_pending = true;
                    }
                    if (m.is_kquant) {
                        nc_kquant_experts_gpu_grouped(
                            m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                            p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                            p_toks, p_wts, peer.d_moe_inter,
                            peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                            L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                            T >= 32 && nc_tc_ok(peer.sm_version));
                    } else {
                        nc_mxfp4_experts_gpu_grouped(
                            peer.d_latent_in, p_grps, plan.n_peer_groups,
                            p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                            L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                            (T >= 32 && nc_fp16_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
                            peer.d_moe_slot_out, p_slts, T, cfg.num_experts_per_tok);
                    }
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        plan.cpu_signal_seq = 0;
        if (g.h_cpu_flag && g.h_cpu_flag[1] != 0u) {
            std::fprintf(stderr, "[nc] STRATA_NC_CPU_SIGNAL: GPU wait on the CPU experts timed out (2 s), aborting\n");
            std::abort();
        }
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                const bool sig = g.h_cpu_flag != nullptr && T <= 6;
                plan.cpu_signal_seq = sig ? ++g.cpu_flag_seq : 0u;
                if (cpu_pool1 && m.numa_rows && numa_rs) {   // STRATA_NC_NUMA_ROWS: both pools, half the rows each
                    cpu_pool->wait_groups_async();
                    cpu_pool1->wait_groups_async();
                    numa_groups0.assign(plan.cpu_groups.begin(), plan.cpu_groups.end());
                    numa_groups1.assign(plan.cpu_groups.begin(), plan.cpu_groups.end());
                    cpu_pool1->start_groups_async(numa_groups1.data(), (int)numa_groups1.size(), h_latf, h_cpu,
                                                  T, L, cfg.expert_hidden_dim, cfg.clamp_scale, nullptr, 0u, nullptr, nullptr, true);
                    cpu_pool->start_groups_async(numa_groups0.data(), (int)numa_groups0.size(), h_latf, h_cpu, T, L,
                                                 cfg.expert_hidden_dim, cfg.clamp_scale,
                                                 sig ? g.h_cpu_flag : nullptr, plan.cpu_signal_seq,
                                                 cpu_pool1.get(), nullptr, true);
                } else if (cpu_pool1 && m.numa_off != SIZE_MAX) {   // STRATA_NC_NUMA_SPLIT
                    cpu_pool->wait_groups_async();
                    cpu_pool1->wait_groups_async();
                    numa_groups0.clear(); numa_groups1.clear();
                    const uint8_t* cut = m.host_arena.get() + m.numa_off;
                    for (const auto& cg : plan.cpu_groups) (cg.w1_packed >= cut ? numa_groups1 : numa_groups0).push_back(cg);
                    const size_t n_out = (size_t)T * (size_t)L;
                    if (numa_out1.size() < n_out) numa_out1.resize(n_out);
                    std::memset(numa_out1.data(), 0, n_out * sizeof(float));
                    CpuMxfp4Pool* partner = nullptr;
                    if (!numa_groups1.empty()) {
                        cpu_pool1->start_groups_async(numa_groups1.data(), (int)numa_groups1.size(), h_latf, numa_out1.data(),
                                                      T, L, cfg.expert_hidden_dim, cfg.clamp_scale);
                        partner = cpu_pool1.get();
                    }
                    cpu_pool->start_groups_async(numa_groups0.data(), (int)numa_groups0.size(), h_latf, h_cpu, T, L,
                                                 cfg.expert_hidden_dim, cfg.clamp_scale,
                                                 sig ? g.h_cpu_flag : nullptr, plan.cpu_signal_seq,
                                                 partner, partner ? numa_out1.data() : nullptr);
                } else
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale,
                                             sig ? g.h_cpu_flag : nullptr, plan.cpu_signal_seq);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        if (plan.n_gpu_tasks > 0) {
            if (m.is_strata_mixed) {
                const int K = cfg.num_experts_per_tok;
                const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
                const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
                const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
                const float* d_latf = single_d2h ? reinterpret_cast<const float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;
                if (!plan.use_grouped_gpu) {
                    nc_strata_moe_tasks_gpu(
                        g.d_strata_task_pkt[plan.pkt_slot].tasks, plan.n_gpu_tasks,
                        d_latf, g.d_strata_lat_q8,
                        reinterpret_cast<float*>(g.d_moe_inter), g.d_strata_inter_q8,
                        g.d_latent_accum, L, I, cfg.clamp_scale,
                        plan.strata_gpu_any_w2_fwht, g.stream, g.d_latent_in);
                } else {
                    const NcStrataMoeGroup* ds_grps = plan.use_group_pkt ? g.d_strata_group_pkt[plan.grp_pkt_slot].groups  : g.d_strata_groups;
                    const int32_t*          ds_toks = plan.use_group_pkt ? g.d_strata_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
                    const float*            ds_wts  = plan.use_group_pkt ? g.d_strata_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;
                    nc_strata_moe_grouped_gpu(
                        ds_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        ds_toks, ds_wts, d_latf, g.d_strata_lat_q8,
                        reinterpret_cast<float*>(g.d_moe_inter), g.d_strata_inter_q8,
                        g.d_latent_accum, L, I, cfg.clamp_scale,
                        plan.strata_gpu_any_w2_fwht, g.stream,
                        T, g.d_latent_in, plan.strata_use_tc_g, false, true);
                }
            } else {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const int32_t*        dp_sl = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].slot_idx : g.d_task_slot;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const int32_t*        dg_slts = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].slot_idx : g.d_task_slot;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, T >= 32 && nc_tc_ok(g.sm_version));
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                    g.d_moe_slot_out, dp_sl, T, cfg.num_experts_per_tok);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_fp16_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
                    g.d_moe_slot_out, dg_slts, T, cfg.num_experts_per_tok);
            }
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU / CPU!)
        if (!plan.cold_pcie.empty()) {
            if (m.is_strata_mixed) {
                static_assert(sizeof(NcStrataMoeGroup) <= sizeof(GpuExpertGroup), "NcStrataMoeGroup must fit in cold group buffer");
                const size_t stage_cap = (size_t)g.cold_stage_slots * max_eb_total;
                const int n_total = (int)plan.cold_pcie.size();
                auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~63u; };
                int idx = 0;
                while (idx < n_total) {
                    const int idx_start = idx;
                    const int buf = g.cold_stage_cur;
                    g.cold_stage_cur ^= 1;
                    cudaEventSynchronize(g.ev_cold_compute[buf]);

                    int c_grps = 0, c_toks = 0;
                    size_t stage_used = 0;
                    bool batch_any_w2_fwht = false;
                    uint8_t* h_stage_base = g.h_cold_stage[buf];
                    uint8_t* d_stage_base = g.d_cold_stage[buf];
                    auto* h_sgrps = reinterpret_cast<NcStrataMoeGroup*>(g.h_cold_groups[buf]);
                    auto* d_sgrps = reinterpret_cast<NcStrataMoeGroup*>(g.d_cold_groups[buf]);

                    while (idx < n_total) {
                        const int e = plan.cold_pcie[(size_t)idx].first;
                        const size_t nb = (size_t)m.strata_body_b[(size_t)e];
                        const size_t nb_a = align64(nb);
                        if (stage_used > 0 && stage_used + nb_a > stage_cap) break;
                        const auto& toks = plan.cold_pcie[(size_t)idx].second;
                        const uint8_t* h_src = m.host_arena.get() + m.strata_host_off[(size_t)e];
                        if (m.host_arena_pinned) {
                            cudaMemcpyAsync(d_stage_base + stage_used, h_src, nb,
                                            cudaMemcpyHostToDevice, g.copy_stream);
                        } else {
                            std::memcpy(h_stage_base + stage_used, h_src, nb);
                        }
                        const uint8_t* d_base = d_stage_base + stage_used;
                        const size_t dn_off = (size_t)m.strata_dn_off[(size_t)e];
                        const uint8_t c1 = m.strata_w1_code[(size_t)e];
                        const uint8_t c2 = m.strata_w2_code[(size_t)e];
                        if (c2 != NC_STRATA_CODE_MXFP4) batch_any_w2_fwht = true;
                        for (size_t ti = 0; ti < toks.size(); ti += 64u) {
                            const int c = (int)std::min<size_t>(64u, toks.size() - ti);
                            h_sgrps[c_grps++] = NcStrataMoeGroup{d_base, d_base + dn_off, c_toks, c, c1, c2, 0};
                            for (int j = 0; j < c; ++j) {
                                g.h_cold_tok[buf][c_toks + j] = toks[ti + j].tok;
                                g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].wt;
                            }
                            c_toks += c;
                        }
                        stage_used += nb_a;
                        ++idx;
                    }
                    if (!m.host_arena_pinned) {
                        cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], stage_used,
                                        cudaMemcpyHostToDevice, g.copy_stream);
                    }
                    cudaMemcpyAsync(d_sgrps, h_sgrps, (size_t)c_grps * sizeof(NcStrataMoeGroup),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                    cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                    const bool skip_prep = (idx_start > 0 || plan.n_gpu_tasks > 0);
                    nc_strata_moe_grouped_gpu(
                        d_sgrps, c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf],
                        g.d_latent_in_f32, g.d_strata_lat_q8,
                        reinterpret_cast<float*>(g.d_moe_inter), g.d_strata_inter_q8,
                        g.d_latent_accum, L, I, cfg.clamp_scale,
                        batch_any_w2_fwht, g.stream,
                        T, g.d_latent_in, true, skip_prep, true);
                    cudaEventRecord(g.ev_cold_compute[buf], g.stream);
                }
            } else {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const bool kq_tc = m.is_kquant && nc_tc_ok(g.sm_version) &&
                               nc_kquant_grouped_tc_supported(m.w1_qtype, m.w2_qtype, L, I);
            const size_t max_cg = m.is_kquant ? (kq_tc ? 64u : ((L > 1024) ? 4u : 8u))
                                              : ((mxfp4_tc_shape && nc_fp16_tc_ok(g.sm_version)) ? 64u : 8u);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    if (m.host_arena_pinned) {
                        cudaMemcpyAsync(d_stage_base + off, m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                    } else {
                        std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    }
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j]  = toks[ti + j].tok;
                            g.h_cold_slot[buf][c_toks + j] = toks[ti + j].slot;
                            g.h_cold_wt[buf][c_toks + j]   = toks[ti + j].wt;
                        }
                        c_toks += c;
                    }
                }
                if (!m.host_arena_pinned) {
                    cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                }
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_slot[buf], g.h_cold_slot[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, kq_tc);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape && nc_fp16_tc_ok(g.sm_version),
                        g.d_moe_slot_out, g.d_cold_slot[buf], T, cfg.num_experts_per_tok);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
            }
        }

        // PR #4 + Round-4: join Peer GPU output + latent RMSNorm + optional S8_K FWHT128/Q8_1 in ONE fused kernel!
        const bool has_peer = (plan.n_peer_tasks > 0 && peer.active());
        const bool can_fuse_post = plan.cpu_groups.empty() && (T <= 6) && ((L & 127) == 0) &&
                                   (!has_peer || peer_direct_signal) &&
                                   (m.up_proj.qtype == NcQuantType::S8_K || m.up_proj.qtype == NcQuantType::BF16 ||
                                    m.up_proj.qtype == NcQuantType::FP8_B32);
        if (can_fuse_post) {
            const int oslot = plan.peer_out_slot;
            const float* peer_ptr = has_peer ? peer.d_latent_out_main[oslot] : nullptr;
            const volatile uint32_t* flag_ptr = has_peer ? peer.d_done_flag_main : nullptr;
            const bool fuse_s8k_q8 = (m.up_proj.qtype == NcQuantType::S8_K && g.d_act_q8 != nullptr);
            NcBlockQ8_1_G64* out_q8 = fuse_s8k_q8 ? reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8) : nullptr;
            nc_strata_wait_add_rmsnorm_q8_gpu(
                flag_ptr, plan.peer_wait_seq,
                g.d_latent_accum, peer_ptr,
                m.latent_norm, g.d_latent_normed,
                out_q8, m.up_proj.fwht128,
                T, L, cfg.norm_eps, g.stream,
                nullptr, 5000000000ULL, has_peer ? peer.d_wait_timed_out : nullptr);
            if (has_peer) {
                cudaEventRecord(peer.main_read_ev[oslot], g.stream);
                peer.out_ring_busy[oslot] = true;
            }
            const uint8_t* up_pre_q8 = fuse_s8k_q8 ? g.d_act_q8 : nullptr;
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, up_pre_q8, g.d_act_q8, g.fp8_deq_elems);
        } else {
            if (has_peer) {
                const int n_lat = T * L;
                const int oslot = plan.peer_out_slot;
                if (peer_direct_signal) {
                    nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream,
                                    nullptr, 5000000000ULL, peer.d_wait_timed_out);
                    nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream,
                               peer.d_wait_timed_out);
                } else {
                    cudaEventSynchronize(peer.done_ev);
                    cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                    cudaMemcpyHostToDevice, g.stream);
                    nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
                }
                cudaEventRecord(peer.main_read_ev[oslot], g.stream);
                peer.out_ring_busy[oslot] = true;
            }

            if (!plan.cpu_groups.empty()) {
                float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
                if (plan.cpu_async_started && plan.cpu_signal_seq != 0u) {
                    // The pool raises the flag after writing h_cpu: the GPU waits, the host goes on queueing (2 s guard).
                    nc_wait_flag_ge(g.d_cpu_flag, plan.cpu_signal_seq, g.stream, nullptr, 2000000000ULL, g.d_cpu_flag_to);
                    plan.cpu_async_started = false;
                } else if (plan.cpu_async_started) {
                    const bool hprof = host_prof_on() && T == 1;
                    const auto hp0 = hprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    cpu_pool->wait_groups_async();
                    if (hprof) {
                        host_prof().cpu_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hp0).count();
                        // GPU still running this layer's mixer / shared / hit experts when the CPU experts are done?
                        if (cudaStreamQuery(g.stream) == cudaErrorNotReady) ++host_prof().gpu_behind;
                    }
                    plan.cpu_async_started = false;
                } else {
                    if (g.h_cpu_flag) cpu_pool->wait_groups_async();   // a signalled job may still run
                    const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                    const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                    const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                    cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                         h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
                }
                const float* d_cpu_map = g.d_latent_cpu_ring_map[plan.cpu_slot];
                if (d_cpu_map && T <= 6) {   // STRATA_NC_CPU_ZEROCOPY: launched after the CPU pool is done (waited above)
                    nc_add_f32(g.d_latent_accum, d_cpu_map, (int64_t)T * L, g.stream);
                    cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                    g.cpu_ring_busy[plan.cpu_slot] = true;
                } else {
                    cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                    g.cpu_ring_busy[plan.cpu_slot] = true;
                    nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
                }
            }

            uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                size_t best_cap = SIZE_MAX;
                const size_t cand_b = m.is_strata_mixed ? (size_t)m.strata_body_b[(size_t)cand] : 0u;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    const size_t sl_cap = (m.is_strata_mixed && !m.strata_slot_cap.empty()) ? m.strata_slot_cap[(size_t)sl] : 0u;
                    if (m.is_strata_mixed && !m.strata_slot_cap.empty() && sl_cap < cand_b) {
                        continue;
                    }
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap) {
                        const bool better = m.is_strata_mixed
                            ? (sl_cap < best_cap || (sl_cap == best_cap && m.slot_last_use[(size_t)sl] < best_ts))
                            : (m.slot_last_use[(size_t)sl] < best_ts);
                        if (better) {
                            best_cap = sl_cap;
                            best_ts = m.slot_last_use[(size_t)sl];
                            victim_slot = sl;
                        }
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                const size_t copy_b = m.is_strata_mixed ? (size_t)m.strata_body_b[(size_t)cand] : m.eb.total();
                if (m.host_arena_pinned) {   // STRATA_NC_PIN_COLD: DMA straight from the pinned arena, no host memcpy
                    cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                    m.host_w1_p(cand), copy_b,
                                    cudaMemcpyHostToDevice, g.copy_stream);
                } else {
                    std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), copy_b);
                    cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                    g.h_promo_ring[ri], copy_b,
                                    cudaMemcpyHostToDevice, g.copy_stream);
                }
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false, int dmtp5_slot = 0) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        if (T == 1 && m.has_dmtp5 && dmtp5_slot >= 1 && dmtp5_slot <= m.dmtp5_slots) {
            static const bool use_dmtp5_adapter = []() {
                const char* e = std::getenv("STRATA_NC_DMTP5_ADAPTER");
                return e && std::atoi(e) != 0;
            }();
            if (use_dmtp5_adapter) {
                const int sl = dmtp5_slot - 1;
                nc_bf16_linear(gl.cublas, gl.d_mtp_concat,
                               m.d_dmtp5_lora_A + (size_t)sl * (size_t)m.dmtp5_rank * (size_t)(2 * H),
                               m.d_dmtp5_tmp, 1, m.dmtp5_rank, 2 * H, gl.stream, gl.d_fp8_deq);
                nc_bf16_linear(gl.cublas, m.d_dmtp5_tmp,
                               m.d_dmtp5_lora_B + (size_t)sl * (size_t)H * (size_t)m.dmtp5_rank,
                               m.d_dmtp5_delta, 1, H, m.dmtp5_rank, gl.stream, gl.d_fp8_deq);
                nc_dmtp5_add_bias_bf16_gpu(gl.d_mtp_x, m.d_dmtp5_delta,
                                           m.d_dmtp5_pos_emb + (size_t)sl * (size_t)H, H, gl.stream);
            }
        }

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false, int dmtp5_slot = 0) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft, dmtp5_slot);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.host_arena_pinned) {
            cudaHostUnregister(bw.moe.host_arena.get());
            bw.moe.host_arena_pinned = false;
        }
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->strata_file.close();
    impl_->mtp_strata_file.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->is_strata = false;
    impl_->has_mtp_gguf = false;
    impl_->has_mtp_strata = false;
    impl_->tok_emb_fwht128 = false;
    impl_->strata_strp_prior.clear();
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
        impl_->pcie_frac = opts.pcie_frac;
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_strata = NcStrataFile::is_strata_path(opts.model_dir);
    impl_->is_gguf   = !impl_->is_strata && NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_strata) {
        if (!impl_->strata_file.open(opts.model_dir, err)) return false;
        int s5_checked = 0;
        if (!impl_->strata_file.verify_section5_cpu(err, &s5_checked)) return false;
        if (!opts.quiet) {
            std::fprintf(stderr, "[nc] .strata Section 5 self-check PASS (%d codecs, tier=%s, fmt=%s)\n",
                         s5_checked, impl_->strata_file.tier().c_str(), impl_->strata_file.format_version().c_str());
        }
        if (!parse_nc_config_from_strata(impl_->strata_file, cfg_, err)) return false;
        if (impl_->strata_file.find_section2("strp_prior_f32") != nullptr) {
            std::vector<uint8_t> raw_prior;
            std::string perr;
            if (impl_->strata_file.read_section2_blob("strp_prior_f32", raw_prior, perr) &&
                raw_prior.size() == (size_t)cfg_.num_moe_layers * (size_t)cfg_.num_experts * sizeof(float)) {
                impl_->strata_strp_prior.resize((size_t)cfg_.num_moe_layers * (size_t)cfg_.num_experts);
                std::memcpy(impl_->strata_strp_prior.data(), raw_prior.data(), raw_prior.size());
            }
        }
    } else if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q5_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    std::string eff_mtp_dir = opts.mtp_dir;
    if (opts.load_mtp && eff_mtp_dir.empty() && impl_->is_strata) {
        namespace fs = std::filesystem;
        const fs::path cand = fs::path(opts.model_dir).parent_path() / "NemoChonk-Nano-95B-A7B-DMTP5.strata";
        std::error_code ec;
        if (fs::is_regular_file(cand, ec)) eff_mtp_dir = cand.string();
    }
    if (opts.load_mtp && !eff_mtp_dir.empty()) {
        if (NcStrataFile::is_strata_path(eff_mtp_dir)) {
            if (!impl_->mtp_strata_file.open(eff_mtp_dir, err)) return false;
            int s5_mtp = 0;
            if (!impl_->mtp_strata_file.verify_section5_cpu(err, &s5_mtp)) return false;
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] DMTP5 .strata Section 5 self-check PASS (%d codecs, %zu experts)\n",
                             s5_mtp, impl_->mtp_strata_file.experts().size());
            }
            impl_->has_mtp_strata = true;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 5;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_strata_file.has_trunk("mtp_layers.0.shortcut_moe_pre_norm.weight");
        } else if (NcGgufDir::is_gguf_path(eff_mtp_dir)) {
            if (!impl_->mtp_gguf.open(eff_mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        const uint8_t* e8p_tab = impl_->strata_file.e8p_table() ? impl_->strata_file.e8p_table()
                                                                : impl_->mtp_strata_file.e8p_table();
        if (e8p_tab != nullptr) nc_strata_upload_e8p_table(e8p_tab, g.dev_id);
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::string fmt_tag = impl_->is_strata ? (std::string("native .strata:") + impl_->strata_file.tier())
                            : (impl_->is_gguf ? std::string("native GGUF") : std::string("Safetensors"));
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     fmt_tag.c_str(),
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_strata) {
        const auto* te = impl_->strata_file.find_trunk("tok_embeddings.weight");
        if (!te) { err = "missing .strata tok_embeddings.weight"; return false; }
        impl_->tok_emb_fwht128 = te->fwht128;
        if (te->format == "S6_K") {
            impl_->tok_emb_qtype = NcQuantType::S6_K;
            impl_->tok_emb_row_bytes = (size_t)(cfg_.dim / 256) * 198u;
        } else if (te->format == "S8_K") {
            impl_->tok_emb_qtype = NcQuantType::S8_K;
            impl_->tok_emb_row_bytes = (size_t)(cfg_.dim / 256) * 262u;
        } else if (te->format == "BF16") {
            impl_->tok_emb_qtype = NcQuantType::BF16;
            impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2u;
        } else {
            err = "unsupported .strata tok_embeddings.weight format: " + te->format;
            return false;
        }
        const size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->strata_file.read_trunk_raw("tok_embeddings.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        // Routed experts can live in host RAM / be promoted on demand, so only resident dense weights consume
        // guaranteed VRAM. Counting the full expert payload here collapsed auto-chunk to 256 on 12-16 GB cards
        // and forced every prefill chunk to stream nearly every expert from host RAM again.
        size_t dense_bytes = 0;
        size_t expert_bytes = 0;
        if (impl_->is_strata) {
            dense_bytes = (size_t)impl_->strata_file.section_bytes(1);
            expert_bytes = (size_t)impl_->strata_file.section_bytes(4);
            if (impl_->has_mtp_strata) {
                dense_bytes += (size_t)impl_->mtp_strata_file.section_bytes(1);
                expert_bytes += (size_t)impl_->mtp_strata_file.section_bytes(4);
            }
        } else if (impl_->is_gguf) {
            nc_gguf_account_vram(impl_->gguf, dense_bytes, expert_bytes);
            if (impl_->has_mtp_gguf) nc_gguf_account_vram(impl_->mtp_gguf, dense_bytes, expert_bytes, true);
        } else {
            for (const auto& kv : impl_->st.tensors) dense_bytes += (size_t)kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t kv_est = (size_t)opts.max_ctx * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t need_b = dense_bytes + kv_est;
        size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        // If every expert already fits in the free VRAM, reserve their slots before sizing the activation scratch
        // so a large-capacity card does not evict experts just to grow the chunk. When experts spill to host RAM
        // (the common 12-24 GB case) the headroom above the dense+KV footprint is available to activation buffers.
        const bool experts_fit_vram = (expert_bytes > 0 && expert_bytes < headroom);
        if (experts_fit_vram) headroom -= expert_bytes;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
        if (impl_->is_strata || impl_->has_mtp_strata) {
            const int strata_cap = (experts_fit_vram && headroom >= (6ULL << 30)) ? 2048 : 1024;
            if (Tmax > strata_cap) Tmax = strata_cap;
        }
        // Host-offloaded MoE: on 12-16 GB cards (!allow_1024) the CPU pool dominates prefill and its intermediate
        // buffers (T*K*I) spill LLC above ~512 tokens while costing scarce VRAM expert slots (512 beats 1024/2048
        // by 5-10% on RTX 3080 Ti). On 24 GB+ / multi-GPU rigs (allow_1024), PCIe cold-expert GPU prefill and
        // 90%+ VRAM hit rates amortize best at 1024 (keeps +15..20% pp4K advantage over 512 on RTX 3090).
        if (opts.pcie_frac < 0.9999 && headroom >= (1536ULL << 20) && Tmax < 2048) Tmax = 2048;
        if (expert_bytes > 0 && !experts_fit_vram) {
            const int off_cap = (opts.pcie_frac < 0.9999) ? 2048 : (allow_1024 ? 1024 : 512);
            if (Tmax > off_cap) Tmax = off_cap;
        }
        if (!opts.quiet) {
            std::fprintf(stderr,
                         "[nc]   auto chunk=%d: free=%.2f GiB, dense=%.2f GiB, kv_est=%.2f GiB, headroom=%.2f GiB, experts=%.2f GiB\n",
                         Tmax, (double)sum_free_b / (1024.0 * 1024.0 * 1024.0),
                         (double)dense_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double)kv_est / (1024.0 * 1024.0 * 1024.0),
                         (double)headroom / (1024.0 * 1024.0 * 1024.0),
                         (double)expert_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }
    opts_.max_chunk = Tmax;
    // Opt-in: only the routed MoE needs the whole prefill chunk (it amortizes cold-expert transfers); the mixer, the
    // dense FFN and the shared expert run in sub-chunks of Tmix tokens, so their ~200 KB/token of buffers scale with
    // Tmix instead of Tmax. The MTP prefill catch-up runs in Tmix pieces; not with lookup decoding.
    int Tmix = Tmax;
    if (const char* mc = std::getenv("STRATA_NC_MIX_CHUNK")) {
        const int v = std::atoi(mc);
        if (v >= 32 && v < Tmax && opts.lookup_min_match <= 0) Tmix = v;
    }
    impl_->mix_chunk = (Tmix < Tmax) ? Tmix : 0;
    if (impl_->mix_chunk > 0) std::fprintf(stderr, "[nc]   prefill: chunk %d, mixer/dense/shared sub-chunk %d (STRATA_NC_MIX_CHUNK)\n", Tmax, Tmix);
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    bool has_kquant_moe = false;
    if (impl_->is_gguf) {
        auto is_kq_moe_prefix = [](const NcGgufDir& src, const std::string& bp) {
            const auto* tu = src.find(bp + ".ffn_up_exps.weight");
            const auto* td = src.find(bp + ".ffn_down_exps.weight");
            return (tu && nc_qtype_is_kquant_expert(tu->qtype)) ||
                   (td && nc_qtype_is_kquant_expert(td->qtype));
        };
        for (int li = 0; li < (int)cfg_.blocks.size() && !has_kquant_moe; ++li) {
            has_kquant_moe = is_kq_moe_prefix(impl_->gguf, "blk." + std::to_string(li));
        }
        if (!has_kquant_moe && opts.load_mtp) {
            if (impl_->has_mtp_gguf) {
                has_kquant_moe = is_kq_moe_prefix(impl_->mtp_gguf, impl_->mtp_gguf_bpref);
            } else if (cfg_.gguf_mtp_block >= 0) {
                has_kquant_moe = is_kq_moe_prefix(impl_->gguf, "blk." + std::to_string(cfg_.gguf_mtp_block));
            }
        }
    }

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmix * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmix * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_slot_out  = g.dev_alloc<float>((size_t)Tmax * K * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        const bool need_strata_scratch = (impl_->is_strata || impl_->has_mtp_strata);
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((need_strata_scratch ? 2u : 1u) * (size_t)Tmax * K * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok  = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_slot = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt   = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf || need_strata_scratch || nc_env_on("STRATA_NC_DENSE_Q8")) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            const size_t act_b = std::max(
                (size_t)6 * nc_act_img_col_bytes(max_act_k),
                (size_t)6 * (size_t)(max_act_k / 64) * sizeof(NcBlockQ8_1_G64));
            if (!(g.d_act_q8 = g.dev_alloc<uint8_t>(act_b, err))) return false;
        }
        if (impl_->is_gguf && has_kquant_moe) {
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }
        cudaDeviceProp kcopy_prop{};
        const bool can_map_host = (cudaGetDeviceProperties(&kcopy_prop, g.dev_id) == cudaSuccess && kcopy_prop.canMapHostMemory != 0);
        const char* kc_env = std::getenv("STRATA_NC_KCOPY");
#if defined(STRATA_USE_HIP)
        const bool kcopy = (kc_env != nullptr && std::atoi(kc_env) > 0 && can_map_host);
#else
        const bool kcopy = ((kc_env == nullptr) ? can_map_host : (std::atoi(kc_env) > 0 && can_map_host));
#endif
        if (need_strata_scratch) {
            if (!(g.d_strata_lat_q8    = g.dev_alloc<NcBlockQ8_1_G64>((size_t)Tmax * (size_t)(L / 64), err))) return false;
            if (!(g.d_strata_inter_q8  = g.dev_alloc<NcBlockQ8_1_G64>((size_t)Tmax * K * (size_t)(I / 64), err))) return false;
            if (!(g.d_strata_groups    = g.dev_alloc<NcStrataMoeGroup>((size_t)Tmax * K, err))) return false;
            if (!(g.d_strata_task_pkt  = g.dev_alloc<StrataTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
            if (!(g.d_strata_group_pkt = g.dev_alloc<StrataGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
            NC_CUDA_CHECK(cudaMallocHost(&g.h_strata_groups, (size_t)Tmax * K * sizeof(NcStrataMoeGroup)));
            if (kcopy) {
                NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_strata_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(StrataTaskPacket), cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.dm_strata_task_pkt, (void*)g.h_strata_task_pkt, 0));
                NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_strata_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(StrataGroupPacket), cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.dm_strata_group_pkt, (void*)g.h_strata_group_pkt, 0));
            } else {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_strata_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(StrataTaskPacket)));
                NC_CUDA_CHECK(cudaMallocHost(&g.h_strata_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(StrataGroupPacket)));
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_slot, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        if (kcopy) {
            if (kc_env != nullptr) {
                std::fprintf(stderr, "[nc] STRATA_NC_KCOPY: router D2H and group packet H2D copied by a kernel, not the copy engine\n");
            }
            NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_router_d2h, sd2h_cap, cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.dm_router_d2h, (void*)g.h_router_d2h, 0));
        } else
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        if (kcopy) {
            NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket), cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.dm_group_pkt, (void*)g.h_group_pkt, 0));
        } else
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        if (std::getenv("STRATA_NC_CPU_SIGNAL")) {
            NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_cpu_flag, 2 * sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped));
            g.h_cpu_flag[0] = g.h_cpu_flag[1] = 0u;
            NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.d_cpu_flag, (void*)g.h_cpu_flag, 0));
            g.d_cpu_flag_to = g.d_cpu_flag + 1;
            std::fprintf(stderr, "[nc] STRATA_NC_CPU_SIGNAL: decode CPU experts signal the GPU stream directly\n");
        }
        static const bool cpu_zerocopy = std::getenv("STRATA_NC_CPU_ZEROCOPY") && std::atoi(std::getenv("STRATA_NC_CPU_ZEROCOPY")) > 0;
        if (cpu_zerocopy) std::fprintf(stderr, "[nc] STRATA_NC_CPU_ZEROCOPY: decode reads the CPU experts' output over PCIe, no H2D\n");
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            if (cpu_zerocopy) {
                NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.d_latent_cpu_ring_map[ri], (void*)g.h_latent_cpu_ring[ri], 0));
            } else {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            }
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_strata) {
            const auto& sf = impl_->strata_file;
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);
            if (!impl_->strata_upload_bf16(sf, g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->strata_load_wide_conn(sf, g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->strata_load_gdp(sf, g, mpref + ".attention", cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || !opts.dflash2_dir.empty() || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->strata_load_dsa(sf, g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->strata_upload_bf16(sf, g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->strata_load_wide_conn(sf, g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->strata_upload_linear(sf, g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->strata_upload_linear(sf, g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->strata_upload_bf16(sf, g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->strata_load_wide_conn(sf, g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->strata_load_moe_dense_only(sf, g, fpref, cfg_, true, spec.moe_idx, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || !opts.dflash2_dir.empty() || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || !opts.dflash2_dir.empty() || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_strata) {
            const auto& sf = impl_->strata_file;
            if (!impl_->strata_upload_f32(sf, gl, "wide_residual_readout.read_logit", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->strata_upload_bf16(sf, gl, "norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->strata_upload_linear(sf, gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
            if ((opts.load_mtp || !opts.dflash2_dir.empty()) && sf.find_section2("draft32k_ids_i32") && sf.find_section2("draft32k_mxfp4_slab")) {
                std::vector<uint8_t> raw_ids, raw_slab;
                std::string d_err;
                if (sf.read_section2_blob("draft32k_ids_i32", raw_ids, d_err) &&
                    sf.read_section2_blob("draft32k_mxfp4_slab", raw_slab, d_err)) {
                    const int dN = (int)(raw_ids.size() / sizeof(int32_t));
                    const size_t ids_b = (size_t)dN * sizeof(int32_t);
                    const size_t nib_b = (size_t)dN * (size_t)(H / 2);
                    const size_t sc_b  = (size_t)dN * (size_t)(H / 32);
                    if (dN > 0 && raw_ids.size() == ids_b && raw_slab.size() == nib_b + sc_b) {
                        if ((gl.d_draft32k_ids = gl.dev_alloc<int32_t>((size_t)dN, err)) &&
                            (gl.d_draft32k_w   = gl.dev_alloc<uint8_t>(nib_b, err)) &&
                            (gl.d_draft32k_s   = gl.dev_alloc<uint8_t>(sc_b, err))) {
                            NC_CUDA_CHECK(cudaMemcpy(gl.d_draft32k_ids, raw_ids.data(), ids_b, cudaMemcpyHostToDevice));
                            NC_CUDA_CHECK(cudaMemcpy(gl.d_draft32k_w, raw_slab.data(), nib_b, cudaMemcpyHostToDevice));
                            NC_CUDA_CHECK(cudaMemcpy(gl.d_draft32k_s, raw_slab.data() + nib_b, sc_b, cudaMemcpyHostToDevice));
                            gl.draft32k_n = dN;
                            if (!opts.quiet) {
                                std::fprintf(stderr, "[nc] Loaded .strata Draft32K MXFP4 shortlist head (%d tokens, %.1f MiB)\n",
                                             dN, (double)raw_slab.size() / (1024.0 * 1024.0));
                            }
                        } else {
                            err.clear();
                        }
                    }
                }
            }
        } else if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_cnt, sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_val, (size_t)1024 * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_id, (size_t)1024 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_spec_logits, (size_t)cfg_.vocab_size * sizeof(float)));

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        if (!opts.dflash2_dir.empty()) {
            if (!impl_->dflash2.load(opts.dflash2_dir, impl_->gpus.back().dev_id, err, opts_.max_chunk)) return false;
        }
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->has_mtp_strata || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (impl_->has_mtp_strata) {
                const auto& msf = impl_->mtp_strata_file;
                if (!impl_->strata_upload_bf16(msf, gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->strata_upload_bf16(msf, gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->strata_upload_linear(msf, gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->strata_upload_bf16(msf, gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->strata_upload_bf16(msf, gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->strata_load_dsa(msf, gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->strata_upload_bf16(msf, gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->strata_load_moe_dense_only(msf, gl, "mtp_layers.0", cfg_, false, 0, m.moe, err)) return false;
                if (msf.has_trunk("dmtp5.lora_A") && msf.has_trunk("dmtp5.lora_B") && msf.has_trunk("dmtp5.slot_pos_emb")) {
                    const auto* ta = msf.find_trunk("dmtp5.lora_A");
                    if (ta && ta->shape.size() == 3) {
                        m.dmtp5_slots = (int)ta->shape[0];
                        m.dmtp5_rank  = (int)ta->shape[1];
                    }
                    if (!impl_->strata_upload_bf16(msf, gl, "dmtp5.lora_A", (size_t)m.dmtp5_slots * (size_t)m.dmtp5_rank * (size_t)(2 * H), m.d_dmtp5_lora_A, err)) return false;
                    if (!impl_->strata_upload_bf16(msf, gl, "dmtp5.lora_B", (size_t)m.dmtp5_slots * (size_t)H * (size_t)m.dmtp5_rank, m.d_dmtp5_lora_B, err)) return false;
                    if (!impl_->strata_upload_f32(msf, gl, "dmtp5.slot_pos_emb", (size_t)m.dmtp5_slots * (size_t)H, m.d_dmtp5_pos_emb, err)) return false;
                    if (!(m.d_dmtp5_tmp   = gl.dev_alloc<__nv_bfloat16>((size_t)m.dmtp5_rank, err))) return false;
                    if (!(m.d_dmtp5_delta = gl.dev_alloc<__nv_bfloat16>((size_t)H, err))) return false;
                    m.has_dmtp5 = true;
                    if (!opts.quiet) {
                        std::fprintf(stderr, "[nc] Loaded DMTP-5 LoRA adapters (%d slots, rank=%d)\n", m.dmtp5_slots, m.dmtp5_rank);
                    }
                }
            } else if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmix * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmix * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = max_q;
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && (nc_tc_ok(g.sm_version) || nc_hip_generic_cold_ok(false)) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (opts.pcie_frac < 0.9999 && gbps >= 1.0 && Tmax >= 256) {
                        // A share (--pcie-frac F|auto) works on a slow link: the CPU keeps the larger part
                        // and the GPU takes a slice while it streams, so the gate opens from ~1 GB/s on.
                        enable_cold_stage = true;
                        cold_min_t = 256;
                    } else if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (impl_->is_strata && gbps >= 20.0 && Tmax >= 256) {
                        enable_cold_stage = true;
                        cold_min_t = 256;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage) {
            const char* stage_env = std::getenv("STRATA_NC_COLD_STAGE_MIB");   // opt-in, default 32 MiB as before
            const size_t stage_mib = stage_env ? (size_t)std::max(1, std::atoi(stage_env)) : 32u;
            const int cslots = stage_env ? std::clamp((int)((stage_mib << 20) / impl_->max_eb_total), 4, 4096)
                                         : std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_slot[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_slot[bi]   = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            } else {
                std::fprintf(stderr, "[nc]   GPU %d cold-expert staging disabled (alloc failed)\n", g.dev_id);
            }
        }
    }

    int peer_slots_per_layer = 0;
    size_t peer_avail_bytes = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        const uint8_t* peer_e8p_tab = impl_->strata_file.e8p_table() ? impl_->strata_file.e8p_table()
                                                                     : impl_->mtp_strata_file.e8p_table();
        if (peer_e8p_tab != nullptr) nc_strata_upload_e8p_table(peer_e8p_tab, p.dev_id);
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        const bool peer_strata_scratch = (impl_->is_strata || impl_->has_mtp_strata);
        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((peer_strata_scratch ? 2u : 1u) * (size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_slot_out    = p.dev_alloc<float>((size_t)Tmax * K * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_slot       = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf && has_kquant_moe) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }
        if (peer_strata_scratch) {
            if (!(p.d_latent_in_f32    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
            if (!(p.d_strata_lat_q8    = p.dev_alloc<NcBlockQ8_1_G64>((size_t)Tmax * (size_t)(L / 64), err))) return false;
            if (!(p.d_strata_inter_q8  = p.dev_alloc<NcBlockQ8_1_G64>((size_t)Tmax * K * (size_t)(I / 64), err))) return false;
            if (!(p.d_strata_groups    = p.dev_alloc<NcStrataMoeGroup>((size_t)Tmax * K, err))) return false;
            if (!(p.d_strata_task_pkt  = p.dev_alloc<StrataTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
            if (!(p.d_strata_group_pkt = p.dev_alloc<StrataGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
            NC_CUDA_CHECK(cudaMallocHost(&p.h_strata_groups, (size_t)Tmax * K * sizeof(NcStrataMoeGroup)));
            NC_CUDA_CHECK(cudaMallocHost(&p.h_strata_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(StrataTaskPacket)));
            NC_CUDA_CHECK(cudaMallocHost(&p.h_strata_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(StrataGroupPacket)));
            for (int ri = 0; ri < PeerCtx::RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_f32_ring[ri], (size_t)Tmax * L * sizeof(float)));
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_slot, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, 2 * sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        p.h_done_flag[0] = 0;
        p.h_done_flag[1] = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));
        p.d_wait_timed_out = p.d_done_flag_main + 1;

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        peer_avail_bytes = p_avail;
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        size_t rem_strata_total = 0;
        for (auto& pr : gpu_moes) {
            if (pr.first->is_strata_mixed) rem_strata_total += impl_->strata_layer_total_expert_bytes(*pr.first);
        }
        size_t rem_strata_vram = avail_b;
        size_t rem_strata_peer = (gi == 0 && impl_->peer.active()) ? peer_avail_bytes : 0;
        int strata_layer_cnt = 0;
        int strata_vram_sum = 0;
        int strata_peer_sum = 0;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = false;
            if (mp->is_strata_mixed) {
                const size_t lbytes = impl_->strata_layer_total_expert_bytes(*mp);
                const double frac = (rem_strata_total > 0) ? ((double)lbytes / (double)rem_strata_total) : 1.0;
                const size_t lv_b = std::min(rem_strata_vram, (size_t)((double)rem_strata_vram * frac));
                const size_t lp_b = std::min(rem_strata_peer, (size_t)((double)rem_strata_peer * frac));
                const float* prior_ptr = (mi >= 0 && (size_t)(mi + 1) * (size_t)cfg_.num_experts <= impl_->strata_strp_prior.size())
                    ? (impl_->strata_strp_prior.data() + (size_t)mi * (size_t)cfg_.num_experts) : nullptr;
                const std::vector<int>* hot_ids_ptr = (mi < 0 && mp->strata_src) ? &mp->strata_src->hot_expert_ids() : nullptr;
                ok = impl_->strata_load_moe_experts_placed(g, *mp, cfg_, lv_b, opts.promote_thresh, err, peer_arg, lp_b, prior_ptr, hot_ids_ptr);
                if (ok) {
                    rem_strata_total = (rem_strata_total > lbytes) ? (rem_strata_total - lbytes) : 0;
                    rem_strata_vram  = (rem_strata_vram  > mp->strata_vram_bytes) ? (rem_strata_vram  - mp->strata_vram_bytes) : 0;
                    rem_strata_peer  = (rem_strata_peer  > mp->strata_peer_bytes) ? (rem_strata_peer  - mp->strata_peer_bytes) : 0;
                    strata_layer_cnt++;
                    strata_vram_sum += mp->vram_slots;
                    strata_peer_sum += mp->peer_vram_slots;
                }
            } else {
                ok = use_gguf_exp
                    ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                    : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            }
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            if (mp->is_strata_mixed) {
                placement_.expert_vram_gib[(size_t)gi] += (double)mp->strata_vram_bytes / (1024.0 * 1024.0 * 1024.0);
                placement_.peer_expert_vram_gib += (double)mp->strata_peer_bytes / (1024.0 * 1024.0 * 1024.0);
            } else {
                placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
                placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            }
        }
        if (strata_layer_cnt > 0) {
            placement_.vram_slots_per_moe[(size_t)gi] = strata_vram_sum / strata_layer_cnt;
            if (gi == 0 && impl_->peer.active()) placement_.peer_slots_per_moe = strata_peer_sum / strata_layer_cnt;
        }
    }
    {   // opt-in: pin the host expert arenas once, so cold PCIe prefill DMAs them without a staging memcpy
        const char* pin_env = std::getenv("STRATA_NC_PIN_COLD");
        bool any_cold = false;
        for (const auto& g : impl_->gpus) any_cold = any_cold || g.cold_stage_slots > 0;
        const bool do_pin = pin_env ? (std::atoi(pin_env) > 0) : any_cold;
        if (do_pin) {
            const auto t0 = std::chrono::steady_clock::now();
            size_t pinned_b = 0;
            for (auto& bw : impl_->blocks) {
                auto& m = bw.moe;
                if (bw.spec.ffn != FfnKind::MOE || !m.host_arena || m.host_arena_bytes == 0) continue;
                if (cudaHostRegister(m.host_arena.get(), m.host_arena_bytes, cudaHostRegisterPortable) == cudaSuccess) {
                    m.host_arena_pinned = true;
                    pinned_b += m.host_arena_bytes;
                } else {
                    cudaGetLastError();
                }
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[nc]   pinned %.2f GiB of host experts for cold PCIe prefill in %.1fs (STRATA_NC_PIN_COLD)\n",
                         (double)pinned_b / (1024.0 * 1024.0 * 1024.0), secs);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    if (Impl::numa_split().on) {
        impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(Impl::numa_split().c0);
        impl_->cpu_pool1 = std::make_unique<CpuMxfp4Pool>(Impl::numa_split().c1);
        if (Impl::numa_split().rows) {
            impl_->numa_rs = std::make_unique<NcRowSplit>();
            impl_->numa_rs->inter.assign((size_t)8 * (size_t)cfg_.num_experts_per_tok * (size_t)cfg_.expert_hidden_dim, 0.0f);
            impl_->cpu_pool->set_row_split(impl_->numa_rs.get(), 0);
            impl_->cpu_pool1->set_row_split(impl_->numa_rs.get(), 1);
            std::fprintf(stderr, "[nc] STRATA_NC_NUMA_ROWS: decode CPU jobs split by rows across the two pools\n");
        }
        std::fprintf(stderr, "[nc] STRATA_NC_NUMA_SPLIT: CPU experts split over two pools (%zu + %zu threads), upper half of each arena on node 1\n",
                     Impl::numa_split().c0.size(), Impl::numa_split().c1.size());
    } else {
        impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    }
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        impl_->mmproj.set_keep_weights(opts.mmproj_keep_weights);
        impl_->mmproj.set_vision_cpu(opts.mmproj_vision_cpu);
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
        if (impl_->mmproj.needs_img_break()) {
            const int brk_id = 12; // Tekken [IMG_BREAK]
            std::vector<uint16_t> brk_bf16((size_t)cfg_.dim);
            impl_->stage_token_embeddings(&brk_id, 1, cfg_.dim, cfg_.vocab_size, brk_bf16.data());
            impl_->mmproj.set_img_break_bf16(brk_bf16.data(), cfg_.dim);
        }
    }
    reset_state();

    if (!opts.quiet) {
        const auto rs = nc_gguf_read_stats();
        if (rs.calls > 0) {
            std::fprintf(stderr, "[nc] GGUF positional reads: %llu calls, %.2f GiB, %.2f s (avg %.2f ms/call, %.0f MB/s)\n",
                         (unsigned long long)rs.calls,
                         (double)rs.bytes / (1024.0 * 1024.0 * 1024.0),
                         (double)rs.us / 1e6,
                         (double)rs.us / 1e3 / (double)rs.calls,
                         (rs.us > 0) ? ((double)rs.bytes / 1048576.0 / ((double)rs.us / 1e6)) : 0.0);
        }
    }

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
            if (gs.ssm_hist != nullptr) {
                // The verify rollback reads this history and it survives a reset, so a rejection in one
                // request could replay the previous request's final verify state into the trunk.
                cudaMemsetAsync(gs.q_conv_hist, 0, (size_t)6 * cfg_.gdp_q_dim() * 3 * 2, g.stream);
                cudaMemsetAsync(gs.k_conv_hist, 0, (size_t)6 * cfg_.gdp_k_dim() * 3 * 2, g.stream);
                cudaMemsetAsync(gs.v_conv_hist, 0, (size_t)6 * cfg_.gdp_v_dim() * 3 * 2, g.stream);
                cudaMemsetAsync(gs.ssm_hist, 0, (size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim *
                                                      cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
            }
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    if (impl_->dflash2.loaded) {
        impl_->dflash2.reset();   // the costs stay measured, but a new prompt is probed at full depth
    }
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    impl_->ram_save(cp, cfg_, opts_);

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    // A conversation whose DSA rows were overwritten may still be in the host-RAM cache.
    impl_->ram_restore(token_ids, max_match, cfg_, opts_, stats_);

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err,
                              const std::function<bool(int, int)>& progress_cb) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err, nullptr, progress_cb);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err,
                                  const std::function<bool(int, int)>& progress_cb) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err, progress_cb);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err, progress_cb)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if (!impl_->check_peer_wait(err)) return false;
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    constexpr int INLINE_CAND = 64;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream, top_k);
    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_val, gl.d_cand_val, (size_t)INLINE_CAND * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_id, gl.d_cand_id, (size_t)INLINE_CAND * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    if (!impl_->check_peer_wait(err)) return false;
    const int32_t cnt = *gl.h_cand_cnt;

    const NcSamplingParams sp_row{temp, top_p, min_p, top_k};
    NcSamplingDist dist;
    if (cnt > 0 && cnt <= MAX_CAND) {
        if (cnt > INLINE_CAND) {
            const int rem = cnt - INLINE_CAND;
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_val + INLINE_CAND, gl.d_cand_val + INLINE_CAND,
                                          (size_t)rem * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_id + INLINE_CAND, gl.d_cand_id + INLINE_CAND,
                                          (size_t)rem * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            if (!impl_->check_peer_wait(err)) return false;
        }
        std::vector<std::pair<float, int>> cands;
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({gl.h_cand_val[i], gl.h_cand_id[i]});
        nc_sampling_dist_from_cands(cands, sp_row, dist);
    } else {
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_spec_logits, gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if (!impl_->check_peer_wait(err)) return false;
        nc_sampling_dist(gl.h_spec_logits, V, sp_row, dist);
    }
    std::mt19937_64 rgen(rng_seed);
    *out_id = nc_sample_dist(dist, rgen);
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err,
                                       const int* emb_ids,
                                       const std::function<bool(int, int)>& progress_cb) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err, emb_ids, progress_cb);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err,
                                  const int* emb_ids,
                                  const std::function<bool(int, int)>& progress_cb) {
    if (T <= 0) return true;
    // The ids the prefix tracker and active_tokens_ record: the tokens, or the image ids given with embeddings.
    const int* rec_ids = token_ids ? token_ids : emb_ids;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    // --pcie-frac auto: the share follows the effective prefill chunk. A bigger chunk amortises the same
    // staging bytes over more tokens, so it pays a larger GPU share (measured 2026-12-19: 0.25 at 512,
    // 0.35 at 2048, 0.50 at 4096).
    if (opts_.pcie_frac < 0.0) {
        const int eff_chunk = (T < opts_.max_chunk) ? T : opts_.max_chunk;
        double f;
        if (eff_chunk <= 512)       f = 0.25;
        else if (eff_chunk <= 1024) f = 0.30;
        else if (eff_chunk <= 2048) f = 0.35;
        else                        f = 0.50;
        impl_->pcie_frac_now = f;
    } else {
        impl_->pcie_frac_now = opts_.pcie_frac;
    }
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, rec_ids ? (rec_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);

        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        if (impl_->df2_tree_parent) {
            // Tree verify: the ancestor mask and the in-batch key table of this step's rows (the DSA blocks read them).
            k_df2_tree_masks<<<1, 32, 0, g0.stream>>>(impl_->df2_tree_parent, chunk, cur_pos_,
                                                      impl_->dflash2.d_tree_anc, impl_->dflash2.d_tree_inb);
        }
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                const bool can_s8k_wnorm = (chunk <= 6 && R == 3 && H <= 6144 && (H & 127) == 0 && g.d_act_q8 != nullptr);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = nullptr;
                        bool sc_s8k_fwht = false;
                        if (can_s8k_wnorm && Impl::strata_s8k_group_fwht({&bw.moe.gate, &bw.moe.down_proj}, sc_s8k_fwht)) {
                            nc_strata_wide_read_rmsnorm_q8_gpu(
                                g.d_streams, bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm,
                                g.d_shortcut, reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                                sc_s8k_fwht, chunk, H, cfg_.norm_eps, pb, g.stream);
                            sc_q8 = g.d_act_q8;
                        } else {
                            sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                    ? g.d_act_q8 : nullptr;
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        }
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }

                    // STRATA_NC_MIX_CHUNK: mixer, dense FFN and shared expert in sub-chunks (token-major streams,
                    // mixers take pos_start / T); the routed MoE below still sees the whole chunk.
                    const int sub = (impl_->mix_chunk > 0 && chunk > impl_->mix_chunk) ? impl_->mix_chunk : chunk;
                    for (int off = 0; off < chunk; off += sub) {
                    const int tc = std::min(sub, chunk - off);
                    float* st = g.d_streams + (size_t)off * R * H;
                    uint8_t* attn_q8 = nullptr;
                    bool attn_s8k_fwht = false;
                    const bool attn_s8k = can_s8k_wnorm && (tc <= 6) && (
                        spec.mixer == MixerKind::GDP
                            ? Impl::strata_s8k_group_fwht({&bw.gdp.w_fused_in, &bw.gdp.wq, &bw.gdp.wk, &bw.gdp.wv,
                                                           &bw.gdp.wo_gate, &bw.gdp.w_decay, &bw.gdp.w_beta}, attn_s8k_fwht)
                            : Impl::strata_s8k_group_fwht({&bw.dsa.w_fused_in, &bw.dsa.wq, &bw.dsa.wk, &bw.dsa.wv,
                                                           &bw.dsa.idx_wk, &bw.dsa.idx_w_proj}, attn_s8k_fwht));
                    if (attn_s8k) {
                        nc_strata_wide_read_rmsnorm_q8_gpu(
                            st, bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed,
                            reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                            attn_s8k_fwht, tc, H, cfg_.norm_eps, pb, g.stream);
                        attn_q8 = g.d_act_q8;
                    } else {
                        attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(st, bw.attn_conn.d_read_logit,
                                             bw.attn_norm, g.d_normed,
                                             tc, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    }
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, tc, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_ + off, tc, attn_q8);
                    }

                    nc_wide_write(st, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, tc, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = nullptr;
                        if (can_s8k_wnorm && tc <= 6 && bw.dense.w1.qtype == NcQuantType::S8_K) {
                            nc_strata_wide_read_rmsnorm_q8_gpu(
                                st, bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                                bw.dense.w1.fwht128, tc, H, cfg_.norm_eps, pb, g.stream);
                            ffn_q8 = g.d_act_q8;
                        } else {
                            ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                            nc_wide_read_rmsnorm(st, bw.ffn_conn.d_read_logit,
                                                 bw.ffn_norm, g.d_ffn_in,
                                                 tc, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        }
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, tc, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = nullptr;
                        if (tc <= 6 && bw.dense.w2.qtype == NcQuantType::S8_K && g.d_act_q8 != nullptr && (cfg_.hidden_dim & 127) == 0) {
                            nc_strata_clamped_relu2_q8_gpu(
                                g.d_dense_inter, reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                                bw.dense.w2.fwht128, tc, cfg_.hidden_dim, cfg_.clamp_scale, g.stream);
                            dinter_q8 = g.d_act_q8;
                        } else {
                            dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)tc * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        }
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, tc, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(st, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, tc, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = nullptr;
                        if (can_s8k_wnorm && tc <= 6 && bw.moe.shared_w1.qtype == NcQuantType::S8_K) {
                            nc_strata_wide_read_rmsnorm_q8_gpu(
                                st, bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                reinterpret_cast<NcBlockQ8_1_G64*>(g.d_act_q8),
                                bw.moe.shared_w1.fwht128, tc, H, cfg_.norm_eps, pb, g.stream);
                            ffn_q8 = g.d_act_q8;
                        } else {
                            ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                            nc_wide_read_rmsnorm(st, bw.ffn_conn.d_read_logit,
                                                 bw.ffn_norm, g.d_ffn_in,
                                                 tc, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        }
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out + (size_t)off * H, tc, ffn_q8);
                    }
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25) |
                                         ((uint64_t)(impl_->df2_tree_parent ? 1 : 0) << 26);   // tree verify: other kernel arguments
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(bw.moe);
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                }

                if (spec.ffn == FfnKind::MOE) {
                    const bool hprof = Impl::host_prof_on() && chunk == 1;
                    const double r_before = hprof ? Impl::host_prof().router_us : 0.0;
                    const auto hp0 = hprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    if (hprof) Impl::host_prof().dispatch_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hp0).count()
                                                                - (Impl::host_prof().router_us - r_before);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    if (hprof) impl_->host_prof_tick(cfg_.num_moe_layers);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                }

                if (impl_->dflash2.loaded) {
                    const int n_cap = std::min(chunk, impl_->dflash2.max_ingest_chunk);
                    const int tok_start = chunk - n_cap;
                    for (int ti = 0; ti < 5; ++ti) {
                        if (b == impl_->dflash2.target_layers[ti]) {
                            __nv_bfloat16* dst_taps = impl_->dflash2.d_taps_chunk;
                            const float* ro_ptr = g.d_readout_logit;
                            if (g.dev_id != impl_->dflash2.dev_id) {
                                if (!g.d_df2_taps_tmp) {
                                    g.d_df2_taps_tmp = g.dev_alloc<__nv_bfloat16>((size_t)impl_->dflash2.max_ingest_chunk * 5 * H, err);
                                    if (!g.d_df2_taps_tmp) return false;
                                }
                                if (!g.d_df2_readout_tmp) {
                                    g.d_df2_readout_tmp = g.dev_alloc<float>((size_t)R, err);
                                    if (!g.d_df2_readout_tmp) return false;
                                    auto& gl_ref = impl_->gpus[(size_t)(n_gpus - 1)];
                                    NC_CUDA_CHECK(cudaMemcpy(g.d_df2_readout_tmp, gl_ref.d_readout_logit,
                                                             (size_t)R * sizeof(float), cudaMemcpyDefault));
                                }
                                if (!g.ev_df2_tap) {
                                    NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_df2_tap, cudaEventDisableTiming));
                                }
                                dst_taps = g.d_df2_taps_tmp;
                                ro_ptr = g.d_df2_readout_tmp;
                            }
                            k_df2_capture_taps<<<dim3((H + 255) / 256, n_cap), 256, 0, g.stream>>>(
                                g.d_streams, ro_ptr, dst_taps,
                                tok_start, n_cap, ti, H, R, cfg_.is_gguf);
                            if (g.dev_id != impl_->dflash2.dev_id) {
                                const size_t pitch = (size_t)5 * H * sizeof(__nv_bfloat16);
                                NC_CUDA_CHECK(cudaMemcpy2DAsync(
                                    impl_->dflash2.d_taps_chunk + (size_t)ti * H, pitch,
                                    g.d_df2_taps_tmp + (size_t)ti * H, pitch,
                                    (size_t)H * sizeof(__nv_bfloat16), (size_t)n_cap,
                                    cudaMemcpyDefault, g.stream));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_df2_tap, g.stream));
                            }
                            break;
                        }
                    }
                }
                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        const int df2_pos0 = cur_pos_;
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            // A tree verify does not ingest here: its rows are not one path. step_mtp_impl gathers the taps of
            // the accepted path and ingests them after the commit.
            if (impl_->dflash2.loaded && gl.dev_id == impl_->dflash2.dev_id && !impl_->df2_tree_parent) {
            for (int gi = 0; gi < n_gpus - 1; ++gi) {
                auto& rg = impl_->gpus[(size_t)gi];
                if (rg.dev_id != impl_->dflash2.dev_id && rg.ev_df2_tap) {
                    NC_CUDA_CHECK(cudaStreamWaitEvent(gl.stream, rg.ev_df2_tap, 0));
                }
            }
            const int n_cap = std::min(chunk, impl_->dflash2.max_ingest_chunk);
            const int tok_start = chunk - n_cap;
            impl_->dflash2.ingest(n_cap, df2_pos0 + tok_start, gl.stream);
        }
        const bool can_head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded));
        uint8_t* head_q8 = nullptr;
        if (can_head_q8 && gl.output_w.qtype == NcQuantType::S8_K &&
            R == 3 && H <= 6144 && (H & 127) == 0 && gl.d_act_q8 != nullptr) {
            nc_strata_wide_read_rmsnorm_q8_gpu(
                gl.d_streams, gl.d_readout_logit, gl.d_final_norm_w, gl.d_final_h,
                reinterpret_cast<NcBlockQ8_1_G64*>(gl.d_act_q8),
                gl.output_w.fwht128, chunk, H, cfg_.norm_eps, cfg_.is_gguf, gl.stream);
            head_q8 = gl.d_act_q8;
        } else {
            head_q8 = (can_head_q8 && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                                 gl.d_final_norm_w, gl.d_final_h,
                                 chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
        }

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                // With STRATA_NC_MIX_CHUNK the MTP buffers hold mix_chunk tokens: catch up in pieces (causal, same result).
                const int piece = impl_->mix_chunk > 0 ? impl_->mix_chunk : mtp_batch;
                for (int o = 0; o < mtp_batch; o += piece) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1 + o, gl.d_final_h + (size_t)o * H,
                                         std::min(piece, mtp_batch - o), nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(rec_ids ? rec_ids[done - chunk + ci] : -1);
        }

        if (!is_last_chunk && progress_cb && !progress_cb(done, T)) {
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            err = "client disconnected during prefill";
            return false;
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (!impl_->check_peer_wait(err)) return false;
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (!impl_->check_peer_wait(err)) return false;
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (!impl_->check_peer_wait(err)) return false;
            }
        }
    }
    if (!impl_->defer_final_sync && !impl_->check_peer_wait(err)) return false;
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               int max_drafts) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err, max_drafts);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    out_tokens.clear();
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    const int hard_cap = std::min(draft_cap, std::max(0, opts_.max_ctx - cur_pos_ - 1)); // history holds up to 1 + 5 = 6 positions
    depth = std::min(depth, hard_cap);
    const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk));
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && lookup_cap >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    // A rejected draft is rolled back from the recorded GDP history, and that history outlives a reset.
    // Without every layer's buffers there is nothing recorded to roll back to, so no verify may run.
    const bool hist_ok = std::all_of(impl_->gdp_states.begin(), impl_->gdp_states.end(), [](const GdpState& s) {
        return s.q_conv_hist != nullptr && s.k_conv_hist != nullptr &&
               s.v_conv_hist != nullptr && s.ssm_hist != nullptr;
    });
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if (!hist_ok || (((!impl_->mtp.loaded && !impl_->dflash2.loaded) || req_depth <= 0) && !have_lookup)) {
        int nxt = 0;
        if (sp) {
            if (!forward_and_sample(&last_token, 1, sp->temp, sp->top_p, sp->min_p, sp->top_k, (*rng)(), &nxt, err)) {
                return false;
            }
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;
    static const bool df2_prof = std::getenv("STRATA_NC_DF2_PROF") != nullptr;
    static cudaEvent_t df2_ev[8] = {};
    if (df2_prof && !df2_ev[0]) { for (int i = 0; i < 8; ++i) cudaEventCreate(&df2_ev[i]); }
    double pf_draft_wall = 0, pf_hidden = 0, pf_lm = 0, pf_sel = 0;
    double pf_vcall = 0, pf_vgpu = 0, pf_head_gpu = 0, pf_head_wall = 0, pf_rb = 0;
    auto pf_rb0 = std::chrono::steady_clock::now();

    std::vector<int> draft_ids;
    bool used_lookup = false;
    // Tree-DFlash2 (STRATA_NC_DF2_TREE, greedy, one trunk GPU): tree_parent[i] is the parent row of verify row i
    // (row 0 = root, parent -1). Empty for a chain draft.
    std::vector<int32_t> tree_parent;
    const bool df2_tree_mode = impl_->dflash2.loaded && impl_->dflash2.tree && sp == nullptr &&
                               impl_->gpus.size() == 1;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(lookup_cap, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (impl_->dflash2.loaded && req_depth > 0) {
            static const int df2_adapt_env = []() {
                const char* e = std::getenv("STRATA_NC_DF2_ADAPT");
                return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
            }();
            // Explicit env override wins; otherwise --mtp-adaptive drives the DFlash2 adaptive depth too.
            const bool df2_adapt = df2_adapt_env >= 0 ? (df2_adapt_env != 0) : opts_.mtp_adaptive;
            {
                // Single-pass 5-layer DFlash2 block-diffusion draft (block_size=16: [last_token, mask x15])
                const auto df2_t0 = std::chrono::steady_clock::now();
                if (df2_prof) cudaEventRecord(df2_ev[0], gl.stream);
                const int T = impl_->dflash2.block_size;
                int blk_ids[16];
                blk_ids[0] = last_token;
                for (int i = 1; i < T; ++i) blk_ids[i] = impl_->dflash2.mask_token_id;
                std::vector<uint16_t> fallback_emb;
                uint16_t* emb_ptr = impl_->h_emb_stage;
                if (opts_.max_chunk < T) {
                    fallback_emb.resize((size_t)T * H);
                    emb_ptr = fallback_emb.data();
                }
                impl_->stage_token_embeddings(blk_ids, T, H, cfg_.vocab_size, emb_ptr);
                NC_CUDA_CHECK(cudaMemcpyAsync(impl_->dflash2.d_x, emb_ptr, (size_t)T * H * 2,
                                              cudaMemcpyHostToDevice, gl.stream));
                impl_->dflash2.set_pos(saved_pos, gl.stream);
                // The drafter forward has a fixed shape, so with --cuda-graph it is one graph launch instead of
                // about a hundred kernel launches (the position went to device memory just above).
                if (impl_->seg_graphs_on) {
                    if (!impl_->run_segment(gl, 0xDF2ull << 40, [&] { impl_->dflash2.draft_body(gl.stream); }, err)) return false;
                } else {
                    impl_->dflash2.draft_body(gl.stream);
                }
                if (df2_prof) cudaEventRecord(df2_ev[1], gl.stream);

                // Score slots 1..req_depth through target lm_head (exact full vocab or 32k shortlist)
                static const bool use_draft32k_df2 = []() {
                    const char* e = std::getenv("STRATA_NC_DF2_DRAFT32K");
                    return e && std::atoi(e) != 0;
                }();
                const bool use_df2_d32k = use_draft32k_df2 && gl.draft32k_n > 0;
                const bool df2_tree_active = df2_tree_mode && !use_df2_d32k;
                const int tree_cap = std::min(hard_cap, std::max(0, opts_.max_chunk - 1));
                draft_ids.resize((size_t)req_depth);
                float df2_probs[16];
                for (int i = 0; i < 16; ++i) df2_probs[i] = 0.5f;
                bool use_prob = false;
                if (use_df2_d32k) {
                    for (int i = 0; i < req_depth; ++i) {
                        nc_mxfp4_shortlist_argmax_gpu(impl_->dflash2.d_h_out + (size_t)(i + 1) * H,
                                                      gl.d_draft32k_w, gl.d_draft32k_s,
                                                      gl.d_draft32k_ids, gl.d_logits, gl.draft32k_n, H,
                                                      gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
                        if (df2_adapt) {
                            k_df2_row_top_prob<<<1, 1024, 0, gl.stream>>>(gl.d_logits, gl.draft32k_n, impl_->dflash2.d_prob + i);
                        }
                    }
                    use_prob = df2_adapt;
                } else {
                    const int rows = df2_tree_active ? std::min(5, T - 1) : req_depth;   // a tree path uses every slot
                    nc_linear_f32(gl.cublas, impl_->dflash2.d_h_out + H, gl.output_w, gl.d_logits,
                                  rows, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                    if (df2_prof) cudaEventRecord(df2_ev[2], gl.stream);
                    if (df2_tree_active || impl_->dflash2.has_selector) {
                        impl_->dflash2.gemm_bf16(impl_->dflash2.sel_hproj, impl_->dflash2.d_h_out + H,
                                                 impl_->dflash2.d_sel_g, impl_->dflash2.selector_rank, rows, H, gl.stream);
                        k_df2_top32_tail<<<rows, 1024, 0, gl.stream>>>(
                            gl.d_logits, cfg_.vocab_size, impl_->dflash2.d_cand_ids,
                            impl_->dflash2.d_cand_vals, impl_->dflash2.d_tail_ml);
                        if (df2_tree_active) {
                            // Tree-DFlash2: the same candidates and selector scores as the chain, walked as a tree.
                            k_df2_tree_walk<<<1, 256, 0, gl.stream>>>(
                                last_token, rows, cfg_.vocab_size, impl_->dflash2.selector_rank,
                                impl_->dflash2.d_cand_ids, impl_->dflash2.d_cand_vals, impl_->dflash2.d_sel_g,
                                impl_->dflash2.sel_pred, impl_->dflash2.sel_succ,
                                impl_->dflash2.tree_root_branch, impl_->dflash2.tree_deep_branch,
                                std::min(tree_cap, rows), impl_->dflash2.tree_min_prob,
                                impl_->dflash2.d_tree_tok, impl_->dflash2.d_tree_parent, impl_->dflash2.d_tree_cum,
                                impl_->dflash2.d_tree_n);
                        } else {
                            k_df2_bilinear_select<<<1, 1024, 0, gl.stream>>>(
                                last_token, rows, cfg_.vocab_size, impl_->dflash2.selector_rank,
                                impl_->dflash2.d_cand_ids, impl_->dflash2.d_cand_vals, impl_->dflash2.d_tail_ml,
                                impl_->dflash2.d_sel_g, impl_->dflash2.sel_pred, impl_->dflash2.sel_succ,
                                gl.d_argmax_id, impl_->dflash2.d_prob);
                            use_prob = df2_adapt;
                        }
                    } else {
                        for (int i = 0; i < rows; ++i) {
                            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
                        }
                        if (df2_adapt) {
                            k_df2_row_top_prob<<<rows, 1024, 0, gl.stream>>>(gl.d_logits, cfg_.vocab_size, impl_->dflash2.d_prob);
                            use_prob = true;
                        }
                    }
                }
                if (df2_prof) cudaEventRecord(df2_ev[3], gl.stream);
                int32_t h_tree_tok[16] = {}, h_tree_parent[16] = {}, h_tree_n = 0;
                float h_tree_cum[16] = {};
                if (df2_tree_active) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_tree_tok, impl_->dflash2.d_tree_tok, 16 * sizeof(int32_t),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_tree_parent, impl_->dflash2.d_tree_parent, 16 * sizeof(int32_t),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_tree_cum, impl_->dflash2.d_tree_cum, 16 * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(&h_tree_n, impl_->dflash2.d_tree_n, sizeof(int32_t),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                } else {
                    NC_CUDA_CHECK(cudaMemcpyAsync(draft_ids.data(), gl.d_argmax_id, (size_t)req_depth * sizeof(int32_t),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    if (use_prob) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(df2_probs, impl_->dflash2.d_prob, (size_t)req_depth * sizeof(float),
                                                      cudaMemcpyDeviceToHost, gl.stream));
                    }
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                {
                    const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - df2_t0).count();
                    impl_->df2_draft_ms = impl_->df2_draft_ms > 0 ? 0.8 * impl_->df2_draft_ms + 0.2 * dms : dms;
                    if (df2_prof) {
                        pf_draft_wall = dms;
                        float t0 = 0, t1 = 0, t2 = 0;
                        cudaEventElapsedTime(&t0, df2_ev[0], df2_ev[1]);
                        cudaEventElapsedTime(&t1, df2_ev[1], df2_ev[2]);
                        cudaEventElapsedTime(&t2, df2_ev[2], df2_ev[3]);
                        pf_hidden = t0; pf_lm = t1; pf_sel = t2;
                    }
                }
                if (df2_tree_active) {
                    // The first m nodes of the added order are a parent-closed tree. Pick the m whose expected tokens
                    // (1 + the sum of the path probabilities) per ms is the best against a plain step; m = 0 is a
                    // plain step and the next step drafts again.
                    const int n = std::min<int32_t>(std::max<int32_t>(0, h_tree_n), tree_cap);
                    int m = n;
                    if (df2_adapt && impl_->df2_measured()) {
                        double best = 1.0 / (impl_->df2_draft_ms + impl_->df2_vcost_at(1)), reach = 0.0;
                        m = 0;
                        for (int i = 1; i <= n; ++i) {
                            reach += h_tree_cum[i];
                            const double tps = (1.0 + reach) / (impl_->df2_draft_ms + impl_->df2_vcost_at(i + 1));
                            if (tps > best) { best = tps; m = i; }
                        }
                    }
                    draft_ids.clear();
                    tree_parent.assign(1, -1);
                    for (int i = 1; i <= m; ++i) {
                        draft_ids.push_back((int)h_tree_tok[i]);
                        tree_parent.push_back(h_tree_parent[i]);
                    }
                } else if (df2_adapt && use_prob && impl_->df2_measured()) {
                    // The first draft has no measured verify cost yet, so it keeps the full requested depth; the
                    // verify that follows measures it and the next drafts pick their depth from real costs.
                    const int k_eff = impl_->df2_pick_k(df2_probs, req_depth);
                    // k_eff == 0: the drafted tokens would all be thrown away, verify a single token instead
                    // (draft_ids.resize(0) -> plain step). The next step probes again with a fresh draft.
                    draft_ids.resize((size_t)k_eff);
                }
            }
        } else if (!hist_ok || !impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                if (!forward_and_sample(&last_token, 1, sp->temp, sp->top_p, sp->min_p, sp->top_k, (*rng)(), &nxt, err)) {
                    return false;
                }
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        } else {
            // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
            const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
            if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
            draft_ids.reserve((size_t)req_depth);
            int cur_tok = last_token;
            __nv_bfloat16* cur_h = gl.d_saved_last_h;

            static const bool use_draft32k = []() {
                const char* e = std::getenv("STRATA_NC_DRAFT32K");
                return !e || std::atoi(e) != 0;
            }();
            for (int d = 0; d < req_depth; ++d) {
                if (m.pos >= opts_.max_ctx) break;
                impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0, d);
                cur_h = gl.d_final_h;
                if (use_draft32k && gl.draft32k_n > 0) {
                    nc_mxfp4_shortlist_argmax_gpu(gl.d_final_h, gl.d_draft32k_w, gl.d_draft32k_s,
                                                  gl.d_draft32k_ids, gl.d_logits, gl.draft32k_n, H,
                                                  gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                } else {
                    static const int mtp_short_v = []() {
                        const char* e = std::getenv("STRATA_NC_MTP_SHORT_VOCAB");
                        return e ? std::atoi(e) : 0;
                    }();
                    NcLinearWeight mtp_out_w = gl.output_w;
                    int mtp_V = cfg_.vocab_size;
                    if (mtp_short_v >= 1024 && mtp_short_v < cfg_.vocab_size) {
                        mtp_V = std::min(cfg_.vocab_size, (mtp_short_v + 31) & ~31);
                        mtp_out_w.N = mtp_V;
                    }
                    nc_linear_f32(gl.cublas, gl.d_final_h, mtp_out_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                    nc_argmax_f32(gl.d_logits, mtp_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                }
                int pred = 0;
                cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (!impl_->check_peer_wait(err)) return false;
                draft_ids.push_back(pred);
                cur_tok = pred;
            }
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();
    if (!tree_parent.empty()) {
        // Tree verify: publish the parent row of every verify row for this one forward pass.
        NC_CUDA_CHECK(cudaMemcpyAsync(impl_->dflash2.d_tree_parent, tree_parent.data(),
                                      (size_t)Vlen * sizeof(int32_t), cudaMemcpyHostToDevice, gl.stream));
        impl_->df2_tree_parent = impl_->dflash2.d_tree_parent;
    }

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    const auto df2_v0 = impl_->dflash2.loaded ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    if (df2_prof) cudaEventRecord(df2_ev[4], gl.stream);
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    const auto pf_v1 = std::chrono::steady_clock::now();
    if (df2_prof) cudaEventRecord(df2_ev[5], gl.stream);
    impl_->df2_tree_parent = nullptr;
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const auto pf_h1 = std::chrono::steady_clock::now();
    const bool v_s8k_head = (Vlen <= 6 && Vlen <= opts_.max_chunk && gl.output_w.qtype == NcQuantType::S8_K &&
                             cfg_.num_residuals == 3 && H <= 6144 && (H & 127) == 0 && gl.d_act_q8 != nullptr);
    const uint8_t* v_head_q8 = ((Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) || v_s8k_head)
                               ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    // Verify rows of the committed path (path_rows[i] = the row that consumed committed token i). A chain is
    // 0, 1, 2...; the rollback and the hidden state of the next step use the row of the last committed token.
    std::vector<int> path_rows{0};
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        if (df2_prof) cudaEventRecord(df2_ev[6], gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if (impl_->dflash2.loaded && Vlen <= 7) {
            const double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - df2_v0).count();
            double& c = impl_->df2_vcost[Vlen];
            c = c > 0 ? 0.8 * c + 0.2 * vms : vms;
        }
        if (df2_prof) {
            pf_vcall = std::chrono::duration<double, std::milli>(pf_v1 - df2_v0).count();
            pf_head_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_h1).count();
            float vg = 0, hg = 0;
            cudaEventElapsedTime(&vg, df2_ev[4], df2_ev[5]);
            cudaEventElapsedTime(&hg, df2_ev[5], df2_ev[6]);
            pf_vgpu = vg; pf_head_gpu = hg;
            pf_rb0 = std::chrono::steady_clock::now();
        }
        if (!impl_->check_peer_wait(err)) return false;

        if (tree_parent.empty()) {
            for (int d = 0; d < (int)draft_ids.size(); ++d) {
                if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                    out_tokens.push_back(draft_ids[(size_t)d]);
                    accepted++;
                    path_rows.push_back(d + 1);
                } else {
                    out_tokens.push_back(target_ids[(size_t)d]);
                    break;
                }
            }
            if (accepted == (int)draft_ids.size()) {
                out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
            }
        } else {
            // Tree: from the root, follow the child whose token is the target's prediction at the current row.
            int row = 0;
            while (accepted < (int)draft_ids.size()) {
                const int pred = target_ids[(size_t)row];
                int next = -1;
                for (int r = 1; r <= (int)draft_ids.size(); ++r) {
                    if (tree_parent[(size_t)r] == row && draft_ids[(size_t)r - 1] == pred) { next = r; break; }
                }
                if (next < 0) break;
                out_tokens.push_back(pred);
                ++accepted;
                path_rows.push_back(next);
                row = next;
            }
            out_tokens.push_back(target_ids[(size_t)row]);   // the correction, or the bonus token
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Filter each verify row on GPU
        // (nc_filter_logits_f32) and copy only the surviving candidates into pinned host buffers (~256 B in one sync
        // for >95% of tokens instead of 1 MiB pageable D2H + 262k CPU scan/sort); fall back to pinned full logits
        // only on overflow (cnt > MAX_CAND) or empty GPU filter.
        const int V = cfg_.vocab_size;
        constexpr int MAX_CAND = 1024;
        constexpr int INLINE_CAND = 64;
        std::string copy_err;
        std::vector<std::pair<float, int>> cands;
        cands.reserve(256);
        auto target_dist = [&](int i, NcSamplingDist& dist) -> bool {
            const float* row_d = gl.d_logits + (size_t)i * V;
            nc_filter_logits_f32(row_d, V, sp->temp, sp->min_p, gl.d_argmax_val,
                                 gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream, sp->top_k);
            cudaError_t ce = cudaMemcpyAsync(gl.h_cand_cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(gl.h_cand_val, gl.d_cand_val, (size_t)INLINE_CAND * sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(gl.h_cand_id, gl.d_cand_id, (size_t)INLINE_CAND * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }

            const int32_t cnt = *gl.h_cand_cnt;
            if (cnt > 0 && cnt <= MAX_CAND) {
                if (cnt > INLINE_CAND) {
                    const int rem = cnt - INLINE_CAND;
                    ce = cudaMemcpyAsync(gl.h_cand_val + INLINE_CAND, gl.d_cand_val + INLINE_CAND,
                                         (size_t)rem * sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
                    if (ce == cudaSuccess) ce = cudaMemcpyAsync(gl.h_cand_id + INLINE_CAND, gl.d_cand_id + INLINE_CAND,
                                                                (size_t)rem * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
                    if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }
                }
                cands.clear();
                for (int k = 0; k < cnt; ++k) cands.push_back({gl.h_cand_val[k], gl.h_cand_id[k]});
                nc_sampling_dist_from_cands(cands, *sp, dist);
                return true;
            }
            ce = cudaMemcpyAsync(gl.h_spec_logits, row_d, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }
            nc_sampling_dist(gl.h_spec_logits, V, *sp, dist);
            return true;
        };
        accepted = nc_spec_verify_drafts_dist(draft_ids, target_dist, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
        // The verified drafts are a chain: row i consumed committed token i, so path_rows[i] = i exactly as
        // the greedy branch above records. Without this the rollback row and the saved hidden state below
        // read path_rows[accepted] past the end of the {0} seed (wild device pointer -> libcuda SIGSEGV).
        for (int i = 1; i <= accepted; ++i) path_rows.push_back(i);
        if (!impl_->check_peer_wait(err)) return false;
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    bool ran_post_verify_mtp = false;
    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, path_rows[(size_t)accepted], g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        if ((int)active_tokens_.size() >= cur_pos_) {
            active_tokens_.resize((size_t)cur_pos_);
            if (!tree_parent.empty()) {
                for (int i = 0; i <= accepted; ++i) {
                    active_tokens_[(size_t)saved_pos + (size_t)i] = verify_in[(size_t)path_rows[(size_t)i]];
                }
            }
        }
        if (impl_->dflash2.loaded) impl_->dflash2.kv_len = cur_pos_;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                    ran_post_verify_mtp = true;
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                    ran_post_verify_mtp = true;
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        if (gl.d_saved_last_h) cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)path_rows[(size_t)accepted] * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                ran_post_verify_mtp = true;
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                ran_post_verify_mtp = true;
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    gl.d_mtp_x, false, 0, stats_);
                ran_post_verify_mtp = true;
            }
        }
    }
    if (!tree_parent.empty()) {
        // The verify rows of a tree are not one path: bring the DSA K/V, the indexer-K rows and the drafter taps
        // of the committed path to what they are after the commit (row path_rows[i] -> position saved_pos + i).
        const int n_rows = accepted + 1;
        if ((int)active_tokens_.size() >= saved_pos + n_rows) {
            for (int i = 0; i < n_rows; ++i) {
                active_tokens_[(size_t)saved_pos + (size_t)i] = verify_in[(size_t)path_rows[(size_t)i]];
            }
        }
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(impl_->dflash2.d_tree_path, path_rows.data(), (size_t)n_rows * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, gl.stream));
        for (auto& c : impl_->dsa_caches) {
            const int blocks = cfg_.head_dim >> 5;
            const int row_bytes = c.kv_type == NcKvType::BF16 ? cfg_.head_dim * 2
                               : c.kv_type == NcKvType::Q8_0 ? blocks * 34
                               : c.kv_type == NcKvType::Q5_0 ? blocks * 22 : blocks * 18;
            k_df2_kv_path_compact<<<n_rows, 256, 0, gl.stream>>>(
                static_cast<uint8_t*>(c.k_cache), static_cast<uint8_t*>(c.v_cache),
                reinterpret_cast<uint8_t*>(c.idx_k_cache), impl_->dflash2.d_tree_path, saved_pos, row_bytes,
                cfg_.dsa_head_dim * 2);
        }
        const int tap_row = 5 * H;
        k_df2_gather_rows<<<(int)(((size_t)n_rows * tap_row + 255) / 256), 256, 0, gl.stream>>>(
            impl_->dflash2.d_taps_chunk, impl_->dflash2.d_tree_path, impl_->dflash2.d_taps_gather, n_rows, tap_row);
        impl_->dflash2.ingest(n_rows, saved_pos, gl.stream, impl_->dflash2.d_taps_gather);
        if (gl.d_saved_last_h) cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)path_rows[(size_t)accepted] * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    if (ran_post_verify_mtp && impl_->peer.active()) {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if (!impl_->check_peer_wait(err)) return false;
    }
    if (df2_prof) {
        pf_rb = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_rb0).count();
        std::fprintf(stderr, "[nc] DF2PROF V=%d acc=%d draft_wall=%.2f hidden=%.2f lm=%.2f sel=%.2f vcall=%.2f vgpu=%.2f head_gpu=%.2f head_wall=%.2f rb=%.2f\n",
                     Vlen, accepted, pf_draft_wall, pf_hidden, pf_lm, pf_sel, pf_vcall, pf_vgpu, pf_head_gpu, pf_head_wall, pf_rb);
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::last_image_shrunk() const {
    return impl_ && impl_->mmproj.last_encode_shrunk();
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
