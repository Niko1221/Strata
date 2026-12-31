// gpu: catalog-private declarations - GpuForward::Impl, common includes and defines
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>

#include "prof.hpp"
#include "env.hpp"
#include "strata/core/feature_ledger.hpp"
#include "gpu/gpu.hpp"
#include "tensor/tensor.hpp"
#include "strata/core/live_cache.hpp"
#include "live_policy.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron {

// ---------------------------------------------------------------- Impl
struct GpuForward::Impl {
    struct Mat {
        const void* w = nullptr;
        int type = 0;
        int n_in = 0;
        int n_out = 0;
    };
    struct Layer {
        Mat ssm_in, ssm_out;
        Mat aq, ak, av, ao;
        Mat up_shexp, down_shexp;
        int mamba_slot = -1;
        int attn_slot = -1;
        // mamba-2 parameters and state in VRAM
        float *cw = nullptr, *cb = nullptr, *dt_b = nullptr, *A = nullptr, *D = nullptr, *nw = nullptr;
        float *conv_st = nullptr, *ssm_st = nullptr;
        // device-resident layer path: attn_norm (all layers), MoE gate + selection bias (MoE layers), F32 in VRAM
        float *norm = nullptr, *gate = nullptr, *gbias = nullptr;
        bool expert_pinned = false;   // the layer's expert tensors are registered host memory (direct H2D DMA)
        // nextn (MTP) block only (layers[n_trunk]): post-attention norm before its MoE half, the joint
        // projection of [enorm(emb), hnorm(hidden)], the two input norms and the shared-head norm
        float* post_norm = nullptr;
        Mat nextn_eh_proj;
        float *nextn_enorm = nullptr, *nextn_hnorm = nullptr, *nextn_shared_norm = nullptr;
    };

    const Geometry* g = nullptr;
    const Weights* w = nullptr;
    const GgufFile* f = nullptr;
    int64_t max_ctx = 0;
    int64_t pos = 0;
    int64_t n_seqs = 1;              // sequence slots (STRATA_NEMOTRON_SEQS): state pools are sized x n_seqs
    int cur_seq = 0;                 // slot whose mamba state pointers / KV rows are addressed now
    std::vector<int64_t> seq_pos;    // per-slot position (step_batch / prefill_seq)
    std::vector<float> batch_logits; // step_batch: n rows of vocab logits
    cudaStream_t st = nullptr;

    std::vector<Layer> layers;
    Mat head;                 // lm_head in VRAM (Q8_0)
    Matrix embed_cpu;         // token_embd (host dequant_row)

    // device scratch
    float* d_x = nullptr;     // n_embd (max n_in)
    void* d_xq = nullptr;     // q8_1 blocks for n_embd / d_inner
    void* d_xq2 = nullptr;    // q8_1 blocks for expert ff / shared_ff / d_inner
    float* d_y = nullptr;     // max n_out (n_vocab)
    float* d_ff = nullptr;    // expert ff / shared_ff scratch
    float* d_q = nullptr;     // n_head * klen
    float* d_k = nullptr;     // kv_dim
    float* d_v = nullptr;     // kv_dim
    float* d_attn = nullptr;  // n_head * vlen
    float* d_scores = nullptr; // n_head * max_ctx
    float *d_dec_acc = nullptr, *d_dec_m = nullptr, *d_dec_l = nullptr;  // decode attention partials (split-KV)
    float* d_moe_out = nullptr; // 8 * n_embd (one row per active expert + shared)
    float *d_proj = nullptr, *d_xbc = nullptr, *d_yraw = nullptr, *d_ynorm = nullptr;
    float *d_xn = nullptr, *d_outnorm = nullptr, *d_router = nullptr;
    // nextn (MTP) draft scratch: the embedding row, the normalized inputs, their 2*e join, the state after
    // eh_proj / after attention, the one-token fp16 KV rows of its self-attention and its q8_1 quant buffers
    bool has_nextn = false;
    float *d_n_e = nullptr, *d_n_e2 = nullptr, *d_n_h = nullptr, *d_n_join = nullptr;
    float *d_n_s = nullptr, *d_n_cur = nullptr, *d_n_v = nullptr, *d_n_ao = nullptr;
    __half* d_n_kc = nullptr;      // nextn self-attention: one token's K row
    __half* d_n_vc = nullptr;      // nextn self-attention: one token's V row
    void* d_n_q8 = nullptr;        // q8_1 quant buffer, sized for the 2*e join (the largest nextn input)
    void* d_n_q8b = nullptr;       // second q8_1 buffer (for the e-wide and kv-wide inputs)
    // the trunk hidden state of the last step()/step_many()/prefill() row: read by nextn_draft
    const float* d_hidden_last = nullptr;
    int* d_idx = nullptr;
    float* d_w = nullptr;
    std::vector<int> idx_host;
    // STRATA_NEMO_LANE_TRUNC: the router weights of the row on the host (the CPU lane mass gate reads them); the
    // dynamic-k packet already carries them, so only the fixed-k path needs this copy.
    std::vector<float> w_host;
    // STRATA_NEMO_DYNK: the decode routing packet [k_eff | n_expert_used expert ids | n_expert_used weights],
    // read back with a single D2H; allocated only when the switch is on, so the reference path keeps its memory.
    int* d_route = nullptr;
    std::vector<int> route_host;

    // batched prefill buffers (up to kMaxBatch tokens)
    static constexpr int kMaxBatch = 32768;
    int batch_cap = kMaxBatch;
    float *d_xb = nullptr, *d_xnb = nullptr, *d_xqb = nullptr, *d_xq2b = nullptr;
    // MoE grouping buffers: per (token, expert) pair rows of the gathered q8_1 columns and of the expert outputs
    uint8_t* d_gxq = nullptr;     // n_pairs x (e/32*36)  q8_1 columns
    uint8_t* d_gxq2 = nullptr;    // n_pairs x (ff/32*36) q8_1 columns
    float* d_gff = nullptr;       // n_pairs x ff
    float* d_ge = nullptr;        // n_pairs x e
    int* d_list_tok = nullptr;
    int* d_old_pos = nullptr;
    int* d_inv_pair = nullptr;     // n_pairs: the original (token, top-k) pair index of every grouped row
    int* d_route3 = nullptr;       // STAGE-V2: one packed buffer [list_tok | old_pos | inv_pair]; the three above are views into it
    float *d_projb = nullptr, *d_ynormb = nullptr, *d_yb = nullptr, *d_xbcm = nullptr;
    float *d_qb = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_attnb = nullptr;
    float *d_routerb = nullptr, *d_wb = nullptr;
    int* d_idxb = nullptr;
    float *d_ffb = nullptr, *d_moesb = nullptr;
    // verify window scratch: the grouped expert outputs before the scatter back to the (token, top-k) pair order,
    // the n rows of window logits, and the expert run offsets of one window
    float* d_vgout = nullptr;
    float* d_vy = nullptr;
    std::vector<int> v_off;

    std::vector<int> idx_host_b;
    std::vector<int> list_tok, old_pos, inv_pair;
    // Pinned routing read-back: with pageable vectors the D2H of the expert ids and the H2D of the grouping block
    // the host, so the GPU has nothing queued while the counting sort runs. The side stream lets the host wait for
    // the routing alone, not for the compute stream behind it.
    int *idx_pin = nullptr, *list_pin = nullptr, *old_pin = nullptr, *inv_pin = nullptr;
    int* route_pack_pin = nullptr;   // STAGE-V2: one pinned buffer holding all three grouping arrays for a single H2D
    size_t pin_pairs = 0;
    cudaStream_t st_route = nullptr;
    cudaEvent_t route_ev = nullptr, route_d2h = nullptr;

    void route_pins(int64_t pairs) {
        if (pairs <= 0 || (size_t)pairs <= pin_pairs) return;
        const size_t want = (size_t)pairs + (size_t)pairs / 4 + 4096;
        if (!st_route) cu(cudaStreamCreateWithFlags(&st_route, cudaStreamNonBlocking), "st_route");
        if (!route_ev) cu(cudaEventCreateWithFlags(&route_ev, cudaEventDisableTiming), "route_ev");
        if (!route_d2h) cu(cudaEventCreateWithFlags(&route_d2h, cudaEventDisableTiming), "route_d2h");
        int *ip = nullptr, *lp = nullptr, *op = nullptr, *vp = nullptr;
        int* pk = nullptr;
        cu(cudaMallocHost((void**)&ip, want * sizeof(int)), "idx_pin");
        cu(cudaMallocHost((void**)&lp, want * sizeof(int)), "list_pin");
        cu(cudaMallocHost((void**)&op, want * sizeof(int)), "old_pin");
        cu(cudaMallocHost((void**)&vp, want * sizeof(int)), "inv_pin");
        if (stage_v2_on()) cu(cudaMallocHost((void**)&pk, want * 3 * sizeof(int)), "route_pack_pin");
        if (idx_pin) cudaFreeHost(idx_pin);
        if (list_pin) cudaFreeHost(list_pin);
        if (old_pin) cudaFreeHost(old_pin);
        if (inv_pin) cudaFreeHost(inv_pin);
        if (route_pack_pin) cudaFreeHost(route_pack_pin);
        idx_pin = ip; list_pin = lp; old_pin = op; inv_pin = vp; route_pack_pin = pk; pin_pairs = want;
    }
    bool route_ready() const { return route_async_on() && idx_pin != nullptr && st_route != nullptr; }

    std::vector<int> moe_il;             // the MoE layers, in order

    // pinned-RAM expert cache (second tier): whole expert blobs keyed by (layer, expert), LRU.  A missed
    // expert is staged into it by the copy workers; a repeated miss is uploaded straight from it (one H2D DMA,
    // no host memcpy).  kStage stays the bound on how far the copy workers may run ahead of the compute.
    static constexpr int kStage = 64;
    strata::core::live::Round round;    // spreads the copy opportunities over the layers (S2 step 2; drives from step 3)
    uint8_t* h_cache = nullptr;
    int64_t hc_n = 0;
    std::vector<int> hc_key;            // (layer*n_expert+expert) per buffer, -1 when free
    std::vector<uint64_t> hc_stamp;     // LRU stamp
    std::vector<uint8_t> hc_used;       // the buffer had an upload recorded (hc_ev carries a record)
    std::vector<uint8_t> hc_busy;       // handed out by hc_acquire until its upload is issued: not a victim, not waitable
    std::unordered_map<int, int> hc_map;
    uint64_t hc_tick = 0;
    std::vector<cudaEvent_t> hc_ev;     // per buffer: the H2D out of it finished, the buffer may be overwritten
    std::vector<int> hc_pending;        // buffers with an upload in flight (hc_used == 1 until the event completes)
    uint64_t hc_hits = 0, hc_misses = 0;   // pinned-cache hit/miss counters (MOE_PROF and diagnostics)
    int hc_acquire(int key, bool* hit);
    cudaStream_t st_copy = nullptr;      // the uploads run here, the compute waits for them
    static constexpr int kCopyWorkers = 4;  // up and down are each split across half the workers
    std::thread copy_workers[kCopyWorkers];
    std::mutex copy_mu;
    std::condition_variable copy_cv;
    // one job stages one expert: worker w copies segment w, and every worker walks the jobs in publication order,
    // so the copies of the next experts are already running while the GPU still chews on the current one
    struct StageJob { uint8_t* dst[kCopyWorkers]; const uint8_t* src[kCopyWorkers]; size_t sz[kCopyWorkers]; int ring; bool direct; };
    static constexpr int kStageJobs = 128;   // bounded by the staging ring depth, this only wraps the queue
    StageJob stage_jobs[kStageJobs];
    uint8_t job_armed[kStageJobs] = {};   // STAGE-V2: slot_arm already enqueued this job ring slot's H2D
    int64_t job_pub = 0;                     // next job id handed to the workers
    int64_t job_cur[kCopyWorkers] = {};      // per worker: first job id whose segment is not copied yet
    bool copy_stop = false;
    double slot_host_ms = 0.0;           // host time spent inside expert_slot (profile)
    double stage_wait_ms = 0.0;          // host wait for a pinned ring buffer to become reusable (profile)
    double copy_wait_ms = 0.0;           // host wait for the four staging memcpy workers (profile)
    double dma_enq_ms = 0.0;             // H2D cudaMemcpyAsync + event records on the copy stream (profile)
    double stream_wait_ms = 0.0;         // cudaStreamWaitEvent enqueues for the slot (profile)
    long long staged_bytes = 0;          // expert-slot H2D bytes since the last report (profile)
    EvProf moe_ev, mamba_ev;             // sync-free phase samples (touched only when profiling is on)
    std::vector<cudaEvent_t> slot_ev;    // per slot: the upload of that expert finished
    cudaEvent_t slots_free_ev = nullptr; // the compute of the previous layer finished, the slots may be rewritten

    // optional per-layer profile (STRATA_NEMOTRON_PROFILE=1): CUDA events around each trunk layer
    bool prof = false;
    int prof_left = 0;
    std::vector<cudaEvent_t> prof_ev;
    float* d_conv_st = nullptr;  // n_mamba * conv_state_per
    float* d_ssm_st = nullptr;   // n_mamba * ssm_state_per
    int64_t conv_state_per = 0, ssm_state_per = 0;

    __half* d_kc = nullptr;   // n_attn * max_ctx * kv_dim
    __half* d_vc = nullptr;
    // STRATA_NEMO_KV_MIX (the qwen4 STRATA_Q4_KV_MIX grammar: "fp8", "fp8@0-4,fp16@5"): the fp8 attention slots
    // live in d_kc8/d_vc8 (E4M3, one byte per value) with a per (position, kv head) fp16 scale = fp16(amax/448);
    // the fp16 slots stay in d_kc/d_vc.  kv8_ord / kv16_ord map an attn_slot to its own pool index.
    std::vector<uint8_t> kv8_slot;
    std::vector<int> kv8_ord;
    std::vector<int> kv16_ord;
    int kv8_n = 0;
    int kv16_n = 0;
    uint8_t* d_kc8 = nullptr;
    uint8_t* d_vc8 = nullptr;
    __half* d_ksc = nullptr;
    __half* d_vsc = nullptr;
    __half* d_qh = nullptr;   // n_batch * n_head * head_dim, the half activations for the TC attention
    __half* d_kpack = nullptr;  // kv head * max_ctx * head_dim: the visible prefix packed for that kernel
    __half* d_vpack = nullptr;
    // W9 SPARSE-NEMO (STRATA_NEMO_SPARSE): pooled K [nemosparse::kSparseMaxNb][2][HD] and the per-row-block
    // block list [ceil(batch_cap/Qs)][2][topk + kSparseWin]; both freed with d_kpack by a decode-sized batch_set
    __half* d_kpool = nullptr;
    int* d_blist = nullptr;
    int64_t kv_dim = 0;
    int64_t kv_stride = 0;    // max_ctx * kv_dim

    uint8_t* d_slots = nullptr;
    int64_t slot_bytes = 0;
    int64_t n_slots = 0;
    int64_t n_loaded = 0;
    std::vector<int> slot_key;
    std::vector<uint64_t> slot_stamp;
    std::unordered_map<int, int> slot_map;
    uint64_t tick = 0;
    // global request count per (layer, expert), n_layers * n_expert entries: the LFU rank of both the VRAM
    // slots and the pinned cache.  A slot eviction takes the resident expert with the lowest count (ties
    // broken by the LRU stamp), so the VRAM pool converges to the hottest set seen so far.  slot_epochs marks
    // the slots reserved or hit in the current layer: those are in use by the queued kernels and are never
    // evicted (a pure LFU would drop a just-used slot whose count is still below the pool's average).
    std::vector<uint32_t> heat;
    // the heat as it stood after init (profile included): with the CPU lane on, reset() restores it so every
    // request starts from the same slot layout, because the lane makes hit and miss arithmetic differ
    std::vector<uint32_t> heat_init;
    uint64_t slot_epoch = 0;
    std::vector<uint64_t> slot_epochs;
    // live-cache policy (S2 step 3, plan async-live-cache-1220 A.3): the global-key adapter ranks the evict over
    // nemotron's native slot_key/slot_map; STRATA_NEMO_LIVE=1 (default 0) switches slot_reserve from the min LRU
    // tick to GlobalPolicy::victim. Async promotion (Policy::submit/poll) is V2 (step 5) - nemotron has no ring yet.
    strata::nemotron::GlobalPolicy gpolicy;
    bool live_on = false;           // STRATA_NEMO_LIVE != 0 (plan step 3 opt-in gate)
    double vfrac = 0.98;        // vram_fraction of init: the slot budget of batch_set follows it
    int64_t mamba_slots = 0;    // mamba layers (the rows of d_conv_st / d_ssm_st)

    // prefix cache: the mamba state after snap_pos tokens plus those tokens (save_prefix_snapshot)
    int64_t snap_pos = -1;
    std::vector<int32_t> snap_tokens;
    std::vector<float> snap_conv, snap_ssm;

    // NEMO-REUSE (STRATA_NEMO_REUSE_V2): device-resident chat snapshots - a ring of kReuseSlots slots, each a D2D
    // copy of the live conv/ssm state at the request's user-turn boundary plus that boundary's id row (the render
    // up to the last user turn), its position and the engine step counter it was saved at. seq bumps on every state
    // change (step, step_many, prefill band, reset, D2D restore): a slot is fresh only when slot.seq == seq.
    static constexpr int kReuseSlots = 2;
    struct ReuseSlot {
        float* d_conv = nullptr;            // mamba_slots * conv_state_per
        float* d_ssm = nullptr;             // mamba_slots * ssm_state_per
        std::vector<int32_t> row;           // the boundary: ids[0..pos) of the saved request
        int64_t pos = 0;                    // the state stands at row.size()
        int64_t seq = -1;
        bool valid = false;
    };
    std::vector<ReuseSlot> reuse_slots;
    int64_t seq = 0;
    int64_t reuse_next = 0;    // ring cursor: the slot save_chat_slot writes next

    // NEMO-MTP (STRATA_NEMO_MTP): a one-step rollback snapshot of the mamba conv/ssm state (device scratch) and the
    // per-row logits of a verify batch (step_many_verify); the KV rows below pos are never touched.
    float* d_verify_conv = nullptr;
    float* d_verify_ssm = nullptr;
    int64_t verify_pos = 0;
    bool verify_on = false;
    std::vector<float> verify_logits;


    size_t dense_bytes = 0;
    size_t kv_bytes = 0;
    size_t slots_bytes = 0;
    size_t slices_free_b = 0, slices_total_b = 0;

    // host state / scratch
    std::vector<float> x_, xn_, proj_, xbc_, y_, hff_, tmp_, out_, router_, probs_;
    std::vector<int> top_idx_;
    uint64_t hits = 0, misses = 0;
    int pinned_moe_layers = 0;
    bool pin_mmap = false;   // cudaHostRegister on the mmap-ed expert weights fails (OOM) and leaves the pages half-pinned

    // helpers ------------------------------------------------------------
    void upload(void** dst, const void* src, size_t bytes) {
        if (bytes == 0) return;
        cu(cudaMalloc(dst, bytes), "cudaMalloc");
        // The source is a page of the mmap-ed GGUF.  A pageable DMA straight from that mapping makes the
        // driver pin the file pages, which fails on this host and leaves them half-pinned, so later reads
        // of the file corrupt the heap.  Copy through a pinned staging buffer instead.
        void* pinned = nullptr;
        cu(cudaHostAlloc(&pinned, bytes, cudaHostAllocDefault), "pinned upload");
        std::memcpy(pinned, src, bytes);
        cu(cudaMemcpy(*dst, pinned, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        cu(cudaFreeHost(pinned), "pinned upload free");
        dense_bytes += bytes;
    }
    Mat upload_mat(const TensorInfo& t) {
        Mat m;
        m.type = (int)t.type;
        m.n_in = (int)t.shape[0];
        m.n_out = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) m.n_out *= (int)t.shape[i];
        const size_t bytes = t.type == 0 ? (size_t)t.elements() * sizeof(float)
                                         : (size_t)strata::quant::row_bytes(m.type, m.n_in) * (size_t)m.n_out;
        void* p = nullptr;
        upload(&p, f->tensor_data(t), bytes);
        m.w = p;
        return m;
    }
    float* upload_f32(const TensorInfo& t) {
        if (t.type != 0) throw std::runtime_error("nemotron gpu: expected an F32 tensor, got " + t.name);
        void* p = nullptr;
        upload(&p, f->tensor_data(t), (size_t)t.elements() * sizeof(float));
        return reinterpret_cast<float*>(p);
    }
    // F32 or BF16 tensor widened to F32 on the host: the nextn block's router gate is BF16 in some packs
    // (the trunk MoE layers carry it as F32)
    float* upload_f32_any(const TensorInfo& t) {
        if (t.type == 0) return upload_f32(t);
        if (t.type != 30) throw std::runtime_error("nemotron gpu: expected an F32 or BF16 tensor, got " + t.name);
        const size_t n = (size_t)t.elements();
        const uint16_t* src = reinterpret_cast<const uint16_t*>(f->tensor_data(t));
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t)src[i] << 16;   // bf16 is the top half of f32
            std::memcpy(&tmp[i], &u, sizeof(float));
        }
        float* p = nullptr;
        cu(cudaMalloc((void**)&p, n * sizeof(float)), "upload f32any");
        cu(cudaMemcpy(p, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice), "upload f32any");
        dense_bytes += n * sizeof(float);
        return p;
    }
    // register the tensor's mmap pages for direct H2D DMA (page-aligned span); false if the driver refuses
    bool try_pin(const TensorInfo& t) {
        if (!pin_mmap) return false;
        const uint8_t* p = f->tensor_data(t);
        const size_t rb = strata::quant::row_bytes((int)t.type, (int64_t)t.shape[0]);
        const size_t bytes = rb * (size_t)(t.elements() / t.shape[0]);
        const uintptr_t a = (uintptr_t)p;
        const uintptr_t p0 = a & ~(uintptr_t)4095;
        const size_t add = (size_t)(a - p0);
        const cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(p0), add + bytes, cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
    void rmsnorm(const float* x, const float* wgt, float* outv, float eps) const {
        const int64_t n = (int64_t)g->n_embd;
        double ss = 0.0;
        for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        const float sc = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t i = 0; i < n; ++i) outv[i] = x[i] * sc * wgt[i];
    }
    void quant_from_host(const void* xh, int n) {
        cu(cudaMemcpyAsync(d_x, xh, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, st), "x h2d");
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n, 1, st);
    }
    void mmvq_q1(const Mat& m, float* ydev) const {
        strata::kernels::native_mmvq(m.type, m.w, d_xq, ydev, m.n_in, m.n_out, 1, st);
    }
    // n columns in passes of up to 8 (the native_mmvq / native_quantize_q8_1 validated column limit)
    void quantize_cols(const float* X, void* XQ, int n_in, int n) const {
        const size_t colq = (size_t)(n_in / 32) * 36;
        for (int j = 0; j < n; j += 8) {
            const int nj = std::min(8, n - j);
            strata::kernels::native_quantize_q8_1(X + (size_t)j * n_in, reinterpret_cast<uint8_t*>(XQ) + (size_t)j * colq,
                                                  n_in, nj, st);
        }
    }
    // one INT8 TC GEMM for the whole batch (T rows of q8_1), falling back to the per-column path
    void tc_prefill_cols(const Mat& m, const void* XQ, float* Y, int n) const {
        if (n >= 3) {
            const auto stt = strata::kernels::dense_i8_tc_prefill_from_q8(
                XQ, m.type, m.w, Y, n, m.n_out, m.n_in, m.n_out, 0.0f, st);
            if (stt == strata::kernels::DenseI8PrefillStatus::Submitted) return;
        }
        mmvq_cols(m, XQ, Y, n);
    }
    void mmvq_cols(const Mat& m, const void* XQ, float* Y, int n) const {
        const size_t colq = (size_t)(m.n_in / 32) * 36;
        int j = 0;
        while (j < n) {
            const int tcT = std::min(16, n - j);
            if (tcT >= 3 &&
                strata::kernels::dense_i8_tc_mmvq(m.type, m.w, reinterpret_cast<const uint8_t*>(XQ) + (size_t)j * colq,
                                                  Y + (size_t)j * (size_t)m.n_out, m.n_in, m.n_out, tcT, st)) {
                j += tcT;
                continue;
            }
            const int nj = std::min(8, n - j);
            strata::kernels::native_mmvq(m.type, m.w, reinterpret_cast<const uint8_t*>(XQ) + (size_t)j * colq,
                                         Y + (size_t)j * (size_t)m.n_out, m.n_in, m.n_out, nj, st);
            j += nj;
        }
    }
        void d2h(float* dst, const float* src, int n) const {
        cu(cudaMemcpyAsync(dst, src, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
    }
    void sync() const { cu(cudaStreamSynchronize(st), "sync"); }

    int expert_slot(uint64_t il, int ex);
    // the upload of one expert split in three so several of them can be in flight: pick the slot and take it out
    // of the LRU, hand the pinned staging to the workers, then wait for the copies and put the H2D on the stream
    int slot_reserve(uint64_t il, int ex, bool* fresh);
    int64_t slot_publish(uint64_t il, int ex, int s);
    void slot_finish(int s, int64_t job);
    // STAGE-V2: arm enqueues the upload without blocking when the workers already passed the job; commit puts the
    // stream-side wait (or falls back to the blocking slot_finish)
    bool slot_arm(int s, int64_t job);
    void slot_commit(int s, int64_t job);
    void mamba(uint64_t il);
    void attn(uint64_t il);
    void moe(uint64_t il);
    void mamba_row(uint64_t il, const uint8_t* xq, float* xrow);
    void attn_row(uint64_t il, const uint8_t* xq, float* xrow);
    void moe_row(uint64_t il, const float* xn, const uint8_t* xq, float* xrow);
    void set_seq(int s);
    void decode_rows(const int32_t* tokens, const int* slots, int n);
    // the bitwise-exact verify window of the drafter (gpu/verify_rows.cu): rows [pos, pos+n) of one sequence
    void verify_rows(const int32_t* tokens, int n);
    void verify_moe(uint64_t il, int n);

    int32_t nextn_draft(int32_t token, float* logits_host);
    void mamba_batch(uint64_t il, int n);
    void attn_batch(uint64_t il, int n);
    void moe_batch(uint64_t il, int n);
    void moe_batch_old(uint64_t il, int n);
    void batch_set(int nb_new);
};

}  // namespace strata::nemotron
