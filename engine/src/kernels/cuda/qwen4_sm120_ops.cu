// qwen4_sm120_ops.cu - Blackwell sm_120a adapter for Qwen4 dense projections.
// - When STRATA_Q4_LITE is defined: uses isolated Wave-3 `strata/cuda/sm120_v3/` headers + Task 30b fleet
//   settings (`chain_settle_sm120.hpp`), default-ON with zero env vars and live dispatch telemetry.
// - Otherwise (e.g. `flash_next`): keeps the untouched Wave-2 `strata/cuda/sm120/qwen4_sm120.cuh` path.
// Compiled exclusively for 120a-real / 121a-real on CUDA >= 12.8.
#include "strata/kernels/qwen4_sm120_ops.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/kernels/draft_fuse.hpp"   // draft_link_scope
#endif

#ifdef STRATA_Q4_LITE
#include "strata/cuda/sm120_v3/act_quant_sm120.cuh"
#include "strata/cuda/sm120_v3/chain_settle_sm120.hpp"
#include "strata/cuda/sm120_v3/dense_m_sm120.cuh"
#include "strata/cuda/sm120_v3/iqd_sm120.cuh"
#include "strata/cuda/sm120_v3/mma16_sm120.cuh"
#include "strata/cuda/sm120_v3/q4_sm120.cuh"
#include "strata/cuda/sm120_v3/q5k_sm120.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

using namespace strata::cuda::sm120_v3;

// Strata's cleanroom 16-entry nonlinear IQ4 codebook levels (matching native_mmvq.cu iq4nl_values).
inline constexpr std::int8_t kIq4Levels[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct GgufQ81Block {
    __half2 ds;
    int8_t qs[32];
};

// Vectorized unpack kernel converting interleaved GGUF Q8_1 (36 B/32) -> split ActQ81 (int8 q + Q81Meta).
// Uses 2x 16-byte aligned stores + dp4a byte-sum reduction for minimal launch latency (~0.8 us).
__global__ void unpack_gguf_q81_v3_kernel(const GgufQ81Block* __restrict__ src,
                                          int8_t* __restrict__ dst_q,
                                          Q81Meta* __restrict__ dst_meta,
                                          int n_blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const GgufQ81Block& in = src[b];
    const float d = __half2float(in.ds.x);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(in.qs);
    uint32_t w[8];
    int32_t qsum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // qs sits at offset +4 inside 36-byte GgufQ81Block -> always 4-byte aligned!
        const uint32_t v = *reinterpret_cast<const uint32_t*>(p + 4 * i);
        w[i] = v;
        qsum = dp4a_ss(v, 0x01010101u, qsum);
    }
    uint4* out4 = reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(b) * 32);
    out4[0] = make_uint4(w[0], w[1], w[2], w[3]);
    out4[1] = make_uint4(w[4], w[5], w[6], w[7]);
    dst_meta[b].scale = d;
    dst_meta[b].sum = qsum;
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
// STRATA_DRAFT_FUSE (draft_link_scope): the same for a linked chain; the trigger never comes before the wait
__global__ void unpack_gguf_q81_v3_linked_kernel(const GgufQ81Block* src, int8_t* dst_q, Q81Meta* dst_meta, int n_blocks, int early) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (early) { __threadfence(); asm volatile("griddepcontrol.launch_dependents;"); }
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < n_blocks) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(src + b);
        uint32_t w[8];
        int32_t qsum = 0;
        const uint32_t ds = p[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = p[1 + i];
            qsum = dp4a_ss(w[i], 0x01010101u, qsum);
        }
        uint4* out4 = reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(b) * 32);
        out4[0] = make_uint4(w[0], w[1], w[2], w[3]);
        out4[1] = make_uint4(w[4], w[5], w[6], w[7]);
        dst_meta[b].scale = __half2float(__ushort_as_half(static_cast<unsigned short>(ds & 0xffffu)));
        dst_meta[b].sum = qsum;
    }
    if (!early) { __threadfence(); asm volatile("griddepcontrol.launch_dependents;"); }
}
int link_early() {
    static const int early = [] { const char* v = std::getenv("STRATA_DRAFT_TRIGGER_EARLY"); return v != nullptr && std::atoi(v) != 0 ? 1 : 0; }();
    return early;
}
#endif

struct Telemetry {
    std::atomic<uint64_t> q8_0{0};
    std::atomic<uint64_t> q4_k{0};
    std::atomic<uint64_t> q5_k{0};
    std::atomic<uint64_t> q6_k{0};
    std::atomic<uint64_t> iq4_xs{0};
    std::atomic<uint64_t> bf16{0};
    std::atomic<uint64_t> mma16_hits{0};
    std::atomic<uint64_t> iqd_hits{0};
    std::atomic<uint64_t> dense_m_hits{0};
    std::atomic<bool> atexit_registered{false};

    uint64_t total() const noexcept {
        return q8_0.load(std::memory_order_relaxed) +
               q4_k.load(std::memory_order_relaxed) +
               q5_k.load(std::memory_order_relaxed) +
               q6_k.load(std::memory_order_relaxed) +
               iq4_xs.load(std::memory_order_relaxed) +
               bf16.load(std::memory_order_relaxed);
    }
};

Telemetry& telem() noexcept {
    static Telemetry t;
    return t;
}

void print_telem_summary() {
    const auto& t = telem();
    const uint64_t tot = t.total();
    if (tot == 0) return;
    std::fprintf(
        stderr,
        "strata sm120_v3 summary: active=1 total=%llu "
        "(q8_0=%llu q4_k=%llu q5_k=%llu q6_k=%llu iq4_xs=%llu bf16=%llu | mma16=%llu iqd=%llu dense_m=%llu)\n",
        (unsigned long long) tot,
        (unsigned long long) t.q8_0.load(std::memory_order_relaxed),
        (unsigned long long) t.q4_k.load(std::memory_order_relaxed),
        (unsigned long long) t.q5_k.load(std::memory_order_relaxed),
        (unsigned long long) t.q6_k.load(std::memory_order_relaxed),
        (unsigned long long) t.iq4_xs.load(std::memory_order_relaxed),
        (unsigned long long) t.bf16.load(std::memory_order_relaxed),
        (unsigned long long) t.mma16_hits.load(std::memory_order_relaxed),
        (unsigned long long) t.iqd_hits.load(std::memory_order_relaxed),
        (unsigned long long) t.dense_m_hits.load(std::memory_order_relaxed));
}

struct DevStateV3 {
    static constexpr int kScratchSlots = 8;
    static constexpr size_t kScratchBlocks = 2048;  // covers up to M=32, K=2048 or M=8, K=8192 (0.625 MiB total for 8 streams)

    std::once_flag once;
    bool ok = false;
    Card card{};
    iq::Book iq4_book{};
    bool iq4_ready = false;
    int8_t* q_pool = nullptr;
    Q81Meta* meta_pool = nullptr;
    std::atomic<uintptr_t> slot_stream[kScratchSlots]{};

    bool init(int device_id) {
        std::call_once(once, [this, device_id]() {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, device_id) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            // Strict per-architecture separation: sm_120 discrete Blackwell ONLY (exclude sm_121 GB10 UMA).
            if (p.major != 12 || p.minor != 0) return;
            if (query_card(&card, device_id) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            if (is_gb10(card)) return;
            // #12833: laptop sm_120 cards (e.g. RTX 5060 Laptop, 26 SMs) have no measured Wave-3 table (kNoRows);
            // skip Wave-3 by default on laptops so they use proven standard kernels unless explicitly forced.
            if (card.is_laptop) {
                const char* v = std::getenv("STRATA_SM120_QWEN4_OPS");
                if (!(v != nullptr && v[0] == '1')) {
                    std::fprintf(stderr,
                                 "strata sm120_v3: laptop sm_120 (%s, %d SMs) has no measured Wave-3 table; "
                                 "using standard kernels (#12833; STRATA_SM120_QWEN4_OPS=1 forces Wave-3)\n",
                                 p.name, card.sm_count);
                    return;
                }
            }
            // Pre-allocate static per-stream scratch pool ONCE before any CUDA graph capture and NEVER free/reallocate
            // (prevents dangling graph pointers and eliminates cs_/side_ concurrent unpack data races).
            const size_t total_blocks = static_cast<size_t>(kScratchSlots) * kScratchBlocks;
            if (cudaMalloc(&q_pool, total_blocks * 32) != cudaSuccess ||
                cudaMalloc(&meta_pool, total_blocks * sizeof(Q81Meta)) != cudaSuccess) {
                if (q_pool) cudaFree(q_pool);
                if (meta_pool) cudaFree(meta_pool);
                q_pool = nullptr;
                meta_pool = nullptr;
                (void) cudaGetLastError();
                return;
            }
            for (int i = 0; i < kScratchSlots; ++i) slot_stream[i].store(0, std::memory_order_relaxed);
            if (iq::register_levels(kIq4Levels, &iq4_book) == cudaSuccess) {
                iq4_ready = true;
            } else {
                (void) cudaGetLastError();
            }
            ok = true;
            if (!telem().atexit_registered.exchange(true, std::memory_order_relaxed)) {
                std::atexit(print_telem_summary);
            }
            const chain::State st = chain::state(card, chain::Model::kQwen4, 1);
            std::fprintf(stderr,
                         "strata sm120_v3: Wave-3 Qwen4 wide-head active (N>=100000 M>=2, card=%s, sm=%d, vram=%dGB, laptop=%d, "
                         "table=%s, ver=%s; STRATA_SM120_QWEN4_OPS=0 disables)\n",
                         p.name, card.sm_count, card.vram_gb, card.is_laptop ? 1 : 0,
                         chain::text(st), chain::kPresent[0]);
        });
        return ok;
    }

    bool acquire_scratch(size_t blocks, cudaStream_t stream, int8_t*& out_q, Q81Meta*& out_meta) {
        if (!q_pool || !meta_pool || blocks > kScratchBlocks) return false;
        // Tag stream pointer (add 1 so nullptr/default stream gets a non-zero key distinct from empty 0).
        const uintptr_t key = reinterpret_cast<uintptr_t>(stream) + 1u;
        for (int i = 0; i < kScratchSlots; ++i) {
            uintptr_t cur = slot_stream[i].load(std::memory_order_acquire);
            if (cur == key) {
                out_q = q_pool + static_cast<size_t>(i) * kScratchBlocks * 32;
                out_meta = meta_pool + static_cast<size_t>(i) * kScratchBlocks;
                return true;
            }
            if (cur == 0) {
                uintptr_t expected = 0;
                if (slot_stream[i].compare_exchange_strong(expected, key, std::memory_order_acq_rel) ||
                    expected == key) {
                    out_q = q_pool + static_cast<size_t>(i) * kScratchBlocks * 32;
                    out_meta = meta_pool + static_cast<size_t>(i) * kScratchBlocks;
                    return true;
                }
            }
        }
        return false;
    }
};

DevStateV3& dev_state(int device_id) {
    static DevStateV3 states[16];
    return states[(device_id >= 0 && device_id < 16) ? device_id : 0];
}

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return d;
}

bool aligned16(const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Dispatch Q8_0 (ActQ81): M=1 -> dense_sm120, M in {2,3,4,8} -> dense_m_sm120 (with fleet settings).
cudaError_t launch_q8_0_v3(const Card& card, const GroupedGemv<ActQ81>& g, cudaStream_t s, bool pdl, bool& used_dm) {
    used_dm = false;
    if (g.M == 1) {
        dense::Config c = dense::default_config<ActQ81>(card, dense::Fmt::Q8_0, 1, g.N, g.K);
        chain::settle(card, {chain::Model::kQwen4, 1, "matrix/dense", 8u, g.N, g.K}, &c);
        return dense::launch_as<dense::Fmt::Q8_0>(g, c, s, pdl);
    }
    if (g.M == 2 || g.M == 3 || g.M == 4 || g.M == 8) {
        used_dm = true;
        dense_m::Config c = dense_m::default_config<ActQ81>(card, dense::Fmt::Q8_0, g.M, g.N, g.K);
        chain::settle(card, {chain::Model::kQwen4, g.M, "matrix/dense_m", 8u, g.N, g.K}, &c);
        if (g.M == 2) return dense_m::launch_as<dense::Fmt::Q8_0, 2>(g, c, s, pdl);
        if (g.M == 3) return dense_m::launch_as<dense::Fmt::Q8_0, 3>(g, c, s, pdl);
        if (g.M == 4) return dense_m::launch_as<dense::Fmt::Q8_0, 4>(g, c, s, pdl);
        return dense_m::launch_as<dense::Fmt::Q8_0, 8>(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

// Dispatch Q4_K (ActQ81): M=1 -> q4_sm120 (+18..33% on RTX 5090), M=8 -> mma16_sm120 INT8 TC (+10..17%).
// M=4 is intentionally left to native_mmvq (mma16 pads M=4 to a 16-row tile, measuring 0.86-1.00x on RTX 5090).
cudaError_t launch_q4_k_v3(const Card& card, const GroupedGemv<ActQ81>& g, cudaStream_t s, bool pdl, bool& used_mma) {
    used_mma = false;
    if (g.M == 1) {
        q4::Config c = q4::default_config<ActQ81>(card, q4::Format::Q4_K, 1, g.N, g.K, 1, true, false);
        return q4::launch_rows(q4::pick_rows<q4::Q4K, 1, false>(c, q4::Set::dense), g, c, s, pdl);
    }
    if (g.M == 8) {
        used_mma = true;
        mma16::Config c = mma16::default_config(card, mma16::Format::kQ4_K, 8, g.N, g.K, /*q16=*/false);
        chain::settle(card, {chain::Model::kQwen4, 8, "matrix/mma16", 12u, g.N, g.K}, &c);
        return mma16::launch_as<mma16::Format::kQ4_K, 8>(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

// Dispatch Q5_K (ActQ81): M=1 -> q5k_sm120, M=4 -> q5k_sm120, M=8 -> mma16_sm120 INT8 TC.
cudaError_t launch_q5_k_v3(const Card& card, const GroupedGemv<ActQ81>& g, cudaStream_t s, bool pdl, bool& used_mma) {
    used_mma = false;
    if (g.M == 1 || g.M == 4) {
        q5k::Config c = q5k::default_config(card, g.M, g.N, g.K, 1, pdl, /*q16=*/false, q5k::Format::kQ5_K);
        chain::settle(card, {chain::Model::kQwen4, g.M, "matrix/q5k", 13u, g.N, g.K}, &c);
        if (g.M == 1) return q5k::launch_m<1>(g, c, s, pdl);
        return q5k::launch_m<4>(g, c, s, pdl);
    }
    if (g.M == 8) {
        used_mma = true;
        mma16::Config c = mma16::default_config(card, mma16::Format::kQ5_K, 8, g.N, g.K, /*q16=*/false);
        chain::settle(card, {chain::Model::kQwen4, 8, "matrix/mma16", 13u, g.N, g.K}, &c);
        return mma16::launch_as<mma16::Format::kQ5_K, 8>(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

// Dispatch Q6_K (ActQ81): M in {1,4,8} -> dense_sm120 (native Q6_K rules for all N including 248320 lm_head;
// avoids dense_m fallback to fat_rows=4 which is unbuilt for Q6_K M=8).
cudaError_t launch_q6_k_v3(const Card& card, const GroupedGemv<ActQ81>& g, cudaStream_t s, bool pdl, bool& used_dm) {
    used_dm = (g.M > 1);
    if (g.M == 1 || g.M == 4 || g.M == 8) {
        dense::Config c = dense::default_config<ActQ81>(card, dense::Fmt::Q6_K, g.M, g.N, g.K);
        chain::settle(card, {chain::Model::kQwen4, g.M, "matrix/dense", 14u, g.N, g.K}, &c);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        if (pdl) { c.order = dense::Order::kFirstReader; c.late_trigger = link_early() == 0; }   // (the draft head; both leave the sums as they are)
#endif
        return dense::launch_as<dense::Fmt::Q6_K>(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

// Dispatch IQ4_XS (ActQ81): M=1 -> iqd_sm120 direct-load, M=4 -> dense_sm120, M=8 -> mma16_sm120 INT8 TC.
cudaError_t launch_iq4_xs_v3(const DevStateV3& st, const GroupedGemv<ActQ81>& g, cudaStream_t s, bool pdl,
                             bool& used_iqd, bool& used_mma) {
    used_iqd = false;
    used_mma = false;
    if (g.M == 1 && st.iq4_ready) {
        used_iqd = true;
        iqd::Config c = iqd::default_config<ActQ81>(st.card, iqd::Format::kIQ4_XS, g.N, g.K);
        chain::settle(st.card, {chain::Model::kQwen4, 1, "matrix/iqd", 23u, g.N, g.K}, &c);
        return iqd::launch_as<iqd::Format::kIQ4_XS>(g, iqd::book_of(st.iq4_book), c, s, pdl);
    }
    if (g.M == 4) {
        dense::Config c = dense::default_config<ActQ81>(st.card, dense::Fmt::IQ4_XS, 4, g.N, g.K);
        chain::settle(st.card, {chain::Model::kQwen4, 4, "matrix/dense", 23u, g.N, g.K}, &c);
        dense::set_levels(c, kIq4Levels);
        return dense::launch_as<dense::Fmt::IQ4_XS>(g, c, s, pdl);
    }
    if (g.M == 8) {
        used_mma = true;
        mma16::Config c = mma16::default_config(st.card, mma16::Format::kIQ4_XS, 8, g.N, g.K, /*q16=*/false);
        chain::settle(st.card, {chain::Model::kQwen4, 8, "matrix/mma16", 23u, g.N, g.K}, &c);
        mma16::set_levels(c, kIq4Levels);
        return mma16::launch_as<mma16::Format::kIQ4_XS, 8>(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

// Dispatch BF16 (ActF32): M=1 -> dense_sm120, M in {2,3,4,8} -> dense_m_sm120.
cudaError_t launch_bf16_v3(const Card& card, const GroupedGemv<ActF32>& g, cudaStream_t s, bool pdl, bool& used_dm) {
    used_dm = false;
    if (g.M == 1) {
        dense::Config c = dense::default_config<ActF32>(card, dense::Fmt::BF16, 1, g.N, g.K);
        chain::settle(card, {chain::Model::kQwen4, 1, "matrix/dense", 30u, g.N, g.K}, &c);
        return dense::launch_as<dense::Fmt::BF16>(g, c, s, pdl);
    }
    if (g.M == 2 || g.M == 3 || g.M == 4 || g.M == 8) {
        used_dm = true;
        dense_m::Config c = dense_m::default_config<ActF32>(card, dense::Fmt::BF16, g.M, g.N, g.K);
        chain::settle(card, {chain::Model::kQwen4, g.M, "matrix/dense", 30u, g.N, g.K}, &c);
        if (g.M == 2) return dense_m::launch_as<dense::Fmt::BF16, 2>(g, c, s, pdl);
        if (g.M == 3) return dense_m::launch_as<dense::Fmt::BF16, 3>(g, c, s, pdl);
        if (g.M == 4) return dense_m::launch_as<dense::Fmt::BF16, 4>(g, c, s, pdl);
        return dense_m::launch_as<dense::Fmt::BF16, 8>(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

bool unpack_and_prepare(DevStateV3& st, const void* x_q8_1, int n_in, int ncols, cudaStream_t s,
                        int8_t*& out_q, Q81Meta*& out_meta) {
    const size_t n_blocks = static_cast<size_t>(ncols) * static_cast<size_t>(n_in / 32);
    if (!st.acquire_scratch(n_blocks, s, out_q, out_meta)) return false;
    const int threads = 256;
    const int grid = static_cast<int>((n_blocks + threads - 1) / threads);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (draft_link_scope())
        return strata::cuda::sm120_v3::launch(unpack_gguf_q81_v3_linked_kernel, dim3(grid), dim3(threads), 0, s, true, static_cast<const GgufQ81Block*>(x_q8_1), out_q, out_meta,
                                static_cast<int>(n_blocks), link_early()) == cudaSuccess;
#endif
    unpack_gguf_q81_v3_kernel<<<grid, threads, 0, s>>>(
        static_cast<const GgufQ81Block*>(x_q8_1), out_q, out_meta, static_cast<int>(n_blocks));
    return true;
}

bool try_quant_v3(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                  int n_in, int n_out, int ncols, void* stream) noexcept {
    // Silicon-verified E2E dispatch table (#12614, RTX 5090 BW_BIG + RTX 5080 / 5060 Ti BW_SMALL):
    // Scope ActQ81 unpack + sm120_v3 strictly to wide-batch LM-head projections (n_out >= 100000, ncols >= 2):
    // - Small-N dense projections (n_out < 100000) and M=1 stay on Strata's zero-unpack, 0-ULP
    //   native_mmvq / native_mmvq_il / q6_packed / q8_soa_sm120 paths. Launching unpack_gguf_q81_v3_kernel
    //   60-111x/step on small-N Q8_0/Q5_K/Q4_K/Q6_K/IQ4_XS regressed end-to-end decode (-1.4% plain / -3.9%..-21%
    //   speculative on RTX 5080 UD-Q2_K_XL / UD3.5 #12614; -5.5% on RTX 5090 Compact), added +106 ms cold TTFT,
    //   and broke T=1 vs T=2..8 0-ULP parity on dmin-bearing K-quants (triggering 1.8x-4x suffix draft windows
    //   under STRATA_SPEC_COST=1).
    // - Wide-batch LM head (n_out >= 100000, ncols >= 2) amortizes the single unpack over 248,320 output rows
    //   for verified Blackwell speedups: Q8_0 M in {2,3,4,8} (1.05x-1.54x), Q6_K M in {4,8} (1.65x-2.46x when
    //   unpacked), Q5_K/IQ4_XS M in {4,8}, Q4_K M == 8.
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // Preserve Lane 1 #12614 for all ordinary dense/LM-head calls while allowing Lane 14 STRATA_DRAFT_FUSE=1
    // PDL-linked Q6_K MTP draft head (M=1, n_out >= 32768).
    const bool draft_q6k = draft_link_scope() && ggml_type == 14 && ncols == 1 && n_out >= 32768;
#else
    const bool draft_q6k = false;
#endif
    if ((!draft_q6k && n_out < 100000) || n_in < 2048 || !aligned16(weights) || !aligned16(y) || (n_in & 255) != 0)
        return false;
    const bool m_ok = draft_q6k
                    || ((ggml_type == 8)  ? (ncols == 2 || ncols == 3 || ncols == 4 || ncols == 8)
                      : (ggml_type == 12) ? (ncols == 8)
                                          : (ncols == 4 || ncols == 8));
    if (!m_ok) return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevStateV3& st = dev_state(d);
    if (!st.init(d)) return false;
    auto s = static_cast<cudaStream_t>(stream);
    int8_t* q_buf = nullptr;
    Q81Meta* meta_buf = nullptr;
    if (!unpack_and_prepare(st, x_q8_1, n_in, ncols, s, q_buf, meta_buf)) return false;
    GroupedGemv<ActQ81> g{};
    g.experts.count = 1;
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {q_buf, meta_buf};
    g.y = y;
    g.M = ncols;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = true;

    cudaError_t e = cudaErrorNotSupported;
    bool used_dm = false, used_mma = false, used_iqd = false;
    switch (ggml_type) {
        case 8:  e = launch_q8_0_v3(st.card, g, s, false, used_dm); break;
        case 12: e = launch_q4_k_v3(st.card, g, s, false, used_mma); break;
        case 13: e = launch_q5_k_v3(st.card, g, s, false, used_mma); break;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        case 14: e = launch_q6_k_v3(st.card, g, s, draft_link_scope(), used_dm); break;
#else
        case 14: e = launch_q6_k_v3(st.card, g, s, false, used_dm); break;
#endif
        case 23: e = launch_iq4_xs_v3(st, g, s, false, used_iqd, used_mma); break;
        default: return false;
    }
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    auto& tm = telem();
    switch (ggml_type) {
        case 8:  tm.q8_0.fetch_add(1, std::memory_order_relaxed); break;
        case 12: tm.q4_k.fetch_add(1, std::memory_order_relaxed); break;
        case 13: tm.q5_k.fetch_add(1, std::memory_order_relaxed); break;
        case 14: tm.q6_k.fetch_add(1, std::memory_order_relaxed); break;
        case 23: tm.iq4_xs.fetch_add(1, std::memory_order_relaxed); break;
        default: break;
    }
    if (used_dm)  tm.dense_m_hits.fetch_add(1, std::memory_order_relaxed);
    if (used_mma) tm.mma16_hits.fetch_add(1, std::memory_order_relaxed);
    if (used_iqd) tm.iqd_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void op_dims_from_id(int op_id, int& N, int& K) {
    switch (op_id) {
        case 0:  N = 8192;   K = 2048; break;
        case 1:  N = 4096;   K = 2048; break;
        case 2:  N = 2048;   K = 4096; break;
        case 3:  N = 8192;   K = 2048; break;
        case 4:  N = 512;    K = 2048; break;
        case 5:  N = 2048;   K = 4096; break;
        case 6:  N = 1024;   K = 2048; break;
        case 7:  N = 2048;   K = 512;  break;
        case 8:  N = 256;    K = 8192; break;
        case 9:  N = 8192;   K = 256;  break;
        case 10: N = 248320; K = 2048; break;
        case 11: N = 12288;  K = 2048; break;
        default: N = 0;      K = 0;    break;
    }
}

}  // namespace

bool qwen4_sm120_ops_compiled() noexcept { return true; }

bool qwen4_sm120_ops_enabled() noexcept {
    // Zero-env default-ON on discrete Blackwell sm_120 (STRATA_SM120_QWEN4_OPS=0 opts out cleanly for ABBA).
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SM120_QWEN4_OPS");
        if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
        return true;
    }();
    return on;
}

void qwen4_sm120_prewarm() noexcept {
    if (!qwen4_sm120_ops_enabled()) return;
    const int d = cur_device();
    if (d < 0) return;
    DevStateV3& st = dev_state(d);
    (void) st.init(d);
}

uint64_t qwen4_sm120_v3_total_hits() noexcept { return telem().total(); }

bool qwen4_sm120_try_dense_q8_0(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_quant_v3(8, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_q4_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_quant_v3(12, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_q5_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_quant_v3(13, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_q6_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_quant_v3(14, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_iq4_xs(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_quant_v3(23, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_bf16(const void* weights, const float* x_f32, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    if (n_out < 2048 || n_in < 2048 || !aligned16(weights) || !aligned16(x_f32) || !aligned16(y) || (n_in & 255) != 0)
        return false;
    if (!(ncols == 1 || ncols == 2 || ncols == 3 || ncols == 4 || ncols == 8)) return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevStateV3& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActF32> g{};
    g.experts.count = 1;
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_f32};
    g.y = y;
    g.M = ncols;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = true;
    bool used_dm = false;
    const cudaError_t e = launch_bf16_v3(st.card, g, static_cast<cudaStream_t>(stream), false, used_dm);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    telem().bf16.fetch_add(1, std::memory_order_relaxed);
    if (used_dm) telem().dense_m_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool qwen4_sm120_bench_dense_f32(int op_id, int quant_type, const void* weights,
                                 const float* x_f32, float* y, int M, void* stream, bool pdl) noexcept {
    int N = 0, K = 0;
    op_dims_from_id(op_id, N, K);
    if (N <= 0 || K <= 0) return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevStateV3& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActF32> g{};
    g.experts.count = 1;
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_f32};
    g.y = y;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    auto s = static_cast<cudaStream_t>(stream);
    if (quant_type == 30) {
        bool dm = false;
        return launch_bf16_v3(st.card, g, s, pdl, dm) == cudaSuccess;
    }
    if (quant_type == 8) {
        dense::Config c = dense::default_config<ActF32>(st.card, dense::Fmt::Q8_0, M, N, K);
        return dense::launch_as<dense::Fmt::Q8_0>(g, c, s, pdl) == cudaSuccess;
    }
    return false;
}

bool qwen4_sm120_bench_dense_q81(int op_id, int quant_type, const void* weights,
                                 const int8_t* x_q, const void* x_meta, float* y,
                                 int M, void* stream, bool pdl) noexcept {
    int N = 0, K = 0;
    op_dims_from_id(op_id, N, K);
    if (N <= 0 || K <= 0) return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevStateV3& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActQ81> g{};
    g.experts.count = 1;
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_q, static_cast<const Q81Meta*>(x_meta)};
    g.y = y;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    auto s = static_cast<cudaStream_t>(stream);
    bool dm = false, mma = false, iqd_u = false;
    cudaError_t e = cudaErrorNotSupported;
    switch (quant_type) {
        case 8:  e = launch_q8_0_v3(st.card, g, s, pdl, dm); break;
        case 12: e = launch_q4_k_v3(st.card, g, s, pdl, mma); break;
        case 13: e = launch_q5_k_v3(st.card, g, s, pdl, mma); break;
        case 14: e = launch_q6_k_v3(st.card, g, s, pdl, dm); break;
        case 23: e = launch_iq4_xs_v3(st, g, s, pdl, iqd_u, mma); break;
        default: return false;
    }
    return e == cudaSuccess;
}

bool qwen4_sm120_quantize_act(const float* x_f32, int8_t* q_out, void* meta_out,
                              int M, int K, void* stream, bool pdl) noexcept {
    return act::launch_quantize(x_f32, q_out, static_cast<Q81Meta*>(meta_out),
                                M, K, static_cast<cudaStream_t>(stream), pdl) == cudaSuccess;
}

}  // namespace strata::kernels

#else  // !STRATA_Q4_LITE — untouched Wave-2 path for flash_next (zero functional diff)
#include "strata/cuda/sm120/qwen4_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string_view>

namespace strata::kernels {
namespace {

using namespace strata::cuda::sm120;

inline TuningResultV2 find_tier_tuning(const Card& card, const TuningQueryV2& q) {
    if (card.tier == Tier::BW_BIG) return find_bw_big_tuning_v2(q);
    if (card.tier == Tier::BW_MID) return find_bw_mid_tuning_v2(q);
    return find_bw_small_tuning_v2(q);
}

inline bool quant_v2_of(WeightFormat wf, QuantV2& out) {
    switch (wf) {
        case WeightFormat::Q8_0: out = QuantV2::Q8_0; return true;
        case WeightFormat::Q4_K: out = QuantV2::Q4_K; return true;
        case WeightFormat::Q4_0: out = QuantV2::Q4_0; return true;
        case WeightFormat::Q6_K: out = QuantV2::Q6_K; return true;
        case WeightFormat::BF16: out = QuantV2::BF16; return true;
        case WeightFormat::F32:  out = QuantV2::F32;  return true;
        default: return false;
    }
}

template <const models::Op& kOp, class Act>
cudaError_t run_op_v2(const models::Device& dev, WeightFormat wf, GroupedGemv<Act> g,
                      cudaStream_t stream, bool pdl) {
    models::Plan p = models::make_plan<kOp, Act>(dev, wf, g.M, /*experts=*/1, /*sum=*/false, pdl);
    if (p.status != cudaSuccess) return p.status;
    QuantV2 qv = QuantV2::Q8_0;
    if (quant_v2_of(wf, qv)) {
        constexpr std::string_view kVar = std::is_same_v<Act, ActQ81>
            ? std::string_view("act=q81,sum=0,shared_x=1")
            : std::string_view("act=f32,sum=0,shared_x=1");
        if (p.family == models::Family::kQ4) {
            const TuningResultV2 hit = find_tier_tuning(
                dev.card, {"q4_gemv_sm120", qv, g.M, kOp.N, kOp.K, dev.card.sm_count, dev.card.vram_gb, pdl, 1, kVar});
            p.q4_config = config_or_default(
                hit, [&](const KernelTuningV2& r) { return to_q4_v2<q4::Config>(r); }, p.q4_config);
        } else if (p.family == models::Family::kDense) {
            const TuningResultV2 hit = find_tier_tuning(
                dev.card, {"dense_gemv", qv, g.M, kOp.N, kOp.K, dev.card.sm_count, dev.card.vram_gb, pdl, 1, kVar});
            p.dense_config = config_or_default(
                hit, [&](const KernelTuningV2& r) { return to_dense_v2<dense::Config>(r); }, p.dense_config);
        }
    }
    return models::run<kOp, Act, models::kAnyFormat>(dev, wf, g, stream, pdl, &p);
}

struct GgufQ81Block {
    __half2 ds;
    int8_t qs[32];
};

__global__ void unpack_gguf_q81_kernel(const GgufQ81Block* __restrict__ src,
                                       int8_t* __restrict__ dst_q,
                                       Q81Meta* __restrict__ dst_meta,
                                       int n_blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const GgufQ81Block& in = src[b];
    const float d = __half2float(in.ds.x);
    const float s = __half2float(in.ds.y);
    int32_t qsum = 0;
    int8_t* out = dst_q + static_cast<size_t>(b) * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int8_t v = in.qs[i];
        out[i] = v;
        qsum += static_cast<int32_t>(v);
    }
    (void) s;
    dst_meta[b].scale = d;
    dst_meta[b].sum = qsum;
}

struct DevState {
    std::once_flag once;
    bool ok = false;
    models::Device dev{};
    int8_t* q_scratch = nullptr;
    Q81Meta* meta_scratch = nullptr;
    size_t scratch_blocks = 0;
    std::mutex scratch_mu;

    bool init(int device_id) {
        std::call_once(once, [this, device_id]() {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, device_id) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            if (p.major != 12 || p.minor != 0) return;
            if (models::init_device(&dev, device_id) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            ok = models::has_card(dev);
        });
        return ok;
    }

    bool ensure_scratch(size_t blocks, cudaStream_t stream) {
        if (blocks <= scratch_blocks) return true;
        if (stream != nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (cap != cudaStreamCaptureStatusNone) return false;
        }
        std::lock_guard<std::mutex> lk(scratch_mu);
        if (blocks <= scratch_blocks) return true;
        const size_t alloc_blocks = blocks < 2048 ? 2048 : blocks;
        if (q_scratch) cudaFree(q_scratch);
        if (meta_scratch) cudaFree(meta_scratch);
        q_scratch = nullptr;
        meta_scratch = nullptr;
        scratch_blocks = 0;
        if (cudaMalloc(&q_scratch, alloc_blocks * 32) != cudaSuccess ||
            cudaMalloc(&meta_scratch, alloc_blocks * sizeof(Q81Meta)) != cudaSuccess) {
            if (q_scratch) cudaFree(q_scratch);
            if (meta_scratch) cudaFree(meta_scratch);
            q_scratch = nullptr;
            meta_scratch = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        scratch_blocks = alloc_blocks;
        return true;
    }
};

DevState& dev_state(int device_id) {
    static DevState states[16];
    return states[(device_id >= 0 && device_id < 16) ? device_id : 0];
}

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return d;
}

template <class Act>
cudaError_t dispatch_dense_op(const models::Device& dev, int n_out, int n_in,
                              WeightFormat wf, GroupedGemv<Act> g,
                              cudaStream_t stream, bool pdl) {
    if (n_out == 8192 && n_in == 2048) return run_op_v2<qwen4::ops::gdn_in_proj_qkv, Act>(dev, wf, g, stream, pdl);
    if (n_out == 4096 && n_in == 2048) return run_op_v2<qwen4::ops::gdn_in_proj_z, Act>(dev, wf, g, stream, pdl);
    if (n_out == 2048 && n_in == 4096) return run_op_v2<qwen4::ops::gdn_out_proj, Act>(dev, wf, g, stream, pdl);
    if (n_out == 512 && n_in == 2048) return run_op_v2<qwen4::ops::qsa_attn_kv, Act>(dev, wf, g, stream, pdl);
    if (n_out == 1024 && n_in == 2048) return run_op_v2<qwen4::ops::moe_shared_gate_up, Act>(dev, wf, g, stream, pdl);
    if (n_out == 2048 && n_in == 512) return run_op_v2<qwen4::ops::moe_shared_down, Act>(dev, wf, g, stream, pdl);
    if (n_out == 256 && n_in == 8192) return run_op_v2<qwen4::ops::hc_down, Act>(dev, wf, g, stream, pdl);
    if (n_out == 8192 && n_in == 256) return run_op_v2<qwen4::ops::hc_up, Act>(dev, wf, g, stream, pdl);
    if (n_out == 248320 && n_in == 2048) return run_op_v2<qwen4::ops::lm_head, Act>(dev, wf, g, stream, pdl);
    return cudaErrorInvalidValue;
}

template <class Act>
cudaError_t dispatch_by_id(const models::Device& dev, int op_id, WeightFormat wf,
                           GroupedGemv<Act> g, cudaStream_t stream, bool pdl) {
    switch (op_id) {
        case 0: return run_op_v2<qwen4::ops::gdn_in_proj_qkv, Act>(dev, wf, g, stream, pdl);
        case 1: return run_op_v2<qwen4::ops::gdn_in_proj_z, Act>(dev, wf, g, stream, pdl);
        case 2: return run_op_v2<qwen4::ops::gdn_out_proj, Act>(dev, wf, g, stream, pdl);
        case 3: return run_op_v2<qwen4::ops::qsa_attn_q_gated, Act>(dev, wf, g, stream, pdl);
        case 4: return run_op_v2<qwen4::ops::qsa_attn_kv, Act>(dev, wf, g, stream, pdl);
        case 5: return run_op_v2<qwen4::ops::qsa_attn_o, Act>(dev, wf, g, stream, pdl);
        case 6: return run_op_v2<qwen4::ops::moe_shared_gate_up, Act>(dev, wf, g, stream, pdl);
        case 7: return run_op_v2<qwen4::ops::moe_shared_down, Act>(dev, wf, g, stream, pdl);
        case 8: return run_op_v2<qwen4::ops::hc_down, Act>(dev, wf, g, stream, pdl);
        case 9: return run_op_v2<qwen4::ops::hc_up, Act>(dev, wf, g, stream, pdl);
        case 10: return run_op_v2<qwen4::ops::lm_head, Act>(dev, wf, g, stream, pdl);
        default: return cudaErrorInvalidValue;
    }
}

WeightFormat wf_from_quant_type(int t) {
    switch (t) {
        case 8: return WeightFormat::Q8_0;
        case 12: return WeightFormat::Q4_K;
        case 30: return WeightFormat::BF16;
        default: return WeightFormat::F32;
    }
}

bool supported_m(int ncols) { return ncols == 1 || ncols == 4 || ncols == 8; }

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

bool try_dense_q81_common(WeightFormat wf, const void* weights, const void* x_q8_1, float* y,
                          int n_in, int n_out, int ncols, void* stream) noexcept {
    if (n_out < 2048 || n_in < 2048 || !supported_m(ncols) || !aligned16(weights) || !aligned16(y) || (n_in & 255) != 0)
        return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    const size_t n_blocks = static_cast<size_t>(ncols) * static_cast<size_t>(n_in / 32);
    auto s = static_cast<cudaStream_t>(stream);
    if (!st.ensure_scratch(n_blocks, s)) return false;
    const int threads = 256;
    const int grid = static_cast<int>((n_blocks + threads - 1) / threads);
    unpack_gguf_q81_kernel<<<grid, threads, 0, s>>>(
        static_cast<const GgufQ81Block*>(x_q8_1), st.q_scratch, st.meta_scratch, static_cast<int>(n_blocks));
    GroupedGemv<ActQ81> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {st.q_scratch, st.meta_scratch};
    g.y = y;
    g.M = ncols;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = true;
    const cudaError_t e = dispatch_dense_op(st.dev, n_out, n_in, wf, g, s, /*pdl=*/false);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

bool qwen4_sm120_ops_compiled() noexcept { return true; }

bool qwen4_sm120_ops_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SM120_QWEN4_OPS");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void qwen4_sm120_prewarm() noexcept {
    if (!qwen4_sm120_ops_enabled()) return;
    const int d = cur_device();
    if (d < 0) return;
    DevState& st = dev_state(d);
    if (!st.init(d)) return;
    (void) st.ensure_scratch(2048, nullptr);
}

bool qwen4_sm120_try_dense_q8_0(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_dense_q81_common(WeightFormat::Q8_0, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_q4_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_dense_q81_common(WeightFormat::Q4_K, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_bf16(const void* weights, const float* x_f32, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    if (!supported_m(ncols) || !aligned16(weights) || !aligned16(x_f32) || !aligned16(y) || (n_in & 255) != 0) return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActF32> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_f32};
    g.y = y;
    g.M = ncols;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = true;
    const cudaError_t e = dispatch_dense_op(st.dev, n_out, n_in, WeightFormat::BF16, g,
                                            static_cast<cudaStream_t>(stream), /*pdl=*/false);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool qwen4_sm120_bench_dense_f32(int op_id, int quant_type, const void* weights,
                                 const float* x_f32, float* y, int M, void* stream, bool pdl) noexcept {
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActF32> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_f32};
    g.y = y;
    g.M = M;
    g.shared_x = true;
    const cudaError_t e = dispatch_by_id(st.dev, op_id, wf_from_quant_type(quant_type), g,
                                         static_cast<cudaStream_t>(stream), pdl);
    return e == cudaSuccess;
}

bool qwen4_sm120_bench_dense_q81(int op_id, int quant_type, const void* weights,
                                 const int8_t* x_q, const void* x_meta, float* y,
                                 int M, void* stream, bool pdl) noexcept {
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActQ81> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_q, static_cast<const Q81Meta*>(x_meta)};
    g.y = y;
    g.M = M;
    g.shared_x = true;
    const cudaError_t e = dispatch_by_id(st.dev, op_id, wf_from_quant_type(quant_type), g,
                                         static_cast<cudaStream_t>(stream), pdl);
    return e == cudaSuccess;
}

bool qwen4_sm120_quantize_act(const float* x_f32, int8_t* q_out, void* meta_out,
                              int M, int K, void* stream, bool pdl) noexcept {
    return act::launch_quantize(x_f32, q_out, static_cast<Q81Meta*>(meta_out),
                                M, K, static_cast<cudaStream_t>(stream), pdl) == cudaSuccess;
}

}  // namespace strata::kernels
#endif  // STRATA_Q4_LITE
