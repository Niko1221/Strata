// ncx_cpu_expert_iq_r4.hpp - Lazy async CPU-side bit-exact 4-bit R4 repack for GGUF IQ1_M..IQ3_S W1 matrices.
// Eliminates codebook gather lookups during CPU miss decode (1x vpshufb + vpmaddubsw + vpdpwssd, 4-row unrolled M=1).
// Zero static constructors; runtime-dispatched on AVX2 / AVX-VNNI.
#pragma once

#include "ncx_cpu_expert_iq.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ncx::cpux {

// Unified 144-byte bit-exact 4-bit block for W1 (256 weights = 8 x 32-weight subblocks)
struct alignas(16) CpuR4Blk {
    float    d_k;      // exact FP32 super-scale * K
    uint8_t  sc[8];    // per 32-elem subblock ib: lo nib = s0 (2*s0+1), hi nib = s1 (2*s1+1)
    uint32_t meta;     // reserved (0)
    uint8_t  qs[128];  // 8 x 16B packed nibbles: lo = elems 0..15, hi = elems 16..31
};
static_assert(sizeof(CpuR4Blk) == 144, "CpuR4Blk must be 144 bytes");

enum : uint8_t {
    R4_KIND_IQ3S   = 0,  // weights = lut[nib] - 15
    R4_KIND_IQ3XXS = 1,  // weights = lut[nib] - 31
    R4_KIND_IQ2    = 2,  // weights = lut[nib] - 43  (IQ2_XXS / IQ2_XS / IQ2_S)
    R4_KIND_IQ1M   = 3,  // weights = lut[nib] - 9   (IQ1_M)
};

// Lock-free open-addressed lazy W1 R4 cache owned per NcxCpuExpertPool::Impl
struct IqR4Cache {
    static constexpr size_t CAP = 32768;  // power of 2; >2x 14,336 experts
    static constexpr size_t MASK = CAP - 1;

    struct W1Entry {
        std::atomic<uint8_t> state{0};  // 0=empty, 1=building, 2=ready, 3=rejected
        uint8_t kind{0};
        int code{0};
        const uint8_t* key{nullptr};
        CpuR4Blk* blks{nullptr};        // [4096 * 3] = 12,288 blocks = 1,769,472 B
    };

    std::unique_ptr<W1Entry[]> w1_tab;
    std::atomic<size_t> used_bytes{0};
    size_t budget_bytes = 0;
    bool enable_w1 = false;
    bool sync_build = false;
    std::atomic<uint64_t> w1_hits{0}, w1_builds{0};

    // Async background builder (zero decode stall on cold expert misses)
    struct BuildReq { int code; const uint8_t* ptr; int rows; int nsb; size_t slot; };
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::vector<BuildReq> q_reqs;
    bool q_stop = false;
    std::vector<std::thread> builders;

#if defined(NCX_CPUX_HAVE_X86)
    void init(bool w1_on, size_t max_bytes, bool sync_mode = false, int n_builders = 1);
    void stop_builders();
    void clear();
#else
    void init(bool, size_t, bool = false, int = 1) {}
    void stop_builders() {}
    void clear() {}
#endif
    ~IqR4Cache() { clear(); }

    static inline size_t hash_ptr(const uint8_t* p) {
        uint64_t x = reinterpret_cast<uintptr_t>(p);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<size_t>(x) & MASK;
    }

    // Fast wait-free lookup only (never blocks)
    inline const CpuR4Blk* find_w1(const uint8_t* ptr, int code, uint8_t& kind_out) const {
        if (!enable_w1 || !w1_tab) return nullptr;
        const size_t idx = hash_ptr(ptr);
        for (int p = 0; p < 32; ++p) {
            const W1Entry& e = w1_tab[(idx + static_cast<size_t>(p)) & MASK];
            const uint8_t st = e.state.load(std::memory_order_acquire);
            if (st == 0) return nullptr;
            if (st == 2 && e.key == ptr && e.code == code) {
                kind_out = e.kind;
                return e.blks;
            }
        }
        return nullptr;
    }

    // Lookup or enqueue lazy async W1 R4 build (returns nullptr while building / unsupported / budget full)
#if defined(NCX_CPUX_HAVE_X86)
    const CpuR4Blk* get_or_build_w1(int code, const uint8_t* ptr, int rows, int nsb, uint8_t& kind_out);
#else
    const CpuR4Blk* get_or_build_w1(int, const uint8_t*, int, int, uint8_t&) { return nullptr; }
#endif
};

#if defined(NCX_CPUX_HAVE_X86)
int repack_iq_to_r4_cpu(int code, const uint8_t* src, int rows, int nsb, CpuR4Blk* dst);

void rows_dot_r4_q8k_avx2(uint8_t kind, const CpuR4Blk* base, int nsb, int r0, int nrows,
                          const Q8KBlk* const* qx, int M, float* const* outs);
#if defined(NCX_CPUX_HAVE_AVXVNNI)
void rows_dot_r4_q8k_avxvnni(uint8_t kind, const CpuR4Blk* base, int nsb, int r0, int nrows,
                             const Q8KBlk* const* qx, int M, float* const* outs);
#endif
#endif

}  // namespace ncx::cpux
