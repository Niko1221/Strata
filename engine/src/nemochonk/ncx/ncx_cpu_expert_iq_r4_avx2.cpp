// ncx_cpu_expert_iq_r4_avx2.cpp - Cleanroom AVX2 + AVX-VNNI bit-exact async R4 W1 repack and dot kernels.
// Compiled with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC); zero static constructors; runtime-dispatched after cpu_has().
#include "ncx_cpu_expert_impl.hpp"
#include "ncx_cpu_expert_iq_r4.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace ncx::cpux {
namespace {

inline CpuR4Blk* alloc_r4_aligned(size_t bytes) {
#if defined(_WIN32)
    return static_cast<CpuR4Blk*>(_aligned_malloc(bytes, 64));
#else
    void* p = nullptr;
    return (posix_memalign(&p, 64, bytes) == 0) ? static_cast<CpuR4Blk*>(p) : nullptr;
#endif
}

inline void free_r4_aligned(CpuR4Blk* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline float h2f_r4(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline void pack_nibs_32(uint8_t dst[16], const uint8_t q[32]) {
    for (int i = 0; i < 16; ++i) {
        dst[i] = static_cast<uint8_t>((q[i] & 0x0Fu) | ((q[16 + i] & 0x0Fu) << 4));
    }
}

inline uint8_t enc_iq2_nibble(uint8_t mag, bool neg) {
    const uint8_t m = static_cast<uint8_t>(mag >> 4);  // 8->0, 25->1, 43->2
    return neg ? static_cast<uint8_t>(2u - m) : static_cast<uint8_t>(3u + m);
}

namespace plain {
#define NCX_R4_VNNI 0
#define NCX_R4_FN
#include "ncx_cpu_expert_iq_r4_rows.inc"
#undef NCX_R4_VNNI
#undef NCX_R4_FN
}  // namespace plain

#if defined(NCX_CPUX_HAVE_AVXVNNI)
namespace vnni {
#define NCX_R4_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define NCX_R4_FN __attribute__((target("avxvnni")))
#else
#define NCX_R4_FN
#endif
#include "ncx_cpu_expert_iq_r4_rows.inc"
#undef NCX_R4_VNNI
#undef NCX_R4_FN
}  // namespace vnni
#endif

}  // namespace

int repack_iq_to_r4_cpu(int code, const uint8_t* src, int rows, int nsb, CpuR4Blk* dst) {
    const int64_t total_blocks = static_cast<int64_t>(rows) * static_cast<int64_t>(nsb);
    switch (code) {
        case DC_IQ3_S: {
            for (int64_t b = 0; b < total_blocks; ++b) {
                const uint8_t* sb = src + b * 110;
                CpuR4Blk& out = dst[b];
                out.d_k = h2f_r4(iq_u16(sb));
                out.meta = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* qs = sb + 2 + ib * 8;
                    const uint8_t hb = sb[66 + ib];
                    const uint8_t* sgn = sb + 74 + ib * 4;
                    const uint8_t scb = sb[106 + (ib >> 1)];
                    const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
                    out.sc[ib] = static_cast<uint8_t>(sc4 | (sc4 << 4));
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t i0 = static_cast<uint32_t>(qs[l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                        const uint32_t i1 = static_cast<uint32_t>(qs[l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                        const uint32_t g0 = iqtab::iq3s_grid[i0];
                        const uint32_t g1 = iqtab::iq3s_grid[i1];
                        const uint8_t s = sgn[l];
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t m0 = static_cast<uint8_t>((((g0 >> (8 * j)) & 0xFFu) - 1u) >> 1);
                            const uint8_t m1 = static_cast<uint8_t>((((g1 >> (8 * j)) & 0xFFu) - 1u) >> 1);
                            q[l * 8 + j]     = (s & (1u << j)) ? static_cast<uint8_t>(7u - m0) : static_cast<uint8_t>(8u + m0);
                            q[l * 8 + j + 4] = (s & (1u << (j + 4))) ? static_cast<uint8_t>(7u - m1) : static_cast<uint8_t>(8u + m1);
                        }
                    }
                    pack_nibs_32(out.qs + ib * 16, q);
                }
            }
            return R4_KIND_IQ3S;
        }
        case DC_IQ3_XXS: {
            for (int64_t b = 0; b < total_blocks; ++b) {
                const uint8_t* sb = src + b * 98;
                CpuR4Blk& out = dst[b];
                out.d_k = h2f_r4(iq_u16(sb)) * 0.5f;  // halved grid mags [2,6,...,31] vs [4,12,...,62]
                out.meta = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* qs = sb + 2 + ib * 8;
                    const uint32_t aux = iq_u32(sb + 66 + ib * 4);
                    const uint8_t sc4 = static_cast<uint8_t>(aux >> 28);
                    out.sc[ib] = static_cast<uint8_t>(sc4 | (sc4 << 4));
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t s = kEvenSignsIq.mask[(aux >> (7 * l)) & 127u];
                        const uint32_t g0 = iqtab::iq3xxs_grid[qs[l * 2 + 0]];
                        const uint32_t g1 = iqtab::iq3xxs_grid[qs[l * 2 + 1]];
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t m0 = static_cast<uint8_t>(((g0 >> (8 * j)) & 0xFFu) >> 3);
                            const uint8_t m1 = static_cast<uint8_t>(((g1 >> (8 * j)) & 0xFFu) >> 3);
                            q[l * 8 + j]     = (s & (1u << j)) ? static_cast<uint8_t>(7u - m0) : static_cast<uint8_t>(8u + m0);
                            q[l * 8 + j + 4] = (s & (1u << (j + 4))) ? static_cast<uint8_t>(7u - m1) : static_cast<uint8_t>(8u + m1);
                        }
                    }
                    pack_nibs_32(out.qs + ib * 16, q);
                }
            }
            return R4_KIND_IQ3XXS;
        }
        case DC_IQ2_XXS: {
            for (int64_t b = 0; b < total_blocks; ++b) {
                const uint8_t* sb = src + b * 66;
                CpuR4Blk& out = dst[b];
                out.d_k = h2f_r4(iq_u16(sb)) * 0.125f;
                out.meta = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* gidx = sb + 2 + ib * 8;
                    const uint32_t aux = iq_u32(gidx + 4);
                    const uint8_t sc4 = static_cast<uint8_t>(aux >> 28);
                    out.sc[ib] = static_cast<uint8_t>(sc4 | (sc4 << 4));
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
                        const uint8_t s = kEvenSignsIq.mask[(aux >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            q[l * 8 + j] = enc_iq2_nibble(static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu), (s & (1u << j)) != 0);
                        }
                    }
                    pack_nibs_32(out.qs + ib * 16, q);
                }
            }
            return R4_KIND_IQ2;
        }
        case DC_IQ2_XS: {
            for (int64_t b = 0; b < total_blocks; ++b) {
                const uint8_t* sb = src + b * 74;
                CpuR4Blk& out = dst[b];
                out.d_k = h2f_r4(iq_u16(sb)) * 0.125f;
                out.meta = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* qs = sb + 2 + ib * 8;
                    out.sc[ib] = sb[66 + ib];
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t qw = iq_u16(qs + l * 2);
                        const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
                        const uint8_t s = kEvenSignsIq.mask[qw >> 9];
                        for (int j = 0; j < 8; ++j) {
                            q[l * 8 + j] = enc_iq2_nibble(static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu), (s & (1u << j)) != 0);
                        }
                    }
                    pack_nibs_32(out.qs + ib * 16, q);
                }
            }
            return R4_KIND_IQ2;
        }
        case DC_IQ2_S: {
            for (int64_t b = 0; b < total_blocks; ++b) {
                const uint8_t* sb = src + b * 82;
                CpuR4Blk& out = dst[b];
                out.d_k = h2f_r4(iq_u16(sb)) * 0.125f;
                out.meta = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* qs = sb + 2 + ib * 4;
                    const uint8_t* sgn = sb + 34 + ib * 4;
                    const uint8_t qhb = sb[66 + ib];
                    out.sc[ib] = sb[74 + ib];
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = static_cast<uint32_t>(qs[l]) | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
                        const uint64_t gval = iqtab::iq2s_grid[idx];
                        const uint8_t s = sgn[l];
                        for (int j = 0; j < 8; ++j) {
                            q[l * 8 + j] = enc_iq2_nibble(static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu), (s & (1u << j)) != 0);
                        }
                    }
                    pack_nibs_32(out.qs + ib * 16, q);
                }
            }
            return R4_KIND_IQ2;
        }
        case DC_IQ1_M: {
            for (int64_t b = 0; b < total_blocks; ++b) {
                const uint8_t* sb = src + b * 56;
                CpuR4Blk& out = dst[b];
                const uint8_t* qs = sb;
                const uint8_t* qh = sb + 32;
                const uint16_t s0 = iq_u16(sb + 48), s1 = iq_u16(sb + 50), s2 = iq_u16(sb + 52), s3 = iq_u16(sb + 54);
                const uint16_t db = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                out.d_k = h2f_r4(db) * 0.125f;
                out.meta = 0;
                const uint16_t sws[4] = {s0, s1, s2, s3};
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t sw = sws[ib >> 1];
                    const int sh = 6 * (ib & 1);
                    const uint8_t sc0 = static_cast<uint8_t>((sw >> sh) & 7u);
                    const uint8_t sc1 = static_cast<uint8_t>((sw >> (sh + 3)) & 7u);
                    out.sc[ib] = static_cast<uint8_t>(sc0 | (sc1 << 4));
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t hb = qh[ib * 2 + (l >> 1)];
                        const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                                             ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                                      : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
                        const bool neg_d = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0;
                        const uint64_t gval = iqtab::iq1s_grid[idx];
                        for (int j = 0; j < 8; ++j) {
                            const int8_t gv = static_cast<int8_t>((gval >> (8 * j)) & 0xFFu);
                            q[l * 8 + j] = static_cast<uint8_t>((static_cast<int>(gv) + 1) * 2 + (neg_d ? 0 : 1));
                        }
                    }
                    pack_nibs_32(out.qs + ib * 16, q);
                }
            }
            return R4_KIND_IQ1M;
        }
        default: return -1;
    }
}

void rows_dot_r4_q8k_avx2(uint8_t kind, const CpuR4Blk* base, int nsb, int r0, int nrows,
                          const Q8KBlk* const* qx, int M, float* const* outs) {
    if (nsb <= 0 || nsb > 16) return;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        switch (mc) {
            case 1: plain::dispatch_r4_m<1>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
            case 2: plain::dispatch_r4_m<2>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
            case 3: plain::dispatch_r4_m<3>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
            default: plain::dispatch_r4_m<4>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
        }
    }
}

#if defined(NCX_CPUX_HAVE_AVXVNNI)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void rows_dot_r4_q8k_avxvnni(uint8_t kind, const CpuR4Blk* base, int nsb, int r0, int nrows,
                             const Q8KBlk* const* qx, int M, float* const* outs) {
    if (nsb <= 0 || nsb > 16) return;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = std::min(4, M - m0);
        switch (mc) {
            case 1: vnni::dispatch_r4_m<1>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
            case 2: vnni::dispatch_r4_m<2>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
            case 3: vnni::dispatch_r4_m<3>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
            default: vnni::dispatch_r4_m<4>(kind, base, nsb, r0, nrows, qx + m0, outs + m0); break;
        }
    }
}
#endif

void IqR4Cache::stop_builders() {
    if (!builders.empty()) {
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            q_stop = true;
            q_reqs.clear();
        }
        q_cv.notify_all();
        for (auto& th : builders) if (th.joinable()) th.join();
        builders.clear();
    }
}

void IqR4Cache::init(bool w1_on, size_t max_bytes, bool sync_mode, int n_builders) {
    clear();
    enable_w1 = w1_on && max_bytes > 0;
    sync_build = sync_mode;
    budget_bytes = max_bytes;
    if (enable_w1) w1_tab.reset(new W1Entry[CAP]());
    if (enable_w1 && !sync_build && n_builders > 0) {
        q_stop = false;
        for (int i = 0; i < n_builders; ++i) {
            builders.emplace_back([this]() {
                for (;;) {
                    BuildReq req;
                    {
                        std::unique_lock<std::mutex> lk(q_mtx);
                        q_cv.wait(lk, [this]() { return q_stop || !q_reqs.empty(); });
                        if (q_stop) return;
                        req = q_reqs.back();
                        q_reqs.pop_back();
                    }
                    W1Entry& e = w1_tab[req.slot];
                    const size_t need = static_cast<size_t>(req.rows) * static_cast<size_t>(req.nsb) * sizeof(CpuR4Blk);
                    CpuR4Blk* buf = alloc_r4_aligned(need);
                    if (buf) {
                        const int kind = repack_iq_to_r4_cpu(req.code, req.ptr, req.rows, req.nsb, buf);
                        if (kind >= 0) {
                            e.key = req.ptr;
                            e.code = req.code;
                            e.kind = static_cast<uint8_t>(kind);
                            e.blks = buf;
                            e.state.store(2, std::memory_order_release);
                            w1_builds.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        free_r4_aligned(buf);
                    }
                    used_bytes.fetch_sub(need, std::memory_order_relaxed);
                    e.state.store(3, std::memory_order_release);
                }
            });
        }
    }
}

void IqR4Cache::clear() {
    stop_builders();
    if (w1_tab) {
        for (size_t i = 0; i < CAP; ++i) {
            auto& e = w1_tab[i];
            if (e.blks) { free_r4_aligned(e.blks); e.blks = nullptr; }
            e.state.store(0, std::memory_order_relaxed);
            e.key = nullptr;
        }
    }
    used_bytes.store(0, std::memory_order_relaxed);
}

const CpuR4Blk* IqR4Cache::get_or_build_w1(int code, const uint8_t* ptr, int rows, int nsb, uint8_t& kind_out) {
    if (!enable_w1 || !w1_tab || code < DC_IQ1_M || code > DC_IQ3_S) return nullptr;
    const size_t idx0 = hash_ptr(ptr);
    for (int p = 0; p < 32; ++p) {
        const size_t slot = (idx0 + static_cast<size_t>(p)) & MASK;
        W1Entry& e = w1_tab[slot];
        const uint8_t st = e.state.load(std::memory_order_acquire);
        if (st == 2) {
            if (e.key == ptr && e.code == code) {
                kind_out = e.kind;
                w1_hits.fetch_add(1, std::memory_order_relaxed);
                return e.blks;
            }
            continue;
        }
        if (st == 1) return nullptr;
        if (st == 3) continue;
        const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(nsb) * sizeof(CpuR4Blk);
        const size_t prev = used_bytes.fetch_add(need, std::memory_order_relaxed);
        if (prev + need > budget_bytes) {
            used_bytes.fetch_sub(need, std::memory_order_relaxed);
            return nullptr;
        }
        uint8_t exp0 = 0;
        if (!e.state.compare_exchange_strong(exp0, 1, std::memory_order_acq_rel)) {
            used_bytes.fetch_sub(need, std::memory_order_relaxed);
            if (exp0 == 2 && e.key == ptr && e.code == code) {
                kind_out = e.kind;
                return e.blks;
            }
            return nullptr;
        }
        if (!sync_build && !builders.empty()) {
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (q_reqs.size() < 8192) {
                    q_reqs.push_back(BuildReq{code, ptr, rows, nsb, slot});
                } else {
                    used_bytes.fetch_sub(need, std::memory_order_relaxed);
                    e.state.store(0, std::memory_order_release);
                    return nullptr;
                }
            }
            q_cv.notify_one();
            return nullptr;
        }
        CpuR4Blk* buf = alloc_r4_aligned(need);
        if (!buf) {
            used_bytes.fetch_sub(need, std::memory_order_relaxed);
            e.state.store(3, std::memory_order_release);
            return nullptr;
        }
        const int kind = repack_iq_to_r4_cpu(code, ptr, rows, nsb, buf);
        if (kind < 0) {
            free_r4_aligned(buf);
            used_bytes.fetch_sub(need, std::memory_order_relaxed);
            e.state.store(3, std::memory_order_release);
            return nullptr;
        }
        e.key = ptr;
        e.code = code;
        e.kind = static_cast<uint8_t>(kind);
        e.blks = buf;
        e.state.store(2, std::memory_order_release);
        w1_builds.fetch_add(1, std::memory_order_relaxed);
        kind_out = e.kind;
        return buf;
    }
    return nullptr;
}

}  // namespace ncx::cpux
