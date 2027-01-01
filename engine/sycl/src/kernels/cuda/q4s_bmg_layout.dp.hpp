// In-place Q4S panel layout. Included by q4s_expert.dp.cpp after its native helpers.
#pragma once

namespace strata::kernels::q4s_bmg {

template<bool GateUp, class F> inline void dispatch_code(int code, F&& f) {
    switch (code) {
    case 3:
        f(std::integral_constant<int, 3>());
        break;
    case 4:
        f(std::integral_constant<int, 4>());
        break;
    case 5:
        if constexpr (!GateUp) f(std::integral_constant<int, 5>());
        break;
    case 7:
        f(std::integral_constant<int, 7>());
        break;
    default:
        break;
    }
}

// A matrix is a sequence of 16-column panels. Only the order of its code
// words and per-superblock scale bytes changes. No supplemental storage.

template<int Code> struct Panel {
    static constexpr int low_bits = Code == 3 || Code == 7 ? 2 : 4;
    static constexpr int words = low_bits * 2 + (Code == 3 || Code == 5 ? 2 : 0);
    static const uint32_t* base(const uint8_t* data, int tile, int inner) {
        return reinterpret_cast<const uint32_t*>(data + size_t(tile) * (inner / 256) * 16 * q4s_sb_bytes(Code));
    }
};

// Each exchange is its own inverse. This is the scalar counterpart of
// the CPU stager's shuffle, including the separate high-bit plane.
template<int Shift, uint32_t Mask> static inline uint32_t stagger_word(uint32_t x) {
    uint32_t t = ((x >> Shift) ^ x) & Mask;
    return x ^ t ^ (t << Shift);
}
template<bool Restore> static inline uint32_t reorder_pairs(uint32_t x, int bits) {
    if constexpr (Restore) {
        x = stagger_word<8, 0x0000ff00u>(x);
        x = stagger_word<4, 0x00f000f0u>(x);
        if (bits < 4) x = stagger_word<2, 0x0c0c0c0cu>(x);
        if (bits == 1) x = stagger_word<1, 0x22222222u>(x);
    } else {
        if (bits == 1) x = stagger_word<1, 0x22222222u>(x);
        if (bits < 4) x = stagger_word<2, 0x0c0c0c0cu>(x);
        x = stagger_word<4, 0x00f000f0u>(x);
        x = stagger_word<8, 0x0000ff00u>(x);
    }
    return x;
}
// A staging slot can hold either a native or a panelled blob after a cache
// replacement. Convert each tile in place if the header disagrees with
// the next consumer. A work-group owns a tile until the write is complete.
template<bool Down, bool Restore, int threads, int Batch>
inline void transform_matrix(sycl::queue& q, const uint8_t* const* ptr, int n) {
    constexpr int K = Down ? 512 : 2048;
    constexpr int D = Down ? 2048 : 1024, tiles = D / 16;
    constexpr int groups = tiles / Batch;
    static_assert(tiles % Batch == 0);
    constexpr int limit = Down ? 166 : 134;
    constexpr int lmem = 16 * (K / 256) * limit;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> local(lmem / 4, h);
        h.parallel_for(sycl::nd_range<1>{size_t(n) * groups * threads, threads},
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           const int b = it.get_group_linear_id(), g = b / groups, tid = it.get_local_linear_id();
                           auto* slab = const_cast<uint8_t*>(ptr[g]);
                           if (!slab) return;
                           auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(slab);
                           if (bool(hdr->flags & panel_flag) != Restore) return;
                           const int code = Down ? hdr->dn_code : hdr->gu_code;
                           auto* base = slab + kQ4sHeaderBytes + (Down ? hdr->dn_off : hdr->gu_off);
                           auto* scratch = local.template get_multi_ptr<sycl::access::decorated::no>().get();
                           dispatch_code<!Down>(code, [&](auto cc) {
                               constexpr int C = decltype(cc)::value;
                               using Layout = Panel<C>;
                               constexpr int B = q4s_sb_bytes(C), L = Layout::low_bits;
                               constexpr int words = 16 * (K / 256) * B / 4;
#pragma unroll 1
                               for (int tile = b % groups; tile < tiles; tile += groups) {
                                   auto* panel = reinterpret_cast<uint32_t*>(base) + tile * words;
                                   auto* meta = panel + 16 * (K / 64) * Layout::words;
                                   if constexpr (!Restore) {
#pragma unroll
                                       for (int x = tid; x < words / 4; x += threads) {
                                           reinterpret_cast<sycl::uint4*>(scratch)[x] =
                                               reinterpret_cast<sycl::uint4*>(panel)[x];
                                       }
                                       it.barrier(sycl::access::fence_space::global_and_local);
                                   }
                                   auto* halfwords = reinterpret_cast<uint16_t*>(scratch);
#pragma unroll
                                   for (int x = tid; x < (K / 64) * 16; x += threads) {
                                       const int k = x / 16, c = x % 16;
                                       auto* block = halfwords + (c * (K / 256) + k / 4) * (B / 2);
                                       if (!(k % 4)) {
                                           const int i = (k / 4) * 16 + c;
                                           if constexpr (!Restore) {
                                               reinterpret_cast<uint16_t*>(meta)[i] = block[0];
                                               meta[(K / 256) * 8 + i] = block[1] | (unsigned(block[2]) << 16);
                                           } else {
                                               block[0] = reinterpret_cast<uint16_t*>(meta)[i];
                                               const unsigned sc = meta[(K / 256) * 8 + i];
                                               block[1] = uint16_t(sc);
                                               block[2] = uint16_t(sc >> 16);
                                           }
                                       }
#pragma unroll
                                       for (int j = 0; j < Layout::words; ++j) {
                                           auto* d = j < L * 2 ? block + 3 + L * 4 * (k % 4) + j * 2
                                                               : block + 3 + 16 * L + (k % 4) * 4 + (j - L * 2) * 2;
                                           int idx = j < L * 2 ? (k * L * 2 + j) * 16 + c
                                                               : ((K / 64) * (2 * L) + k * 2 + j - L * 2) * 16 + c;
                                           if constexpr (C == 7) {
                                               auto* p = block + 3 + 8 * (k % 4) + j;
                                               if constexpr (Restore) {
                                                   auto u = panel[idx];
                                                   p[0] = uint16_t(u);
                                                   p[4] = uint16_t(u >> 16);
                                               } else
                                                   panel[idx] = p[0] | (unsigned(p[4]) << 16);
                                           } else {
                                               int n = j < L * 2 ? L : 1;
                                               if constexpr (Restore) {
                                                   auto u = reorder_pairs<true>(panel[idx], n);
                                                   d[0] = uint16_t(u);
                                                   d[1] = uint16_t(u >> 16);
                                               } else
                                                   panel[idx] = reorder_pairs<false>(d[0] | (unsigned(d[1]) << 16), n);
                                           }
                                       }
                                   }
                                   if constexpr (Restore) {
                                       it.barrier(sycl::access::fence_space::global_and_local);
#pragma unroll
                                       for (int x = tid; x < words / 4; x += threads) {
                                           reinterpret_cast<sycl::uint4*>(panel)[x] =
                                               reinterpret_cast<sycl::uint4*>(scratch)[x];
                                       }
                                   }
                                   if constexpr (Batch > 1) it.barrier(sycl::access::fence_space::global_and_local);
                               }
                           });
                       });
    });
}

template<bool Restore> void prepare_panels(sycl::queue& q, const uint8_t* const* ptr, int n) {
    // Most consumers already have the right format. Check once for
    // eight tiles on the hot path. Restore is the rare scalar fallback.
    constexpr int batch = Restore ? 1 : 8;
    transform_matrix<false, Restore, 256, batch>(q, ptr, n);
    transform_matrix<true, Restore, 128, batch>(q, ptr, n);
    // The in-order queue publishes the header only after both matrices.
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> j) {
        if (auto* h = reinterpret_cast<Q4sBlobHeader*>(const_cast<uint8_t*>(ptr[j[0]]))) {
            if (bool(h->flags & panel_flag) == Restore) h->flags ^= panel_flag;
        }
    });
}

}  // namespace strata::kernels::q4s_bmg
