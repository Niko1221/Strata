#include "bmg_gdn_residual.hpp"
#include "bmg_gdn_tiles.hpp"
#include "bmg_gdn_test_timing.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/sycl_queue.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace {
template <class T> void fill(sycl::queue& q, T* values, size_t n, uint32_t seed) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        uint32_t u = (uint32_t(id[0]) + seed) * 2654435761u;
        u ^= u >> 15;
        values[id] = T(float(int(u % 4001) - 2000) * 0.001f);
    });
}

template <class T> bool identical(sycl::queue& q, const T* a, const T* b, size_t count) {
    auto* mismatches = sycl::malloc_device<uint32_t>(1, q);
    q.fill(mismatches, 0u, 1);
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
         using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint16_t>;
         if (sycl::bit_cast<Bits>(a[id]) != sycl::bit_cast<Bits>(b[id]))
             sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                              sycl::access::address_space::global_space>(*mismatches)
                 .fetch_add(1);
     }).wait_and_throw();
    uint32_t count_bad;
    q.memcpy(&count_bad, mismatches, sizeof(count_bad)).wait_and_throw();
    bool ok = count_bad == 0;
    sycl::free(mismatches, q);
    return ok;
}

bool compare(sycl::queue& q, int rows, bool with_low, bool timing, bool routed=false) {
    constexpr int n = strata::core::kCompiledGeometry.n_embd, hc = strata::core::kCompiledGeometry.hc;
    const int stride = hc * n + (with_low ? 16 : 0);
    const size_t residual_count = size_t(rows) * hc * n, image_count = size_t(rows) * stride;
    auto allocate = [&](size_t count) { return sycl::malloc_device<float>(count, q); };
    auto image = [&] {
        auto* x = sycl::malloc_device<uint16_t>(image_count, q);
        q.fill(x, uint16_t(0x7155), image_count);
        return x;
    };
    float *r = allocate(residual_count), *reference = allocate(residual_count);
    float *bo = allocate(size_t(rows) * n), *w = allocate(hc * n), *inj = allocate(rows * (hc + 2));
    float *rs = allocate(rows * hc), *rs_ref = allocate(rows * hc);
    uint16_t *hi = image(), *hi_ref = image();
    uint16_t *lo = with_low ? image() : nullptr, *lo_ref = with_low ? image() : nullptr;
    fill(q, r, residual_count, 3);
    fill(q, bo, size_t(rows) * n, 4);
    fill(q, w, hc * n, 9);
    fill(q, inj, rows * (hc + 2), 13);
    q.memcpy(reference, r, residual_count * sizeof(float));
    constexpr int experts = 10;
    const size_t routed_rows = size_t(rows) * experts;
    int* slots = nullptr;
    float *dm = nullptr, *ws = nullptr, *shared = nullptr, *sg = nullptr;
    if (routed) {
        slots = sycl::malloc_device<int>(routed_rows, q);
        dm = allocate(routed_rows * n);
        shared = allocate(size_t(rows) * n);
        ws = allocate(routed_rows);
        sg = allocate(rows);
        fill(q, dm, routed_rows * n, 39);
        fill(q, shared, size_t(rows) * n, 42);
        fill(q, ws, routed_rows, 47);
        fill(q, sg, rows, 48);
        q.parallel_for(sycl::range<1>(routed_rows), [=](sycl::id<1> i) { slots[i] = int(routed_rows - 1 - i[0]); });
    }
    auto previous = [&] {
        if (routed) strata::prefill::moe_combine(dm, slots, ws, shared, sg, bo, rows, &q);
        strata::prefill::gr_write_norm_rs(reference, bo, inj, hc + 2, w, 1e-6f, rs_ref, hi_ref, rows, &q, lo_ref,
                                          stride);
    };
    auto tiled = [&] {
        if constexpr (n == 2560 && hc == 4) {
            if (routed) {
                strata::prefill::bmg_gdn_residual::write_norm<true, false, 10>(
                    q, r, nullptr, inj, hc + 2, w, 1e-6f, rs, hi, lo, rows, stride, {dm, slots, ws, shared, sg});
                return;
            }
        }
        strata::prefill::bmg_gdn_residual::write_norm<n>(q, r, bo, inj, hc + 2, w, 1e-6f, rs, hi, lo, rows, stride);
    };
    previous();
    tiled();
    bool ok = identical(q, r, reference, residual_count) && identical(q, rs, rs_ref, rows * hc) &&
              identical(q, hi, hi_ref, image_count) && (!with_low || identical(q, lo, lo_ref, image_count));
    if (ok && timing)
        gdn_test::measure(q, "residual", rows, previous, tiled);
    for (void* ptr : std::array<void*, 11>{r, reference, bo, w, inj, rs, rs_ref, hi, hi_ref, lo, lo_ref})
        if (ptr)
            sycl::free(ptr, q);
    if (routed) {
        for (void* ptr : std::array<void*, 5>{slots, dm, ws, shared, sg}) sycl::free(ptr, q);
        std::printf("combine %d rows low=%d against separate kernels: %s\n", rows, int(with_low), ok ? "PASS" : "FAIL");
    }
    return ok;
}
bool routed(sycl::queue& q, int rows, bool low) {
    constexpr int N = 2048, K = 8, HC = 4;
    const int stride = HC * N + 16;
    const size_t images = size_t(rows) * stride, elements = size_t(rows) * N;
    auto* dm = sycl::malloc_device<float>(elements * K, q);
    auto* slots = sycl::malloc_device<int>(rows*K,q);
    auto* w = sycl::malloc_device<float>(rows*K,q);
    auto* sh = sycl::malloc_device<float>(elements,q);
    auto* g = sycl::malloc_device<float>(rows,q);
    auto* norm = sycl::malloc_device<float>(N*HC,q);
    auto* inj = sycl::malloc_device<float>(rows*HC,q);
    auto* bo = sycl::malloc_device<float>(elements,q);
    fill(q,dm,elements*K,19); fill(q,w,rows*K,7); fill(q,sh,elements,5);
    fill(q,g,rows,2); fill(q,norm,N*HC,3); fill(q,inj,rows*HC,11);
    q.parallel_for(sycl::range<1>(rows*K),[=](sycl::id<1> i){slots[i]=int(rows*K-1-i[0]);});
    strata::prefill::moe_combine(dm,slots,w,sh,g,bo,rows,&q);
    using namespace strata::prefill::bmg_gdn_residual;
    WriteNorm dst[2]{};
    for (auto& d : dst) {
        d = {sycl::malloc_device<float>(elements*HC,q),inj,HC,norm,1e-6f,sycl::malloc_device<float>(rows*HC,q),
             sycl::malloc_device<uint16_t>(images,q),low ? sycl::malloc_device<uint16_t>(images,q) : nullptr,stride};
        fill(q,d.residual,elements*HC,17);
        q.fill(d.hi,uint16_t{0xbaba},images);
        if (low) q.fill(d.lo,uint16_t{0xbaba},images);
    }
    write_norm<N>(q,dst[0].residual,bo,inj,HC,norm,1e-6f,dst[0].scale,dst[0].hi,dst[0].lo,rows,stride);
    bool ok = combine_write_norm(q,dm,slots,w,sh,g,rows,dst[1]);
    ok &= identical(q,dst[0].residual,dst[1].residual,elements*HC) &&
          identical(q,dst[0].scale,dst[1].scale,rows*HC) &&
          identical(q,dst[0].hi,dst[1].hi,images) &&
          (!low || identical(q,dst[0].lo,dst[1].lo,images));
    for (auto& d : dst) {
        sycl::free(d.residual,q); sycl::free(d.scale,q); sycl::free(d.hi,q);
        if (d.lo) sycl::free(d.lo,q);
    }
    for (void* p : std::array<void*,8>{dm,slots,w,sh,g,norm,inj,bo}) sycl::free(p,q);
    return ok;
}
} // namespace

int main(int argc, char** argv) {
    auto& q = dpct::get_in_order_queue();
    if (!strata::prefill::use_bmg_gdn_tiles(q, 8192))
        return 77;
    if constexpr (strata::core::kCompiledGeometry.n_embd == 2048 && strata::core::kCompiledGeometry.hc == 4)
        if (!routed(q,31,false) || !routed(q,129,true)) return 1;
    if (argc == 2 && std::string_view(argv[1]) == "--routed")
        return compare(q, 513, false, false, true) && compare(q, 1025, true, false, true) ? 0 : 1;
    const bool timing = argc == 2 && std::string_view(argv[1]) == "--timing";
    for (int rows : {511, 512, 1024, 1025, 8192}) {
        if (!compare(q, rows, false, timing))
            return 1;
    }
    return compare(q, 511, true, false) && compare(q, 1025, true, false) ? 0 : 1;
}
