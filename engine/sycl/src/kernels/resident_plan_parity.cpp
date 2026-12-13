// src/kernels/resident_plan_parity.cpp - the verify window's device-built expert plan (#783 PR-e: the parallel
// grouping and the prefix scan that replaced thread 0's serial pass) against a host replay of its contract:
// distinct experts in routing order, each with its entries ascending, `ptr[g]` = the expert's slot, counts / start /
// dst / tok / start2 in the host pool's layout.
//
// n = 1..80 entries (a window of up to kVerifyMaxT tokens x 10 experts), ids drawn from pools of 3..512 experts so
// duplicates run from "every entry the same expert" to "all distinct", with and without a slot table (`slot_off`).
// Both modes are run: with a `skip` word (ring when the plan was built, 0 when an expert was not resident - and
// then the plan is untouched) and without one (the all-resident graph: a non-resident expert gives an empty plan and
// sets *plan_err).
// Every word of the plan the host pool would read is compared with memcmp. GPU, synthetic, no model.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_router.hpp"
#include "../qwen4_bmg.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(dpct::err0 e, const char *w) {
}
float route_score(int scenario, int token, int expert) {
    switch (scenario) {
        case 0: return 0.f;
        case 1: return float(((expert + token) * 23) % 61);
        case 2: return float(expert % 32 == token);
        case 3: return float((expert + 256 - 8 * token) % 256);
        case 4: return float((expert * (token + 1) + 17 * token) % 11) * 1.e-5f;
        case 5: return expert < 8 ? float((expert + token) % 8) : -100.f;
        // All eight winners come from the same softmax column.
        case 6: return expert % 32 == token + 5 ? float(expert / 32) : -40.f;
        // Seven slots tie after probability underflow.
        case 7: return expert == 255 - token ? 100.f : -100.f;
        // Near ties can become exact ties after FP32 normalization.
        default: return float((expert * 47 + token * 83) % 257 - 128) * 0x1p-29f;
    }
}

// The fused launch must leave every word exactly as the existing two launches do,
// including the unused tail of larger verification windows and the missing-slot error.
bool qwen4_route_plan(sycl::queue& q) {
    if (!strata::qwen4_bmg::verify(q.get_device())) return true;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);
    struct Result {
        alignas(8) int32_t plan[640];
        int32_t ids[64];
        float weights[64];
        uint32_t error;
    };
    struct Fixture {
        Result separate, fused;
        float logits[8 * 256];
        int32_t residency[256];
        unsigned long long offsets[256];
        uint8_t cache[256 * 64];
    };
    auto* f = sycl::malloc_shared<Fixture>(1, q);
    if (!f) return false;
    bool ok = true;
    for (int rows = 1; rows <= 8; ++rows) {
        for (int distribution = 0; distribution < 9; ++distribution) {
            // Exercise odd and padded capacities in addition to the tight plan.
            const int capacity = distribution == 6 ? rows * 8 + 1 : (rows % 2 ? rows * 8 : 64);
            for (bool missing : {false, true}) {
                std::memset(&f->separate, 0xab, sizeof(Result));
                f->separate.error = 0;
                f->fused = f->separate;
                for (int i = 0; i < 256; ++i) {
                    for (int row = 0; row < rows; ++row)
                        f->logits[256 * row + i] = route_score(distribution, row, i);
                    const bool absent = distribution < 5 || (distribution == 5 && i == 7);
                    f->residency[i] = missing && absent ? -1 : (i * 37 + 11) % 256;
                    f->offsets[i] = (255 - i) * 64;
                }
                const auto* offsets = distribution == 1 ? nullptr : f->offsets;
                auto& a = f->separate;
                k::native_router_topk(f->logits, a.ids, a.weights, 256, 8, rows, &q);
                if (missing && distribution >= 6) {
                    q.wait_and_throw();
                    f->residency[a.ids[rows * 8 - 1]] = -1;
                }
                k::resident_plan(a.ids, rows * 8, 8, f->residency, 256, f->cache, offsets, 64,
                                 a.plan, capacity, nullptr, 0, &q, &a.error);
                auto& b = f->fused;
                k::Qwen4RoutePlan plan{f->residency, f->cache, offsets, 64, b.plan, capacity, &b.error};
                if (rows == 1) k::native_router_plan_one(f->logits, b.ids, b.weights, plan, &q);
                else k::native_router_plan_many(f->logits, b.ids, b.weights, rows, plan, &q);
                q.wait_and_throw();
                if (std::memcmp(a.plan, b.plan, sizeof(a.plan)) || std::memcmp(a.ids, b.ids, sizeof(a.ids)) ||
                    std::memcmp(a.weights, b.weights, sizeof(a.weights)) || a.error != b.error ||
                    b.error != unsigned(missing)) {
                    std::fprintf(stderr, "Qwen4 fused route/plan mismatch: rows=%d logits=%d missing=%d\n",
                                 rows, distribution, int(missing));
                    ok = false;
                }
            }
        }
    }
    sycl::free(f, q);
    return ok;
}
}  // namespace

int main() {
    const int K = 10, NE = 512;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    std::mt19937 rng(783);
    const long long blob = 1337;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced

    int32_t *d_ids, *d_res, *d_plan;
    unsigned long long* d_off;
    uint32_t* d_skip;
    ck(DPCT_CHECK_ERROR(d_ids = (int32_t *)sycl::malloc_device(
                            128 * 4, dpct::get_in_order_queue())),
       "ids");
    ck(DPCT_CHECK_ERROR(d_res = (int32_t *)sycl::malloc_device(
                            NE * 4, dpct::get_in_order_queue())),
       "res");
    ck(DPCT_CHECK_ERROR(d_off = (unsigned long long *)sycl::malloc_device(
                            1024 * 8, dpct::get_in_order_queue())),
       "off");
    ck(DPCT_CHECK_ERROR(d_plan = (int32_t *)sycl::malloc_device(
                            plan_words * 4, dpct::get_in_order_queue())),
       "plan");
    ck(DPCT_CHECK_ERROR(d_skip = (uint32_t *)sycl::malloc_device(
                            4, dpct::get_in_order_queue())),
       "skip");
    uint32_t* d_err = nullptr;
    ck(DPCT_CHECK_ERROR(d_err = (uint32_t *)sycl::malloc_device(
                            4, dpct::get_in_order_queue())),
       "err");

    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;      // distinct slots, not the identity
    std::vector<unsigned long long> off(1024);
    for (int s = 0; s < 1024; ++s) off[s] = (unsigned long long) s * 4096 + (s % 7) * 64;
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming
    in the original code the source host memory is pageable memory. If the
    memory is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    ck(DPCT_CHECK_ERROR(
           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_res, res.data(), NE * 4).wait()),
       "res");
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming
    in the original code the source host memory is pageable memory. If the
    memory is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    ck(DPCT_CHECK_ERROR(
           (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_off, off.data(), 1024 * 8).wait()),
       "off");

    int cases = 0, bad = 0;
    for (int n = 1; n <= 80; ++n) {
        for (int variant = 0; variant < 4; ++variant) {
            const int pool = variant == 0 ? 3 : (variant == 1 ? 12 : (variant == 2 ? 40 : 512));
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) ((rng() % pool) * (512 / pool));
            const bool use_off = (n + variant) % 2 == 1;
            /*
            DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
            assuming in the original code the source host memory is pageable
            memory. If the memory is not pageable, call wait() on event return
            by memcpy API to ensure synchronization behavior.
            */
            ck(DPCT_CHECK_ERROR(
                   (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_ids, ids.data(), n * 4).wait()),
               "ids");

            // host replay
            std::vector<int32_t> counts = {0, n, 0}, start, dst(n), tok(n);
            std::vector<unsigned long long> ptr;
            std::vector<int> first_seen;     // group -> expert
            for (int i = 0; i < n; ++i) {
                int g = -1;
                for (size_t q = 0; q < first_seen.size(); ++q)
                    if (first_seen[q] == ids[i]) g = (int) q;
                if (g < 0) { first_seen.push_back(ids[i]); g = (int) first_seen.size() - 1; }
            }
            const int groups = (int) first_seen.size();
            counts[0] = groups;
            start.assign(groups + 1, 0);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr.push_back((unsigned long long) (uintptr_t) cache_base +
                              (use_off ? off[res[first_seen[g]]] : (unsigned long long) res[first_seen[g]] * (unsigned long long) blob));
                for (int i = 0; i < n; ++i)
                    if (ids[i] == first_seen[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = n;

            for (int mode = 0; mode < 2; ++mode) {   // 0: general kernel with a skip word, 1: all resident
                ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                        .memset(d_plan, 0xAB, plan_words * 4)
                                        .wait()),
                   "fill");
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(d_skip, 0, 4).wait()),
                   "skip0");
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(d_err, 0, 4).wait()),
                   "err0");
                k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx,
                                 mode == 0 ? d_skip : nullptr, 7u, nullptr, d_err);
                ck(DPCT_CHECK_ERROR(
                       dpct::get_current_device().queues_wait_and_throw()),
                   "sync");
                std::vector<int32_t> plan(plan_words);
                ck(DPCT_CHECK_ERROR(
                       (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                           .memcpy(plan.data(), d_plan, plan_words * 4)
                           .wait()),
                   "plan");
                uint32_t skip = 0;
                ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                        .memcpy(&skip, d_skip, 4)
                                        .wait()),
                   "skipr");
                bool ok = mode == 1 || skip == 7u;
                ok = ok && std::memcmp(plan.data(), counts.data(), 3 * 4) == 0;
                ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
                const int32_t* pdst = plan.data() + 4 + capx + 1;
                ok = ok && std::memcmp(pdst, dst.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
                ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == n;
                ++cases;
                if (!ok) {
                    std::printf("    *** n=%d pool=%d %s %s: the plan differs from the host replay ***\n", n, pool,
                                use_off ? "slot_off" : "blob", mode ? "all_resident" : "general");
                    ++bad;
                }
            }
        }
    }

    // a routed expert that is not resident: the general kernel leaves the plan alone and zeroes *skip
    {
        std::vector<int32_t> res2 = res;
        res2[5] = -1;
        /*
        DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
        assuming in the original code the source host memory is pageable memory.
        If the memory is not pageable, call wait() on event return by memcpy API
        to ensure synchronization behavior.
        */
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_res, res2.data(), NE * 4).wait()),
           "res2");
        const int32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        /*
        DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
        assuming in the original code the source host memory is pageable memory.
        If the memory is not pageable, call wait() on event return by memcpy API
        to ensure synchronization behavior.
        */
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_ids, ids, sizeof ids).wait()),
           "ids");
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memset(d_plan, 0xAB, plan_words * 4)
                                .wait()),
           "fill");
        const uint32_t seven = 7;
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_skip, &seven, 4).wait()),
           "skip7");
        k::resident_plan(d_ids, 10, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip, 7u, nullptr, d_err);
        ck(DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()),
           "sync");
        std::vector<int32_t> plan(plan_words);
        ck(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(plan.data(), d_plan, plan_words * 4)
                                .wait()),
           "plan");
        uint32_t skip = 99;
        ck(DPCT_CHECK_ERROR(
               (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(&skip, d_skip, 4).wait()),
           "skipr");
        bool untouched = true;
        for (int32_t w : plan) untouched = untouched && (uint32_t) w == 0xABABABABu;
        ++cases;
        if (skip != 0 || !untouched) {
            std::printf("    *** a non-resident expert: skip=%u untouched=%d (want 0 / 1) ***\n", skip, (int) untouched);
            ++bad;
        }
    }

    std::printf("resident_plan: %d cases, %d failures\n", cases, bad);
    if (bad || !qwen4_route_plan(dpct::get_in_order_queue())) return 1;
    std::printf("resident_plan_parity OK\n");
    return 0;
}
