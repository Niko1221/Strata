// The R9700 WMMA block scores and their top-k (qsa_block_select_lsa's default path on Linux, and qsa_block_scores_tc): every score a query reads must be written by the
// score kernel, whatever the scratch held before, and the ids must be the top cells of those scores.  Synthetic, no model.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
namespace k = strata::kernels;
static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "HIP: %s\n", cudaGetErrorString(e)); std::exit(2); } }
template <typename T> static T* dev(size_t n) { T* p = nullptr; ck(cudaMalloc((void**) &p, n * sizeof(T))); return p; }

int main() {
    if (!strata::core::r9700_pf_fast()) { std::puts("SKIP: needs the R9700 fast prompt path"); return 77; }
    const auto s = k::qsa_real_shapes();
    const int64_t nq = 1024, cap = k::qsa_selection_width(k::kTopkMaxCells, s), R = s.idx_block;
    int bad_cases = 0;
    for (const int64_t start : {3072ll, 29696ll, 53248ll, 98304ll}) {   // the batch's first position
        const int64_t active = (start + nq) / R + 1, mb = active + 64, ld = (active + 7) & ~7ll;
        std::mt19937 rng(7 + (unsigned) start);
        std::normal_distribution<float> nd(0.f, 0.2f);
        std::vector<float> pooled(mb * s.idx_dim), dead(s.idx_dim, 0.f), q(nq * s.idx_n_head * s.idx_dim);
        for (auto& v : pooled) v = nd(rng);
        for (auto& v : q) v = nd(rng);
        std::vector<int32_t> steps(nq * k::kStepCount);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t n = start + i + 1;
            int32_t* st = &steps[i * k::kStepCount];
            st[k::kStepPos] = (int32_t) (n - 1); st[k::kStepNKv] = (int32_t) n;
            st[k::kStepNBid] = (int32_t) (n / R); st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n, s);
        }
        float *dp = dev<float>(pooled.size()), *dd = dev<float>(dead.size()), *dq = dev<float>(q.size()), *sc = dev<float>(nq * mb);
        int32_t *ds = dev<int32_t>(steps.size()), *di = dev<int32_t>(nq * cap);
        ck(cudaMemcpy(dp, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice)); ck(cudaMemcpy(dd, dead.data(), dead.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice)); ck(cudaMemcpy(ds, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int32_t> ids0;
        std::vector<uint16_t> cut((size_t) nq, 0);   // each query's cut-off score, from the first (zeroed) run
        // What the scratch held before: zeros, FP16 NaN bits, negative values, then (0x100 + d) a negative value whose size lies d
        // histogram bins from the query's own cut-off: the case that makes the top-k count cells it does not emit.
        for (const int fill : {0x00, 0x7f, 0xbf, 0x100, 0x101, 0x102, 0x103}) {
            std::vector<uint16_t> was((size_t) (nq * ld), (uint16_t) (fill * 0x101));
            if (fill >= 0x100) for (int64_t i = 0; i < nq; ++i) std::fill_n(&was[i * ld], ld, (uint16_t) (0x8000 | ((((cut[i] >> 5) + (fill & 3)) << 5) | 1)));
            ck(cudaMemcpy(sc, was.data(), was.size() * 2, cudaMemcpyHostToDevice)); ck(cudaMemset(di, 0xff, (size_t) (nq * cap) * 4));
            if (!k::qsa_block_select_lsa(dp, dd, dq, ds, nq, mb, cap, s, di, nullptr, active, sc, (uint64_t) (nq * mb) * 4, active)) { std::puts("SKIP: path not taken"); return 77; }
            ck(cudaDeviceSynchronize());
            std::vector<uint16_t> h((size_t) (nq * ld)); std::vector<int32_t> ids((size_t) (nq * cap));
            ck(cudaMemcpy(h.data(), sc, h.size() * 2, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(ids.data(), di, ids.size() * 4, cudaMemcpyDeviceToHost));
            long unwritten = 0, rows = 0, short_rows = 0, outside = 0, wrong = 0; int64_t q0 = -1, b0 = -1;
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t n = start + i + 1, nb = n / R, w = steps[i * k::kStepCount + k::kStepWidth], tail = n - nb * R;
                const uint16_t* r = &h[i * ld]; long u = 0;
                if (fill) for (int64_t b = 0; b < nb + (tail > 0); ++b) if (r[b] == was[i * ld + b]) { if (q0 < 0) { q0 = i; b0 = b; } ++u; }
                unwritten += u; rows += u > 0;
                std::vector<std::pair<int, int64_t>> o; for (int64_t b = 0; b < nb + (tail > 0); ++b) o.push_back({-(int) r[b], b});
                std::sort(o.begin(), o.end());
                if (!fill) { int64_t c = 0; for (auto& e : o) if ((c += e.second < nb ? R : tail) >= w) { cut[i] = (uint16_t) -e.first; break; } }
                std::vector<int32_t> want, got(&ids[i * cap], &ids[i * cap] + w);
                for (auto& e : o) for (int64_t c = 0; c < (e.second < nb ? R : tail) && (int64_t) want.size() < w; ++c) want.push_back((int32_t) (e.second * R + c));
                long miss = 0; for (int32_t v : got) { miss += v == -1; outside += v < -1 || v >= n; }
                short_rows += miss > 0; std::sort(want.begin(), want.end()); std::sort(got.begin(), got.end()); wrong += want != got;
            }
            const bool bad = unwritten || short_rows || outside || wrong; bad_cases += bad;
            std::printf("%s start %6lld scratch %03x: scores never written %ld in %ld of %lld queries", bad ? "FAIL" : "PASS", (long long) start, fill, unwritten, rows, (long long) nq);
            if (q0 >= 0) std::printf(" (first: query %lld block %lld)", (long long) q0, (long long) b0);
            std::printf("; lists short %ld, ids outside %ld, lists not the top cells %ld\n", short_rows, outside, wrong);
        }
        // The FP32-score form of the same kernel (qsa_block_scores_tc, STRATA_R9700_Q4_PF_SELECT=2) and its own top-k.
        for (const int fill : {0x00, 0x7f, 0xbf}) {
            ck(cudaMemset(sc, fill, (size_t) (nq * mb) * 4)); ck(cudaMemset(di, 0xff, (size_t) (nq * cap) * 4));
            if (!k::qsa_block_scores_tc(dp, dd, dq, ds, nq, mb, s, sc, nullptr, active)) { std::puts("SKIP: FP32 path not taken"); break; }
            k::qsa_block_topk(sc, ds, nq, mb, cap, s, di, nullptr, active);
            ck(cudaDeviceSynchronize());
            std::vector<uint32_t> h((size_t) (nq * mb)); std::vector<int32_t> ids((size_t) (nq * cap));
            ck(cudaMemcpy(h.data(), sc, h.size() * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(ids.data(), di, ids.size() * 4, cudaMemcpyDeviceToHost));
            const uint32_t old = 0x01010101u * (uint32_t) fill;
            long unwritten = 0, rows = 0, outside = 0;
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t n = start + i + 1, nb = n / R, w = steps[i * k::kStepCount + k::kStepWidth]; long u = 0;
                if (fill) for (int64_t b = 0; b < nb + (n % R > 0); ++b) u += h[i * mb + b] == old;
                unwritten += u; rows += u > 0;
                for (int64_t j = 0; j < w; ++j) outside += ids[i * cap + j] < 0 || ids[i * cap + j] >= n;
            }
            if (!fill) ids0 = ids;
            const long differ = [&] { long d = 0; for (int64_t i = 0; i < nq; ++i) d += !std::equal(&ids[i * cap], &ids[i * cap] + cap, &ids0[i * cap]); return d; }();
            const bool bad = unwritten || outside || differ; bad_cases += bad;
            std::printf("%s start %6lld FP32 scores, scratch %03x: never written %ld in %ld of %lld queries; ids outside %ld, lists unlike the zeroed run %ld\n",
                        bad ? "FAIL" : "PASS", (long long) start, fill, unwritten, rows, (long long) nq, outside, differ);
        }
        for (void* p : {(void*) dp, (void*) dd, (void*) dq, (void*) sc, (void*) ds, (void*) di}) ck(cudaFree(p));
    }
    return bad_cases ? 1 : 0;
}
