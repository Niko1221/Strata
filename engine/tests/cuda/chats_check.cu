// tests/cuda/chats_check.cu - the kernels of core/chats.hpp against what they replace, every output byte:
//   * gdn_step_groups_split8 + gdn_out_norm_rows (STRATA_CHATS_GDN) against gdn_step_norm_groups_q8, and the time of both in a linked graph;
//   * kv_copy_cells_q8 (STRATA_CHATS_CTX) against a copy made on the host.
// Not part of a build target: linked against the engine's libraries (t34/box/kernel_check.sh chats_check.cu).  Exit code 0: everything the same.
#include "strata/core/geometry.hpp"
#include "strata/kernels/chats_kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

template <typename T> static T* device(const std::vector<T>& h) {
    T* d = nullptr;
    OK(cudaMalloc(&d, h.size() * sizeof(T) + 256));
    OK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> static std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    OK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static bool state_step(cudaStream_t s) {
    constexpr auto g = strata::core::kCompiledGeometry;
    const int S = (int) g.ssm_state_size, HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = S * (2 * HK + HV), VD = S * HV, kMost = 32;
    const float eps = 1e-5f;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const size_t state_n = (size_t) S * S * HV;
    std::vector<float*> state;
    for (int c = 0; c < 8; ++c) {
        std::vector<float> h(state_n);
        for (float& x : h) x = 0.3f * normal(rng);
        for (size_t i = 0; i < 4096; ++i) h[rng() % state_n] = i % 3 == 0 ? 0.0f : i % 3 == 1 ? 1e-41f : 20.0f * normal(rng);   // zeros, denormals, large values
        state.push_back(device(h));
    }
    std::vector<float> hb((size_t) kMost * C), gate((size_t) kMost * HV), beta((size_t) kMost * HV), z((size_t) kMost * VD), gamma((size_t) S);
    for (float& x : hb) x = 0.1f * normal(rng);
    for (float& x : gate) x = -3.0f * u(rng);
    for (float& x : beta) x = u(rng);
    for (float& x : z) x = 2.0f * normal(rng);
    for (float& x : gamma) x = 0.5f + u(rng);
    float *d_h = device(hb), *d_gate = device(gate), *d_beta = device(beta), *d_z = device(z), *d_gamma = device(gamma);
    const size_t y_n = (size_t) kMost * VD, xq_n = y_n / 32 * 36;
    float* d_y = nullptr;
    uint8_t* d_xq = nullptr;
    OK(cudaMalloc(&d_y, y_n * 4));
    OK(cudaMalloc(&d_xq, xq_n));
    if (!gdn_step_groups_split8_ok()) { std::printf("the card does not run the state step in small blocks\n"); return false; }

    auto run = [&](int k, const GdnGroups& gr, int rows) {
        if (k == 0) gdn_step_norm_groups_q8(gr, d_h, C, d_gate, d_beta, d_z, d_gamma, eps, d_y, HK, HV, false, s, false, d_xq);
        else {
            gdn_step_groups_split8(gr, d_h, C, d_gate, d_beta, d_y, HK, HV, s);
            gdn_out_norm_rows(d_z, d_gamma, eps, d_y, HV, rows, d_xq, s);
        }
    };
    const std::vector<std::vector<int>> layouts = {{2, 2}, {4, 4}, {1, 3}, {2, 2, 2, 2}, {4, 4, 4, 4}, {3, 3, 3, 3}, {4, 1, 2, 3}, {8, 1}, {8, 8}, {8, 8, 8, 8}, {2, 2, 2, 2, 2, 2, 2, 2}, {4, 4, 4, 4, 4, 4, 4, 4}};
    bool all = true;
    std::printf("state step of several chats: rows a chat | bytes | us before, us now (linked, 32 in a row)\n");
    for (const auto& l : layouts) {
        GdnGroups gr;
        int rows = 0;
        for (size_t c = 0; c < l.size(); ++c) { gr.state[gr.n] = state[c]; gr.first[gr.n] = rows; gr.ntok[gr.n++] = l[c]; rows += l[c]; }
        std::vector<float> y[2];
        std::vector<uint8_t> xq[2];
        int unstable = 0;
        double us[2] = {};
        for (int k = 0; k < 2; ++k) {
            for (int rep = 0; rep < (k ? 20 : 1); ++rep) {
                OK(cudaMemsetAsync(d_y, 0xff, y_n * 4, s));
                OK(cudaMemsetAsync(d_xq, 0xff, xq_n, s));
                run(k, gr, rows);
                OK(cudaStreamSynchronize(s));
                auto a = host(d_y, y_n);
                auto b = host(d_xq, xq_n);
                if (rep == 0) { y[k] = std::move(a); xq[k] = std::move(b); }
                else unstable += std::memcmp(a.data(), y[k].data(), y_n * 4) != 0 || b != xq[k];
            }
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            pdl_scope() = pdl_supported();
            for (int i = 0; i < 32; ++i) run(k, gr, rows);
            pdl_scope() = false;
            OK(cudaStreamEndCapture(s, &graph));
            OK(cudaGraphInstantiate(&exec, graph, 0));
            cudaEvent_t e0, e1;
            OK(cudaEventCreate(&e0));
            OK(cudaEventCreate(&e1));
            std::vector<float> ms;
            for (int r = 0; r < 12; ++r) {
                OK(cudaEventRecord(e0, s));
                OK(cudaGraphLaunch(exec, s));
                OK(cudaEventRecord(e1, s));
                OK(cudaEventSynchronize(e1));
                float m = 0;
                OK(cudaEventElapsedTime(&m, e0, e1));
                ms.push_back(m);
            }
            std::sort(ms.begin(), ms.end());
            us[k] = ms[ms.size() / 2] * 1000.0 / 32;
            auto linked = host(d_y, y_n);   // the graph's last result, too
            unstable += std::memcmp(linked.data(), y[k].data(), y_n * 4) != 0;
            OK(cudaGraphExecDestroy(exec));
            OK(cudaGraphDestroy(graph));
            OK(cudaEventDestroy(e0));
            OK(cudaEventDestroy(e1));
        }
        size_t dy = 0, dq = 0;
        for (size_t i = 0; i < y_n; ++i) dy += std::memcmp(&y[0][i], &y[1][i], 4) != 0;
        for (size_t i = 0; i < xq_n; ++i) dq += xq[0][i] != xq[1][i];
        std::string name;
        for (int r : l) name += (name.empty() ? "" : " ") + std::to_string(r);
        const bool same = dy == 0 && dq == 0 && unstable == 0;
        all = all && same;
        std::printf("  %-18s %s | %6.2f %6.2f", name.c_str(), same ? "same" : "DIFFER", us[0], us[1]);
        if (!same) std::printf("   (%zu outputs, %zu bytes of the q8_1 image, %d unstable runs)", dy, dq, unstable);
        std::printf("\n");
        std::fflush(stdout);
    }
    return all;
}

static bool cell_copy(cudaStream_t s) {
    const int heads = (int) strata::core::kCompiledGeometry.n_head_kv, dim = (int) strata::core::kCompiledGeometry.head_dim, page = 16, gr = dim / KV_Q8_GROUP;
    std::mt19937 rng(5);
    const int64_t cells_a = 4096, pages_a = cells_a / page, slots_b = 36;   // a: all cells, its pages shuffled; b: a ring of 36 pages
    struct Side { std::vector<int8_t> k, v; std::vector<uint16_t> ks, vs; std::vector<int32_t> table; KvQ8Pools d; };
    auto make = [&](int64_t phys_pages, int64_t log_pages, bool ring) {
        Side x;
        const size_t rows = (size_t) phys_pages * heads * page;
        x.k.resize(rows * dim); x.v.resize(rows * dim); x.ks.resize(rows * gr); x.vs.resize(rows * gr); x.table.resize((size_t) log_pages);
        for (auto& c : x.k) c = (int8_t) rng();
        for (auto& c : x.v) c = (int8_t) rng();
        for (auto& c : x.ks) c = (uint16_t) rng();
        for (auto& c : x.vs) c = (uint16_t) rng();
        for (int64_t i = 0; i < log_pages; ++i) x.table[(size_t) i] = (int32_t) (ring ? i % phys_pages : i);
        if (!ring) std::shuffle(x.table.begin(), x.table.end(), rng);
        x.d = {device(x.k), device(x.v), device(x.ks), device(x.vs), device(x.table)};
        return x;
    };
    Side a = make(pages_a, pages_a, false), b = make(slots_b, pages_a, true);
    bool all = true;
    for (const auto& [from, n] : std::vector<std::pair<int64_t, int64_t>>{{0, 5}, {100, 500}, {3001, 512}, {777, 1}, {4096 - 512, 512}}) {
        kv_copy_cells_q8(a.d, b.d, from, n, heads, dim, page, s);
        OK(cudaStreamSynchronize(s));
        for (int64_t c = from; c < from + n; ++c)
            for (int h = 0; h < heads; ++h) {
                const size_t ra = ((size_t) a.table[(size_t) (c / page)] * heads + h) * page + c % page, rb = ((size_t) b.table[(size_t) (c / page)] * heads + h) * page + c % page;
                std::memcpy(&b.k[rb * dim], &a.k[ra * dim], (size_t) dim);
                std::memcpy(&b.v[rb * dim], &a.v[ra * dim], (size_t) dim);
                std::memcpy(&b.ks[rb * gr], &a.ks[ra * gr], (size_t) gr * 2);
                std::memcpy(&b.vs[rb * gr], &a.vs[ra * gr], (size_t) gr * 2);
            }
        const bool same = host(b.d.k_q, b.k.size()) == b.k && host(b.d.v_q, b.v.size()) == b.v && host(b.d.k_scale, b.ks.size()) == b.ks && host(b.d.v_scale, b.vs.size()) == b.vs;
        std::printf("draft K/V, cells %lld to %lld: %s\n", (long long) from, (long long) (from + n - 1), same ? "same" : "DIFFER");
        all = all && same;
    }
    return all;
}

int main() {
    cudaStream_t s;
    OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const bool a = state_step(s), b = cell_copy(s);
    std::printf(a && b ? "EVERY BYTE THE SAME\n" : "THERE ARE DIFFERENCES\n");
    return a && b ? 0 : 1;
}
