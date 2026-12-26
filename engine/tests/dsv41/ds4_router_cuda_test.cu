// Compare a resident 384-expert window to route_publish + moe_win_group, with and without
// the lead device's mailbox. No model or multi-GPU setup required.
#include "ds4_kernels.cuh"
#include "strata/dsv41/moe_win.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>

using namespace strata::ds4;
namespace gf = strata::dsv41k::glmf;

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Input {
    float logits[6][kRouteLogitStride], bias[384];
    unsigned long long table[384];
};
struct Output {
    int ids[48], entries[48], starts[49], count;
    float weights[48];
    unsigned long long grouped[48], plan[48];
    Req req;
};

void make_case(Input& in, int test, std::mt19937& rng) {
    for (auto& row : in.logits)
        for (float& v : row) v = test <= 2 ? 0.f : (int(rng() % 65536) - 32768) / 2048.f;
    for (int i = 0; i < 384; ++i) {
        in.table[i] = 65536ull * (384 - i);
        in.bias[i] = (int(rng() % 65536) - 32768) / 65536.f;
        switch (test) {
            case 0: in.bias[i] = 0.f; break;
            case 1: in.bias[i] = i % 23 == 0 ? 4.f : 0.f; break;
            case 2: in.bias[i] = i % 13 == 0 ? INFINITY : -0.f; break;
            case 3: in.bias[i] = NAN; break;
            case 4: for (auto& row : in.logits) row[i] = NAN; break;
            case 5: in.bias[i] = -INFINITY; break;
            case 6: in.bias[i] = -FLT_MAX; break;
            case 7: if (i % 5 == 0) in.bias[i] = NAN; break;
            case 8: if (i < 6) in.bias[i] = 100.f - i * 10.f; break;
            case 9: // All distinct, including the second warp's entries for T = 6.
                for (int t = 0; t < 6; ++t) in.logits[t][i] = i / 6 == t ? 100.f : -100.f;
                break;
        }
    }
}
}  // namespace

int main() {
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !devices)) {
        std::puts("SKIP: CUDA device unavailable");
        return 77;
    }
    check(status);
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    Input in{}, *d;
    Output* out;
    check(cudaMalloc(&d, sizeof(Input)));
    check(cudaMalloc(&out, sizeof(Output)));
    Req *host, *mapped;
    check(cudaHostAlloc(&host, sizeof(Req), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&mapped, host, 0));
    auto ref = std::make_unique<Output>(), actual = std::make_unique<Output>();
    std::mt19937 rng(26017);
    int cases = 0;
    for (int rows = 1; rows <= 7; ++rows) {
        // Compare followers, device mailboxes and the mapped host mailbox used by the service.
        for (int lead = 0; lead <= 2; ++lead) {
            Req* req = lead ? &out->req : nullptr;
            auto fused = [&] {
                return route_window384(&d->logits[0][0], d->bias, rows, 2.5f, d->table, out->ids, out->weights,
                                       out->plan, out->grouped, out->starts, out->entries, &out->count,
                                       lead == 2 ? mapped : req, 42, 3, 2, s);
            };
            if (rows == 1 || rows == 7) {
                if (fused()) return 1;
                continue;
            }
            gf::MoeWin m;
            m.plan_ptr = out->plan;
            m.grp_ptr = out->grouped;
            m.grp_start = out->starts;
            m.grp_ent = out->entries;
            m.n_groups = &out->count;
            m.T = rows;
            m.k = 6;
            auto read = [&](Output* dst) {
                check(cudaMemcpyAsync(dst, out, sizeof(Output), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                return router_nonfinite_take(s);
            };
            for (int test = 0; test < 36; ++test) {
                make_case(in, test, rng);
                check(cudaMemcpyAsync(d, &in, sizeof(in), cudaMemcpyHostToDevice, s));
                check(cudaMemsetAsync(out, 0, sizeof(Output), s));
                route_publish(&d->logits[0][0], d->bias, 384, 6, rows, 2.5f, d->table, nullptr, 5120, out->ids,
                              out->weights, out->plan, req, 42, s, nullptr, 0, 3, 2);
                gf::moe_win_group(m, s);
                const bool bad = read(ref.get());
                check(cudaMemsetAsync(out, 0, sizeof(Output), s));
                if (lead == 2) std::memset(host, 0, sizeof(Req));
                if (!fused()) return 1;
                check(cudaGetLastError());
                const bool fused_bad = read(actual.get());
                if (lead == 2) actual->req = *host;
                if (fused_bad != bad || std::memcmp(ref.get(), actual.get(), sizeof(Output)) != 0) {
                    std::fprintf(stderr, "FAIL rows=%d lead=%d case=%d groups=%d vs %d\n", rows, lead, test,
                                 ref->count, actual->count);
                    return 1;
                }
                ++cases;
            }
        }
    }
    check(cudaFree(d));
    check(cudaFree(out));
    check(cudaFreeHost(host));
    check(cudaStreamDestroy(s));
    std::printf("PASS: %d resident router cases\n", cases);
}
