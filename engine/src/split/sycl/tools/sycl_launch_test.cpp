// sycl_launch_test: the engine's own launchers of the quantized products on one card, against the quant layer: random weights of every decode format
// (Q8_0, Q4_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S), the activation rows quantized by the engine's own quantize_q8_1.
//   moe_gate_up_big : the prompt path's expert products (BigJobs: a job is rows of one expert), all eleven formats;
//   mmvq            : the decode matrix x vectors (Jobs), the five formats the engine's dense / shared path reads (Q8_0, Q4_K, Q5_K, Q5_1, Q6_K).
// The expectation is strata::quant::dequant_row of each weight row dotted with the activation values the card's quantizer produced (float64); the bound
// is relative to the sum of the absolute terms.  This is the check of the lane splits, the job indexing and the row strides of the kernels, which
// sycl_qdot_test.cpp (the dots alone) does not see.  Exit 0 when every case passes.
#include "qdot.dp.hpp"
#include "kernels.hpp"
#include "model.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

using namespace fnx;

namespace {

// the worst of two errors; a NaN (a kernel that wrote nothing sensible, or no terms) counts as infinite, never as 0
double worse(double worst, double e) { return e == e ? std::fmax(worst, e) : INFINITY; }

uint16_t half_bits(float f) {
    const sycl::half h = (sycl::half) f;
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

struct Fmt {
    GgmlType t;
    strata::quant::Type q;
    const char* name;
    int off_d, off_m;
    bool mmvq;
    bool moe = true;   // Q6_K is a dense / shared format here: the routed-expert launchers do not take it
};

int run_format(sycl::queue& q, const Fmt& f) {
    constexpr int E = 3, ROWS = 96, T = 7, K = N;   // experts, output rows, tokens, input width (the model's)
    const strata::quant::TypeInfo* ti = strata::quant::type_info(f.q);
    const size_t row_bytes = (size_t) (K / ti->blck) * ti->bytes, mat_bytes = row_bytes * ROWS;
    std::mt19937 rng(1234 + (int) f.t);
    std::vector<uint8_t> w(mat_bytes * E);
    for (auto& b : w) b = (uint8_t) rng();
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    for (size_t r = 0; r < (size_t) E * ROWS; ++r)
        for (int b = 0; b < K / ti->blck; ++b)
            for (int off : {f.off_d, f.off_m}) {
                if (off < 0) continue;
                const uint16_t h = half_bits(u(rng));
                std::memcpy(w.data() + r * row_bytes + (size_t) b * ti->bytes + off, &h, 2);
            }
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x((size_t) T * K);
    for (auto& v : x) v = g(rng);
    uint8_t* dw = (uint8_t*) sycl::malloc_device(w.size(), q);
    float* dx = sycl::malloc_device<float>(x.size(), q);
    void* dy = sycl::malloc_device(q8_1_bytes(K) * T, q);
    q.memcpy(dw, w.data(), w.size());
    q.memcpy(dx, x.data(), x.size() * 4).wait();
    quantize_q8_1(dx, dy, K, T, &q);
    q.wait();
    std::vector<block_q8_1> y((size_t) T * K / 32);
    q.memcpy(y.data(), dy, q8_1_bytes(K) * T).wait();
    // the activation values the card holds
    std::vector<double> a((size_t) T * K);
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < K / 32; ++b)
            for (int j = 0; j < 32; ++j)
                a[(size_t) t * K + b * 32 + j] = (double) (float) y[(size_t) t * (K / 32) + b].ds.x() * (double) y[(size_t) t * (K / 32) + b].qs[j];
    // expectation [expert][token][row]
    std::vector<double> ref((size_t) E * T * ROWS), mag((size_t) E * T * ROWS);
    std::vector<float> deq(K);
    for (int e = 0; e < E; ++e)
        for (int r = 0; r < ROWS; ++r) {
            strata::quant::dequant_row(f.q, w.data() + ((size_t) e * ROWS + r) * row_bytes, deq.data(), K);
            for (int t = 0; t < T; ++t) {
                double s = 0, m = 0;
                for (int i = 0; i < K; ++i) {
                    const double p = (double) deq[i] * a[(size_t) t * K + i];
                    s += p;
                    m += std::fabs(p);
                }
                ref[((size_t) e * T + t) * ROWS + r] = s;
                mag[((size_t) e * T + t) * ROWS + r] = m;
            }
        }
    DW A;
    A.p = dw;
    A.type = f.t;
    A.n_in = K;
    A.n_out = ROWS;
    A.row_bytes = row_bytes;
    float* dout = sycl::malloc_device<float>((size_t) E * T * ROWS, q);
    int fail = 0;
    if (f.moe) {   // moe_gate_up_big: one BigJob per expert, its T tokens (job row i -> activation row i, output row e * T + i)
        std::vector<BigJob> jobs(E);
        for (int e = 0; e < E; ++e) {
            std::memset(&jobs[e], 0, sizeof(BigJob));
            jobs[e].w = e;
            jobs[e].n = T;
            for (int i = 0; i < T; ++i) {
                jobs[e].y[i] = i;
                jobs[e].out[i] = e * T + i;
            }
        }
        BigJob* dj = sycl::malloc_device<BigJob>(E, q);
        int* dn = sycl::malloc_device<int>(1, q);
        const int n = E;
        q.memcpy(dj, jobs.data(), E * sizeof(BigJob));
        q.memcpy(dn, &n, 4);
        q.memset(dout, 0, (size_t) E * T * ROWS * 4).wait();
        moe_gate_up_big(A, mat_bytes, dj, dn, E, dy, dout, &q);
        q.wait_and_throw();
        std::vector<float> got((size_t) E * T * ROWS);
        q.memcpy(got.data(), dout, got.size() * 4).wait();
        double worst = 0;
        for (size_t i = 0; i < got.size(); ++i) worst = worse(worst, std::fabs((double) got[i] - ref[i]) / mag[i]);
        const bool ok = worst < 3e-6;
        if (!ok) {   // where it goes wrong: how many NaN, how many off, the first few
            size_t nan = 0, off = 0, shown = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != got[i]) ++nan;
                const double e = std::fabs((double) got[i] - ref[i]) / mag[i];
                if (!(e <= 3e-6)) {
                    ++off;
                    if (shown++ < 4) std::printf("    [expert %zu token %zu row %zu] got %g expected %g\n", i / ((size_t) T * ROWS), (i / ROWS) % T, i % ROWS, (double) got[i], ref[i]);
                }
            }
            std::printf("    %zu NaN, %zu of %zu outside the bound\n", nan, off, got.size());
        }
        std::printf("%-8s moe_gate_up_big  %d experts x %d rows x %d tokens, K %d: worst error / sum |terms| %.2e  %s\n", f.name, E, ROWS, T, K, worst, ok ? "PASS" : "FAIL");
        fail += !ok;
        sycl::free(dj, q);
        sycl::free(dn, q);
    }
    if (f.mmvq) {
        std::vector<Job> jobs(E);
        for (int e = 0; e < E; ++e) {
            std::memset(&jobs[e], 0, sizeof(Job));
            jobs[e].w = e;
            jobs[e].n = T;
            for (int i = 0; i < T; ++i) {
                jobs[e].y[i] = i;
                jobs[e].out[i] = e * T + i;
            }
        }
        Job* dj = sycl::malloc_device<Job>(E, q);
        q.memcpy(dj, jobs.data(), E * sizeof(Job));
        q.memset(dout, 0, (size_t) E * T * ROWS * 4).wait();
        mmvq(A, mat_bytes, dj, nullptr, E, dy, dout, ROWS, &q);
        q.wait_and_throw();
        std::vector<float> got((size_t) E * T * ROWS);
        q.memcpy(got.data(), dout, got.size() * 4).wait();
        double worst = 0;
        for (size_t i = 0; i < got.size(); ++i) worst = worse(worst, std::fabs((double) got[i] - ref[i]) / mag[i]);
        const bool ok = worst < 3e-6;
        std::printf("%-8s mmvq             %d matrices x %d rows x %d tokens, K %d: worst error / sum |terms| %.2e  %s\n", f.name, E, ROWS, T, K, worst, ok ? "PASS" : "FAIL");
        fail += !ok;
        sycl::free(dj, q);
    }
    sycl::free(dw, q);
    sycl::free(dx, q);
    sycl::free(dy, q);
    sycl::free(dout, q);
    return fail;
}

}  // namespace

int main() {
    try {
        dpct::select_device(0);
        sycl::queue& q = sycl_port::current_queue();
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        const Fmt fmts[] = {
            {T_Q8_0, strata::quant::Type::Q8_0, "Q8_0", 0, -1, true},        {T_Q4_0, strata::quant::Type::Q4_0, "Q4_0", 0, -1, false},
            {T_Q5_1, strata::quant::Type::Q5_1, "Q5_1", 0, 2, true},         {T_Q4_K, strata::quant::Type::Q4_K, "Q4_K", 0, 2, true},
            {T_Q5_K, strata::quant::Type::Q5_K, "Q5_K", 0, 2, true},         {T_Q6_K, strata::quant::Type::Q6_K, "Q6_K", 208, -1, true, false},
            {T_IQ4_NL, strata::quant::Type::IQ4_NL, "IQ4_NL", 0, -1, false}, {T_IQ4_XS, strata::quant::Type::IQ4_XS, "IQ4_XS", 0, -1, false},
            {T_IQ3_S, strata::quant::Type::IQ3_S, "IQ3_S", 0, -1, false},    {T_IQ3_XXS, strata::quant::Type::IQ3_XXS, "IQ3_XXS", 0, -1, false},
            {T_IQ2_S, strata::quant::Type::IQ2_S, "IQ2_S", 0, -1, false},
        };
        int fail = 0;
        for (const Fmt& f : fmts) fail += run_format(q, f);
        std::printf("%s\n", fail ? "FAILED" : "ALL PASS");
        return fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
}
