// sycl_qdot_test: the split SYCL engine's own quantized decode dots (src/qdot.dp.hpp) against two oracles, on the card.
//
//   A: the weights dequantized by strata::quant::dequant_row (one row, float32), dotted with the activation values d_a * q_a in float64;
//   B: strata::quant::dot_ref, the quant layer's scalar reference of that weight format against its own activation format
//      (Q8_0, Q8_1 or Q8_K; for the 256-value formats the test gives all eight Q8_1 blocks of a 256 group one scale, so the Q8_K block holds the
//      same values as the eight Q8_1 blocks and both oracles see what the card sees).
//
// A dot is a sum of rounded products, so the bound is relative to the sum of the absolute terms (the size every rounding error scales with),
// not to the result, which may cancel.  Every format of the engine's decode path is run: Q8_0, Q4_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
// IQ3_S, IQ3_XXS, IQ2_S.  Exit 0 when all pass.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qdot.dp.hpp"
#include "tensor_convert.hpp"   // repack_q2_0_to_q4_0: Strata's Q2_0 experts reach the card as Q4_0
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/types.hpp"

namespace {

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    float unit() { return (float) (next() & 0xFFFFFF) / 16777216.0f; }
};

// the worst of two errors; a NaN counts as infinite, never as 0
double worse(double worst, double e) { return e == e ? std::fmax(worst, e) : INFINITY; }

uint16_t half_bits(float f) {
    const sycl::half h = (sycl::half) f;
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
float half_val(uint16_t b) {
    sycl::half h;
    std::memcpy(&h, &b, 2);
    return (float) h;
}

struct Fmt {
    fnx::GgmlType t;
    strata::quant::Type q;
    const char* name;
    int off_d, off_m;   // byte offsets of the half scale fields to make finite (-1: none)
    bool kact;          // the reference takes Q8_K activations (256-value formats)
    bool repack = false;   // Q2_0: the card reads the Q4_0 the loader repacks it to, the references read the Q2_0
};

constexpr int K = 1024, ROWS = 96;

template <fnx::GgmlType T>
class DotKernel;

template <fnx::GgmlType T>
void run_dots(sycl::queue& q, const uint8_t* w, const block_q8_1* y, float* out, size_t row_bytes) {
    constexpr int qk = fnx::qtraits<T>::qk, qi = fnx::qtraits<T>::qi, vdr = fnx::qtraits<T>::vdr, per_block = qi / vdr;
    const int nb = K / qk, tasks = nb * per_block;
    const uint64_t* t2 = fnx::iq2s_grid.get_ptr(q);
    const uint32_t* t3x = fnx::iq3xxs_grid.get_ptr(q);
    const uint32_t* t3s = fnx::iq3s_grid.get_ptr(q);
    const int8_t* tkv = fnx::kvalues_iq4nl.get_ptr(q);
    q.submit([&](sycl::handler& h) {
         h.parallel_for<DotKernel<T>>(sycl::nd_range<1>(ROWS * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
             const int row = (int) it.get_group(0), lane = (int) it.get_local_id(0);
             const uint8_t* wr = w + (size_t) row * row_bytes;
             float acc = 0.f;
             for (int t = lane; t < tasks; t += 32) {
                 const int kb = t / per_block, u = t % per_block;
                 acc += fnx::vdot<T>(wr, y + (size_t) kb * (qk / 32), kb, vdr * u, t2, t3x, t3s, tkv);
             }
             acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
             if (lane == 0) out[row] = acc;
         });
     }).wait();
}

}  // namespace

int main() {
    using namespace strata::quant;   // (type_info below is spelled out: std::type_info is also in scope)
    const Fmt fmts[] = {
        {fnx::T_Q8_0, Type::Q8_0, "Q8_0", 0, -1, false},     {fnx::T_Q4_0, Type::Q4_0, "Q4_0", 0, -1, false},
        {fnx::T_Q5_1, Type::Q5_1, "Q5_1", 0, 2, false},      {fnx::T_Q4_K, Type::Q4_K, "Q4_K", 0, 2, true},
        {fnx::T_Q5_K, Type::Q5_K, "Q5_K", 0, 2, true},       {fnx::T_Q6_K, Type::Q6_K, "Q6_K", 208, -1, true},
        {fnx::T_IQ4_NL, Type::IQ4_NL, "IQ4_NL", 0, -1, false}, {fnx::T_IQ4_XS, Type::IQ4_XS, "IQ4_XS", 0, -1, true},
        {fnx::T_IQ3_S, Type::IQ3_S, "IQ3_S", 0, -1, true},   {fnx::T_IQ3_XXS, Type::IQ3_XXS, "IQ3_XXS", 0, -1, true},
        {fnx::T_IQ2_S, Type::IQ2_S, "IQ2_S", 0, -1, true},
        {fnx::T_Q4_0, Type::Q2_0, "Q2_0", 0, -1, false, true},
    };
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    int failed = 0;
    for (const Fmt& f : fmts) {
        const TypeInfo* ti = strata::quant::type_info(f.q);
        const size_t row_bytes = (size_t) (K / ti->blck) * ti->bytes;
        Rng rng;
        // weights: random bytes, the half scale fields made finite and of a size real weights have
        std::vector<uint8_t> w(row_bytes * ROWS);
        for (auto& b : w) b = (uint8_t) rng.next();
        for (int r = 0; r < ROWS; ++r)
            for (int b = 0; b < K / ti->blck; ++b) {
                uint8_t* blk = w.data() + (size_t) r * row_bytes + (size_t) b * ti->bytes;
                for (int off : {f.off_d, f.off_m}) {
                    if (off < 0) continue;
                    const uint16_t h = half_bits((rng.unit() - 0.5f) * 0.1f);
                    std::memcpy(blk + off, &h, 2);
                }
            }
        // activations: Q8_1 blocks (q random, one scale per 32 values, or one per 256 for the K formats); their Q8_0 / Q8_K twins for the reference
        const int n32 = K / 32;
        std::vector<block_q8_1> y(n32);
        std::vector<uint8_t> act_ref;
        const bool k8 = f.kact;
        const Type act = ti->act;
        std::vector<float> scale(n32);
        std::vector<int> qv((size_t) K);
        for (int i = 0; i < n32; ++i) {
            if (!k8 || i % 8 == 0) scale[i] = half_val(half_bits(0.002f + 0.02f * rng.unit()));
            else scale[i] = scale[i - i % 8];
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                const int v = (int) (rng.next() % 255) - 127;
                y[i].qs[j] = (int8_t) v;
                qv[(size_t) i * 32 + j] = v;
                sum += v;
            }
            y[i].ds = sycl::half2((sycl::half) scale[i], (sycl::half) (scale[i] * (float) sum));
        }
        if (act == Type::Q8_0) {
            act_ref.resize((size_t) n32 * kBlockQ8_0);
            for (int i = 0; i < n32; ++i) {
                uint8_t* p = act_ref.data() + (size_t) i * kBlockQ8_0;
                const uint16_t h = half_bits(scale[i]);
                std::memcpy(p, &h, 2);
                std::memcpy(p + 2, y[i].qs, 32);
            }
        } else if (act == Type::Q8_1) {
            act_ref.resize((size_t) n32 * kBlockQ8_1);
            std::memcpy(act_ref.data(), y.data(), act_ref.size());
        } else {   // Q8_K: float d, int8 qs[256], int16 bsums[16]
            act_ref.resize((size_t) (K / 256) * kBlockQ8_K);
            for (int g = 0; g < K / 256; ++g) {
                uint8_t* p = act_ref.data() + (size_t) g * kBlockQ8_K;
                const float d = scale[g * 8];
                std::memcpy(p, &d, 4);
                for (int j = 0; j < 256; ++j) p[4 + j] = (uint8_t) (int8_t) qv[(size_t) g * 256 + j];
                for (int s = 0; s < 16; ++s) {
                    int16_t bs = 0;
                    for (int j = 0; j < 16; ++j) bs = (int16_t) (bs + qv[(size_t) g * 256 + s * 16 + j]);
                    std::memcpy(p + 4 + 256 + 2 * s, &bs, 2);
                }
            }
        }
        // oracle A (float64 over dequantized weights) and B (dot_ref), and the sum of |terms| per row
        std::vector<double> ref_a(ROWS), mag(ROWS);
        std::vector<float> ref_b(ROWS);
        std::vector<float> deq((size_t) K);
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t* wr = w.data() + (size_t) r * row_bytes;
            if (!dequant_row(f.q, wr, deq.data(), K)) {
                std::printf("%-8s dequant_row does not take this type\n", f.name);
                return 2;
            }
            double s = 0, m = 0;
            for (int i = 0; i < K; ++i) {
                const double a = (double) scale[i / 32] * (double) qv[(size_t) i];
                s += (double) deq[(size_t) i] * a;
                m += std::fabs((double) deq[(size_t) i] * a);
            }
            ref_a[r] = s;
            mag[r] = m;
            dot_ref(f.q, K, &ref_b[r], wr, act_ref.data());
        }
        // the card
        std::vector<uint8_t> packed;
        size_t dev_row_bytes = row_bytes;
        if (f.repack) {   // the loader's conversion of the whole matrix (blocks are contiguous)
            fnx::Tensor t;
            t.name = "q2_0 test";
            t.type = fnx::T_Q2_0;
            t.ne[0] = K;
            t.data = w.data();
            t.nbytes = w.size();
            fnx::conv::repack_q2_0_to_q4_0(t, packed);
            dev_row_bytes = (size_t) (K / 32) * 18;
        }
        const std::vector<uint8_t>& dev_w = f.repack ? packed : w;
        uint8_t* dw = sycl::malloc_device<uint8_t>(dev_w.size(), q);
        block_q8_1* dy = sycl::malloc_device<block_q8_1>(y.size(), q);
        float* dout = sycl::malloc_device<float>(ROWS, q);
        q.memcpy(dw, dev_w.data(), dev_w.size()).wait();
        q.memcpy(dy, y.data(), y.size() * sizeof(block_q8_1)).wait();
        switch (f.t) {
#define FNX_CASE(T) case fnx::T: run_dots<fnx::T>(q, dw, dy, dout, dev_row_bytes); break
            FNX_CASE(T_Q8_0);
            FNX_CASE(T_Q4_0);
            FNX_CASE(T_Q5_1);
            FNX_CASE(T_Q4_K);
            FNX_CASE(T_Q5_K);
            FNX_CASE(T_Q6_K);
            FNX_CASE(T_IQ4_NL);
            FNX_CASE(T_IQ4_XS);
            FNX_CASE(T_IQ3_S);
            FNX_CASE(T_IQ3_XXS);
            FNX_CASE(T_IQ2_S);
#undef FNX_CASE
            default: return 3;
        }
        std::vector<float> got(ROWS);
        q.memcpy(got.data(), dout, ROWS * 4).wait();
        sycl::free(dw, q);
        sycl::free(dy, q);
        sycl::free(dout, q);
        double worst_a = 0, worst_b = 0, worst_ab = 0;
        for (int r = 0; r < ROWS; ++r) {
            worst_a = worse(worst_a, std::fabs((double) got[r] - ref_a[r]) / mag[r]);
            worst_b = worse(worst_b, std::fabs((double) got[r] - (double) ref_b[r]) / mag[r]);
            worst_ab = worse(worst_ab, std::fabs(ref_a[r] - (double) ref_b[r]) / mag[r]);
        }
        const bool ok = worst_a < 3e-6 && worst_b < 3e-6;
        std::printf("%-8s rows %d K %d  card vs float64 %.2e  card vs dot_ref %.2e  (dot_ref vs float64 %.2e)  %s\n", f.name, ROWS, K, worst_a, worst_b,
                    worst_ab, ok ? "PASS" : "FAIL");
        if (!ok) ++failed;
    }
    std::printf("%s\n", failed ? "FAILED" : "ALL PASS");
    return failed ? 1 : 0;
}
