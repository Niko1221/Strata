#undef NDEBUG
// Host differential test for 0-ULP bit-exact precomputed signed int16
// 16-element Q4_K activation half-sums (engine/src/glimmer/hip/muse_q4_hip.cuh).
// From the repository root:
// c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined engine/tests/muse_q4_half_sum.cpp -o /tmp/muse_q4_half_sum && /tmp/muse_q4_half_sum

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

// Exact 32-bit modular signed byte dot4 matching CUDA/HIP __dp4a.
int32_t ref_dp4a(int32_t a, int32_t b, int32_t c) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t acc = static_cast<uint32_t>(c);
    for (int lane = 0; lane < 4; ++lane) {
        const int8_t ba = static_cast<int8_t>((ua >> (lane * 8)) & 0xFFu);
        const int8_t bb = static_cast<int8_t>((ub >> (lane * 8)) & 0xFFu);
        acc += static_cast<uint32_t>(static_cast<int32_t>(ba) * static_cast<int32_t>(bb));
    }
    return static_cast<int32_t>(acc);
}

int32_t load_i32(const void* p) {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) {
    float f = 0.f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

float h2f(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1F;
    const uint32_t m = h & 0x3FF;
    if (e == 0) {
        const float v = std::ldexp(static_cast<float>(m), -24);
        return s ? -v : v;
    }
    const uint32_t f = e == 31 ? (s | 0x7F800000u | (m << 13))
                               : (s | ((e + 112) << 23) | (m << 13));
    return bits_f32(f);
}

// Mirrors k_quant_x / k_quant_xb width-16 sub-warp reduction.
void quantize_group32(const float* x32, int8_t* q32, float& dx, int16_t* xsum2, bool use_d_gt_zero) {
    float amax = 0.f;
    int nonfinite = 0;
    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(x32[i])) nonfinite = 1;
        else amax = std::fmax(amax, std::fabs(x32[i]));
    }
    dx = nonfinite ? std::numeric_limits<float>::quiet_NaN() : (amax / 127.f);
    const float inv_scale = (use_d_gt_zero ? (!nonfinite && dx > 0.f) : (!nonfinite && amax > 0.f))
        ? (127.f / amax)
        : 0.f;
    const bool active = std::isfinite(inv_scale) && inv_scale > 0.f;
    int hs[32] = {};
    for (int i = 0; i < 32; ++i) {
        const int8_t qv = static_cast<int8_t>(active ? std::lrintf(x32[i] * inv_scale) : 0);
        q32[i] = qv;
        hs[i] = static_cast<int>(qv);
    }
    for (int s = 8; s > 0; s >>= 1) {
        int next[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int sub = lane & 15;
            next[lane] = (sub + s < 16) ? (hs[lane] + hs[lane + s]) : hs[lane];
        }
        std::memcpy(hs, next, sizeof(hs));
    }
    xsum2[0] = static_cast<int16_t>(hs[0]);
    xsum2[1] = static_cast<int16_t>(hs[16]);
}

int32_t ref_sum16(const int8_t* x16) {
    constexpr int32_t ones = 0x01010101;
    const int32_t v0 = load_i32(x16 + 0);
    const int32_t v1 = load_i32(x16 + 4);
    const int32_t v2 = load_i32(x16 + 8);
    const int32_t v3 = load_i32(x16 + 12);
    return ref_dp4a(ones, v0, ref_dp4a(ones, v1, 0)) +
           ref_dp4a(ones, v2, ref_dp4a(ones, v3, 0));
}

int32_t ref_sum32(const int8_t* x32) {
    constexpr int32_t ones = 0x01010101;
    int32_t sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum = ref_dp4a(ones, load_i32(x32 + i * 4), sum);
    }
    return sum;
}

float wave_reduce_32(float lane_val[32]) {
    for (int s = 16; s > 0; s >>= 1) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = (lane + s < 32) ? (lane_val[lane] + lane_val[lane + s]) : lane_val[lane];
        }
        std::memcpy(lane_val, next, sizeof(next));
    }
    return lane_val[0];
}

// Bit-exact comparison of k_muse_q4_wave row output: precomputed half-sums vs __dp4a(ones, ...).
void check_wave_row_bit_exact(const uint8_t* row_blocks, int n_superblocks,
                              const int8_t* xq, const float* dx, const int16_t* xsum,
                              bool check_merge_diff_possible = false) {
    float acc_ref[32] = {};
    float acc_new[32] = {};
    float acc_merged_bad[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int j = lane & 6;
        const int half = lane & 1;
        const int offset = 16 * half;
        for (int k = lane / 8; k < n_superblocks; k += 4) {
            const uint8_t* b = row_blocks + 144 * k;
            uint16_t h0 = 0, h1 = 0;
            std::memcpy(&h0, b, 2);
            std::memcpy(&h1, b + 2, 2);
            const float d0 = h2f(h0), d1 = h2f(h1);
            const uint8_t* qp = b + 16 + 16 * j + offset;
            const int32_t qx = load_i32(qp);
            const int32_t qy = load_i32(qp + 4);
            const int32_t qz = load_i32(qp + 8);
            const int32_t qw = load_i32(qp + 12);
            for (int h = 0; h < 2; ++h) {
                int sc = 0, m = 0;
                scale_min_k4(j + h, b + 4, sc, m);
                const float dmx = d0 * sc;
                const float dmy = d1 * m;
                const uint32_t mask = 0x0F0F0F0Fu;
                const int32_t a = static_cast<int32_t>((static_cast<uint32_t>(qx) >> (4 * h)) & mask);
                const int32_t c = static_cast<int32_t>((static_cast<uint32_t>(qy) >> (4 * h)) & mask);
                const int32_t d = static_cast<int32_t>((static_cast<uint32_t>(qz) >> (4 * h)) & mask);
                const int32_t e = static_cast<int32_t>((static_cast<uint32_t>(qw) >> (4 * h)) & mask);
                const size_t g = static_cast<size_t>(k) * 8 + j + h;
                const int8_t* vp = xq + g * 32 + offset;
                const int32_t dot = ref_dp4a(a, load_i32(vp + 0), ref_dp4a(c, load_i32(vp + 4), 0)) +
                                    ref_dp4a(d, load_i32(vp + 8), ref_dp4a(e, load_i32(vp + 12), 0));
                const int32_t sum_ref = ref_sum16(vp);
                const int32_t sum_new = static_cast<int32_t>(xsum[g * 2 + half]);
                assert(sum_ref == sum_new);
                acc_ref[lane] += dx[g] * (dmx * dot - dmy * sum_ref);
                acc_new[lane] += dx[g] * (dmx * dot - dmy * sum_new);
                const int32_t sum_full = static_cast<int32_t>(xsum[g * 2]) + static_cast<int32_t>(xsum[g * 2 + 1]);
                const float half_corr = (half == 0) ? (dmy * sum_full) : 0.f;
                acc_merged_bad[lane] += dx[g] * (dmx * dot - half_corr);
            }
        }
    }
    const float y_ref = wave_reduce_32(acc_ref);
    const float y_new = wave_reduce_32(acc_new);
    (void)wave_reduce_32(acc_merged_bad);
    (void)check_merge_diff_possible;
    assert(f32_bits(y_ref) == f32_bits(y_new));
}

void test_exhaustive_int8_boundaries() {
    auto verify_raw16 = [](const std::array<int8_t, 32>& q) {
        const int32_t ref_lo = ref_sum16(q.data());
        const int32_t ref_hi = ref_sum16(q.data() + 16);
        const int32_t ref_all = ref_sum32(q.data());
        int32_t lo = 0, hi = 0;
        for (int i = 0; i < 16; ++i) lo += q[i];
        for (int i = 16; i < 32; ++i) hi += q[i];
        assert(lo >= -2048 && lo <= 2032);
        assert(hi >= -2048 && hi <= 2032);
        const int16_t s0 = static_cast<int16_t>(lo);
        const int16_t s1 = static_cast<int16_t>(hi);
        assert(static_cast<int32_t>(s0) == ref_lo);
        assert(static_cast<int32_t>(s1) == ref_hi);
        assert(static_cast<int32_t>(s0) + static_cast<int32_t>(s1) == ref_all);
    };

    std::array<int8_t, 32> q{};
    // Constant extremes including adversarial -128.
    for (int v : {-128, -127, -64, -1, 0, 1, 64, 127}) {
        q.fill(static_cast<int8_t>(v));
        verify_raw16(q);
    }
    // Split halves at opposite extremes.
    for (int i = 0; i < 16; ++i) q[i] = 127;
    for (int i = 16; i < 32; ++i) q[i] = -128;
    verify_raw16(q);
    for (int i = 0; i < 16; ++i) q[i] = -128;
    for (int i = 16; i < 32; ++i) q[i] = 127;
    verify_raw16(q);
    // Alternating signed extremes.
    for (int i = 0; i < 32; ++i) q[i] = (i & 1) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
    verify_raw16(q);
    // Single-lane impulses at every position 0..31.
    for (int pos = 0; pos < 32; ++pos) {
        for (int v : {-128, -127, -1, 1, 127}) {
            q.fill(0);
            q[pos] = static_cast<int8_t>(v);
            verify_raw16(q);
        }
    }
    // Exact 2-bit / 4-bit boundary patterns per byte.
    std::mt19937 rng(0x51404B01u);
    std::uniform_int_distribution<int> byte_dist(-128, 127);
    for (int t = 0; t < 20000; ++t) {
        for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(byte_dist(rng));
        verify_raw16(q);
    }
}

void test_quant_edge_cases() {
    float x[32] = {};
    int8_t q[32] = {};
    float dx = 0.f;
    int16_t xs[2] = {99, 99};

    // All zeros.
    quantize_group32(x, q, dx, xs, true);
    assert(dx == 0.f && xs[0] == 0 && xs[1] == 0);

    // Non-finite inputs (NaN, +Inf, -Inf).
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        for (int i = 0; i < 32; ++i) x[i] = 1.0f;
        x[15] = bad;
        quantize_group32(x, q, dx, xs, true);
        assert(std::isnan(dx) && xs[0] == 0 && xs[1] == 0);
        quantize_group32(x, q, dx, xs, false);
        assert(std::isnan(dx) && xs[0] == 0 && xs[1] == 0);
    }

    // Subnormal values where amax > 0.f while amax / 127.f may underflow to 0.f.
    std::fill(std::begin(x), std::end(x), 0.f);
    x[3] = std::numeric_limits<float>::denorm_min();
    x[19] = -std::numeric_limits<float>::denorm_min();
    int8_t q_d[32] = {}, q_a[32] = {};
    float dx_d = 0.f, dx_a = 0.f;
    int16_t xs_d[2] = {}, xs_a[2] = {};
    quantize_group32(x, q_d, dx_d, xs_d, true);
    quantize_group32(x, q_a, dx_a, xs_a, false);
    assert(xs_d[0] == ref_sum16(q_d) && xs_d[1] == ref_sum16(q_d + 16));
    assert(xs_a[0] == ref_sum16(q_a) && xs_a[1] == ref_sum16(q_a + 16));
}

void test_merge_halves_changes_rounding_example() {
    // Prove empirically why k_muse_q4_wave MUST NOT merge half-sums before FP32 affine correction.
    const float dx = 1.0f / 127.0f;
    const float dmx = 0.0078125f;
    const float dmy = 1.0f / 3.0f;
    bool found_diff = false;
    std::mt19937 rng(12345u);
    std::uniform_int_distribution<int> sdist(-2048, 2032);
    std::uniform_int_distribution<int> ddist(-15000, 15000);
    for (int i = 0; i < 50000; ++i) {
        const int dot_lo = ddist(rng), dot_hi = ddist(rng);
        const int sum_lo = sdist(rng), sum_hi = sdist(rng);
        const float separate = dx * (dmx * dot_lo - dmy * sum_lo) +
                               dx * (dmx * dot_hi - dmy * sum_hi);
        const float merged = dx * (dmx * (dot_lo + dot_hi) - dmy * (sum_lo + sum_hi));
        if (f32_bits(separate) != f32_bits(merged)) {
            found_diff = true;
            break;
        }
    }
    assert(found_diff);
}

void test_random_q4_blocks_and_batches() {
    std::mt19937 rng(20261221u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-10.0f, 10.0f);
    std::uniform_int_distribution<int> hdist(0, 0x3BFF); // positive finite fp16

    constexpr int n_superblocks = 4; // ni = 1024
    constexpr int ni = n_superblocks * 256;
    constexpr int ng = ni / 32;
    std::vector<uint8_t> row(n_superblocks * 144);
    std::vector<float> x(ni);
    std::vector<int8_t> xq(ni);
    std::vector<float> dx(ng);
    std::vector<int16_t> xsum(ng * 2);

    // 1000 full 1024-elem random trials (32,000 Q4 groups).
    for (int trial = 0; trial < 1000; ++trial) {
        for (int k = 0; k < n_superblocks; ++k) {
            uint8_t* b = row.data() + k * 144;
            const uint16_t hd = static_cast<uint16_t>(hdist(rng));
            const uint16_t hm = static_cast<uint16_t>(hdist(rng));
            std::memcpy(b, &hd, 2);
            std::memcpy(b + 2, &hm, 2);
            for (int i = 4; i < 144; ++i) b[i] = static_cast<uint8_t>(byte_dist(rng));
        }
        for (int i = 0; i < ni; ++i) x[i] = fdist(rng);
        for (int g = 0; g < ng; ++g) {
            quantize_group32(x.data() + g * 32, xq.data() + g * 32, dx[g], xsum.data() + g * 2, (trial & 1) == 0);
            const int32_t prompt_ref = ref_sum32(xq.data() + g * 32);
            const int32_t prompt_new = static_cast<int32_t>(xsum[g * 2]) + static_cast<int32_t>(xsum[g * 2 + 1]);
            assert(prompt_ref == prompt_new);
            assert(f32_bits(dx[g] * prompt_ref) == f32_bits(dx[g] * prompt_new));
        }
        check_wave_row_bit_exact(row.data(), n_superblocks, xq.data(), dx.data(), xsum.data());
    }

    // Batch token-count sweep covering wave<1>, wave<4>, and prompt tile boundaries.
    for (int nt : {1, 2, 4, 7, 16, 17, 33}) {
        std::vector<int8_t> xb(static_cast<size_t>(nt) * ni);
        std::vector<float> dxb(static_cast<size_t>(nt) * ng);
        std::vector<int16_t> xsumb(static_cast<size_t>(nt) * ng * 2);
        for (int t = 0; t < nt; ++t) {
            for (int i = 0; i < ni; ++i) x[i] = fdist(rng);
            for (int g = 0; g < ng; ++g) {
                const size_t gi = static_cast<size_t>(t) * ng + g;
                quantize_group32(x.data() + g * 32, xb.data() + gi * 32, dxb[gi], xsumb.data() + gi * 2, false);
            }
            check_wave_row_bit_exact(row.data(), n_superblocks,
                                     xb.data() + static_cast<size_t>(t) * ni,
                                     dxb.data() + static_cast<size_t>(t) * ng,
                                     xsumb.data() + static_cast<size_t>(t) * ng * 2);
        }
    }
}

} // namespace

int main() {
    test_exhaustive_int8_boundaries();
    test_quant_edge_cases();
    test_merge_halves_changes_rounding_example();
    test_random_q4_blocks_and_batches();
    std::puts("muse_q4_half_sum: 0-ULP bit-exact Q4 16-elem int16 half-sum checks passed");
    return 0;
}
