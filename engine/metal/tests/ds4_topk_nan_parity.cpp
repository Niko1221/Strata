// metal/tests/ds4_topk_nan_parity.cpp - verifies ds4_topk sorts all NaN bit patterns below -Inf.
#include "mtl_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Ds4Rows {
    int32_t n[16];
    int32_t k[16];
    int32_t gen;
    int32_t R;
    int32_t kcap;
    int32_t ccap;
    int32_t blk;
    int64_t p0;
};
static_assert(sizeof(Ds4Rows) == 160, "Ds4Rows must match MSL layout");

void put_bits(float* dst, int idx, uint32_t bits) {
    std::memcpy(dst + idx, &bits, sizeof(bits));
}

int run_case(mtl::Context& cx, mtl::Pipeline& p_topk, const char* name,
             const std::vector<float>& vals, int k, const std::vector<int>& expected) {
    const int n = int(vals.size());
    mtl::Buffer b_vals = cx.alloc(vals.size() * sizeof(float));
    mtl::Buffer b_cand = cx.alloc(sizeof(int));
    mtl::Buffer b_out = cx.alloc(size_t(k) * sizeof(int));
    std::memcpy(b_vals.ptr, vals.data(), b_vals.bytes);
    std::memset(b_cand.ptr, 0, b_cand.bytes);
    std::memset(b_out.ptr, 0xff, b_out.bytes);

    Ds4Rows r{};
    r.n[0] = n;
    r.k[0] = k;
    r.gen = 0;
    r.blk = 1;
    const int64_t stride = n;
    const int cand_stride = 0;
    const int blk = 1;
    const int out_stride = k;
    const int has_cand = 0;

    mtl::Dispatch d;
    d.p = &p_topk;
    d.args = {mtl::Arg::B(b_vals), mtl::Arg::V(stride), mtl::Arg::V(r),
              mtl::Arg::B(b_cand), mtl::Arg::V(cand_stride), mtl::Arg::V(blk),
              mtl::Arg::B(b_out), mtl::Arg::V(out_stride), mtl::Arg::V(has_cand)};
    d.grid[0] = 1;
    d.tg[0] = 1024;
    cx.run({d});

    const int* out = b_out.as<int>();
    int nan_hits = 0, posinf_hits = 0, neginf_hits = 0, negmax_hits = 0;
    for (int i = 0; i < k; ++i) {
        const int idx = out[i];
        if (idx >= 0 && idx < n) {
            uint32_t bits = 0;
            std::memcpy(&bits, &vals[size_t(idx)], sizeof(bits));
            if ((bits & 0x7fffffffu) > 0x7f800000u) ++nan_hits;
            if (bits == 0x7f800000u) ++posinf_hits;
            if (bits == 0xff800000u) ++neginf_hits;
            if (bits == 0xff7fffffu) ++negmax_hits;
        }
    }

    bool ok = (int(expected.size()) == k);
    for (int i = 0; ok && i < k; ++i) {
        if (out[i] != expected[size_t(i)]) ok = false;
    }

    std::printf("ds4_topk %-18s (n=%3d, k=%2d): nan_hits=%d posinf=%d neginf=%d negmax=%d  %s\n",
                name, n, k, nan_hits, posinf_hits, neginf_hits, negmax_hits, ok ? "PASS" : "FAIL");
    if (!ok) {
        std::printf("  got:     ");
        for (int i = 0; i < k; ++i) std::printf(" %d", out[i]);
        std::printf("\n  expect:  ");
        for (int v : expected) std::printf(" %d", v);
        std::printf("\n");
    }

    cx.free(b_vals);
    cx.free(b_cand);
    cx.free(b_out);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"../src/engine/msl/ds4_init.metal"}, "");
    mtl::Pipeline p_topk = cx.pipeline(lib, "ds4_topk");

    int fails = 0;

    // Case 1: n=128, k=16 with +qNaN, +sNaN, -qNaN, -sNaN, -Inf, +Inf mixed into finite ramp.
    {
        std::vector<float> vals(128);
        for (int i = 0; i < 128; ++i) vals[size_t(i)] = float(i) * 0.01f;
        put_bits(vals.data(), 3, 0x7fc00000u);  // +qNaN
        put_bits(vals.data(), 4, 0x7f800001u);  // +sNaN
        put_bits(vals.data(), 5, 0xffc00000u);  // -qNaN
        put_bits(vals.data(), 6, 0xff800001u);  // -sNaN
        put_bits(vals.data(), 7, 0xff800000u);  // -Inf
        put_bits(vals.data(), 8, 0x7f800000u);  // +Inf
        // ds4_topk writes strictly-greater (gt) indices in index order, then threshold-equal (eq) indices.
        std::vector<int> expected = {8};
        for (int i = 114; i < 128; ++i) expected.push_back(i);
        expected.push_back(113);
        fails += run_case(cx, p_topk, "mixed_nan_inf", vals, 16, expected);
    }

    // Case 2: n=64, k=8 with all NaNs except four -Inf and four -FLT_MAX entries.
    {
        const uint32_t nans[4] = {0x7fc00000u, 0x7f800001u, 0xffc00000u, 0xff800001u};
        std::vector<float> vals(64);
        for (int i = 0; i < 64; ++i) put_bits(vals.data(), i, nans[i & 3]);
        for (int idx : {5, 19, 31, 47}) put_bits(vals.data(), idx, 0xff800000u);   // -Inf
        for (int idx : {2, 14, 40, 61}) put_bits(vals.data(), idx, 0xff7fffffu);   // -FLT_MAX
        // -FLT_MAX (gt) in index order, then -Inf (eq) in index order.
        std::vector<int> expected = {2, 14, 40, 61, 5, 19, 31, 47};
        fails += run_case(cx, p_topk, "neginf_vs_all_nan", vals, 8, expected);
    }

    std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
