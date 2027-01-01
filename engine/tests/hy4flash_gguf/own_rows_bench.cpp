// Speed of the row-kernel tiers on one Hy4 expert (gate, up, down at dim = ff = 1536) on one thread, and the activation
// quantiser.  Self-contained (links only own_rows.cpp, the tier files and native_expert.cpp); a measuring program.
//   own_rows_bench [gate_up_type=12] [down_type=14] [tokens=1]
//   own_rows_bench --all [tokens=1]
// "hot": the same expert again and again (L2 resident); "cold": 128 distinct experts in turn (~0.5 GB, DRAM streaming).
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace c = strata::hy4_flash::cpu;
namespace rows = c::own_rows;
using Clock = std::chrono::steady_clock;

static const char* type_name(int t) {
    switch (t) {
        case rows::kTypeQ8_0:    return "Q8_0";
        case rows::kTypeQ2_K:    return "Q2_K";
        case rows::kTypeQ3_K:    return "Q3_K";
        case rows::kTypeQ4_K:    return "Q4_K";
        case rows::kTypeQ5_K:    return "Q5_K";
        case rows::kTypeQ6_K:    return "Q6_K";
        case rows::kTypeIQ2_XXS: return "IQ2_XXS";
        case rows::kTypeIQ2_XS:  return "IQ2_XS";
        case rows::kTypeIQ2_S:   return "IQ2_S";
        case rows::kTypeIQ3_XXS: return "IQ3_XXS";
        case rows::kTypeIQ3_S:   return "IQ3_S";
        case rows::kTypeIQ4_XS:  return "IQ4_XS";
        case rows::kTypeMXFP4:   return "MXFP4";
        case rows::kTypeNVFP4:   return "NVFP4";
        default:                 return "UNKNOWN";
    }
}

static void fill(std::uint8_t* row, int type, long k, std::uint32_t& s) {
    const size_t bb = rows::block_bytes(type), nb = static_cast<size_t>(k / rows::block_elems(type));
    for (size_t b = 0; b < nb; ++b) {
        std::uint8_t* p = row + b * bb;
        for (size_t i = 0; i < bb; ++i) { s = s * 1664525u + 1013904223u; p[i] = static_cast<std::uint8_t>(s >> 16); }
        auto put = [&](size_t at) {
            s = s * 1664525u + 1013904223u;
            const unsigned h = 0x0900 + (s >> 16) % 0x300;
            p[at] = static_cast<std::uint8_t>(h & 255u);
            p[at + 1] = static_cast<std::uint8_t>(h >> 8);
        };
        switch (type) {
            case rows::kTypeQ2_K:    put(80); put(82); break;
            case rows::kTypeQ3_K:    put(108); break;
            case rows::kTypeQ4_K:
            case rows::kTypeQ5_K:    put(0); put(2); break;
            case rows::kTypeQ6_K:    put(208); break;
            case rows::kTypeQ8_0:
            case rows::kTypeIQ2_XXS:
            case rows::kTypeIQ2_XS:
            case rows::kTypeIQ2_S:
            case rows::kTypeIQ3_XXS:
            case rows::kTypeIQ3_S:
            case rows::kTypeIQ4_XS:  put(0); break;
            case rows::kTypeMXFP4:   p[0] = static_cast<std::uint8_t>(120 + (b & 15)); break;
            case rows::kTypeNVFP4:
                for (int j = 0; j < 4; ++j) p[j] = static_cast<std::uint8_t>(0x30 + ((b + j) & 15));
                break;
            default: break;
        }
    }
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static int run_pair(int gt, int dt, int nt, bool bench_quant) {
    const int dim = 1536, ff = 1536, nexp = 128;
    std::string err;
    c::NativeFmt f{};
    if (!c::native_fmt(gt, dt, dim, ff, f, err)) { std::printf("%s\n", err.c_str()); return 2; }
    std::vector<std::vector<std::uint8_t>> blobs(nexp, std::vector<std::uint8_t>(f.bytes));
    std::uint32_t seed = 7;
    for (auto& b : blobs) {
        for (int r = 0; r < ff; ++r) fill(b.data() + r * f.gu_row, gt, dim, seed);
        for (int r = 0; r < ff; ++r) fill(b.data() + f.up_off + r * f.gu_row, gt, dim, seed);
        for (int r = 0; r < dim; ++r) fill(b.data() + f.down_off + r * f.d_row, dt, ff, seed);
    }
    std::vector<float> x(dim);
    for (int i = 0; i < dim; ++i) x[i] = std::sin(i * .051f) * 1.7f;
    std::printf("expert %zu bytes (%s/%s, types %d/%d), %d token(s), STRATA_HY4_FLASH_CPU_IQ_SIMD=%d\n",
                f.bytes, type_name(gt), type_name(dt), gt, dt, nt, rows::iq_simd_enabled() ? 1 : 0);
    for (rows::Tier tier : {rows::Tier::Scalar, rows::Tier::Avx2, rows::Tier::AvxVnni, rows::Tier::Vnni}) {
        if (!rows::available(tier)) continue;
        const rows::Kernels& K = rows::kernels(tier);
        std::vector<std::vector<std::uint8_t>> act(nt, std::vector<std::uint8_t>(static_cast<size_t>(dim / 32) * 40));
        std::vector<const void*> ap(nt);
        for (int t = 0; t < nt; ++t) { K.quant(x.data(), dim, act[t].data()); ap[t] = act[t].data(); }
        std::vector<std::vector<float>> out(nt, std::vector<float>(1536));
        std::vector<float*> op(nt);
        for (int t = 0; t < nt; ++t) op[t] = out[t].data();
        for (int cold = 0; cold < 2; ++cold) {
            double tm[3];
            for (int mtx = 0; mtx < 3; ++mtx) {
                const int type = mtx == 2 ? dt : gt;
                const size_t rb = mtx == 2 ? f.d_row : f.gu_row;
                const long k = mtx == 2 ? ff : dim;
                const size_t off = mtx == 0 ? 0 : mtx == 1 ? f.up_off : f.down_off;
                const rows::DotRowsFn fn = K.for_type_tier(type);
                std::vector<double> t;
                for (int it = 0; it < 200; ++it) {
                    const std::uint8_t* w = blobs[cold ? it % nexp : 0].data() + off;
                    const auto a = Clock::now();
                    fn(w, rb, k, ap.data(), nt, 0, 1536, op.data());
                    const auto b = Clock::now();
                    if (it >= 20) t.push_back(std::chrono::duration<double, std::micro>(b - a).count());
                }
                tm[mtx] = median(t);
            }
            std::printf("tier %-6s %s: gate %7.1f us, up %7.1f us, down %7.1f us  (one expert %7.1f us, %5.2f GB/s of weights)\n", K.name,
                        cold ? "cold" : "hot ", tm[0], tm[1], tm[2], tm[0] + tm[1] + tm[2], double(f.bytes) / ((tm[0] + tm[1] + tm[2]) * 1e3));
        }
        if (bench_quant) {
            std::vector<double> tq;
            std::vector<std::uint8_t> a(static_cast<size_t>(dim / 32) * 40);
            for (int it = 0; it < 300; ++it) {
                const auto s0 = Clock::now();
                K.quant(x.data(), dim, a.data());
                const auto s1 = Clock::now();
                tq.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
            }
            std::printf("tier %-6s quantise 1536 values: %5.2f us\n", K.name, median(tq));
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--all") == 0) {
        const int nt = argc > 2 ? std::atoi(argv[2]) : 1;
        struct Pair { int gt, dt; };
        const Pair pairs[] = {
            {rows::kTypeIQ2_S,   rows::kTypeIQ3_S},
            {rows::kTypeIQ4_XS,  rows::kTypeQ5_K},
            {rows::kTypeQ4_K,    rows::kTypeQ6_K},
            {rows::kTypeIQ2_XXS, rows::kTypeIQ2_XS},
            {rows::kTypeIQ3_XXS, rows::kTypeIQ3_S},
            {rows::kTypeQ2_K,    rows::kTypeQ3_K},
            {rows::kTypeMXFP4,   rows::kTypeNVFP4},
            {rows::kTypeQ8_0,    rows::kTypeQ8_0},
        };
        for (std::size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
            const int rc = run_pair(pairs[i].gt, pairs[i].dt, nt, i == 0);
            if (rc != 0) return rc;
        }
        return 0;
    }
    const int gt = argc > 1 ? std::atoi(argv[1]) : 12, dt = argc > 2 ? std::atoi(argv[2]) : 14;
    const int nt = argc > 3 ? std::atoi(argv[3]) : 1;
    return run_pair(gt, dt, nt, true);
}
