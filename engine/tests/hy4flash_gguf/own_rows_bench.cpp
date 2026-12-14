// Speed of the row-kernel tiers on one Hy4 expert (gate, up, down at dim = ff = 1536) on one thread, and the activation
// quantiser.  Self-contained (links only own_rows.cpp, the tier files and native_expert.cpp); a measuring program.
//   own_rows_bench [gate_up_type=12] [down_type=14] [tokens=1]
// "hot": the same expert again and again (L2 resident); "cold": 128 distinct experts in turn (~0.5 GB, DRAM streaming).
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace c = strata::hy4_flash::cpu;
namespace rows = c::own_rows;
using Clock = std::chrono::steady_clock;

static void fill(std::uint8_t* row, int type, long k, std::uint32_t& s) {
    const size_t bb = rows::block_bytes(type), nb = static_cast<size_t>(k / rows::block_elems(type));
    for (size_t b = 0; b < nb; ++b) {
        std::uint8_t* p = row + b * bb;
        for (size_t i = 0; i < bb; ++i) { s = s * 1664525u + 1013904223u; p[i] = static_cast<std::uint8_t>(s >> 16); }
        auto put = [&](size_t at) { s = s * 1664525u + 1013904223u; const unsigned h = 0x0900 + (s >> 16) % 0x300; p[at] = h & 255; p[at + 1] = h >> 8; };
        if (type == 8) put(0); else if (type == 12) { put(0); put(2); } else put(208);
    }
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    const int gt = argc > 1 ? std::atoi(argv[1]) : 12, dt = argc > 2 ? std::atoi(argv[2]) : 14;
    const int nt = argc > 3 ? std::atoi(argv[3]) : 1;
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
    std::printf("expert %zu bytes (types %d/%d), %d token(s)\n", f.bytes, gt, dt, nt);
    for (rows::Tier tier : {rows::Tier::Scalar, rows::Tier::Avx2, rows::Tier::Vnni}) {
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
                std::vector<double> t;
                for (int it = 0; it < 200; ++it) {
                    const std::uint8_t* w = blobs[cold ? it % nexp : 0].data() + off;
                    const auto a = Clock::now();
                    K.for_type(type)(w, rb, k, ap.data(), nt, 0, 1536, op.data());
                    const auto b = Clock::now();
                    if (it >= 20) t.push_back(std::chrono::duration<double, std::micro>(b - a).count());
                }
                tm[mtx] = median(t);
            }
            std::printf("tier %-6s %s: gate %7.1f us, up %7.1f us, down %7.1f us  (one expert %7.1f us, %5.2f GB/s of weights)\n", K.name,
                        cold ? "cold" : "hot ", tm[0], tm[1], tm[2], tm[0] + tm[1] + tm[2], double(f.bytes) / ((tm[0] + tm[1] + tm[2]) * 1e3));
        }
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
    return 0;
}
