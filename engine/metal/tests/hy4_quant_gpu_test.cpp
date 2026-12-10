// engine/metal/tests/hy4_quant_gpu_test.cpp - the hy4-flash MSL library (the whole of it, as the engine compiles it: no
// ggml-common.h, the tables from hy4_flash_iq2xxs_grid.metal) and its decoders on the golden vectors of FORMAT-SPEC.md.
//
// Every format of hy4_flash_quant / _units / _gemv (F32, BF16, Q8_0, Q3_K, Q4_K, Q6_K, IQ2_XXS) goes through the dense GEMV
// (xprep for the formats that read a prepared plane), for four tiles and for 1 and 3 tokens, and each output is compared with a
// float64 dot product of the spec's float64 expected values and the same activations:
//     |gpu - oracle| <= 1e-5 x sum_k |w_k x_k|           (the coordinator's bound, CLEAN-INTERFACES section 8(a))
// The weights are the golden vectors' blocks read as rows of one block (Q8_0: two blocks).  A Metal device is needed; no model.
//
//   hy4_quant_gpu_test [vector_dir]      exit 0 = all passed
#include "mtl_rt.h"
#include "own_quant.h"
#include "hy4_flash_kernels.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef HY4_VECTOR_DIR
#define HY4_VECTOR_DIR "tests/hy4_format_vectors"
#endif

namespace {

struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };

std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
std::vector<double> read_expected(const std::string& path) {
    std::vector<double> v;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) v.push_back(std::strtod(line.c_str(), nullptr));
    return v;
}

int plane_of(int type) {   // the prepared-x plane the format reads (kernels.h xprep_kind)
    return strata_hy4_flash_metal::xprep_kind(type);
}

struct Case {
    const char* name;
    int type;
    uint32_t n_in;
    std::vector<uint8_t> w;        // weight bytes
    std::vector<double> want;      // float64 weights, row-major [n_out][n_in]
};

int g_fail = 0, g_checks = 0;

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : HY4_VECTOR_DIR;
    std::vector<Case> cases;
    auto add = [&](const char* name, const char* file, int type, uint32_t n_in) {
        Case c{name, type, n_in, read_bin(dir + "/" + file + ".bin"), read_expected(dir + "/" + file + ".expected.txt")};
        if (c.w.empty() || c.want.empty() || c.want.size() % n_in != 0) {
            std::printf("FAIL: cannot read the vector %s in %s\n", file, dir.c_str());
            std::exit(1);
        }
        cases.push_back(std::move(c));
    };
    add("Q8_0 ffn", "q8_0_ffn", hy4q::Q8_0, 64);
    add("Q8_0 embd", "q8_0_embd", hy4q::Q8_0, 32);
    add("BF16", "bf16_out", hy4q::BF16, 16);
    add("Q4_K gate", "q4k_gate", hy4q::Q4_K, 256);
    add("Q4_K down", "q4k_down", hy4q::Q4_K, 256);
    add("Q6_K down", "q6k_down", hy4q::Q6_K, 256);
    add("Q3_K gate", "q3k_gate", hy4q::Q3_K, 256);
    add("IQ2_XXS gate", "iq2xxs_gate", hy4q::IQ2_XXS, 256);
    {   // F32: the Q4_K gate's float32 values written out as F32 weights
        const Case& q = cases[3];
        Case c{"F32 (q4k_gate values)", hy4q::F32, 256, {}, q.want};
        c.w.resize(q.want.size() * 4);
        for (size_t i = 0; i < q.want.size(); ++i) {
            const float f = (float) q.want[i];
            std::memcpy(&c.w[4 * i], &f, 4);
        }
        for (size_t i = 0; i < q.want.size(); ++i) c.want[i] = (double) (float) q.want[i];
        cases.push_back(std::move(c));
    }

    mtl::Context cx;
    cx.lock_safe_math();
    std::printf("device: %s\n", cx.device_name().c_str());
    std::string why;
    const int lib = cx.compile_try(strata_hy4_flash_metal::hy4_flash_kernel_files(), strata_hy4_flash_metal::hy4_flash_prelude(), false, &why);
    if (lib < 0) {
        std::printf("FAIL: the hy4-flash library does not compile:\n%s\n", why.c_str());
        return 1;
    }
    std::printf("the hy4-flash library compiled (%zu files, prelude NO_GGML_COMMON)\n", strata_hy4_flash_metal::hy4_flash_kernel_files().size());
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep");

    const strata_hy4_flash_metal::GemvTile tiles[] = {{32, 1, 4, 1}, {8, 1, 4, 1}, {32, 2, 8, 2}, {4, 2, 4, 1}};
    for (const Case& c : cases) {
        const uint32_t n_in = c.n_in;
        const uint32_t n_out = (uint32_t) (c.want.size() / n_in);
        const uint32_t rb = (uint32_t) hy4q::row_bytes(c.type, n_in);
        if ((size_t) rb * n_out != c.w.size()) {
            std::printf("FAIL %s: %zu weight bytes, want %u\n", c.name, c.w.size(), rb * n_out);
            ++g_fail;
            continue;
        }
        mtl::Buffer W = cx.alloc(c.w.size() + 512);
        std::memcpy(W.ptr, c.w.data(), c.w.size());
        for (int nt : {1, 3}) {
            mtl::Buffer x = cx.alloc(4 * (size_t) n_in * nt);
            std::vector<double> xd((size_t) n_in * nt);
            uint32_t seed = 12345u + (uint32_t) c.type;
            for (size_t i = 0; i < xd.size(); ++i) {
                seed = seed * 1664525u + 1013904223u;
                const float f = ((float) (seed >> 8) / 8388608.0f) - 1.0f;   // [-1, 1)
                x.as<float>()[i] = f;
                xd[i] = (double) f;
            }
            const size_t plane = (size_t) 4 * n_in * nt;
            mtl::Buffer xp = cx.alloc(4 * (4 * (size_t) n_in * nt + (size_t) n_in / 16 * nt));
            {
                mtl::Dispatch d;
                d.p = &pprep;
                const uint32_t n = n_in, ntk = (uint32_t) nt;
                d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(ntk)};
                d.tg[0] = 256;
                d.grid[0] = (n_in / 16 * nt + 255) / 256;
                cx.run({d});
            }
            for (const auto& t : tiles) {
                // the tile must fit the units of a row: a K split needs units >= KS, a lane wants >= 1
                const int unit = hy4q::block_elems(c.type) == 1 ? 16 : (int) (c.type == hy4q::IQ2_XXS ? 16 : 32);
                if ((int) n_in / unit < t.ks) continue;
                mtl::Pipeline p = cx.pipeline(lib, t.name(c.type), mtl::Constants().i(0, nt));
                mtl::Buffer y = cx.alloc(4 * (size_t) n_out * nt);
                GemvArgs a{n_in, n_out, (uint32_t) nt, rb, n_in, n_out};
                mtl::Dispatch d;
                d.p = &p;
                d.args = {mtl::Arg::B(W), mtl::Arg::B(xp, plane * plane_of(c.type)), mtl::Arg::B(xp, plane * 4), mtl::Arg::B(y), mtl::Arg::V(a)};
                d.grid[0] = (n_out + t.rows_per_tg() - 1) / t.rows_per_tg();
                d.tg[0] = (uint32_t) t.sg * 32;
                cx.run({d});
                double worst = 0;
                size_t bad = 0;
                for (int tk = 0; tk < nt; ++tk)
                    for (uint32_t r = 0; r < n_out; ++r) {
                        double dot = 0, sabs = 0;
                        for (uint32_t k = 0; k < n_in; ++k) {
                            const double term = c.want[(size_t) r * n_in + k] * xd[(size_t) tk * n_in + k];
                            dot += term;
                            sabs += std::fabs(term);
                        }
                        const double got = (double) y.as<float>()[(size_t) tk * n_out + r];
                        const double err = std::fabs(got - dot), bound = 1e-5 * sabs + 1e-30;
                        worst = std::fmax(worst, err / bound);
                        ++g_checks;
                        if (!(err <= bound)) {
                            if (bad++ < 3) std::printf("    %s tile %s tok %d row %u: gpu %.9g oracle %.9g (sum|wx| %.3g)\n", c.name, t.name(c.type).c_str(), tk, r, got, dot, sabs);
                        }
                    }
                if (bad) ++g_fail;
                std::printf("%-22s %-18s tokens %d: %2u rows, worst error / bound = %.3g%s\n", c.name, t.name(c.type).c_str(), nt, n_out, worst,
                            bad ? "   <-- FAIL" : "");
            }
        }
    }
    std::printf("%s: %d outputs checked, %d failing runs\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
