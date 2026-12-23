// Compare short-window expert pairing with the original per-pair kernels.
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

struct ExpertDesc { uint64_t off; int gu_code, dn_code, dn_off, body_bytes; };
struct Args { int layer_base, topk, n_embd, n_ff, n_tok, sxd; };

int main() {
    constexpr int N = 512, FF = 256, T = 6, K = 4, E = 8, P = T * K;
    constexpr int ids[P] = {0, 1, 2, 3, 0, 4, 5, 6, 0, 1, 4, 7,
                            0, 2, 5, 7, 0, 1, 2, 6, 0, 3, 5, 7};
    constexpr int block_bytes[9] = {0, 58, 70, 102, 134, 166, 198, 70, 262};
    mtl::Context cx;
    auto lib = cx.compile({"sk_codes.metal", "q4m_moe.metal"}, "");
    auto plan = cx.pipeline(lib, "q4m_pair_plan");
    auto gu = cx.pipeline(lib, "q4m_moe_gu"), gu_pair = cx.pipeline(lib, "q4m_moe_gu_pair");
    auto dn = cx.pipeline(lib, "q4m_moe_dn"), dn_pair = cx.pipeline(lib, "q4m_moe_dn_pair");
    auto act = cx.pipeline(lib, "q4m_moe_act");
    auto routing = cx.alloc(sizeof(ids)), mates = cx.alloc(sizeof(ids));
    std::memcpy(routing.ptr, ids, sizeof(ids));
    auto desc = cx.alloc(E * sizeof(ExpertDesc)), x = cx.alloc(T * N * 4);
    auto hidden = cx.alloc(P * FF * 4), hpair = cx.alloc(hidden.bytes);
    auto gout = cx.alloc(P * 2 * FF * 4), gpair = cx.alloc(gout.bytes);
    auto y = cx.alloc(P * N * 4), ypair = cx.alloc(y.bytes);
    ref::Rng rng(73);
    for (int i = 0; i < T * N; ++i) x.as<float>()[i] = rng.sym();

    double worst = 0;
    for (int sxd : {0, 1}) {
        std::vector<uint8_t> bytes;
        auto* experts = desc.as<ExpertDesc>();
        for (int e = 0; e < E; ++e) {
            bytes.resize((bytes.size() + 7) & ~size_t(7));
            const size_t off = bytes.size();
            const int gcode = e + 1, dcode = E - e;
            const int scaled = sxd ? 2 * FF : 0;
            bytes.resize(off + scaled);
            for (int i = 0; i < scaled; i += 2) bytes[off + i + 1] = 0x3c;
            auto append = [&](int code, int size) {
                const int block = block_bytes[code];
                for (int i = 0; i < size; ++i) {
                    const size_t begin = bytes.size();
                    bytes.resize(begin + block, 0);
                    bytes[begin + 1] = 0x24; // positive, small half scale
                    for (int j = 2; j < block; ++j)
                        bytes[begin + j] = uint8_t(rng.next() % (code == 1 ? 243 : 256));
                }
            };
            append(gcode, 2 * FF * (N / 256));
            const int down = int(bytes.size() - off);
            append(dcode, N * (FF / 256));
            experts[e] = {off, gcode, dcode, down, int(bytes.size() - off)};
        }
        auto weights = cx.alloc(bytes.size());
        std::memcpy(weights.ptr, bytes.data(), bytes.size());
        cx.keep_resident(weights, true);
        for (int e = 0; e < E; ++e) experts[e].off = cx.gpu_address(weights, size_t(experts[e].off));
        const Args args{0, K, N, FF, T, sxd};
        mtl::Dispatch pl;
        pl.p = &plan;
        pl.args = {mtl::Arg::B(routing), mtl::Arg::B(mates), mtl::Arg::V(args)};
        pl.grid[0] = 1;
        pl.tg[0] = 128;
        cx.run({pl});
        int previous[E];
        int expected[P];
        std::fill_n(previous, E, -1);
        std::fill_n(expected, P, -1);
        for (int p = 0; p < P; ++p) {
            int& first = previous[ids[p]];
            if (first < 0) first = p;
            else {
                expected[first] = p;
                expected[p] = -2;
                first = -1;
            }
        }
        if (!std::equal(expected, expected + P, mates.as<int>())) return 1;

        auto project = [&](const mtl::Pipeline& pipeline, mtl::Buffer& in, mtl::Buffer& out, int rows, bool paired) {
            std::fill_n(out.as<float>(), out.bytes / 4, std::numeric_limits<float>::quiet_NaN());
            mtl::Dispatch d;
            d.p = &pipeline;
            d.args = {mtl::Arg::B(weights), mtl::Arg::B(desc), mtl::Arg::B(routing), mtl::Arg::B(in), mtl::Arg::B(out), mtl::Arg::V(args)};
            if (paired) d.args.push_back(mtl::Arg::B(mates));
            d.grid[0] = rows / 4;
            d.grid[1] = P;
            d.tg[0] = 128;
            cx.run({d});
        };
        auto activate = [&](mtl::Buffer& in, mtl::Buffer& out) {
            mtl::Dispatch d;
            d.p = &act;
            d.args = {mtl::Arg::B(weights), mtl::Arg::B(desc), mtl::Arg::B(routing), mtl::Arg::B(in), mtl::Arg::B(out), mtl::Arg::V(args)};
            d.grid[0] = P;
            d.tg[0] = 32 * (FF / 128);
            cx.run({d});
        };
        project(gu, x, gout, 2 * FF, false);
        project(gu_pair, x, gpair, 2 * FF, true);
        activate(gout, hidden);
        activate(gpair, hpair);
        project(dn, hidden, y, N, false);
        project(dn_pair, hpair, ypair, N, true);
        auto compare = [&](mtl::Buffer& a, mtl::Buffer& b) {
            for (size_t i = 0; i < a.bytes / 4; ++i) {
                const float v = a.as<float>()[i], w = b.as<float>()[i];
                if (!std::isfinite(v) || !std::isfinite(w)) return false;
                worst = std::max(worst, double(std::abs(v - w)) / std::max(1.f, std::abs(v)));
            }
            return true;
        };
        if (!compare(gout, gpair) || !compare(y, ypair)) return 1;
        cx.keep_resident(weights, false);
        cx.free(weights);
    }
    std::printf("Q4M expert pair parity: maximum normalized error %.8g\n", worst);
    return worst <= 1e-5 ? 0 : 1;
}
