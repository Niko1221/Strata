// Compare grouped CPU expert jobs with the same jobs run independently.
#include "ncx_cpu_expert.hpp"
#include "ncx_iq_codec.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using namespace ncx;
    // Both matrices contain 768 x 4096 weights. IQ2_XXS uses fewer bytes per block.
    const uint32_t bytes = (768 * 4096 / 256) * iq_sb_bytes(DC_IQ2_S);
    std::vector<uint8_t> weights(3 * bytes, 0x10);
    std::fill(weights.begin() + 2 * bytes, weights.end(), 0x11);
    uint8_t e8p[256 * 8]{};
    NcxCpuExpertPool pool(2, e8p);
    if (!pool.force_isa("scalar")) return 1;

    using Row = std::array<float, 768>;
    Row x{}, z{};
    x[0] = 1.f;
    z[0] = 2.f;
    NcxCpuExpertJob first{weights.data(), bytes, DC_IQ2_S, DC_IQ2_S, 0, x.data(), nullptr, nullptr};
    int failures = 0;
    auto check = [&](const char* name, NcxCpuExpertJob second) {
        Row expected[2]{}, actual[2]{};
        NcxCpuExpertJob jobs[]{first, second};
        jobs[1].z = z.data();
        pool.set_grouping(false);
        for (int i = 0; i < 2; ++i) jobs[i].y = expected[i].data();
        pool.run(jobs, 2);
        pool.set_grouping(true);
        for (int i = 0; i < 2; ++i) jobs[i].y = actual[i].data();
        pool.run(jobs, 2);
        for (int i = 0; i < 2; ++i) {
            int diff = 0;
            for (size_t j = 0; j < expected[i].size(); ++j)
                if (!std::isfinite(expected[i][j]) || actual[i][j] != expected[i][j]) ++diff;
            std::printf("%s job %d: %d/768 mismatches\n", name, i, diff);
            failures += diff != 0;
        }
    };

    check("same expert", first);
    auto other = first;
    other.w2off = 2 * bytes;
    check("W2 offset", other);
    other = first;
    other.c1 = DC_IQ2_XXS;
    check("W1 codec", other);
    other = first;
    other.c2 = DC_IQ2_XXS;
    check("W2 codec", other);
    other = first;
    other.flags = 2;
    check("W2 rotation", other);
    first.w2_ptr = weights.data() + bytes;
    other = first;
    other.w2_ptr = weights.data() + 2 * bytes;
    check("W2 pointer", other);
    return failures ? 1 : 0;
}
