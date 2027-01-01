// Host-only regression coverage for legacy NemoChonk GGUF IQ formats.
#include "nc_cpu_mxfp4.hpp"
#include "ncx/ncx_iq_codec.cuh"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

using namespace strata::nemochonk;

namespace {

struct Case {
    uint32_t gid;
    NcQuantType qt;
    int codec;
    const char* name;
    size_t bytes;
};

constexpr std::array<Case, 5> kCases{{
    {16, NcQuantType::IQ2_XXS, ncx::DC_IQ2_XXS, "IQ2_XXS", 66},
    {17, NcQuantType::IQ2_XS,  ncx::DC_IQ2_XS,  "IQ2_XS",  74},
    {19, NcQuantType::IQ1_S,   ncx::DC_IQ1_S,   "IQ1_S",   50},
    {22, NcQuantType::IQ2_S,   ncx::DC_IQ2_S,   "IQ2_S",   82},
    {23, NcQuantType::IQ4_XS,  ncx::DC_IQ4_XS,  "IQ4_XS", 136},
}};

uint16_t f16_one() { return 0x3c00u; }

bool test_metadata() {
    bool ok = true;
    for (const auto& c : kCases) {
        NcQuantType got = NcQuantType::UNKNOWN;
        ok &= nc_qtype_from_gguf(c.gid, got) && got == c.qt;
        ok &= std::string_view(nc_qtype_name(c.qt)) == c.name;
        ok &= nc_qtype_block_elems(c.qt) == 256;
        ok &= nc_qtype_block_bytes(c.qt) == c.bytes;
        ok &= nc_qtype_row_bytes(c.qt, 512) == 2 * c.bytes;
        ok &= nc_qtype_is_kquant(c.qt);
        ok &= static_cast<int>(c.qt) == c.codec;
    }
    std::printf("[%s] five IQ GGUF mappings/names/geometry/classification\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_iq4_xs_golden() {
    std::array<uint8_t, 136> block{};
    const uint16_t one = f16_one();
    std::memcpy(block.data(), &one, 2);
    block[4] = 0x11; // groups 0/1: ls=1, effective scale=-31
    for (int i = 0; i < 16; ++i) block[8 + i] = static_cast<uint8_t>((15 - i) << 4 | i);

    std::array<float, 256> got{};
    if (!nc_dq::dequant_row_f32(NcQuantType::IQ4_XS, block.data(), got.data(), 256)) return false;
    bool ok = true;
    for (int i = 0; i < 16; ++i) {
        ok &= got[i] == -31.0f * static_cast<float>(ncx::iqtab::kvalues_iq4nl[i]);
        ok &= got[16 + i] == -31.0f * static_cast<float>(ncx::iqtab::kvalues_iq4nl[15 - i]);
    }
    std::array<float, 256> probe{};
    for (int i = 0; i < 256; ++i) probe[i] = static_cast<float>((i % 13) - 6) / 7.0f;
    double ref = 0.0;
    for (int i = 0; i < 256; ++i) ref += static_cast<double>(got[i]) * probe[i];
    const float p2 = ncx::iq_dot_sb_host(ncx::DC_IQ4_XS, block.data(), probe.data());
    ok &= std::fabs(static_cast<double>(p2) - ref) <= 2e-5 * std::max(1.0, std::fabs(ref));
    std::printf("[%s] IQ4_XS golden dequant and clean-P2 parity\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_cpu_q8_dot() {
    std::mt19937 rng(0x49513135u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    bool ok = true;
    for (const auto& c : kCases) {
        std::vector<uint8_t> row(c.bytes * 2);
        for (auto& v : row) v = static_cast<uint8_t>(byte_dist(rng));
        const uint16_t one = f16_one();
        for (int sb = 0; sb < 2; ++sb) std::memcpy(row.data() + sb * c.bytes, &one, 2);
        std::array<float, 512> x{}, w{};
        for (float& v : x) v = x_dist(rng);
        std::array<NcCpuActQ8_1, 16> q8{};
        nc_quant_f32_to_q8_1_cpu(x.data(), q8.data(), 512);
        ok &= nc_dq::dequant_row_f32(c.qt, row.data(), w.data(), 512);
        double ref = 0.0;
        for (int b = 0; b < 16; ++b)
            for (int j = 0; j < 32; ++j)
                ref += static_cast<double>(w[b * 32 + j]) * q8[b].d * q8[b].qs[j];
        const float got = nc_kquant_dot_q8_1_cpu(c.qt, row.data(), q8.data(), 512);
        const bool same = std::fabs(static_cast<double>(got) - ref) <= 3e-5 * std::max(1.0, std::fabs(ref));
        std::printf("[%s] %-7s CPU Q8_1 dot parity (got=%.7g ref=%.7g)\n",
                    same ? "PASS" : "FAIL", c.name, got, ref);
        ok &= same;
    }
    return ok;
}

} // namespace

int main() {
    const bool ok = test_metadata() && test_iq4_xs_golden() && test_cpu_q8_dot();
    return ok ? 0 : 1;
}
