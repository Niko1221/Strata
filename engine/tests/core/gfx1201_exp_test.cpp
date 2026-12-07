#include "../../src/kernels/cpu/gfx1201_exp.hpp"
#include "../../src/kernels/cpu/gfx1201_exp_table.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace exp1201 = strata::kernels::cpu::gfx1201_exp;

static uint32_t bits(float v) {
    uint32_t result;
    std::memcpy(&result, &v, sizeof(v));
    return result;
}

static bool invalid_files() {
    char name[] = "/tmp/strata-gfx1201-test-XXXXXX";
    int fd = mkstemp(name);
    if (fd < 0)
        return false;
    const bool empty_rejected = !exp1201::load_table(name);
    // A correctly sized file with invalid indices must be rejected before lookup.
    const bool invalid = ftruncate(fd, exp1201::table_bytes) == 0 && !exp1201::load_table(name);
    close(fd);
    unlink(name);
    return empty_rejected && invalid && !exp1201::load_table(name);
}

int main(int argc, char** argv) {
    if (!exp1201::supported_arch("gfx1201") || !exp1201::supported_arch("gfx1201:xnack-") ||
        exp1201::supported_arch("gfx1200") || exp1201::supported_arch("gfx12010") ||
        exp1201::supported_arch("") || !invalid_files() || exp1201::load_table(nullptr))
        return 1;

    // Deliberately keep the reference optional: the standalone target runs without a GPU or pack.
    const auto words = argc == 2 ? exp1201::load_table(argv[1]) : nullptr;
    if (argc > 2 || (argc == 2 && !words))
        return 1;
    constexpr uint32_t samples[][2] = {
        {0x00000000, 0x3f800000}, {0x80000000, 0x3f800000}, {0x32000000, 0x3f800000},
        {0x337fffff, 0x3f7fffff}, {0x3b123457, 0x3f7f6df5}, {0xbc181234, 0x3f81318f},
        {0x3effffff, 0x3f1b4598}, {0x3f000000, 0x3f1b4598}, {0xbf000000, 0x3fd3094c},
        {0xc0123456, 0x411d1fa8}, {0x41f80000, 0x291b0917}, {0xc2b20000, 0x7f800000},
        {0x7f800000, 0}, {0xff800000, 0x7f800000}
    };
    for (const auto& sample : samples) {
        const float gate = exp1201::from_bits(sample[0]);
        if (bits(exp1201::exp_neg_gate(gate, nullptr)) != bits(std::exp2(-gate * 1.4426950408889634f)))
            return 1;
        if (words && bits(exp1201::exp_neg_gate(gate, words.get())) != sample[1])
            return 1;
    }
    if (words && !std::isnan(exp1201::exp_neg_gate(std::numeric_limits<float>::quiet_NaN(), words.get())))
        return 1;
    return 0;
}
