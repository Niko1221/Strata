#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace spin8_g128 {
using Bank = std::array<std::array<double,64>,9>;
using Row = std::array<float,128>;
struct Group { std::uint16_t scale_bits; std::array<std::uint16_t,16> words; };
static_assert(sizeof(Group)==34);

// Native host words, not a file parser. The caller supplies a validated SO(8) bank.
inline std::optional<Row> decode(const Group& group, const Bank& bank) {
    const unsigned magnitude = group.scale_bits & 0x7fff;
    if (!magnitude || magnitude >= 0x7c00) return std::nullopt;
    const bool uniform = (group.scale_bits & 0x8000) != 0;
    const int exponent = int(magnitude >> 10);
    const double scale = std::ldexp(double((magnitude & 1023) + (exponent ? 1024 : 0)),
                                    exponent ? exponent-25 : -24);
    // Identity codes omit exactly the two-active-coordinate vectors.
    static const auto identity = [] {
        std::array<unsigned,6449> ranks{};
        unsigned count = 0;
        for (unsigned r=0; r<6561; ++r) {
            unsigned n=0, z=r;
            for (int j=0; j<8; ++j, z/=3) n += z%3 != 1;
            if (n!=2) ranks.at(count++)=r;
        }
        return ranks;
    }();
    std::array<double,128> x{};
    for (unsigned b=0; b<16; ++b) {
        const unsigned w=group.words[b];
        if (!uniform && w>=65498) return std::nullopt;
        const unsigned frame=w/6561;
        unsigned rank=uniform ? w : (frame<9 ? w%6561 : identity[w-59049]);
        for (unsigned i=0; i<8; ++i) {
            const double v=uniform ? double(rank%4)-1.5 : double(rank%3)-1.;
            rank /= uniform ? 4u : 3u;
            if (uniform || frame==9) x[8*b+i]=v;
            else for (unsigned j=0; j<8; ++j) x[8*b+j]+=v*bank[frame][8*i+j];
        }
    }
    for (double& v:x) v*=scale;
    for (unsigned stride=1; stride<128; stride*=2)
        for (unsigned j=0; j<128; ++j) if (!(j&stride)) {
            const double a=x[j], b=x[j+stride];
            x[j]=a+b; x[j+stride]=a-b;
        }
    Row output{};
    for (unsigned j=0; j<128; ++j) {
        output[j]=static_cast<float>(x[j]/std::sqrt(128.));
        if (!std::isfinite(output[j])) return std::nullopt;
    }
    return output;
}
} // namespace spin8_g128
