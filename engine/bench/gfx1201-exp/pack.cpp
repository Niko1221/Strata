#include "../../src/kernels/cpu/gfx1201_exp.hpp"
#include "../../src/kernels/cpu/gfx1201_exp_table.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strata::kernels::cpu::gfx1201_exp;
using Words = std::vector<uint32_t>;

static void read_words(FILE* file, Words& words) {
    if (!file || fread(words.data(), sizeof(uint32_t), words.size(), file) != words.size())
        throw std::runtime_error("Incomplete calibration data");
}

// Store one anchor and a transition mask per group. If a cell has two transitions,
// retry this binade with narrower cells.
static bool encode(const Words& input, bool rising, unsigned shift, Words& output) {
    const unsigned stride = 32u << shift;
    output.clear();
    for (unsigned first = 0; first < input.size(); first += stride) {
        const size_t at = output.size();
        output.resize(at + 2 + shift, 0);
        output[at] = input[first];
        for (unsigned j = 1; j < stride; ++j) {
            const uint32_t a = input[first + j - 1], b = input[first + j];
            const uint32_t delta = rising ? b - a : a - b;
            if (!delta) continue;
            const unsigned lane = j >> shift, bit = 1u << lane;
            if (delta != 1 || (output[at + 1] & bit)) return false;
            output[at + 1] |= bit;
            if (shift) {
                const unsigned offset = j & ((1u << shift) - 1), where = lane * shift;
                const uint64_t word = uint64_t(offset) << (where & 31);
                output[at + 2 + (where >> 5)] |= uint32_t(word);
                if (word >> 32) output[at + 3 + (where >> 5)] |= uint32_t(word >> 32);
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: pack POSITIVE_GRID NEGATIVE_GRID REFERENCE OUTPUT\n");
        return 2;
    }
    Words result(payload), grid(1 << 24), ref(1 << 23), chunk;
    for (unsigned side = 0; side < 2; ++side) {
        FILE* file = fopen(argv[1 + side], "rb");
        read_words(file, grid);
        fclose(file);
        for (unsigned i = 0; i < grid.size(); i += 32) {
            uint32_t mask = 0;
            for (unsigned j = 1; j < 32; ++j) {
                const uint32_t a = grid[i + j - 1], b = grid[i + j];
                const uint32_t delta = side ? a - b : b - a;
                if (delta > 1) throw std::runtime_error("Grid exceeds the one-ULP bound");
                mask |= delta << (j - 1);
            }
            result.push_back(grid[i]);
            result.push_back(mask);
        }
    }

    FILE* file = fopen(argv[3], "rb");
    for (unsigned sign = 0; sign < 2; ++sign) {
        for (unsigned bin = low; bin < high; bin += 1u << 23) {
            read_words(file, ref);
            if (bin >= half) continue;
            const unsigned i = (bin - low) >> 23;
            unsigned shift = std::min(18u, 25 - i);
            while (!encode(ref, sign, shift, chunk)) {
                if (!shift) throw std::runtime_error("Small-input binade exceeds the one-ULP bound");
                --shift;
            }
            const unsigned descriptor = meta + (sign * 26 + i) * 2;
            result[descriptor] = result.size();
            result[descriptor + 1] = shift;
            result.insert(result.end(), chunk.begin(), chunk.end());
        }
    }

    // Padding permits a two-word threshold load at the end of the last group.
    result.resize(result.size() + 2, 0);
    result[0] = 0x52444e34;
    result[1] = result.size();
    strata::artifact::Sha256 hash;
    hash.update(reinterpret_cast<const uint8_t*>(result.data()), result.size() * sizeof(uint32_t));
    if (result.size() * sizeof(uint32_t) != table_bytes || hash.finish() != table_digest) {
        std::fprintf(stderr, "Calibration differs from the supported gfx1201 table.\n");
        return 1;
    }
    rewind(file);
    uint64_t errors = 0;
    for (unsigned sign = 0; sign < 2; ++sign) {
        for (unsigned bin = low; bin < high; bin += 1u << 23) {
            read_words(file, ref);
            for (unsigned i = 0; i < ref.size(); ++i) {
                const uint32_t word = (sign << 31) | (bin + i);
                const float value = exp_neg_gate(from_bits(word), result.data());
                uint32_t actual;
                std::memcpy(&actual, &value, sizeof(actual));
                if (actual != ref[i] && ++errors < 8)
                    printf("mismatch %08x %08x %08x\n", word, actual, ref[i]);
            }
        }
    }
    fclose(file);
    printf("bytes %zu compared %u errors %llu\n", result.size() * 4, 2 * (high - low),
           static_cast<unsigned long long>(errors));
    if (errors)
        return 1;
    FILE* out = fopen(argv[4], "wb");
    if (!out)
        return 2;
    const bool complete = fwrite(result.data(), sizeof(uint32_t), result.size(), out) == result.size();
    return fclose(out) != 0 || !complete;
}
