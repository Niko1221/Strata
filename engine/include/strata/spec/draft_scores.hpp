#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::spec::linear {

// A committed output row, after aligning the two runs by request and ordinal.
// The caller supplies the target vocabulary size independently of both dumps.
struct ScoreRow {
    int slot;
    std::uint64_t generation;
    int ordinal;
    int position;
    int token;
    const float* scores;
    int count;
};

enum class Match { missing, misaligned, different_token, nonfinite, different_score, exact };

inline Match compare_committed(const ScoreRow& reference, const ScoreRow& trial, int vocabulary) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (vocabulary <= 0 || !reference.scores || !trial.scores ||
        reference.count != vocabulary || trial.count != vocabulary) return Match::missing;
    if (reference.slot < 0 || reference.ordinal < 0 || reference.position < 0 ||
        reference.slot != trial.slot || reference.generation != trial.generation ||
        reference.ordinal != trial.ordinal || reference.position != trial.position) return Match::misaligned;
    if (reference.token < 0 || reference.token >= vocabulary ||
        reference.token != trial.token) return Match::different_token;
    for (int i = 0; i < vocabulary; ++i) {
        std::uint32_t a, b;
        std::memcpy(&a, reference.scores + i, sizeof(a));
        std::memcpy(&b, trial.scores + i, sizeof(b));
        // Use the FP32 exponent bits so fast-math cannot assume finite values.
        if ((a & 0x7f800000u) == 0x7f800000u || (b & 0x7f800000u) == 0x7f800000u) return Match::nonfinite;
        if (a != b) return Match::different_score;
    }
    return Match::exact;
}

} // namespace strata::spec::linear
