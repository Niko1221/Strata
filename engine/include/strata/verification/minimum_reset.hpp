#pragma once
#include "reset_margin.hpp"
#include <span>
#include <vector>

namespace strata::verification {
// Fixed tests only (DOI 10.5281/zenodo.25164508). Code 0 means never reset;
// code s+1 means last reset at s. Each row includes its immediate reset cell.
using TestRow = std::vector<std::uint8_t>;
enum class Status { malformed, unsafe_reset, reachable_hole, minimum };
struct Certificate {
    Status status = Status::malformed;
    std::size_t checked_rows = 0;
    std::vector<std::size_t> minima, resets;
};

// Unit costs. A minimum is relative to the supplied table, not a claim about
// real logits. No partial schedule escapes on failure. Input borrowed only.
[[nodiscard]] inline Certificate certify(std::span<const TestRow> rows) {
    Certificate out;
    std::size_t first = 0, last = 0;
    for (std::size_t t = 0; t < rows.size(); ++t) {
        const auto& row = rows[t];
        if (row.size() != t + 2) return {Status::malformed, t, {}, {}};
        for (auto cell : row)
            if (cell > 1) return {Status::malformed, t, {}, {}};
        if (!row.back()) return {Status::unsafe_reset, t, {}, {}};
        // Reachable codes form [first,t] by induction. Earlier holes do not matter.
        while (!row[first]) ++first;
        for (auto j = first + 1; j < row.size(); ++j)
            if (!row[j]) return {Status::reachable_hole, t, {}, {}};
        out.minima.push_back(first);
        if (last < first) {
            last = t + 1;
            out.resets.push_back(t);
        }
    }
    out.status = Status::minimum;
    out.checked_rows = rows.size();
    return out;
}
} // namespace strata::verification
