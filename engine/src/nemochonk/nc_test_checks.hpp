// Shared host/device-parity test predicates. Test-only; no production dispatch.
#pragma once

#include "nc_gguf.hpp"
#include <cmath>

namespace nc_test {
inline bool legacy_iq(strata::nemochonk::NcQuantType qt) noexcept {
    using Q = strata::nemochonk::NcQuantType;
    return qt == Q::IQ2_XXS || qt == Q::IQ2_XS || qt == Q::IQ1_S || qt == Q::IQ2_S || qt == Q::IQ4_XS;
}

inline bool run_dense_m(strata::nemochonk::NcQuantType qt, int m) noexcept {
    using Q = strata::nemochonk::NcQuantType;
    return m <= 6 || qt == Q::Q4_K || qt == Q::Q6_K || qt == Q::Q5_K || qt == Q::Q3_K ||
           qt == Q::Q8_0 || legacy_iq(qt);
}

inline bool finite_cosine(double dot, double na, double nb, double cosine, double threshold) noexcept {
    return std::isfinite(dot) && std::isfinite(na) && std::isfinite(nb) && na > 0.0 && nb > 0.0 &&
           std::isfinite(cosine) && cosine > threshold;
}
} // namespace nc_test
