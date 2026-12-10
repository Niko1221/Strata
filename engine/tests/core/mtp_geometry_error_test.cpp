// MTP geometry diagnostics, including missing sidecar fields: no GPU needed.
#include "strata/core/mtp_geometry_error.hpp"
#include <cstdio>
#include <cstdint>
#include <limits>

int main() {
    using strata::core::mtp_geometry_text;
    int failed = 0;
    const auto check = [&](bool ok) { if (!ok) ++failed; };
    check(mtp_geometry_text(256, 2048, 512) == "n_expert=256, n_embd=2048, n_ff=512");
    check(mtp_geometry_text(512, 2560, 640) == "n_expert=512, n_embd=2560, n_ff=640");
    check(mtp_geometry_text(0, -1, std::numeric_limits<int64_t>::max()) ==
          "n_expert=unknown, n_embd=unknown, n_ff=unknown");
    if (failed) std::fprintf(stderr, "mtp_geometry_error_test: %d failures\n", failed);
    return failed ? 1 : 0;
}
