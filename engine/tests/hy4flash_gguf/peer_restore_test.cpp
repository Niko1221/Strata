#include "strata/hy4flash_gguf/peer_tier.hpp"

#include <cstdio>
#include <string>

int main() {
    std::string err;
    if (!strata::hy4_flash::run_peer_borrow_restore_self_test(err)) {
        std::fprintf(stderr, "peer_restore_test: FAIL: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "peer_restore_test: PASS\n");
    return 0;
}
