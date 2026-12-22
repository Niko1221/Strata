// CTest checks the actual production Muse DONE layout, not the retired runtime's copy.
#include "../src/museglimmer/muse_protocol.hpp"

int main() {
    strata::museglimmer::emit_done(stdout, 16, 32, 125.0, 500.0, "length", 7, 11, 19);
    return 0;
}
