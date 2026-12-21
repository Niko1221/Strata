// CTest checks the full 16-field DONE record consumed by serve.server.StrataEngine._parse_done.
#include "../src/glimmer/glimmer_protocol.hpp"

int main() {
    strata::glimmer::emit_done16(16, 32, 125.0, 500.0, "length", 7, 11, 19, 13);
    return 0;
}
