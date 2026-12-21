// CTest checks the wire format consumed by serve.server.StrataEngine._parse_done.
#include "../src/glimmer/glimmer_protocol.hpp"

int main() {
    strata::glimmer::RunStats stats;
    stats.pp_s = 0.125;
    stats.decode_s = 0.5;
    stats.drafts_offered = 11;
    stats.drafts_accepted = 7;
    stats.cached_tokens = 19;
    strata::glimmer::print_done(16, 32, "length", stats, stats.pp_s * 1000.0);
}
