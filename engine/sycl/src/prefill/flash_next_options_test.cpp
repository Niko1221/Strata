// Query the production selectors in a fresh process for each CTest case.
// An output-only test cannot distinguish equivalent selection kernels.
#include "../flash_next_options.hpp"
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    namespace fn = strata::flash_next;
    std::string actual;
    auto add = [&](bool use, const char* operation) {
        if (!use) return;
        if (!actual.empty()) actual += ',';
        actual += operation;
    };
    add(fn::stream_topk(), "topk");
    add(fn::stream_verify(), "verify");
    add(fn::group_short(4095), "group");
    add(fn::expert_pair(), "pair");
    add(strata::bmg::flash_next_hc(), "hc");
    if (fn::group_short(2047) || fn::group_short(4096) ||
        fn::group_short(2048) != fn::group_short(4095))
        return 2;
    if (argc == 2 && actual == argv[1]) return 0;
    std::fprintf(stderr, "Expected %s, got %s\n", argc > 1 ? argv[1] : "(missing)", actual.c_str());
    return 1;
}
