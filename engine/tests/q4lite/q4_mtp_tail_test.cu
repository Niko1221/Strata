#include "q4_mtp_tail.hpp"
#include <cstdio>
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"failed: %s\n", #x); return 1; } } while(false)
int main(int argc, char** argv) {
    REQUIRE(argc == 3);
    using namespace strata;
    GgufFile file(argv[1], {}, true), trunk(argv[2], {}, true);
    using namespace mtp_tail;
    auto result = inspect(file, false);
    if (!result.empty()) std::fprintf(stderr,"%s\n", result.c_str());
    REQUIRE(result.empty());
    REQUIRE(!inspect(file, true).empty());
    REQUIRE(!inspect(trunk, false).empty());
    auto tensors = file.tensors();
    auto bad = [&] { return !directory(tensors, file.file_size()-file.data_start()).empty(); };
    REQUIRE(!bad());
    for (auto& t : tensors) if (t.name.starts_with("blk.40.")) {
        auto save = t;
        t.shape[0]++; REQUIRE(bad()); t = save;
        t.type = 999; REQUIRE(bad()); t = save;
        t.name = "blk.41.extra"; REQUIRE(bad()); t = save;
        t.offset = UINT64_MAX; REQUIRE(bad()); t = save;
    }
    tensors.push_back(tensors.front()); REQUIRE(bad());
    std::puts("40+1 structural checks passed; no activation");
}
