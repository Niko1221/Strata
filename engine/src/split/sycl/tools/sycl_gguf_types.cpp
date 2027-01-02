// sycl_gguf_types: which tensor types a GGUF shard holds and whether the split engine's reader (src/gguf.cpp, type_info) knows each one.  Reads only the header, parses
// it on its own (so a type the engine does not know is listed, not a failure), no GPU, no model load.
// usage: split_sycl_gguf_types SHARD.gguf
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

std::FILE* f = nullptr;
template <class T>
T rd() {
    T v;
    if (std::fread(&v, sizeof v, 1, f) != 1) {
        std::fprintf(stderr, "short read\n");
        std::exit(1);
    }
    return v;
}
std::string rstr() {
    const uint64_t n = rd<uint64_t>();
    std::string s(n, '\0');
    if (n && std::fread(&s[0], 1, n, f) != n) std::exit(1);
    return s;
}
void skip_value(uint32_t t);
void skip_value(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: rd<uint8_t>(); break;
        case 2: case 3: rd<uint16_t>(); break;
        case 4: case 5: case 6: rd<uint32_t>(); break;
        case 10: case 11: case 12: rd<uint64_t>(); break;
        case 8: rstr(); break;
        case 9: {
            const uint32_t et = rd<uint32_t>();
            const uint64_t n = rd<uint64_t>();
            if (et == 8) for (uint64_t i = 0; i < n; ++i) rstr();
            else if (et == 9) for (uint64_t i = 0; i < n; ++i) skip_value(9);
            else {
                const int sz = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : (et == 4 || et == 5 || et == 6) ? 4 : 8;
                std::fseek(f, (long) (n * sz), SEEK_CUR);
            }
            break;
        }
        default: std::fprintf(stderr, "bad kv type %u\n", t); std::exit(1);
    }
}

// the GGUF type numbers: name, and whether src/gguf.cpp type_info() takes it (Q2_0 = 42 is Strata's)
struct TN { int id; const char* name; bool known; };
const TN kTypes[] = {{0, "F32", true}, {1, "F16", true}, {2, "Q4_0", true}, {3, "Q4_1", true}, {6, "Q5_0", true}, {7, "Q5_1", true}, {8, "Q8_0", true},
                     {10, "Q2_K", true}, {11, "Q3_K", true}, {12, "Q4_K", true}, {13, "Q5_K", true}, {14, "Q6_K", true}, {15, "Q8_K", false},
                     {16, "IQ2_XXS", false}, {17, "IQ2_XS", false}, {18, "IQ3_XXS", true}, {20, "IQ4_NL", true}, {21, "IQ3_S", true}, {22, "IQ2_S", true},
                     {23, "IQ4_XS", true}, {30, "BF16", true}, {42, "Q2_0", true}};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: split_sycl_gguf_types SHARD.gguf\n");
        return 2;
    }
    f = std::fopen(argv[1], "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4)) {
        std::fprintf(stderr, "not a GGUF file\n");
        return 1;
    }
    const uint32_t ver = rd<uint32_t>();
    const uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>();
    for (uint64_t i = 0; i < nkv; ++i) {
        rstr();
        skip_value(rd<uint32_t>());
    }
    struct Agg { uint64_t n = 0; std::string first; };
    std::map<uint32_t, Agg> by;
    for (uint64_t i = 0; i < nt; ++i) {
        const std::string name = rstr();
        const uint32_t nd = rd<uint32_t>();
        for (uint32_t d = 0; d < nd; ++d) rd<uint64_t>();
        const uint32_t type = rd<uint32_t>();
        rd<uint64_t>();
        Agg& a = by[type];
        if (!a.n++) a.first = name;
    }
    std::printf("GGUF v%u: %llu tensors\n", ver, (unsigned long long) nt);
    for (const auto& kv : by) {
        const char* nm = "?";
        bool known = false;
        for (const TN& t : kTypes)
            if ((uint32_t) t.id == kv.first) { nm = t.name; known = t.known; }
        std::printf("  type %3u %-8s %6llu tensors  %s   e.g. %s\n", kv.first, nm, (unsigned long long) kv.second.n, known ? "read by the split engine" : "NOT read by the split engine", kv.second.first.c_str());
    }
    return 0;
}
