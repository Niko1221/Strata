#include "strata/core/logit_bias.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

int main() {
    std::vector<float> b;
    std::string err;
    auto check = [](bool ok) { if (!ok) { std::fprintf(stderr, "logit_bias parser regression\n"); std::exit(1); } };
    check(strata::core::parse_logit_bias("0:-100,2:1.25,3:-0.5", 4, b, err));
    check(b.size() == 4 && std::isinf(b[0]) && b[0] < 0 && b[1] == 0 && b[2] == 1.25f && b[3] == -0.5f);
    for (const char* text : {"", "0:", "0:NaN", "0:inf", "0:-101", "0:101", "4:0", "-1:0", "x:1",
                            "0:1,", "0:1,0:2", "0:1x", "0:-100,1:-100,2:-100,3:-100", "999999999999999999999:0"}) {
        check(!strata::core::parse_logit_bias(text, 4, b, err));
        check(b.empty());
    }
    std::string large;
    for (int i = 0; i < 103215; ++i) { if (i) large += ','; large += std::to_string(i) + ":-100"; }
    check(strata::core::parse_logit_bias(large, 248320, b, err));
    check(std::isinf(b[103214]) && b[103215] == 0 && b.size() == 248320);

    // A text row can have exactly the same byte count as a dense table.
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("strata-bias-" + std::to_string(std::random_device{}()));
    check(fs::create_directory(dir));
    auto load = [&](const char* name, const std::string& bytes, int vocab) {
        const auto file = dir / name;
        std::ofstream f(file, std::ios::binary);
        f.write(bytes.data(), bytes.size());
        f.close();
        check(f.good());
        err.clear();
        const bool ok = strata::core::load_logit_bias_file(file.string(), vocab, b, err);
        check(ok || (!err.empty() && b.empty()));
        return ok;
    };
    check(load("bias.txt", "0:1\n", 1) && b == std::vector<float>{1});
    check(load("bias", "0:-100,2:100\r\n", 3));
    const float ban = -std::numeric_limits<float>::infinity();
    check(b == std::vector<float>({ban, 0, 100}));
    check(!load("bias", std::string("0:1\0", 4), 1));
    check(!load("bias", "0:1\n0:2", 2));
    check(!load("bias", "0:1,0:2", 2));
    check(!load("bias", "", 1));
    check(!strata::core::load_logit_bias_file((dir / "missing").string(), 2, b, err));

    // Literal little-endian float32 values, independent of the loader.
    const std::string raw("\0\0\xc8\xc2\0\0\xa0\x3f\0\0\xc8\x42", 12);
    check(load("bias.f32", raw, 3) && b == std::vector<float>({ban, 1.25f, 100}));
    check(load("bias.bin", raw, 3) && b == std::vector<float>({ban, 1.25f, 100}));
    check(!load("bias.f32", raw, 0));
    check(!load("bias.f32", raw, 4));
    check(!load("bias.f32", raw + '\0', 3));
    for (const char* bad : {"\0\0\xca\xc2", "\0\0\xca\x42", "\0\0\xc0\x7f", "\0\0\x80\x7f", "\0\0\x80\xff"})
        check(!load("bias.f32", std::string(bad, 4) + raw, 4));
    check(!load("bias.f32", raw.substr(0, 4), 1));
    fs::remove_all(dir);

    // Bans dominate either operand. Finite sums, even -100, stay finite.
    const std::vector<float> defaults = {ban, 100, -75, -75, 100};
    check(strata::core::merge_logit_bias(defaults, b, err) && b == defaults);
    b = {100, ban, -25, -30, 100};
    check(strata::core::merge_logit_bias({}, b, err) && b[0] == 100);
    check(strata::core::merge_logit_bias(defaults, b, err));
    check(b == std::vector<float>({ban, ban, -100, -105, 200}));
    check(!strata::core::merge_logit_bias({0}, b, err));
    b = {0, ban};
    check(!strata::core::merge_logit_bias({ban, 0}, b, err));
    std::puts("logit_bias_test: passed, including 103215 bans");
}
