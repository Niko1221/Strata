#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace glimmer {
struct Options {
    bool stream=false, feedback=false, reuse=true;
    double temperature=0, top_p=1, min_p=0;
    int top_k=0, image_rows=0;
    std::vector<uint16_t> image;
    std::mt19937_64 rng;
    int sample(const std::vector<float>& logits);
};
bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options=nullptr);
}
