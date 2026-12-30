#pragma once

#include "model.hpp"
#include <memory>

namespace strata::minicpmo {

struct Position { int32_t t, y, x; };

struct RowBlock {
    int start, rows;
    float* data;
};

struct Media {
    bool has_audio = false;
    std::vector<Position> positions; // includes the position of the first generated token
    std::vector<RowBlock> embeddings;
};

class Encoders {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    static void check(const std::string& vision, const std::string& audio);
    Encoders(sycl::queue& q, const std::string& vision, const std::string& audio);
    ~Encoders();
    Media encode(const std::string& path, const std::vector<int32_t>& ids, Memory& request);
};

} // namespace strata::minicpmo
