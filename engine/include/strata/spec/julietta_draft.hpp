#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/spec/draft_source.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace strata::spec {

// JTD1 is the little-endian export of tools/train_julietta_draft.py.
// All public IDs belong to the target tokenizer. Dense classes are private to this head.
class JuliettaDraft final : public DraftSource {
public:
    JuliettaDraft(const std::string& path, const GgufFile& model, int64_t vocab) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open Julietta draft");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        char magic[4];
        uint32_t size, count;
        uint64_t signature;
        file.read(magic, 4);
        file.read(reinterpret_cast<char*>(&size), sizeof(size));
        file.read(reinterpret_cast<char*>(&count), sizeof(count));
        file.read(reinterpret_cast<char*>(&signature), sizeof(signature));
        if (std::string(magic, 4) != "JTD1" || size != vocab || size > (1u << 22) ||
            count == 0 || count > size || count > 1024 || signature != fingerprint(model))
            throw std::runtime_error("Julietta draft format or GGUF tokenizer mismatch");
        ids_.resize(count);
        file.read(reinterpret_cast<char*>(ids_.data()), count * sizeof(int32_t));
        index_.assign(size, -1);
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t id = ids_[i];
            if (id < 0 || id >= vocab || index_[id] != -1)
                throw std::runtime_error("invalid Julietta draft token ID");
            index_[id] = static_cast<int32_t>(i);
        }
        auto load = [&](std::vector<float>& weights, size_t n) {
            weights.resize(n);
            file.read(reinterpret_cast<char*>(weights.data()), n * sizeof(float));
            for (float w : weights)
                if (!std::isfinite(w)) throw std::runtime_error("invalid Julietta draft weights");
        };
        load(embedding_, (count + 1) * 16);
        load(hidden_, 32 * 48);
        load(bias_, 32);
        load(head_, (count + 1) * 32);
        load(offset_, count + 1);
        if (file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing data in Julietta draft");
    }

    const char* name() const override { return "julietta"; }

    int32_t predict(const int32_t* tail, size_t n) const {
        if (n < 3) return -1;
        std::array<float, 48> input;
        for (size_t i = 0; i < 3; ++i) {
            int32_t id = tail[n - 3 + i];
            if (id < 0 || static_cast<size_t>(id) >= index_.size() || index_[id] < 0) return -1;
            std::copy_n(embedding_.data() + 16 * index_[id], 16, input.data() + 16 * i);
        }
        std::array<float, 32> features;
        for (size_t i = 0; i < features.size(); ++i) {
            float sum = bias_[i];
            for (size_t j = 0; j < input.size(); ++j) sum += hidden_[i * 48 + j] * input[j];
            if (!std::isfinite(sum)) return -1;
            features[i] = std::max(sum, 0.0f);
        }
        float best = -std::numeric_limits<float>::infinity(), runner_up = best;
        size_t winner = 0;
        for (size_t i = 0; i < offset_.size(); ++i) {
            float score = offset_[i];
            for (size_t j = 0; j < features.size(); ++j) score += head_[i * 32 + j] * features[j];
            if (!std::isfinite(score)) return -1;
            if (score > best) {
                runner_up = best;
                best = score;
                winner = i;
            } else {
                runner_up = std::max(runner_up, score);
            }
        }
        return winner < ids_.size() && best - runner_up >= 2.0f ? ids_[winner] : -1;
    }

    int propose(const int32_t* tail, int n, int, int max_k, int32_t* out, int* match) override {
        *match = 0;
        if (max_k < 1 || n < 3) return 0;
        const int32_t id = predict(tail, n);
        if (id < 0) return 0;
        *match = 3;
        out[0] = id;
        return 1;
    }

private:
    static uint64_t fingerprint(const GgufFile& model) {
        const uint64_t size = model.data_start();
        if (size > (64u << 20)) throw std::runtime_error("GGUF header too large for Julietta draft");
        std::vector<uint8_t> header(static_cast<size_t>(size));
        if (!model.pread_at(0, header.data(), header.size()))
            throw std::runtime_error("cannot read GGUF header for Julietta draft");
        uint64_t hash = 14695981039346656037ull;
        for (uint8_t byte : header) hash = (hash ^ byte) * 1099511628211ull;
        return hash;
    }

    std::vector<int32_t> ids_, index_;
    std::vector<float> embedding_, hidden_, bias_, head_, offset_;
};

}  // namespace strata::spec
