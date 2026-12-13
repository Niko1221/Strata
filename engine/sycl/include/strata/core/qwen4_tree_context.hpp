#pragma once
#include <sycl/sycl.hpp>
#include <array>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace strata::core {
// A tree lives for one target window. Only the accepted ancestry is
// committed to recurrent state, K/V, PLE and the drafter's input taps.
struct Qwen4TreeWindow {
    bool branched = false;
    int64_t root = 0;
    std::array<int32_t, 8> parents{}, depths{}, path{};
    int32_t* device = nullptr;

    void begin(int n, const int32_t* links, int64_t pos) {
        if (n < 1 || n > 8 || !links) throw std::runtime_error("invalid tree row count");
        branched = false;
        root = pos;
        for (int i = 0; i < n; ++i) {
            const int p = i ? links[i] : -1;
            if (i && (p < 0 || p >= i)) throw std::runtime_error("invalid tree parent");
            parents[i] = p;
            depths[i] = i ? depths[p] + 1 : 0;
            path[i] = i;
            branched |= p != i - 1;
        }
    }
    void reset() { branched = false; }
    bool active() const { return branched; }

    // Parent-first order makes it safe to compact the window while walking
    // it. The verifier commits the corresponding rows from the original tree.
    int accept(int rows, int32_t* tokens, int32_t* next) {
        int node = 0;
        for (int depth = 0;; ++depth) {
            path[depth] = node;
            tokens[depth] = tokens[node];
            next[depth] = next[node];
            int child = node + 1;
            while (child < rows && (parents[child] != node || tokens[child] != next[depth]))
                ++child;
            if (child == rows) return depth;
            node = child;
        }
    }
    int parent(int row) const { return parents[row]; }
    int depth(int row) const { return depths[row]; }
    int winner(int row) const { return path[row]; }
    int64_t position() const { return root; }
    const int32_t* parents_dev() const { return device; }
    int max_depth(int n) const { return *std::max_element(depths.begin(), depths.begin() + n); }
    void release(sycl::queue& q) {
        if (device) sycl::free(device, q);
        device = nullptr;
    }
    void upload_parents(sycl::queue& q) {
        if (!device) {
            device = sycl::malloc_device<int32_t>(parents.size(), q);
            if (!device) throw std::bad_alloc();
        }
        q.memcpy(device, parents.data(), sizeof(parents));
    }
};
} // namespace strata::core
