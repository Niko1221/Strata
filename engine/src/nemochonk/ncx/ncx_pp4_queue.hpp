#pragma once
#include <array>
#include <future>
#include <utility>

// Host-side bounded pipeline for four ordered GPU stages. Each downstream
// executor is FIFO; a chunk can proceed only after the previous stage finishes
// its transfer. The ring slot is not reused until the last stage completes.
namespace ncx {
class Pp4Queue {
public:
    static constexpr int width = 4;
    static constexpr int ring = 4;
    template<class Produce, class Submit>
    int enqueue(Produce&& produce, Submit&& submit, bool serial) {
        const int slot = next_;
        if (done_[slot].valid()) done_[slot].get();
        next_ = (next_ + 1) % ring;
        produce(slot);
        std::shared_future<void> prior;
        for (int stage = 1; stage < width; ++stage) {
            prior = submit(stage, slot, prior).share();
            // Keep the latest accepted job as a drain target even if a
            // subsequent submission fails.
            done_[slot] = prior;
        }
        if (serial) drain();
        return slot;
    }
    void drain() {
        for (auto& f : done_) {
            if (f.valid()) f.get();
            f = {};
        }
    }
private:
    int next_ = 0;
    std::array<std::shared_future<void>, ring> done_{};
};
} // namespace ncx
