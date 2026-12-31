// http: multi-sequence continuous batching (STRATA_NEMOTRON_SEQS>1): one dispatcher thread admits queued
// prompts into the decode slots (prefill_seq) and steps all active slots with a single step_batch.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpu/gpu.hpp"

namespace strata::nemotron {

class Tokenizer;

struct BatchReply {
    std::vector<int32_t> gen;
    std::string content;
    int n_gen = 0;
    bool stop_eos = false;
};

class SeqBatcher {
public:
    SeqBatcher(GpuForward* fw, const Tokenizer* tk, int eos, int im_end);
    ~SeqBatcher();
    SeqBatcher(const SeqBatcher&) = delete;
    SeqBatcher& operator=(const SeqBatcher&) = delete;
    /// Blocks until the generation of this prompt is finished; fills out.
    void submit(const std::vector<int32_t>& prompt, int max_tokens, BatchReply* out);

private:
    struct Job {
        std::vector<int32_t> prompt;
        int max_tokens = 0;
        BatchReply* out = nullptr;
        bool done = false;
        std::mutex mu;
        std::condition_variable cv;
    };
    struct Slot {
        Job* job = nullptr;
        int32_t feed = -1;
        int n_gen = 0;
        std::vector<int32_t> gen;
        std::string content;
    };
    void run();
    void finish_slot(int s, bool stop_eos);
    GpuForward* fw_;
    const Tokenizer* tk_;
    int eos_, im_end_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job*> pending_;
    std::vector<Slot> slots_;
    std::thread th_;
    bool stop_ = false;
};

}  // namespace strata::nemotron
