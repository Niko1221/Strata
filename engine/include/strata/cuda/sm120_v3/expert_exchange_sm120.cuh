#pragma once
// expert_exchange_sm120.cuh — keeps the experts that are in use on the card: a host thread watches which experts the steps choose and exchanges a
// few of them per step in the background, while the captured graph of expert_step_sm120.cuh (or moe_overlap_sm120.cuh) keeps running.
//
//   exchange::ExpertExchange ex;
//   ex.init(plan, cfg);                                    // after OverlappedMoe::init() and set_tables(); plan.kept names what is on the card
//   cudaStreamBeginCapture(s, ...);  step.begin(s);
//   ex.capture_begin(s);                                   // before the first layer: applies the finished exchanges to the pointer table
//   for (l ...) { ... step.layer(...); ... }
//   ex.capture_end(s, tokens);                             // after the last layer: reports the experts that this step chose
//   cudaStreamEndCapture(s, &graph); ...
//   ex.start(device);                                      // the thread; stop() before the graph's memory goes away
//
// SAFETY. An expert's bytes must not change while a launch can still read them, also if the caller has queued many steps ahead.
//   1. New bytes go only into a slot that no table entry names. The exchange is published after its last byte has landed.
//   2. Only the GPU changes the table, in the first kernel of a step. That kernel runs after all earlier steps have finished, and before anything of its
//      own step reads the table. Then it writes the number of exchanges it has applied to pinned memory.
//   3. When the host reads that number, no launch names the old slots any more: the earlier steps are over, the running and all later ones see the
//      new table. Only then a slot returns to the free list. No event, no wait and no limit on the number of queued steps is needed.
//   This holds as long as all steps of the object run on one stream, one graph after the other, which OverlappedMoe asks for anyway. Several graphs (one per number of
//   tokens) may take turns, but EVERY graph that reads the table has to begin with capture_begin(): one table, one ExpertExchange.
//
// With offload::OffloadStep: table = step.table(), state = step.state(0), epoch = step.epoch(), top_k and tokens as in its Model, quiet = step.demand()->quiet(). If the
// experts are cut in two on the host, also host_bytes, scratch and assemble = step.assemble().
//
// LINK. Copies are cut into chunks with at most one chunk under way. Before each chunk the thread asks cfg.quiet: it has to return false while a step waits
// for missing experts. Without it the copies cost a waiting step a lot. Measured with copies that never pause, 128 KB chunks, PCIe 4.0 x16, 85% hits: a layer took
// 58 to 61% longer when a kernel pulls the missing experts (its many small reads queue behind every chunk), 6 to 7% longer with DMA by doorbell.
// With quiet and gaps of 25 to 100 us between the expert stages (attention): -0.5 to +2.0%, and room for 0.3 to 1.7 MB per layer (128 KB chunks, a thread that spins).
// The thread naps between its chunks now, so the chunks are larger: 512 KB, up to 18 us of delay for a demand copy that comes right behind one.
//
// CHOICE. Score of an expert = number of uses, fading with a half-life in tokens, plus a starting weight from the calibration. After a step, whatever its number of
// tokens, at most per_step experts are exchanged: the best missing one against the worst kept one of the same layer, if the scores differ by `margin`.

#include "moe_overlap_sm120.cuh"

#include "cpu_expert.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>

namespace strata::cuda::sm120_v3::exchange {

constexpr std::uint32_t kSwapRing = 256;    // powers of two
constexpr std::uint32_t kReportRing = 64;
constexpr int kMaxPerRow = moe::kMaxTopK;

struct Swap {
    std::int32_t layer, in, out, pad;
    const std::uint8_t* at;                 // where `in` lies now
    std::uint64_t pad2;
};
struct SwapBoard {                          // pinned memory
    alignas(64) volatile std::uint32_t published;             // host: exchanges ready to be applied, counted from the start
    alignas(64) volatile std::uint32_t applied;               // GPU: exchanges in the table
    alignas(64) Swap ring[kSwapRing];
};

// First kernel of a step. One thread: there are a few entries per step at most.
template <int = 0>
__global__ void apply_swaps_kernel(SwapBoard* board, std::uint32_t* applied, const std::uint8_t** table, int experts) {
    pdl_wait_fence_trigger();
    std::uint32_t at = *applied;
    const std::uint32_t to = board->published;
    if (at == to) return;
    __threadfence_system();  // the entries are read after the number that announces them
    for (; at != to; ++at) {
        const Swap s = board->ring[at & (kSwapRing - 1)];
        const std::uint8_t** row = table + static_cast<std::size_t>(s.layer) * experts;
        row[s.out] = nullptr;
        row[s.in] = s.at;
    }
    *applied = to;
    __threadfence_system();
    board->applied = to;
}

// Last kernel of a step: [layers][picks] expert numbers into slot `step` of a ring in pinned memory, picks = tokens * top_k, then the step number.
template <int = 0>
__global__ void report_kernel(const moe::LayerState* st, const std::uint32_t* epoch, std::uint8_t* ring, std::size_t stride, int layers, int top_k, int tokens) {
    pdl_wait_fence_trigger();
    const std::uint32_t step = *epoch;
    std::uint8_t* slot = ring + (step & (kReportRing - 1)) * stride;
    std::uint16_t* ids = reinterpret_cast<std::uint16_t*>(slot + 64);
    const int n = layers * kMaxPerRow, picks = tokens * top_k;
    if (threadIdx.x == 0) *reinterpret_cast<volatile std::uint32_t*>(slot) = 0u;  // nobody takes a half-written report for a whole one
    __syncthreads();
    __threadfence_system();
#pragma unroll 1
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int l = i / kMaxPerRow, r = i % kMaxPerRow;
        if (r < picks) ids[l * picks + r] = static_cast<std::uint16_t>(st[l].expert[r]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        reinterpret_cast<volatile std::uint32_t*>(slot)[1] = static_cast<std::uint32_t>(tokens);
        __threadfence_system();
        *reinterpret_cast<volatile std::uint32_t*>(slot) = step;
    }
}

struct Config {
    // Defaults: from the traces of three models and from Qwen4 with real weights. With 4 exchanges and a half-life of 512 a text began with 73% hits instead of 87 (Hy4.1, 49%
    // kept, written text), and a new kind of text cost five points instead of three. Hy4.1:
    // take 32, its texts begin with 87% instead of 83, and the link carries them.
    int per_step = 16;            // exchanges per step at most; spare slots: about three times as many, every size in proportion to its layers
    double half_life = 128;       // tokens
    double margin = 0.5;
    double prior = 64;            // the calibration counts like so many tokens
    std::size_t chunk = 512u << 10;  // Hy4.1 shapes, gaps of 100 us, PCIe 4.0 speed: 33 to 45 MB per token beside the misses with 128 KB, 65 MB with 512 KB, steps equally fast
    std::function<bool()> quiet;  // may the link be used right now? empty: always
    double spin_us = 20000;       // after this time without a report the thread looks only every 0.5 ms, before that every 5 to 40 us
};
struct Slot { std::uint8_t* at; std::size_t bytes; };

struct Plan {
    int layers = 0, experts = 0, top_k = 0, tokens = 1;   // tokens: of the largest step
    const std::size_t* bytes = nullptr;               // [layers]: size of one expert of the layer
    const std::uint8_t* const* host = nullptr;        // [layers * experts]: every expert in pinned memory
    std::uint8_t* const* kept = nullptr;              // [layers * experts]: address on the card, or nullptr
    const float* use = nullptr;                       // [layers * experts]: use in the calibration, any scale; nullptr: unknown
    std::vector<Slot> spare;                          // free slots on the card; at least one of every size that occurs, better per_step of them
    const std::uint8_t** table = nullptr;             // device: OverlappedMoe::route_args(0, nullptr).resident
    const moe::LayerState* state = nullptr;           // device: OverlappedMoe::state(0)
    const std::uint32_t* epoch = nullptr;             // device: OverlappedMoe::epoch()
    // Only if the host keeps the experts in another order than the card (OffloadStep cuts them in two): the bytes then go to `scratch` on the card first, and
    // assemble(layer, scratch, slot, stream) queues the copies within the card that build the expert in its slot.
    const std::size_t* host_bytes = nullptr;          // [layers]; nullptr: the same as bytes
    std::uint8_t* scratch = nullptr;
    std::function<cudaError_t(int, const std::uint8_t*, std::uint8_t*, cudaStream_t)> assemble;
};
struct Stats {
    std::uint64_t reports = 0, lost_reports = 0, swaps = 0, bytes = 0, reclaimed = 0, held_back = 0;
};

class ExpertExchange {
  public:
    ExpertExchange() = default;
    ExpertExchange(const ExpertExchange&) = delete;
    ExpertExchange& operator=(const ExpertExchange&) = delete;
    ~ExpertExchange() {
        stop();
        if (board_) cudaFreeHost(board_);
        if (reports_) cudaFreeHost(reports_);
        if (applied_) cudaFree(applied_);
        if (landed_) cudaEventDestroy(landed_);
        if (copy_) cudaStreamDestroy(copy_);
    }

    cudaError_t init(const Plan& p, const Config& c) {
        if (board_ || p.layers < 1 || p.experts < 1 || p.experts > moe::kMaxExperts || p.top_k < 1 || p.tokens < 1 || p.tokens * p.top_k > kMaxPerRow || !p.bytes || !p.host || !p.kept || !p.table || !p.state || !p.epoch || c.per_step < 1 || c.chunk < 4096)
            return cudaErrorInvalidValue;
        plan_ = p;
        cfg_ = c;
        const std::size_t cells = static_cast<std::size_t>(p.layers) * p.experts;
        bytes_.assign(p.bytes, p.bytes + p.layers);
        host_bytes_ = bytes_;
        if (p.host_bytes) host_bytes_.assign(p.host_bytes, p.host_bytes + p.layers);
        if (static_cast<bool>(p.assemble) != (p.scratch != nullptr) || (p.host_bytes && !p.assemble)) return cudaErrorInvalidValue;
        ids_.resize(static_cast<std::size_t>(p.layers) * p.tokens * p.top_k);
        host_.assign(p.host, p.host + cells);
        at_.assign(p.kept, p.kept + cells);
        score_.assign(cells, 0.0f);
        for (int l = 0; l < p.layers && p.use; ++l) {
            const float* row = p.use + static_cast<std::size_t>(l) * p.experts;
            double sum = 0;
            for (int e = 0; e < p.experts; ++e) sum += row[e];
            for (int e = 0; e < p.experts && sum > 0; ++e) score_[static_cast<std::size_t>(l) * p.experts + e] = static_cast<float>(row[e] / sum * p.top_k * c.prior);
        }
        for (const Slot& s : p.spare) free_[s.bytes].push_back(s.at);
        for (std::size_t b : bytes_)
            if (free_[b].empty()) return cudaErrorInvalidValue;  // without a free slot nothing can ever be exchanged
        stride_ = (64 + static_cast<std::size_t>(p.layers) * p.tokens * p.top_k * 2 + 63) & ~static_cast<std::size_t>(63);
        cudaError_t e = cudaHostAlloc(&board_, sizeof(SwapBoard), cudaHostAllocMapped);
        if (e == cudaSuccess) e = cudaHostAlloc(&reports_, stride_ * kReportRing, cudaHostAllocMapped);
        if (e == cudaSuccess) e = cudaMalloc(&applied_, sizeof(std::uint32_t));
        if (e == cudaSuccess) e = cudaMemset(applied_, 0, sizeof(std::uint32_t));
        if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
        if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&landed_, cudaEventDisableTiming);
        if (e != cudaSuccess) return e;
        board_->published = 0;
        board_->applied = 0;
        std::memset(reports_, 0, stride_ * kReportRing);
        return cudaSuccess;
    }

    cudaError_t capture_begin(cudaStream_t s) const { return launch(apply_swaps_kernel<>, dim3(1), dim3(1), 0, s, false, board_, applied_, plan_.table, plan_.experts); }
    // tokens: of the step that is being captured, at most Plan::tokens.
    cudaError_t capture_end(cudaStream_t s, int tokens) const {
        if (tokens < 1 || tokens > plan_.tokens) return cudaErrorInvalidValue;
        return launch(report_kernel<>, dim3(1), dim3(256), 0, s, false, plan_.state, plan_.epoch, reports_, stride_, plan_.layers, plan_.top_k, tokens);
    }

    void start(int device) {
        if (thread_.joinable()) return;
        halt_.store(false);
        thread_ = std::thread([this, device] { serve(device); });
    }
    // Ends the thread. A copy under way is finished and dropped; published exchanges stay valid. No step has to be waited for.
    void stop() {
        if (!thread_.joinable()) return;
        halt_.store(true);
        thread_.join();
    }
    // Look at it from time to time: after an error the thread has ended and nothing is exchanged any more. The steps stay right.
    cudaError_t error() const { return static_cast<cudaError_t>(error_.load()); }

    // The rest only while the thread is stopped.
    Stats stats() const { return stats_; }
    const std::vector<std::uint8_t*>& kept() const { return at_; }        // the table as it is once every published exchange has been applied
    std::uint32_t published() const { return board_->published; }
    std::uint32_t applied() const { return board_->applied; }
    std::size_t free_slots() const {
        std::size_t n = waiting_.size();
        for (const auto& f : free_) n += f.second.size();
        return n;
    }

    // For tests. poison: fill a slot with 0xA5 the moment it is free, so that a late reader cannot get away with old but right bytes.
    // free_early and publish_early break rules 3 and 1 of SAFETY on purpose.
    // hot: put out the expert with the highest score instead of the lowest, so that the old slot is certainly read by any step that comes too late.
    // lose_copy: after 20 exchanges the last piece of an expert is not copied, and cudaEventQuery reports an error for it. This expert must not be published.
    struct TestHooks { bool poison = false, free_early = false, publish_early = false, hot = false, lose_copy = false; } test;

  private:
    struct Waiting { std::uint32_t number; std::uint8_t* at; std::size_t bytes; };  // free once the GPU has applied exchange `number`
    struct Job { int layer = -1, in = 0, out = 0; std::uint8_t* to = nullptr; std::size_t done = 0; bool flying = false, built = false; };

    bool lost() const { return test.lose_copy && stats_.swaps >= 20; }
    void keep(cudaError_t e) {
        if (e != cudaSuccess) error_.store(static_cast<int>(e));
    }
    void release(std::uint8_t* at, std::size_t bytes) {
        if (test.poison) keep(cudaMemsetAsync(at, 0xA5, bytes, copy_));  // same stream as the copies: the next owner's bytes come later
        free_[bytes].push_back(at);
        ++stats_.reclaimed;
    }
    bool take_reports() {
        bool any = false;
        for (;;) {
            const std::uint8_t* slot = reports_ + (next_ & (kReportRing - 1)) * stride_;
            const volatile std::uint32_t* head = reinterpret_cast<const volatile std::uint32_t*>(slot);
            const std::uint32_t step = *head;
            if (step == 0 || static_cast<std::int32_t>(step - next_) < 0) return any;
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint32_t tokens = head[1];
            const std::size_t ids_per_step = static_cast<std::size_t>(plan_.layers) * tokens * plan_.top_k;
            if (tokens >= 1 && tokens <= static_cast<std::uint32_t>(plan_.tokens)) std::memcpy(ids_.data(), slot + 64, ids_per_step * 2);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (*head != step) continue;  // overwritten while we read it
            if (tokens < 1 || tokens > static_cast<std::uint32_t>(plan_.tokens)) {
                keep(cudaErrorInvalidValue);
                return any;
            }
            stats_.lost_reports += step - next_;
            next_ = step + 1;
            ++stats_.reports;
            any = true;
            const float fade = static_cast<float>(std::exp2(-static_cast<double>(tokens) / cfg_.half_life));
            for (float& v : score_) v *= fade;
            for (std::size_t i = 0; i < ids_per_step; ++i)
                if (ids_[i] < plan_.experts) score_[i / (tokens * plan_.top_k) * plan_.experts + ids_[i]] += 1.0f;
            credit_ = std::min(credit_ + cfg_.per_step, 4 * cfg_.per_step);
        }
    }
    bool reclaim() {
        bool any = false;
        const std::uint32_t applied = board_->applied;
        while (!waiting_.empty() && (test.free_early || static_cast<std::int32_t>(applied - waiting_.front().number) >= 0)) {
            const Waiting w = waiting_.front();
            waiting_.erase(waiting_.begin());
            release(w.at, w.bytes);
            any = true;
        }
        return any;
    }
    bool choose() {
        if (credit_ <= 0 || published_ - board_->applied >= kSwapRing - 1) return false;
        double best = cfg_.margin;
        for (int l = 0; l < plan_.layers; ++l) {
            if (free_[bytes_[l]].empty()) continue;
            const std::size_t row = static_cast<std::size_t>(l) * plan_.experts;
            int in = -1, out = -1;
            for (int e = 0; e < plan_.experts; ++e) {
                if (at_[row + e]) {
                    if (out < 0 || (test.hot ? score_[row + e] > score_[row + out] : score_[row + e] < score_[row + out])) out = e;
                } else if (in < 0 || score_[row + e] > score_[row + in]) {
                    in = e;
                }
            }
            if (in < 0 || out < 0) continue;
            const double gain = test.hot ? static_cast<double>(score_[row + in]) + cfg_.margin : static_cast<double>(score_[row + in]) - score_[row + out];
            if (gain < best) continue;
            best = gain;
            job_ = {l, in, out, nullptr, 0, false, false};
        }
        if (job_.layer < 0) return false;
        std::vector<std::uint8_t*>& f = free_[bytes_[job_.layer]];
        job_.to = f.front();
        f.erase(f.begin());
        --credit_;
        return true;
    }
    void publish() {
        const std::size_t row = static_cast<std::size_t>(job_.layer) * plan_.experts, bytes = bytes_[job_.layer];
        std::uint8_t* old = at_[row + job_.out];
        board_->ring[published_ & (kSwapRing - 1)] = {job_.layer, job_.in, job_.out, 0, job_.to, 0};
        std::atomic_thread_fence(std::memory_order_seq_cst);
        board_->published = ++published_;
        at_[row + job_.out] = nullptr;
        at_[row + job_.in] = job_.to;
        waiting_.push_back({published_, old, bytes});
        ++stats_.swaps;
        stats_.bytes += bytes;
    }
    bool advance() {
        const std::size_t bytes = host_bytes_[job_.layer];
        if (job_.flying) {
            const bool complete = job_.done == bytes && (!plan_.assemble || job_.built);  // the next stop is publish()
            const cudaError_t e = lost() && complete ? cudaErrorUnknown : cudaEventQuery(landed_);
            if (e == cudaErrorNotReady) return false;
            keep(e);
            if (e != cudaSuccess) return false;  // the bytes may never have arrived: never publish this expert. serve() ends, and its slot goes back to the free ones
            job_.flying = false;
        }
        if (job_.done == bytes && plan_.assemble && !job_.built) {
            keep(plan_.assemble(job_.layer, plan_.scratch, job_.to, copy_));
            keep(cudaEventRecord(landed_, copy_));
            job_.built = job_.flying = true;
            return true;
        }
        if (job_.done == bytes) {
            if (!test.publish_early) publish();
            job_ = Job{};
            return true;
        }
        if (cfg_.quiet && !cfg_.quiet()) {
            ++stats_.held_back;
            return false;
        }
        if (job_.done == 0 && test.publish_early) publish();
        const std::size_t n = std::min(cfg_.chunk, bytes - job_.done);
        if (!lost() || job_.done + n < bytes) keep(cudaMemcpyAsync((plan_.assemble ? plan_.scratch : job_.to) + job_.done, host_[static_cast<std::size_t>(job_.layer) * plan_.experts + job_.in] + job_.done, n, cudaMemcpyHostToDevice, copy_));
        keep(cudaEventRecord(landed_, copy_));
        job_.done += n;
        job_.flying = true;
        return true;
    }
    void serve(int device) {
        using Clock = std::chrono::steady_clock;
        keep(cudaSetDevice(device));
        Clock::time_point busy = Clock::now();
        while (!halt_.load(std::memory_order_relaxed) && error_.load() == 0) {
            bool any = take_reports();
            any = reclaim() || any;
            if (job_.layer < 0) any = choose() || any;
            if (job_.layer >= 0) {
                advance();
                any = true;
            }
            const Clock::time_point now = Clock::now();
            if (any) busy = now;
            // Never spin: the thread shares the processors with the gang that computes missing experts and the driver's lock with the doorbell. A chunk takes 9 to 18 us.
            if (std::chrono::duration<double, std::micro>(now - busy).count() > cfg_.spin_us) std::this_thread::sleep_for(std::chrono::microseconds(500));
            else cpu::nap(job_.layer >= 0 ? 5 : 40);
        }
        keep(cudaStreamSynchronize(copy_));
        if (job_.layer >= 0 && !(test.publish_early && job_.done > 0)) free_[bytes_[job_.layer]].push_back(job_.to);  // never published, so nobody reads it
        job_ = Job{};
        credit_ = 0;
    }

    Plan plan_;
    Config cfg_;
    SwapBoard* board_ = nullptr;
    std::uint8_t* reports_ = nullptr;
    std::uint32_t* applied_ = nullptr;
    std::size_t stride_ = 0;
    std::vector<std::size_t> bytes_, host_bytes_;
    std::vector<const std::uint8_t*> host_;
    std::vector<std::uint8_t*> at_;
    std::vector<float> score_;
    std::vector<std::uint16_t> ids_;                          // one report: [layers][tokens * top_k]
    std::map<std::size_t, std::vector<std::uint8_t*>> free_;  // by size
    std::vector<Waiting> waiting_;
    Job job_;
    std::uint32_t next_ = 1, published_ = 0;
    int credit_ = 0;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t landed_ = nullptr;
    Stats stats_;
    std::atomic<bool> halt_{false};
    std::atomic<int> error_{0};
    std::thread thread_;
};

}  // namespace strata::cuda::sm120_v3::exchange
