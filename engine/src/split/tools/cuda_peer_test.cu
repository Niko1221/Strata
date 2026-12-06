// Exercise the real two-card exchange against exact CPU sums, including graphs.
#include "kernels.hpp"
#include "cuda/peer.h"
#include "cuda/nccl.h"
#include "pf_common.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Card {
    int dev;
    fnx::Ring ring{};
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    float *values = nullptr;
    unsigned *tag = nullptr;
    void *host_in = nullptr;
    void *host_ag = nullptr;
    void *peer_box = nullptr;
    void *device_in = nullptr, *device_ag = nullptr;
    explicit Card(int device, bool device_ring = false) : dev(device) {
        check(cudaSetDevice(dev));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaHostAlloc(&host_in, fnx::ring_in_words(fnx::MAXT) * 8, cudaHostAllocMapped | cudaHostAllocPortable));
        check(cudaHostAlloc(&host_ag, fnx::ring_ag_words(fnx::MAXT) * 8, cudaHostAllocMapped | cudaHostAllocPortable));
        ring.card = dev;
        ring.in = host_in;
        ring.ag = host_ag;
        if (device_ring) {
            check(cudaMalloc(&device_in, fnx::ring_in_words(fnx::MAXT) * 8));
            check(cudaMalloc(&device_ag, fnx::ring_ag_words(fnx::MAXT) * 8));
            ring.in = device_in;
            ring.ag = device_ag;
        }
        check(cudaMalloc(&peer_box, (size_t)2 * fnx::NCARD * fnx::MAXT * (fnx::N / 2) * 8));
        ring.pk = peer_box;
        check(cudaMalloc(&values, (size_t)fnx::MAXT * fnx::N * sizeof(float)));
        check(cudaMalloc(&tag, sizeof(unsigned)));
        check(cudaMalloc(&ring.err, sizeof(unsigned)));
    }
    ~Card() {
        cudaSetDevice(dev);
        if (stream)
            cudaStreamSynchronize(stream);
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        cudaFree(ring.err);
        cudaFree(tag);
        cudaFree(values);
        cudaFree(peer_box);
        cudaFree(device_ag);
        cudaFree(device_in);
        cudaFreeHost(host_ag);
        cudaFreeHost(host_in);
        if (stream)
            cudaStreamDestroy(stream);
    }
    void reset() {
        check(cudaSetDevice(dev));
        if (exec)
            check(cudaGraphExecDestroy(exec));
        if (graph)
            check(cudaGraphDestroy(graph));
        graph = nullptr;
        exec = nullptr;
        std::memset(host_in, 0, fnx::ring_in_words(fnx::MAXT) * 8);
        std::memset(host_ag, 0, fnx::ring_ag_words(fnx::MAXT) * 8);
        if (device_in) check(cudaMemsetAsync(device_in, 0, fnx::ring_in_words(fnx::MAXT) * 8, stream));
        if (device_ag) check(cudaMemsetAsync(device_ag, 0, fnx::ring_ag_words(fnx::MAXT) * 8, stream));
        check(cudaMemsetAsync(ring.pk, 0, (size_t)2 * fnx::NCARD * fnx::MAXT * (fnx::N / 2) * 8, stream));
        check(cudaMemsetAsync(ring.err, 0, sizeof(unsigned), stream));
        check(cudaStreamSynchronize(stream));
    }
};

void sums(bool peer, bool f32, int rows, bool capture, bool prompt_host = false, bool classic_peer = false) {
    const int call = rows % 2 ? 7 : 8; // exercise both tagged mailbox sets
    std::array<Card, 2> cards{Card(0, classic_peer), Card(1, classic_peer)};
    for (auto &c : cards) {
        c.reset();
        c.ring.f32 = f32;
        c.ring.onehop = peer && !f32 && !classic_peer;
        c.ring.peer = c.ring.onehop;
        c.ring.next_in = cards[1 - c.dev].ring.in;
        c.ring.next_ag = cards[1 - c.dev].ring.ag;
        for (int d = 0; d < 2; ++d) {
            c.ring.peer_in[d] = cards[d].ring.in;
            c.ring.peer_pk[d] = cards[d].ring.pk;
        }
        if (prompt_host) fnx::cuda_prompt_host_ring(c.ring);
        if (capture) {
            check(cudaSetDevice(c.dev));
            check(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal));
            fnx::ring_sum(c.ring, c.values, rows, c.tag, call, c.stream);
            check(cudaStreamEndCapture(c.stream, &c.graph));
            check(cudaGraphInstantiate(&c.exec, c.graph, 0));
        }
    }
    const size_t count = (size_t)rows * fnx::N;
    std::array<std::vector<float>, 2> input{std::vector<float>(count), std::vector<float>(count)};
    std::vector<float> output(count);
    for (unsigned replay : {1u, 2u, 0x00fffffeu}) {
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            for (size_t i = 0; i < count; ++i)
                input[c.dev][i] = ((int)((i + c.dev * 7 + replay * 3) % 64) - 32) * .125f + .0003f;
            check(cudaMemcpyAsync(c.values, input[c.dev].data(), count * 4, cudaMemcpyHostToDevice, c.stream));
            check(cudaMemcpyAsync(c.tag, &replay, sizeof(replay), cudaMemcpyHostToDevice, c.stream));
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            if (capture)
                check(cudaGraphLaunch(c.exec, c.stream));
            else
                fnx::ring_sum(c.ring, c.values, rows, c.tag, call, c.stream);
        }
        // Enqueue both cards before waiting: each ring waits for its peer.
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            check(cudaStreamSynchronize(c.stream));
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            unsigned error = 0;
            check(cudaMemcpy(&error, c.ring.err, sizeof(error), cudaMemcpyDeviceToHost));
            if (error)
                throw std::runtime_error("exchange raised an error flag");
            if (prompt_host) {
                const size_t words = (size_t)2 * fnx::NCARD * fnx::MAXT * (fnx::N / 2);
                std::vector<unsigned long long> mailbox(words);
                check(cudaMemcpy(mailbox.data(), c.peer_box, words * 8, cudaMemcpyDeviceToHost));
                if (std::any_of(mailbox.begin(), mailbox.end(), [](auto x) { return x != 0; }))
                    throw std::runtime_error("SM prompt host ring wrote a decode peer mailbox");
            }
            check(cudaMemcpy(output.data(), c.values, count * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i) {
                auto half = [](float x) { return __half2float(__float2half_rn(x)); };
                const int first = i % fnx::N < fnx::N / 2 ? 0 : 1;
                const float expected = f32 ? input[0][i] + input[1][i]
                    : c.ring.onehop ? half(input[0][i]) + half(input[1][i])
                    : half(half(input[first][i]) + input[1 - first][i]);
                if (output[i] != expected)
                    throw std::runtime_error("exchange differs from the CPU rounding reference");
            }
        }
    }
}

void nccl_prompt_rounding(const std::shared_ptr<fnx::RcclState> &state) {
    std::array<Card, 2> cards{Card(0), Card(1)};
    for (auto &c : cards) c.reset();
    for (int rows : {1, 3, 16}) {
        const size_t n = (size_t) rows * fnx::N;
        std::array<std::vector<float>, 2> input{std::vector<float>(n), std::vector<float>(n)};
        for (int replay = 0; replay < 5; ++replay) {
            {
                fnx::NcclGroup group(*state);
                for (auto &c : cards) {
                    check(cudaSetDevice(c.dev));
                    check(cudaMemsetAsync(c.ring.err, 0, 4, c.stream));
                    for (size_t i = 0; i < n; ++i) {
                        input[c.dev][i] = ((int) ((i + replay * 11) % 127) - 63) * (c.dev ? .03125f : -.0625f)
                            + (c.dev ? .00061f : .00037f);
                        if (replay >= 2 && i % 127 == 0) {
                            const int first = i / fnx::N < (size_t) (rows / 2) ? 0 : 1;
                            // Only the first sender and final sum are packed.
                            // The unrounded second addend may exceed FP16.
                            input[c.dev][i] = replay == 2 ? (c.dev == first ? -32752.f : 65520.f)
                                : replay == 3 ? (c.dev == first ? 65520.f : -32752.f)
                                : (c.dev == first ? 32752.f : 40000.f);
                        }
                    }
                    check(cudaMemcpyAsync(c.values, input[c.dev].data(), n * 4, cudaMemcpyHostToDevice, c.stream));
                    fnx::cuda_nccl_host_round(c.values, rows, fnx::N, c.dev, false, c.ring.err, c.stream);
                    const int r = state->api.AllReduce(c.values, c.values, n, fnx::RCCL_FLOAT32, fnx::RCCL_SUM,
                                                     state->comm[c.dev], c.stream);
                    if (r != fnx::RCCL_SUCCESS && r != fnx::NCCL_IN_PROGRESS)
                        throw std::runtime_error(state->api.ErrorString(r));
                }
                group.finish(fnx::RcclState::Clock::now() + std::chrono::seconds(30));
            }
            for (auto &c : cards) {
                check(cudaSetDevice(c.dev));
                fnx::cuda_nccl_host_round(c.values, rows, fnx::N, c.dev, true, c.ring.err, c.stream);
            }
            for (auto &c : cards) {
                check(cudaSetDevice(c.dev));
                check(cudaStreamSynchronize(c.stream));
                unsigned error = 0;
                check(cudaMemcpy(&error, c.ring.err, 4, cudaMemcpyDeviceToHost));
                std::vector<float> output(n);
                check(cudaMemcpy(output.data(), c.values, n * 4, cudaMemcpyDeviceToHost));
                const unsigned expected_error = replay >= 3 ? 2u : 0u;
                if (error != expected_error) throw std::runtime_error("NCCL prompt raised an unexpected error flag");
                for (size_t i = 0; i < n; ++i) {
                    auto half = [](float x) { return __half2float(__float2half_rn(x)); };
                    const int first = i / fnx::N < (size_t) (rows / 2) ? 0 : 1;
                    const float expected = half(half(input[first][i]) + input[1 - first][i]);
                    if (output[i] != expected) throw std::runtime_error("NCCL prompt differs from the CPU host-ring reference");
                }
            }
        }
    }
    std::puts("PASS NCCL prompt host rounding, 1/3/16 rows, fractional inputs, cancellation and range errors");
}

// The same tag can occur again after Engine::clear_rings. Leave the second
// card behind so stale tagged words cannot pass merely by being overwritten.
void reused_tags(int rows, bool capture, int call) {
    std::array<Card, 2> cards{Card(0), Card(1)};
    for (auto &c : cards) {
        c.reset();
        c.ring.peer = c.ring.onehop = true;
        for (int d = 0; d < 2; ++d) c.ring.peer_pk[d] = cards[d].ring.pk;
        if (capture) {
            check(cudaSetDevice(c.dev));
            check(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal));
            fnx::ring_sum(c.ring, c.values, rows, c.tag, call, c.stream);
            check(cudaStreamEndCapture(c.stream, &c.graph));
            check(cudaGraphInstantiate(&c.exec, c.graph, 0));
        }
    }
    const unsigned tag = 2;
    const size_t count = (size_t)rows * fnx::N;
    for (int replay = 0; replay < 2; ++replay) {
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            if (replay) {
                check(fnx::cuda_peer_clear_mailbox(nullptr, 1));
                check(fnx::cuda_peer_clear_mailbox(c.ring.pk, (size_t)2 * fnx::NCARD * fnx::MAXT * (fnx::N / 2) * 8));
                std::vector<unsigned long long> mailbox((size_t)2 * fnx::NCARD * fnx::MAXT * (fnx::N / 2));
                check(cudaMemcpy(mailbox.data(), c.ring.pk, mailbox.size() * 8, cudaMemcpyDeviceToHost));
                if (std::any_of(mailbox.begin(), mailbox.end(), [](auto x) { return x != 0; }))
                    throw std::runtime_error("peer mailbox retained a tag after clearing");
            }
            const float value = (c.dev ? 2.f : 1.f) * (replay ? 4.f : 1.f);
            const std::vector<float> input(count, value);
            check(cudaMemcpy(c.values, input.data(), count * 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(c.tag, &tag, sizeof(tag), cudaMemcpyHostToDevice));
        }
        for (auto &c : cards) {
            if (replay && c.dev) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            check(cudaSetDevice(c.dev));
            if (capture) check(cudaGraphLaunch(c.exec, c.stream));
            else fnx::ring_sum(c.ring, c.values, rows, c.tag, call, c.stream);
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            check(cudaStreamSynchronize(c.stream));
            unsigned error = 0;
            check(cudaMemcpy(&error, c.ring.err, sizeof(error), cudaMemcpyDeviceToHost));
            std::vector<float> output(count);
            check(cudaMemcpy(output.data(), c.values, count * 4, cudaMemcpyDeviceToHost));
            const float expected = replay ? 12.f : 3.f;
            if (error || std::any_of(output.begin(), output.end(), [&](float x) { return x != expected; }))
                throw std::runtime_error("peer exchange reused a stale tag after mailbox clearing");
        }
    }
}

struct AttentionCard {
    Card base;
    fnx::AttRing ring{};
    bool device_receive;
    void *receive = nullptr;
    float *scratch = nullptr, *query = nullptr, *output = nullptr;
    AttentionCard(int dev, bool peer) : base(dev), device_receive(peer) {
        const size_t bytes = fnx::att_ring_words() * 8;
        if (peer)
            check(cudaMalloc(&receive, bytes));
        else
            check(cudaHostAlloc(&receive, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        if (peer)
            check(cudaMemsetAsync(receive, 0, bytes, base.stream));
        else
            std::memset(receive, 0, bytes);
        check(cudaMalloc(&scratch, fnx::attn_scratch_floats(fnx::NQH) * 4));
        check(cudaMalloc(&query, (size_t)fnx::MAXT * fnx::NQH * 2 * fnx::HD * 4));
        check(cudaMalloc(&output, (size_t)fnx::MAXT * (fnx::NQH / 2) * fnx::HD * 4));
        check(cudaMemsetAsync(query, 0, (size_t)fnx::MAXT * fnx::NQH * 2 * fnx::HD * 4, base.stream));
        check(cudaStreamSynchronize(base.stream));
        ring.card = dev;
        ring.in = receive;
        ring.err = base.ring.err;
        ring.onehop = peer;
    }
    ~AttentionCard() {
        cudaSetDevice(base.dev);
        cudaStreamSynchronize(base.stream);
        cudaFree(output);
        cudaFree(query);
        cudaFree(scratch);
        if (device_receive)
            cudaFree(receive);
        else
            cudaFreeHost(receive);
    }
};

void attention(bool peer, int rows, bool capture) {
    constexpr int splits = 16; // the existing attention partial-buffer layout
    const size_t expected = (size_t)fnx::attn_rows() * fnx::NQH * (splits + 1) * (fnx::HD + 2);
    if (fnx::attn_scratch_floats(fnx::NQH) != expected)
        throw std::runtime_error("attention test fixture layout needs updating");
    const int call = rows % 2 ? 7 : 8;
    std::array<AttentionCard, 2> cards{AttentionCard(0, peer), AttentionCard(1, peer)};
    for (auto &c : cards) {
        check(cudaSetDevice(c.base.dev));
        check(cudaMemsetAsync(c.base.ring.err, 0, sizeof(unsigned), c.base.stream));
        check(cudaStreamSynchronize(c.base.stream));
        c.ring.next_in = cards[1 - c.base.dev].receive;
        for (int d = 0; d < 2; ++d)
            c.ring.peer_in[d] = cards[d].receive;
        if (capture) {
            check(cudaStreamBeginCapture(c.base.stream, cudaStreamCaptureModeThreadLocal));
            fnx::attn_finish(c.query, c.output, c.ring, c.base.tag, call, rows, c.scratch, c.base.stream);
            check(cudaStreamEndCapture(c.base.stream, &c.base.graph));
            check(cudaGraphInstantiate(&c.base.exec, c.base.graph, 0));
        }
    }
    std::array<std::vector<float>, 2> partials;
    for (auto &p : partials)
        p.resize(fnx::attn_scratch_floats(fnx::NQH));
    std::vector<float> output((size_t)rows * (fnx::NQH / 2) * fnx::HD);
    for (unsigned replay = 1; replay <= 3; ++replay) {
        for (auto &c : cards) {
            const int dev = c.base.dev;
            auto &p = partials[dev];
            const float weight = dev ? 3.f : 1.f, value = replay + (dev ? 5.f : 1.f);
            std::fill(p.begin(), p.end(), 0.f);
            std::fill_n(p.begin(), (size_t)rows * fnx::NQH * splits * fnx::HD, weight * value);
            const size_t mz = (size_t)fnx::attn_rows() * fnx::NQH * splits * fnx::HD;
            for (int i = 0; i < rows * fnx::NQH * splits; ++i)
                p[mz + 2 * i + 1] = weight;
            check(cudaSetDevice(dev));
            check(cudaMemcpyAsync(c.scratch, p.data(), p.size() * 4, cudaMemcpyHostToDevice, c.base.stream));
            check(cudaMemcpyAsync(c.base.tag, &replay, 4, cudaMemcpyHostToDevice, c.base.stream));
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.base.dev));
            if (capture)
                check(cudaGraphLaunch(c.base.exec, c.base.stream));
            else
                fnx::attn_finish(c.query, c.output, c.ring, c.base.tag, call, rows, c.scratch, c.base.stream);
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.base.dev));
            check(cudaStreamSynchronize(c.base.stream));
            check(cudaMemcpy(output.data(), c.output, output.size() * 4, cudaMemcpyDeviceToHost));
            unsigned error = 0;
            check(cudaMemcpy(&error, c.base.ring.err, 4, cudaMemcpyDeviceToHost));
            if (error)
                throw std::runtime_error("attention exchange raised an error flag");
            // (1*(replay+1) + 3*(replay+5)) / 4, then sigmoid(0).
            // Power-of-two normalization makes this reference exact in FP32.
            for (float value : output)
                if (value != (replay + 4.f) * .5f)
                    throw std::runtime_error("attention merge differs from the exact CPU weighted mean");
        }
    }
}

// Match the buffer interface consumed by the production pf_ring_run template.
struct PromptRing {
    __half *send = nullptr, *in[fnx::NCARD - 1][2]{}, *ag[2]{};
    __half *din[fnx::NCARD - 1][2]{}, *dag[2]{};
    __half *nin[fnx::NCARD - 1][2]{}, *nag[2]{}, *pag[fnx::NCARD][2]{};
    unsigned *flags = nullptr, *nflags = nullptr, *pflags[fnx::NCARD]{};
    bool dma = false, send_kernel = false, dma_check = false;
    cudaEvent_t fence_ev = nullptr;
    std::vector<fnx::PfRingOp> plan;
};

struct PromptCard {
    int dev;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    PromptRing ring;
    float *values = nullptr;
    float4 *box = nullptr, **peer_box = nullptr;
    unsigned *flags = nullptr, *counter = nullptr, *error = nullptr, **peer_flags = nullptr;
    std::vector<std::pair<void *, bool>> buffers;
    template <typename T> T *alloc(size_t count, bool host = false) {
        void *p = nullptr;
        if (host) {
            check(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(p, 0, count * sizeof(T));
        } else {
            check(cudaMalloc(&p, count * sizeof(T)));
            check(cudaMemset(p, 0, count * sizeof(T)));
        }
        buffers.emplace_back(p, host);
        return static_cast<T *>(p);
    }
    PromptCard(int device, int mode, bool direct, int rows) : dev(device) {
        check(cudaSetDevice(dev));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const size_t count = (size_t)rows * fnx::N, share = (size_t)((rows + 1) / 2) * fnx::N;
        values = alloc<float>(count);
        error = alloc<unsigned>(1);
        ring.send = alloc<__half>(share);
        ring.flags = alloc<unsigned>(2 * fnx::PF_RING_STEPS, mode != 2);
        for (int set = 0; set < 2; ++set) {
            ring.in[0][set] = alloc<__half>(share, mode != 2);
            ring.ag[set] = alloc<__half>(count, mode != 2);
            ring.din[0][set] = alloc<__half>(share);
            ring.dag[set] = alloc<__half>(count);
        }
        ring.dma = mode == 1;
        ring.send_kernel = mode == 2;
        ring.dma_check = ring.dma;
        ring.plan = direct ? fnx::pf_ring_plan_direct(2, dev) : fnx::pf_ring_plan(2, dev);
        box = alloc<float4>(2 * fnx::NCARD * count / 4);
        flags = alloc<unsigned>(fnx::NCARD);
        counter = alloc<unsigned>(1);
        peer_box = alloc<float4 *>(fnx::NCARD);
        peer_flags = alloc<unsigned *>(fnx::NCARD);
        check(cudaDeviceSynchronize());
    }
    ~PromptCard() {
        cudaSetDevice(dev);
        cudaStreamSynchronize(stream);
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        for (auto b = buffers.rbegin(); b != buffers.rend(); ++b) {
            if (b->second)
                cudaFreeHost(b->first);
            else
                cudaFree(b->first);
        }
        cudaStreamDestroy(stream);
    }
};

void prompts(int mode, bool direct, int rows, bool capture, bool small = false) {
    if (std::getenv("FNX_TRANSPORT_TEST_TRACE"))
        std::printf("prompt case: mode=%d direct=%d rows=%d graph=%d small=%d\n", mode, direct, rows, capture, small);
    std::array<PromptCard, 2> cards{PromptCard(0, mode, direct, rows), PromptCard(1, mode, direct, rows)};
    const size_t count = (size_t)rows * fnx::N, slot4 = count / 4;
    auto launch = [&](PromptCard &c, unsigned seq) {
        if (small) {
            const int n4 = (int)slot4;
            const size_t offset = (seq & 1u) * fnx::NCARD * slot4;
            fnx::k_pfa_push<<<fnx::grid_for(slot4), 256, 0, c.stream>>>(
                (const float4 *)c.values, n4, c.peer_box, c.peer_flags, c.counter, c.dev, seq, offset, slot4);
            fnx::k_pfa_sum<<<fnx::grid_for(slot4), 256, 0, c.stream>>>(c.values, rows, c.box, c.flags, c.dev, seq,
                                                                       offset, slot4, c.error);
        } else {
            fnx::pf_ring_run(c.ring, c.dev, c.dev, c.values, rows, seq, c.error, c.stream);
        }
        check(cudaGetLastError());
    };
    for (auto &c : cards) {
        check(cudaSetDevice(c.dev));
        auto &next = cards[1 - c.dev];
        c.ring.nflags = next.ring.flags;
        for (int set = 0; set < 2; ++set) {
            c.ring.nin[0][set] = next.ring.in[0][set];
            c.ring.nag[set] = next.ring.ag[set];
        }
        float4 *boxes[2];
        unsigned *flags[2];
        for (int d = 0; d < 2; ++d) {
            c.ring.pflags[d] = cards[d].ring.flags;
            for (int set = 0; set < 2; ++set)
                c.ring.pag[d][set] = cards[d].ring.ag[set];
            boxes[d] = cards[d].box;
            flags[d] = cards[d].flags;
        }
        check(cudaMemcpy(c.peer_box, boxes, sizeof(boxes), cudaMemcpyHostToDevice));
        check(cudaMemcpy(c.peer_flags, flags, sizeof(flags), cudaMemcpyHostToDevice));
    }
    std::array<std::vector<float>, 2> input{std::vector<float>(count), std::vector<float>(count)};
    std::vector<float> output(count);
    for (unsigned seq = 1; seq <= 3; ++seq) {
        // Capture each sequence separately: production prompt graphs bind seq by value.
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            if (c.exec)
                check(cudaGraphExecDestroy(c.exec));
            if (c.graph)
                check(cudaGraphDestroy(c.graph));
            c.exec = nullptr;
            c.graph = nullptr;
            if (capture) {
                check(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal));
                launch(c, seq);
                check(cudaStreamEndCapture(c.stream, &c.graph));
                check(cudaGraphInstantiate(&c.exec, c.graph, 0));
            }
            for (size_t i = 0; i < count; ++i) {
                input[c.dev][i] = ((int)((i + c.dev * 11 + seq * 7) % 128) - 64) / 16.f + .0003f;
                if (seq == 3 && i % 127 == 0) {
                    const int first = i / fnx::N < (size_t) (rows / 2) ? 0 : 1;
                    input[c.dev][i] = c.dev == first ? -32752.f : 65520.f;
                }
            }
            check(cudaMemcpyAsync(c.values, input[c.dev].data(), count * 4, cudaMemcpyHostToDevice, c.stream));
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            if (capture)
                check(cudaGraphLaunch(c.exec, c.stream));
            else
                launch(c, seq);
        }
        for (auto &c : cards) {
            check(cudaSetDevice(c.dev));
            check(cudaStreamSynchronize(c.stream));
            check(cudaMemcpy(output.data(), c.values, count * 4, cudaMemcpyDeviceToHost));
            unsigned error = 0;
            check(cudaMemcpy(&error, c.error, sizeof(error), cudaMemcpyDeviceToHost));
            if (error)
                throw std::runtime_error("prompt exchange raised an error flag");
            for (size_t i = 0; i < count; ++i) {
                const int first = i / fnx::N >= (size_t)(rows / 2) ? 1 : 0;
                const float packed = __half2float(__float2half(input[first][i]));
                const float expected = __half2float(__float2half(packed + input[1 - first][i]));
                if (output[i] != expected)
                    throw std::runtime_error("prompt exchange differs from the CPU ring rounding reference");
            }
        }
    }
}

void policies() {
    if (fnx::cuda_nccl_line("RCCL: FNX_PF_RCCL_F32; RCCL_DEFAULT_ON; /tmp/FOORCCL") !=
        "NCCL: FNX_PF_RCCL_F32; RCCL_DEFAULT_ON; /tmp/FOORCCL")
        throw std::runtime_error("CUDA log changed an environment variable or library path");
    int probes = 0;
    auto probe = [&](std::string &why) {
        ++probes;
        why = "injected failure";
        return false;
    };
    if (fnx::peer_decide(nullptr, false, probe).use || probes)
        throw std::runtime_error("peer default changed");
    if (fnx::peer_decide("0", true, probe).use || probes)
        throw std::runtime_error("forced host performed a probe");
    const auto failed = fnx::peer_decide("1", false, probe);
    if (failed.use || probes != 1 || failed.line.empty())
        throw std::runtime_error("failed probe did not select host");
    int opens = 0;
    auto open = [&](std::string &why) {
        ++opens;
        why = "injected failure";
        return false;
    };
    if (fnx::rccl_decide(nullptr, true, false, open).use || opens)
        throw std::runtime_error("CUDA NCCL default changed");
    if (fnx::rccl_decide("1", false, false, open).use || opens)
        throw std::runtime_error("NCCL bypassed peer gate");
    if (fnx::rccl_decide("1", true, false, open).use || opens != 1)
        throw std::runtime_error("NCCL fallback failed");
}
} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        policies();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2)
            return 77;
        for (int d = 0; d < 2; ++d) {
            cudaDeviceProp p{};
            check(cudaGetDeviceProperties(&p, d));
            if (p.major != 7 || p.minor != 5)
                return 77;
        }
        std::string why;
        if (!fnx::peer_enable_and_probe({0, 1}, why))
            throw std::runtime_error("peer probe: " + why);
        std::printf("PASS directed store/read/flag probes: %s\n", why.c_str());
        // Re-enabling deliberately returns the handled CUDA error 704. Check
        // this in CTest, separately from the sanitizer's zero-API-error run.
        const bool sanitizer = argc > 1 && std::strstr(argv[1], "sanitizer") != nullptr;
        if (!sanitizer) {
            if (!fnx::peer_enable_and_probe({0, 1}, why) || cudaGetLastError() != cudaSuccess)
                throw std::runtime_error("repeated peer probe left an error: " + why);
            std::puts("PASS repeated probe with peer access already enabled");
        }
        if (argc > 1 && std::strncmp(argv[1], "--nccl", 6) == 0) {
            std::shared_ptr<fnx::RcclState> state;
            const bool fallback = std::strstr(argv[1], "fallback") != nullptr;
            const bool ok = fnx::rccl_open({0, 1}, state, why, fallback ? std::chrono::seconds(sanitizer ? 10 : 2) : std::chrono::seconds(30));
            if (ok == fallback) throw std::runtime_error("unexpected NCCL result: " + why);
            if (fallback) {
                std::printf("PASS bounded NCCL rejection: %s\n", why.c_str());
                sums(false, false, 3, false);
                sums(false, false, 16, false);
                std::puts("PASS host exchanges after NCCL failure");
            } else {
                std::puts("PASS runtime-loaded NCCL exact self-test");
                nccl_prompt_rounding(state);
            }
        } else {
            for (bool peer : {false, true})
                for (bool f32 : {false, true})
                    for (int rows : {1, 3, 4, 7, 16})
                        for (bool graph : {false, true})
                            sums(peer, f32, rows, graph);
            std::puts("PASS 40 exchange cases, both cards, three changed-input/tag replays per case");
            for (bool f32 : {false, true})
                for (int rows : {1, 3, 4, 7, 16})
                    for (bool graph : {false, true})
                        sums(true, f32, rows, graph, false, true);
            std::puts("PASS 20 device reduce/gather cases with host rounding, FP16/FP32, direct and graph");
            for (int rows : {1, 3, 16})
                for (bool graph : {false, true})
                    for (int call : {0, 1}) reused_tags(rows, graph, call);
            std::puts("PASS 12 reused-tag cases, both mailbox sets, delayed peer, direct and graph");
            for (bool peer : {false, true})
                for (int rows : {1, 3, 4, 7, 16})
                    for (bool graph : {false, true})
                        attention(peer, rows, graph);
            for (int rows : {1, 3, 16})
                for (bool graph : {false, true}) sums(true, false, rows, graph, true);
            std::puts("PASS SM prompt host ring after inheriting decode peer state");
            std::puts("PASS 20 attention-merge cases, both cards, three changed-input/tag replays per case");
            for (int mode : {0, 1, 2}) // host/kernel, host/DMA, peer/kernel
                for (bool direct : {false, true})
                    for (int rows : {1, 3, 16, 257})
                        for (bool graph : {false, true})
                            prompts(mode, direct, rows, graph);
            std::puts("PASS 48 prompt ring cases, both cards, three changed-input/sequence runs per case");
            for (int rows : {1, 3, 16, 257})
                for (bool graph : {false, true})
                    prompts(2, false, rows, graph, true);
            std::puts("PASS 8 prompt small-chunk cases, both cards, three changed-input/sequence runs per case");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
