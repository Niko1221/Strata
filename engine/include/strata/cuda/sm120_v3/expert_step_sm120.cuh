#pragma once
// expert_step_sm120.cuh — a mixture-of-experts layer for 1 to 8 tokens whose missing experts are computed by the CPU and by the GPU at the same time.
// Built on the kernels of moe_overlap_sm120.cuh; everything runs inside one captured CUDA graph, and the host launches it without waiting.
//
//   route     top-k per token; hits and misses; every missing expert is fetched once, however many tokens chose it
//   hits      W1 -> activation and Q8_1 -> W2 for the experts on the card                      ... at the same time as ...
//   misses    the card's part of every missing expert travels over PCIe and is computed there  ... at the same time as ...
//   CPU       the other part is computed where it lies, by cpu_expert.hpp, which the route kernel calls through pinned memory
//   combine   out[m] = sum over the token's experts of gate * W2 output, plus the CPU's sum
//
// AN EXPERT ON THE HOST is cut once, at load time, into two complete smaller experts, first the CPU's, then the card's: blocks of 256 hidden values with
// their rows of gate and up and their columns of down. cut() does it. Each part lies in one piece, so the CPU reads no gaps and one DMA copy moves the
// card's part. LayerShape::cpu_blocks says how many blocks the CPU takes: 0 = none, all = nothing is streamed. An expert ON THE CARD is always whole: W1 (gate
// rows, then up rows) at 0, W2 at offset2.
//
// RESULTS against a run with every expert on the card (resident = true): equal up to rounding, not bit for bit, also with cpu_blocks = 0. The step launches the
// weight kernel for hits and for misses separately, and a list kernel like xl_sm120.cuh cuts the rows into pieces depending on how many entries are live.
// Measured: rel_l2 at most 1.7e-5 per layer and token. A weight kernel whose sums do not depend on the list gives equal bits with cpu_blocks = 0.
//
// HOW A DECODER JOINS
//   1. ONE OffloadStep per model, whatever the number of tokens per step: Model::tokens = the largest M. Capture as many graphs as needed (M = 1, 4, 8), and name M in
//      every call of a layer. They share the CPU threads, the ring, the expert table and the exchange, so M may change from step to step. Two objects would start two
//      sets of spinning threads on the same cores (measured: steps 3 to 5 times slower) and have two tables, of which an ExpertExchange updates only one.
//   2. In every graph: step.begin(s), exchange.capture_begin(s), the layers, exchange.capture_end(s, M). All graphs run on one stream.
//   3. Per layer, one call takes the place of gate/up, activation, down and gated sum of the ROUTED experts:
//        step.layer_chosen(s, l, M, ids, gates, x, out, gemv)     the decoder has chosen: ids and gates [M][top_k] on the card, as its own top-k kernel writes them. So
//                                                                 a kernel that does more than the choice (the shared down matrix, a quantiser) stays as it is.
//        step.layer(s, l, M, logits, x, out, gemv)                the step chooses from logits [M][experts], see Router
//      x: the experts' input as ActQ16 [M][k1]. out: [M][n2] FP32, the sum over the token's experts in the order of the list. Read it only after a wait.
//   4. ORDER of the list: that of ids. layer() writes ascending ids. Take the same order in the run with all experts on the card, or the sums round differently.
//   5. gemv(part, g, s, pdl) launches the decoder's own list kernel for W1 (part 0) and W2 (part 1), with g.N, g.K and g.experts.count as given, g.sum = false. It has to
//      skip ids < 0 and must read list and weights AFTER its wait: in this step the list is written by the kernel right in front (xl::Config::list_ready = false).
//   6. ACTIVATION INSIDE THE DOWN KERNEL: if gemv can also be called with GroupedGemv<HiddenRows>, the step launches no activation of its own; pass
//      {g.x.in, g.x.limit} on as xl::Activated. Both ways give the same bits.
//   7. On the card: slots for the kept experts plus a few spare ones of every size, tokens * top_k staging slots (inside init()), one scratch expert.
//   8. On the host: all experts once in pinned memory, cut with cut() after measure_split(); register filled memory with cudaHostRegister, that is faster.
//   9. Threads: the CPU gang (engine.cpus) and one for demand copies spin while steps run and sleep after 20 ms without work; one for the exchange naps between its chunks.
//      The thread that launches should sleep while it waits (cudaEventBlockingSync, or polling with short sleeps). All together must stay below a container's quota.
//  10. Launch every graph with launch_step(). Any number of steps may be queued.
//
// RULES: those of moe_overlap_sm120.cuh, and:
//   * At most moe::kMaxTopK = 128 picks per layer (tokens * top_k); all of them may be different and missing. launch_step() and health() as there.
//   * The engine's threads spin on the cores in StepConfig::engine.cpus. Keep the thread that launches steps and waits for the card off these cores and their SMT
//     siblings: hold a cpu::LooseAffinity(engine.cpus) in it. A waiting thread on the same core slowed the CPU part by up to three times.
//   * TIME-OUT: if the host does not answer within limit_ns, the layer goes on with wrong numbers, health() says cudaErrorTimeout, and no later layer waits again until
//     clear_health(). So queued steps are blocked for limit_ns once, not once per layer, and no more requests go to the CPU. Drop the results of all steps since the last
//     good health(). Behind clear_health() the steps are right again (tested with time-outs that strike in most steps).
//   * WHEN OTHER PROGRAMS NEED THE CPU the CPU part comes late and the gain is lost: with 2 to 3 of 6 cores taken, 1.23 to 1.27x became 0.92 to 1.19x (Hy4.1, RTX 5090,
//     Ryzen 5 5600X). Watch the time of a step. demand()->cpu_wait_ns (how long the card waited for the CPU) is only a hint: between two quiet runs of the same speed it
//     differed by a factor of two. If steps stay slower, measure_split() again and cut the experts anew. That needs a pause, because no step may run while the host
//     blobs change. Falling back to streaming within a running graph is not built in.
//   * Doorbell or pull kernel, and how large? measure_stream() finds out at start-up (expert_split_sm120.cuh). StepConfig's defaults are only a start.
//   * Ask cpu::default_engine_config() for the cores; it respects a container's CPU quota. More spinning threads than the quota allows are stopped for 10 ms and more.

#include "moe_overlap_sm120.cuh"

#include "cpu_expert.hpp"

#include <limits>
#include <memory>
#include <type_traits>

namespace strata::cuda::sm120_v3::offload {

using moe::kMaxTopK;

struct LayerShape {
    int hidden = 0, k1 = 0, n2 = 0;                       // gate and up: hidden x k1; down: n2 x hidden
    cpu::Fmt f1 = cpu::Fmt::kIQ2XXS, f2 = cpu::Fmt::kIQ3XXS;
    int cpu_blocks = 0;                                   // of 256 hidden values
};
// Byte offsets that follow from a LayerShape. pair: 2 with gate and up, 1 with a single first matrix.
struct Parts {
    int pair = 2, blocks = 0;
    std::size_t block1 = 0, block2 = 0;                   // bytes of 256 hidden values in W1 and in W2
    std::size_t offset2 = 0, whole = 0;                   // the expert on the card
    std::size_t cpu_bytes = 0, gpu1 = 0, gpu2 = 0;        // host: CPU part (padded), then the card's part: W1, W2
    std::size_t gpu_offset2 = 0, host = 0;                // W2 in the card's part; the whole host blob
};
inline std::size_t pad256(std::size_t v) { return (v + 255) & ~static_cast<std::size_t>(255); }
inline Parts parts_of(const LayerShape& s, moe::Activation act) {
    Parts p;
    p.pair = act == moe::Activation::kSwiGLU ? 2 : 1;
    p.blocks = s.hidden / 256;
    p.block1 = 256 * static_cast<std::size_t>(p.pair) * cpu::row_bytes(s.f1, s.k1);
    p.block2 = static_cast<std::size_t>(s.n2) * cpu::block_bytes(s.f2);
    p.offset2 = pad256(p.blocks * p.block1);
    p.whole = pad256(p.offset2 + p.blocks * p.block2);
    const std::size_t mine = static_cast<std::size_t>(p.blocks - s.cpu_blocks);
    p.cpu_bytes = pad256(static_cast<std::size_t>(s.cpu_blocks) * (p.block1 + p.block2));
    p.gpu1 = mine * p.block1;
    p.gpu2 = mine * p.block2;
    p.gpu_offset2 = pad256(p.gpu1);
    p.host = p.cpu_bytes + pad256(p.gpu_offset2 + p.gpu2);
    return p;
}
// Where the CPU finds its part of a host blob.
inline cpu::ExpertWeights cpu_part(const LayerShape& s, const Parts& p, const std::uint8_t* host) {
    const std::size_t c = static_cast<std::size_t>(s.cpu_blocks);
    return {host, p.pair == 2 ? host + c * p.block1 / 2 : nullptr, host + c * p.block1};
}
// Whole expert (gate rows, up rows, W2 at offset2) to host blob.
inline void cut(const LayerShape& s, const Parts& p, const std::uint8_t* whole, std::uint8_t* host) {
    const std::size_t half = p.block1 / p.pair, b2 = cpu::block_bytes(s.f2);
    const auto part = [&](std::size_t from, std::size_t count, std::uint8_t* w1, std::uint8_t* w2) {
        for (int g = 0; g < p.pair; ++g) std::memcpy(w1 + g * count * half, whole + (g * static_cast<std::size_t>(p.blocks) + from) * half, count * half);
        for (int n = 0; n < s.n2; ++n) std::memcpy(w2 + n * count * b2, whole + p.offset2 + (n * static_cast<std::size_t>(p.blocks) + from) * b2, count * b2);
    };
    const std::size_t c = static_cast<std::size_t>(s.cpu_blocks);
    if (c > 0) part(0, c, host, host + c * p.block1);
    if (c < static_cast<std::size_t>(p.blocks)) part(c, p.blocks - c, host + p.cpu_bytes, host + p.cpu_bytes + p.gpu_offset2);
}

// Pinned words that tell the host when a layer waits for missing experts: waiting = ticket from the route kernel, served = the same from combine.
struct Demand {
    alignas(64) volatile std::uint32_t waiting;
    alignas(64) volatile std::uint32_t served;
    volatile std::uint32_t cpu_wait_ns;                    // sum over all layers so far, wraps around: how long the card waited for the CPU after its own work was done
    bool quiet() const { return waiting == served; }
};

// How the router's logits become the choice and the weights: the top_k largest score + bias; weight = gate_scale * score, divided by the sum over the picks if
// normalize is set. The four models (Task 23's fact sheets): Hy4.1 kSigmoid, normalize, 3.998; NemoChonk kSigmoid, normalize, 3.16; DeepSeek kSqrtSoftplus,
// normalize, 1.5; Qwen4 kSoftmax, normalize, 1. kSoftmax: weight = p / sum of p over the picks with p = softmax(logits); needs normalize, takes no bias.
enum class Router { kSigmoid, kSqrtSoftplus, kSoftmax };

// Input of W2 for a gemv that applies the activation itself: the FP32 results of W1, [entry][pair * g.K], gate rows before up rows; limit = Model::act_limit, kNoLimit without a clamp.
struct HiddenRows {
    const float* in;
    float limit;
};

static_assert(cpu::kMaxMissing >= kMaxTopK, "every pick of a layer may be a missing expert of its own");

template <class Act> struct ValueOf;
template <> struct ValueOf<ActQ81> { using type = std::int8_t; };
template <> struct ValueOf<ActQ16> { using type = std::int16_t; };

template <class Act>
struct RouteArgs {
    const float* logits;                 // [tokens][experts]
    const float* bias;                   // [experts] or nullptr
    const std::int32_t* ids;             // [tokens][top_k]: the choice was made elsewhere; nullptr: by pick_topk()
    const float* gates;
    const std::uint8_t* const* resident;
    const std::uint8_t* const* host;     // the card's part of every host blob
    const std::uint32_t* epoch;
    moe::LayerState* st;
    moe::SlotSeal* seals;
    std::uint8_t* slots;
    moe::Mail* mail;                     // doorbell path
    moe::Arrival* arrival;
    std::uint32_t* ticket;               // device: [0] number of layers so far that missed something, [1] number of mails to the CPU so far, [2] see Demand::cpu_wait_ns, [3] a time-out has happened
    Demand* demand;
    // the CPU's ring; nullptr: the CPU takes no part
    std::uint8_t* ring;
    Act x;
    std::size_t mail_bytes, at_ask, at_scale, at_off, at_q;
    std::size_t stride, offset2, gpu_offset2;
    int ring_mask, k1;
    int experts, top_k, tokens, layer;
    Router score;
    float gate_scale;
    bool normalize, stream, pdl;         // stream: the card's part is not empty
};

// The logit for kSoftmax: it orders the experts like the softmax, and the weights need only the differences between the picks.
template <int = 0>
__device__ __forceinline__ float score_of(Router s, float v) {
    return s == Router::kSigmoid ? moe::score_of<moe::Score::kSigmoid>(v) : s == Router::kSqrtSoftplus ? moe::score_of<moe::Score::kSqrtSoftplus>(v) : v;
}

// Top-k of one token per block: 2^n >= experts threads, one expert each, sorted with a bitonic network. NaN sorts last. The picks are written in ascending order
// of their ids. s_pick: kMaxTopK values.
template <class Act>
__device__ __forceinline__ void pick_topk(const RouteArgs<Act>& a, int m, std::uint64_t* s_key, float* s_sum, int* s_pick) {
    const int t = threadIdx.x, n = blockDim.x, lane = t & 31, warp = t >> 5;
    const float* logits = a.logits + static_cast<std::size_t>(m) * a.experts;
    unsigned long long key = 0;
    if (t < a.experts) {
        const float k = score_of(a.score, logits[t]) + (a.bias ? a.bias[t] : 0.0f) + 0.0f;
        const std::uint32_t v = __float_as_uint(k);
        key = static_cast<unsigned long long>(k != k ? 0u : (v >> 31) ? ~v : v | 0x80000000u) << 32 | static_cast<std::uint32_t>(moe::kMaxExperts - 1 - t);
    }
    const auto exchange = [&](int partner) {
        unsigned long long other;
        if ((t ^ partner) < 32) {
            other = __shfl_xor_sync(0xFFFFFFFFu, key, t ^ partner);
        } else {
            s_key[t] = key;
            __syncthreads();
            other = s_key[partner];
            __syncthreads();
        }
        key = (t < partner) == (key > other) ? key : other;
    };
    for (int size = 2; size <= n; size <<= 1) {
        exchange(t ^ (size - 1));
        for (int half = size >> 2; half > 0; half >>= 1) exchange(t ^ half);
    }
    const bool ranked = t < a.top_k;
    const int id = ranked ? moe::kMaxExperts - 1 - static_cast<int>(key & 0xFFFFFFFFu) : 0;
    float w = ranked ? score_of(a.score, logits[id]) : 0.0f;
    if (a.score == Router::kSoftmax) {  // relative to the best pick, so that nothing overflows
        if (t == 0) s_sum[0] = w;
        __syncthreads();
        w = ranked ? expf(w - s_sum[0]) : 0.0f;
        __syncthreads();
    }
    float sum = w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane == 0) s_sum[warp] = sum;
    if (ranked) s_pick[t] = id;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < min(kMaxTopK / 32, n >> 5); ++i) sum += s_sum[i];
    if (ranked) {
        int r = m * a.top_k;
        for (int i = 0; i < a.top_k; ++i) r += s_pick[i] < id;
        a.st->expert[r] = id;
        a.st->gate[r] = a.normalize ? a.gate_scale * w / (sum + 1e-20f) : a.gate_scale * w;
    }
}

// One block of at least 128 threads, one per pick: hits, misses, requests, and the CPU's mail.
template <class Act>
__device__ __forceinline__ void split_picks(const RouteArgs<Act>& a, int* s_id, int* s_first, std::uint32_t* s_mask) {
    const int t = threadIdx.x, picks = a.tokens * a.top_k, lane = t & 31, warp = t >> 5;
    moe::LayerState* st = a.st;
    const bool live = t < picks;
    if (a.ids && live) {
        st->expert[t] = a.ids[t];
        st->gate[t] = a.gates[t];
    }
    const int id = live ? st->expert[t] : -1;
    const std::uint8_t* dev = live ? a.resident[id] : nullptr;
    const bool miss = live && dev == nullptr;
    if (t < kMaxTopK) s_id[t] = miss ? id : -1;
    __syncthreads();
    int first = t;  // the first pick that misses the same expert
    if (miss)
        for (int r = 0; r < t; ++r)
            if (s_id[r] == id) {
                first = r;
                break;
            }
    const bool fetch = miss && first == t;
    const std::uint32_t bits = __ballot_sync(0xFFFFFFFFu, fetch), miss_bits = __ballot_sync(0xFFFFFFFFu, miss);
    if (lane == 0 && warp < kMaxTopK / 32) {
        s_mask[warp] = bits;
        s_mask[kMaxTopK / 32 + warp] = miss_bits;
    }
    __syncthreads();
    const int warps = min(kMaxTopK / 32, static_cast<int>(blockDim.x) >> 5);
    int before = __popc(bits & ((1u << lane) - 1u)), fetches = 0, misses = 0;
    for (int w = 0; w < warps; ++w) {
        if (w < warp) before += __popc(s_mask[w]);
        fetches += __popc(s_mask[w]);
        misses += __popc(s_mask[kMaxTopK / 32 + w]);
    }
    if (t < kMaxTopK) s_first[t] = fetch ? before : -1;
    __syncthreads();
    const int slot = miss ? s_first[first] : -1;
    // Two counters: a layer without a CPU part writes no mail, and the CPU's threads wait for consecutive numbers.
    // After a time-out no mail goes out until clear_health(): nobody waits for the answers then, so the card would overrun the ring of a CPU that is slow or gone.
    const bool post = a.ring && fetches > 0 && *const_cast<const volatile std::uint32_t*>(a.ticket + 3) == 0u;
    const std::uint32_t epoch = *a.epoch, ticket = a.ticket[0] + (fetches > 0 ? 1u : 0u), call = a.ticket[1] + (post ? 1u : 0u);

    if (live) {
        const std::uint8_t* at = miss ? a.slots + slot * a.stride : dev;
        st->ptr1[t] = at;
        st->ptr2[t] = at + (miss ? a.gpu_offset2 : a.offset2);
        st->hit[t] = miss ? -1 : t;
        st->miss[t] = miss && a.stream ? t : -1;
        st->slot[t] = slot;
    }
    if (fetch && a.stream) {
        const moe::Request r = {a.host[id], slot, id};
        st->demand.req[slot] = r;
        if (a.mail) a.mail->req[slot] = r;
        const moe::SlotSeal none = {0u, 0u, 0u, 0u};
        a.seals[slot] = none;
    }
    const int wanted = a.stream ? fetches : 0;
    if (t == 0) {
        st->demand.count = wanted;
        st->demand.layer = a.layer;
        st->demand.epoch = epoch;
        st->epoch = epoch;
        st->misses = misses;
        st->fetched = fetches;
        st->pad = static_cast<int>(call);
        st->demand.pad = static_cast<int>(ticket);
        a.ticket[0] = ticket;
        a.ticket[1] = call;
        if (a.arrival && wanted == 0) {
            a.arrival->part1 = epoch;
            a.arrival->part2 = epoch;
        }
        if (fetches > 0) a.demand->waiting = ticket;
    }
    if (post) {
        std::uint8_t* mail = a.ring + (call & static_cast<std::uint32_t>(a.ring_mask)) * a.mail_bytes;
        cpu::Ask* ask = reinterpret_cast<cpu::Ask*>(mail + a.at_ask);
        if (fetch) {
            std::uint32_t who = 0;
            for (int m = 0; m < a.tokens; ++m) {
                float gate = 0.0f;
                for (int r = 0; r < a.top_k; ++r)
                    if (s_id[m * a.top_k + r] == id) {
                        gate = st->gate[m * a.top_k + r];
                        who |= 1u << m;
                    }
                ask[slot].gate[m] = gate;
            }
            ask[slot].expert = id;
            ask[slot].tokens = who;
        }
        const int lines = a.tokens * (a.k1 >> 4) * static_cast<int>(sizeof(typename ValueOf<Act>::type)), metas = a.tokens * (a.k1 >> 5);
#pragma unroll 1
        for (int i = t; i < lines; i += blockDim.x) {
            const uint4* q = reinterpret_cast<const uint4*>(a.x.q);
            uint4 v;
            if constexpr (std::is_same<Act, ActQ16>::value) {  // split order: of 64 values the even positions (lines 0-3 of 8), then the odd ones
                const int from = (i & ~7) + 2 * (i & 3);
                const uint4 c = q[from], d = q[from + 1];
                const std::uint32_t pick = i & 4 ? 0x7632u : 0x5410u;
                v = make_uint4(__byte_perm(c.x, c.y, pick), __byte_perm(c.z, c.w, pick), __byte_perm(d.x, d.y, pick), __byte_perm(d.z, d.w, pick));
            } else {
                v = q[i];
            }
            reinterpret_cast<uint4*>(mail + a.at_q)[i] = v;
        }
#pragma unroll 1
        for (int i = t; i < metas; i += blockDim.x) {
            const Q81Meta v = a.x.meta[i];
            reinterpret_cast<float*>(mail + a.at_scale)[i] = v.scale;
            reinterpret_cast<float*>(mail + a.at_off)[i] = v.scale * static_cast<float>(v.sum);
        }
        if (t == 0) {
            reinterpret_cast<cpu::MailHead*>(mail)->layer = a.layer;
            reinterpret_cast<cpu::MailHead*>(mail)->tokens = a.tokens;
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) reinterpret_cast<cpu::MailHead*>(mail)->header = static_cast<std::uint64_t>(call) << 32 | static_cast<std::uint32_t>(fetches);
    }
    __syncthreads();
    if (t == 0 && a.mail) {
        __threadfence_system();
        a.mail->header = static_cast<std::uint64_t>(epoch) << 32 | static_cast<std::uint32_t>(wanted);
    }
}

// M = 1: both in one kernel. Otherwise topk_kernel (a block per token), then split_kernel. With a given choice split_kernel alone.
template <class Act, bool SPLIT>
__global__ void topk_kernel(RouteArgs<Act> a) {
    __shared__ std::uint64_t s_key[moe::kMaxExperts];
    __shared__ float s_sum[moe::kMaxExperts / 32];  // one per warp of the block
    __shared__ int s_id[kMaxTopK], s_first[kMaxTopK];
    __shared__ std::uint32_t s_mask[2 * kMaxTopK / 32];
    moe::enter(a.pdl);
    pick_topk(a, blockIdx.x, s_key, s_sum, s_id);
    if constexpr (SPLIT) {
        __syncthreads();
        __threadfence_block();
        split_picks(a, s_id, s_first, s_mask);
    }
}
template <class Act>
__global__ void split_kernel(RouteArgs<Act> a) {
    __shared__ int s_id[kMaxTopK], s_first[kMaxTopK];
    __shared__ std::uint32_t s_mask[2 * kMaxTopK / 32];
    moe::enter(a.pdl);
    split_picks(a, s_id, s_first, s_mask);
}

// x of token m to every one of its picks, because the weight kernels read one row per list entry.
template <class Act>
__global__ void spread_kernel(Act x, typename ValueOf<Act>::type* q, Q81Meta* meta, int k1, int top_k, bool pdl) {
    moe::enter(pdl);
    const int r = blockIdx.x, m = blockIdx.y, i = threadIdx.x;
    const std::size_t from = m, to = static_cast<std::size_t>(m) * top_k + r;
#pragma unroll 1
    for (int j = i; j < (k1 >> 4) * static_cast<int>(sizeof(*q)); j += blockDim.x) reinterpret_cast<uint4*>(q + to * k1)[j] = reinterpret_cast<const uint4*>(x.q + from * k1)[j];
#pragma unroll 1
    for (int j = i; j < (k1 >> 5); j += blockDim.x) meta[to * (k1 >> 5) + j] = x.meta[from * (k1 >> 5) + j];
}

template <class Act>
struct MidArgs {
    const std::int32_t* ids;
    const float* y;
    typename ValueOf<Act>::type* q;
    Q81Meta* meta;
    int n1, hidden;
    float limit;
    bool pdl;
};
// h = act(W1 x), quantised for W2, for 8 and 16 bits. blockIdx.y: list entry. L = limit. Rounded like xl::SwiGlu and xl::SoftSquare.
//   kSwiGLU  g' = min(g, L);  h = g' * sigmoid(g') * clamp(u, -L, L)      routed experts of Hy4.1 and DeepSeek: L = 10; Qwen4: infinity
//   kReLU2   h = max(0, L * tanh(x / L))^2                                NemoChonk: L = 16. NOT the hard clamp of moe::activation_kernel, which the model does not use.
template <class Act, moe::Activation A>
__global__ void activation_kernel(MidArgs<Act> a) {
    using Q = typename ValueOf<Act>::type;
    moe::enter(a.pdl);
    const int slot = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (a.ids && a.ids[slot] < 0) return;
    const bool live = i < (a.hidden >> 2);
    float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        const float4* y = reinterpret_cast<const float4*>(a.y + static_cast<std::size_t>(slot) * a.n1);
        const float4 g = y[i];
        if constexpr (A == moe::Activation::kSwiGLU) {
            const float4 u = y[(a.hidden >> 2) + i];
            const auto glu = [&](float gate, float up) {
                gate = fminf(gate, a.limit);
                return __fmul_rn(__fmul_rn(gate, __fdiv_rn(1.0f, 1.0f + expf(-gate))), fmaxf(fminf(up, a.limit), -a.limit));
            };
            h = make_float4(glu(g.x, u.x), glu(g.y, u.y), glu(g.z, u.z), glu(g.w, u.w));
        } else {
            const auto relu2 = [&](float v) {
                v = v > 0.0f ? __fmul_rn(a.limit, tanhf(__fdiv_rn(v, a.limit))) : 0.0f;
                return __fmul_rn(v, v);
            };
            h = make_float4(relu2(g.x), relu2(g.y), relu2(g.z), relu2(g.w));
        }
    }
    Q81Meta m;
    const auto word = act::quantize_lanes<Q>(h, m);
    if (live) {
        using Word = typename act::QuantTraits<Q>::Word;
        reinterpret_cast<Word*>(a.q + static_cast<std::size_t>(slot) * a.hidden)[i] = word;
        if ((i & 7) == 0) a.meta[static_cast<std::size_t>(slot) * (a.hidden >> 5) + (i >> 3)] = m;
    }
}

// Doorbell path: holds the miss branch back until the host's copies have landed, like moe::arrival_kernel(). failed: on the card, set by the first time-out.
template <int = 0>
__global__ void arrival_kernel(const std::uint32_t* word, const std::uint32_t* epoch, moe::StepStatus* status, moe::Health* health, std::uint32_t* failed, unsigned long long limit_ns) {
    pdl_wait_fence_trigger();
    const std::uint32_t want = *epoch;
    const unsigned long long t0 = moe::global_ns(), limit = *const_cast<const volatile std::uint32_t*>(failed) ? 0ULL : limit_ns;
    while (*const_cast<const volatile std::uint32_t*>(word) != want) {
        if (moe::global_ns() - t0 > limit) {
            atomicAdd(&status->timeouts, 1u);
            *failed = 1u;
            health->timeout = want;
            break;
        }
    }
    __threadfence();
}

struct CombineArgs {
    const moe::LayerState* st;
    const moe::SlotSeal* seals;  // nullptr: nothing is streamed
    moe::StepStatus* status;
    moe::Health* health;
    Demand* demand;
    std::uint32_t* waited;       // device: sum of the waiting times
    std::uint32_t* failed;       // device: set by the first time-out; nobody waits any more
    const float* y;              // [picks][n2]
    float* out;                  // [tokens][n2]
    const std::uint8_t* reply;   // the CPU's ring; nullptr: no part
    std::size_t reply_bytes, at_flag;
    unsigned long long limit_ns;
    int ring_mask, n2, top_k, tokens;
    std::uint32_t bytes;
    bool pdl;
};

// blockIdx.y: token. The CPU's sum comes last.
template <int = 0>
__global__ void combine_kernel(CombineArgs a) {
    moe::enter(a.pdl);
    const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    const bool first = blockIdx.x == 0 && m == 0;
    const std::uint32_t call = static_cast<std::uint32_t>(a.st->pad);
    if (first) {
        if (threadIdx.x == 0) {
            a.status->misses += a.st->misses;
            a.status->fetched += a.st->fetched;
        }
        for (int r = threadIdx.x; a.seals && r < a.tokens * a.top_k; r += blockDim.x) {
            if (a.st->miss[r] < 0) continue;
            const moe::SlotSeal s = a.seals[a.st->slot[r]];
            const std::uint32_t layer = a.st->demand.layer, expert = a.st->expert[r];
            if (s.epoch != a.st->epoch || s.layer != layer || s.expert != expert || s.bytes != a.bytes) {
                atomicAdd(&a.status->stale, 1u);
                a.health->stale = a.st->epoch;
                a.status->bad_layer = layer;
                a.status->bad_rank = r;
                a.status->bad_expert = expert;
            }
        }
    }
    const bool ask = a.reply && a.st->fetched > 0;
    const std::uint8_t* reply = a.reply + (call & static_cast<std::uint32_t>(a.ring_mask)) * a.reply_bytes;
    if (ask) {
        if (threadIdx.x == 0) {
            const volatile std::uint32_t* flag = reinterpret_cast<const volatile std::uint32_t*>(reply + a.at_flag);
            const unsigned long long t0 = moe::global_ns(), limit = *const_cast<const volatile std::uint32_t*>(a.failed) ? 0ULL : a.limit_ns;
            while (*flag != call) {
                if (moe::global_ns() - t0 > limit) {
                    if (first) atomicAdd(&a.status->timeouts, 1u);
                    *a.failed = 1u;
                    a.health->timeout = a.st->epoch;
                    break;
                }
            }
            if (first) {
                *a.waited += static_cast<std::uint32_t>(moe::global_ns() - t0);
                a.demand->cpu_wait_ns = *a.waited;
            }
            __threadfence_system();
        }
        __syncthreads();
    }
    if (first && threadIdx.x == 0 && a.st->fetched > 0) a.demand->served = static_cast<std::uint32_t>(a.st->demand.pad);
    if (i >= (a.n2 >> 2)) return;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < a.top_k; ++k) {  // in the order of the list
        const int r = m * a.top_k + k;
        if (a.st->hit[r] < 0 && a.st->miss[r] < 0) continue;
        const float4 v = reinterpret_cast<const float4*>(a.y + static_cast<std::size_t>(r) * a.n2)[i];
        const float g = a.st->gate[r];
        s = make_float4(fmaf(g, v.x, s.x), fmaf(g, v.y, s.y), fmaf(g, v.z, s.z), fmaf(g, v.w, s.w));
    }
    if (ask) {
        const float4 v = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(reply) + static_cast<std::size_t>(m) * a.n2)[i];
        s = make_float4(s.x + v.x, s.y + v.y, s.z + v.z, s.w + v.w);
    }
    reinterpret_cast<float4*>(a.out + static_cast<std::size_t>(m) * a.n2)[i] = s;
}

// ============================================================================
// Host thread of the doorbell path: moe::DoorbellServer with a size per layer
// ============================================================================
// It answers whatever step a layer's header names and leaves out what older steps still ask for. See the comments there.
class DemandServer {
  public:
    ~DemandServer() { stop(); }
    cudaError_t start(int device, const std::vector<Parts>& parts, const moe::Mail* mail, moe::Arrival* arrival, moe::SlotSeal* seals, std::uint8_t* slots, std::size_t stride, unsigned long long limit_ns) {
        parts_ = parts;
        mail_ = mail;
        arrival_ = arrival;
        seals_ = seals;
        slots_ = slots;
        stride_ = stride;
        nap_ = std::chrono::nanoseconds(limit_ns / 8 < 2000000ULL ? limit_ns / 8 : 2000000ULL);
        cudaError_t e = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaHostAlloc(&words_, kRing * sizeof(std::uint32_t), cudaHostAllocDefault);
        if (e == cudaSuccess) e = cudaHostAlloc(&stamps_, kRing * kMaxTopK * sizeof(moe::SlotSeal), cudaHostAllocDefault);
        if (e == cudaSuccess) worker_ = std::thread([this, device] { serve(device); });
        return e;
    }
    void wake() {
        {
            std::lock_guard<std::mutex> hold(lock_);
            called_ = true;
        }
        wake_.notify_one();
    }
    cudaError_t error() const { return static_cast<cudaError_t>(error_.load()); }
    void stop() {  // the graph must not be running
        if (!worker_.joinable()) return;
        halt_.store(true);
        wake();
        worker_.join();
        cudaStreamSynchronize(copy_);
        cudaStreamDestroy(copy_);
        cudaFreeHost(words_);
        cudaFreeHost(stamps_);
    }

  private:
    using Clock = std::chrono::steady_clock;
    static constexpr int kRing = 1024;
    void keep(cudaError_t e) {
        if (e != cudaSuccess) error_.store(static_cast<int>(e));
    }
    void serve(int device) {
        keep(cudaSetDevice(device));
        const int layers = static_cast<int>(parts_.size());
        std::vector<std::uint32_t> seen(parts_.size(), 0);
        std::uint32_t newest = 0;
        const auto older = [](std::uint32_t a, std::uint32_t b) { return static_cast<std::int32_t>(a - b) < 0; };
        Clock::time_point busy = Clock::now();
        while (!halt_.load(std::memory_order_relaxed)) {
            bool any = false;
            for (int l = 0; l < layers; ++l) {
                const std::uint32_t step = static_cast<std::uint32_t>(mail_[l].header >> 32);
                if (older(newest, step)) newest = step;
            }
            for (int l = 0; l < layers; ++l) {
                const std::uint64_t header = mail_[l].header;
                const std::uint32_t step = static_cast<std::uint32_t>(header >> 32);
                if (step == seen[l]) continue;
                seen[l] = step;
                if (older(step, newest)) continue;
                newest = step;
                any = true;
                std::atomic_thread_fence(std::memory_order_acquire);
                answer(step, l, static_cast<int>(header & 0xFFFFFFFFu));
            }
            const Clock::time_point now = Clock::now();
            if (any) busy = now;
            if (now - busy < std::chrono::milliseconds(20)) continue;
            std::unique_lock<std::mutex> hold(lock_);
            if (wake_.wait_for(hold, nap_, [&] { return called_; })) busy = Clock::now();
            called_ = false;
        }
    }
    void answer(std::uint32_t step, int l, int count) {
        if (count == 0) return;
        const Parts& p = parts_[l];
        const moe::Mail& m = mail_[l];
        const std::uint32_t at = next_++ % kRing;
        words_[at] = step;
        moe::SlotSeal* seal = stamps_ + static_cast<std::size_t>(at) * kMaxTopK;
        for (int part = 0; part < 2; ++part) {
            const std::size_t offset = part ? p.gpu_offset2 : 0, bytes = part ? p.gpu2 : p.gpu1;
            for (int i = 0; i < count; ++i) {
                const moe::Request r = m.req[i];
                seal[i] = {step, static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(r.expert), static_cast<std::uint32_t>(p.gpu1 + p.gpu2)};
                keep(cudaMemcpyAsync(slots_ + r.slot * stride_ + offset, r.src + offset, bytes, cudaMemcpyHostToDevice, copy_));
            }
            if (part) keep(cudaMemcpyAsync(seals_ + m.req[0].slot, seal, count * sizeof(moe::SlotSeal), cudaMemcpyHostToDevice, copy_));  // slots are consecutive
            keep(cudaMemcpyAsync(part ? &arrival_[l].part2 : &arrival_[l].part1, words_ + at, sizeof(std::uint32_t), cudaMemcpyHostToDevice, copy_));
        }
    }
    std::vector<Parts> parts_;
    const moe::Mail* mail_ = nullptr;
    moe::Arrival* arrival_ = nullptr;
    moe::SlotSeal* seals_ = nullptr;
    std::uint8_t* slots_ = nullptr;
    std::size_t stride_ = 0;
    cudaStream_t copy_ = nullptr;
    std::uint32_t* words_ = nullptr;
    moe::SlotSeal* stamps_ = nullptr;
    std::uint32_t next_ = 0;
    std::chrono::nanoseconds nap_{0};
    bool called_ = false;  // under lock_
    std::atomic<bool> halt_{false};
    std::atomic<int> error_{0};
    std::mutex lock_;
    std::condition_variable wake_;
    std::thread worker_;
};

// ============================================================================
// The step
// ============================================================================
constexpr float kNoLimit = 1e30f;  // Model::act_limit of a model without a clamp
struct Model {
    int layers = 0, experts = 0, top_k = 0, tokens = 1;    // tokens: of the largest step
    std::vector<LayerShape> shape;             // [layers]
    moe::Activation act = moe::Activation::kSwiGLU;
    // HAS TO BE SET, init() refuses the default: a wrong value clamps hidden values, or fails to, without any error. From the four models' own files:
    //   Hy4.1      kSwiGLU, 10         g = min(gate, 10), u = clamp(up, -10, 10). Only the routed experts; its shared expert and its dense layer have no clamp
    //   DeepSeek   kSwiGLU, 10         the same
    //   NemoChonk  kReLU2,  16         max(0, 16 * tanh(x / 16)) squared
    //   Qwen4      kSwiGLU, kNoLimit
    float act_limit = std::numeric_limits<float>::quiet_NaN();
    Router score = Router::kSigmoid;
    bool normalize = true;
    float gate_scale = 1.0f;
    const cpu::Codebook* book[cpu::kFormats] = {};         // by cpu::Fmt; needed for the formats of layers with cpu_blocks > 0
    // ActQ81 together with a CPU part: a hidden value at a rounding tie can become another 8-bit number on the CPU than on the card. That moved a layer's output by up to
    // 6.9e-4 (rel_l2, Hy4.1 shapes, M = 4), outside the parity limit of 5e-4. So init() refuses it unless the caller says that he accepts this. ActQ16: at most 1.1e-5.
    bool accept_q81_ties = false;
};
struct StepConfig {
    bool doorbell = false;                     // the card's part comes by DMA through a host thread instead of a pull kernel
    bool pdl = true;
    int pull_ctas = 8, pull_warps = 2;         // measure_stream() in expert_split_sm120.cuh finds the best way for a machine
    unsigned long long limit_ns = 200000000ULL;
    cpu::EngineConfig engine;                  // used if any layer has cpu_blocks > 0
};

// Act: ActQ16 (the main path) or ActQ81 for the inputs of both matrices.
template <class Act = ActQ16>
class OffloadStep {
    using Value = typename ValueOf<Act>::type;

  public:
    OffloadStep() = default;
    OffloadStep(const OffloadStep&) = delete;
    OffloadStep& operator=(const OffloadStep&) = delete;
    ~OffloadStep() {
        for (auto& e : engines_) e->stop();
        server_.reset();
        for (void* p : owned_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
    }

    // host[layers * experts]: blobs made by cut(), in pinned mapped memory; read while steps run.
    cudaError_t init(const Model& m, const StepConfig& c, const std::uint8_t* const* host) {
        const int picks = m.tokens * m.top_k;
        if (state_ || m.layers < 1 || static_cast<int>(m.shape.size()) != m.layers || m.tokens < 1 || m.tokens > cpu::kMaxRowsX || m.top_k < 1 || picks > kMaxTopK || m.top_k > m.experts || m.experts > moe::kMaxExperts) return cudaErrorInvalidValue;
        if (!(m.act_limit > 0.0f) || (m.act == moe::Activation::kReLU2 && !(m.act_limit <= kNoLimit))) return cudaErrorInvalidValue;  // not set, or infinity * tanh(0)
        for (const LayerShape& s : m.shape) {
            if (s.hidden % 256 || s.k1 % 256 || s.n2 % 64 || s.cpu_blocks < 0 || s.cpu_blocks > s.hidden / 256) return cudaErrorInvalidValue;
            if (s.k1 != m.shape[0].k1 || s.n2 != m.shape[0].n2 || s.hidden != m.shape[0].hidden) return cudaErrorInvalidValue;  // formats and cuts may differ, sizes not
        }
        if (m.score == Router::kSoftmax && !m.normalize) return cudaErrorInvalidValue;
        for (const LayerShape& s : m.shape)
            if (s.cpu_blocks > 0 && std::is_same<Act, ActQ81>::value && !m.accept_q81_ties) return cudaErrorNotSupported;
        model_ = m;
        cfg_ = c;
        const LayerShape& s = m.shape[0];
        pair_ = m.act == moe::Activation::kSwiGLU ? 2 : 1;
        for (const LayerShape& v : m.shape) {
            parts_.push_back(parts_of(v, m.act));
            stride_ = std::max(stride_, parts_.back().host - parts_.back().cpu_bytes);
        }
        stride_ = std::max<std::size_t>(stride_, 256);
        sort_ = 128;
        while (sort_ < m.experts) sort_ *= 2;
        const std::size_t L = m.layers, R = picks, M = m.tokens;
        const std::size_t cells = L * m.experts;
        cudaError_t e = cudaSuccess;
        const auto alloc = [&](auto*& p, std::size_t n, bool zero) {
            void* v = nullptr;
            if (e == cudaSuccess) e = cudaMalloc(&v, n * sizeof(*p));
            if (e == cudaSuccess) owned_.push_back(v);
            if (e == cudaSuccess && zero) e = cudaMemset(v, 0, n * sizeof(*p));
            p = static_cast<std::remove_reference_t<decltype(p)>>(v);
        };
        const auto pin = [&](auto*& p, std::size_t bytes) {
            void* v = nullptr;
            if (e == cudaSuccess) e = cudaHostAlloc(&v, bytes, cudaHostAllocMapped);
            if (e == cudaSuccess) {
                pinned_.push_back(v);
                std::memset(v, 0, bytes);
            }
            p = static_cast<std::remove_reference_t<decltype(p)>>(v);
        };
        alloc(state_, L, true);
        alloc(seals_, R, true);
        alloc(slots_, R * stride_, false);
        alloc(epoch_, 1, true);
        alloc(ticket_, 4, true);
        alloc(status_, 1, true);
        alloc(arrival_, L, true);
        alloc(resident_, cells, true);
        alloc(host_, cells, true);
        for (int b = 0; b < 2; ++b) {  // hits, misses: the rows of the two launches have different lengths
            alloc(y1_[b], R * pair_ * s.hidden, false);
            alloc(hq_[b], R * s.hidden, false);
            alloc(hm_[b], R * (s.hidden / 32), false);
        }
        alloc(y2_, R * s.n2, false);
        if (M > 1) {
            alloc(xq_, R * s.k1, false);
            alloc(xm_, R * (s.k1 / 32), false);
        }
        pin(health_, sizeof(moe::Health));
        pin(demand_, sizeof(Demand));
        if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
        if (e != cudaSuccess) return e;

        std::vector<const std::uint8_t*> gpu(cells);
        for (std::size_t i = 0; i < cells; ++i) gpu[i] = host[i] + parts_[i / m.experts].cpu_bytes;
        if ((e = cudaMemcpy(const_cast<std::uint8_t**>(host_), gpu.data(), cells * sizeof(void*), cudaMemcpyHostToDevice)) != cudaSuccess) return e;

        std::vector<cpu::ExpertShape> on_cpu;
        cpu_layer_ = -1;
        for (int l = 0; l < m.layers; ++l) {
            const LayerShape& v = m.shape[l];
            cpu::ExpertShape x;
            x.f1 = v.f1;
            x.f2 = v.f2;
            x.k1 = v.k1;
            x.hidden = 256 * v.cpu_blocks;
            x.cpu_hidden = v.cpu_blocks > 0 ? 0 : -1;  // 0: all of x.hidden; -1: this layer has no part for the CPU
            x.n2 = v.n2;
            x.act = m.act == moe::Activation::kSwiGLU ? cpu::Activation::kSwiGLU : cpu::Activation::kReLU2;
            x.limit = m.act_limit;
            x.book1 = m.book[static_cast<int>(v.f1)];
            x.book2 = m.book[static_cast<int>(v.f2)];
            x.max_tokens = m.tokens;
            x.wide = std::is_same<Act, ActQ16>::value;
            on_cpu.push_back(x);
            if (v.cpu_blocks > 0 && cpu_layer_ < 0) cpu_layer_ = l;
        }
        if (cpu_layer_ >= 0) {
            const cpu::ExpertShape& x = on_cpu[cpu_layer_];
            lay_ = cpu::ring_layout(x);
            ring_.slots = 64;
            pin(ring_.mail, ring_.slots * lay_.mail_bytes);
            pin(ring_.reply, ring_.slots * lay_.reply_bytes);
            if (e != cudaSuccess) return e;
            weights_.resize(cells);
            for (std::size_t i = 0; i < cells; ++i) {
                const std::size_t l = i / m.experts;
                weights_[i] = m.shape[l].cpu_blocks ? cpu_part(m.shape[l], parts_[l], host[i]) : cpu::ExpertWeights{host[i], host[i], host[i]};
            }
            engines_.emplace_back(new cpu::ExpertEngine);
            if (!engines_[0]->start(on_cpu, weights_.data(), m.experts, ring_, c.engine)) return cudaErrorNotSupported;
        }
        if (c.doorbell) {
            pin(mail_, L * sizeof(moe::Mail));
            if (e != cudaSuccess) return e;
            int device = 0;
            if ((e = cudaGetDevice(&device)) != cudaSuccess) return e;
            const cpu::LooseAffinity loose(cpu_layer_ >= 0 ? c.engine.cpus : std::vector<int>());
            server_.reset(new DemandServer);
            e = server_->start(device, parts_, mail_, arrival_, seals_, slots_, stride_, c.limit_ns);
        }
        return e;
    }
    // [layers * experts]: whole experts on the card, or nullptr. Ordered on s like moe::OverlappedMoe::set_tables().
    cudaError_t set_resident(cudaStream_t s, const std::uint8_t* const* resident) {
        return cudaMemcpyAsync(const_cast<std::uint8_t**>(resident_), resident, static_cast<std::size_t>(model_.layers) * model_.experts * sizeof(void*), cudaMemcpyHostToDevice, s);
    }
    void set_bias(const float* bias) { bias_ = bias; }  // device memory [layers][experts], before the capture; not with kSoftmax

    cudaError_t health() const {
        const cudaError_t e = server_ ? server_->error() : cudaSuccess;
        return e != cudaSuccess ? e : health_->timeout ? cudaErrorTimeout : health_->stale ? cudaErrorIllegalState : cudaSuccess;
    }
    // While no step is running. After a time-out the step waits for the host again only after this call.
    cudaError_t clear_health() {
        const cudaError_t e = cudaMemset(ticket_ + 3, 0, sizeof(std::uint32_t));
        health_->stale = health_->timeout = 0;
        return e == cudaSuccess ? cudaStreamSynchronize(nullptr) : e;
    }
    cudaError_t launch_step(cudaGraphExec_t exec, cudaStream_t s) {
        const cudaError_t e = health();
        if (e != cudaSuccess) return e;
        if (server_) server_->wake();
        for (auto& x : engines_) x->wake();
        return cudaGraphLaunch(exec, s);
    }

    cudaError_t begin(cudaStream_t s) const { return launch(moe::begin_step_kernel<>, dim3(1), dim3(1), 0, s, false, epoch_, status_); }

    // tokens: of the step that is being captured, 1 .. Model::tokens. x: tokens rows, out[tokens][n2]. gemv: see HOW A DECODER JOINS. resident: every expert of the layer is
    // on the card, no miss branch. layer(): logits[tokens][experts]. layer_chosen(): ids[tokens][top_k], 0 .. experts - 1, no id twice for one token, and gates[tokens][top_k].
    template <class Gemv>
    cudaError_t layer(cudaStream_t s, int l, int tokens, const float* logits, const Act& x, float* out, const Gemv& gemv, bool resident = false) {
        return logits ? run(s, l, tokens, logits, nullptr, nullptr, x, out, gemv, resident) : cudaErrorInvalidValue;
    }
    template <class Gemv>
    cudaError_t layer_chosen(cudaStream_t s, int l, int tokens, const std::int32_t* ids, const float* gates, const Act& x, float* out, const Gemv& gemv, bool resident = false) {
        return ids && gates ? run(s, l, tokens, nullptr, ids, gates, x, out, gemv, resident) : cudaErrorInvalidValue;
    }

    const Parts& parts(int l) const { return parts_[l]; }
    // Builds the whole expert of layer l at `to` from a host blob that lies at `blob` on the card: copies within the card, queued on s.
    cudaError_t assemble(int l, const std::uint8_t* blob, std::uint8_t* to, cudaStream_t s) const {
        const Parts& p = parts_[l];
        const std::size_t half = p.block1 / p.pair, b2 = p.block2 / model_.shape[l].n2, c = model_.shape[l].cpu_blocks, all = p.blocks;
        for (int part = 0; part < 2; ++part) {
            const std::size_t from = part ? c : 0, count = part ? all - c : c;
            if (count == 0) continue;
            const std::uint8_t *w1 = part ? blob + p.cpu_bytes : blob, *w2 = part ? w1 + p.gpu_offset2 : w1 + c * p.block1;
            cudaError_t e = cudaMemcpy2DAsync(to + from * half, all * half, w1, count * half, count * half, p.pair, cudaMemcpyDeviceToDevice, s);
            if (e == cudaSuccess) e = cudaMemcpy2DAsync(to + p.offset2 + from * b2, all * b2, w2, count * b2, count * b2, model_.shape[l].n2, cudaMemcpyDeviceToDevice, s);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    const Demand* demand() const { return demand_; }
    const moe::StepStatus* status() const { return status_; }
    const std::uint32_t* epoch() const { return epoch_; }
    const moe::LayerState* state(int l) const { return state_ + l; }
    const std::uint8_t** table() const { return resident_; }
    int cpu_threads() const { return engines_.empty() ? 0 : engines_[0]->threads(); }
    // For tests, only while no step runs. requests(): how many the card has sent to the CPU so far. answered(): is the last one answered? A moment after a step always; false for
    // long: the threads are stuck.
    std::uint32_t requests() const {
        std::uint32_t last = 0;
        return cudaMemcpy(&last, ticket_ + 1, sizeof last, cudaMemcpyDeviceToHost) == cudaSuccess ? last : 0;
    }
    bool answered() const {
        const std::uint32_t last = cpu_layer_ < 0 ? 0 : requests();
        return last == 0 || *reinterpret_cast<const volatile std::uint32_t*>(ring_.reply + (last & (ring_.slots - 1)) * lay_.reply_bytes + lay_.flag) == last;
    }
    // For tests: the host threads go away, as if they had crashed.
    void stop_host_threads(bool engine, bool doorbell) {
        if (engine && !engines_.empty()) engines_[0]->stop();
        if (doorbell && server_) server_->stop();
    }

  private:
    // Whether gemv applies the activation itself.
    template <class Gemv>
    static constexpr bool kFused = std::is_invocable<const Gemv&, int, const GroupedGemv<HiddenRows>&, cudaStream_t, bool>::value;

    template <class Gemv>
    cudaError_t run(cudaStream_t s, int l, int M, const float* logits, const std::int32_t* ids, const float* gates, const Act& x, float* out, const Gemv& gemv, bool resident) {
        if (l < 0 || l >= model_.layers || M < 1 || M > model_.tokens) return cudaErrorInvalidValue;
        const LayerShape& sh = model_.shape[l];
        const Parts& p = parts_[l];
        const bool stream = p.gpu1 > 0 && !resident, by_cpu = sh.cpu_blocks > 0 && !resident;
        RouteArgs<Act> r = route_args(l, M, logits, x, stream, by_cpu);
        r.ids = ids;
        r.gates = gates;
        cudaError_t e = cudaSuccess;
        Act rows = x;
        if (M == 1 && !ids) {
            e = launch(topk_kernel<Act, true>, dim3(1), dim3(sort_), 0, s, cfg_.pdl, r);
        } else {
            if (!ids) e = launch(topk_kernel<Act, false>, dim3(M), dim3(sort_), 0, s, cfg_.pdl, r);
            if (e == cudaSuccess) e = launch(split_kernel<Act>, dim3(1), dim3(M == 1 ? 128 : 256), 0, s, cfg_.pdl, r);
        }
        if (e == cudaSuccess && M > 1) {
            e = launch(spread_kernel<Act>, dim3(model_.top_k, M), dim3(128), 0, s, cfg_.pdl, x, xq_, xm_, sh.k1, model_.top_k, cfg_.pdl);
            rows = {xq_, xm_};
        }
        if (e != cudaSuccess) return e;
        if (!stream) {
            if ((e = expert(s, l, M, 0, by_cpu ? state_[l].hit : nullptr, rows, sh.hidden, gemv, cfg_.pdl)) != cudaSuccess) return e;
            return combine(s, l, M, out, cfg_.pdl, false, by_cpu);
        }
        // Both branches side by side. Only one of them may start under PDL, because the wait of a second one would also wait for the first kernel of the other. A pull kernel
        // starts the transfer itself, so there it has to be the misses (see moe::OverlappedMoe::fork()). With the doorbell the route kernel's mail has started the transfer
        // and the CPU already: then it is the hits, which are all there is in most layers.
        const bool hits_linked = cfg_.doorbell && cfg_.pdl;
        std::vector<cudaGraphNode_t> root, first, second, computed, hit_end;
        const int part = sh.hidden - 256 * sh.cpu_blocks;
        if ((e = tails(s, &root)) != cudaSuccess) return e;
        if ((e = expert(s, l, M, 0, state_[l].hit, rows, sh.hidden, gemv, hits_linked)) != cudaSuccess || (e = tails(s, &hit_end)) != cudaSuccess) return e;
        if ((e = set_tails(s, root)) != cudaSuccess || (e = fetch(s, l, 0, cfg_.pdl && !hits_linked)) != cudaSuccess || (e = tails(s, &first)) != cudaSuccess) return e;
        if ((e = fetch(s, l, 1, cfg_.pdl)) != cudaSuccess || (e = tails(s, &second)) != cudaSuccess) return e;
        if ((e = set_tails(s, first)) != cudaSuccess || (e = stage1(s, l, M, 1, state_[l].miss, rows, part, gemv, false)) != cudaSuccess || (e = tails(s, &computed)) != cudaSuccess) return e;
        computed.insert(computed.end(), second.begin(), second.end());
        if ((e = set_tails(s, computed)) != cudaSuccess || (e = stage2(s, l, M, 1, state_[l].miss, part, gemv, false)) != cudaSuccess || (e = tails(s, &computed)) != cudaSuccess) return e;
        hit_end.insert(hit_end.end(), computed.begin(), computed.end());
        if ((e = set_tails(s, hit_end)) != cudaSuccess) return e;
        return combine(s, l, M, out, false, true, by_cpu);
    }

    static cudaError_t tails(cudaStream_t s, std::vector<cudaGraphNode_t>* out) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* deps = nullptr;
        std::size_t n = 0;
        #if CUDART_VERSION >= 13000
        const cudaError_t e = cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &deps, nullptr, &n);
#else
        const cudaError_t e = cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &deps, &n);
#endif
        if (e != cudaSuccess) return e;
        if (status != cudaStreamCaptureStatusActive) return cudaErrorInvalidValue;
        out->assign(deps, deps + n);
        return cudaSuccess;
    }
    static cudaError_t set_tails(cudaStream_t s, std::vector<cudaGraphNode_t> nodes) {
        #if CUDART_VERSION >= 13000
        return cudaStreamUpdateCaptureDependencies(s, nodes.data(), nullptr, nodes.size(), cudaStreamSetCaptureDependencies);
#else
        return cudaStreamUpdateCaptureDependencies(s, nodes.data(), nodes.size(), cudaStreamSetCaptureDependencies);
#endif
    }
    RouteArgs<Act> route_args(int l, int M, const float* logits, const Act& x, bool stream, bool by_cpu) const {
        RouteArgs<Act> r{};
        r.logits = logits;
        r.bias = bias_ ? bias_ + static_cast<std::size_t>(l) * model_.experts : nullptr;
        r.resident = resident_ + static_cast<std::size_t>(l) * model_.experts;
        r.host = host_ + static_cast<std::size_t>(l) * model_.experts;
        r.epoch = epoch_;
        r.st = state_ + l;
        r.seals = seals_;
        r.slots = slots_;
        r.mail = mail_ ? mail_ + l : nullptr;
        r.arrival = mail_ ? arrival_ + l : nullptr;
        r.ticket = ticket_;
        r.demand = demand_;
        r.x = x;
        if (by_cpu) {
            r.ring = ring_.mail;
            r.ring_mask = ring_.slots - 1;
            r.mail_bytes = lay_.mail_bytes;
            r.at_ask = lay_.ask;
            r.at_scale = lay_.scale;
            r.at_off = lay_.off;
            r.at_q = lay_.q;
        }
        r.stride = stride_;
        r.offset2 = parts_[l].offset2;
        r.gpu_offset2 = parts_[l].gpu_offset2;
        r.k1 = model_.shape[l].k1;
        r.experts = model_.experts;
        r.top_k = model_.top_k;
        r.tokens = M;
        r.layer = l;
        r.score = model_.score;
        r.gate_scale = model_.gate_scale;
        r.normalize = model_.normalize;
        r.stream = stream;
        r.pdl = cfg_.pdl;
        return r;
    }
    cudaError_t fetch(cudaStream_t s, int l, int part, bool pdl) const {
        const Parts& p = parts_[l];
        if (cfg_.doorbell) {
            return launch(arrival_kernel<>, dim3(1), dim3(1), 0, s, pdl, part ? &arrival_[l].part2 : &arrival_[l].part1, &state_[l].epoch, status_, health_, ticket_ + 3, cfg_.limit_ns);
        }
        moe::PullArgs a{};
        a.list = &state_[l].demand;
        a.seals = seals_;
        a.slots = slots_;
        a.stride = stride_;
        a.offset = part ? p.gpu_offset2 : 0;
        a.bytes = part ? p.gpu2 : p.gpu1;
        a.pdl = pdl;
        return launch(moe::pull_kernel<moe::kPullUnroll>, dim3(cfg_.pull_ctas), dim3(32 * cfg_.pull_warps), 0, s, pdl, a);
    }
    template <class Gemv>
    cudaError_t stage1(cudaStream_t s, int l, int M, int b, const std::int32_t* ids, const Act& x, int hidden, const Gemv& gemv, bool pdl) const {
        GroupedGemv<Act> g{};
        g.experts = {state_[l].ptr1, ids, M * model_.top_k};
        g.x = x;
        g.y = y1_[b];
        g.M = 1;
        g.N = pair_ * hidden;
        g.K = model_.shape[l].k1;
        g.shared_x = M == 1;
        const cudaError_t e = gemv(0, g, s, pdl);
        if (e != cudaSuccess || kFused<Gemv>) return e;
        const MidArgs<Act> m = {ids, y1_[b], hq_[b], hm_[b], pair_ * hidden, hidden, model_.act_limit, cfg_.pdl};
        return launch(model_.act == moe::Activation::kSwiGLU ? activation_kernel<Act, moe::Activation::kSwiGLU> : activation_kernel<Act, moe::Activation::kReLU2>, dim3((hidden / 4 + 127) / 128, M * model_.top_k), dim3(128), 0, s, cfg_.pdl, m);
    }
    template <class Gemv>
    cudaError_t stage2(cudaStream_t s, int l, int M, int b, const std::int32_t* ids, int hidden, const Gemv& gemv, bool pdl) const {
        const auto fill = [&](auto& g) {
            g.experts = {state_[l].ptr2, ids, M * model_.top_k};
            g.y = y2_;
            g.M = 1;
            g.N = model_.shape[l].n2;
            g.K = hidden;
        };
        if constexpr (kFused<Gemv>) {
            GroupedGemv<HiddenRows> g{};
            fill(g);
            g.x = {y1_[b], model_.act_limit};
            return gemv(1, g, s, pdl);
        } else {
            GroupedGemv<Act> g{};
            fill(g);
            g.x = {hq_[b], hm_[b]};
            return gemv(1, g, s, pdl);
        }
    }
    template <class Gemv>
    cudaError_t expert(cudaStream_t s, int l, int M, int b, const std::int32_t* ids, const Act& x, int hidden, const Gemv& gemv, bool pdl) const {
        const cudaError_t e = stage1(s, l, M, b, ids, x, hidden, gemv, pdl);
        return e != cudaSuccess ? e : stage2(s, l, M, b, ids, hidden, gemv, cfg_.pdl);
    }
    cudaError_t combine(cudaStream_t s, int l, int M, float* out, bool pdl, bool streamed, bool by_cpu) const {
        CombineArgs a{};
        a.st = state_ + l;
        a.seals = streamed ? seals_ : nullptr;
        a.status = status_;
        a.health = health_;
        a.demand = demand_;
        a.waited = ticket_ + 2;
        a.failed = ticket_ + 3;
        a.y = y2_;
        a.out = out;
        a.reply = by_cpu ? ring_.reply : nullptr;
        a.reply_bytes = lay_.reply_bytes;
        a.at_flag = lay_.flag;
        a.limit_ns = cfg_.limit_ns;
        a.ring_mask = ring_.slots - 1;
        a.n2 = model_.shape[l].n2;
        a.top_k = model_.top_k;
        a.tokens = M;
        a.bytes = static_cast<std::uint32_t>(parts_[l].gpu1 + parts_[l].gpu2);
        a.pdl = pdl;
        return launch(combine_kernel<>, dim3((a.n2 / 4 + 127) / 128, a.tokens), dim3(128), 0, s, pdl, a);
    }

    Model model_;
    StepConfig cfg_;
    int pair_ = 2, sort_ = 0, cpu_layer_ = -1;
    std::size_t stride_ = 0;
    std::vector<Parts> parts_;
    moe::LayerState* state_ = nullptr;
    moe::SlotSeal* seals_ = nullptr;
    std::uint8_t* slots_ = nullptr;
    std::uint32_t *epoch_ = nullptr, *ticket_ = nullptr;
    moe::StepStatus* status_ = nullptr;
    moe::Arrival* arrival_ = nullptr;
    const std::uint8_t **resident_ = nullptr, **host_ = nullptr;
    float *y1_[2] = {}, *y2_ = nullptr;
    Value *hq_[2] = {}, *xq_ = nullptr;
    Q81Meta *hm_[2] = {}, *xm_ = nullptr;
    moe::Health* health_ = nullptr;
    Demand* demand_ = nullptr;
    moe::Mail* mail_ = nullptr;
    const float* bias_ = nullptr;
    cpu::Ring ring_;
    cpu::RingLayout lay_{};
    std::vector<cpu::ExpertWeights> weights_;
    std::vector<std::unique_ptr<cpu::ExpertEngine>> engines_;
    std::unique_ptr<DemandServer> server_;
    std::vector<void*> owned_, pinned_;
};

}  // namespace strata::cuda::sm120_v3::offload
