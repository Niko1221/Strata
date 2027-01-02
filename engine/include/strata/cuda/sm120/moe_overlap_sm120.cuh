#pragma once
// moe_overlap_sm120.cuh — a mixture-of-experts step whose missing experts arrive over PCIe while the resident ones compute, all inside
// one captured CUDA graph. The host launches the graph and never waits: the GPU decides which experts are missing and fetches them.
//
//   route      top-k of the router logits; splits the k experts into hits (in VRAM) and misses; writes the requests
//   hits       W1 -> activation and Q8_1 -> W2 for the resident experts           ... at the same time as ...
//   misses     pull W1 -> pull W2 from mapped pinned memory; W1, activation, W2 for the missing experts as soon as their bytes are there
//   combine    out = sum over the top-k of gate * W2 output, in top-k order; checks the seal of every staged slot
//
// USAGE (capture once, replay for every token)
//   moe::OverlappedMoe step;
//   moe::measure_link(pinned, bytes, s, &link);                           // once per machine
//   step.init(shape, layers, moe::default_step_config(link, shape));      // device buffers and staging slots
//   step.set_tables(s, resident, host);                                   // [layers * experts] addresses; resident = nullptr: not in VRAM
//   cudaStreamBeginCapture(s, ...);
//   step.begin(s);
//   for (l ...) { router(s, l); step.layer(s, l, logits[l], x[l], out[l], gemv1, gemv2); ... }
//   cudaStreamEndCapture(s, &graph);  cudaGraphInstantiate(&exec, ...);
//   e = step.launch_step(exec, s);                                        // instead of cudaGraphLaunch, once per token
//   gemv1 and gemv2 are callables: cudaError_t(const GroupedGemv<ActQ81>&, cudaStream_t, bool pdl). They must skip slots with ids[e] < 0 and
//   read nothing that an earlier kernel writes before their griddepcontrol.wait.
//
// RULES
//   * Capture the layers in the order in which they run. A graph may leave out layers of the object. An object has one state, so only one of its
//     graphs may run at a time.
//   * launch_step() refuses to launch, and health() says why, once a step has computed with bytes it did not ask for or has waited too long
//     for them. The output of that step is wrong. After cudaStreamSynchronize, health() covers every step launched so far; status() (device
//     memory) has the counts.
//   * A kernel behind the layer may read the layer's inputs at once. It may read `out` only after its own griddepcontrol.wait, as usual under PDL:
//     combine_kernel lets the next kernel go before it writes `out`.
//
// An expert is one blob: W1 at 0, W2 at offset2, 16-byte aligned, the same layout in VRAM and in pinned memory. Pinned memory has to be
// mapped (cudaHostAlloc does that) and must not change while a step runs. Tables may be changed between steps, in stream order.
//
// Outputs sit at their top-k rank whether an expert was a hit or a miss, and the sum runs over the ranks. So the result bits do not depend
// on what was resident.
//
// Why a kernel fetches the experts: a copy node has a fixed source address, and inside the body of a conditional node it is not even
// faster (HANDOFF_REPORT.md). Path::kConditional and Path::kDoorbell exist for comparison and for hosts where they win.

#include "act_quant_sm120.cuh"
#include "sm120_common.cuh"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::cuda::sm120::moe {

constexpr int kMaxTopK = 128;
constexpr int kMaxExperts = 1024;
constexpr int kPullUnroll = 8;  // 512-byte pieces a warp of the pull kernel has in flight

// L = ExpertShape::act_limit. STRATA VERIFIED FORMULAS (Wave 0 patches):
//   kSwiGLU: W1 returns gate g, then up u (n1 = 2 k2).  g' = min(g, L);  h = g' * sigmoid(g') * clamp(u, -L, L)
//   kReLU2:  n1 = k2.  Soft tanh clamp (L * tanhf(x * (1 / L)))^2 for x > 0, else 0 (matches nc_kernels.cu / ncx_kernels.cu).
enum class Activation { kSwiGLU, kReLU2 };
enum class Score { kSigmoid, kSqrtSoftplus, kSoftmaxTopK };  // sigmoid, sqrt(softplus), or raw-logit top-k softmax (Qwen4)

struct ExpertShape {
    int top_k = 0, experts = 0;
    int n1 = 0, k1 = 0, n2 = 0, k2 = 0;
    std::size_t bytes1 = 0, offset2 = 0, bytes2 = 0;
    Activation act = Activation::kSwiGLU;
    float act_limit = 10.0f;                      // see Activation; infinity: no limit
    // The router picks the top_k largest score(logit) + bias; on equal keys the lower id wins. gate = gate_scale * score, without the bias, and
    // with `normalize` divided by the guarded sum over the picks (norm_floor / norm_additive_eps).
    Score score = Score::kSigmoid;
    bool normalize = true;
    float gate_scale = 1.0f;
    float norm_floor = 6.103515625e-5f;           // 2^-14 for Hy4.1/Qwen4, 0.0f for NemoChonk (sum>0?scale/sum:0), 1e-20f additive for DSV41
    bool norm_additive_eps = false;               // true: denom = sum + norm_floor (DSV41); false: fmaxf(sum, norm_floor)
    bool bias_in_score_space = true;              // NemoChonk: true -> score + bias, false -> logit + bias
    std::size_t blob() const { return (offset2 + bytes2 + 255) & ~static_cast<std::size_t>(255); }
};

// ============================================================================
// Device structures
// ============================================================================
struct Request {
    const std::uint8_t* src;
    std::int32_t slot, expert;
};
struct RequestList {
    std::uint32_t epoch;
    std::int32_t count, layer, pad;
    Request req[kMaxTopK];
};
// Written by whoever fills a slot. combine compares it with what the router asked for in this step.
struct SlotSeal { std::uint32_t epoch, layer, expert, bytes; };

struct LayerState {
    const std::uint8_t* ptr1[kMaxTopK];           // where W1 and W2 of rank r are: resident or staged
    const std::uint8_t* ptr2[kMaxTopK];
    std::int32_t hit[kMaxTopK], miss[kMaxTopK];   // r, or -1 if rank r belongs to the other list
    std::int32_t expert[kMaxTopK], slot[kMaxTopK];
    float gate[kMaxTopK];
    std::uint32_t epoch;
    std::int32_t misses, fetched, pad;            // fetched: misses that no prefetch had covered
    RequestList demand, early;
};
struct StepStatus {
    std::uint32_t steps, stale, timeouts, pad;    // stale has to stay 0
    std::uint64_t misses, fetched;
    std::int32_t bad_layer, bad_rank, bad_expert, pad2;
};
struct Trace {  // optional: nanoseconds of the GPU's global timer
    unsigned long long route_end, pull_begin, pull_end, hits_end, miss_end, combine_begin;
};
struct Arrival { std::uint32_t part1, part2; };
struct alignas(64) Health {                       // pinned memory: the last step in which it happened, written by the GPU
    volatile std::uint32_t stale, timeout;
};
struct alignas(64) Mail {                         // pinned memory: the GPU writes req, then header = epoch << 32 | count
    volatile std::uint64_t header;
    Request req[kMaxTopK];
};

// PDL prologue. pdl: this launch has the PDL attribute. The next kernel starts only when every block has triggered, so one warp of one block that
// waits, fences and then triggers covers the whole grid: whatever starts later finds the outputs of all kernels in front of this one complete,
// also if it reads them before its own wait. The other warps of that block must not trigger, because the first trigger of a block counts.
// Without the attribute everything in front has completed, and the next kernel may start at once. What this kernel itself writes is not
// covered: a reader has to wait for that, as always under PDL.
__device__ __forceinline__ void enter(bool pdl) {
    if (!pdl) {
        pdl_trigger();
        pdl_wait();
    } else if (blockIdx.x == 0 && blockIdx.y == 0) {
        if (threadIdx.x < 32) pdl_wait_fence_trigger();
        else pdl_wait();
    } else {
        pdl_wait();
        pdl_trigger();
    }
}
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ============================================================================
// Kernels
// ============================================================================
template <int = 0>  // templates, so that two .cu files of a program can include this header
__global__ void begin_step_kernel(std::uint32_t* epoch, StepStatus* status) {
    enter(false);
    *epoch += 1;
    status->steps += 1;
}

struct RouteArgs {
    const float* logits;
    const float* bias;       // [experts] or nullptr
    const float* bias_vl;    // optional DSV41 vision bias [experts]
    const std::uint8_t* const* resident;
    const std::uint8_t* const* host;
    const std::uint32_t* epoch;
    LayerState* st;
    SlotSeal* seals;
    std::uint8_t* slots;
    Mail* mail;
    Arrival* arrival;
    Trace* trace;
    cudaGraphConditionalHandle cond;
    std::size_t stride, offset2;
    int experts, top_k, layer, first_slot;
    Score score;
    float gate_scale;
    float norm_floor;
    bool norm_additive_eps, bias_in_score_space, use_bias_vl;
    bool normalize, use_cond, early, pdl;
};

template <Score S>
__device__ __forceinline__ float score_of(float v) {
    if constexpr (S == Score::kSigmoid) return 1.0f / (1.0f + expf(-v));
    else if constexpr (S == Score::kSqrtSoftplus) {
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        return sqrtf(fmaxf(sp, 0.0f));
    } else return v;
}

// One block of 2^n >= experts threads, one expert per thread, sorted with a bitonic network. NaN sorts last.
template <int = 0>
__global__ void route_kernel(RouteArgs a) {
    __shared__ std::uint64_t s_key[kMaxExperts];
    __shared__ float s_sum[kMaxExperts / 32];
    __shared__ std::uint32_t s_mask[2][kMaxTopK / 32];
    enter(a.pdl);
    const int t = threadIdx.x, n = blockDim.x, lane = t & 31, warp = t >> 5;
    const float* bias_row = (a.use_bias_vl && a.bias_vl) ? a.bias_vl : a.bias;
    const auto score = [&](int expert) -> float {
        const float l = a.logits[expert];
        if (__isnanf(l)) return a.score == Score::kSoftmaxTopK ? -3.402823466e+38f : 0.0f;
        const float sc = a.score == Score::kSigmoid        ? score_of<Score::kSigmoid>(l)
                       : a.score == Score::kSqrtSoftplus   ? score_of<Score::kSqrtSoftplus>(l)
                                                           : l;
        return (a.score == Score::kSoftmaxTopK || isfinite(sc)) ? sc : 0.0f;
    };
    unsigned long long key = 0;
    if (t < a.experts) {
        const float l = a.logits[t];
        const float sc = score(t);
        float b = bias_row ? bias_row[t] : 0.0f;
        if (!isfinite(b)) b = 0.0f;
        const bool ok = !__isnanf(l) && (a.score == Score::kSoftmaxTopK || isfinite(sc));
        const float base = (a.score == Score::kSigmoid && !a.bias_in_score_space) ? l : sc;
        const float k = ok ? (base + b + 0.0f) : 0.0f;
        const std::uint32_t v = __float_as_uint(k);
        key = static_cast<unsigned long long>(!ok || k != k ? 0u : (v >> 31) ? ~v : v | 0x80000000u) << 32 | static_cast<std::uint32_t>(kMaxExperts - 1 - t);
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
    const int id = ranked ? kMaxExperts - 1 - static_cast<int>(key & 0xFFFFFFFFu) : 0;
    const std::uint32_t epoch = *a.epoch;
    LayerState* st = a.st;

    const std::uint8_t* dev = ranked ? a.resident[id] : nullptr;
    bool miss = ranked && dev == nullptr, fetch = miss;
    int slot = -1;
    if (miss && !a.early && st->early.epoch == epoch) {  // was it prefetched for this step?
        for (int i = 0; i < st->early.count; ++i)
            if (st->early.req[i].expert == id) slot = st->early.req[i].slot;
        fetch = slot < 0;
    }
    const std::uint32_t miss_bits = __ballot_sync(0xFFFFFFFFu, miss), fetch_bits = __ballot_sync(0xFFFFFFFFu, fetch);
    if (lane == 0 && warp < kMaxTopK / 32) {
        s_mask[0][warp] = miss_bits;
        s_mask[1][warp] = fetch_bits;
    }
    __syncthreads();
    int misses = 0, fetches = 0, before = 0;
    for (int w = 0; w < min(kMaxTopK / 32, n >> 5); ++w) {
        if (w < warp) before += __popc(s_mask[1][w]);
        misses += __popc(s_mask[0][w]);
        fetches += __popc(s_mask[1][w]);
    }
    before += __popc(fetch_bits & ((1u << lane) - 1u));

    RequestList* list = a.early ? &st->early : &st->demand;
    if (fetch) {
        slot = a.first_slot + before;
        const Request r = {a.host[id], slot, id};
        list->req[before] = r;
        if (a.mail) a.mail->req[before] = r;
        const SlotSeal none = {0u, 0u, 0u, 0u};
        a.seals[slot] = none;
    }
    if (t == 0) {
        list->count = fetches;
        list->layer = a.layer;
        list->epoch = epoch;
    }
    if (a.early) return;

    float w = ranked ? score(id) : 0.0f;
    if (a.score == Score::kSoftmaxTopK) {
        float top0 = ranked ? w : -3.402823466e+38f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) top0 = fmaxf(top0, __shfl_xor_sync(0xFFFFFFFFu, top0, o));
        if (lane == 0) s_sum[warp] = top0;
        __syncthreads();
        top0 = -3.402823466e+38f;
        for (int i = 0; i < min(kMaxTopK / 32, n >> 5); ++i) top0 = fmaxf(top0, s_sum[i]);
        __syncthreads();
        w = ranked ? expf(w - top0) : 0.0f;
    }
    float sum = w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < min(kMaxTopK / 32, n >> 5); ++i) sum += s_sum[i];
    if (ranked) {
        const std::uint8_t* at = miss ? a.slots + slot * a.stride : dev;
        st->ptr1[t] = at;
        st->ptr2[t] = at + a.offset2;
        st->hit[t] = miss ? -1 : t;
        st->miss[t] = miss ? t : -1;
        st->expert[t] = id;
        st->slot[t] = slot;
        float g_val = a.gate_scale * w;
        if (a.normalize || a.score == Score::kSoftmaxTopK) {
            if (a.norm_additive_eps) {
                g_val = (w / (sum + a.norm_floor)) * a.gate_scale;
            } else if (a.norm_floor > 0.0f) {
                g_val = (w / fmaxf(sum, a.norm_floor)) * (a.gate_scale != 0.0f ? a.gate_scale : 1.0f);
            } else {
                g_val = sum > 0.0f ? (w * (a.gate_scale / sum)) : 0.0f;
            }
        }
        st->gate[t] = g_val;
    }
    if (t == 0) {
        st->epoch = epoch;
        st->misses = misses;
        st->fetched = fetches;
        if (a.arrival && fetches == 0) {  // nothing to wait for
            a.arrival->part1 = epoch;
            a.arrival->part2 = epoch;
        }
        if (a.use_cond) cudaGraphSetConditional(a.cond, misses > 0 ? 1u : 0u);
    }
    __syncthreads();
    if (t == 0 && a.mail) {
        __threadfence_system();
        a.mail->header = static_cast<std::uint64_t>(epoch) << 32 | static_cast<std::uint32_t>(fetches);
    }
    if (t == 0 && a.trace) {
        const Trace none = {0ULL, ~0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        *a.trace = none;
        a.trace->route_end = global_ns();
    }
}

struct PullArgs {
    const RequestList* list;
    SlotSeal* seals;
    std::uint8_t* slots;
    std::size_t stride, offset, bytes;
    Trace* trace;
    bool stamp_begin, stamp_end, pdl;
};

// Copies one part of every requested expert into its slot. Each warp reads consecutive 512-byte pieces, so every PCIe request is as large
// as a load can make it. All blocks work on the same expert, one expert after the other, without a barrier in between.
template <int U>
__global__ void pull_kernel(PullArgs a) {
    __shared__ std::uint32_t s_bytes[kMaxTopK];
    enter(a.pdl);
    const int count = a.list->count;
    if (count == 0) return;
    if (a.trace && a.stamp_begin && threadIdx.x == 0) atomicMin(&a.trace->pull_begin, global_ns());
    for (int i = threadIdx.x; i < count; i += blockDim.x) s_bytes[i] = 0;
    __syncthreads();
    const std::size_t lane = threadIdx.x & 31, warp = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const std::size_t chunk = static_cast<std::size_t>(U) * 512, stride = ((static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5) * chunk;
    for (int m = 0; m < count; ++m) {
        const Request r = a.list->req[m];
        const std::uint8_t* src = r.src + a.offset;
        std::uint8_t* dst = a.slots + r.slot * a.stride + a.offset;
        std::uint32_t done = 0;
        for (std::size_t at = warp * chunk + lane * 16; at < a.bytes; at += stride) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (at + u * 512 < a.bytes) v[u] = load_stream16(src + at + u * 512);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (at + u * 512 < a.bytes) {
                    *reinterpret_cast<uint4*>(dst + at + u * 512) = v[u];
                    done += 16;
                }
            }
        }
        atomicAdd(&s_bytes[m], done);
    }
    __syncthreads();
    __threadfence();
    for (int m = threadIdx.x; m < count; m += blockDim.x) {
        const Request r = a.list->req[m];
        SlotSeal* seal = &a.seals[r.slot];
        if (blockIdx.x == 0) {
            seal->epoch = a.list->epoch;
            seal->layer = a.list->layer;
            seal->expert = r.expert;
        }
        atomicAdd(&seal->bytes, s_bytes[m]);
    }
    __syncthreads();
    if (a.trace && a.stamp_end && threadIdx.x == 0) atomicMax(&a.trace->pull_end, global_ns());
}

// Doorbell path: holds the miss branch back until the host's copies have landed.
template <int = 0>
__global__ void arrival_kernel(const std::uint32_t* word, const std::uint32_t* epoch, StepStatus* status, Health* health, Trace* trace, bool last, unsigned long long limit_ns) {
    pdl_wait_fence_trigger();
    const std::uint32_t want = *epoch;
    const unsigned long long t0 = global_ns();
    while (*const_cast<const volatile std::uint32_t*>(word) != want) {
        if (global_ns() - t0 > limit_ns) {
            atomicAdd(&status->timeouts, 1u);
            health->timeout = want;
            break;
        }
    }
    __threadfence();
    if (trace && last) trace->pull_end = global_ns();
}

struct MidArgs {
    const std::int32_t* ids;
    const float* y;
    std::int8_t* q;
    Q81Meta* meta;
    int n1, k2;
    float limit;
    bool pdl;
};

// h = act(W1 x), quantised for W2. blockIdx.y is the top-k rank.
template <Activation A>
__global__ void activation_kernel(MidArgs a) {
    enter(a.pdl);
    const int slot = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (a.ids && a.ids[slot] < 0) return;
    const bool live = i < (a.k2 >> 2);
    float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        const float4* y = reinterpret_cast<const float4*>(a.y + static_cast<std::size_t>(slot) * a.n1);
        const float4 g = y[i];
        if constexpr (A == Activation::kSwiGLU) {
            const float4 u = y[(a.k2 >> 2) + i];
            const auto glu = [&](float gate, float up) {
                gate = fminf(gate, a.limit);
                return gate / (1.0f + expf(-gate)) * fmaxf(fminf(up, a.limit), -a.limit);
            };
            h = make_float4(glu(g.x, u.x), glu(g.y, u.y), glu(g.z, u.z), glu(g.w, u.w));
        } else {
            const float inv_limit = isfinite(a.limit) && a.limit > 0.0f ? __fdiv_rn(1.0f, a.limit) : 0.0f;
            const auto relu2 = [&](float v) {
                if (v <= 0.0f) return 0.0f;
                const float c = inv_limit > 0.0f ? __fmul_rn(a.limit, tanhf(__fmul_rn(v, inv_limit))) : v;
                const float r = c > 0.0f ? c : 0.0f;
                return __fmul_rn(r, r);
            };
            h = make_float4(relu2(g.x), relu2(g.y), relu2(g.z), relu2(g.w));
        }
    }
    Q81Meta m;
    const std::uint32_t word = act::quantize_lanes<std::int8_t>(h, m);
    if (live) {
        reinterpret_cast<std::uint32_t*>(a.q + static_cast<std::size_t>(slot) * a.k2)[i] = word;
        if ((i & 7) == 0) a.meta[static_cast<std::size_t>(slot) * (a.k2 >> 5) + (i >> 3)] = m;
    }
}

struct CombineArgs {
    const LayerState* st;
    const SlotSeal* seals;   // nullptr: no check
    StepStatus* status;
    const float* y;
    float* out;
    Trace* trace;
    Health* health;
    int n2, top_k;
    std::uint32_t bytes;     // of a staged expert
    bool pdl;
};

template <int = 0>
__global__ void combine_kernel(CombineArgs a) {
    enter(a.pdl);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            if (a.trace) a.trace->combine_begin = global_ns();
            a.status->misses += a.st->misses;
            a.status->fetched += a.st->fetched;
        }
        for (int r = threadIdx.x; a.seals && r < a.top_k; r += blockDim.x) {
            if (a.st->miss[r] < 0) continue;
            const SlotSeal s = a.seals[a.st->slot[r]];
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
    if (i >= (a.n2 >> 2)) return;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int r = 0; r < a.top_k; ++r) {  // always in top-k order
        const float4 v = reinterpret_cast<const float4*>(a.y + static_cast<std::size_t>(r) * a.n2)[i];
        const float g = a.st->gate[r];
        s = make_float4(fmaf(g, v.x, s.x), fmaf(g, v.y, s.y), fmaf(g, v.z, s.z), fmaf(g, v.w, s.w));
    }
    reinterpret_cast<float4*>(a.out)[i] = s;
}

template <int = 0>
__global__ void stamp_kernel(unsigned long long* t) { *t = global_ns(); }

// ============================================================================
// Link: measured, never assumed
// ============================================================================
struct Link {
    double pull_gbs = 0, dma_gbs = 0;
};

// Largest possible gain of overlap over copy-then-compute in one layer. compute_us: the layer with every expert resident; a missing expert has to
// be computed too. copy_us: the transfer of the missing ones.
inline double overlap_bound(double compute_us, double copy_us) { return (compute_us + copy_us) / (compute_us > copy_us ? compute_us : copy_us); }
// The byte hit rate at which both take equally long, so that the bound is 2x. vram_gbs: weight bytes of a layer / compute_us.
inline double balanced_hit_rate(double vram_gbs, double pcie_gbs) { return pcie_gbs < vram_gbs ? 1.0 - pcie_gbs / vram_gbs : 0.0; }

// ============================================================================
// Configuration
// ============================================================================
enum class Order {
    kOverlap,    // hits and misses at the same time
    kCopyFirst,  // fetch everything, then compute all experts in one launch: the baseline
    kResident    // no miss branch at all: only correct if every expert is resident
};
enum class Path {
    kSelfSkip,    // the miss kernels are always launched and return at once if there is nothing to do
    kConditional, // the miss kernels sit in the body of an IF node
    kCondBoth,    // IF / ELSE node: both branches in one body, the all-resident layer in the other
    kDoorbell     // the GPU writes the requests into pinned memory, a host thread answers with DMA copies
};
struct StepConfig {
    Order order = Order::kOverlap;
    Path path = Path::kSelfSkip;
    bool pdl = true;
    bool misses_first = true;    // order of the two branches in the capture
    bool prefetch = false;       // room for prefetch()
    int pull_ctas = 4, pull_warps = 2;  // 4 KB in flight per warp
    unsigned long long arrival_limit_ns = 200000000ULL;
};

// Measures how fast this machine moves `bytes` (at least a few MB) of mapped pinned memory to the GPU, by copy engine and by the pull kernel: the best
// of alternating copies over 150 ms. It takes that long because links were seen to speed up by 10% during the first 100 ms of traffic, and because
// other users of a host can slow single copies down by a third. Waits for the GPU and must run while nothing else uses the link.
// Use the memory that holds the experts: on a host with two CPU sockets, memory that one thread had written gave 25 to 27 GB/s, the same memory
// written by all cores 16 to 19 GB/s.
inline cudaError_t measure_link(const std::uint8_t* pinned, std::size_t bytes, cudaStream_t s, Link* out) {
    bytes &= ~static_cast<std::size_t>(15);
    std::uint8_t* to = nullptr;
    RequestList* list = nullptr;
    SlotSeal* seal = nullptr;
    cudaEvent_t t[2] = {nullptr, nullptr};
    std::vector<RequestList> one(1);
    one[0].count = 1;
    one[0].req[0] = {pinned, 0, 0};
    Link best;
    cudaError_t e = cudaMalloc(&to, bytes);
    if (e == cudaSuccess) e = cudaMalloc(&list, sizeof(RequestList));
    if (e == cudaSuccess) e = cudaMalloc(&seal, sizeof(SlotSeal));
    if (e == cudaSuccess) e = cudaMemset(seal, 0, sizeof(SlotSeal));
    if (e == cudaSuccess) e = cudaMemcpy(list, one.data(), sizeof(RequestList), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
    for (cudaEvent_t& v : t)
        if (e == cudaSuccess) e = cudaEventCreate(&v);
    PullArgs p{};
    p.list = list;
    p.seals = seal;
    p.slots = to;
    p.stride = p.bytes = bytes;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; e == cudaSuccess && (i < 8 || i % 2 != 0 || std::chrono::steady_clock::now() - start < std::chrono::milliseconds(150)); ++i) {
        if ((e = cudaEventRecord(t[0], s)) != cudaSuccess) break;
        if ((e = i & 1 ? launch(pull_kernel<kPullUnroll>, dim3(8), dim3(256), 0, s, false, p) : cudaMemcpyAsync(to, pinned, bytes, cudaMemcpyHostToDevice, s)) != cudaSuccess) break;
        if ((e = cudaEventRecord(t[1], s)) != cudaSuccess || (e = cudaEventSynchronize(t[1])) != cudaSuccess) break;
        float ms = 0.0f;
        if ((e = cudaEventElapsedTime(&ms, t[0], t[1])) != cudaSuccess) break;
        double& gbs = i & 1 ? best.pull_gbs : best.dma_gbs;
        if (ms > 0.0f) gbs = bytes / (ms * 1e6) > gbs ? bytes / (ms * 1e6) : gbs;
    }
    for (cudaEvent_t v : t)
        if (v) cudaEventDestroy(v);
    cudaFree(to);
    cudaFree(list);
    cudaFree(seal);
    if (e == cudaSuccess) *out = best;
    return e;
}

// Everything that depends on the machine, from its measured link.
//   Pull shape: just enough requests in flight for the link. Up to PCIe 4.0 x16 that is 2 us worth of data; more does not move bytes faster,
//   but it blocks the memory path of the SMs that also run hits: with 256 KB in flight on a 6 GB/s link the hits took up to 8 times as long.
//   Above 28 GB/s: at least 16 x 2, the smallest worst case of five shapes on an RTX 5090 (32 GB/s) and an RTX 5070 Ti (53 GB/s). These timings
//   scatter by about 10% near the balance point, so 8 x 2 and 8 x 4 may be as good; 16 x 4 was up to 23% slower.
//   Path: DMA by doorbell once the copy engine saves more than the host costs. misses: how many experts a layer usually misses. The host's share,
//   12 us per layer and 3 us per expert, is fitted to runs on four hosts; it differs from host to host.
inline StepConfig default_step_config(const Link& link, const ExpertShape& shape, double misses = 1.0) {
    StepConfig c;
    int warps = 4;
    while (warps < 64 && warps * 4096.0 < 2.0e3 * link.pull_gbs) warps *= 2;
    c.pull_warps = 2;
    c.pull_ctas = warps / 2;
    if (link.pull_gbs > 28.0 && c.pull_ctas < 16) c.pull_ctas = 16;
    const double kb = static_cast<double>(shape.bytes1 + shape.bytes2) / 1e3;
    if (link.pull_gbs > 0 && link.dma_gbs > 0 && misses * (kb / link.pull_gbs - kb / link.dma_gbs - 3.0) > 12.0) c.path = Path::kDoorbell;
    return c;
}

// ============================================================================
// Host thread of the doorbell path
// ============================================================================
// It answers whatever step a layer's header names. It counts nothing, so nothing can bring it out of step: neither a graph that leaves out layers,
// nor a launch it was not told about, nor a step that ran into its time limit. If the thread was away for so long that a newer step is asking, it leaves
// out what older steps still ask for: their time is over, and those copies would hold up the ones that the running step waits for.
class DoorbellServer {
  public:
    ~DoorbellServer() { stop(); }
    // limit_ns: after this the GPU stops waiting for an answer.
    cudaError_t start(int device, int layers, const Mail* mail, Arrival* arrival, SlotSeal* seals, std::uint8_t* slots, std::size_t stride, const ExpertShape& shape,
                      unsigned long long limit_ns) {
        layers_ = layers;
        mail_ = mail;
        arrival_ = arrival;
        seals_ = seals;
        slots_ = slots;
        stride_ = stride;
        shape_ = shape;
        nap_ = std::chrono::nanoseconds(limit_ns / 8 < 2000000ULL ? limit_ns / 8 : 2000000ULL);
        cudaError_t e = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking);  // a stream of its own
        if (e == cudaSuccess) e = cudaHostAlloc(&words_, kRing * sizeof(std::uint32_t), cudaHostAllocDefault);
        if (e == cudaSuccess) e = cudaHostAlloc(&stamps_, kRing * kMaxTopK * sizeof(SlotSeal), cudaHostAllocDefault);
        if (e == cudaSuccess) worker_ = std::thread([this, device] { serve(device); });
        return e;
    }
    // The thread spins for 20 ms after a request or a call of wake(), then it looks only every 2 ms. OverlappedMoe::launch_step() calls this; after a
    // plain cudaGraphLaunch an answer can come 2 ms late, but it comes.
    void wake() {
        {
            std::lock_guard<std::mutex> hold(lock_);
            called_ = true;
        }
        wake_.notify_one();
    }
    cudaError_t error() const { return static_cast<cudaError_t>(error_.load()); }
    // The graph must not be running.
    void stop() {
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
        std::vector<std::uint32_t> seen(layers_, 0);
        std::uint32_t newest = 0;  // step
        const auto step_of = [](std::uint64_t header) { return static_cast<std::uint32_t>(header >> 32); };
        const auto older = [](std::uint32_t a, std::uint32_t b) { return static_cast<std::int32_t>(a - b) < 0; };  // also when the count wraps around
        Clock::time_point busy = Clock::now();
        while (!halt_.load(std::memory_order_relaxed)) {
            bool any = false;
            for (int l = 0; l < layers_; ++l) {
                const std::uint32_t step = step_of(mail_[l].header);
                if (older(newest, step)) newest = step;
            }
            for (int l = 0; l < layers_; ++l) {
                const std::uint64_t header = mail_[l].header;
                const std::uint32_t step = step_of(header);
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
        const Mail& m = mail_[l];
        const std::uint32_t at = next_++ % kRing;
        words_[at] = step;
        SlotSeal* seal = stamps_ + static_cast<std::size_t>(at) * kMaxTopK;
        for (int part = 0; part < 2; ++part) {
            const std::size_t offset = part ? shape_.offset2 : 0, bytes = part ? shape_.bytes2 : shape_.bytes1;
            for (int i = 0; i < count; ++i) {
                const Request r = m.req[i];
                seal[i] = {step, static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(r.expert), static_cast<std::uint32_t>(shape_.bytes1 + shape_.bytes2)};
                keep(cudaMemcpyAsync(slots_ + r.slot * stride_ + offset, r.src + offset, bytes, cudaMemcpyHostToDevice, copy_));
            }
            if (part) keep(cudaMemcpyAsync(seals_ + m.req[0].slot, seal, count * sizeof(SlotSeal), cudaMemcpyHostToDevice, copy_));  // slots are consecutive
            keep(cudaMemcpyAsync(part ? &arrival_[l].part2 : &arrival_[l].part1, words_ + at, sizeof(std::uint32_t), cudaMemcpyHostToDevice, copy_));
        }
    }
    int layers_ = 0;
    const Mail* mail_ = nullptr;
    Arrival* arrival_ = nullptr;
    SlotSeal* seals_ = nullptr;
    std::uint8_t* slots_ = nullptr;
    std::size_t stride_ = 0;
    ExpertShape shape_;
    cudaStream_t copy_ = nullptr;
    std::uint32_t* words_ = nullptr;
    SlotSeal* stamps_ = nullptr;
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
struct LayerBuffers {
    float* y1;           // [top_k][n1]
    std::int8_t* hq;     // [top_k][k2]
    Q81Meta* hm;         // [top_k][k2 / 32]
    float* y2;           // [top_k][n2]
};

class OverlappedMoe {
  public:
    OverlappedMoe() = default;
    OverlappedMoe(const OverlappedMoe&) = delete;
    OverlappedMoe& operator=(const OverlappedMoe&) = delete;
    ~OverlappedMoe() {
        server_.stop();
        for (void* p : owned_) cudaFree(p);
        if (mail_) cudaFreeHost(mail_);
        if (health_) cudaFreeHost(health_);
        if (body_stream_) cudaStreamDestroy(body_stream_);
    }

    // Slots: top_k for what a layer requests itself, twice as many again with prefetch.
    cudaError_t init(const ExpertShape& s, int layers, const StepConfig& c, Trace* trace = nullptr) {
        if (s.top_k < 1 || s.top_k > kMaxTopK || s.top_k > s.experts || s.experts > kMaxExperts || layers < 1 || s.k2 % 32 != 0 || s.n2 % 4 != 0 || s.offset2 % 16 != 0 || s.bytes1 % 16 != 0 || s.bytes2 % 16 != 0 || s.offset2 < s.bytes1 ||
            s.n1 != (s.act == Activation::kSwiGLU ? 2 * s.k2 : s.k2) || (c.prefetch && c.path != Path::kSelfSkip)) {
            return cudaErrorInvalidValue;
        }
        if (c.path == Path::kConditional || c.path == Path::kCondBoth) {  // IF came with CUDA 12.4, ELSE with 12.8
            int driver = 0;
            const cudaError_t e = cudaDriverGetVersion(&driver);
            if (e != cudaSuccess) return e;
            if (driver < (c.path == Path::kCondBoth ? 12080 : 12040)) return cudaErrorNotSupported;
        }
        shape_ = s;
        cfg_ = c;
        layers_ = layers;
        trace_ = trace;
        slots_count_ = s.top_k * (c.prefetch ? 3 : 1);
        sort_ = 32;
        while (sort_ < s.experts) sort_ *= 2;
        const std::size_t k = s.top_k, l = layers;
        cudaError_t e = cudaSuccess;
        const auto alloc = [&](auto*& p, std::size_t n, bool zero) {
            void* v = nullptr;
            if (e == cudaSuccess) e = cudaMalloc(&v, n * sizeof(*p));
            if (e == cudaSuccess) owned_.push_back(v);
            if (e == cudaSuccess && zero) e = cudaMemset(v, 0, n * sizeof(*p));
            p = static_cast<std::remove_reference_t<decltype(p)>>(v);
        };
        alloc(state_, l, true);
        alloc(seals_, slots_count_, true);
        alloc(slots_, slots_count_ * s.blob(), false);
        alloc(epoch_, 1, true);
        alloc(status_, 1, true);
        alloc(arrival_, l, true);
        alloc(resident_, l * s.experts, true);
        alloc(host_, l * s.experts, true);
        alloc(y1_, l * k * s.n1, false);
        alloc(hq_, l * k * s.k2, false);
        alloc(hm_, l * k * (s.k2 / 32), false);
        alloc(y2_, l * k * s.n2, false);
        if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);  // the zeros are there before a graph on another stream reads them
        if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&body_stream_, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaHostAlloc(&health_, sizeof(Health), cudaHostAllocMapped);
        if (e == cudaSuccess) clear_health();
        if (e == cudaSuccess && c.path == Path::kDoorbell) {
            e = cudaHostAlloc(&mail_, l * sizeof(Mail), cudaHostAllocMapped);
            if (e == cudaSuccess) {
                for (int i = 0; i < layers; ++i) mail_[i].header = 0;
                int device = 0;
                e = cudaGetDevice(&device);
                if (e == cudaSuccess) e = server_.start(device, layers, mail_, arrival_, seals_, slots_, s.blob(), s, c.arrival_limit_ns);
            }
        }
        return e;
    }

    // [layers][experts]: address of the blob in VRAM, or nullptr, and in mapped pinned memory. s: the stream that launches the graph. The copy is
    // ordered on it, so it hits neither a running step nor comes too late for the next one. The arrays must be ordinary (pageable) memory; they
    // may be reused after the call.
    cudaError_t set_tables(cudaStream_t s, const std::uint8_t* const* resident, const std::uint8_t* const* host) {
        const std::size_t bytes = static_cast<std::size_t>(layers_) * shape_.experts * sizeof(void*);
        const cudaError_t e = cudaMemcpyAsync(const_cast<std::uint8_t**>(resident_), resident, bytes, cudaMemcpyHostToDevice, s);
        return e != cudaSuccess ? e : cudaMemcpyAsync(const_cast<std::uint8_t**>(host_), host, bytes, cudaMemcpyHostToDevice, s);
    }

    // Runs the captured graph once. If an earlier step is known to be wrong, it launches nothing and returns health().
    cudaError_t launch_step(cudaGraphExec_t exec, cudaStream_t s) {
        const cudaError_t e = health();
        if (e != cudaSuccess) return e;
        if (mail_) server_.wake();
        return cudaGraphLaunch(exec, s);
    }
    // cudaSuccess as long as no finished step is known to be wrong. cudaErrorTimeout: the host thread did not deliver within arrival_limit_ns.
    // cudaErrorIllegalState: a slot held other bytes than the router had asked for. Or an error of the host thread's own CUDA calls. Reads only host
    // memory. This and clear_health() need init().
    cudaError_t health() const {
        const cudaError_t e = server_.error();
        if (e != cudaSuccess) return e;
        return health_->timeout ? cudaErrorTimeout : health_->stale ? cudaErrorIllegalState : cudaSuccess;
    }
    // For callers that repeat the step. No step may be running. An error of the host thread stays.
    void clear_health() { health_->stale = health_->timeout = 0; }

    // Device memory [layers][experts], read by every step; nullptr (default): no bias. Call it before the capture.
    void set_bias(const float* bias) { bias_ = bias; }
    // Optional DSV41 vision bias [layers][experts] and toggle for vision turns.
    void set_bias_vl(const float* bias_vl, bool use_bias_vl = false) {
        bias_vl_ = bias_vl;
        use_bias_vl_ = use_bias_vl;
    }

    // First call of a capture.
    cudaError_t begin(cudaStream_t s) {
        lane_tail_ = nullptr;  // nodes of an earlier capture belong to another graph
        early0_.assign(layers_, nullptr);
        early1_ = early2_ = early0_;
        return launch(begin_step_kernel<>, dim3(1), dim3(1), 0, s, false, epoch_, status_);
    }

    // Optional: fetch the misses of layer l that the logits of an earlier point predict. Capture it after layer(l - 2) and before
    // layer(l - 1), or right after begin() for layers 0 and 1. A wrong guess costs its transfer, never the result: layer(l) fetches what is
    // still missing. early_logits must be complete at this point of the stream.
    cudaError_t prefetch(cudaStream_t s, int l, const float* early_logits) {
        if (!cfg_.prefetch) return cudaErrorInvalidValue;
        std::vector<cudaGraphNode_t> fork, lane;
        cudaError_t e = tails(s, &fork);
        if (e != cudaSuccess) return e;
        RouteArgs r = route_args(l, early_logits);
        r.early = true;
        r.pdl = false;
        r.first_slot = shape_.top_k * (1 + (l & 1));
        if ((e = launch(route_kernel<>, dim3(1), dim3(sort_), 0, s, false, r)) != cudaSuccess) return e;
        if ((e = tails(s, &lane)) != cudaSuccess || (e = tail(s, &early0_[l])) != cudaSuccess) return e;
        if (lane_tail_) lane.push_back(lane_tail_);  // one transfer at a time on this lane
        if ((e = set_tails(s, lane)) != cudaSuccess) return e;
        LayerState* st = state_ + l;
        if ((e = pull(s, &st->early, l, 0, false)) != cudaSuccess || (e = tail(s, &early1_[l])) != cudaSuccess) return e;
        if ((e = pull(s, &st->early, l, 1, false)) != cudaSuccess || (e = tail(s, &early2_[l])) != cudaSuccess) return e;
        lane_tail_ = early2_[l];
        return set_tails(s, fork);
    }

    // One mixture-of-experts layer: out[n2] = sum of gate * W2 act(W1 x).
    template <class Gemv1, class Gemv2>
    cudaError_t layer(cudaStream_t s, int l, const float* logits, const ActQ81& x, float* out, const Gemv1& gemv1, const Gemv2& gemv2) {
        RouteArgs r = route_args(l, logits);
        r.mail = cfg_.path == Path::kDoorbell ? mail_ + l : nullptr;
        r.arrival = cfg_.path == Path::kDoorbell ? arrival_ + l : nullptr;
        cudaError_t e = cudaSuccess;
        const bool both = cfg_.path == Path::kCondBoth && cfg_.order == Order::kOverlap;
        const bool cond = both || (cfg_.path == Path::kConditional && cfg_.order == Order::kOverlap);
        if (cond) {
            cudaStreamCaptureStatus status;
            cudaGraph_t g = nullptr;
            if ((e = cudaStreamGetCaptureInfo(s, &status, nullptr, &g)) != cudaSuccess) return e;
            if (status != cudaStreamCaptureStatusActive) return cudaErrorInvalidValue;
            if ((e = cudaGraphConditionalHandleCreate(&r.cond, g, 0, cudaGraphCondAssignDefault)) != cudaSuccess) return e;
            r.use_cond = true;
        }
        const bool guessed = cfg_.prefetch && early0_[l] != nullptr;
        if (guessed) {  // the route reads the list of the early one
            std::vector<cudaGraphNode_t> deps;
            if ((e = tails(s, &deps)) != cudaSuccess) return e;
            deps.push_back(early0_[l]);
            if ((e = set_tails(s, deps)) != cudaSuccess) return e;
        }
        r.pdl = cfg_.pdl && !guessed;
        if ((e = launch(route_kernel<>, dim3(1), dim3(sort_), 0, s, r.pdl, r)) != cudaSuccess) return e;

        if (cfg_.order != Order::kOverlap) {
            if (cfg_.order == Order::kCopyFirst && ((e = fetch_part(s, l, 0)) != cudaSuccess || (e = fetch_part(s, l, 1)) != cudaSuccess)) return e;
            if ((e = expert(s, l, nullptr, x, gemv1, gemv2, cfg_.pdl)) != cudaSuccess) return e;
            return combine(s, l, out, cfg_.pdl, cfg_.order == Order::kCopyFirst);
        }

        if (both) {
            cudaGraph_t* body = nullptr;
            if ((e = add_if(s, r.cond, 2, &body)) != cudaSuccess) return e;
            if ((e = in_body(body[0], [&](cudaStream_t t) { return fork(t, l, x, gemv1, gemv2, false, r.cond); })) != cudaSuccess) return e;
            if ((e = in_body(body[1], [&](cudaStream_t t) { return expert(t, l, nullptr, x, gemv1, gemv2, false); })) != cudaSuccess) return e;
        } else if ((e = fork(s, l, x, gemv1, gemv2, cond, r.cond)) != cudaSuccess) {
            return e;
        }
        return combine(s, l, out, false, true);
    }

    // Both branches side by side; leaves the stream waiting for both. Only one of them may start under PDL. If both do, the wait of the second
    // one also waits for the first kernel of the other (measured), and the hits sit there until a transfer is done. It has to be the misses:
    // with PDL on the hits, the transfer starts late.
    template <class Gemv1, class Gemv2>
    cudaError_t fork(cudaStream_t s, int l, const ActQ81& x, const Gemv1& gemv1, const Gemv2& gemv2, bool cond, cudaGraphConditionalHandle handle) {
        std::vector<cudaGraphNode_t> root, hit_end, miss_end;
        LayerState* st = state_ + l;
        cudaError_t e = tails(s, &root);
        if (e != cudaSuccess) return e;
        const bool fresh = root.empty();  // first nodes of a body: nothing to be linked to
        for (int branch = 0; branch < 2; ++branch) {
            if ((e = set_tails(s, root)) != cudaSuccess) return e;
            if ((branch == 0) == cfg_.misses_first) {
                e = cond ? conditional_misses(s, l, handle, x, gemv1, gemv2) : misses(s, l, x, gemv1, gemv2, !fresh);
                if (e == cudaSuccess && trace_) e = launch(stamp_kernel<>, dim3(1), dim3(1), 0, s, false, &trace_[l].miss_end);
                if (e == cudaSuccess) e = tails(s, &miss_end);
            } else {
                e = expert(s, l, st->hit, x, gemv1, gemv2, false);
                if (e == cudaSuccess && trace_) e = launch(stamp_kernel<>, dim3(1), dim3(1), 0, s, false, &trace_[l].hits_end);
                if (e == cudaSuccess) e = tails(s, &hit_end);
            }
            if (e != cudaSuccess) return e;
        }
        hit_end.insert(hit_end.end(), miss_end.begin(), miss_end.end());
        return set_tails(s, hit_end);
    }

    DoorbellServer& server() { return server_; }
    const StepStatus* status() const { return status_; }
    std::uint32_t* epoch() const { return epoch_; }
    LayerState* state(int l) const { return state_ + l; }
    std::uint8_t* slots() const { return slots_; }
    SlotSeal* seals() const { return seals_; }
    std::size_t slot_bytes() const { return slots_count_ * shape_.blob(); }
    LayerBuffers buffers(int l) const {
        const std::size_t k = static_cast<std::size_t>(shape_.top_k) * l;
        return {y1_ + k * shape_.n1, hq_ + k * shape_.k2, hm_ + k * (shape_.k2 / 32), y2_ + k * shape_.n2};
    }

    // The three pieces of a layer, for callers that schedule them themselves (ids = nullptr: all top_k ranks).
    RouteArgs route_args(int l, const float* logits) const {
        RouteArgs r{};
        r.logits = logits;
        r.resident = resident_ + static_cast<std::size_t>(l) * shape_.experts;
        r.host = host_ + static_cast<std::size_t>(l) * shape_.experts;
        r.epoch = epoch_;
        r.st = state_ + l;
        r.seals = seals_;
        r.slots = slots_;
        r.trace = trace_ ? trace_ + l : nullptr;
        r.stride = shape_.blob();
        r.offset2 = shape_.offset2;
        r.experts = shape_.experts;
        r.top_k = shape_.top_k;
        r.layer = l;
        r.bias = bias_ ? bias_ + static_cast<std::size_t>(l) * shape_.experts : nullptr;
        r.bias_vl = bias_vl_ ? bias_vl_ + static_cast<std::size_t>(l) * shape_.experts : nullptr;
        r.use_bias_vl = use_bias_vl_;
        r.score = shape_.score;
        r.normalize = shape_.normalize;
        r.gate_scale = shape_.gate_scale;
        r.norm_floor = shape_.norm_floor;
        r.norm_additive_eps = shape_.norm_additive_eps;
        r.bias_in_score_space = shape_.bias_in_score_space;
        r.pdl = cfg_.pdl;
        return r;
    }
    int route_threads() const { return sort_; }
    template <class Gemv1, class Gemv2>
    cudaError_t expert(cudaStream_t s, int l, const std::int32_t* ids, const ActQ81& x, const Gemv1& gemv1, const Gemv2& gemv2, bool pdl) const {
        cudaError_t e = stage1(s, l, ids, x, gemv1, pdl);
        return e != cudaSuccess ? e : stage2(s, l, ids, gemv2, cfg_.pdl);
    }
    CombineArgs combine_args(int l, float* out, bool pdl, bool check) const {
        return {state_ + l, check ? seals_ : nullptr, status_, buffers(l).y2, out, trace_ ? trace_ + l : nullptr, health_, shape_.n2, shape_.top_k,
                static_cast<std::uint32_t>(shape_.bytes1 + shape_.bytes2), pdl};
    }
    int combine_blocks() const { return (shape_.n2 / 4 + 127) / 128; }
    cudaError_t combine(cudaStream_t s, int l, float* out, bool pdl, bool check) const {
        return launch(combine_kernel<>, dim3(combine_blocks()), dim3(128), 0, s, pdl, combine_args(l, out, pdl, check));
    }

  private:
    // Where the next node of a capture attaches.
    static cudaError_t tails(cudaStream_t s, std::vector<cudaGraphNode_t>* out) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* deps = nullptr;
        std::size_t n = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        const cudaError_t e = cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &deps, nullptr, &n);
#else
        const cudaError_t e = cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &deps, &n);
#endif
        if (e != cudaSuccess) return e;
        if (status != cudaStreamCaptureStatusActive) return cudaErrorInvalidValue;  // layer() works in a capture only
        out->assign(deps, deps + n);
        return cudaSuccess;
    }
    static cudaError_t tail(cudaStream_t s, cudaGraphNode_t* out) {
        std::vector<cudaGraphNode_t> t;
        const cudaError_t e = tails(s, &t);
        if (e != cudaSuccess) return e;
        if (t.size() != 1) return cudaErrorInvalidValue;
        *out = t[0];
        return cudaSuccess;
    }
    static cudaError_t set_tails(cudaStream_t s, std::vector<cudaGraphNode_t> nodes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        return cudaStreamUpdateCaptureDependencies(s, nodes.data(), nullptr, nodes.size(), cudaStreamSetCaptureDependencies);
#else
        return cudaStreamUpdateCaptureDependencies(s, nodes.data(), nodes.size(), cudaStreamSetCaptureDependencies);
#endif
    }

    cudaError_t pull(cudaStream_t s, const RequestList* list, int l, int part, bool pdl) const {
        PullArgs a{};
        a.list = list;
        a.seals = seals_;
        a.slots = slots_;
        a.stride = shape_.blob();
        a.offset = part ? shape_.offset2 : 0;
        a.bytes = part ? shape_.bytes2 : shape_.bytes1;
        a.trace = trace_ ? trace_ + l : nullptr;
        a.stamp_begin = part == 0;
        a.stamp_end = part == 1;
        a.pdl = pdl;
        return launch(pull_kernel<kPullUnroll>, dim3(cfg_.pull_ctas), dim3(32 * cfg_.pull_warps), 0, s, pdl, a);
    }
    cudaError_t fetch_part(cudaStream_t s, int l, int part, bool pdl = true) const {
        if (cfg_.path == Path::kDoorbell) {
            return launch(arrival_kernel<>, dim3(1), dim3(1), 0, s, cfg_.pdl && pdl, part ? &arrival_[l].part2 : &arrival_[l].part1, &state_[l].epoch, status_, health_,
                          trace_ ? trace_ + l : nullptr, part == 1, cfg_.arrival_limit_ns);
        }
        return pull(s, &state_[l].demand, l, part, cfg_.pdl && pdl);
    }
    template <class Gemv1>
    cudaError_t stage1(cudaStream_t s, int l, const std::int32_t* ids, const ActQ81& x, const Gemv1& gemv1, bool pdl) const {
        const LayerBuffers b = buffers(l);
        GroupedGemv<ActQ81> g{};
        g.experts = {state_[l].ptr1, ids, shape_.top_k};
        g.x = x;
        g.y = b.y1;
        g.M = 1;
        g.N = shape_.n1;
        g.K = shape_.k1;
        g.shared_x = true;
        cudaError_t e = gemv1(g, s, pdl);
        if (e != cudaSuccess) return e;
        const MidArgs m = {ids, b.y1, b.hq, b.hm, shape_.n1, shape_.k2, shape_.act_limit, cfg_.pdl};
        return launch(shape_.act == Activation::kSwiGLU ? activation_kernel<Activation::kSwiGLU> : activation_kernel<Activation::kReLU2>,
                      dim3((shape_.k2 / 4 + 127) / 128, shape_.top_k), dim3(128), 0, s, cfg_.pdl, m);
    }
    template <class Gemv2>
    cudaError_t stage2(cudaStream_t s, int l, const std::int32_t* ids, const Gemv2& gemv2, bool pdl) const {
        const LayerBuffers b = buffers(l);
        GroupedGemv<ActQ81> g{};
        g.experts = {state_[l].ptr2, ids, shape_.top_k};
        g.x = {b.hq, b.hm};
        g.y = b.y2;
        g.M = 1;
        g.N = shape_.n2;
        g.K = shape_.k2;
        return gemv2(g, s, pdl);
    }
    // Part 1 arrives -> W1 and activation run while part 2 travels -> W2. With prefetch each part also waits for the early transfer.
    template <class Gemv1, class Gemv2>
    cudaError_t misses(cudaStream_t s, int l, const ActQ81& x, const Gemv1& gemv1, const Gemv2& gemv2, bool pdl) {
        std::vector<cudaGraphNode_t> first, second, computed;
        const std::int32_t* ids = state_[l].miss;
        cudaError_t e = fetch_part(s, l, 0, pdl);
        if (e != cudaSuccess || (e = tails(s, &first)) != cudaSuccess) return e;
        if ((e = fetch_part(s, l, 1)) != cudaSuccess || (e = tails(s, &second)) != cudaSuccess) return e;
        const bool guessed = cfg_.prefetch && early1_[l] != nullptr;
        if (guessed) first.push_back(early1_[l]);
        if ((e = set_tails(s, first)) != cudaSuccess) return e;
        if ((e = stage1(s, l, ids, x, gemv1, false)) != cudaSuccess) return e;  // no PDL: the second transfer already starts that way
        if ((e = tails(s, &computed)) != cudaSuccess) return e;
        computed.insert(computed.end(), second.begin(), second.end());
        if (guessed) computed.push_back(early2_[l]);
        if ((e = set_tails(s, computed)) != cudaSuccess) return e;
        return stage2(s, l, ids, gemv2, false);
    }
    template <class Gemv1, class Gemv2>
    cudaError_t conditional_misses(cudaStream_t s, int l, cudaGraphConditionalHandle handle, const ActQ81& x, const Gemv1& gemv1, const Gemv2& gemv2) {
        cudaGraph_t* body = nullptr;
        const cudaError_t e = add_if(s, handle, 1, &body);
        return e != cudaSuccess ? e : in_body(body[0], [&](cudaStream_t t) { return misses(t, l, x, gemv1, gemv2, false); });
    }
    // Adds an IF node (size 2: with ELSE) behind the last nodes of the capture; the stream goes on behind it.
    static cudaError_t add_if(cudaStream_t s, cudaGraphConditionalHandle handle, unsigned size, cudaGraph_t** body) {
        std::vector<cudaGraphNode_t> deps;
        cudaError_t e = tails(s, &deps);
        if (e != cudaSuccess) return e;
        cudaStreamCaptureStatus status;
        cudaGraph_t g = nullptr;
        if ((e = cudaStreamGetCaptureInfo(s, &status, nullptr, &g)) != cudaSuccess) return e;
        cudaGraphNodeParams p = {};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = handle;
        p.conditional.type = cudaGraphCondTypeIf;
        p.conditional.size = size;
        cudaGraphNode_t node;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        if ((e = cudaGraphAddNode(&node, g, deps.data(), nullptr, deps.size(), &p)) != cudaSuccess) return e;
#else
        if ((e = cudaGraphAddNode(&node, g, deps.data(), deps.size(), &p)) != cudaSuccess) return e;
#endif
        *body = p.conditional.phGraph_out;
        return set_tails(s, {node});
    }
    template <class Fill>
    cudaError_t in_body(cudaGraph_t body, const Fill& fill) {
        cudaError_t e = cudaStreamBeginCaptureToGraph(body_stream_, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        e = fill(body_stream_);
        const cudaError_t end = cudaStreamEndCapture(body_stream_, nullptr);
        return e != cudaSuccess ? e : end;
    }
    ExpertShape shape_;
    StepConfig cfg_;
    int layers_ = 0, slots_count_ = 0, sort_ = 0;
    LayerState* state_ = nullptr;
    SlotSeal* seals_ = nullptr;
    std::uint8_t* slots_ = nullptr;
    std::uint32_t* epoch_ = nullptr;
    StepStatus* status_ = nullptr;
    Arrival* arrival_ = nullptr;
    Mail* mail_ = nullptr;
    Health* health_ = nullptr;
    Trace* trace_ = nullptr;
    const float* bias_ = nullptr;
    const float* bias_vl_ = nullptr;
    bool use_bias_vl_ = false;
    const std::uint8_t** resident_ = nullptr;
    const std::uint8_t** host_ = nullptr;
    float *y1_ = nullptr, *y2_ = nullptr;
    std::int8_t* hq_ = nullptr;
    Q81Meta* hm_ = nullptr;
    cudaStream_t body_stream_ = nullptr;
    cudaGraphNode_t lane_tail_ = nullptr;
    std::vector<cudaGraphNode_t> early0_, early1_, early2_;  // per layer: early route, W1 there, W2 there
    std::vector<void*> owned_;
    DoorbellServer server_;
};

}  // namespace strata::cuda::sm120::moe
