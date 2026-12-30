#pragma once
// step_loop_sm120.cuh — from the logits of a step to the input of the next step, on the GPU, for Blackwell (sm_120 / sm_120a), M = 1..8 rows.
//
//   launch_tail()    logits [M][V] -> choice of the next token, check of the draft tokens, advance of position and cache slots, tokens to the host's
//                    ring, embedding of the next token. 1 kernel for greedy and for plain temperature sampling, 2 with top-k (alone or with top-p and min-p) or min-p, 3 for
//                    top-p without top-k, for larger k and for the ratio rule without top-k (and a 4th that ends at once unless thousands of tokens lie at a cut).
//   launch_embed()   the embeddings of all M input tokens of the coming step, for steps with drafts: launch it behind the drafter.
//
// Usage
//   Loop l{};  l.logits = y;  l.M = M;  l.V = 262144;  l.params = params;  l.state = state;  l.work = work;      (device memory, see the structs)
//   l.last_pos = last_pos;                                 // only for the repetition penalty: int32 [V], -1 = token not seen yet
//   l.embed = {EmbedFormat::BF16, table, x0, K, streams};  // optional
//   l.ring = device_address_of_pinned_ring;  l.ring_mask = entries - 1;                                                     // optional
//   launch_tail(l, pipeline_for(make_params(options), V), default_config(card, V, M), stream, /*pdl*/ true);
// Everything that changes from step to step or from request to request is in device memory: one captured graph runs all steps.
//
// THE STATE is written by the last block of the last kernel of a step, after everything has read it. `advance` = input rows of the last step that
// stay valid (1 + accepted drafts). After a stop token or at the length limit `done` is set. Steps that were queued already then run at the same
// position again: they only overwrite cache rows from `slot` on, advance is 0, nothing goes to the ring. The caches need 2 * M spare rows.
//
// SAMPLING, in this order: repetition penalty, temperature, top-k, top-p, min-p. Tokens are ranked by logit, equal ones by lower id. top-p keeps a
// token if the tokens in front of it hold less than P of what top-k left; the first token always stays. min-p keeps p >= min_p * p_max.
//   Weights are integers, floor(2^39 * exp(-(max - logit) / T)), so sums do not depend on the order of the additions or on the card. A token more than
//   27 * T below the largest logit has weight 0 and does not count: use -inf (or a very low number) for tokens that are not allowed. If fewer than k
//   tokens count, top-k keeps all of them; if none does, the result is token 0. T below 1e-4 counts as 1e-4 (rounding would favour low ids).
//   The draw is a race: the token with the largest logit / T + Gumbel(seed, position, token) wins. This is an exact sample of the softmax, needs no
//   sorting and no running sums of all tokens, and the noise depends on nothing else: the same seed gives the same text for every M and every grid.
//
// DRAFTS. Row m predicts the token behind input row m; the draft for it is input token m + 1.
//   Accept::kSame   accept a draft if it equals the token that the row draws. Exact, the text does not depend on the drafts at all. Greedy uses it too.
//                   A drafter that draws with the same noise (launch_tail with `picks` on its own logits) agrees nearly as often as kRatio.
//   Accept::kRatio  the standard rule: accept draft d with probability min(1, p(d) / q(d)), else draw from max(p - q, 0). It needs the distribution q
//                   that the draft was really drawn from, as a list of ids and probabilities. The draft must come from other random numbers.
//
// PDL: every kernel waits before it reads anything; its first warp fences and triggers right after that wait.
// Logits must not be NaN or +inf. Tested on Linux only, not on Windows.

#include "sm120_common.cuh"

#include <cmath>
#include <type_traits>

namespace strata::cuda::sm120_v3::loop {

using u64 = unsigned long long;
constexpr int kMaxRows = 8, kPast = 4, kSlots = 4, kStops = 8;
constexpr int kBins = 1024, kListCap = 2048, kWideCap = 65536, kMaxCtas = 512, kMaxPerCta = 4096, kMaxDraftWidth = 256;

// ============================================================================
// Device memory shared with other kernels
// ============================================================================
struct alignas(16) StepState {
    std::int32_t pos;        // +0   position of input row 0 of the coming step (Rope::pos)
    std::int32_t advance;    // +4   input rows of the last step that stay valid: 1 + accepted drafts; 0 for every step after the end
    std::int32_t done;       // +8   0 running, 1 stop token, 2 length, 3 stopped by a fault: the step can be repeated (see Loop::fault)
    std::int32_t emitted;    // +12  tokens produced so far
    std::int32_t slot[kSlots];                // +16  cache row of input row 0, one counter per kind of cache
    std::int32_t window[kPast + kMaxRows];    // +32  [0..3] the tokens at pos - 4 .. pos - 1 (-1: before the start), [4 + m] input token of row m (-1: no draft)
};
static_assert(sizeof(StepState) == 80, "other kernels use the offsets");

enum class Accept : std::int32_t { kSame, kRatio };

struct SampleParams {  // fill it with make_params()
    u64 seed;
    u64 top_p;            // 2^64 * P; p_on = 0: off
    float inv_t;          // 0: greedy
    float max_drop;       // min-p: ln(1 / min_p); m_on = 0: off
    std::int32_t top_k, k_on, p_on, m_on;
    float penalty;        // 1: off
    std::int32_t penalty_window;  // number of last tokens that count, 0: all
    Accept accept;
    std::int32_t max_tokens;      // end after this many produced tokens
    std::int32_t max_pos;         // end when pos exceeds this; caches need max_pos + 2 * M rows
    std::int32_t stops, stop[kStops];
    std::int32_t slot_wrap[kSlots];  // 0: the slot counts on; W: it goes back to 0 at W (a ring; W >= M)
};

struct Options {
    float temperature = 0.0f;  // 0: greedy
    int top_k = 0;             // 0: off
    float top_p = 1.0f, min_p = 0.0f, penalty = 1.0f;
    int penalty_window = 0;
    u64 seed = 0;
    Accept accept = Accept::kSame;
    int max_tokens = 1 << 30, max_pos = 1 << 30;
};
inline SampleParams make_params(const Options& o) {
    SampleParams p{};
    p.seed = o.seed;
    p.inv_t = o.temperature > 0.0f ? 1.0f / (o.temperature > 1e-4f ? o.temperature : 1e-4f) : 0.0f;
    p.k_on = o.top_k > 0;
    p.top_k = o.top_k;
    p.p_on = o.top_p < 1.0f;
    p.top_p = o.top_p > 0.0f && o.top_p < 1.0f ? static_cast<u64>(std::ldexp(static_cast<double>(o.top_p), 64)) : 0ull;
    p.max_drop = o.min_p > 0.0f ? static_cast<float>(-std::log(static_cast<double>(o.min_p))) : 0.0f;
    p.m_on = o.min_p > 0.0f && p.max_drop < 27.0f;  // tokens that far down have weight 0 anyway
    p.penalty = o.penalty;
    p.penalty_window = o.penalty_window;
    p.accept = o.accept;
    p.max_tokens = o.max_tokens;
    p.max_pos = o.max_pos;
    return p;
}
// kPlain: greedy, temperature (1 kernel). kTop: also top-k up to kMaxQuickK, alone or with top-p and min-p, and min-p alone (2 kernels). kFull: everything (3).
// Each one also does what the ones before it do, with the same result. A captured graph can take new parameters as long as pipeline_for() does not go up.
enum class Pipeline : unsigned char { kPlain, kTop, kFull };
constexpr int kMaxQuickK = 256;
inline Pipeline pipeline_for(const SampleParams& p, int V) {
    if (p.inv_t == 0.0f) return Pipeline::kPlain;
    if (p.k_on && p.top_k <= kMaxQuickK && p.top_k <= V / 1024) return Pipeline::kTop;
    if (p.k_on || p.p_on || p.accept == Accept::kRatio) return Pipeline::kFull;
    return p.m_on ? Pipeline::kTop : Pipeline::kPlain;
}

// One 8-byte entry per token, written with a single store: no order between entries is needed. The host waits until entry n & mask has number n + 1.
// ZERO THE RING FOR EVERY TEXT, before its first step is launched: the numbers start again at 1, and entries of the text before would look new.
// ring_read(): false = token n is not there yet. true = *token and *done are set. If the host was so slow that token n has been overwritten, it returns
// true with *token = -1 and *done = kRingOverrun: read the lost tokens from Loop::tokens (StepState::emitted tells how many there are).
constexpr int kRingOverrun = 4;  // (not a value of StepState::done)
struct RingEntry { std::uint32_t token, number; };  // token: bits 0-23 id, bits 24-25 StepState::done behind this token
inline bool ring_read(const volatile u64* ring, unsigned mask, unsigned n, int* token, int* done) {
    const u64 v = ring[n & mask];
    const std::int32_t ahead = static_cast<std::int32_t>(static_cast<std::uint32_t>(v >> 32) - (n + 1u));
    if (v == 0ull || ahead < 0) return false;
    if (ahead > 0) {
        *token = -1;
        *done = kRingOverrun;
        return true;
    }
    *token = static_cast<int>(v & 0xFFFFFFu);
    *done = static_cast<int>((v >> 24) & 3u);
    return true;
}

struct Best { float v; std::int32_t id; };
struct Entry { std::uint32_t key; std::int32_t id; };
struct RowPlan { u64 mass_s, mass_k, total, left, at; std::int32_t s, e, k, x, count_s, count_k, wide; float top, floor; };
struct Search { u64 high, mass, count, limit, at; int bits, goal, from, to; };  // see search_kernel
struct alignas(64) Gate { std::uint32_t count, round; };
struct alignas(16) Part { u64 mass, count; };
struct alignas(8) RowResult { std::int32_t accept, token; };
struct Work {  // scratch, one per sequence; zero it once
    float top[kMaxRows][kMaxCtas];
    float group[kMaxRows][8 * kMaxCtas];
    Best best[kMaxRows][kMaxCtas];
    u64 mass[kMaxRows][kBins];
    std::uint32_t count[kMaxRows][kBins];
    RowPlan plan[kMaxRows];
    alignas(16) RowResult result[kMaxRows];
    std::uint32_t arrived[kMaxRows], rows_done, listed[kMaxRows], steps;  // steps: all steps run, also those after the end
    Gate gate[kMaxRows];
    alignas(16) Entry list[kMaxRows][kWideCap];  // search_kernel keeps its sums behind the first kListCap entries, which only kTop uses otherwise
};

enum class EmbedFormat : unsigned char { BF16, Q8_0 };
struct Embed {
    EmbedFormat format;
    const std::uint8_t* table;  // V rows of K values; nullptr: no embedding
    float* x;                   // [M][streams][K], every stream gets the same values
    int K, streams;
};
struct DraftList {          // for kRatio: row m of [M - 1][width] is what draft m + 1 was drawn from. ids < 0: empty. An id appears once per row
    const std::int32_t* ids;
    const float* p;
    int width;              // at most kMaxDraftWidth
};

struct Loop {
    const float* logits;    // [M][V], 16-byte aligned
    int M, V;               // V a multiple of 4
    const SampleParams* params;
    StepState* state;
    std::int32_t* tokens;    // [max_context + 16] the whole text by absolute position, kept up to date here, and -1 in the 7 places behind it; may be nullptr
    Work* work;
    std::int32_t* last_pos;  // [V] last position of each token, kept up to date here; nullptr: no penalty
    DraftList draft;
    Embed embed;
    u64* ring;
    unsigned ring_mask;
    std::int32_t* picks;     // not null: only write the M drawn tokens here and leave the state alone (for drafters)
    bool own_noise;          // draw with other random numbers than the target: needed for drafts that kRatio checks, wrong for kSame
    int pos_offset;          // added to the position of the rows; a drafter's row m that predicts what input row m + n predicts has offset n
    int per_cta, share, id_bits;  // set by launch_tail()
    // Optional: a word in device memory that says that something this step needed was missing or unreadable. If it is not 0 when the step ends, the step does
    // not count: pos, slots, window, tokens[], last_pos[] and the ring stay as they are, advance = 0, done = 3. Steps queued behind it change nothing either.
    // To go on: repair the cause, write 0 to the word and to StepState::done, launch again; the text is the same as without the fault. The input of row 0
    // is embedded again by the bad step and by every step behind it, so layers may overwrite Embed::x (rows 1 .. M - 1: launch_embed() as in every step).
    // Whoever embeds without Loop::embed has to do that again before going on. THE RING STAYS
    // SILENT: a host that only waits for the next token would wait forever, so it has to look at the word or at `done` too.
    const std::uint32_t* fault;
};

struct Config {
    int threads = 256;   // per block, 128 or 256
    int per_cta = 2048;  // tokens per block
    bool link_first = true;  // with pdl = true: also link the first kernel to the product in front. The kernels behind it are always linked then
    bool regs64 = false;     // the builds of the last kernel that stay within 64 registers per thread
};

// ============================================================================
// Blocks
// ============================================================================
__device__ __forceinline__ int lane_id() { return static_cast<int>(threadIdx.x & 31u); }
__device__ __forceinline__ int warp_id() { return static_cast<int>(threadIdx.x >> 5); }
__device__ __forceinline__ int thread_shift() { return blockDim.x == 256u ? 8 : 7; }  // blocks have 128 or 256 threads
__device__ __forceinline__ int warp_count() { return static_cast<int>(blockDim.x >> 5); }

// First action of every kernel here: one warp waits, fences and triggers before anything of the block is under way, the others wait.
__device__ __forceinline__ void enter_block() {
    if (threadIdx.x < 32u) pdl_wait_fence_trigger();
    else pdl_wait();
}

// Sum over the threads in front of this one; *total: over all. slots: one value per warp.
template <class T>
__device__ __forceinline__ T block_scan(T v, T* slots, T* total) {
    T s = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const T left = __shfl_up_sync(0xFFFFFFFFu, s, o);
        if (lane_id() >= o) s += left;
    }
    if (lane_id() == 31) slots[warp_id()] = s;
    __syncthreads();
    T before = 0, all = 0;
    for (int i = 0; i < warp_count(); ++i) {
        if (i < warp_id()) before += slots[i];
        all += slots[i];
    }
    __syncthreads();
    *total = all;
    return before + s - v;
}
__device__ __forceinline__ int block_min(int v, int* slots) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if (lane_id() == 0) slots[warp_id()] = v;
    __syncthreads();
    for (int i = 0; i < warp_count(); ++i) v = min(v, slots[i]);
    __syncthreads();
    return v;
}
// Larger value first, then the lower id; id -1 stands for nothing.
__device__ __forceinline__ bool beats(const Best& a, const Best& b) { return a.v > b.v || (a.v == b.v && static_cast<std::uint32_t>(a.id) < static_cast<std::uint32_t>(b.id)); }
__device__ __forceinline__ Best nothing() { return {-INFINITY, -1}; }
__device__ __forceinline__ Best block_best(Best b, Best* slots) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const Best other{__shfl_xor_sync(0xFFFFFFFFu, b.v, o), __shfl_xor_sync(0xFFFFFFFFu, b.id, o)};
        if (beats(other, b)) b = other;
    }
    if (lane_id() == 0) slots[warp_id()] = b;
    __syncthreads();
    for (int i = 0; i < warp_count(); ++i) {
        const Best other = slots[i];
        if (beats(other, b)) b = other;
    }
    __syncthreads();
    return b;
}

// The block that arrives last does the rest of the work. True in every thread of that block. Results stored before are visible to it.
__device__ __forceinline__ bool last_to_arrive(std::uint32_t* counter, std::uint32_t expected, int* flag) {
    __syncthreads();
    if (threadIdx.x == 0) {  // release: everything the block stored before the barrier; acquire: everything the other blocks stored before their arrival
        const bool last = __nv_atomic_fetch_add(counter, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) + 1u == expected;
        if (last) *counter = 0u;
        *flag = last;
    }
    __syncthreads();
    const bool r = *flag != 0;
    __syncthreads();
    return r;
}

// ============================================================================
// Random numbers: Philox 4x32 with 10 rounds (Salmon et al., 2011)
// ============================================================================
enum class Purpose : std::uint32_t { kRace = 0, kAccept = 1, kDraft = 2 };
// The two halves of the key pass through a move that the optimiser cannot see through. Without it ptxas (CUDA 12.8) widens the key additions to 64 bits and
// in some kernels gives the register of key + 0x9E3779B9 to an address while it is still needed: wrong random numbers, another set in every run.
// repro_ptxas_philox.cu shows it. Leave the moves in, and keep the check of the draw against the host in the tests.
__device__ __forceinline__ std::uint32_t hidden(std::uint32_t v) {
    std::uint32_t r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ uint4 philox(uint4 c, u64 seed) {
    std::uint32_t k0 = hidden(static_cast<std::uint32_t>(seed)), k1 = hidden(static_cast<std::uint32_t>(seed >> 32));
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const u64 a = static_cast<u64>(0xD2511F53u) * c.x, b = static_cast<u64>(0xCD9E8D57u) * c.z;
        c = make_uint4(static_cast<std::uint32_t>(b >> 32) ^ c.y ^ k0, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(a >> 32) ^ c.w ^ k1, static_cast<std::uint32_t>(a));
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}
// -ln(-ln(1 - v)) for a uniform v with 64 random bits. The large results, which decide, come from small v, where floats are densest.
__device__ __forceinline__ float gumbel(std::uint32_t hi, std::uint32_t lo) {
    const float v = fminf(fmaf(static_cast<float>(hi), 2.3283064365386963e-10f, static_cast<float>(lo | 1u) * 5.421010862427522e-20f), 0.99999994f);
    return -logf(-log1pf(-v));
}
__device__ __forceinline__ uint4 race_words(u64 seed, Purpose purpose, int pos, int id) {  // for the tokens id & ~1 (x, y) and id | 1 (z, w)
    return philox(make_uint4(static_cast<std::uint32_t>(id) >> 1, static_cast<std::uint32_t>(pos), static_cast<std::uint32_t>(purpose), 0u), seed);
}
__device__ __forceinline__ float race_noise(u64 seed, Purpose purpose, int pos, int id) {
    const uint4 r = race_words(seed, purpose, pos, id);
    return (id & 1) ? gumbel(r.z, r.w) : gumbel(r.x, r.y);
}

// ============================================================================
// Logits and weights
// ============================================================================
__device__ __forceinline__ std::uint32_t order_key(float v) {  // orders floats like unsigned integers, never 0
    const std::uint32_t u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}
__device__ __forceinline__ float key_value(std::uint32_t k) { return __uint_as_float((k & 0x80000000u) ? k ^ 0x80000000u : ~k); }
__device__ __forceinline__ u64 composite(std::uint32_t key, int id) { return static_cast<u64>(key) << 32 | static_cast<std::uint32_t>(~id); }  // larger is better

constexpr int kOneLog2 = 39;
constexpr float kMaxDrop = 27.0f;  // the last distance with a weight of at least 1
__device__ __forceinline__ u64 weight_of(float drop) {  // floor(2^39 * exp(-drop)), drop >= 0; 0 behind kMaxDrop and for NaN
    if (!(drop <= kMaxDrop)) return 0ull;
    const std::uint32_t u = __float_as_uint(expf(-drop)), e = u >> 23;
    return (static_cast<u64>((u & 0x7FFFFFu) | 0x800000u) << (kOneLog2 - 23)) >> (127u - e);
}
__device__ __forceinline__ int bin_of(float drop) {  // monotonic in drop; the last bin takes everything from 31.97 on
    return static_cast<int>(__float_as_uint(fminf(drop * 32.0f, static_cast<float>(kBins - 1)) + 8388608.0f) - 0x4B000000u);
}

// The repetition penalty of one row: tokens in the last `window` positions up to and including the row's own input.
struct Penalty {
    const std::int32_t* last;  // nullptr: off
    float r;
    int from, drafts, pos;     // counts if its position is above `from`
    std::int32_t draft[kMaxRows - 1];
    __device__ __forceinline__ bool hits(int id, int last_pos) const {
        bool hit = last_pos > from;
#pragma unroll
        for (int i = 0; i < kMaxRows - 1; ++i) hit |= i < drafts && draft[i] == id && pos + 1 + i > from;
        return hit;
    }
    __device__ __forceinline__ float apply(float l, int id, int last_pos) const { return !hits(id, last_pos) ? l : l > 0.0f ? l / r : l * r; }
    __device__ __forceinline__ float operator()(float l, int id) const { return last == nullptr ? l : apply(l, id, last[id]); }
};
__device__ __forceinline__ Penalty penalty_of(const Loop& s, const SampleParams& p, int m) {
    Penalty q;
    q.last = nullptr;
    q.r = 1.0f;
    q.from = q.drafts = q.pos = 0;
#pragma unroll
    for (int i = 0; i < kMaxRows - 1; ++i) q.draft[i] = -1;
    if (s.last_pos == nullptr || p.penalty == 1.0f) return q;
    q.last = s.last_pos;
    q.r = p.penalty;
    q.pos = s.state->pos;
    q.drafts = m;
    q.from = p.penalty_window > 0 ? max(-1, q.pos + m - p.penalty_window) : -1;
#pragma unroll
    for (int i = 0; i < kMaxRows - 1; ++i) q.draft[i] = i < m ? s.state->window[kPast + 1 + i] : -1;
    return q;
}

// Calls f(word, first id, four logits after the penalty) for this thread's share of the block's tokens.
template <class F>
__device__ __forceinline__ void each_word(const Loop& s, const Penalty& q, int m, int begin, int end, F&& f) {
    const float4* row = reinterpret_cast<const float4*>(s.logits + static_cast<std::size_t>(m) * s.V);
#pragma unroll 1
    for (int w = (begin >> 2) + static_cast<int>(threadIdx.x); w < (end >> 2); w += static_cast<int>(blockDim.x)) {
        float4 l = row[w];
        if (q.last != nullptr) {
            const int4 h = reinterpret_cast<const int4*>(q.last)[w];
            l = make_float4(q.apply(l.x, 4 * w, h.x), q.apply(l.y, 4 * w + 1, h.y), q.apply(l.z, 4 * w + 2, h.z), q.apply(l.w, 4 * w + 3, h.w));
        }
        f(4 * w, l);
    }
}
__device__ __forceinline__ float part_of(const float4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

// The largest logit of row m, from the results of max_kernel.
__device__ __forceinline__ float row_top(const Loop& s, int m, int ctas) {
    float t = -INFINITY;
#pragma unroll 1
    for (int i = lane_id(); i < ctas; i += 32) t = fmaxf(t, s.work->top[m][i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, o));
    return t;
}

// ============================================================================
// Kernel 1 of 3: the largest logit
// ============================================================================
template <int kUnused>
__global__ void max_kernel(Loop s) {
    __shared__ float slots[16];
    enter_block();
    const int m = static_cast<int>(blockIdx.y), c = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const SampleParams p = *s.params;
    if (s.picks == nullptr && s.state->done) return;
    const Penalty q = penalty_of(s, p, m);
    float top = -INFINITY;
    each_word(s, q, m, c * s.per_cta, min(s.V, (c + 1) * s.per_cta), [&](int, const float4& l) { top = fmaxf(top, fmaxf(fmaxf(l.x, l.y), fmaxf(l.z, l.w))); });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    if (lane_id() == 0) slots[warp_id()] = top;
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < warp_count(); ++i) top = fmaxf(top, slots[i]);
        s.work->top[m][c] = top;
        if (c == 0) s.work->listed[m] = 0u;
    }
    const int share = s.share;  // the histogram of kernel 2 starts at 0
#pragma unroll 1
    for (int b = c * share + t; b < min(kBins, (c + 1) * share); b += static_cast<int>(blockDim.x)) {
        s.work->mass[m][b] = 0ull;
        s.work->count[m][b] = 0u;
    }
}

// ============================================================================
// kTop, kernel 1 of 2: the largest logit, and a floor that at least k tokens reach
// ============================================================================
// Every warp notes the largest logit of its tokens. The k-th largest of these is reached by k different tokens, and by few others: the best k tokens are
// mostly in different warps. The last block finds it with one histogram over the range of these values, rounded down to the edge of a bin.
template <int kUnused>
__global__ void floor_kernel(Loop s) {
    __shared__ int slots[16], flag, count[256];
    __shared__ float highs[16], lows[16];
    enter_block();
    const int m = static_cast<int>(blockIdx.y), c = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const SampleParams p = *s.params;
    if (s.picks == nullptr && s.state->done) return;
    if (p.inv_t == 0.0f) return;
    const Penalty q = penalty_of(s, p, m);
    float top = -INFINITY;
    each_word(s, q, m, c * s.per_cta, min(s.V, (c + 1) * s.per_cta), [&](int, const float4& l) { top = fmaxf(top, fmaxf(fmaxf(l.x, l.y), fmaxf(l.z, l.w))); });
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    if (lane_id() == 0) s.work->group[m][c * warp_count() + warp_id()] = top;
    if (t == 0 && c == 0) s.work->listed[m] = 0u;
    if (!last_to_arrive(&s.work->arrived[m], gridDim.x, &flag)) return;
    constexpr int kEach = kMaxCtas * 8 / 128;  // groups per thread, at most
    const int groups = static_cast<int>(gridDim.x) * warp_count();
    float g[kEach], high = -INFINITY, low = INFINITY;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const int at = t + (i << thread_shift());
        g[i] = at < groups ? s.work->group[m][at] : -INFINITY;
        high = fmaxf(high, g[i]);
        if (g[i] > -INFINITY) low = fminf(low, g[i]);  // warps without tokens do not count
    }
#pragma unroll 1
    for (int b = t; b < 256; b += static_cast<int>(blockDim.x)) count[b] = 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        high = fmaxf(high, __shfl_xor_sync(0xFFFFFFFFu, high, o));
        low = fminf(low, __shfl_xor_sync(0xFFFFFFFFu, low, o));
    }
    if (lane_id() == 0) {
        highs[warp_id()] = high;
        lows[warp_id()] = low;
    }
    __syncthreads();
    for (int i = 0; i < warp_count(); ++i) {
        high = fmaxf(high, highs[i]);
        low = fminf(low, lows[i]);
    }
    if (t == 0) s.work->plan[m].top = high;
    if (!p.k_on) return;
    low = fmaxf(low, high - kMaxDrop / p.inv_t);  // a mask of -1e9 must not stretch the bins
    const float scale = high > low ? 255.0f / (high - low) : 0.0f;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        if ((high - g[i]) * p.inv_t <= kMaxDrop) atomicAdd(&count[static_cast<int>(__float_as_uint(fminf((high - g[i]) * scale, 255.0f) + 8388608.0f) - 0x4B000000u)], 1);
    }
    __syncthreads();
    const int each = 256 >> thread_shift();
    int own = 0, all;
    for (int i = 0; i < each; ++i) own += count[t * each + i];
    int before = block_scan(own, slots, &all);
    if (t == 0 && all < p.top_k) s.work->plan[m].floor = -INFINITY;
    for (int i = 0; i < each; ++i) {
        const int b = t * each + i, upto = before + count[b];
        if (before < p.top_k && upto >= p.top_k) {  // everything in the bins 0 .. b lies above this, also after rounding
            s.work->plan[m].floor = b == 255 || scale == 0.0f ? low : high - (static_cast<float>(b) + 0.51f) / scale - fabsf(high) * 1e-6f;
        }
        before = upto;
    }
}

// ============================================================================
// Kernel 2 of 3: histogram over the distance to the largest logit, and where the cuts fall
// ============================================================================
__device__ __forceinline__ u64 top_p_limit(u64 mass, u64 p) {  // max(1, ceil(P * mass))
    const u64 hi = __umul64hi(mass, p) + (mass * p != 0ull ? 1ull : 0ull);
    return hi > 0ull ? hi : 1ull;
}

// Bins in front of `s` are kept completely, bins behind `e` not at all. The tokens of the bins s..e, and of bin x if the mass that top-k leaves depends
// on it, go to a list in kernel 3, where the cut is made exactly.
__device__ __forceinline__ void plan_row(const Loop& s, const SampleParams& p, int m, float top, u64* wide, int* slots, u64* at) {
    const int t = static_cast<int>(threadIdx.x), each = kBins >> thread_shift(), b0 = t * each;
    u64 mass[kBins / 128], own = 0;
    int count[kBins / 128], own_count = 0;
    for (int i = 0; i < each; ++i) {
        mass[i] = s.work->mass[m][b0 + i];
        count[i] = static_cast<int>(s.work->count[m][b0 + i]);
        own += mass[i];
        own_count += count[i];
    }
    u64 total;
    int all;
    const u64 m0 = block_scan(own, wide, &total);
    const int c0 = block_scan(own_count, slots, &all);
    // First bin at whose end the sum has reached a limit.
    auto first_bin = [&](u64 limit, bool by_count) {
        u64 sum = by_count ? static_cast<u64>(c0) : m0;
        int found = kBins - 1;
        for (int i = each - 1; i >= 0; --i) {
            u64 upto = sum;
            for (int j = 0; j <= i; ++j) upto += by_count ? static_cast<u64>(count[j]) : mass[j];
            if (upto >= limit) found = b0 + i;
        }
        return block_min(found, slots);
    };
    auto below = [&](int bin, u64& mass_below, int& count_below, u64& mass_in, int& count_in) {
        if (bin >= b0 && bin < b0 + each) {
            u64 a = m0;
            int c = c0;
            for (int j = 0; j < bin - b0; ++j) {
                a += mass[j];
                c += count[j];
            }
            at[0] = a;
            at[1] = static_cast<u64>(c);
            at[2] = mass[bin - b0];
            at[3] = static_cast<u64>(count[bin - b0]);
        }
        __syncthreads();
        mass_below = at[0];
        count_below = static_cast<int>(at[1]);
        mass_in = at[2];
        count_in = static_cast<int>(at[3]);
        __syncthreads();
    };
    RowPlan r{};
    r.total = total;
    r.x = -1;
    r.s = kBins;
    r.e = kBins - 1;
    r.k = -1;
    u64 low = total, high = total, in = 0;
    int inside = 0;
    if (p.k_on && p.top_k < all) {
        r.k = first_bin(static_cast<u64>(p.top_k), true);
        below(r.k, r.mass_k, r.count_k, in, inside);
        high = r.mass_k + in;
        low = r.count_k + inside == p.top_k ? high : max(r.mass_k, 1ull << kOneLog2);
        r.s = r.e = r.k;
    }
    if (p.p_on) {
        r.s = min(r.s, first_bin(top_p_limit(low, p.top_p), false));
        r.e = min(r.e, first_bin(top_p_limit(high, p.top_p), false));
        if (r.k > r.e && low != high) r.x = r.k;
    }
    if (p.m_on) {
        const int b = bin_of(p.max_drop);
        r.s = min(r.s, b);
        r.e = min(r.e, b);
        if (r.x < 0 && p.p_on && r.k > r.e && low != high) r.x = r.k;
    }
    if (r.s < kBins) below(r.s, r.mass_s, r.count_s, in, inside);
    else r.mass_s = total;
    // How many tokens can the bins s..e and x hold? At most their mass by the smallest weight in the bin. If that may be too many for the list, search_kernel
    // finds the cut.
    float most = 0.0f;
    for (int i = 0; i < each; ++i) {
        const int b = b0 + i;
        if (r.s < kBins && ((b >= r.s && b <= r.e) || b == r.x) && mass[i] != 0ull)
            most += static_cast<float>(mass[i]) / static_cast<float>(weight_of(fminf((static_cast<float>(b) + 0.51f) * 0.03125f, kMaxDrop)));
    }
    int listed;
    block_scan(round_to_int(fminf(most, 65536.0f) + 1.0f), slots, &listed);
    r.wide = r.s < kBins && listed - static_cast<int>(blockDim.x) > kListCap - 64;
    r.top = top;
    r.left = low == high ? high : 0ull;  // what top-k leaves, if the histogram already tells; else the list decides
    if (t == 0) s.work->plan[m] = r;
}

template <int kUnused>
__global__ void histogram_kernel(Loop s) {
    __shared__ std::uint32_t lo[kBins], hi[kBins], count[kBins];
    __shared__ u64 wide[16], at[4];
    __shared__ int slots[16], flag;
    enter_block();
    const int m = static_cast<int>(blockIdx.y), c = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const SampleParams p = *s.params;
    if (s.picks == nullptr && s.state->done) return;
    if (p.inv_t == 0.0f) return;
#pragma unroll 1
    for (int b = t; b < kBins; b += static_cast<int>(blockDim.x)) lo[b] = hi[b] = count[b] = 0u;
    __syncthreads();
    const Penalty q = penalty_of(s, p, m);
    const float top = row_top(s, m, static_cast<int>(gridDim.x));
    int run = 0;
    std::uint32_t run_count = 0u;
    u64 run_mass = 0ull;
    auto flush = [&] {
        if (run_count == 0u) return;
        if (p.k_on) atomicAdd(&count[run], run_count);
        atomicAdd(&lo[run], static_cast<std::uint32_t>(run_mass) & 0xFFFFFu);  // at most 4096 tokens per block: neither sum overflows
        atomicAdd(&hi[run], static_cast<std::uint32_t>(run_mass >> 20));
    };
    each_word(s, q, m, c * s.per_cta, min(s.V, (c + 1) * s.per_cta), [&](int, const float4& l) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float drop = (top - part_of(l, j)) * p.inv_t;
            const int b = bin_of(drop);
            const u64 w = weight_of(drop);
            if (w == 0ull) continue;
            if (b != run) {  // neighbours in the same bin are added up first: equal logits would all hit one counter
                flush();
                run = b;
                run_count = 0u;
                run_mass = 0ull;
            }
            ++run_count;
            run_mass += w;
        }
    });
    flush();
    __syncthreads();
#pragma unroll 1
    for (int b = t; b < kBins; b += static_cast<int>(blockDim.x)) {
        if (count[b] != 0u) atomicAdd(&s.work->count[m][b], count[b]);
        const u64 w = (static_cast<u64>(hi[b]) << 20) + lo[b];
        if (w != 0ull) atomicAdd(&s.work->mass[m][b], w);
    }
    if (last_to_arrive(&s.work->arrived[m], gridDim.x, &flag)) plan_row(s, p, m, top, wide, slots, at);
}

// ============================================================================
// Between kernels 2 and 3: the exact cut when too many tokens lie at it (flat distributions, high temperatures, equal logits)
// ============================================================================
// Tokens are numbered in their order: rank number = key of the logit, then the id, id_bits wide. The blocks of this kernel run at the same time (cooperative
// launch); those of one row meet at a gate once per round. A round cuts the range of numbers in which the last kept token lies into 1024 parts and adds up
// tokens and weights per part; then every block goes on in the part where the sum reaches the limit. All blocks see the same sums and take the same way, so
// nothing else has to be handed around. At most 5 rounds for top-k, 5 for top-p and 1 for the sum. Without such a row the kernel ends at once.
// Two such launches never wait for each other: a cooperative launch starts only when all of its blocks fit.
// The sums of a round: 1024 parts, then the same in 32 groups of 32. A block reads the groups first and then the parts of one group: 1 KB instead of 16 KB,
// which counts when 100 blocks read the same lines.
constexpr int kMaxRounds = 12, kGroups = 32, kRoundParts = kBins + kGroups;__device__ __forceinline__ u64 rank_number(std::uint32_t key, int id, int id_bits) { return static_cast<u64>(key) << id_bits | (((1u << id_bits) - 1u) - static_cast<std::uint32_t>(id)); }
__device__ __forceinline__ int span_bits(float top, float floor, float inv_t, int id_bits) {  // of the numbers from the best token down to the floor, or to the last one with a weight
    const u64 span = static_cast<u64>(order_key(top) - order_key(fmaxf(floor, top - (kMaxDrop + 1.0f) / inv_t)) + 2u) << id_bits;
    return 64 - __clzll(static_cast<long long>(span));
}
__device__ __forceinline__ void meet(Gate* g, unsigned blocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const std::uint32_t round = __nv_atomic_load_n(&g->round, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        if (__nv_atomic_fetch_add(&g->count, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) + 1u == blocks) {
            g->count = 0u;
            __nv_atomic_store_n(&g->round, round + 1u, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
        } else {
            while (__nv_atomic_load_n(&g->round, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) == round) {}
        }
    }
    __syncthreads();
}
enum Goal : std::int32_t { kFound = 0, kCount = 1, kMass = 2, kTotal = 3 };

// Where a search starts: in the bins from..to of the first histogram, with the mass and the count in front of them.
__device__ __forceinline__ Search start_search(const RowPlan& r, float inv_t, int id_bits, int goal, u64 limit, u64 at) {
    const bool by_count = goal == kCount;
    Search x{0, by_count ? r.mass_k : r.mass_s, by_count ? static_cast<u64>(r.count_k) : 0ull, limit, at, 0, goal, by_count ? r.k : r.s, by_count ? r.k : r.e};
    // The keys at the outer edges of these bins, a little further out. The bin of every token is checked anyway.
    const float width = 0.03125f / inv_t, near = fmaxf(0.0f, static_cast<float>(x.from) - 0.6f) * width, far = (static_cast<float>(x.to) + 0.6f) * width;
    const std::uint32_t best = order_key(r.top - near) + 2u, last = order_key(r.top - far) - 2u;
    x.high = rank_number(best, 0, id_bits);
    x.bits = 64 - __clzll(static_cast<long long>(static_cast<u64>(best - last + 1u) << id_bits));
    return x;
}

template <int kUnused>
__global__ void __maxnreg__(64) search_kernel(Loop s) {
    __shared__ std::uint32_t lo[kBins], mid[kBins], hi[kBins], count[kBins];
    __shared__ u64 wide[5];
    enter_block();
    const int t = static_cast<int>(threadIdx.x), step = static_cast<int>(blockDim.x);
    const SampleParams p = *s.params;
    if (p.inv_t == 0.0f || (s.picks == nullptr && s.state->done)) return;
    unsigned mask = 0u;
#pragma unroll
    for (int i = 0; i < kMaxRows; ++i) mask |= i < s.M && s.work->plan[i].wide != 0 ? 1u << i : 0u;
    if (mask == 0u) return;
    // The rows share the blocks: block b works on row number b % 2^split.
    const int rows = __popc(mask), split = rows > 4 ? 3 : rows > 2 ? 2 : rows > 1 ? 1 : 0;
    const int nth = static_cast<int>(blockIdx.x) & ((1 << split) - 1), part = static_cast<int>(blockIdx.x) >> split, parts = static_cast<int>(gridDim.x) >> split;
    if (nth >= rows || part >= parts) return;  // left over
    const bool leads = part == 0;
    unsigned rest = mask;
    for (int i = 0; i < nth; ++i) rest &= rest - 1u;
    const int m = __ffs(static_cast<int>(rest)) - 1;
    const RowPlan r = s.work->plan[m];
    const Penalty q = penalty_of(s, p, m);
    Gate* gate = &s.work->gate[m];
    Part* parts_of_round = reinterpret_cast<Part*>(s.work->list[m] + kListCap);
#pragma unroll 1
    for (int i = part * step + t; i < kMaxRounds * kRoundParts; i += parts * step) reinterpret_cast<uint4*>(parts_of_round)[i] = make_uint4(0u, 0u, 0u, 0u);
    const int last_goal = p.accept == Accept::kRatio ? kTotal : kFound;
    Search now = r.k >= 0 ? start_search(r, p.inv_t, s.id_bits, kCount, static_cast<u64>(p.top_k), 0ull)
                          : start_search(r, p.inv_t, s.id_bits, p.p_on ? static_cast<int>(kMass) : last_goal, top_p_limit(r.total, p.top_p), 0ull);
    u64 total = r.total;
    // One bit per token of this thread: was it in the range of the last round? The next range lies inside, so the others need not be loaded again.
    const bool remember = (s.V >> 2) <= 16 * parts * step;
    u64 alive = ~0ull;
    meet(gate, static_cast<unsigned>(parts));
    while (now.goal != kFound) {
        u64 still = 0ull;
        const int goal = now.goal, shift = max(0, now.bits - 10);
        // Nearly all tokens lie outside the range after the first round: two comparisons are enough for them.
        const u64 lowest = goal == kTotal ? now.at : now.high - min(now.high, (1ull << now.bits) - 1ull);
        const std::uint32_t low_key = static_cast<std::uint32_t>(lowest >> s.id_bits), high_key = static_cast<std::uint32_t>(now.high >> s.id_bits);
        const float v_low = low_key == 0u ? -INFINITY : key_value(low_key), v_high = goal == kTotal ? INFINITY : key_value(high_key);
        {
#pragma unroll 1
            for (int b = t; b < kBins; b += step) lo[b] = mid[b] = hi[b] = count[b] = 0u;
            __syncthreads();            // Neighbouring tokens of a thread that fall into the same part are added up first: equal logits would all hit one counter.
            int run = -1;
            std::uint32_t run_count = 0u;
            u64 run_mass = 0ull;
            auto flush = [&] {
                if (run < 0) return;
                atomicAdd(&count[run], run_count);
                atomicAdd(&lo[run], static_cast<std::uint32_t>(run_mass) & 0x3FFFu);  // 14 bits each: room for 2^18 additions
                atomicAdd(&mid[run], static_cast<std::uint32_t>(run_mass >> 14) & 0x3FFFu);
                atomicAdd(&hi[run], static_cast<std::uint32_t>(run_mass >> 28));      // at most 2^18 tokens of weight 2^39: 2^29
            };
            const float4* row = reinterpret_cast<const float4*>(s.logits + static_cast<std::size_t>(m) * s.V);
            const int words = s.V >> 2, stride = parts * step;
            int ordinal = 0;
#pragma unroll 1
            for (int first = part * step + t; first < words; first += 2 * stride, ordinal += 2) {
                float4 l[2];
#pragma unroll
                for (int g = 0; g < 2; ++g) l[g] = first + g * stride < words && (!remember || ((alive >> (4 * (ordinal + g))) & 15ull) != 0ull) ? row[first + g * stride] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int w = first + g * stride;
                    if (w >= words || (remember && ((alive >> (4 * (ordinal + g))) & 15ull) == 0ull)) continue;
                    const float word_top = fmaxf(fmaxf(l[g].x, l[g].y), fmaxf(l[g].z, l[g].w)), word_low = fminf(fminf(l[g].x, l[g].y), fminf(l[g].z, l[g].w));
                    if (q.last == nullptr && !(word_top >= v_low && word_low <= v_high)) continue;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int id = 4 * w + j;
                        const float v = q(part_of(l[g], j), id);
                        if (!(v >= v_low && v <= v_high)) continue;
                        const float drop = (r.top - v) * p.inv_t;
                        if (!(drop <= kMaxDrop)) continue;
                        const u64 number = rank_number(order_key(v), id, s.id_bits);
                        int b = t & (kBins - 1);  // for kTotal any part will do; this spreads the additions
                        if (goal == kTotal) {
                            if (number < now.at || (p.m_on && drop > p.max_drop)) continue;
                        } else {
                            const int bin = bin_of(drop);
                            const u64 far = (now.high - number) >> shift;
                            if (bin < now.from || bin > now.to || number > now.high || far >= static_cast<u64>(kBins)) continue;
                            b = static_cast<int>(far);
                        }
                        if (remember) still |= 1ull << (4 * (ordinal + g) + j);
                        if (b != run) {
                            flush();
                            run = b;
                            run_count = 0u;
                            run_mass = 0ull;
                        }
                        ++run_count;
                        run_mass += weight_of(drop);
                    }
                }
            }
            flush();
            __syncthreads();
#pragma unroll 1
            for (int b = t; b < kBins; b += step) {
                if (count[b] == 0u) continue;
                const u64 sum = (static_cast<u64>(hi[b]) << 28) + (static_cast<u64>(mid[b]) << 14) + lo[b];
                atomicAdd(&parts_of_round[b].count, static_cast<u64>(count[b]));
                atomicAdd(&parts_of_round[b].mass, sum);
                atomicAdd(&parts_of_round[kBins + (b >> 5)].count, static_cast<u64>(count[b]));
                atomicAdd(&parts_of_round[kBins + (b >> 5)].mass, sum);
            }
        }
        meet(gate, static_cast<unsigned>(parts));
        // Warp 0 looks for the part: wide = {number at its start, mass and count in front of it, mass up to its end, 1 if there is one}.
        if (t < 32) {
            u64 mass_before = now.mass, count_before = now.count;
            int from = kBins;
            bool there = true;
#pragma unroll
            for (int level = 0; level < 2; ++level) {
                const uint4 x = __ldcg(reinterpret_cast<const uint4*>(parts_of_round + from + t));
                const u64 mass = static_cast<u64>(x.y) << 32 | x.x, n = static_cast<u64>(x.w) << 32 | x.z;
                u64 upto = mass, upto_n = n;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const u64 a = __shfl_up_sync(0xFFFFFFFFu, upto, o), b = __shfl_up_sync(0xFFFFFFFFu, upto_n, o);
                    if (t >= o) {
                        upto += a;
                        upto_n += b;
                    }
                }
                upto += mass_before;
                upto_n += count_before;
                const unsigned reached = __ballot_sync(0xFFFFFFFFu, goal == kCount ? upto_n >= now.limit : upto >= now.limit);
                const int lane = reached != 0u && goal != kTotal ? __ffs(static_cast<int>(reached)) - 1 : 31;
                there = there && reached != 0u && goal != kTotal;
                mass_before = __shfl_sync(0xFFFFFFFFu, there ? upto - mass : upto, lane);
                count_before = __shfl_sync(0xFFFFFFFFu, there ? upto_n - n : upto_n, lane);
                const u64 end = __shfl_sync(0xFFFFFFFFu, upto, lane);
                if (level == 1 || !there) {
                    if (t == 0) {
                        wide[0] = now.high - (static_cast<u64>(from + lane) << shift);
                        wide[1] = mass_before;
                        wide[2] = count_before;
                        wide[3] = end;
                        wide[4] = there ? 1ull : 0ull;
                    }
                    break;
                }
                from = lane << 5;
            }
        }
        __syncthreads();
        const u64 start = wide[0], mass_before = wide[1], count_before = wide[2], left = wide[3];  // left: if there is none, all that is left
        const bool found = wide[4] != 0ull;
        __syncthreads();
        parts_of_round += kRoundParts;
        if (goal == kTotal) {
            total = left - now.mass;
            break;
        }
        if (found && shift != 0) {
            now.high = start;
            now.mass = mass_before;
            now.count = count_before;
            now.bits = shift;
            alive = remember ? still : ~0ull;
            continue;
        }
        alive = ~0ull;  // another search begins
        const u64 cut = found ? start : 0ull;  // not found: min-p ends in front of this cut, which therefore does not matter
        const u64 at = max(now.at, cut);  // this cut is known
        if (goal == kCount && p.p_on) {
            now = start_search(r, p.inv_t, s.id_bits, kMass, top_p_limit(left, p.top_p), at);
        } else {
            now.at = at;
            now.goal = last_goal;
        }
    }
    if (leads && t == 0) {
        const int ids = (1 << s.id_bits) - 1;
        s.work->plan[m].at = now.at == 0ull ? 0ull : composite(static_cast<std::uint32_t>(now.at >> s.id_bits), ids - (static_cast<int>(now.at) & ids));
        s.work->plan[m].total = total;
    }
}

// ============================================================================
// Embedding
// ============================================================================
__device__ __forceinline__ float4 embed_word(const Embed& e, int token, int w) {  // values 4 w .. 4 w + 3
    if (token < 0) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (e.format == EmbedFormat::BF16) {
        const uint2 v = reinterpret_cast<const uint2*>(e.table)[static_cast<std::size_t>(token) * (e.K >> 2) + w];
        return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u));
    }
    const unsigned short* b = reinterpret_cast<const unsigned short*>(e.table + (static_cast<std::size_t>(token) * (e.K >> 5) + (w >> 3)) * 34);
    const float d = __half2float(__ushort_as_half(b[0]));
    const std::uint32_t q = b[1 + 2 * (w & 7)] | static_cast<std::uint32_t>(b[2 + 2 * (w & 7)]) << 16;
    return make_float4(d * static_cast<float>(static_cast<signed char>(q)), d * static_cast<float>(static_cast<signed char>(q >> 8)),
                       d * static_cast<float>(static_cast<signed char>(q >> 16)), d * static_cast<float>(static_cast<signed char>(q >> 24)));
}
__device__ __forceinline__ void embed_words(const Embed& e, int token, int row, int first, int step) {
    const int words = e.K >> 2;
#pragma unroll 1
    for (int w = first; w < words; w += step) {
        const float4 v = embed_word(e, token, w);
        for (int i = 0; i < e.streams; ++i) reinterpret_cast<float4*>(e.x)[(static_cast<std::size_t>(row) * e.streams + i) * words + w] = v;
    }
}

template <int kUnused>
__global__ void embed_kernel(Embed e, const StepState* state) {
    enter_block();
    const int row = static_cast<int>(blockIdx.y);
    embed_words(e, state->window[kPast + row], row, static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), static_cast<int>(gridDim.x * blockDim.x));
}

// ============================================================================
// Kernel 3 of 3 (or the only one): the draw, the check of the drafts, the new state
// ============================================================================
// Thread 0 only. result[m]: the token that row m draws, and whether the draft behind row m is accepted. mine: the result of the only row if M = 1.
__device__ __forceinline__ int commit(const Loop& s, const SampleParams& p, const RowResult& mine) {
    int4* st = reinterpret_cast<int4*>(s.state);  // five loads side by side: head, slots, past, inputs 0-3, inputs 4-7
    const int4 head = st[0], slots = st[1], past = st[2], in0 = st[3], in1 = st[4];
    std::int32_t out[kMaxRows], seen[kPast + kMaxRows] = {past.x, past.y, past.z, past.w, in0.x, in0.y, in0.z, in0.w, in1.x, in1.y, in1.z, in1.w};
    if (s.fault != nullptr && *const_cast<const volatile std::uint32_t*>(s.fault) != 0u) {
        st[0] = make_int4(head.x, 0, 3, head.w);
        s.work->steps += 1u;
        return in0.x;
    }
    RowResult r[kMaxRows];
    r[0] = mine;
    if (s.M > 1) {
        const int4* all = reinterpret_cast<const int4*>(s.work->result);
#pragma unroll
        for (int i = 0; i < kMaxRows / 2; ++i) {
            const int4 v = all[i];
            r[2 * i] = {v.x, v.y};
            r[2 * i + 1] = {v.z, v.w};
        }
    }
    int n = 0, done = 0;
    const int pos = head.x, emitted = head.w;
    for (int m = 0; m < s.M && done == 0; ++m) {
        const int token = max(r[m].token, 0);
        out[n++] = token;
        bool stop = false;
#pragma unroll
        for (int i = 0; i < kStops; ++i) stop |= i < p.stops && p.stop[i] == token;
        done = stop ? 1 : emitted + n >= p.max_tokens || pos + n > p.max_pos ? 2 : 0;
        if (!r[m].accept) break;
    }
    for (int i = 0; i < n; ++i) {
        if (s.last_pos != nullptr) s.last_pos[out[i]] = pos + 1 + i;
        if (s.tokens != nullptr) s.tokens[pos + 1 + i] = out[i];
        if (s.ring != nullptr) {
            const u64 last = i + 1 == n ? static_cast<u64>(done) << 24 : 0ull;
            *const_cast<volatile u64*>(s.ring + ((emitted + i) & s.ring_mask)) = static_cast<u64>(emitted + i + 1) << 32 | last | static_cast<u64>(out[i]);
        }
    }
    for (int i = 1; i < kMaxRows && s.tokens != nullptr; ++i) s.tokens[pos + n + i] = -1;  // no drafts yet; a drafter may have left more of them than this step had rows
    auto next_slot = [&](int slot, int wrap) { return wrap > 0 && slot + n >= wrap ? slot + n - wrap : slot + n; };
    st[0] = make_int4(pos + n, n, done, emitted + n);
    st[1] = make_int4(next_slot(slots.x, p.slot_wrap[0]), next_slot(slots.y, p.slot_wrap[1]), next_slot(slots.z, p.slot_wrap[2]), next_slot(slots.w, p.slot_wrap[3]));
    st[2] = make_int4(seen[n], seen[n + 1], seen[n + 2], seen[n + 3]);
    st[3] = make_int4(out[n - 1], -1, -1, -1);
    st[4] = make_int4(-1, -1, -1, -1);
    s.work->steps += 1u;
    return out[n - 1];
}
struct Cut {  // which tokens of a row stay
    float top, inv_t, max_drop;
    int s, e;
    bool m_on;
    u64 at;  // tokens of the bins s..e stay from this composite on
    u64 total;
    __device__ __forceinline__ bool keeps(float l, int id) const {
        const float drop = (top - l) * inv_t;
        const int b = bin_of(drop);
        return b < s || (b <= e && drop <= kMaxDrop && composite(order_key(l), id) >= at && (!m_on || drop <= max_drop));
    }
};

__device__ __forceinline__ bool in_draft_list(const Loop& s, int m, int id) {
    for (int i = 0; i < s.draft.width; ++i) {
        if (s.draft.ids[m * s.draft.width + i] == id) return true;
    }
    return false;
}

// Sorts entries[0, n), best first; size: the power of two at or above n. Entries behind n must be {0, INT_MAX}.
__device__ __forceinline__ void sort_entries(Entry* e, int size) {
    const int t = static_cast<int>(threadIdx.x), step = static_cast<int>(blockDim.x);
    for (int len = 2; len <= size; len <<= 1) {
        for (int h = len >> 1; h > 0; h >>= 1) {
#pragma unroll 1
            for (int i = t; i < size / 2; i += step) {
                const int a = ((i & ~(h - 1)) << 1) | (i & (h - 1)), b = h == len >> 1 ? a ^ (len - 1) : a + h;
                const Entry x = e[a], y = e[b];
                if (y.key > x.key || (y.key == x.key && y.id < x.id)) {
                    e[a] = y;
                    e[b] = x;
                }
            }
            __syncthreads();
        }
    }
}

struct PlainShared {
    Best best[16];
    int flag, token;
};
constexpr int kShortList = 96;
struct RowShared : PlainShared {
    Entry entry[kListCap];
    std::uint32_t skip[kMaxPerCta / 32];
    u64 wide[16], weight[kShortList];
    float found[2];
    int slots[16];
};

// The exact cut from the sorted list.
template <bool kAll>  // the list holds every token that can stay
__device__ __forceinline__ void cut_from_list(const RowPlan& r, const SampleParams& p, int n, Cut& cut, RowShared& sh) {
    const int t = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x);
    int size = 2;
    while (size < n) size <<= 1;
#pragma unroll 1
    for (int i = t; i < size; i += threads) {
        if (i >= n) sh.entry[i] = {0u, 0x7FFFFFFF};
    }
    __syncthreads();
    sort_entries(sh.entry, size);
    const int each = max(1, size >> thread_shift()), i0 = t * each, i1 = min(n, i0 + each);
    u64 own = 0, own_k = 0, before, sum, unused;
    int near = 0, total_near;
    for (int i = i0; i < i1; ++i) near += bin_of((cut.top - key_value(sh.entry[i].key)) * cut.inv_t) <= r.e;
    block_scan(near, sh.slots, &total_near);  // entries of the bins s..e; behind them come those of bin x
    for (int i = i0; i < i1; ++i) {
        const float drop = (cut.top - key_value(sh.entry[i].key)) * cut.inv_t;
        const u64 w = weight_of(drop);
        const int rank = i < total_near ? r.count_s + i : r.count_k + i - total_near;
        own += w;
        if (kAll ? i < p.top_k : r.k >= 0 && bin_of(drop) == r.k && rank < p.top_k) own_k += w;
    }
    before = r.mass_s + block_scan(own, sh.wide, &unused);
    block_scan(own_k, sh.wide, &sum);
    const u64 limit = p.p_on ? top_p_limit(r.left != 0ull ? r.left : r.mass_k + sum, p.top_p) : ~0ull;
    u64 kept = 0;
    int kept_count = 0, count;
    for (int i = i0; i < min(i1, total_near); ++i) {
        const float drop = (cut.top - key_value(sh.entry[i].key)) * cut.inv_t;
        const u64 w = weight_of(drop);
        if ((r.k < 0 || r.count_s + i < p.top_k) && before < limit && (!p.m_on || drop <= p.max_drop)) {
            kept += w;
            ++kept_count;
        }
        before += w;
    }
    block_scan(kept, sh.wide, &sum);
    block_scan(kept_count, sh.slots, &count);
    cut.total = r.mass_s + sum;
    cut.at = count > 0 ? composite(sh.entry[count - 1].key, sh.entry[count - 1].id) : ~0ull;  // the kept ones are the first of the list
}

// The same for short lists, without sorting: thread i holds entry i and compares it with all others. Returns whether its entry stays.
template <bool kAll>
__device__ __forceinline__ bool cut_short_list(const RowPlan& r, const SampleParams& p, int n, bool need_total, Cut& cut, RowShared& sh) {
    const int t = static_cast<int>(threadIdx.x);
    if (t < n) sh.weight[t] = weight_of((cut.top - key_value(sh.entry[t].key)) * cut.inv_t);
    __syncthreads();
    bool stays = false;
    int rank = 0;
    u64 before = 0, own = 0, sum = 0;
    const Entry e = t < n ? sh.entry[t] : Entry{0u, 0};
    const float drop = (cut.top - key_value(e.key)) * cut.inv_t;
    if (t < n) {
        const bool near = bin_of(drop) <= r.e;
        const u64 mine = composite(e.key, e.id);
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const Entry o = sh.entry[j];
            const bool same = kAll || (bin_of((cut.top - key_value(o.key)) * cut.inv_t) <= r.e) == near;  // the bins s..e, or bin x
            if (same && composite(o.key, o.id) > mine) {
                ++rank;
                before += sh.weight[j];
            }
        }
        rank += near ? r.count_s : r.count_k;
        before += r.mass_s;
        if ((kAll || (r.k >= 0 && bin_of(drop) == r.k)) && rank < p.top_k) own = sh.weight[t];
        stays = near && (r.k < 0 || rank < p.top_k) && (!p.m_on || drop <= p.max_drop);
    }
    if (p.p_on) {
        if (r.left == 0ull) block_scan(own, sh.wide, &sum);
        stays = stays && before < top_p_limit(r.left != 0ull ? r.left : r.mass_k + sum, p.top_p);
    }
    if (need_total) {
        block_scan(stays ? sh.weight[t] : 0ull, sh.wide, &sum);
        cut.total = r.mass_s + sum;
        u64 at = stays ? composite(e.key, e.id) : ~0ull;  // the last one that stays
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) at = min(at, __shfl_xor_sync(0xFFFFFFFFu, at, o));
        if (lane_id() == 0) sh.wide[warp_id()] = at;
        __syncthreads();
        for (int i = 0; i < warp_count(); ++i) at = min(at, sh.wide[i]);
        __syncthreads();
        cut.at = at;
    }
    return stays;
}

// f(entry) for this thread's share of a long list, eight loads under way at a time.
template <class F>
__device__ __forceinline__ void each_entry(const Entry* list, int n, F&& f) {
    const int step = static_cast<int>(blockDim.x);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < n; i += 8 * step) {
        Entry e[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) e[j] = i + j * step < n ? list[i + j * step] : Entry{0u, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (i + j * step < n) f(e[j]);
        }
    }
}

// kTop with more tokens than fit into the short lists: the rank number from which on there are at least k and at most `enough` of the tokens that
// each(f) hands out as f(rank number). There must be at least k. enough >= k. part: 1024 counters.
template <class Each>
__device__ __forceinline__ u64 number_of_kth(int k, int enough, u64 high, int bits, std::uint32_t* part, int* slots, const Each& each) {
    const int t = static_cast<int>(threadIdx.x), own_parts = kBins >> thread_shift();
    int above = 0;
    while (true) {
        const int shift = max(0, bits - 10);
#pragma unroll 1
        for (int b = t; b < kBins; b += static_cast<int>(blockDim.x)) part[b] = 0u;
        __syncthreads();
        int run = 0;
        std::uint32_t run_count = 0u;  // equal logits fall into one part: a thread adds up its neighbours first
        each([&](u64 number) {
            const u64 b = (high - number) >> shift;
            if (number > high || b >= static_cast<u64>(kBins)) return;
            if (static_cast<int>(b) != run) {
                if (run_count != 0u) atomicAdd(&part[run], run_count);
                run = static_cast<int>(b);
                run_count = 0u;
            }
            ++run_count;
        });
        if (run_count != 0u) atomicAdd(&part[run], run_count);
        __syncthreads();
        int own = 0, all, found = kBins, upto_found = 0;
        for (int i = 0; i < own_parts; ++i) own += static_cast<int>(part[t * own_parts + i]);
        int before = above + block_scan(own, slots, &all);
        for (int i = 0; i < own_parts; ++i) {
            const int upto = before + static_cast<int>(part[t * own_parts + i]);
            if (found == kBins && before < k && upto >= k) {
                found = t * own_parts + i;
                upto_found = upto;
            }
            if (found == kBins) before = upto;
        }
        const int where = block_min(found, slots);
        int sum;
        block_scan(found == where && found != kBins ? upto_found : 0, slots, &sum);
        upto_found = sum;
        block_scan(found == where && found != kBins ? before : 0, slots, &above);
        high -= static_cast<u64>(min(where, kBins - 1)) << shift;
        if (shift == 0 || upto_found <= enough || where == kBins) return high - ((1ull << shift) - 1ull);
        bits = shift;
    }
}
template <Pipeline kPipe>
using PickShared = std::conditional_t<kPipe != Pipeline::kPlain, RowShared, PlainShared>;
template <Pipeline kPipe>
__device__ __forceinline__ void pick_body(const Loop& s, PickShared<kPipe>& sh) {
    constexpr bool kTop = kPipe == Pipeline::kTop, kFull = kPipe != Pipeline::kPlain;  // kFull: there are cuts
    enter_block();
    const int m = static_cast<int>(blockIdx.y), c = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x), ctas = static_cast<int>(gridDim.x);
    const SampleParams p = *s.params;
    const int4 now = *reinterpret_cast<const int4*>(s.state);  // pos, advance, done, emitted. These loads are under way side by side
    RowPlan r{};
    if constexpr (kFull) r = s.work->plan[m];
    if (s.picks == nullptr && now.z != 0) {  // a step behind the end
        if (m == 0 && c == 0 && t == 0) {
            s.state->advance = 0;
            s.work->steps += 1u;
        }
        // Behind a fault the text goes on later, but the layers of this step may have overwritten their input: write it again.
        if (now.z == 3 && m == 0 && c == 0 && s.embed.table != nullptr) embed_words(s.embed, s.state->window[kPast], 0, t, static_cast<int>(blockDim.x));
        return;
    }
    const Penalty q = penalty_of(s, p, m);
    const int pos = now.x + m + s.pos_offset, begin = c * s.per_cta, end = min(s.V, begin + s.per_cta);
    const int draft = m + 1 < s.M && s.picks == nullptr ? s.state->window[kPast + 1 + m] : -1;
    const Purpose purpose = s.own_noise ? Purpose::kDraft : Purpose::kRace;
    const bool sampling = p.inv_t > 0.0f, ratio = kFull && sampling && p.accept == Accept::kRatio && draft >= 0;

    const float* row = s.logits + static_cast<std::size_t>(m) * s.V;
    Cut cut{};
    cut.s = kBins;
    if constexpr (kFull) {
        if (sampling) {
            if constexpr (kTop) {
                r.mass_s = r.mass_k = r.total = r.left = 0ull;
                r.s = r.k = r.count_s = r.count_k = 0;
                r.e = kBins - 1;
                r.x = -1;
                r.wide = 0;
                if (!p.k_on) r.s = kBins;  // min-p alone: no list
            } else {
                if (r.wide) {  // search_kernel has found the cut: no list
                    r.s = 0;
                    r.e = kBins - 1;
                }
            }
            cut = Cut{r.top, p.inv_t, p.max_drop, r.s, r.e, p.m_on != 0, r.wide ? r.at : 0ull, r.total};
        }
        if (ratio) {  // tokens with a draft probability take part later, with another weight
#pragma unroll 1
            for (int i = t; i < kMaxPerCta / 32; i += static_cast<int>(blockDim.x)) sh.skip[i] = 0u;
            __syncthreads();
#pragma unroll 1
            for (int i = t; i < s.draft.width; i += static_cast<int>(blockDim.x)) {
                const int id = s.draft.ids[m * s.draft.width + i];
                if (id >= begin && id < end) atomicOr(&sh.skip[(id - begin) >> 5], 1u << ((id - begin) & 31));
            }
            __syncthreads();
        }
    }
    Best best = nothing();
    std::uint32_t near = 0u;  // tokens of this thread that go to the list; at most 8 words of 4, see launch_tail()
    int turn = 0;
    each_word(s, q, m, begin, end, [&](int id, const float4& l) {
        if (!sampling) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const Best b{part_of(l, j), id + j};
                if (b.v > best.v || best.id < 0) best = b;
            }
            return;
        }
        std::uint32_t in = 15u;
        if constexpr (kFull) {
            if (cut.s < kBins || ratio) {
                in = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v = part_of(l, j);
                    const float drop = (cut.top - v) * cut.inv_t;
                    if constexpr (kTop) {
                        if (v >= r.floor && drop <= kMaxDrop) near |= 1u << (4 * turn + j);
                        continue;
                    }
                    const int b = bin_of(drop);
                    if (r.wide) {
                        if (cut.keeps(v, id + j)) in |= 1u << j;
                    } else if (b < cut.s) {
                        in |= 1u << j;
                    } else if ((b <= cut.e || b == r.x) && drop <= kMaxDrop) {
                        near |= 1u << (4 * turn + j);
                    }
                }
                ++turn;
                if (ratio) in &= ~(sh.skip[(id - begin) >> 5] >> ((id - begin) & 31));
            } else if (kTop && p.m_on) {
                in = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) in |= (cut.top - part_of(l, j)) * cut.inv_t <= p.max_drop ? 1u << j : 0u;
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (((in >> (2 * h)) & 3u) == 0u) continue;
            const uint4 w = race_words(p.seed, purpose, pos, id + 2 * h);
            const Best a{((in >> (2 * h)) & 1u) ? fmaf(part_of(l, 2 * h), p.inv_t, gumbel(w.x, w.y)) : -INFINITY, id + 2 * h};
            const Best b{((in >> (2 * h)) & 2u) ? fmaf(part_of(l, 2 * h + 1), p.inv_t, gumbel(w.z, w.w)) : -INFINITY, id + 2 * h + 1};
            if (a.v > best.v) best = a;
            if (b.v > best.v) best = b;
        }
    });
    if constexpr (kFull) {
        auto near_tokens = [&](auto&& f) {
            for (std::uint32_t rest = near; rest != 0u; rest &= rest - 1u) {
                const int bit = __ffs(static_cast<int>(rest)) - 1, id = begin + 4 * (t + (bit >> 2) * static_cast<int>(blockDim.x)) + (bit & 3);
                f(order_key(q(row[id], id)), id);
            }
        };
        u64 from = 0ull;
        if constexpr (kTop) {
            // At most 256 blocks per row, so the list has room for 256 tokens of each. More than k tokens of one block cannot be among the best k.
            if (__syncthreads_count(near != 0u) > 4) {
                int here;
                block_scan(__popc(near), sh.slots, &here);
                const int enough = max(16, p.top_k);
                if (here > enough) {
                    from = number_of_kth(p.top_k, enough, rank_number(order_key(cut.top), 0, s.id_bits), span_bits(cut.top, r.floor, p.inv_t, s.id_bits), reinterpret_cast<std::uint32_t*>(sh.entry), sh.slots,
                                         [&](auto&& f) { near_tokens([&](std::uint32_t key, int id) { f(rank_number(key, id, s.id_bits)); }); });
                }
            }
        }
        near_tokens([&](std::uint32_t key, int id) {
            if (kTop && rank_number(key, id, s.id_bits) < from) return;
            s.work->list[m][atomicAdd(&s.work->listed[m], 1u)] = {key, id};
        });
        __syncthreads();
    }
    const bool all_listed = kTop && sampling && p.k_on != 0;  // every token that can stay is in the list
    if (!all_listed) {
        best = block_best(best, sh.best);
        if (t == 0) s.work->best[m][c] = best;
    }
    if (!last_to_arrive(&s.work->arrived[m], gridDim.x, &sh.flag)) return;

    // ---- this block came last in its row ----
    best = nothing();
#pragma unroll 1
    for (int i = t; i < ctas && !all_listed; i += static_cast<int>(blockDim.x)) {
        const Best b = s.work->best[m][i];
        if (beats(b, best)) best = b;
    }
    bool accept = false;
    if constexpr (kFull) {
        if (sampling && cut.s < kBins && !r.wide) {
            const Entry first = s.work->list[m][t];  // a short list is loaded together with its length
            int n = static_cast<int>(s.work->listed[m]);
            auto race = [&](float l, int id) {
                if (ratio && in_draft_list(s, m, id)) return;
                const Best b{fmaf(l, p.inv_t, race_noise(p.seed, purpose, pos, id)), id};
                if (beats(b, best)) best = b;
            };
            if (n <= kListCap) {
                if (t < n) sh.entry[t] = first;
#pragma unroll 1
                for (int i = t + static_cast<int>(blockDim.x); i < n; i += static_cast<int>(blockDim.x)) sh.entry[i] = s.work->list[m][i];
            } else if constexpr (kTop) {  // (the other pipeline never lists more, see plan_row)
                const Entry* list = s.work->list[m];
                const u64 from = number_of_kth(p.top_k, kListCap, rank_number(order_key(cut.top), 0, s.id_bits), span_bits(cut.top, r.floor, p.inv_t, s.id_bits), reinterpret_cast<std::uint32_t*>(sh.entry), sh.slots,
                                               [&](auto&& f) { each_entry(list, n, [&](const Entry& e) { f(rank_number(e.key, e.id, s.id_bits)); }); });
                if (t == 0) sh.slots[0] = 0;
                __syncthreads();
                each_entry(list, n, [&](const Entry& e) {
                    if (rank_number(e.key, e.id, s.id_bits) >= from) sh.entry[atomicAdd(&sh.slots[0], 1)] = e;
                });
                __syncthreads();
                n = sh.slots[0];
            }
            __syncthreads();
            if (n <= kShortList) {
                if (cut_short_list<kTop>(r, p, n, ratio, cut, sh)) race(key_value(sh.entry[t].key), sh.entry[t].id);
            } else {
                cut_from_list<kTop>(r, p, n, cut, sh);
#pragma unroll 1
                for (int i = t; i < n; i += static_cast<int>(blockDim.x)) {
                    const float l = key_value(sh.entry[i].key);
                    if (cut.keeps(l, sh.entry[i].id)) race(l, sh.entry[i].id);
                }
            }
        }        if (ratio) {
            // From here on values are ln(probability) + noise. ln p = -drop - ln(total / 2^39).
            const float log_total = logf(static_cast<float>(cut.total)) - 39.0f * 0.693147180559945f;
            const float per_unit = 549755813888.0f / static_cast<float>(cut.total);
            best = block_best(best, sh.best);
            if (best.id >= 0) best.v = best.v - fmaf(cut.top, p.inv_t, log_total);
            if (t < 2) sh.found[t] = 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int i = t; i < s.draft.width; i += static_cast<int>(blockDim.x)) {
                const int id = s.draft.ids[m * s.draft.width + i];
                if (id < 0) continue;
                const float qi = s.draft.p[m * s.draft.width + i], l = q(row[id], id);
                const float pi = cut.keeps(l, id) ? expf((l - cut.top) * p.inv_t) * per_unit : 0.0f;
                if (id == draft) {
                    sh.found[0] = pi;
                    sh.found[1] = qi;
                }
                if (pi > qi) {
                    const Best b{logf(pi - qi) + race_noise(p.seed, purpose, pos, id), id};
                    if (beats(b, best)) best = b;
                }
            }
            __syncthreads();
            const uint4 w = philox(make_uint4(0u, static_cast<std::uint32_t>(pos), static_cast<std::uint32_t>(Purpose::kAccept), 0u), p.seed);
            const double u = (static_cast<double>(w.x) + (static_cast<double>(w.y) + 0.5) * 2.3283064365386963e-10) * 2.3283064365386963e-10;
            accept = u * static_cast<double>(sh.found[1]) < static_cast<double>(sh.found[0]);
        }
    }
    best = block_best(best, sh.best);
    const RowResult mine = ratio ? RowResult{accept, accept || best.id < 0 ? draft : best.id} : RowResult{draft >= 0 && best.id == draft, best.id};
    if (t == 0) s.work->result[m] = mine;
    if (gridDim.y > 1u && !last_to_arrive(&s.work->rows_done, gridDim.y, &sh.flag)) return;

    // ---- this block came last of all ----
    if (s.picks != nullptr) {
        if (t < s.M) s.picks[t] = s.work->result[t].token;
        return;
    }
    if (t == 0) sh.token = commit(s, p, mine);
    __syncthreads();
    if (s.embed.table != nullptr) embed_words(s.embed, sh.token, 0, t, static_cast<int>(blockDim.x));
}
template <Pipeline kPipe>
__global__ void pick_kernel(Loop s) {
    __shared__ PickShared<kPipe> sh;
    pick_body<kPipe>(s, sh);
}
template <Pipeline kPipe>
__global__ void __maxnreg__(64) pick_kernel_64(Loop s) {
    __shared__ PickShared<kPipe> sh;
    pick_body<kPipe>(s, sh);
}

// Fills last_pos from the first `count` entries of tokens, after a prompt. last_pos must hold -1 everywhere (cudaMemsetAsync with 0xFF).
template <int kUnused>
__global__ void index_tokens_kernel(const std::int32_t* tokens, int count, std::int32_t* last_pos) {
    enter_block();
#pragma unroll 1
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < count; i += static_cast<int>(gridDim.x * blockDim.x)) {
        if (tokens[i] >= 0) atomicMax(&last_pos[tokens[i]], i);
    }
}

// ============================================================================
// Host side
// ============================================================================
// Measured on an RTX 5090 (BW_BIG) and an RTX 5070 (BW_SMALL) with 248,320 and 262,144 tokens. BW_MID was not measured and takes the values of BW_BIG.
inline Config default_config(const Card& card, int V, int M) {
    Config c;
    if (M > 1) {
        c.per_cta = 4096;
        c.threads = card.tier != Tier::BW_SMALL && M <= 4 ? 256 : 128;
    }
    while ((V + c.per_cta - 1) / c.per_cta > kMaxCtas && c.per_cta < kMaxPerCta) c.per_cta *= 2;
    c.regs64 = card.tier == Tier::BW_SMALL && M == 1;  // elsewhere the free build is as fast or up to 5% faster (bench_regs)
    return c;
}
// Blocks that all run at the same time and wait for each other.
template <typename... KArgs, typename... Args>
inline cudaError_t launch_together(void (*kernel)(KArgs...), dim3 grid, dim3 block, cudaStream_t stream, bool pdl, Args... args) {
    cudaLaunchAttribute attr[2]{};
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 2 : 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

inline cudaError_t launch_tail(Loop s, Pipeline pipe, const Config& c, cudaStream_t stream, bool pdl) {
    if (s.M < 1 || s.M > kMaxRows || s.V < 4 || s.V % 4 != 0 || !s.logits || !s.params || !s.state || !s.work) return cudaErrorInvalidValue;
    if ((c.threads != 128 && c.threads != 256) || c.per_cta < 128 || c.per_cta > kMaxPerCta || c.per_cta % 128 != 0) return cudaErrorInvalidConfiguration;
    if (s.draft.width < 0 || s.draft.width > kMaxDraftWidth || (s.embed.table && (!s.embed.x || s.embed.K % 32 != 0 || s.embed.streams < 1))) return cudaErrorInvalidValue;
    s.per_cta = c.per_cta;
    if (pipe == Pipeline::kTop) {  // its list has room for 256 blocks per row; the result does not depend on this
        while ((s.V + s.per_cta - 1) / s.per_cta > 256 && s.per_cta < kMaxPerCta) s.per_cta *= 2;
    }
    s.id_bits = 2;
    while ((1 << s.id_bits) < s.V) ++s.id_bits;
    if (s.id_bits > 24) return cudaErrorInvalidValue;
    const bool first = pdl && c.link_first;
    const int ctas = (s.V + s.per_cta - 1) / s.per_cta;
    if (ctas > (pipe == Pipeline::kTop ? 256 : kMaxCtas)) return cudaErrorInvalidConfiguration;
    s.share = (kBins + ctas - 1) / ctas;
    const dim3 grid(static_cast<unsigned>(ctas), static_cast<unsigned>(s.M)), block(static_cast<unsigned>(c.threads));
    if (pipe == Pipeline::kTop) {
        if (ctas * (c.threads / 32) > 8 * kMaxCtas) return cudaErrorInvalidConfiguration;
        const cudaError_t e = launch(floor_kernel<0>, grid, block, 0, stream, first, s);
        return e != cudaSuccess ? e : launch(c.regs64 ? pick_kernel_64<Pipeline::kTop> : pick_kernel<Pipeline::kTop>, grid, block, 0, stream, pdl, s);
    }
    if (pipe == Pipeline::kFull) {
        cudaError_t e = launch(max_kernel<0>, grid, block, 0, stream, first, s);
        if (e == cudaSuccess) e = launch(histogram_kernel<0>, grid, block, 0, stream, pdl, s);
        int device = 0, sms = 0;
        if (e == cudaSuccess) e = cudaGetDevice(&device);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        // About 2048 tokens per block, at least one block per row, and as many as can be on the card at the same time.
        int per_sm = 0;
        if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, search_kernel<0>, 256, 0);
        const int search = min(min(per_sm, 4) * sms, max(8, static_cast<int>((static_cast<long long>(s.V) * s.M + 2047) / 2048)));
        if (e == cudaSuccess) e = launch_together(search_kernel<0>, dim3(static_cast<unsigned>(search)), dim3(256), stream, pdl, s);
        if (e != cudaSuccess) return e;
        return launch(c.regs64 ? pick_kernel_64<Pipeline::kFull> : pick_kernel<Pipeline::kFull>, grid, block, 0, stream, pdl, s);
    }
    return launch(pick_kernel<Pipeline::kPlain>, grid, block, 0, stream, first, s);
}

inline cudaError_t launch_index_tokens(const std::int32_t* tokens, int count, std::int32_t* last_pos, int V, cudaStream_t stream) {
    if (!tokens || !last_pos || count < 0) return cudaErrorInvalidValue;
    const cudaError_t e = cudaMemsetAsync(last_pos, 0xFF, static_cast<std::size_t>(V) * 4, stream);
    return e != cudaSuccess ? e : launch(index_tokens_kernel<0>, dim3(64), dim3(256), 0, stream, false, tokens, count, last_pos);
}

inline cudaError_t launch_embed(const Embed& e, const StepState* state, int M, cudaStream_t stream, bool pdl) {
    if (!e.table || !e.x || !state || M < 1 || M > kMaxRows || e.K < 32 || e.K % 32 != 0 || e.streams < 1) return cudaErrorInvalidValue;
    return launch(embed_kernel<0>, dim3(static_cast<unsigned>((e.K / 4 + 255) / 256), static_cast<unsigned>(M)), dim3(256), 0, stream, pdl, e, state);
}

}  // namespace strata::cuda::sm120_v3::loop
