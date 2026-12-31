#pragma once
// ngram_fetch_sm120.cuh — n-gram lookup for NVIDIA Blackwell: hashes the last tokens on the GPU and brings the table rows they select into VRAM.
//
//   fetch_kernel   hash -> read the rows -> decode to FP32 (-> RMS norm per row) -> e[token][layer][heads * dim]
//                  Source::kTable   the kernel reads the rows itself: table in mapped pinned memory, in registered file pages or in VRAM
//                  Source::kStaged  waits for a host thread that has gathered the rows (RowServer), for tables that cannot be pinned
//   post_kernel    hash -> row numbers into pinned memory: the doorbell for RowServer
//
// USAGE
//   HashSpec h;
//   make_hash(&h, n, heads_per_n, layers, multipliers, primes, offsets, pad, eos, token_map, map_size);        // CHECK THE RESULT: the sizes come from a file
//   FetchArgs f{};  f.hash = h;  f.table = table;  f.table_rows = rows;  f.step = step_state;  f.e = e;  f.M = M;    // rows: what the file really holds
//   launch_fetch(RowFmt::BF16_128, f, stream, pdl);                            // Qwen4: e[M][2048], 16 rows of 128
//
// DO NOT SHIP THE HOST THREAD (RowServer, Source::kStaged) WITHOUT A COMMIT KERNEL THAT READS fault_word(): see below. Tested with launch_tail()
// of step_loop_sm120.cuh, Loop::fault = fault_word(). Source::kTable needs none of this.
// WITH THE HOST THREAD A STEP CAN GO WRONG: the thread is late, or it cannot read a row. The GPU cannot wait for ever, so it goes on, and that
// step and all steps behind it compute WRONG TOKENS. Nothing else reports it. Therefore, for every token that arrives on the host:
//   if (!server.may_release(position of the token)) { do not show it; do not queue more steps; go the way back }
// and WHILE WAITING for a token look at server.fault().step as well: a commit kernel that stops at a fault hands out no more tokens, so a loop that only
// waits for the next one waits for ever.
// The fault is in host memory before any token of the bad step can be (the fetch kernel writes it, with a system fence, before it ends).
//   server.fault()        first bad step: its number, the absolute position of its row 0, the reason. step == 0: none. It stays until recover()
//   server.fault_word()   the same in device memory, 0 = no fault. Give it to
//                           * MixArgs::fault (ngram_qwen4_sm120.cuh): the convolution ring is not written any more, so it keeps the state in front of the bad step
//                           * the kernel that commits a step: with a fault it must keep the position, set advance = 0 and hand out no token. Then every other
//                             state of the model stays in front of the bad step as well, however many steps are queued
// THE WAY BACK  1. pos = server.fault().pos   2. server.recover(stream): waits for the stream and the host thread, clears both records
//   3. step state: position pos, advance 0, done 0, input token = the token at pos, which is good. Drafts again as usual   4. go on.
//   The embedding of that token has to be there again too, because layers overwrite their input: launch_tail() does it if Loop::embed is set. Whoever embeds
//   in another way has to repeat it before step 4.
//   If the commit kernel does NOT look at fault_word(), state that is not indexed by position (linear attention) has moved on: read the text again from
//   the start instead of step 3. After a bad step the fetch kernels do not wait any more; their rows are zeros.
//
// Tokens: with f.tokens == nullptr (M <= 8) the ids come from the window inside the step state: int32 word 8 + 4 + m is the input token of row m,
// the words in front of it are the tokens before, -1 = before the start of the text. Otherwise from f.tokens, flat by absolute position, and int32 word 0
// of the step state is the position of row 0. Both are read after the PDL wait, so one captured graph can run step after step.
//
// HASH, 64-bit integers: c0 = map[token], c1 = map[the token before], ...;  h_n = c0 * m0 xor ... xor c(n-1) * m(n-1);  row = offset + h_n mod prime.
//   * before the start: the id `pad` (then mapped)
//   * eos >= 0: an end-of-text token among the earlier ones hides itself and everything before it; the hidden ids become `pad`. The current token stays.
//   * h is a signed number and the remainder is never negative, as in PyTorch. This only matters for products of 2^63 and more.
// The remainder needs no division (a division by a runtime value compiles to F2I): q = mulhi(h, floor(2^64 / p)) is the quotient or one less.

#include "sm120_common.cuh"

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace strata::cuda::sm120_v3::ngram {

constexpr int kMaxOrder = 4;    // longest n-gram
constexpr int kMaxLayers = 4;   // hash layers per launch
constexpr int kMaxHeads = 64;   // rows per token and launch, all layers together
constexpr int kLayerHeads = 24; // rows per token and layer
constexpr int kStepWindow = 8;  // int32 word of the step state where its token window starts; the window starts 4 tokens before row 0

struct HashSpec {
    int order, per_order, layers, heads;  // heads: of one layer = (order - 1) * per_order
    std::int32_t pad, eos;                // eos < 0: no such rule
    const std::int32_t* token_map;        // device memory, or nullptr
    std::uint64_t mult[kMaxLayers][kMaxOrder];
    std::uint64_t magic[kMaxHeads], offset[kMaxHeads];
    std::uint32_t prime[kMaxHeads], wrap[kMaxHeads];  // wrap = 2^64 mod prime
    std::uint64_t rows_needed;                        // largest offset + prime: the table must have at least that many rows
};

// Everything here may come from a file, so nothing is used before it is checked. false: a size, a prime or an offset that these kernels cannot take.
inline bool valid(const HashSpec& h) {
    if (h.order < 2 || h.order > kMaxOrder || h.layers < 1 || h.layers > kMaxLayers || h.per_order < 1 || h.per_order > kLayerHeads) return false;
    if (h.heads != (h.order - 1) * h.per_order || h.heads > kLayerHeads || h.layers * h.heads > kMaxHeads) return false;
    std::uint64_t need = 0;
    for (int i = 0; i < h.layers * h.heads; ++i) {
        if (h.prime[i] < 3 || (h.prime[i] & 1u) == 0 || h.prime[i] >= (1u << 31) || h.offset[i] >= (1ULL << 32)) return false;
        const std::uint64_t end = h.offset[i] + h.prime[i];
        need = end > need ? end : need;
    }
    return need == h.rows_needed && need <= (1ULL << 32);  // row numbers have 32 bits
}
// multipliers [layers][order], primes and offsets [layers][heads], heads = (order - 1) * per_order. map_size: entries of token_map = size of the vocabulary;
// every token id of the text has to be below it. On an error *out is empty, and every launch with it is refused.
inline cudaError_t make_hash(HashSpec* out, int order, int per_order, int layers, const std::vector<std::uint64_t>& multipliers, const std::vector<std::uint32_t>& primes,
                             const std::vector<std::uint64_t>& offsets, std::int32_t pad, std::int32_t eos, const std::int32_t* token_map, std::size_t map_size) {
    *out = HashSpec{};
    if (order < 2 || order > kMaxOrder || layers < 1 || layers > kMaxLayers || per_order < 1 || per_order > kLayerHeads) return cudaErrorInvalidValue;
    const int heads = (order - 1) * per_order, all = layers * heads;
    if (heads > kLayerHeads || all > kMaxHeads || pad < 0 || (token_map && static_cast<std::size_t>(pad) >= map_size)) return cudaErrorInvalidValue;
    if (multipliers.size() != static_cast<std::size_t>(layers * order) || primes.size() != static_cast<std::size_t>(all) || offsets.size() != static_cast<std::size_t>(all)) return cudaErrorInvalidValue;
    HashSpec& h = *out;
    h.order = order;
    h.per_order = per_order;
    h.layers = layers;
    h.heads = heads;
    h.pad = pad;
    h.eos = eos;
    h.token_map = token_map;
    for (int l = 0; l < layers; ++l)
        for (int i = 0; i < order; ++i) h.mult[l][i] = multipliers[static_cast<std::size_t>(l * order + i)];
    for (int i = 0; i < all; ++i) {
        const std::uint64_t p = primes[static_cast<std::size_t>(i)], at = offsets[static_cast<std::size_t>(i)];
        if (p < 3 || (p & 1u) == 0 || p >= (1ULL << 31) || at >= (1ULL << 32)) {
            h = HashSpec{};
            return cudaErrorInvalidValue;
        }
        h.prime[i] = static_cast<std::uint32_t>(p);
        h.offset[i] = at;
        h.magic[i] = ~0ULL / p;  // floor((2^64 - 1) / p) = floor(2^64 / p), because p does not divide 2^64
        h.wrap[i] = static_cast<std::uint32_t>((~0ULL % p + 1) % p);
        h.rows_needed = at + p > h.rows_needed ? at + p : h.rows_needed;
    }
    if (valid(h)) return cudaSuccess;
    h = HashSpec{};
    return cudaErrorInvalidValue;
}

// A move the optimiser cannot see through. ptxas 12.8 can widen 32-bit additions to 64 bits and then reuse a register too early (found by Task 25d in another
// kernel). The kernels of this file were right without it in 2196 runs per card, all but the one for Q8_0 rows of 96, which never ran without it. It is here
// because this code may be inlined into other kernels.
// Whoever does that should compare the row numbers with the host again.
__device__ __forceinline__ std::uint32_t hidden(std::uint32_t v) {
    std::uint32_t r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ std::uint32_t mod_prime(std::uint64_t h, std::uint32_t p, std::uint64_t magic, std::uint32_t wrap) {
    const std::uint64_t q = __umul64hi(h, magic);
    std::uint32_t r = hidden(static_cast<std::uint32_t>(h)) - hidden(static_cast<std::uint32_t>(q)) * p;  // below 2 p < 2^32, so the low words are enough
    r = r >= p ? r - p : r;
    if (static_cast<std::int64_t>(h) < 0) r = r >= wrap ? r - wrap : r + p - wrap;  // h stands for h - 2^64
    return r;
}

// The ids that row m of the step hashes, after the rules for the start and for end-of-text tokens and after the map.
__device__ __forceinline__ void context_ids(const HashSpec& h, const std::int32_t* step, const std::int32_t* tokens, int m, std::uint64_t* c) {
    const std::int32_t* at = tokens ? tokens + step[0] + m : step + kStepWindow + 4 + m;
    const std::int32_t before = tokens ? step[0] + m : 4 + m;  // that many ids can be read in front of this one
    bool hidden = false;
#pragma unroll
    for (int i = 0; i < kMaxOrder; ++i) {
        std::int32_t id = h.pad;
        if (i < h.order) {
            if (i == 0) {
                id = at[0] < 0 ? h.pad : at[0];  // a row without a draft holds -1. Its result is never used, but token_map[-1] must not be read
            } else {
                const std::int32_t v = i <= before ? at[-i] : -1;
                hidden = hidden || v < 0 || (h.eos >= 0 && v == h.eos);
                id = hidden ? h.pad : v;
            }
            if (h.token_map) id = h.token_map[id];
        }
        c[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(id));
    }
}
__device__ __forceinline__ std::uint64_t row_of(const HashSpec& h, const std::uint64_t* c, int layer, int head) {
    std::uint64_t v = c[0] * h.mult[layer][0] ^ c[1] * h.mult[layer][1];
#pragma unroll
    for (int i = 2; i < kMaxOrder; ++i)
        if (head >= (i - 1) * h.per_order) v ^= c[i] * h.mult[layer][i];
    const int k = layer * h.heads + head;
    return h.offset[k] + mod_prime(v, h.prime[k], h.magic[k], h.wrap[k]);
}

// ============================================================================
// Rows
// ============================================================================
enum class RowFmt : unsigned char { BF16_128, Q8_0_128, FP8_96, Q8_0_96 };  // values per row; rows of 96 are normalised (RMS) while they are decoded

template <RowFmt F> struct RowTraits;
template <> struct RowTraits<RowFmt::BF16_128> { static constexpr int kDim = 128, kBytes = 256, kWord = 16; };
template <> struct RowTraits<RowFmt::Q8_0_128> { static constexpr int kDim = 128, kBytes = 136, kWord = 8; };  // rows are only 8-byte aligned
template <> struct RowTraits<RowFmt::FP8_96> { static constexpr int kDim = 96, kBytes = 96, kWord = 16; };
template <> struct RowTraits<RowFmt::Q8_0_96> { static constexpr int kDim = 96, kBytes = 102, kWord = 2; };  // rows are only 2-byte aligned
inline int row_bytes(RowFmt f) { return f == RowFmt::BF16_128 ? 256 : f == RowFmt::Q8_0_128 ? 136 : f == RowFmt::Q8_0_96 ? 102 : 96; }
inline int row_dim(RowFmt f) { return f == RowFmt::FP8_96 || f == RowFmt::Q8_0_96 ? 96 : 128; }

enum class Source : unsigned char { kTable, kStaged };

enum class RowError : std::uint32_t { kNone = 0, kLate = 1, kUnreadable = 2 };
struct RowFault {
    std::uint32_t step = 0;  // number of the first bad step, counted from 1 by the doorbell kernel; 0: no fault
    std::int32_t pos = 0;    // absolute position of its row 0: tokens up to and including this position are good
    RowError why = RowError::kNone;
};
struct alignas(64) Doorbell {  // pinned memory
    volatile std::uint64_t asked;      // written by the GPU, after the row numbers: step << 32 | rows
    std::uint32_t count, row_bytes;    // most rows per step, and their size: launches that do not fit are refused
    alignas(64) volatile std::uint64_t answered;  // written by the host, after the rows: step << 32 | RowError
    alignas(64) volatile std::uint32_t bad_step;  // the RowFault, written by the GPU; bad_step last
    volatile std::int32_t bad_pos;
    volatile std::uint32_t bad_why;
};
struct alignas(16) BellState {  // the same in device memory
    std::uint32_t posts;        // steps so far
    std::uint32_t bad_step;     // fault_word()
    std::int32_t bad_pos;
    std::uint32_t bad_why;
    std::uint32_t rows;         // of the last step
};

struct FetchArgs {
    HashSpec hash;
    const std::uint8_t* table;    // kTable: row 0. kStaged: the staging area, row (m, layer, head) at (m * layers * heads + layer * heads + head) * row bytes
    std::uint64_t table_rows;     // rows that the table really has. A launch whose hash could reach beyond them is refused
    const std::int32_t* step;     // the step state
    const std::int32_t* tokens;   // nullptr: use the window of the step state
    const float* row_norm;        // rows of 96: weights [layers][heads][96] of the norm; nullptr: none
    float* e;                     // [M][layers][heads * dim]; BF16 rows: may be nullptr if raw is set
    std::uint8_t* raw;            // optional, BF16 rows only: the rows as they are, [M][layers][heads * 256 bytes], for ngram_prompt_sm120.cuh
    std::uint32_t* rows;          // optional [M][layers][heads]: the row numbers
    float eps;                    // of the norm
    int M;
    bool by_layer;                // e[layers][M][heads * dim] instead: then the rows of one layer are the x of one product
    Doorbell* bell;               // kStaged and post_kernel
    BellState* bell_state;
    std::uint32_t* bell_rows;     // pinned memory [M][layers][heads]
    unsigned long long limit_clocks;
    bool pdl;
};

// First action of a kernel: warp 0 of every block waits, fences and triggers before any load of its own, the other warps wait.
__device__ __forceinline__ void enter(bool pdl) {
    if (!pdl) {
        pdl_trigger();
        pdl_wait();
    } else if (threadIdx.y * blockDim.x + threadIdx.x < 32) {
        pdl_wait_fence_trigger();
    } else {
        pdl_wait();
    }
}
__device__ __forceinline__ float bf16_value(std::uint32_t low16) { return __uint_as_float(low16 << 16); }
// E4M3 without its two NaN codes: exponent and mantissa moved into FP32 are the value times 2^-120, also for the subnormal ones.
__device__ __forceinline__ float fp8_value(std::uint32_t b) {
    const float a = __uint_as_float((b & 0x7Fu) << 20) * 1.329227995784916e36f;  // 2^120
    return __uint_as_float(__float_as_uint(a) | (b & 0x80u) << 24);
}

// Block: x = the words of a row, y = the heads of a layer. Grid: x = layer, y = token. Every thread hashes for itself, which costs nothing next to the read.
template <RowFmt F, Source S>
__global__ void fetch_kernel(FetchArgs a) {
    using T = RowTraits<F>;
    constexpr int kWords = T::kBytes / T::kWord;
    __shared__ std::uint64_t raw[(kLayerHeads * T::kBytes + 7) / 8];
    __shared__ float part[kLayerHeads][8];
    __shared__ bool bad;
    enter(a.pdl);
    const int word = threadIdx.x, head = threadIdx.y, layer = blockIdx.x, m = blockIdx.y, heads = blockDim.y;
    const int index = (m * gridDim.x + layer) * heads + head;
    if (S == Source::kTable || (a.rows && word == 0)) {
        std::uint64_t c[kMaxOrder];
        context_ids(a.hash, a.step, a.tokens, m, c);
        const std::uint64_t row = row_of(a.hash, c, layer, head);
        if (S == Source::kTable) {
            const std::uint8_t* p = a.table + row * T::kBytes + word * T::kWord;
            if constexpr (T::kWord == 16) reinterpret_cast<uint4*>(raw)[head * kWords + word] = *reinterpret_cast<const uint4*>(p);
            else if constexpr (T::kWord == 8) raw[head * kWords + word] = *reinterpret_cast<const std::uint64_t*>(p);
            else reinterpret_cast<std::uint16_t*>(raw)[head * kWords + word] = *reinterpret_cast<const std::uint16_t*>(p);
        }
        if (a.rows && word == 0) a.rows[index] = static_cast<std::uint32_t>(row);
    }
    if constexpr (S == Source::kStaged) {
        if (word == 0 && head == 0) {
            volatile std::uint32_t* first_bad = &a.bell_state->bad_step;
            const std::uint32_t want = a.bell_state->posts;
            RowError why = a.bell_state->rows < static_cast<std::uint32_t>(gridDim.x * gridDim.y * heads) ? RowError::kUnreadable : RowError::kNone;  // never asked for
            const long long t0 = clock64();
            while (*first_bad == 0 && why == RowError::kNone) {
                const std::uint64_t seen = a.bell->answered;
                if (static_cast<std::int32_t>(static_cast<std::uint32_t>(seen >> 32) - want) >= 0) {
                    why = static_cast<RowError>(static_cast<std::uint32_t>(seen));
                    break;
                }
                if (static_cast<unsigned long long>(clock64() - t0) > a.limit_clocks) {
                    why = RowError::kLate;
                    break;
                }
            }
            if (why != RowError::kNone && atomicCAS(&a.bell_state->bad_step, 0u, want) == 0u) {  // the first block that notices records the fault
                a.bell_state->bad_pos = a.step[0];
                a.bell_state->bad_why = static_cast<std::uint32_t>(why);
                a.bell->bad_pos = a.step[0];
                a.bell->bad_why = static_cast<std::uint32_t>(why);
                __threadfence_system();
                a.bell->bad_step = want;
                __threadfence_system();
            }
            bad = why != RowError::kNone || *first_bad != 0;
        }
        __syncthreads();  // the reads below come after the answer was seen
        const std::uint8_t* p = a.table + static_cast<std::size_t>(index) * T::kBytes + word * T::kWord;
        if constexpr (T::kWord == 16) reinterpret_cast<uint4*>(raw)[head * kWords + word] = __ldcv(reinterpret_cast<const uint4*>(p));
        else if constexpr (T::kWord == 8) raw[head * kWords + word] = __ldcv(reinterpret_cast<const unsigned long long*>(p));
        else reinterpret_cast<std::uint16_t*>(raw)[head * kWords + word] = __ldcv(reinterpret_cast<const unsigned short*>(p));
        if (bad) {  // finite numbers, so that nothing behind this kernel runs into a NaN; the step is lost anyway
            if constexpr (T::kWord == 16) reinterpret_cast<uint4*>(raw)[head * kWords + word] = make_uint4(0u, 0u, 0u, 0u);
            else if constexpr (T::kWord == 8) raw[head * kWords + word] = 0;
            else reinterpret_cast<std::uint16_t*>(raw)[head * kWords + word] = 0;
        }
    }
    __syncthreads();

    float* e = a.e + static_cast<std::size_t>(a.by_layer ? (layer * a.M + m) * heads + head : index) * T::kDim;
    if constexpr (F == RowFmt::BF16_128) {
        const uint4 v = reinterpret_cast<const uint4*>(raw)[head * kWords + word];
        if (a.raw) reinterpret_cast<uint4*>(a.raw)[index * kWords + word] = v;
        if (a.e) {
            float4* to = reinterpret_cast<float4*>(e + 8 * word);
            to[0] = make_float4(bf16_value(v.x), bf16_value(v.x >> 16), bf16_value(v.y), bf16_value(v.y >> 16));
            to[1] = make_float4(bf16_value(v.z), bf16_value(v.z >> 16), bf16_value(v.w), bf16_value(v.w >> 16));
        }
    } else if constexpr (F == RowFmt::Q8_0_128) {
        const std::uint8_t* r = reinterpret_cast<const std::uint8_t*>(raw) + head * T::kBytes;
        if (word < 16) {
            const std::uint8_t* b = r + 34 * (word >> 2);
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
#pragma unroll
            for (int i = 0; i < 8; ++i) e[8 * word + i] = d * static_cast<float>(static_cast<int>(reinterpret_cast<const signed char*>(b)[2 + 8 * (word & 3) + i]));
        }
    } else {
        constexpr int kParts = T::kDim / 16;  // threads word = 0 .. 5 hold 16 values each
        const bool active = word < kParts;
        float x[16], sum = 0.0f;
        if (active) {
            const std::uint8_t* r = reinterpret_cast<const std::uint8_t*>(raw) + head * T::kBytes;
            if constexpr (F == RowFmt::FP8_96) {
                const std::uint32_t* v = reinterpret_cast<const std::uint32_t*>(r) + 4 * word;
#pragma unroll
                for (int i = 0; i < 16; ++i) x[i] = fp8_value(v[i >> 2] >> (8 * (i & 3)));
            } else {
                const std::uint8_t* b = r + 34 * (word >> 1);
                const float d = __half2float(*reinterpret_cast<const __half*>(b));
#pragma unroll
                for (int i = 0; i < 16; ++i) x[i] = d * static_cast<float>(static_cast<int>(reinterpret_cast<const signed char*>(b)[2 + 16 * (word & 1) + i]));
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) sum = fmaf(x[i], x[i], sum);
            part[head][word] = sum;
        }
        __syncthreads();
        if (!active) return;
        sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kParts; ++i) sum += part[head][i];
        const float s = 1.0f / sqrtf(sum * (1.0f / T::kDim) + a.eps);
        const float* w = a.row_norm ? a.row_norm + ((layer * heads + head) * T::kDim + 16 * word) : nullptr;
#pragma unroll
        for (int i = 0; i < 16; ++i) e[16 * word + i] = x[i] * s * (w ? w[i] : 1.0f);
    }
}

// Writes the row numbers of all M tokens into pinned memory and rings. One block, one thread per row.
template <int = 0>
__global__ void post_kernel(FetchArgs a) {
    enter(a.pdl);
    if (a.bell_state->bad_step != 0) return;  // the host thread gets no more work until recover()
    const int all = a.hash.layers * a.hash.heads;  // rows per token = blockDim.x
    std::uint64_t c[kMaxOrder];
    context_ids(a.hash, a.step, a.tokens, threadIdx.y, c);
    int layer = 0, head = threadIdx.x;
#pragma unroll
    for (int i = 1; i < kMaxLayers; ++i) {
        if (head >= a.hash.heads) {
            head -= a.hash.heads;
            ++layer;
        }
    }
    a.bell_rows[threadIdx.y * all + threadIdx.x] = static_cast<std::uint32_t>(row_of(a.hash, c, layer, head));
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const std::uint32_t n = a.bell_state->posts + 1 == 0 ? 1 : a.bell_state->posts + 1;  // 0 means "no step"
        a.bell_state->posts = n;
        a.bell_state->rows = blockDim.x * blockDim.y;
        __threadfence_system();
        a.bell->asked = static_cast<std::uint64_t>(n) << 32 | static_cast<std::uint32_t>(blockDim.x * blockDim.y);
    }
}

// Does the server behind this doorbell have room for the rows of the launch?
inline bool fits(const FetchArgs& a) { return static_cast<std::uint64_t>(a.M) * static_cast<std::uint64_t>(a.hash.layers * a.hash.heads) <= a.bell->count; }

template <Source S>
inline cudaError_t launch_fetch_from(RowFmt f, FetchArgs a, cudaStream_t s, bool pdl) {
    if (!valid(a.hash) || a.hash.rows_needed > a.table_rows || a.M < 1 || !a.step || !a.table || (!a.e && !(a.raw && f == RowFmt::BF16_128)) || (a.raw && f != RowFmt::BF16_128) || (!a.tokens && a.M > 8)) return cudaErrorInvalidValue;
    a.pdl = pdl;
    const unsigned words = f == RowFmt::BF16_128 ? 16 : f == RowFmt::Q8_0_128 ? 17 : f == RowFmt::Q8_0_96 ? 51 : 6;
    if (words * a.hash.heads > 1024) return cudaErrorInvalidValue;
    if (S == Source::kStaged && (!a.bell || !a.bell_state || a.bell->row_bytes != static_cast<std::uint32_t>(row_bytes(f)) || !fits(a))) return cudaErrorInvalidValue;
    return launch(f == RowFmt::BF16_128 ? fetch_kernel<RowFmt::BF16_128, S> : f == RowFmt::Q8_0_128 ? fetch_kernel<RowFmt::Q8_0_128, S>
                  : f == RowFmt::Q8_0_96 ? fetch_kernel<RowFmt::Q8_0_96, S> : fetch_kernel<RowFmt::FP8_96, S>,
                  dim3(a.hash.layers, a.M), dim3(words, a.hash.heads), 0, s, pdl, a);
}
inline cudaError_t launch_fetch(RowFmt f, const FetchArgs& a, cudaStream_t s, bool pdl) { return launch_fetch_from<Source::kTable>(f, a, s, pdl); }
inline cudaError_t launch_post(FetchArgs a, cudaStream_t s, bool pdl) {
    if (!valid(a.hash) || a.hash.rows_needed > a.table_rows || a.M < 1 || a.M > 8 || !a.step || !a.bell || !a.bell_rows || !a.bell_state || !fits(a)) return cudaErrorInvalidValue;
    a.pdl = pdl;
    return launch(post_kernel<>, dim3(1), dim3(a.hash.layers * a.hash.heads, a.M), 0, s, pdl, a);
}

// ============================================================================
// Host thread that gathers rows from memory that is not pinned (a mapped file)
// ============================================================================
// Copies one row of the table to the address given; false if it cannot.
using RowReader = std::function<bool(std::uint64_t row, std::uint8_t* to)>;

class RowServer {
  public:
    ~RowServer() { stop(); }
    // max_rows: M * layers * heads of the largest step; smaller steps may use the same server. table_rows: rows that the table really has.
    // table: host address of row 0. file_backed: ask the system to read all missing pages at the same time before the first one is touched.
    cudaError_t start(const std::uint8_t* table, std::uint64_t table_rows, int row_bytes, int max_rows, bool file_backed) {
        if (!table || worker_.joinable()) return cudaErrorInvalidValue;
        table_ = table;
        file_ = file_backed;
        reader_ = nullptr;
        return begin(table_rows, row_bytes, max_rows);
    }
    // The same with any other source of rows, for example PinnedTable::reader() (ngram_table_sm120.cuh).
    cudaError_t start(RowReader reader, std::uint64_t table_rows, int row_bytes, int max_rows) {
        if (!reader || worker_.joinable()) return cudaErrorInvalidValue;
        table_ = nullptr;
        file_ = false;
        reader_ = std::move(reader);
        return begin(table_rows, row_bytes, max_rows);
    }
    // The first bad step, see WITH THE HOST THREAD at the top.
    RowFault fault() const {
        RowFault f;
        if (!bell_) return f;
        f.step = bell_->bad_step;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (f.step != 0) {
            f.pos = bell_->bad_pos;
            f.why = static_cast<RowError>(bell_->bad_why);
        }
        return f;
    }
    // Ask this for every token AFTER it has arrived on the host and BEFORE it is shown. position: where the token stands in the text. The token at the
    // position of a bad step was its input and is good, everything behind it is not.
    bool may_release(std::int64_t position) const {
        const RowFault f = fault();
        return f.step == 0 || position <= f.pos;
    }
    const std::uint32_t* fault_word() const { return &state_->bad_step; }  // device memory
    // No graph may be queued on another stream. cudaErrorNotReady: the host thread is still busy with the old request; call it again.
    cudaError_t recover(cudaStream_t s, int wait_ms = 5000) {
        if (!bell_) return cudaErrorInvalidValue;
        cudaError_t e = cudaStreamSynchronize(s);
        const auto t0 = std::chrono::steady_clock::now();
        while (e == cudaSuccess && bell_->asked >> 32 != bell_->answered >> 32) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(wait_ms)) return cudaErrorNotReady;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (e == cudaSuccess) e = cudaMemsetAsync(&state_->bad_step, 0, 3 * sizeof(std::uint32_t), s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return e;
        bell_->bad_step = 0;
        bell_->bad_pos = 0;
        bell_->bad_why = 0;
        return cudaSuccess;
    }
    void stop() {
        if (worker_.joinable()) {
            halt_.store(true);
            worker_.join();
        }
        if (bell_) cudaFreeHost(bell_);
        if (rows_) cudaFreeHost(rows_);
        if (staged_) cudaFreeHost(staged_);
        if (state_) cudaFree(state_);
        bell_ = nullptr;
        rows_ = nullptr;
        state_ = nullptr;
        staged_ = nullptr;
    }
    // Fills in what the two kernels need; f.table becomes the staging area. limit_clocks: after that the GPU gives a step up (5e8 are 0.17 to 0.19 s).
    void attach(FetchArgs* f, unsigned long long limit_clocks = 500000000ULL) const {
        f->bell = bell_;
        f->bell_rows = rows_;
        f->bell_state = state_;
        f->table = staged_;
        f->table_rows = table_rows_;
        f->limit_clocks = limit_clocks;
    }

  private:
    cudaError_t begin(std::uint64_t table_rows, int row_bytes, int max_rows) {
        if (table_rows < 1 || table_rows > (1ULL << 32) || row_bytes < 1 || max_rows < 1 || max_rows > 8 * kMaxHeads) return cudaErrorInvalidValue;
        table_rows_ = table_rows;
        bytes_ = row_bytes;
        count_ = max_rows;
        cudaError_t e = cudaHostAlloc(&bell_, sizeof(Doorbell), cudaHostAllocMapped);
        if (e == cudaSuccess) e = cudaHostAlloc(&rows_, static_cast<std::size_t>(count_) * 4, cudaHostAllocMapped);
        if (e == cudaSuccess) e = cudaHostAlloc(&staged_, static_cast<std::size_t>(count_) * bytes_, cudaHostAllocMapped);
        if (e == cudaSuccess) e = cudaMalloc(&state_, sizeof(BellState));
        if (e == cudaSuccess) e = cudaMemset(state_, 0, sizeof(BellState));
        if (e == cudaSuccess) e = cudaStreamSynchronize(nullptr);
        if (e != cudaSuccess) {
            stop();
            return e;
        }
        std::memset(static_cast<void*>(bell_), 0, sizeof(Doorbell));
        std::memset(rows_, 0, static_cast<std::size_t>(count_) * 4);
        std::memset(staged_, 0, static_cast<std::size_t>(count_) * bytes_);
        bell_->count = static_cast<std::uint32_t>(count_);
        bell_->row_bytes = static_cast<std::uint32_t>(bytes_);
        halt_.store(false);
        worker_ = std::thread([this] { serve(); });
        return cudaSuccess;
    }
    void serve();
    const std::uint8_t* table_ = nullptr;
    std::uint8_t* staged_ = nullptr;
    Doorbell* bell_ = nullptr;
    std::uint32_t* rows_ = nullptr;
    BellState* state_ = nullptr;
    std::uint64_t table_rows_ = 0;
    int bytes_ = 0, count_ = 0;
    bool file_ = false;
    RowReader reader_;
    std::atomic<bool> halt_{false};
    std::thread worker_;
};

}  // namespace strata::cuda::sm120_v3::ngram

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::cuda::sm120_v3::ngram {

inline void RowServer::serve() {
    std::uint64_t seen = 0;
    std::vector<std::uint64_t> asked_pages(file_ ? 1u << 20 : 0, ~0ULL);  // pages this thread has asked for lately: asking again costs 1 us per page and more
    auto busy = std::chrono::steady_clock::now();
    while (!halt_.load(std::memory_order_relaxed)) {
        const std::uint64_t asked = bell_->asked;
        if (asked == seen) {  // after 20 ms without a step it looks only every 50 us, to give the core back
            if (std::chrono::steady_clock::now() - busy > std::chrono::milliseconds(20)) std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        busy = std::chrono::steady_clock::now();
        std::atomic_thread_fence(std::memory_order_acquire);
        const volatile std::uint32_t* rows = rows_;
        const std::uint32_t wanted = static_cast<std::uint32_t>(asked);
        const int n = wanted < static_cast<std::uint32_t>(count_) ? static_cast<int>(wanted) : count_;  // rows of this step
        bool good = wanted <= static_cast<std::uint32_t>(count_);
        for (int i = 0; i < n; ++i) good = good && rows[i] < table_rows_;
        const auto answer = [&] {
            std::atomic_thread_fence(std::memory_order_release);
            bell_->answered = asked >> 32 << 32 | static_cast<std::uint32_t>(good ? RowError::kNone : RowError::kUnreadable);
            seen = asked;
        };
        if (!good) {
            answer();
            continue;
        }
#if defined(__linux__)
        if (file_) {
            for (int i = 0; i < n; ++i) {
                const std::uintptr_t at = reinterpret_cast<std::uintptr_t>(table_ + static_cast<std::size_t>(rows[i]) * bytes_), page = at & ~static_cast<std::uintptr_t>(4095);
                std::uint64_t& known = asked_pages[(page >> 12) & (asked_pages.size() - 1)];
                if (known == page && at + bytes_ <= page + 4096) continue;
                known = page;
                madvise(reinterpret_cast<void*>(page), at + bytes_ - page, MADV_WILLNEED);
            }
        }
#endif
        if (reader_) {
            for (int i = 0; i < n && good; ++i) good = reader_(rows[i], staged_ + static_cast<std::size_t>(i) * bytes_);
            answer();
            continue;
        }
#if defined(__GNUC__)
        for (int i = 0; i < n; ++i) __builtin_prefetch(table_ + static_cast<std::size_t>(rows[i]) * bytes_);
#endif
        for (int i = 0; i < n; ++i) std::memcpy(staged_ + static_cast<std::size_t>(i) * bytes_, table_ + static_cast<std::size_t>(rows[i]) * bytes_, bytes_);
        answer();
    }
}

}  // namespace strata::cuda::sm120_v3::ngram
