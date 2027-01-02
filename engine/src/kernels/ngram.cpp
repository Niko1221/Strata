// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/platform/memory.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/sm120_fill_stats.hpp"
#endif

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#include <algorithm>
#include <atomic>
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include <chrono>
#endif
#include <mutex>
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include <optional>
#endif
#include <thread>
#include <vector>
#include <stdexcept>

#if defined(__AVX__)   // the AVX path and bf16_dequant_row's AVX2 path both need <immintrin.h> (#10712)
#include <immintrin.h>
#endif
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <xmmintrin.h>
#endif

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace strata::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;

#if defined(STRATA_Q4_LITE)
inline bool ple_dedup_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_DEDUP");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
#endif

inline void prefetch_row_lines(const uint8_t* p, size_t rb) {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_prefetch((const char*) p, _MM_HINT_T0);
    if (rb > 64) _mm_prefetch((const char*) (p + 64), _MM_HINT_T0);
    if (rb > 128) _mm_prefetch((const char*) (p + 128), _MM_HINT_T0);
    if (rb > 192) _mm_prefetch((const char*) (p + 192), _MM_HINT_T0);
    if (rb > 256) _mm_prefetch((const char*) (p + 256), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 1);
    if (rb > 64) __builtin_prefetch(p + 64, 0, 1);
    if (rb > 128) __builtin_prefetch(p + 128, 0, 1);
    if (rb > 192) __builtin_prefetch(p + 192, 0, 1);
    if (rb > 256) __builtin_prefetch(p + 256, 0, 1);
#else
    (void) p;
    (void) rb;
#endif
}

#if !defined(_WIN32) && defined(STRATA_Q4_LITE)
// Ask the kernel to read the pages of a mapped table's rows ahead, all at once. For a table that was touched at open but
// is NOT locked (RLIMIT_MEMLOCK too small): its pages are reclaimable, and a cache-line prefetch of an evicted page does
// nothing, so each row of the window was a blocking major fault, one after another (5 tokens = 80 rows, 68% evicted, NVMe:
// 14 ms; with these hints 0.5 ms, 0.04 ms when all pages are present). A hint cannot change a value.
inline void hint_row_pages(const uint8_t* data, uint64_t n_rows, size_t rb, const uint32_t* rows, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] >= n_rows) continue;
        const uintptr_t r0 = (uintptr_t) (data + (size_t) rows[i] * rb);
        const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
        (void) madvise((void*) p0, (size_t) (r0 + rb - p0), MADV_WILLNEED);
    }
}
#endif

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
// STRATA_PLE_FAST=1: a table that was read into RAM at open but could not be locked (the usual case on Linux: RLIMIT_MEMLOCK) is read like a locked one, with cache-line prefetches
// instead of one read-ahead system call per row: 16 calls a token, before the card starts and again while it waits, 131,072 for a prompt chunk of 8,192 tokens.
// Whether that was right the system says itself: a read that had to wait for the disk is a major page fault. After a gather with such a fault the read-ahead calls come back for
// the next kPleHold gathers. The values are the same either way.
bool ple_fast_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PLE_FAST"); return v != nullptr && v[0] == '1'; }();
    return on;
}
constexpr int kPleHold = 256;

inline void prefetch_whole_row(const uint8_t* p, size_t rb) {
    const uint8_t* const end = p + rb;
    for (const uint8_t* q = (const uint8_t*) ((uintptr_t) p & ~(uintptr_t) 63); q < end; q += 64) {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
        _mm_prefetch((const char*) q, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(q, 0, 3);
#endif
    }
}

/// Did the reads since its construction have to wait for the disk? Linux counts major page faults (`all`: of every thread, for gathers on several threads); elsewhere a gather
/// that took far longer than reads from RAM can.
struct DiskWatch {
#if defined(__linux__)
    int who;
    long before;
    static long faults(int who) { struct rusage ru {}; return getrusage(who, &ru) == 0 ? ru.ru_majflt : 0; }
    explicit DiskWatch(bool all) : who(all ? RUSAGE_SELF : RUSAGE_THREAD), before(faults(who)) {}
    bool waited(size_t) const { return faults(who) > before; }
#else
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit DiskWatch(bool) {}
    bool waited(size_t rows) const {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() > 200.0 + 20.0 * (double) rows;
    }
#endif
};
#endif
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

bool ple_consts_from_arrays(const std::vector<uint64_t>& mult, const std::vector<uint64_t>& vocab,
                            const std::vector<uint64_t>& offset, uint64_t table_rows, PleConsts& out, std::string& err) {
    if (mult.size() != (size_t) NGRAM_SIZE || vocab.size() != (size_t) PLE_N_HEADS || offset.size() != (size_t) PLE_N_HEADS) {
        err = "the PLE metadata holds " + std::to_string(mult.size()) + " multipliers, " + std::to_string(vocab.size()) +
              " head sizes and " + std::to_string(offset.size()) + " head offsets; the engine needs " +
              std::to_string(NGRAM_SIZE) + ", " + std::to_string(PLE_N_HEADS) + " and " + std::to_string(PLE_N_HEADS);
        return false;
    }
    PleConsts c{};
    for (int i = 0; i < NGRAM_SIZE; ++i) c.mult[i] = mult[i];
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        if (vocab[h] == 0) { err = "PLE head " + std::to_string(h) + " has a hash modulus of 0"; return false; }
        if (table_rows != 0 && (offset[h] > table_rows || vocab[h] > table_rows - offset[h])) {
            err = "PLE head " + std::to_string(h) + " (offset " + std::to_string(offset[h]) + ", " + std::to_string(vocab[h]) +
                  " rows) reaches past the table's " + std::to_string(table_rows) + " rows";
            return false;
        }
        c.vocab[h] = vocab[h];
        c.offset[h] = offset[h];
    }
    out = c;
    return true;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == PLE_EOS_TOKEN_ID;
            ctx[s] = cut ? PLE_EOS_TOKEN_ID : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // The halves use the same scalar multiply order, including signed zero and non-finite scales.
#if defined(__AVX__) && !defined(__AVX2__)
        const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Nl));
        const __m128i mask = _mm_set1_epi8(15);
        const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(codes, mask));
        __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
        const __m128 scale = _mm_set1_ps(d);
        for (int j = 0; j < 16; j += 4) {
            _mm_storeu_ps(out160 + b * 32 + j,
                          _mm_mul_ps(scale, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(lo))));
            _mm_storeu_ps(out160 + b * 32 + j + 16,
                          _mm_mul_ps(scale, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(hi))));
            lo = _mm_srli_si128(lo, 4);
            hi = _mm_srli_si128(hi, 4);
        }
#else
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
#endif
    }
}

namespace {
struct Fp8Table {
    float v[256];
    Fp8Table() {
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
            float f;
            if (e == 15 && m == 7) f = 0.0f;                     // NaN in e4m3fn; never in a real table, read as 0
            else if (e == 0) f = std::ldexp((float) m / 8.0f, -6);
            else f = std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            v[x] = s ? -f : f;
        }
    }
};
const Fp8Table kFp8;
}  // namespace

void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out160) {
    for (int j = 0; j < PLE_HEAD_DIM; ++j) out160[j] = kFp8.v[row[j]] * scale;
}

void bf16_dequant_row(const uint8_t* row, float* out160) {
    // bfloat16 IS the top 16 bits of a float32, so widening is exact for every value, normal or not - no rounding,
    // no clamp, no scale.
#if defined(__AVX2__)
    static_assert((PLE_HEAD_DIM % 8) == 0, "PLE_HEAD_DIM must be a multiple of 8");
    for (int j = 0; j < PLE_HEAD_DIM; j += 8) {
        const __m128i bf = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 2 * j));
        const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16);
        _mm256_storeu_ps(out160 + j, _mm256_castsi256_ps(u32));
    }
#else
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint32_t bits = (uint32_t) row[2 * j] | ((uint32_t) row[2 * j + 1] << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out160[j] = v;
    }
#endif
}

// NVIDIA's FP4-Local table: a row of 160 values is 80 bytes of E2M1 codes (element 2i in the low nibble, 2i+1 in the
// high one) followed by 10 E4M3 block scales (one per 16 values, sign bit always 0); one F32 scales the whole table.
// value = e2m1(code) * e4m3(block scale) * table scale, exactly what vLLM's nvfp4 PLE lookup computes.
void nvfp4_row_dequant(const uint8_t* row, float scale, float* out160) {
    static const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint8_t byte = row[j >> 1];
        const uint8_t code = (j & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 15);
        const float v = kE2M1[code & 7];
        const float s = kFp8.v[row[PLE_HEAD_DIM / 2 + (j >> 4)]];
        out160[j] = ((code & 8) ? -v : v) * s * scale;
    }
}

// NGQ2 (dnotitia/Qwen3.8-Flash-Next-NGQ2, terminal/tools/ple_ngq2_pack.py): a row of PLE_HEAD_DIM values (160 at
// flash_next, 128 at q4_lite) is PLE_HEAD_DIM / 4 bytes of 4-bit trellis symbols (PLE_HEAD_DIM / 2 of them, the high nibble
// first) and a BF16 gain. Symbol j with the three before it (wrapping round the row) is a 16-bit state s; u = (s + 1) * s
// (mod 2^32) picks codebook pair (u >> 6) & 511 and, from bit 15, the sign of its first value. Values 2j, 2j+1 =
// bf16(pair * gain), the checkpoint's own decoder. The 512 x 2 F32 codebook is in the file (tensor strata.ple.codebook);
// PleTable::open expands it to the 65,536-state table below, once per process.
namespace {
float g_ngq2_lut[65536][2];
std::vector<float> g_ngq2_codebook;   // what g_ngq2_lut was built from (the first NGQ2 table opened)

float bf16_round(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof b);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;   // round to nearest even (a decoded value is never NaN)
    std::memcpy(&v, &b, sizeof v);
    return v;
}

bool ngq2_set_codebook(const std::vector<float>& cb, std::string& err) {
    static std::once_flag once;
    std::call_once(once, [&cb] {
        for (uint32_t s = 0; s < 65536; ++s) {
            const uint32_t u = (s + 1) * s;
            const uint32_t i = (u >> 6) & 511;
            g_ngq2_lut[s][0] = (u & 0x8000u) ? -cb[2 * i] : cb[2 * i];
            g_ngq2_lut[s][1] = cb[2 * i + 1];
        }
        g_ngq2_codebook = cb;
    });
    if (g_ngq2_codebook == cb) return true;
    err = "a second NGQ2 table with a different codebook: one process reads one NGQ2 codebook";
    return false;
}

constexpr int kNgq2Syms = PLE_HEAD_DIM / 2;       // trellis steps a row: 80 (flash_next), 64 (q4_lite)
constexpr int kNgq2SymBytes = PLE_HEAD_DIM / 4;   // their bytes; the BF16 gain follows
static_assert(PLE_HEAD_DIM % 4 == 0 && kNgq2SymBytes + 2 == PLE_ROW_BYTES_NGQ2, "NGQ2 row layout");

void ngq2_row_dequant(const uint8_t* row, float* out160) {
    const uint32_t gb = ((uint32_t) row[kNgq2SymBytes] | ((uint32_t) row[kNgq2SymBytes + 1] << 8)) << 16;
    float gain;
    std::memcpy(&gain, &gb, sizeof gain);
    const auto sym = [row](int j) { return (uint32_t) (row[(j % kNgq2Syms) >> 1] >> ((j & 1) ? 0 : 4)) & 15u; };
    // the window before symbol 0 wraps round the row
    uint32_t s = (sym(kNgq2Syms - 3) << 8) | (sym(kNgq2Syms - 2) << 4) | sym(kNgq2Syms - 1);
    for (int j = 0; j < kNgq2Syms; ++j) {
        s = ((s << 4) | sym(j)) & 0xFFFFu;
        out160[2 * j] = bf16_round(g_ngq2_lut[s][0] * gain);
        out160[2 * j + 1] = bf16_round(g_ngq2_lut[s][1] * gain);
    }
}
}  // namespace

// ---------------------------------------------------------------------------------------------------
// THE FORMAT TABLE (see PleFormatInfo). One entry per table type; the block formats decode 5 blocks of 32.
namespace {
template <void (*Block)(const uint8_t*, float*), int BlockBytes>
void dequant_blocks(const uint8_t* row, float /*scale*/, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) Block(row + (size_t) b * BlockBytes, out160 + b * 32);
}
void dequant_iq4_nl(const uint8_t* row, float, float* out160) { iq4nl_dequant_row(row, out160); }
void dequant_fp8(const uint8_t* row, float scale, float* out160) { fp8_e4m3_dequant_row(row, scale, out160); }
void dequant_bf16(const uint8_t* row, float, float* out160) { bf16_dequant_row(row, out160); }
void dequant_nvfp4(const uint8_t* row, float scale, float* out160) { nvfp4_row_dequant(row, scale, out160); }
void dequant_ngq2(const uint8_t* row, float, float* out160) { ngq2_row_dequant(row, out160); }

const PleFormatInfo kPleFormats[] = {
    {PleFormat::IQ4_NL, "IQ4_NL", "IQ4_NL", PLE_ROW_BYTES, false, dequant_iq4_nl},
    {PleFormat::Q5_0, "Q5_0", "Q5_0", (PLE_HEAD_DIM / 32) * 22, false, dequant_blocks<strata::dequantize_q5_0, 22>},
    {PleFormat::F8_E4M3, "F8_E4M3", "I8", PLE_ROW_BYTES_FP8, true, dequant_fp8},
    // Ordinary GGUFs ship the table in other types: Unsloth's UD-Q6_K_XL and Swift-1.5 Q4_K_L as Q8_0, a Q5_K_M finetune as Q5_1
    {PleFormat::Q5_1, "Q5_1", "Q5_1", PLE_ROW_BYTES_Q5_1, false, dequant_blocks<strata::dequantize_q5_1, 24>},
    {PleFormat::Q8_0, "Q8_0", "Q8_0", PLE_ROW_BYTES_Q8_0, false, dequant_blocks<strata::dequantize_q8_0, 34>},
    // Q4_0 (plain llama-quantize Q4_0 files, #599): 90-byte rows like IQ4_NL (18-byte blocks), a linear 4-bit grid
    {PleFormat::Q4_0, "Q4_0", "Q4_0", PLE_ROW_BYTES, false, dequant_blocks<strata::dequantize_q4_0, 18>},
    // BF16 (#586): the checkpoint's own table at full precision, 320-byte rows; self-describing, so no scale and no
    // metadata to trust (tools/ple_fp8_pack.py writes the FP8 form of the same table)
    {PleFormat::BF16, "BF16", "BF16", PLE_ROW_BYTES_BF16, false, dequant_bf16},
    // NVFP4 x16 (NVIDIA's Qwen3.8-Flash-Next-FP4-Local, tools/nvfp4_local_pack.py ple): 90-byte rows, I8 bytes marked
    // strata.ple.format = nvfp4x16 with strata.ple.scale. The tensor is [90, rows]: ne0 is the row's byte count.
    {PleFormat::NVFP4, "NVFP4", "I8", PLE_ROW_BYTES_NVFP4, true, dequant_nvfp4},
    // NGQ2 (terminal/tools/ple_ngq2_pack.py): 42-byte rows, I8 bytes marked strata.ple.format = ngq2, with the codebook as a
    // second tensor strata.ple.codebook (F32 [2, 512]). The table is [42, rows] like NVFP4's.
    {PleFormat::NGQ2, "NGQ2", "I8", PLE_ROW_BYTES_NGQ2, false, dequant_ngq2},
};
constexpr int kPleFormatCount = (int) (sizeof kPleFormats / sizeof kPleFormats[0]);
}  // namespace

const PleFormatInfo* ple_formats() { return kPleFormats; }
int ple_format_count() { return kPleFormatCount; }
const PleFormatInfo& ple_format_info(PleFormat f) { return kPleFormats[(int) f]; }
const PleFormatInfo* ple_format_for_type(const char* gguf_type_name) {
    for (const PleFormatInfo& f : kPleFormats)
        if (std::strcmp(f.gguf_type, gguf_type_name) == 0) return &f;
    return nullptr;
}
bool ple_gguf_table_only(const strata::GgufFile& f) {
    const MetaValue* v = f.get("general.architecture");
    if (v != nullptr && v->s == "strata-ple") return true;
    // #6026 / #6013: a file whose ONLY tensor is the table (a published PLE GGUF with the model's architecture, an
    // Unsloth engram table without one, a set's table-only shard) holds no projections either.  By content, not by
    // name or split keys; a file with any other tensor stays a model shard (#5942 kept every --ple-gguf out: too wide)
    const std::vector<TensorInfo>& ts = f.tensors();
    return ts.size() == 1 && ts[0].name == "per_layer_token_embd.weight";
}
std::string ple_format_list() {
    std::string out;
    for (int i = 0; i < kPleFormatCount; ++i) {
        const PleFormatInfo& f = kPleFormats[i];
        if (i > 0) out += i + 1 == kPleFormatCount ? " or " : ", ";
        out += std::strcmp(f.gguf_type, "I8") == 0 ? (f.id == PleFormat::NVFP4 ? "NVFP4 (I8)" : f.id == PleFormat::NGQ2 ? "NGQ2 (I8)" : "FP8 (I8)") : f.name;
    }
    return out;
}

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES && PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_FP8, "row buffers too small");

struct PleTable::Impl {
    GgufFile* file = nullptr;
    uint8_t* anon = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    const PleFormatInfo* fmt = &ple_format_info(PleFormat::IQ4_NL);   // the table's format (#296: Q5_0 is one of them)
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
#if defined(STRATA_Q4_PLE_BATCH_BUILD)   // SpecMoEOff++ (the q4_lite shape only, cmake/strata_geometry.cmake): every other build compiles the text it had
    // SpecMoEOff++ async raw-bytes batch ticket (STRATA_Q4_PLE_SPEC_BATCH)
    strata::ngram::PleReader::Ticket batch_ticket;
    bool batch_pending = false;
    std::vector<uint32_t> batch_rows;
    uint8_t* batch_out_raw = nullptr;
#endif
#if defined(STRATA_Q4_LITE)
    // Reusable scratch buffers for gather_raw_direct() (guarded by `mu`): avoids per-chunk heap allocations.
    std::vector<uint32_t> raw_unique_rows;
    std::vector<uint32_t> raw_row_map;
    std::vector<uint32_t> raw_ht_key;
    std::vector<uint32_t> raw_ht_val;
    std::vector<uint8_t> raw_dedup_buf;
    // Builds deduplicated row list and index map in reusable scratch buffers (caller holds `mu`).
    void build_raw_dedup(const uint32_t* rows, size_t n) {
        raw_unique_rows.clear();
        if (raw_unique_rows.capacity() < n) raw_unique_rows.reserve(n);
        raw_row_map.resize(n);
        size_t cap = 1024;
        while (cap < n * 2) cap <<= 1;
        const uint32_t mask = (uint32_t) (cap - 1);
        raw_ht_key.assign(cap, 0xFFFFFFFFu);
        raw_ht_val.assign(cap, 0u);
        uint32_t sentinel_idx = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t r = rows[i];
            if (r == 0xFFFFFFFFu) {
                if (sentinel_idx == 0xFFFFFFFFu) {
                    sentinel_idx = (uint32_t) raw_unique_rows.size();
                    raw_unique_rows.push_back(r);
                }
                raw_row_map[i] = sentinel_idx;
                continue;
            }
            uint32_t h = (r * 0x9e3779b1u) & mask;
            for (;;) {
                const uint32_t k = raw_ht_key[h];
                if (k == 0xFFFFFFFFu) {
                    const uint32_t idx = (uint32_t) raw_unique_rows.size();
                    raw_ht_key[h] = r;
                    raw_ht_val[h] = idx;
                    raw_unique_rows.push_back(r);
                    raw_row_map[i] = idx;
                    break;
                }
                if (k == r) {
                    raw_row_map[i] = raw_ht_val[h];
                    break;
                }
                h = (h + 1u) & mask;
            }
        }
    }
    bool gather_raw_direct(const uint32_t* rows, size_t n, size_t row_b, uint8_t* out) {
        std::string err;
        if ((ple_dedup_enabled() || strata::core::rdna23_cpu_active()) && n >= 512) {
            build_raw_dedup(rows, n);
            raw_dedup_buf.resize(raw_unique_rows.size() * row_b);
            const auto t = reader.issue(raw_unique_rows.data(), raw_unique_rows.size(), raw_dedup_buf.data());
            if (!reader.collect(t, err)) {
                std::fprintf(stderr, "PleTable::gather_raw: %s\n", err.c_str());
                return false;
            }
            for (size_t i = 0; i < n; ++i)
                std::memcpy(out + i * row_b, raw_dedup_buf.data() + (size_t) raw_row_map[i] * row_b, row_b);
            bytes_read += (uint64_t) raw_unique_rows.size() * row_b;
            return true;
        }
        const auto t = reader.issue(rows, n, out);
        if (!reader.collect(t, err)) {
            std::fprintf(stderr, "PleTable::gather_raw: %s\n", err.c_str());
            return false;
        }
        bytes_read += (uint64_t) n * row_b;
        return true;
    }
#endif
    bool locked = false;
    bool faulted = false;   // true when --ple-io ram already touched/locked every page in RAM (skip per-row madvise!)
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    bool touched = false;             // --ple-io ram read every page at open, but the lock failed (STRATA_PLE_FAST)
    mutable int hold = 0;             // > 0: so many gathers still ask for read-ahead, because a page had to come from the disk (under `mu`)
    bool fast() const { return touched && hold <= 0 && ple_fast_env(); }
    bool fast_gather() const {        // once per gather
        if (!touched || !ple_fast_env()) return false;
        if (hold > 0) { --hold; return false; }
        return true;
    }
#endif
    // the table is shared by the prompt path and the decode windows; they can use it at once (one on a worker thread)
    std::recursive_mutex mu;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    static constexpr size_t kMaxPrefetch = 32;
    size_t n_prefetch = 0;
    strata::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch][PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch][PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    // keep_prefetched: one slot a token (state 0 free, 1 being read, 2 read); the one asked for longest ago is taken again
    struct Kept {
        static constexpr size_t kSlots = 64, kGather = 16;
        uint8_t state[kSlots] = {};
        uint64_t used[kSlots] = {}, clock = 0;
        uint32_t key[kSlots][PLE_N_HEADS] = {};
        strata::ngram::PleReader::Ticket ticket[kSlots] = {};
        uint8_t raw[kSlots][PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    };
    std::unique_ptr<Kept> kept;
    bool keeps() const { return kept != nullptr && mode == PleIo::Direct && reader.is_open(); }
    size_t kept_slot(const uint32_t* rows16) {   // the token's slot, its read started if nobody did
        Kept& k = *kept;
        size_t pick = 0;
        for (size_t i = 0; i < Kept::kSlots; ++i) {
            if (k.state[i] != 0 && std::memcmp(k.key[i], rows16, sizeof k.key[i]) == 0) { k.used[i] = ++k.clock; return i; }
            if (k.used[i] < k.used[pick]) pick = i;
        }
        std::string ignored;   // (a failed read stays the reader's error: the next collect reports it)
        if (k.state[pick] == 1) (void) reader.collect(k.ticket[pick], ignored);
        std::memcpy(k.key[pick], rows16, sizeof k.key[pick]);
        k.used[pick] = ++k.clock;
        k.ticket[pick] = reader.issue(k.key[pick], PLE_N_HEADS, k.raw[pick]);
        k.state[pick] = 1;
        return pick;
    }
    void kept_drop() {   // no read may still write into the slots
        std::string ignored;
        for (size_t i = 0; keeps() && i < Kept::kSlots; ++i)
            if (kept->state[i] == 1) (void) reader.collect(kept->ticket[i], ignored);
        kept.reset();
    }
    float scale = 1.0f;               // the FP8 table's one scale
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    void decode(const uint8_t* row, float* out160) const { fmt->dequant(row, scale, out160); }
    // STRATA_PLE_CHECK=1 (a diagnostic for #3602, off by default): the file and the table's offset, to re-read a row whose decoded
    // values are not plausible and compare the bytes the direct reader delivered with the file's own
    std::string path;
    uint64_t table_offset = 0;
    mutable int check_reports = 0;
    static bool check_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_PLE_CHECK"); return v != nullptr && std::atoi(v) != 0; }();
        return on;
    }
    /// One decoded row (`out160`, from `raw`): when a value is not finite or beyond 1e5 (a real PLE value is orders smaller; the
    /// largest an IQ4_NL row can decode to is 8.3e6), say which row, where, and whether the delivered bytes are the file's.
    void check_row(const char* where, uint32_t row, const uint8_t* raw, const float* out160) const {
        if (check_reports >= 8 || row >= n_rows) return;
        int bad = -1;
        for (int j = 0; j < PLE_HEAD_DIM; ++j)
            if (!std::isfinite(out160[j]) || std::fabs(out160[j]) > 1e5f) { bad = j; break; }
        if (bad < 0) return;
        ++check_reports;
        const uint64_t at = table_offset + (uint64_t) row * rb;
        std::vector<uint8_t> file(rb, 0);
        bool read = false;
        {
            std::ifstream f(path, std::ios::binary);
            if (f) {
                f.seekg((std::streamoff) at);
                f.read((char*) file.data(), (std::streamsize) rb);
                read = (uint32_t) f.gcount() == rb;
            }
        }
        std::fprintf(stderr, "strata ple check: %s: row %u (file offset %llu, page offset %llu): value %d of 160 decodes to %g", where,
                     row, (unsigned long long) at, (unsigned long long) (at % 4096), bad, (double) out160[bad]);
        if (!read) {
            std::fprintf(stderr, "; the file could not be re-read\n");
            return;
        }
        uint32_t first = rb;
        for (uint32_t b = 0; b < rb; ++b)
            if (raw[b] != file[b]) { first = b; break; }
        if (first == rb) {
            std::fprintf(stderr, "; the delivered bytes ARE the file's bytes (the table itself holds this value)\n");
        } else {
            std::fprintf(stderr, "; THE DELIVERED BYTES DIFFER FROM THE FILE from byte %u (delivered 0x%02x, file 0x%02x); first 8 delivered:", first,
                         raw[first], file[first]);
            for (int b = 0; b < 8 && (uint32_t) b < rb; ++b) std::fprintf(stderr, " %02x", raw[b]);
            std::fprintf(stderr, "; first 8 of the file:");
            for (int b = 0; b < 8 && (uint32_t) b < rb; ++b) std::fprintf(stderr, " %02x", file[b]);
            std::fprintf(stderr, "\n");
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous. The NVFP4 table
    // is I8 bytes with ne0 = 90 (the row's byte count), marked strata.ple.format = nvfp4x16.
    const MetaValue* fmt_key = impl_->file->get("strata.ple.format");
    const bool nvfp4x16 = std::strcmp(t->type_name(), "I8") == 0 && fmt_key != nullptr && fmt_key->s == "nvfp4x16";
    const bool ngq2 = std::strcmp(t->type_name(), "I8") == 0 && fmt_key != nullptr && fmt_key->s == "ngq2";
    const uint64_t want_ne0 = nvfp4x16 ? (uint64_t) PLE_ROW_BYTES_NVFP4 : ngq2 ? (uint64_t) PLE_ROW_BYTES_NGQ2 : (uint64_t) PLE_HEAD_DIM;
    if (t->shape.size() != 2 || t->shape[0] != want_ne0) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    // The table's type is looked up in the format list (ple_formats()): IQ4_NL (ISTA-DASLab's shard 2, the original's
    // own GGUF), Q5_0 (#296: OrcaRouter's GGUF), or the FP8 table as shipped: I8 bytes marked strata.ple.format =
    // f8_e4m3 with strata.ple.scale (tools/ple_fp8_pack.py)
    const PleFormatInfo* fmt = nvfp4x16 ? &ple_format_info(PleFormat::NVFP4)
                             : ngq2     ? &ple_format_info(PleFormat::NGQ2)
                                        : ple_format_for_type(t->type_name());
    if (fmt == nullptr) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not " + ple_format_list();
        close();
        return false;
    }
    if (fmt->needs_scale) {
        const MetaValue* f = impl_->file->get("strata.ple.format");
        const MetaValue* s = impl_->file->get("strata.ple.scale");
        const char* want = nvfp4x16 ? "nvfp4x16" : "f8_e4m3";
        if (f == nullptr || f->s != want || s == nullptr || !(s->num() > 0.0)) {
            err = std::string("per_layer_token_embd.weight is I8 without strata.ple.format = ") + want + " and a positive strata.ple.scale";
            close();
            return false;
        }
        impl_->scale = (float) s->num();
    }
    if (ngq2) {
        // The codebook is a second tensor, F32 [2, 512], laid out by terminal/tools/ple_ngq2_pack.py right after the table
        // (aligned to 32) and ending the file. Requiring exactly that keeps the table's size exact even though the
        // file holds two tensors (the rule below only asks a table that shares its file to fit).
        const TensorInfo* cb = impl_->file->find("strata.ple.codebook");
        const uint64_t rows = t->shape[1];
        const bool sizes_ok = rows <= (std::numeric_limits<uint64_t>::max() - 4096 - 31) / PLE_ROW_BYTES_NGQ2 &&
                              impl_->file->data_start() <= impl_->file->file_size();
        const uint64_t cb_at = sizes_ok ? (rows * PLE_ROW_BYTES_NGQ2 + 31) / 32 * 32 : 0;
        if (cb == nullptr || !sizes_ok || impl_->file->tensors().size() != 2 || std::strcmp(cb->type_name(), "F32") != 0 ||
            cb->shape.size() != 2 || cb->shape[0] != 2 || cb->shape[1] != 512 || t->offset != 0 || cb->offset != cb_at ||
            impl_->file->file_size() - impl_->file->data_start() != cb_at + 4096) {
            err = "NGQ2 PLE table: expected per_layer_token_embd.weight [" + std::to_string(PLE_ROW_BYTES_NGQ2) +
                  ", rows] at 0 and an F32 [2, 512] strata.ple.codebook right after it, ending the file";
            close();
            return false;
        }
        std::vector<float> v(1024);
        std::memcpy(v.data(), impl_->file->tensor_data(*cb), 4096);
        if (!ngq2_set_codebook(v, err)) {
            close();
            return false;
        }
    }
    impl_->fmt = fmt;
    impl_->rb = fmt->row_bytes;
    // PleReader's row_bytes has been a runtime parameter since the FP8 table (160 B rows) needed it; Q5_0's
    // 110 B rows go through the exact same generic path (ple_reader_test --selftest covers both 90 and 110 B
    // rows: straddling, caching, in-flight tickets, keep-alive). This refusal was stale.
    impl_->n_rows = t->shape[1];

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    // The size arithmetic is checked before it is used (#865): a header that claims enough rows to wrap the 64-bit
    // product, or a data section that starts past the end of the file, must be refused, not compared after wrapping.
    if (impl_->n_rows > std::numeric_limits<uint64_t>::max() / impl_->rb ||
        impl_->file->data_start() > impl_->file->file_size()) {
        err = "PLE table size overflow or invalid data offset in " + gguf_path;
        close();
        return false;
    }
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (t->offset > have || need > have - t->offset || (alone && (t->offset != 0 || need != have))) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        if (alone && have > need)   // #657: extra bytes after the table: a damaged or wrong file, not a format question
            err += "; the file is longer than its table - delete it and its .done mark and run setup again";
        close();
        return false;
    }
    impl_->data = impl_->file->tensor_data(*t);        // only a table that fits the file is mapped
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        impl_->path = gguf_path;
        impl_->table_offset = table_offset;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Anon) {
        const uint64_t offset = impl_->file->data_start() + t->offset;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;

        auto fail = [&](const char* why) {
            err = std::string("PLE table: ") + why + ": " + gguf_path;
            close();
            return false;
        };
        std::unique_ptr<std::FILE, decltype(&std::fclose)> f(std::fopen(gguf_path.c_str(), "rb"), &std::fclose);
        if (!f) return fail("cannot open file");
#if defined(_WIN32)
        if (_fseeki64(f.get(), offset, SEEK_SET) != 0) return fail("cannot seek to table");
        void* p = VirtualAlloc(nullptr, need, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) return fail("anonymous allocation failed");
#else
        if (fseeko(f.get(), offset, SEEK_SET) != 0) return fail("cannot seek to table");
        void* p = mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return fail("anonymous allocation failed");
#endif
        impl_->anon = static_cast<uint8_t*>(p);
        constexpr size_t chunk = 4u << 20;
        for (uint64_t done = 0; done < need;) {
            const size_t n = std::min<uint64_t>(chunk, need - done);
            if (std::fread(impl_->anon + done, 1, n, f.get()) != n) return fail("incomplete table read");
            done += n;
            strata::core::progress_beat();
        }
        impl_->data = impl_->anon;
        impl_->faulted = true;
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
#if defined(_WIN32)
        // Windows has no mlock: the platform helper raises the process's minimum working set and
        // VirtualLocks the mapped table instead (ordinary accounts hold the privilege). A failure
        // falls back to touching the pages, i.e. plain mmap behaviour, with a warning - same as POSIX.
        // A table that is more than half of the RAM leaves the rest of the process little (the locked pages cannot be
        // paged out): say so, and go on (recommend, never force).
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && need > ms.ullTotalPhys / 2)
            std::fprintf(stderr, "strata: warning: --ple-io ram locks %.1f GiB, more than half of this PC's %.1f GiB of RAM\n",
                         (double) need / (1ull << 30), (double) ms.ullTotalPhys / (1ull << 30));
        const strata::platform::LockResult lr =
            strata::platform::lock_resident((void*) impl_->data, need);
        if (lr.ok && lr.locked_bytes >= need) {
            impl_->locked = true;
        } else {
            // a partial lock is not a lock: the unlocked rest would fault on the token path, so give it back
            if (lr.locked_bytes > 0) strata::platform::unlock_resident((void*) impl_->data, lr.locked_bytes);
            std::fprintf(stderr, "strata: PLE table lock failed (%s): touching its pages instead\n",
                         lr.note.c_str());
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < need; off += 4096) sink = sink + impl_->data[off];
            (void) sink;
        }
#else
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) impl_->data & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = (uintptr_t) impl_->data + (uintptr_t) need;
        madvise((void*) a0, a1 - a0, MADV_WILLNEED);
        // Fault the table in with several threads first: mlock (and a single toucher) brings it in one page at a time
        // from one thread, ~0.5 GB/s from a cold file - 106 s for a 54 GB Q8_0 table.  The pages are then resident
        // and mlock only pins them.
        {
            constexpr uintptr_t kPiece = 64ull << 20;
            const uintptr_t pieces = (a1 - a0 + kPiece - 1) / kPiece;
            const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::atomic<uintptr_t> next{0};
            auto touch = [&] {
                volatile uint8_t sink = 0;
                for (uintptr_t i; (i = next.fetch_add(1)) < pieces;)
                    for (uintptr_t p = a0 + i * kPiece, e = std::min(a1, p + kPiece); p < e; p += page)
                        sink = sink + *(const volatile uint8_t*) p;
                (void) sink;
            };
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(touch);
            for (auto& t : pool) t.join();
        }
        // #4671: a systemd service without LimitMEMLOCK may lock 8 MiB (soft and hard), a login shell far more.  Raise the soft limit
        // to what the hard limit allows first (no privilege needed); if the table still does not fit, say what to set.
        struct rlimit rl {};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (uint64_t) rl.rlim_cur < a1 - a0 &&
            rl.rlim_max > rl.rlim_cur) {
            const rlim_t room = (rlim_t) (a1 - a0) + ((rlim_t) 1 << 30);
            const rlim_t want = rl.rlim_max == RLIM_INFINITY ? room : std::min<rlim_t>(rl.rlim_max, room);
            struct rlimit up = rl;
            up.rlim_cur = want;
            if (setrlimit(RLIMIT_MEMLOCK, &up) == 0)
                std::fprintf(stderr, "strata: the memory this program may lock was %llu MiB; raised to %llu MiB for the PLE table\n",
                             (unsigned long long) (rl.rlim_cur >> 20), (unsigned long long) (want >> 20));
        }
        if (mlock((const void*) a0, a1 - a0) == 0) {
            impl_->locked = true;
        } else {
            const int why = errno;
            struct rlimit now {};
            if (getrlimit(RLIMIT_MEMLOCK, &now) == 0 && now.rlim_cur != RLIM_INFINITY && (uint64_t) now.rlim_cur < a1 - a0)
                std::fprintf(stderr, "strata: the PLE table (%.1f GiB) was not locked in RAM: this program may lock only %.1f GiB "
                                     "(RLIMIT_MEMLOCK). It still works, with the table's pages faulted in but reclaimable; the lock was measured "
                                     "up to 6%% faster in decode (#4671). In a systemd service set LimitMEMLOCK=infinity, elsewhere run `ulimit -l unlimited`\n",
                             (double) (a1 - a0) / (1ull << 30), (double) now.rlim_cur / (1ull << 30));
            else
                std::fprintf(stderr, "strata: PLE table mlock failed (%s; raise `ulimit -l`): its pages stay faulted in "
                                     "but may be reclaimed\n", std::strerror(why));
        }
#endif
        // A24.3 (#11078): only treat the mapped table as permanently resident (`faulted = true`) when the OS
        // lock succeeded. If locking failed (RLIMIT_MEMLOCK / working-set cap), keep `faulted = false` so
        // `prefetch_rows` / `issue` / `gather` / `gather_raw_*` issue parallel OS read-ahead (`PrefetchVirtualMemory`
        // / `madvise(MADV_WILLNEED)`) instead of suffering 16 serial demand page faults per token (155 -> 196 tok/s).
        impl_->faulted = impl_->locked;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        impl_->touched = !impl_->locked && impl_->data != nullptr;
        impl_->hold = 0;
#endif
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::keep_prefetched(bool on) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (on == (impl_->kept != nullptr)) return;
    wait_prefetches();
    if (on) impl_->kept = std::make_unique<Impl::Kept>();
    else impl_->kept_drop();
}

bool PleTable::keeps_prefetched() const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    return impl_->keeps();
}

int PleTable::try_gather(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    std::unique_lock<std::recursive_mutex> lk(impl_->mu, std::try_to_lock);
    if (!lk.owns_lock() || impl_->pending) return 0;
    if (impl_->keeps() && n_tokens <= Impl::Kept::kGather) {
        bool ready = true;
        for (size_t t = 0; t < n_tokens; ++t) {
            const size_t i = impl_->kept_slot(rows + t * PLE_N_HEADS);
            if (impl_->kept->state[i] == 1 && !impl_->reader.done(impl_->kept->ticket[i])) ready = false;
        }
        if (!ready) return 0;
    }
    return gather_batch(rows, n_tokens, out, err) ? 1 : -1;
}

void PleTable::wait_prefetches() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->n_prefetch == 0) return;
    std::string dummy;
    for (size_t i = 0; i < impl_->n_prefetch; ++i) (void) impl_->reader.collect(impl_->prefetch_tickets[i], dummy);
    impl_->n_prefetch = 0;
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        if (impl_->keeps()) { (void) impl_->kept_slot(rows16); return; }
        for (size_t i = 0; i < impl_->n_prefetch; ++i)
            if (std::memcmp(impl_->prefetch_keys[i], rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
        if (impl_->n_prefetch >= Impl::kMaxPrefetch) wait_prefetches();
        const size_t slot = impl_->n_prefetch++;
        std::memcpy(impl_->prefetch_keys[slot], rows16, sizeof(uint32_t) * PLE_N_HEADS);
        impl_->prefetch_tickets[slot] = impl_->reader.issue(impl_->prefetch_keys[slot], PLE_N_HEADS, impl_->prefetch_raw[slot]);
        return;
    }
    if (impl_->data != nullptr && (impl_->locked || impl_->faulted)) {
#if !defined(_WIN32) && defined(STRATA_Q4_LITE)
        if (g_ple_prefetch && !impl_->locked) {
            hint_row_pages(impl_->data, impl_->n_rows, impl_->rb, rows16, (size_t) PLE_N_HEADS);
            return;
        }
#endif
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] < impl_->n_rows)
                prefetch_row_lines(impl_->data + (size_t) rows16[h] * impl_->rb, impl_->rb);
        }
        return;
    }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (impl_->data != nullptr && impl_->fast()) {   // STRATA_PLE_FAST
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kPleFast);
        for (int h = 0; h < PLE_N_HEADS; ++h)
            if (rows16[h] < impl_->n_rows) prefetch_whole_row(impl_->data + (size_t) rows16[h] * impl_->rb, impl_->rb);
        return;
    }
#endif
    if (impl_->data != nullptr && g_ple_prefetch && !impl_->locked && !impl_->faulted) {
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#else
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows16[h] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    }
}

void PleTable::close() {
    wait_prefetches();
    impl_->kept_drop();
#if defined(STRATA_Q4_PLE_BATCH_BUILD)   // SpecMoEOff++ (the q4_lite shape only, cmake/strata_geometry.cmake): every other build compiles the text it had
    if (impl_->batch_pending && impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        std::string ignored;
        (void) impl_->reader.collect(impl_->batch_ticket, ignored);
    }
    impl_->batch_pending = false;
    impl_->batch_rows.clear();
    impl_->batch_out_raw = nullptr;
#endif
    impl_->reader.close();
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->faulted = false;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    impl_->touched = false;
#endif
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    if (impl_->anon) {
#if defined(_WIN32)
        VirtualFree(impl_->anon, 0, MEM_RELEASE);
#else
        munmap(impl_->anon, table_bytes());
#endif
        impl_->anon = nullptr;
    }
    impl_->n_rows = 0;
    impl_->rb = PLE_ROW_BYTES;
    impl_->fmt = &ple_format_info(PleFormat::IQ4_NL);
    impl_->scale = 1.0f;
    impl_->bytes_read = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::unlock() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->locked || impl_->data == nullptr) return false;
    const uint64_t bytes = impl_->n_rows * (uint64_t) impl_->rb;
    strata::platform::unlock_resident((void*) impl_->data, bytes);
    strata::platform::trim_resident((void*) impl_->data, bytes);   // the callers want the RAM back, not only the lock (#8918)
    impl_->locked = false;
    return true;
}
const char* PleTable::format() const { return impl_->fmt->name; }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->rb; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out160) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
            return;
        }
        impl_->decode(raw, out160);
        if (Impl::check_on()) impl_->check_row("read_row", row, raw, out160);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
        return;
    }
    impl_->decode(impl_->data + (size_t) row * impl_->rb, out160);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    wait_prefetches();
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
    if (impl_->data != nullptr && g_ple_prefetch && !impl_->locked && !impl_->faulted) {
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#else
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows16[h] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    }
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
        if (Impl::check_on())
            for (int h = 0; h < PLE_N_HEADS; ++h)
                impl_->check_row("collect", impl_->rows[h], impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * PLE_HEAD_DIM);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->keeps() && n_tokens <= Impl::Kept::kGather) {
        Impl::Kept& k = *impl_->kept;
        size_t at[Impl::Kept::kGather];
        for (size_t t = 0; t < n_tokens; ++t) at[t] = impl_->kept_slot(rows + t * PLE_N_HEADS);
        for (size_t t = 0; t < n_tokens; ++t) {
            if (k.state[at[t]] == 1) {
                const bool ok = impl_->reader.collect(k.ticket[at[t]], err);
                k.state[at[t]] = ok ? 2 : 0;
                if (!ok) return false;
            }
            for (int h = 0; h < PLE_N_HEADS; ++h) {
                const uint8_t* raw = k.raw[at[t]] + (size_t) h * impl_->rb;
                float* to = out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM;
                impl_->decode(raw, to);
                if (Impl::check_on()) impl_->check_row("gather_batch (kept)", rows[t * PLE_N_HEADS + (size_t) h], raw, to);
            }
        }
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    if (impl_->mode == PleIo::Direct) {
        // Fast path: match each requested token to any in-flight/completed prefetch slot, then collect directly
        // without issuing a second PleReader ticket or copying through RowCache.
        if (n_tokens <= Impl::kMaxPrefetch) {
            size_t matched[Impl::kMaxPrefetch];
            bool exact_match = true;
            for (size_t t = 0; t < n_tokens; ++t) {
                size_t i = 0;
                while (i < impl_->n_prefetch &&
                       std::memcmp(impl_->prefetch_keys[i], rows + t * PLE_N_HEADS,
                                   sizeof(uint32_t) * PLE_N_HEADS) != 0) ++i;
                if (i == impl_->n_prefetch) { exact_match = false; break; }
                matched[t] = i;   // duplicate requests may share one immutable prefetch slot
            }
            if (exact_match) {
                bool collect_ok = true;
                for (size_t i = 0; i < impl_->n_prefetch; ++i) {
                    std::string ignored;
                    if (!impl_->reader.collect(impl_->prefetch_tickets[i], collect_ok ? err : ignored))
                        collect_ok = false;   // retain the first error, but drain every output buffer
                }
                impl_->n_prefetch = 0;
                if (!collect_ok) return false;
                for (size_t t = 0; t < n_tokens; ++t) {
                    for (int h = 0; h < PLE_N_HEADS; ++h) {
                        impl_->decode(impl_->prefetch_raw[matched[t]] + (size_t) h * impl_->rb,
                                      out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM);
                        if (Impl::check_on())
                            impl_->check_row("gather_batch (prefetched)", rows[t * PLE_N_HEADS + (size_t) h],
                                             impl_->prefetch_raw[matched[t]] + (size_t) h * impl_->rb,
                                             out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM);
                    }
                }
                impl_->bytes_read += (uint64_t) n * impl_->rb;
                return true;
            }
        }
        wait_prefetches();
        if (strata::core::rdna23_cpu_active() && n >= 512) {   // (false on a refused card and in a CUDA build: generate.cpp clears the gate)
            std::vector<uint32_t> unique_rows;
            unique_rows.reserve(n);
            std::vector<uint32_t> row_map(n);
            size_t cap = 1024;
            while (cap < n * 2) cap <<= 1;
            const uint32_t mask = (uint32_t) (cap - 1);
            std::vector<uint32_t> ht_key(cap, 0xFFFFFFFFu), ht_val(cap, 0u);
            uint32_t sentinel_idx = 0xFFFFFFFFu;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t r = rows[i];
                if (r == 0xFFFFFFFFu) {
                    if (sentinel_idx == 0xFFFFFFFFu) {
                        sentinel_idx = (uint32_t) unique_rows.size();
                        unique_rows.push_back(r);
                    }
                    row_map[i] = sentinel_idx;
                    continue;
                }
                uint32_t h = (r * 0x9e3779b1u) & mask;
                for (;;) {
                    const uint32_t k = ht_key[h];
                    if (k == 0xFFFFFFFFu) {
                        const uint32_t idx = (uint32_t) unique_rows.size();
                        ht_key[h] = r;
                        ht_val[h] = idx;
                        unique_rows.push_back(r);
                        row_map[i] = idx;
                        break;
                    }
                    if (k == r) {
                        row_map[i] = ht_val[h];
                        break;
                    }
                    h = (h + 1u) & mask;
                }
            }
            std::vector<uint8_t> raw(unique_rows.size() * impl_->rb);
            const auto ticket = impl_->reader.issue(unique_rows.data(), unique_rows.size(), raw.data());
            if (!impl_->reader.collect(ticket, err)) return false;
            if (!Impl::check_on() && n >= 2048) {
                const unsigned n_thr = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
                std::vector<std::thread> workers;
                workers.reserve(n_thr);
                const size_t chunk = (n + n_thr - 1) / n_thr;
                for (unsigned t = 0; t < n_thr; ++t) {
                    const size_t i0 = (size_t) t * chunk;
                    if (i0 >= n) break;
                    const size_t i1 = std::min(n, i0 + chunk);
                    workers.emplace_back([&, i0, i1]() {
                        for (size_t i = i0; i < i1; ++i) {
                            impl_->decode(raw.data() + (size_t) row_map[i] * impl_->rb, out + i * PLE_HEAD_DIM);
                        }
                    });
                }
                for (auto& w : workers) w.join();
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t* src = raw.data() + (size_t) row_map[i] * impl_->rb;
                    impl_->decode(src, out + i * PLE_HEAD_DIM);
                    if (Impl::check_on()) impl_->check_row("gather_batch", rows[i], src, out + i * PLE_HEAD_DIM);
                }
            }
            impl_->bytes_read += (uint64_t) unique_rows.size() * impl_->rb;
            return true;
        }
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        const unsigned max_thr = std::thread::hardware_concurrency();
        if (!Impl::check_on() && n >= 2048 && max_thr > 1) {
            const unsigned use_thr = std::min<unsigned>(std::min(8u, max_thr), (unsigned) ((n + 255) / 256));
            std::vector<std::thread> workers;
            workers.reserve(use_thr - 1u);
            auto work = [&](unsigned tid) {
                const size_t lo = (n * tid) / use_thr;
                const size_t hi = (n * (tid + 1u)) / use_thr;
                for (size_t i = lo; i < hi; ++i)
                    impl_->decode(raw.data() + i * impl_->rb, out + i * PLE_HEAD_DIM);
            };
            for (unsigned tid = 1u; tid < use_thr; ++tid) workers.emplace_back(work, tid);
            work(0u);
            for (auto& w : workers) w.join();
        } else {
            for (size_t i = 0; i < n; ++i) {
                impl_->decode(raw.data() + i * impl_->rb, out + i * PLE_HEAD_DIM);
                if (Impl::check_on()) impl_->check_row("gather_batch", rows[i], raw.data() + i * impl_->rb, out + i * PLE_HEAD_DIM);
            }
        }
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    wait_prefetches();
    // #1984 #1971: a mapped table that is not in the file cache served this loop as serial demand faults, one random
    // 4 KiB page at a time (16 rows a token, 16 x the chunk's tokens for a prompt), and the first chunk of a prompt has
    // only layer 0 to hide it behind: a cold 27 GB table at ~0.2-1 ms a fault is minutes with no progress mark, which
    // is what the stall watchdog stops.  Ask the OS for the next window's pages in one go (PrefetchVirtualMemory /
    // MADV_WILLNEED, a hint that cannot change a value: an unfetched page is faulted by the read) while this window is read.
    constexpr size_t kWin = 4096;   // rows a window
    auto hint = [&](size_t a, size_t b) {
        // Not `faulted`: the threaded path below sends a table that was touched at open but not locked here for its
        // hints (#7930), and the small-batch path for such a table returns before it.
        if (impl_->data == nullptr || !g_ple_prefetch || impl_->locked) return;
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[kWin];
        ULONG_PTR k = 0;
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            ranges[k].VirtualAddress = (PVOID) (impl_->data + (size_t) rows[i] * impl_->rb);
            ranges[k].NumberOfBytes = impl_->rb;
            ++k;
        }
        if (k > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), k, ranges, 0);
#else
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows[i] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    };
    // Parallelize large in-memory/mmap prompt batches (n >= 2048 rows = >= 128 tokens) across up to 8 CPU threads:
    // each row reads immutable `impl_->data` and writes disjoint `out + i * PLE_HEAD_DIM` via `impl_->decode`, so the
    // decoded floats are bit-for-bit identical to the serial loop while eliminating the ~40 ms single-thread FP8/BF16
    // PLE dequant stall on NVFP4 and non-IQ4_NL tables.
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (impl_->data != nullptr && !impl_->locked && !impl_->faulted && impl_->fast_gather()) {   // STRATA_PLE_FAST
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kPleFast);
        const uint8_t* const data = impl_->data;
        const uint64_t n_rows = impl_->n_rows;
        const size_t rb = impl_->rb;
        const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
        const unsigned team = n >= 2048 ? std::min({cores, 16u, (unsigned) (n / 1024)}) : 1u;
        const DiskWatch watch(team > 1u);
        auto work = [&](size_t lo, size_t hi) {
            constexpr size_t kAhead = 24;   // rows: about as many misses as a core keeps under way
            for (size_t i = lo; i < std::min(hi, lo + kAhead); ++i)
                if (rows[i] < n_rows) prefetch_whole_row(data + (size_t) rows[i] * rb, rb);
            for (size_t i = lo; i < hi; ++i) {
                if (i + kAhead < hi && rows[i + kAhead] < n_rows) prefetch_whole_row(data + (size_t) rows[i + kAhead] * rb, rb);
                if (rows[i] >= n_rows) std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                else impl_->decode(data + (size_t) rows[i] * rb, out + i * PLE_HEAD_DIM);
            }
        };
        if (team > 1u) {
            std::vector<std::thread> workers;
            workers.reserve(team - 1u);
            for (unsigned t = 1u; t < team; ++t) workers.emplace_back(work, n * t / team, n * (t + 1u) / team);
            work(0, n / team);
            for (auto& th : workers) th.join();
        } else {
            work(0, n);
        }
        if (watch.waited(n)) impl_->hold = kPleHold;
        strata::core::progress_beat();
        impl_->bytes_read += (uint64_t) n * rb;
        return true;
    }
#endif
    const unsigned max_thr = std::thread::hardware_concurrency();
    const unsigned n_thr = (impl_->data != nullptr && n >= 2048 && max_thr > 1) ? std::min(8u, max_thr) : 1u;
    if (n_thr > 1u) {
        // Only a LOCKED table is sure to be in RAM. One touched at open but not locked (RLIMIT_MEMLOCK too small) is
        // reclaimable, and on a unified-memory box the expert fill right after open evicts most of it: skipping the
        // WILLNEED hints then turns every row into a synchronous major fault (Strix Halo: 1.6-8 GB of faults per
        // prompt for the first minutes after a start, 16K prompt 14.2 s vs 9.3 s). Keep the hinted path for it.
        const bool in_ram = impl_->locked;
        const uint8_t* data = impl_->data;
        const uint64_t n_rows = impl_->n_rows;
        const size_t rb = impl_->rb;
        const auto decode_fn = [&](uint32_t row, float* dst) {
            if (row >= n_rows) {
                std::memset(dst, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                return false;
            }
            impl_->decode(data + (size_t) row * rb, dst);
            return true;
        };
        std::atomic<uint64_t> valid_rows{0};
        if (in_ram) {
            // --ple-io ram already faulted/locked every page into RAM: skip 32K+ per-row madvise syscalls and run ONE
            // thread-team pass over the whole batch.
            const unsigned use_thr = std::min<unsigned>(n_thr, (unsigned) ((n + 255) / 256));
            std::vector<std::thread> workers;
            workers.reserve(use_thr - 1u);
            auto work = [&](unsigned tid) {
                const size_t lo = (n * tid) / use_thr;
                const size_t hi = (n * (tid + 1u)) / use_thr;
                const size_t pf = (hi - lo) >= 64 ? 16 : 4;
                uint64_t ok = 0;
                for (size_t i = lo; i < hi; ++i) {
                    if (i + pf < hi && rows[i + pf] < n_rows)
                        prefetch_row_lines(data + (size_t) rows[i + pf] * rb, rb);
                    ok += decode_fn(rows[i], out + i * PLE_HEAD_DIM) ? 1u : 0u;
                }
                valid_rows.fetch_add(ok, std::memory_order_relaxed);
            };
            for (unsigned tid = 1u; tid < use_thr; ++tid) workers.emplace_back(work, tid);
            work(0u);
            for (auto& th : workers) th.join();
            strata::core::progress_beat();
            impl_->bytes_read += valid_rows.load(std::memory_order_relaxed) * (uint64_t) rb;
            return true;
        }
        hint(0, std::min(n, kWin));
        for (size_t w = 0; w < n; w += kWin) {
            if (w + kWin < n) hint(w + kWin, std::min(n, w + 2 * kWin));
            const size_t e = std::min(n, w + kWin);
            const size_t cnt = e - w;
            const unsigned use_thr = std::min<unsigned>(n_thr, (unsigned) ((cnt + 255) / 256));
            if (use_thr <= 1u) {
                uint64_t ok = 0;
                for (size_t i = w; i < e; ++i) ok += decode_fn(rows[i], out + i * PLE_HEAD_DIM) ? 1u : 0u;
                valid_rows.fetch_add(ok, std::memory_order_relaxed);
            } else {
                std::vector<std::thread> workers;
                workers.reserve(use_thr - 1u);
                auto work = [&](unsigned tid) {
                    const size_t lo = w + (cnt * tid) / use_thr;
                    const size_t hi = w + (cnt * (tid + 1u)) / use_thr;
                    uint64_t ok = 0;
                    for (size_t i = lo; i < hi; ++i) ok += decode_fn(rows[i], out + i * PLE_HEAD_DIM) ? 1u : 0u;
                    valid_rows.fetch_add(ok, std::memory_order_relaxed);
                };
                for (unsigned tid = 1u; tid < use_thr; ++tid) workers.emplace_back(work, tid);
                work(0u);
                for (auto& th : workers) th.join();
            }
            strata::core::progress_beat();
        }
        impl_->bytes_read += valid_rows.load(std::memory_order_relaxed) * (uint64_t) rb;
        return true;
    }
    if (impl_->data != nullptr && (impl_->locked || impl_->faulted)) {
        const uint8_t* data = impl_->data;
        const uint64_t n_rows = impl_->n_rows;
        const size_t rb = impl_->rb;
        uint64_t valid_rows = 0;
#if !defined(_WIN32) && defined(STRATA_Q4_LITE)
        if (g_ple_prefetch && !impl_->locked) hint_row_pages(data, n_rows, rb, rows, n);
#endif
        const size_t pf = n >= 64 ? 16 : 4;
        for (size_t i = 0; i < n; ++i) {
            if (i + pf < n && rows[i + pf] < n_rows)
                prefetch_row_lines(data + (size_t) rows[i + pf] * rb, rb);
            if (rows[i] >= n_rows) {
                std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                continue;
            }
            impl_->decode(data + (size_t) rows[i] * rb, out + i * PLE_HEAD_DIM);
            ++valid_rows;
        }
        strata::core::progress_beat();
        impl_->bytes_read += valid_rows * (uint64_t) rb;
        return true;
    }
    hint(0, std::min(n, kWin));
    for (size_t w = 0; w < n; w += kWin) {
        if (w + kWin < n) hint(w + kWin, std::min(n, w + 2 * kWin));
        const size_t e = std::min(n, w + kWin);
        for (size_t i = w; i < e; ++i) read_row(rows[i], out + i * PLE_HEAD_DIM);
        strata::core::progress_beat();   // #4682, #3952: a window of demand faults that came back is progress for the serve watchdog
    }
    return true;
}

bool PleTable::gather_raw_iq4nl(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->data == nullptr || impl_->fmt->id != PleFormat::IQ4_NL || impl_->rb != PLE_ROW_BYTES) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (g_ple_prefetch && !impl_->locked && !impl_->faulted) {
#if defined(_WIN32)
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            WIN32_MEMORY_RANGE_ENTRY e;
            e.VirtualAddress = (PVOID) (impl_->data + (size_t) rows[i] * PLE_ROW_BYTES);
            e.NumberOfBytes = PLE_ROW_BYTES;
            ranges.push_back(e);
        }
        if (!ranges.empty()) (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#else
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows[i] * PLE_ROW_BYTES);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + PLE_ROW_BYTES - p0), MADV_WILLNEED);
        }
#endif
    }
    for (size_t i = 0; i < n; ++i) {
        uint8_t* o = out + i * PLE_ROW_BYTES;
        if (rows[i] >= impl_->n_rows) {
            // a row past the table reads as +0.0f (read_row): scale 0 and code 8 (value +1) in every nibble decode to +0.0f
            // on the device, where all-zero bytes would decode to -0.0f (scale 0 times code 0's value -127)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        } else std::memcpy(o, impl_->data + (size_t) rows[i] * PLE_ROW_BYTES, PLE_ROW_BYTES);
    }
    impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES;
    return true;
}

#if defined(STRATA_Q4_PLE_BATCH_BUILD)   // SpecMoEOff++ (the q4_lite shape only, cmake/strata_geometry.cmake): every other build compiles the text it had
bool PleTable::is_iq4nl() const {
    return impl_ && impl_->fmt && impl_->fmt->id == PleFormat::IQ4_NL && impl_->rb == PLE_ROW_BYTES;
}

uint32_t PleTable::row_bytes() const {
    return impl_ ? impl_->rb : 0u;
}

bool PleTable::issue_batch_raw(const uint32_t* rows, size_t n_tokens, uint8_t* out_raw) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!rows || !out_raw || n_tokens == 0 || impl_->pending || impl_->batch_pending) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    wait_prefetches();
    impl_->batch_rows.assign(rows, rows + n);
    impl_->batch_out_raw = out_raw;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.is_open()) return false;
        impl_->batch_ticket = impl_->reader.issue(impl_->batch_rows.data(), n, out_raw);
        impl_->batch_pending = true;
        return true;
    }
    if (impl_->data == nullptr) return false;
    if (g_ple_prefetch && !impl_->locked && !impl_->faulted) {
#if defined(_WIN32)
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            WIN32_MEMORY_RANGE_ENTRY e;
            e.VirtualAddress = (PVOID) (impl_->data + (size_t) rows[i] * impl_->rb);
            e.NumberOfBytes = impl_->rb;
            ranges.push_back(e);
        }
        if (!ranges.empty()) (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#else
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows[i] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    }
    impl_->batch_pending = true;
    return true;
}

bool PleTable::collect_batch_raw(std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->batch_pending) { err = "PleTable::collect_batch_raw without issue_batch_raw"; return false; }
    impl_->batch_pending = false;
    const size_t n = impl_->batch_rows.size();
    const uint32_t rb = impl_->rb;
    const bool iq4 = (impl_->fmt->id == PleFormat::IQ4_NL && rb == PLE_ROW_BYTES);
    auto fill_zero_iq4 = [](uint8_t* o) {
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            uint8_t* blk = o + (size_t) b * 18;
            std::memset(blk, 0, 2);
            std::memset(blk + 2, 0x88, 16);
        }
    };
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->batch_ticket, err)) return false;
        if (iq4) {
            for (size_t i = 0; i < n; ++i) {
                if (impl_->batch_rows[i] >= impl_->n_rows) fill_zero_iq4(impl_->batch_out_raw + i * rb);
            }
        }
        impl_->bytes_read += (uint64_t) n * rb;
        return true;
    }
    if (impl_->data == nullptr) { err = "PleTable::collect_batch_raw: table not mapped"; return false; }
    for (size_t i = 0; i < n; ++i) {
        uint8_t* o = impl_->batch_out_raw + i * rb;
        const uint32_t r = impl_->batch_rows[i];
        if (r >= impl_->n_rows) {
            if (iq4) fill_zero_iq4(o);
            else std::memset(o, 0, rb);
        } else {
            std::memcpy(o, impl_->data + (size_t) r * rb, rb);
        }
    }
    impl_->bytes_read += (uint64_t) n * rb;
    return true;
}
#endif
namespace {
// The mapped table's raw rows `rows[0..n)` (`rb` bytes each) into `out`, a row past the table zero-filled (all-zero
// Q8_0 blocks and all-zero BF16 values both decode to +0.0f, matching read_row).  Large batches copy on up to 8 threads.
void copy_raw_rows(const uint8_t* data, uint64_t n_rows, size_t rb, const uint32_t* rows, size_t n, uint8_t* out) {
    auto copy_range = [&](size_t lo, size_t hi) {
        const size_t pf = (hi - lo) >= 64 ? 16 : 4;
        for (size_t i = lo; i < hi; ++i) {
            if (i + pf < hi && rows[i + pf] < n_rows)
                prefetch_row_lines(data + (size_t) rows[i + pf] * rb, rb);
            uint8_t* o = out + i * rb;
            if (rows[i] >= n_rows) std::memset(o, 0, rb);
            else std::memcpy(o, data + (size_t) rows[i] * rb, rb);
        }
    };
    const unsigned max_thr = std::thread::hardware_concurrency();
    const unsigned n_thr = (n >= 2048 && max_thr > 1) ? std::min(8u, max_thr) : 1u;
    if (n_thr > 1u) {
        const unsigned use_thr = std::min<unsigned>(n_thr, (unsigned) ((n + 255) / 256));
        std::vector<std::thread> workers;
        workers.reserve(use_thr - 1u);
        for (unsigned tid = 1u; tid < use_thr; ++tid) {
            workers.emplace_back([&, tid, use_thr] { copy_range((n * tid) / use_thr, (n * (tid + 1u)) / use_thr); });
        }
        copy_range(0, n / use_thr);
        for (auto& th : workers) th.join();
    } else {
        copy_range(0, n);
    }
}
// Issue OS page read-ahead for a mapped table's raw rows before copying (#10560), matching issue_batch_raw().
void prefetch_raw_rows(const uint8_t* data, uint64_t n_rows, size_t rb, const uint32_t* rows, size_t n) {
    if (n == 0) return;
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    ranges.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] >= n_rows) continue;
        WIN32_MEMORY_RANGE_ENTRY e;
        e.VirtualAddress = (PVOID) (data + (size_t) rows[i] * rb);
        e.NumberOfBytes = rb;
        ranges.push_back(e);
    }
    if (!ranges.empty()) (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#else
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] >= n_rows) continue;
        const uintptr_t r0 = (uintptr_t) (data + (size_t) rows[i] * rb);
        const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
        (void) madvise((void*) p0, (size_t) (r0 + rb - p0), MADV_WILLNEED);
    }
#endif
}
}  // namespace

bool PleTable::gather_raw_q8_0(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(STRATA_Q4_LITE)
    if (impl_->fmt->id != PleFormat::Q8_0 || impl_->rb != PLE_ROW_BYTES_Q8_0) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        if (n == 0) return true;
        if (rows == nullptr || out == nullptr || impl_->pending || !impl_->reader.is_open()) return false;
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
        if (impl_->batch_pending) return false;
#endif
        const_cast<PleTable*>(this)->wait_prefetches();
        return impl_->gather_raw_direct(rows, n, PLE_ROW_BYTES_Q8_0, out);
    }
    if (impl_->data == nullptr) return false;
#else
    if (impl_->data == nullptr || impl_->fmt->id != PleFormat::Q8_0 || impl_->rb != PLE_ROW_BYTES_Q8_0) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    const bool fast = !impl_->locked && !impl_->faulted && impl_->fast_gather();   // STRATA_PLE_FAST
    if (g_ple_prefetch && !impl_->locked && !impl_->faulted && !fast)
        prefetch_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_Q8_0, rows, n);
    std::optional<DiskWatch> watch;
    if (fast) { strata::core::sm120_fill::hit(strata::core::sm120_fill::kPleFast); watch.emplace(true); }
    copy_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_Q8_0, rows, n, out);
    if (fast && watch->waited(n)) impl_->hold = kPleHold;
#else
    if (g_ple_prefetch && !impl_->locked && !impl_->faulted)
        prefetch_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_Q8_0, rows, n);
    copy_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_Q8_0, rows, n, out);
#endif
    impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES_Q8_0;
    return true;
}

bool PleTable::gather_raw_bf16(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(STRATA_Q4_LITE)
    if (impl_->fmt->id != PleFormat::BF16 || impl_->rb != PLE_ROW_BYTES_BF16) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        if (n == 0) return true;
        if (rows == nullptr || out == nullptr || impl_->pending || !impl_->reader.is_open()) return false;
#if defined(STRATA_Q4_PLE_BATCH_BUILD)
        if (impl_->batch_pending) return false;
#endif
        const_cast<PleTable*>(this)->wait_prefetches();
        return impl_->gather_raw_direct(rows, n, PLE_ROW_BYTES_BF16, out);
    }
    if (impl_->data == nullptr) return false;
#else
    if (impl_->data == nullptr || impl_->fmt->id != PleFormat::BF16 || impl_->rb != PLE_ROW_BYTES_BF16) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    const bool fast = !impl_->locked && !impl_->faulted && impl_->fast_gather();   // STRATA_PLE_FAST
    if (g_ple_prefetch && !impl_->locked && !impl_->faulted && !fast)
        prefetch_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_BF16, rows, n);
    std::optional<DiskWatch> watch;
    if (fast) { strata::core::sm120_fill::hit(strata::core::sm120_fill::kPleFast); watch.emplace(true); }
    copy_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_BF16, rows, n, out);
    if (fast && watch->waited(n)) impl_->hold = kPleHold;
#else
    if (g_ple_prefetch && !impl_->locked && !impl_->faulted)
        prefetch_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_BF16, rows, n);
    copy_raw_rows(impl_->data, impl_->n_rows, PLE_ROW_BYTES_BF16, rows, n, out);
#endif
    impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES_BF16;
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);   // issue + collect as one
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) NG_N_EMBD * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (impl_->data != nullptr && impl_->fast()) {   // STRATA_PLE_FAST
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kPleFast);
        for (int h = 0; h < PLE_N_HEADS; ++h)
            if (rows16[h] < impl_->n_rows) prefetch_whole_row(impl_->data + (size_t) rows16[h] * impl_->rb, impl_->rb);
    } else
#endif
    if (impl_->data != nullptr && g_ple_prefetch && !impl_->locked && !impl_->faulted) {
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#else
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows16[h] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    }
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * PLE_HEAD_DIM);
}

}  // namespace strata::kernels
