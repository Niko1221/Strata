// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/memory.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>
#include <stdexcept>

#if defined(__AVX__) && !defined(__AVX2__)
#include <immintrin.h>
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
    // no clamp, no scale. Bytes are assembled little-endian explicitly rather than reinterpreted, so this is the
    // same on a big-endian host.
    for (int j = 0; j < PLE_HEAD_DIM; ++j) {
        const uint32_t bits = (uint32_t) row[2 * j] | ((uint32_t) row[2 * j + 1] << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out160[j] = v;
    }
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
        out += std::strcmp(f.gguf_type, "I8") == 0 ? (f.id == PleFormat::NVFP4 ? "NVFP4 (I8)" : "FP8 (I8)") : f.name;
    }
    return out;
}

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES && PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_FP8, "row buffers too small");

namespace {

constexpr char kPleMaskMagic[8]   = {'P', 'L', 'M', 'A', 'S', 'K', '0', '1'};
constexpr char kPleBundleMagic[8] = {'P', 'L', 'B', 'N', 'D', 'L', '0', '1'};
constexpr char kApleMagic[8]      = {'S', 'T', 'R', 'A', 'T', 'A', 'P', '1'};
constexpr uint32_t kApleVersionV1 = 1u;
constexpr uint32_t kApleVersionV2 = 2u;
constexpr uint32_t kApleVersionV3 = 3u;

// Mixed-precision tier formats:
//   Tier 1 (Hot from high-prec source): Q5_0 (22 B / 32 vals = 88 B/row for 128-dim, 5.50 bpw)
//   Tier 2 (Warm from high-prec source): Q4_0 (18 B / 32 vals = 72 B/row for 128-dim, 4.50 bpw)
//   Tier 3 (Cold): Q2_NL Lloyd-Max (10 B / 32 vals = 40 B/row for 128-dim, 2.50 bpw)
constexpr uint32_t kQ50RowBytes = (PLE_HEAD_DIM / 32) * 22u;
constexpr uint32_t kQ40RowBytes = (PLE_HEAD_DIM / 32) * 18u;
constexpr uint32_t kQ2NlBlockBytes = 10u;
constexpr uint32_t kQ2NlRowBytes = (PLE_HEAD_DIM / 32) * kQ2NlBlockBytes;  // 40 B for 128-dim
constexpr float kQ2NlLevels[4] = {-1.0f, -0.30f, 0.30f, 1.0f};

inline void q5_0_quant_row(const float* in, uint8_t* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const float* x = in + b * 32;
        uint8_t* blk = out + (size_t) b * 22u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 15.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        const uint16_t dbits = f16_from_f32(d);
        std::memcpy(blk, &dbits, 2);
        uint32_t qh = 0;
        uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp((int) std::lround(x[j] * id) + 16, 0, 31);
            const int q1 = std::clamp((int) std::lround(x[j + 16] * id) + 16, 0, 31);
            qs[j] = (uint8_t) ((q0 & 15) | ((q1 & 15) << 4));
            if (q0 & 16) qh |= (1u << j);
            if (q1 & 16) qh |= (1u << (j + 16));
        }
        std::memcpy(blk + 2, &qh, 4);
    }
}

inline void q4_0_quant_row(const float* in, uint8_t* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const float* x = in + b * 32;
        uint8_t* blk = out + (size_t) b * 18u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 7.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        const uint16_t dbits = f16_from_f32(d);
        std::memcpy(blk, &dbits, 2);
        uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp((int) std::lround(x[j] * id) + 8, 0, 15);
            const int q1 = std::clamp((int) std::lround(x[j + 16] * id) + 8, 0, 15);
            qs[j] = (uint8_t) ((q0 & 15) | ((q1 & 15) << 4));
        }
    }
}

inline void q5_0_dequant_row(const uint8_t* row, float* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b)
        strata::dequantize_q5_0(row + (size_t) b * 22u, out + b * 32);
}

inline void q4_0_dequant_row(const uint8_t* row, float* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b)
        strata::dequantize_q4_0(row + (size_t) b * 18u, out + b * 32);
}

inline void q2nl_quant_row(const float* in, uint8_t* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const float* x = in + b * 32;
        uint8_t* blk = out + (size_t) b * kQ2NlBlockBytes;
        float sum_sq = 0.0f;
        for (int j = 0; j < 32; ++j) sum_sq += x[j] * x[j];
        const float rms = std::sqrt(sum_sq * (1.0f / 32.0f));
        if (!(rms > 1e-12f)) {
            std::memset(blk, 0, kQ2NlBlockBytes);
            continue;
        }
        const float s0 = 1.51f * rms;
        const float thr = 0.65f * s0;
        uint8_t codes[32];
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = x[j];
            const uint8_t c = (v < -thr) ? 0u : (v < 0.0f) ? 1u : (v < thr) ? 2u : 3u;
            codes[j] = c;
            const float q = kQ2NlLevels[c];
            num += v * q;
            den += q * q;
        }
        const float d = den > 0.0f ? (num / den) : s0;
        const uint16_t dbits = f16_from_f32(d);
        std::memcpy(blk, &dbits, 2);
        uint8_t* qs = blk + 2;
        for (int j = 0; j < 8; ++j) {
            qs[j] = (uint8_t) (codes[j * 4] | (codes[j * 4 + 1] << 2) |
                               (codes[j * 4 + 2] << 4) | (codes[j * 4 + 3] << 6));
        }
    }
}

inline void q2nl_dequant_row(const uint8_t* row, float* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kQ2NlBlockBytes;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const float lut[4] = {-d, -0.30f * d, 0.30f * d, d};
        const uint8_t* qs = blk + 2;
        float* dst = out + b * 32;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = qs[j];
            dst[j * 4 + 0] = lut[byte & 3u];
            dst[j * 4 + 1] = lut[(byte >> 2) & 3u];
            dst[j * 4 + 2] = lut[(byte >> 4) & 3u];
            dst[j * 4 + 3] = lut[(byte >> 6) & 3u];
        }
    }
}

struct PleMaskHeader {
    char magic[8];
    uint64_t n_rows;
    uint64_t n_set;
    uint64_t reserved;
};
static_assert(sizeof(PleMaskHeader) == 32, "PleMaskHeader must be 32 bytes");

struct PleBundleHeader {
    char magic[8];
    uint64_t n2;
    uint64_t n3;
    uint64_t reserved;
};
static_assert(sizeof(PleBundleHeader) == 32, "PleBundleHeader must be 32 bytes");

struct ApleHeader {
    char magic[8];
    uint32_t version;
    uint32_t row_bytes;        // hot row bytes (e.g. 72 for IQ4_NL, 88 for Q5_0 in v3)
    uint64_t n_rows;
    uint64_t n_hot;
    uint64_t src_file_size;
    uint64_t mask_hash;
    uint32_t cold_row_bytes;   // 0 for v1; kQ2NlRowBytes (40) for v2/v3
    uint32_t warm_row_bytes;   // 0 for v1/v2; kQ40RowBytes (72) for v3
    uint64_t n_warm;           // 0 for v1/v2; warm-only row count for v3
};
static_assert(sizeof(ApleHeader) == 64, "ApleHeader must be 64 bytes");

uint64_t fnv1a_64(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h == 0 ? 1ull : h;
}

bool read_exact_chunked(std::ifstream& f, void* dst, uint64_t bytes) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t rem = bytes;
    constexpr uint64_t kChunk = 64ull << 20;
    while (rem > 0) {
        const uint64_t take = std::min(rem, kChunk);
        f.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(take));
        if ((uint64_t) f.gcount() != take) return false;
        out += take;
        rem -= take;
    }
    return true;
}

bool write_exact_chunked(std::ofstream& f, const void* src, uint64_t bytes) {
    const uint8_t* in = static_cast<const uint8_t*>(src);
    uint64_t rem = bytes;
    constexpr uint64_t kChunk = 64ull << 20;
    while (rem > 0) {
        const uint64_t take = std::min(rem, kChunk);
        f.write(reinterpret_cast<const char*>(in), static_cast<std::streamsize>(take));
        if (!f) return false;
        in += take;
        rem -= take;
    }
    return true;
}

bool replace_file_atomic(const std::string& tmp_path, const std::string& dst_path, std::string& err) {
#if defined(_WIN32)
    if (!MoveFileExA(tmp_path.c_str(), dst_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        err = "MoveFileExA failed with error " + std::to_string(GetLastError());
        return false;
    }
    return true;
#else
    if (std::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        err = std::string("rename failed: ") + std::strerror(errno);
        return false;
    }
    return true;
#endif
}

}  // namespace

struct PleTable::Impl {
    GgufFile* file = nullptr;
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
    bool locked = false;
    bool faulted = false;   // true when --ple-io ram already touched/locked every page in RAM (skip per-row madvise!)
    // Adaptive PLE hot RAM tier (.aple + --ple-mask): O(1) bitmap+rank lookup into dense `hot_data`;
    // misses either fall back to Direct SSD, decode from in-RAM Q2_NL `cold_data` (v2), or return 0.0.
    bool hot_active = false;
    bool hot_is_q50 = false;   // true in v3 when high-prec source was re-quantized to Q5_0 for Hot tier
    bool hot_miss_zero = false;
    bool warm_active = false;  // true in v3 when Tier 2 (Warm Q4_0) is distinct from Tier 1 (Hot Q5_0)
    bool cold_active = false;
    uint32_t hot_rb = PLE_ROW_BYTES;
    uint32_t warm_rb = 0;
    uint32_t cold_rb = 0;
    uint64_t hot_n_rows = 0;
    uint64_t warm_n_rows = 0;
    uint64_t cold_n_rows = 0;
    std::vector<uint64_t> hot_bm;
    std::vector<uint32_t> hot_rank;
    std::vector<uint8_t> hot_data;
    std::vector<uint64_t> warm_bm;
    std::vector<uint32_t> warm_rank;
    std::vector<uint8_t> warm_data;
    std::vector<uint8_t> cold_data;
    // Cache-line Bundle Table (mix2 / mix3): packs all 8 heads of top n-grams contiguously (1 DRAM burst instead of 8 random misses)
    struct BundleTable {
        static constexpr uint64_t kEmpty = 0xFFFFFFFFFFFFFFFFull;
        uint32_t mask = 0;
        uint32_t row_bytes = 0;
        uint32_t count = 0;
        std::vector<uint64_t> keys;
        std::vector<uint32_t> vals;
        std::vector<uint8_t> data;
        bool active() const { return count > 0 && !keys.empty(); }
        uint64_t bytes() const {
            return (uint64_t) data.size() + (uint64_t) keys.size() * sizeof(uint64_t) +
                   (uint64_t) vals.size() * sizeof(uint32_t);
        }
        void clear() {
            mask = 0; row_bytes = 0; count = 0;
            keys.clear(); keys.shrink_to_fit();
            vals.clear(); vals.shrink_to_fit();
            data.clear(); data.shrink_to_fit();
        }
        static inline uint64_t mix64(uint64_t k) {
            k ^= k >> 33; k *= 0xff51afd7ed558ccdull;
            k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull;
            k ^= k >> 33; return k;
        }
        const uint8_t* find(uint32_t r0, uint32_t r1) const {
            if (!active()) return nullptr;
            const uint64_t key = ((uint64_t) r0 << 32) | (uint64_t) r1;
            uint32_t slot = (uint32_t) mix64(key) & mask;
            for (;;) {
                const uint64_t k = keys[slot];
                if (k == key) return data.data() + (size_t) vals[slot] * 8u * row_bytes;
                if (k == kEmpty) return nullptr;
                slot = (slot + 1u) & mask;
            }
        }
    };
    BundleTable bundle2, bundle3;
    mutable uint64_t bundle_hits = 0;
    mutable uint64_t hot_hits = 0;
    mutable uint64_t hot_misses = 0;
    uint32_t issue_miss_rows[PLE_N_HEADS] = {};
    uint8_t issue_miss_pos[PLE_N_HEADS] = {};
    uint8_t issue_miss_raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    int issue_miss_count = 0;
    uint32_t issue_zero_mask = 0;
    float issue_decoded[PLE_N_HEADS * PLE_HEAD_DIM] = {};
    // the table is shared by the prompt path and the decode windows; they can use it at once (one on a worker thread)
    std::recursive_mutex mu;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    static constexpr size_t kMaxPrefetch = 16;
    size_t n_prefetch = 0;
    strata::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch][PLE_N_HEADS] = {};
    uint32_t prefetch_miss_rows[kMaxPrefetch][PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch][PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    float scale = 1.0f;               // the FP8 table's one scale
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    void decode(const uint8_t* row, float* out160) const { fmt->dequant(row, scale, out160); }

    void decode_hot(const uint8_t* row, float* out160) const {
        if (hot_is_q50) q5_0_dequant_row(row, out160);
        else decode(row, out160);
    }

    static uint32_t bm_rank_before(const std::vector<uint64_t>& bm, const std::vector<uint32_t>& rank, uint64_t row) {
        const size_t w_idx = (size_t) (row >> 6);
        const uint64_t bit = 1ull << (row & 63);
        const size_t sb = w_idx >> 3;
        uint32_t idx = rank[sb];
        const size_t base = sb << 3;
        for (size_t k = base; k < w_idx; ++k) idx += (uint32_t) std::popcount(bm[k]);
        idx += (uint32_t) std::popcount(bm[w_idx] & (bit - 1));
        return idx;
    }

    static uint64_t build_bm_rank(const std::vector<uint64_t>& bm, std::vector<uint32_t>& rank) {
        const size_t n_words = bm.size();
        const size_t n_super = (n_words + 7) / 8;
        rank.resize(n_super);
        uint32_t acc = 0;
        for (size_t sb = 0; sb < n_super; ++sb) {
            rank[sb] = acc;
            const size_t lo = sb << 3;
            const size_t hi = std::min(n_words, lo + 8);
            for (size_t k = lo; k < hi; ++k) acc += (uint32_t) std::popcount(bm[k]);
        }
        return acc;
    }

    uint32_t hot_rank_before(uint64_t row) const { return bm_rank_before(hot_bm, hot_rank, row); }

    const uint8_t* hot_lookup(uint32_t row) const {
        if (!hot_active || row >= n_rows) return nullptr;
        const size_t w_idx = (size_t) (row >> 6);
        const uint64_t bit = 1ull << (row & 63);
        const uint64_t w = hot_bm[w_idx];
        if ((w & bit) == 0) return nullptr;
        const size_t sb = w_idx >> 3;
        uint32_t idx = hot_rank[sb];
        const size_t base = sb << 3;
        for (size_t k = base; k < w_idx; ++k) idx += (uint32_t) std::popcount(hot_bm[k]);
        idx += (uint32_t) std::popcount(w & (bit - 1));
        return hot_data.data() + (size_t) idx * hot_rb;
    }

    bool decode_hot_or_cold(uint32_t row, float* out160, bool& was_hot) const {
        if (!hot_active || row >= n_rows) {
            was_hot = false;
            return false;
        }
        const size_t w_idx = (size_t) (row >> 6);
        const uint64_t bit = 1ull << (row & 63);
        const uint64_t w = hot_bm[w_idx];
        const size_t sb = w_idx >> 3;
        uint32_t h_idx = hot_rank[sb];
        const size_t base = sb << 3;
        for (size_t k = base; k < w_idx; ++k) h_idx += (uint32_t) std::popcount(hot_bm[k]);
        h_idx += (uint32_t) std::popcount(w & (bit - 1));
        if ((w & bit) != 0) {
            decode_hot(hot_data.data() + (size_t) h_idx * hot_rb, out160);
            was_hot = true;
            return true;
        }
        uint32_t w_idx_rank = 0;
        if (warm_active) {
            const uint64_t ww = warm_bm[w_idx];
            w_idx_rank = warm_rank[sb];
            for (size_t k = base; k < w_idx; ++k) w_idx_rank += (uint32_t) std::popcount(warm_bm[k]);
            w_idx_rank += (uint32_t) std::popcount(ww & (bit - 1));
            if ((ww & bit) != 0) {
                q4_0_dequant_row(warm_data.data() + (size_t) w_idx_rank * warm_rb, out160);
                was_hot = true;
                return true;
            }
        }
        was_hot = false;
        if (cold_active) {
            const uint32_t c_idx = row - h_idx - w_idx_rank;
            q2nl_dequant_row(cold_data.data() + (size_t) c_idx * cold_rb, out160);
            return true;
        }
        return false;
    }

    void build_hot_rank() {
        hot_n_rows = build_bm_rank(hot_bm, hot_rank);
    }

    void clear_hot() {
        hot_active = false;
        hot_is_q50 = false;
        hot_miss_zero = false;
        warm_active = false;
        cold_active = false;
        hot_rb = PLE_ROW_BYTES;
        warm_rb = 0;
        cold_rb = 0;
        hot_n_rows = 0;
        warm_n_rows = 0;
        cold_n_rows = 0;
        hot_hits = 0;
        hot_misses = 0;
        issue_miss_count = 0;
        issue_zero_mask = 0;
        hot_bm.clear(); hot_bm.shrink_to_fit();
        hot_rank.clear(); hot_rank.shrink_to_fit();
        hot_data.clear(); hot_data.shrink_to_fit();
        warm_bm.clear(); warm_bm.shrink_to_fit();
        warm_rank.clear(); warm_rank.shrink_to_fit();
        warm_data.clear(); warm_data.shrink_to_fit();
        cold_data.clear(); cold_data.shrink_to_fit();
        bundle2.clear();
        bundle3.clear();
        bundle_hits = 0;
    }

    void load_bundles_from_hot(const std::vector<std::string>& bundle_paths) {
        if (!hot_active || bundle_paths.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> raw2, raw3;
        for (const std::string& bp : bundle_paths) {
            std::ifstream f(bp, std::ios::binary | std::ios::ate);
            if (!f) {
                std::fprintf(stderr, "strata ple: warning: cannot open bundle file %s\n", bp.c_str());
                continue;
            }
            const uint64_t fsize = (uint64_t) f.tellg();
            if (fsize < sizeof(PleBundleHeader)) continue;
            f.seekg(0, std::ios::beg);
            PleBundleHeader hdr{};
            if (!read_exact_chunked(f, &hdr, sizeof(hdr)) ||
                std::memcmp(hdr.magic, kPleBundleMagic, sizeof(kPleBundleMagic)) != 0) {
                std::fprintf(stderr, "strata ple: warning: invalid bundle header in %s\n", bp.c_str());
                continue;
            }
            const uint64_t want = sizeof(PleBundleHeader) + (hdr.n2 + hdr.n3) * 8ull * sizeof(uint32_t);
            if (fsize != want) {
                std::fprintf(stderr, "strata ple: warning: bundle size mismatch in %s\n", bp.c_str());
                continue;
            }
            const size_t o2 = raw2.size(), o3 = raw3.size();
            raw2.resize(o2 + (size_t) hdr.n2 * 8u);
            raw3.resize(o3 + (size_t) hdr.n3 * 8u);
            if (hdr.n2 > 0) read_exact_chunked(f, raw2.data() + o2, hdr.n2 * 8ull * sizeof(uint32_t));
            if (hdr.n3 > 0) read_exact_chunked(f, raw3.data() + o3, hdr.n3 * 8ull * sizeof(uint32_t));
        }
        auto build_one = [&](const std::vector<uint32_t>& raw, BundleTable& bt) {
            const size_t n_in = raw.size() / 8u;
            if (n_in == 0) return;
            size_t cap = 1024;
            while (cap < n_in * 2u) cap <<= 1;
            bt.mask = (uint32_t) (cap - 1u);
            bt.row_bytes = hot_rb;
            bt.keys.assign(cap, BundleTable::kEmpty);
            bt.vals.assign(cap, 0u);
            bt.data.reserve(n_in * 8u * hot_rb);
            bt.count = 0;
            for (size_t i = 0; i < n_in; ++i) {
                const uint32_t* r8 = raw.data() + i * 8u;
                const uint8_t* ptrs[8];
                bool all_hot = true;
                for (int g = 0; g < 8; ++g) {
                    ptrs[g] = hot_lookup(r8[g]);
                    if (ptrs[g] == nullptr) { all_hot = false; break; }
                }
                if (!all_hot) continue;
                const uint64_t key = ((uint64_t) r8[0] << 32) | (uint64_t) r8[1];
                uint32_t slot = (uint32_t) BundleTable::mix64(key) & bt.mask;
                bool dup = false;
                while (bt.keys[slot] != BundleTable::kEmpty) {
                    if (bt.keys[slot] == key) { dup = true; break; }
                    slot = (slot + 1u) & bt.mask;
                }
                if (dup) continue;
                const uint32_t idx = bt.count++;
                bt.keys[slot] = key;
                bt.vals[slot] = idx;
                const size_t off = bt.data.size();
                bt.data.resize(off + 8u * hot_rb);
                for (int g = 0; g < 8; ++g)
                    std::memcpy(bt.data.data() + off + (size_t) g * hot_rb, ptrs[g], hot_rb);
            }
            bt.data.shrink_to_fit();
        };
        build_one(raw2, bundle2);
        build_one(raw3, bundle3);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gib = (double) (bundle2.bytes() + bundle3.bytes()) / 1073741824.0;
        std::fprintf(stderr, "strata ple: cache-line bundles loaded (%u 2-gram + %u 3-gram = %.2f GiB contiguous) in %.2f s\n",
                     bundle2.count, bundle3.count, gib, dt);
    }

    static bool load_masks(const std::vector<std::string>& mask_paths, uint64_t expected_rows,
                           std::vector<uint64_t>& out_bm, uint64_t& out_hash, std::string& err) {
        const size_t n_words = (size_t) ((expected_rows + 63ull) / 64ull);
        out_bm.assign(n_words, 0ull);
        std::vector<uint64_t> tmp(n_words);
        for (const std::string& mp : mask_paths) {
            std::ifstream f(mp, std::ios::binary | std::ios::ate);
            if (!f) {
                err = "cannot open PLE mask " + mp;
                return false;
            }
            const uint64_t fsize = (uint64_t) f.tellg();
            const uint64_t want_size = sizeof(PleMaskHeader) + (uint64_t) n_words * sizeof(uint64_t);
            if (fsize != want_size) {
                err = "PLE mask " + mp + " size mismatch (" + std::to_string(fsize) + " B, expected " +
                      std::to_string(want_size) + " B for " + std::to_string(expected_rows) + " rows)";
                return false;
            }
            f.seekg(0, std::ios::beg);
            PleMaskHeader hdr{};
            if (!read_exact_chunked(f, &hdr, sizeof(hdr))) {
                err = "failed reading header of PLE mask " + mp;
                return false;
            }
            if (std::memcmp(hdr.magic, kPleMaskMagic, sizeof(kPleMaskMagic)) != 0 || hdr.n_rows != expected_rows) {
                err = "PLE mask " + mp + " has bad magic or n_rows (" + std::to_string(hdr.n_rows) + " != " +
                      std::to_string(expected_rows) + ")";
                return false;
            }
            if (!read_exact_chunked(f, tmp.data(), (uint64_t) n_words * sizeof(uint64_t))) {
                err = "failed reading bitmap of PLE mask " + mp;
                return false;
            }
            for (size_t i = 0; i < n_words; ++i) out_bm[i] |= tmp[i];
        }
        const unsigned rem_bits = (unsigned) (expected_rows & 63ull);
        if (rem_bits != 0 && n_words > 0) out_bm[n_words - 1] &= (1ull << rem_bits) - 1ull;
        out_hash = fnv1a_64(out_bm.data(), n_words * sizeof(uint64_t));
        return true;
    }

    bool try_load_aple(const std::string& aple_path, uint64_t expected_rows, uint32_t expected_rb,
                       uint64_t expected_src_size, uint64_t expected_mask_hash, bool want_cold_q2, bool want_v3, std::string& why) {
        std::ifstream f(aple_path, std::ios::binary | std::ios::ate);
        if (!f) { why = "cannot open"; return false; }
        const uint64_t fsize = (uint64_t) f.tellg();
        if (fsize < sizeof(ApleHeader)) { why = "truncated header"; return false; }
        f.seekg(0, std::ios::beg);
        ApleHeader hdr{};
        if (!read_exact_chunked(f, &hdr, sizeof(hdr))) { why = "header read failed"; return false; }
        if (std::memcmp(hdr.magic, kApleMagic, sizeof(kApleMagic)) != 0 ||
            (hdr.version != kApleVersionV1 && hdr.version != kApleVersionV2 && hdr.version != kApleVersionV3)) {
            why = "bad magic or version";
            return false;
        }
        const bool is_v3 = (hdr.version == kApleVersionV3);
        const bool valid_hot_rb = is_v3 ? (hdr.row_bytes == kQ50RowBytes || hdr.row_bytes == expected_rb) : (hdr.row_bytes == expected_rb);
        if (hdr.n_rows != expected_rows || !valid_hot_rb || hdr.src_file_size != expected_src_size) {
            why = "source GGUF mismatch";
            return false;
        }
        if (expected_mask_hash != 0 && hdr.mask_hash != expected_mask_hash) {
            why = "mask hash changed";
            return false;
        }
        const bool has_cold = (hdr.version >= kApleVersionV2 && hdr.cold_row_bytes == kQ2NlRowBytes);
        const bool has_warm = (is_v3 && hdr.warm_row_bytes == kQ40RowBytes && hdr.n_warm > 0);
        if (want_cold_q2 && !has_cold) { why = "v1 aple has no Q2_NL cold tier"; return false; }
        if (want_v3 && !is_v3) { why = "rebuilding for 3-tier v3"; return false; }
        if (hdr.version >= kApleVersionV2 && !has_cold) { why = "unsupported cold_row_bytes"; return false; }
        const size_t n_words = (size_t) ((expected_rows + 63ull) / 64ull);
        const size_t n_super = (n_words + 7) / 8;
        const uint64_t n_warm_u = has_warm ? hdr.n_warm : 0ull;
        const uint64_t n_cold = has_cold ? (expected_rows - hdr.n_hot - n_warm_u) : 0ull;
        const uint64_t hot_bytes_sz = hdr.n_hot * (uint64_t) hdr.row_bytes;
        const uint64_t warm_bytes_sz = n_warm_u * (uint64_t) hdr.warm_row_bytes;
        const uint64_t cold_bytes_sz = n_cold * (uint64_t) hdr.cold_row_bytes;
        const uint64_t warm_meta = has_warm ? ((uint64_t) n_words * sizeof(uint64_t) + (uint64_t) n_super * sizeof(uint32_t)) : 0ull;
        const uint64_t want_size = sizeof(ApleHeader) + (uint64_t) n_words * sizeof(uint64_t) +
                                   (uint64_t) n_super * sizeof(uint32_t) + hot_bytes_sz +
                                   warm_meta + warm_bytes_sz + cold_bytes_sz;
        if (fsize != want_size) { why = "file size mismatch"; return false; }
        hot_bm.resize(n_words);
        hot_rank.resize(n_super);
        hot_data.resize((size_t) hot_bytes_sz);
        if (has_warm) {
            warm_bm.resize(n_words);
            warm_rank.resize(n_super);
            warm_data.resize((size_t) warm_bytes_sz);
        }
        if (has_cold) cold_data.resize((size_t) cold_bytes_sz);
        if (!read_exact_chunked(f, hot_bm.data(), (uint64_t) n_words * sizeof(uint64_t)) ||
            !read_exact_chunked(f, hot_rank.data(), (uint64_t) n_super * sizeof(uint32_t)) ||
            !read_exact_chunked(f, hot_data.data(), hot_bytes_sz) ||
            (has_warm && (!read_exact_chunked(f, warm_bm.data(), (uint64_t) n_words * sizeof(uint64_t)) ||
                          !read_exact_chunked(f, warm_rank.data(), (uint64_t) n_super * sizeof(uint32_t)) ||
                          !read_exact_chunked(f, warm_data.data(), warm_bytes_sz))) ||
            (has_cold && !read_exact_chunked(f, cold_data.data(), cold_bytes_sz))) {
            clear_hot();
            why = "body read failed";
            return false;
        }
        hot_n_rows = hdr.n_hot;
        hot_rb = hdr.row_bytes;
        hot_is_q50 = is_v3 && (hdr.row_bytes == kQ50RowBytes) && (fmt->id != PleFormat::Q5_0);
        hot_active = hot_n_rows > 0;
        warm_active = has_warm;
        warm_rb = has_warm ? kQ40RowBytes : 0u;
        warm_n_rows = n_warm_u;
        cold_active = has_cold && n_cold > 0;
        cold_rb = cold_active ? kQ2NlRowBytes : 0u;
        cold_n_rows = cold_active ? n_cold : 0ull;
        return hot_active;
    }

    bool build_hot_from_gguf(const std::string& gguf_path, uint64_t tbl_off, uint64_t expected_rows,
                             uint32_t expected_rb, bool build_cold_q2, bool build_v3_q50, std::string& err) {
        if (hot_n_rows == 0) {
            clear_hot();
            return true;
        }
        std::ifstream f(gguf_path, std::ios::binary);
        if (!f) {
            err = "cannot open " + gguf_path + " for Adaptive PLE scan";
            clear_hot();
            return false;
        }
        f.seekg((std::streamoff) tbl_off, std::ios::beg);
        if (!f) {
            err = "seek failed in " + gguf_path + " for Adaptive PLE scan";
            clear_hot();
            return false;
        }
        const bool has_warm = build_v3_q50 && warm_n_rows > 0;
        const uint32_t dst_hot_rb = build_v3_q50 ? kQ50RowBytes : expected_rb;
        const uint64_t rows_per_chunk = std::max<uint64_t>(64ull, (((64ull << 20) / expected_rb) / 64ull) * 64ull);
        std::vector<uint8_t> buf((size_t) (rows_per_chunk * expected_rb));
        hot_data.resize((size_t) (hot_n_rows * (uint64_t) dst_hot_rb));
        if (has_warm) warm_data.resize((size_t) (warm_n_rows * (uint64_t) kQ40RowBytes));
        const uint64_t want_cold = build_cold_q2 ? (expected_rows - hot_n_rows - (has_warm ? warm_n_rows : 0ull)) : 0ull;
        if (build_cold_q2 && want_cold > 0) {
            cold_data.resize((size_t) (want_cold * (uint64_t) kQ2NlRowBytes));
        }
        const bool parallel = build_cold_q2 || build_v3_q50;
        const unsigned n_thr = parallel ? std::max(1u, std::min(16u, std::thread::hardware_concurrency())) : 1u;
        uint64_t out_idx = 0;
        for (uint64_t r0 = 0; r0 < expected_rows; r0 += rows_per_chunk) {
            const uint64_t cnt = std::min(rows_per_chunk, expected_rows - r0);
            const uint64_t bytes = cnt * (uint64_t) expected_rb;
            if (!read_exact_chunked(f, buf.data(), bytes)) {
                err = "short read scanning " + gguf_path + " for Adaptive PLE";
                clear_hot();
                return false;
            }
            if (!parallel) {
                const size_t w0 = (size_t) (r0 >> 6);
                const size_t w1 = (size_t) ((r0 + cnt + 63ull) >> 6);
                for (size_t wi = w0; wi < w1; ++wi) {
                    uint64_t w = hot_bm[wi];
                    while (w != 0) {
                        const unsigned b = (unsigned) std::countr_zero(w);
                        w &= w - 1;
                        const uint64_t row = ((uint64_t) wi << 6) + b;
                        if (row < r0 || row >= r0 + cnt) continue;
                        std::memcpy(hot_data.data() + (size_t) out_idx * dst_hot_rb,
                                    buf.data() + (size_t) (row - r0) * expected_rb, expected_rb);
                        ++out_idx;
                    }
                }
            } else {
                const uint64_t words_in_chunk = (cnt + 63ull) >> 6;
                const unsigned use_thr = std::min<unsigned>(n_thr, (unsigned) std::max<uint64_t>(1ull, words_in_chunk / 64ull));
                std::vector<std::thread> workers;
                workers.reserve(use_thr > 1 ? use_thr - 1 : 0);
                auto work = [&](unsigned tid) {
                    const uint64_t w_lo = (words_in_chunk * tid) / use_thr;
                    const uint64_t w_hi = (words_in_chunk * (tid + 1u)) / use_thr;
                    const uint64_t tr0 = r0 + (w_lo << 6);
                    const uint64_t tr1 = std::min(r0 + cnt, r0 + (w_hi << 6));
                    if (tr0 >= tr1) return;
                    uint64_t h_out = hot_rank_before(tr0);
                    uint64_t w_out = has_warm ? bm_rank_before(warm_bm, warm_rank, tr0) : 0ull;
                    uint64_t c_out = tr0 - h_out - w_out;
                    float tmp[PLE_HEAD_DIM];
                    for (uint64_t row = tr0; row < tr1; ++row) {
                        const uint8_t* src = buf.data() + (size_t) (row - r0) * expected_rb;
                        const size_t wi = (size_t) (row >> 6);
                        const uint64_t bit = 1ull << (row & 63);
                        if ((hot_bm[wi] & bit) != 0) {
                            if (build_v3_q50 && fmt->id != PleFormat::Q5_0) {
                                decode(src, tmp);
                                q5_0_quant_row(tmp, hot_data.data() + (size_t) h_out * dst_hot_rb);
                            } else {
                                std::memcpy(hot_data.data() + (size_t) h_out * dst_hot_rb, src, dst_hot_rb);
                            }
                            ++h_out;
                        } else if (has_warm && (warm_bm[wi] & bit) != 0) {
                            decode(src, tmp);
                            q4_0_quant_row(tmp, warm_data.data() + (size_t) w_out * kQ40RowBytes);
                            ++w_out;
                        } else if (build_cold_q2) {
                            decode(src, tmp);
                            q2nl_quant_row(tmp, cold_data.data() + (size_t) c_out * kQ2NlRowBytes);
                            ++c_out;
                        }
                    }
                };
                for (unsigned tid = 1u; tid < use_thr; ++tid) workers.emplace_back(work, tid);
                work(0u);
                for (auto& th : workers) th.join();
            }
            strata::core::progress_beat();
        }
        f.close();
        if (!parallel && out_idx != hot_n_rows) {
            err = "Adaptive PLE scan row count mismatch (" + std::to_string(out_idx) + " != " +
                  std::to_string(hot_n_rows) + ")";
            clear_hot();
            return false;
        }
        hot_active = true;
        hot_rb = dst_hot_rb;
        hot_is_q50 = build_v3_q50 && (fmt->id != PleFormat::Q5_0);
        warm_active = has_warm;
        warm_rb = has_warm ? kQ40RowBytes : 0u;
        cold_active = build_cold_q2 && want_cold > 0;
        cold_rb = cold_active ? kQ2NlRowBytes : 0u;
        cold_n_rows = cold_active ? want_cold : 0ull;
        return true;
    }

    bool save_aple(const std::string& aple_path, uint64_t expected_src_size, uint64_t mask_hash,
                   std::string& err) const {
        const std::string tmp_path = aple_path + ".tmp";
        {
            std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
            if (!f) { err = "cannot create " + tmp_path; return false; }
            ApleHeader hdr{};
            std::memcpy(hdr.magic, kApleMagic, sizeof(kApleMagic));
            hdr.version = (warm_active || hot_is_q50) ? kApleVersionV3 : (cold_active ? kApleVersionV2 : kApleVersionV1);
            hdr.row_bytes = hot_rb;
            hdr.n_rows = n_rows;
            hdr.n_hot = hot_n_rows;
            hdr.src_file_size = expected_src_size;
            hdr.mask_hash = mask_hash;
            hdr.cold_row_bytes = cold_active ? cold_rb : 0u;
            hdr.warm_row_bytes = warm_active ? warm_rb : 0u;
            hdr.n_warm = warm_active ? warm_n_rows : 0ull;
            if (!write_exact_chunked(f, &hdr, sizeof(hdr)) ||
                !write_exact_chunked(f, hot_bm.data(), (uint64_t) hot_bm.size() * sizeof(uint64_t)) ||
                !write_exact_chunked(f, hot_rank.data(), (uint64_t) hot_rank.size() * sizeof(uint32_t)) ||
                !write_exact_chunked(f, hot_data.data(), (uint64_t) hot_data.size()) ||
                (warm_active && (!write_exact_chunked(f, warm_bm.data(), (uint64_t) warm_bm.size() * sizeof(uint64_t)) ||
                                 !write_exact_chunked(f, warm_rank.data(), (uint64_t) warm_rank.size() * sizeof(uint32_t)) ||
                                 !write_exact_chunked(f, warm_data.data(), (uint64_t) warm_data.size()))) ||
                (cold_active && !write_exact_chunked(f, cold_data.data(), (uint64_t) cold_data.size()))) {
                err = "write failed on " + tmp_path;
                return false;
            }
            f.flush();
            if (!f) { err = "flush failed on " + tmp_path; return false; }
        }
        return replace_file_atomic(tmp_path, aple_path, err);
    }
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
    const uint64_t want_ne0 = nvfp4x16 ? (uint64_t) PLE_ROW_BYTES_NVFP4 : (uint64_t) PLE_HEAD_DIM;
    if (t->shape.size() != 2 || t->shape[0] != want_ne0) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    // The table's type is looked up in the format list (ple_formats()): IQ4_NL (ISTA-DASLab's shard 2, the original's
    // own GGUF), Q5_0 (#296: OrcaRouter's GGUF), or the FP8 table as shipped: I8 bytes marked strata.ple.format =
    // f8_e4m3 with strata.ple.scale (tools/ple_fp8_pack.py)
    const PleFormatInfo* fmt = nvfp4x16 ? &ple_format_info(PleFormat::NVFP4) : ple_format_for_type(t->type_name());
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
        const uint64_t src_file_size = impl_->file->file_size();
        const uint64_t n_rows = impl_->n_rows;
        impl_->path = gguf_path;
        impl_->table_offset = table_offset;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        // Adaptive PLE hot RAM tier (.aple / --ple-mask): built/loaded BEFORE PleReader opens so no second handle
        // or mapping overlaps Direct unbuffered SSD I/O.
        if (!io.aple_path.empty() || !io.mask_paths.empty() || !io.warm_mask_paths.empty()) {
            const auto t_aple0 = std::chrono::steady_clock::now();
            std::vector<uint64_t> merged_bm, warm_bm_in;
            uint64_t mask_hash = 0;
            const bool have_masks = !io.mask_paths.empty() || !io.warm_mask_paths.empty();
            const bool high_prec_src = impl_->rb > PLE_ROW_BYTES;  // Q8_0 / BF16 / FP8 / Q5_0 / Q5_1
            const bool want_v3 = have_masks && high_prec_src && io.cold_q2;
            if (have_masks) {
                if (!io.mask_paths.empty()) {
                    if (!Impl::load_masks(io.mask_paths, n_rows, merged_bm, mask_hash, err)) {
                        close();
                        return false;
                    }
                } else {
                    merged_bm.assign((size_t) ((n_rows + 63ull) / 64ull), 0ull);
                }
                if (!io.warm_mask_paths.empty()) {
                    uint64_t wh = 0;
                    if (!Impl::load_masks(io.warm_mask_paths, n_rows, warm_bm_in, wh, err)) {
                        close();
                        return false;
                    }
                    if (high_prec_src) {
                        for (size_t i = 0; i < warm_bm_in.size(); ++i) warm_bm_in[i] &= ~merged_bm[i];
                        mask_hash = fnv1a_64(&wh, sizeof(wh)) ^ (mask_hash * 1099511628211ull);
                        if (mask_hash == 0) mask_hash = 1ull;
                    } else {
                        for (size_t i = 0; i < merged_bm.size(); ++i) merged_bm[i] |= warm_bm_in[i];
                        warm_bm_in.clear();
                        mask_hash = fnv1a_64(merged_bm.data(), merged_bm.size() * sizeof(uint64_t));
                    }
                }
            }
            bool loaded_aple = false;
            if (!io.aple_path.empty()) {
                std::error_code ec;
                const bool aple_exists = std::filesystem::is_regular_file(io.aple_path, ec);
                if (aple_exists) {
                    std::string why;
                    if (impl_->try_load_aple(io.aple_path, n_rows, impl_->rb, src_file_size, mask_hash, io.cold_q2, want_v3, why)) {
                        loaded_aple = true;
                        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_aple0).count();
                        const double gib = (double) (impl_->hot_data.size() + impl_->warm_data.size() + impl_->cold_data.size() +
                                                     (impl_->hot_bm.size() + impl_->warm_bm.size()) * sizeof(uint64_t) +
                                                     (impl_->hot_rank.size() + impl_->warm_rank.size()) * sizeof(uint32_t)) / 1073741824.0;
                        const char* tag = impl_->warm_active ? " [v3 Q5+Q4+Q2]" : (impl_->cold_active ? " [v2 +Q2_NL cold]" : "");
                        std::fprintf(stderr, "strata ple: Adaptive PLE%s loaded from %s (%llu hot%s = %.2f GiB, %.1f%% hot) in %.2f s\n",
                                     tag, io.aple_path.c_str(), (unsigned long long) impl_->hot_n_rows,
                                     impl_->warm_active ? " + warm Q4 + cold Q2" : (impl_->cold_active ? " + Q2_NL cold" : " rows"),
                                     gib, 100.0 * (double) (impl_->hot_n_rows + impl_->warm_n_rows) / (double) n_rows, dt);
                    } else if (have_masks) {
                        std::fprintf(stderr, "strata ple: rebuilding %s (%s)\n", io.aple_path.c_str(), why.c_str());
                    } else {
                        std::fprintf(stderr, "strata ple: warning: skipping %s (%s); using direct SSD reads\n",
                                     io.aple_path.c_str(), why.c_str());
                    }
                } else if (!have_masks) {
                    err = "Adaptive PLE file not found: " + io.aple_path + " (pass --ple-hot / --ple-mask to build it)";
                    close();
                    return false;
                }
            }
            if (!loaded_aple && have_masks) {
                impl_->hot_bm = std::move(merged_bm);
                impl_->build_hot_rank();
                if (!warm_bm_in.empty()) {
                    impl_->warm_bm = std::move(warm_bm_in);
                    impl_->warm_n_rows = Impl::build_bm_rank(impl_->warm_bm, impl_->warm_rank);
                }
                if (!impl_->build_hot_from_gguf(gguf_path, table_offset, n_rows, impl_->rb, io.cold_q2, want_v3, err)) {
                    close();
                    return false;
                }
                std::string saved_note;
                if (impl_->hot_active && !io.aple_path.empty()) {
                    std::string save_err;
                    if (impl_->save_aple(io.aple_path, src_file_size, mask_hash, save_err)) {
                        saved_note = " (saved " + io.aple_path + ")";
                    } else {
                        std::fprintf(stderr, "strata ple: warning: could not save %s (%s)\n",
                                     io.aple_path.c_str(), save_err.c_str());
                    }
                }
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_aple0).count();
                const double gib = (double) (impl_->hot_data.size() + impl_->warm_data.size() + impl_->cold_data.size() +
                                             (impl_->hot_bm.size() + impl_->warm_bm.size()) * sizeof(uint64_t) +
                                             (impl_->hot_rank.size() + impl_->warm_rank.size()) * sizeof(uint32_t)) / 1073741824.0;
                const char* tag = impl_->warm_active ? " [v3 Q5+Q4+Q2]" : (impl_->cold_active ? " [v2 +Q2_NL cold]" : "");
                std::fprintf(stderr, "strata ple: Adaptive PLE%s built (%llu hot%s = %.2f GiB, %.1f%% hot) in %.2f s%s\n",
                             tag, (unsigned long long) impl_->hot_n_rows,
                             impl_->warm_active ? " + warm Q4 + cold Q2" : (impl_->cold_active ? " + Q2_NL cold" : " rows"),
                             gib, 100.0 * (double) (impl_->hot_n_rows + impl_->warm_n_rows) / (double) n_rows, dt, saved_note.c_str());
            }
        }
        if (impl_->hot_active && !io.bundle_paths.empty()) {
            impl_->load_bundles_from_hot(io.bundle_paths);
        }
        impl_->hot_miss_zero = io.miss_zero && impl_->hot_active && !impl_->cold_active;
        if (impl_->cold_active) {
            std::fprintf(stderr, "strata ple: Mixed-precision RAM-only PLE active (Hot %s + Cold Q2_NL in RAM, 0 SSD reads)\n",
                         impl_->fmt->name);
        } else if (impl_->hot_miss_zero) {
            std::fprintf(stderr, "strata ple: RAM-only Adaptive PLE (--ple-miss-zero): SSD fallback disabled (misses -> 0.0)\n");
        } else {
            if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                    impl_->rb)) {
                close();
                return false;
            }
            impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        }
        impl_->n_rows = n_rows;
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
        impl_->faulted = true;
    }
    impl_->mode = io.mode;
    return true;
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
    if (impl_->mode == PleIo::Direct) {
        if (impl_->hot_miss_zero || impl_->cold_active || !impl_->reader.is_open()) return;
        for (size_t i = 0; i < impl_->n_prefetch; ++i)
            if (std::memcmp(impl_->prefetch_keys[i], rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
        if (impl_->hot_active) {
            uint32_t misses[PLE_N_HEADS];
            size_t mc = 0;
            for (int h = 0; h < PLE_N_HEADS; ++h)
                if (rows16[h] < impl_->n_rows && impl_->hot_lookup(rows16[h]) == nullptr)
                    misses[mc++] = rows16[h];
            if (mc == 0) return;   // all 16 rows are already in the Adaptive PLE RAM tier
            if (impl_->n_prefetch >= Impl::kMaxPrefetch) wait_prefetches();
            const size_t slot = impl_->n_prefetch++;
            std::memcpy(impl_->prefetch_keys[slot], rows16, sizeof(uint32_t) * PLE_N_HEADS);
            std::memcpy(impl_->prefetch_miss_rows[slot], misses, sizeof(uint32_t) * mc);
            impl_->prefetch_tickets[slot] = impl_->reader.issue(impl_->prefetch_miss_rows[slot], mc, impl_->prefetch_raw[slot]);
            return;
        }
        if (impl_->n_prefetch >= Impl::kMaxPrefetch) wait_prefetches();
        const size_t slot = impl_->n_prefetch++;
        std::memcpy(impl_->prefetch_keys[slot], rows16, sizeof(uint32_t) * PLE_N_HEADS);
        impl_->prefetch_tickets[slot] = impl_->reader.issue(impl_->prefetch_keys[slot], PLE_N_HEADS, impl_->prefetch_raw[slot]);
        return;
    }
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
}

void PleTable::close() {
    wait_prefetches();
    impl_->reader.close();
    impl_->clear_hot();
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->faulted = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->rb = PLE_ROW_BYTES;
    impl_->fmt = &ple_format_info(PleFormat::IQ4_NL);
    impl_->scale = 1.0f;
    impl_->bytes_read = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open() || (impl_->hot_active && (impl_->hot_miss_zero || impl_->cold_active)); }
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::has_hot_tier() const { return impl_->hot_active; }
bool PleTable::miss_zero() const { return impl_->hot_miss_zero; }
bool PleTable::ram_only_aple() const { return impl_->hot_active && (impl_->hot_miss_zero || impl_->cold_active); }
uint64_t PleTable::hot_bytes() const {
    if (!impl_->hot_active) return 0;
    return (uint64_t) impl_->hot_data.size() +
           (uint64_t) impl_->warm_data.size() +
           (uint64_t) impl_->cold_data.size() +
           impl_->bundle2.bytes() + impl_->bundle3.bytes() +
           (uint64_t) (impl_->hot_bm.size() + impl_->warm_bm.size()) * sizeof(uint64_t) +
           (uint64_t) (impl_->hot_rank.size() + impl_->warm_rank.size()) * sizeof(uint32_t);
}
bool PleTable::unlock() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->locked || impl_->data == nullptr) return false;
    strata::platform::unlock_resident((void*) impl_->data, impl_->n_rows * (uint64_t) impl_->rb);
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
    if (impl_->mode == PleIo::Direct && (impl_->reader.is_open() || impl_->hot_miss_zero || impl_->cold_active)) {
        if (impl_->hot_active) {
            if (impl_->cold_active) {
                bool was_hot = false;
                if (impl_->decode_hot_or_cold(row, out160, was_hot)) {
                    if (was_hot) ++impl_->hot_hits; else ++impl_->hot_misses;
                } else {
                    std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                }
                impl_->bytes_read += impl_->rb;
                return;
            }
            if (const uint8_t* hp = impl_->hot_lookup(row); hp != nullptr) {
                impl_->decode(hp, out160);
                ++impl_->hot_hits;
                impl_->bytes_read += impl_->rb;
                return;
            }
            ++impl_->hot_misses;
            if (impl_->hot_miss_zero) {
                std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                impl_->bytes_read += impl_->rb;
                return;
            }
        }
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
        if (impl_->hot_active && impl_->cold_active) {
            if (const uint8_t* bp2 = impl_->bundle2.find(rows16[0], rows16[1]); bp2 != nullptr) {
                for (int h = 0; h < 8; ++h)
                    impl_->decode_hot(bp2 + (size_t) h * impl_->hot_rb, impl_->issue_decoded + (size_t) h * PLE_HEAD_DIM);
                impl_->hot_hits += 8;
                impl_->bundle_hits += 8;
            } else {
                for (int h = 0; h < 8; ++h) {
                    bool was_hot = false;
                    float* dst = impl_->issue_decoded + (size_t) h * PLE_HEAD_DIM;
                    if (impl_->decode_hot_or_cold(rows16[h], dst, was_hot)) {
                        if (was_hot) ++impl_->hot_hits; else ++impl_->hot_misses;
                    } else {
                        std::memset(dst, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                    }
                }
            }
            if (const uint8_t* bp3 = impl_->bundle3.find(rows16[8], rows16[9]); bp3 != nullptr) {
                for (int g = 0; g < 8; ++g)
                    impl_->decode_hot(bp3 + (size_t) g * impl_->hot_rb, impl_->issue_decoded + (size_t) (8 + g) * PLE_HEAD_DIM);
                impl_->hot_hits += 8;
                impl_->bundle_hits += 8;
            } else {
                for (int h = 8; h < PLE_N_HEADS; ++h) {
                    bool was_hot = false;
                    float* dst = impl_->issue_decoded + (size_t) h * PLE_HEAD_DIM;
                    if (impl_->decode_hot_or_cold(rows16[h], dst, was_hot)) {
                        if (was_hot) ++impl_->hot_hits; else ++impl_->hot_misses;
                    } else {
                        std::memset(dst, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                    }
                }
            }
            impl_->issue_miss_count = 0;
            impl_->issue_zero_mask = 0;
            impl_->pending = true;
            return true;
        }
        if (impl_->hot_active) {
            int mc = 0;
            uint32_t zmask = 0;
            for (int h = 0; h < PLE_N_HEADS; ++h) {
                const uint8_t* hp = impl_->hot_lookup(rows16[h]);
                if (hp != nullptr) {
                    std::memcpy(impl_->raw + (size_t) h * impl_->rb, hp, impl_->rb);
                    ++impl_->hot_hits;
                } else {
                    ++impl_->hot_misses;
                    if (impl_->hot_miss_zero) {
                        zmask |= (1u << h);
                    } else {
                        impl_->issue_miss_rows[mc] = rows16[h];
                        impl_->issue_miss_pos[mc] = (uint8_t) h;
                        ++mc;
                    }
                }
            }
            impl_->issue_miss_count = mc;
            impl_->issue_zero_mask = zmask;
            if (mc > 0)
                impl_->ticket = impl_->reader.issue(impl_->issue_miss_rows, (size_t) mc, impl_->issue_miss_raw);
            impl_->pending = true;
            return true;
        }
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (impl_->hot_active && impl_->cold_active) {
            std::memcpy(out2560, impl_->issue_decoded, (size_t) PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float));
            impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
            return true;
        }
        if (impl_->hot_active) {
            if (impl_->issue_miss_count > 0) {
                if (!impl_->reader.collect(impl_->ticket, err)) return false;
                for (int k = 0; k < impl_->issue_miss_count; ++k) {
                    std::memcpy(impl_->raw + (size_t) impl_->issue_miss_pos[k] * impl_->rb,
                                impl_->issue_miss_raw + (size_t) k * impl_->rb, impl_->rb);
                }
            }
            for (int h = 0; h < PLE_N_HEADS; ++h) {
                if ((impl_->issue_zero_mask & (1u << h)) != 0)
                    std::memset(out2560 + (size_t) h * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                else
                    impl_->decode(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
            }
        } else {
            if (!impl_->reader.collect(impl_->ticket, err)) return false;
            for (int h = 0; h < PLE_N_HEADS; ++h)
                impl_->decode(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
        }
        if (Impl::check_on())
            for (int h = 0; h < PLE_N_HEADS; ++h)
                if ((impl_->issue_zero_mask & (1u << h)) == 0)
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
    if (impl_->mode == PleIo::Direct) {
        if (impl_->hot_active && impl_->cold_active) {
            std::atomic<uint64_t> a_hits{0}, a_misses{0}, a_bhits{0};
            const unsigned max_thr = std::thread::hardware_concurrency();
            const unsigned use_thr = (n >= 2048 && max_thr > 1) ? std::min<unsigned>(8u, max_thr) : 1u;
            const bool has_b2 = impl_->bundle2.active(), has_b3 = impl_->bundle3.active();
            auto work = [&](unsigned tid) {
                const size_t t_lo = (n_tokens * tid) / use_thr;
                const size_t t_hi = (n_tokens * (tid + 1u)) / use_thr;
                uint64_t lh = 0, lm = 0, lb = 0;
                for (size_t t = t_lo; t < t_hi; ++t) {
                    const uint32_t* r16 = rows + t * PLE_N_HEADS;
                    float* o16 = out + t * (size_t) PLE_N_HEADS * PLE_HEAD_DIM;
                    if (has_b2) {
                        if (const uint8_t* bp2 = impl_->bundle2.find(r16[0], r16[1]); bp2 != nullptr) {
                            for (int h = 0; h < 8; ++h) impl_->decode_hot(bp2 + (size_t) h * impl_->hot_rb, o16 + (size_t) h * PLE_HEAD_DIM);
                            lh += 8; lb += 8;
                            goto do_trigram;
                        }
                    }
                    for (int h = 0; h < 8; ++h) {
                        bool was_hot = false;
                        if (impl_->decode_hot_or_cold(r16[h], o16 + (size_t) h * PLE_HEAD_DIM, was_hot)) {
                            if (was_hot) ++lh; else ++lm;
                        } else {
                            std::memset(o16 + (size_t) h * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                        }
                    }
                do_trigram:
                    if (has_b3) {
                        if (const uint8_t* bp3 = impl_->bundle3.find(r16[8], r16[9]); bp3 != nullptr) {
                            for (int g = 0; g < 8; ++g) impl_->decode_hot(bp3 + (size_t) g * impl_->hot_rb, o16 + (size_t) (8 + g) * PLE_HEAD_DIM);
                            lh += 8; lb += 8;
                            continue;
                        }
                    }
                    for (int h = 8; h < PLE_N_HEADS; ++h) {
                        bool was_hot = false;
                        if (impl_->decode_hot_or_cold(r16[h], o16 + (size_t) h * PLE_HEAD_DIM, was_hot)) {
                            if (was_hot) ++lh; else ++lm;
                        } else {
                            std::memset(o16 + (size_t) h * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                        }
                    }
                }
                a_hits.fetch_add(lh, std::memory_order_relaxed);
                a_misses.fetch_add(lm, std::memory_order_relaxed);
                a_bhits.fetch_add(lb, std::memory_order_relaxed);
            };
            if (use_thr > 1u) {
                std::vector<std::thread> workers;
                workers.reserve(use_thr - 1u);
                for (unsigned tid = 1u; tid < use_thr; ++tid) workers.emplace_back(work, tid);
                work(0u);
                for (auto& th : workers) th.join();
            } else {
                work(0u);
            }
            impl_->hot_hits += a_hits.load(std::memory_order_relaxed);
            impl_->hot_misses += a_misses.load(std::memory_order_relaxed);
            impl_->bundle_hits += a_bhits.load(std::memory_order_relaxed);
            impl_->bytes_read += (uint64_t) n * impl_->rb;
            return true;
        }
        if (impl_->hot_active) {
            wait_prefetches();
            const bool mz = impl_->hot_miss_zero;
            std::vector<uint32_t> miss_rows;
            std::vector<size_t> miss_pos;
            std::atomic<uint64_t> z_misses{0};
            const unsigned max_thr = std::thread::hardware_concurrency();
            const unsigned use_thr = (n >= 2048 && max_thr > 1) ? std::min<unsigned>(8u, max_thr) : 1u;
            if (use_thr > 1u) {
                std::vector<std::vector<uint32_t>> t_rows(use_thr);
                std::vector<std::vector<size_t>> t_pos(use_thr);
                std::vector<std::thread> workers;
                workers.reserve(use_thr - 1u);
                auto work = [&](unsigned tid) {
                    const size_t lo = (n * tid) / use_thr;
                    const size_t hi = (n * (tid + 1u)) / use_thr;
                    auto& lr = t_rows[tid];
                    auto& lp = t_pos[tid];
                    uint64_t lm = 0;
                    if (!mz) { lr.reserve((hi - lo) / 4); lp.reserve((hi - lo) / 4); }
                    for (size_t i = lo; i < hi; ++i) {
                        const uint32_t r = rows[i];
                        if (r >= impl_->n_rows) {
                            std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                            continue;
                        }
                        if (const uint8_t* hp = impl_->hot_lookup(r); hp != nullptr) {
                            impl_->decode(hp, out + i * PLE_HEAD_DIM);
                        } else if (mz) {
                            std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                            ++lm;
                        } else {
                            lr.push_back(r);
                            lp.push_back(i);
                        }
                    }
                    if (lm) z_misses.fetch_add(lm, std::memory_order_relaxed);
                };
                for (unsigned tid = 1u; tid < use_thr; ++tid) workers.emplace_back(work, tid);
                work(0u);
                for (auto& th : workers) th.join();
                if (!mz) {
                    size_t total_m = 0;
                    for (unsigned tid = 0u; tid < use_thr; ++tid) total_m += t_rows[tid].size();
                    miss_rows.reserve(total_m);
                    miss_pos.reserve(total_m);
                    for (unsigned tid = 0u; tid < use_thr; ++tid) {
                        miss_rows.insert(miss_rows.end(), t_rows[tid].begin(), t_rows[tid].end());
                        miss_pos.insert(miss_pos.end(), t_pos[tid].begin(), t_pos[tid].end());
                    }
                }
            } else {
                uint64_t lm = 0;
                if (!mz) { miss_rows.reserve(n / 4); miss_pos.reserve(n / 4); }
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t r = rows[i];
                    if (r >= impl_->n_rows) {
                        std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                        continue;
                    }
                    if (const uint8_t* hp = impl_->hot_lookup(r); hp != nullptr) {
                        impl_->decode(hp, out + i * PLE_HEAD_DIM);
                    } else if (mz) {
                        std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                        ++lm;
                    } else {
                        miss_rows.push_back(r);
                        miss_pos.push_back(i);
                    }
                }
                z_misses.store(lm, std::memory_order_relaxed);
            }
            const uint64_t nm = mz ? z_misses.load(std::memory_order_relaxed) : (uint64_t) miss_rows.size();
            impl_->hot_hits += (uint64_t) n - nm;
            impl_->hot_misses += nm;
            if (!mz && !miss_rows.empty()) {
                std::vector<uint8_t> raw(miss_rows.size() * impl_->rb);
                const auto ticket = impl_->reader.issue(miss_rows.data(), miss_rows.size(), raw.data());
                if (!impl_->reader.collect(ticket, err)) return false;
                for (size_t k = 0; k < miss_rows.size(); ++k) {
                    const size_t pos = miss_pos[k];
                    impl_->decode(raw.data() + k * impl_->rb, out + pos * PLE_HEAD_DIM);
                    if (Impl::check_on())
                        impl_->check_row("gather_batch (aple miss)", miss_rows[k], raw.data() + k * impl_->rb,
                                         out + pos * PLE_HEAD_DIM);
                }
            }
            impl_->bytes_read += (uint64_t) n * impl_->rb;
            return true;
        }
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
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) {
            impl_->decode(raw.data() + i * impl_->rb, out + i * PLE_HEAD_DIM);
            if (Impl::check_on()) impl_->check_row("gather_batch", rows[i], raw.data() + i * impl_->rb, out + i * PLE_HEAD_DIM);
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
        if (impl_->data == nullptr || !g_ple_prefetch) return;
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
    const unsigned max_thr = std::thread::hardware_concurrency();
    const unsigned n_thr = (impl_->data != nullptr && n >= 2048 && max_thr > 1) ? std::min(8u, max_thr) : 1u;
    if (n_thr > 1u) {
        const bool in_ram = impl_->locked || impl_->faulted;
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
                uint64_t ok = 0;
                for (size_t i = lo; i < hi; ++i) ok += decode_fn(rows[i], out + i * PLE_HEAD_DIM) ? 1u : 0u;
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
    if (impl_->fmt->id != PleFormat::IQ4_NL || impl_->rb != PLE_ROW_BYTES) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->data == nullptr) {
        if (!impl_->hot_active || !impl_->hot_miss_zero) return false;
        uint8_t zero_row[PLE_ROW_BYTES];
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            uint8_t* blk = zero_row + (size_t) b * 18;
            std::memset(blk, 0, 2);
            std::memset(blk + 2, 0x88, 16);
        }
        uint64_t hits = 0, misses = 0;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* o = out + i * PLE_ROW_BYTES;
            if (const uint8_t* hp = impl_->hot_lookup(rows[i]); hp != nullptr) {
                std::memcpy(o, hp, PLE_ROW_BYTES);
                ++hits;
            } else {
                std::memcpy(o, zero_row, PLE_ROW_BYTES);
                ++misses;
            }
        }
        impl_->hot_hits += hits;
        impl_->hot_misses += misses;
        impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES;
        return true;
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

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || (!impl_->reader.is_open() && !impl_->hot_miss_zero && !impl_->cold_active)) return {};
    char buf[512];
    int n = 0;
    if (impl_->hot_active) {
        const uint64_t tot = impl_->hot_hits + impl_->hot_misses;
        const double gib = (double) hot_bytes() / 1073741824.0;
        const char* tag = impl_->cold_active ? " [+Q2_NL cold]" : (impl_->hot_miss_zero ? " [miss=0]" : "");
        n = std::snprintf(buf, sizeof buf,
                          "aple hot%s: %.2f GiB (%.1f%% hot), %.1f%% RAM hits (%llu/%llu, %.1f%% bundle bursts)",
                          tag, gib, impl_->n_rows ? 100.0 * (double) impl_->hot_n_rows / (double) impl_->n_rows : 0.0,
                          tot ? 100.0 * (double) impl_->hot_hits / (double) tot : 0.0,
                          (unsigned long long) impl_->hot_hits, (unsigned long long) tot,
                          tot ? 100.0 * (double) impl_->bundle_hits / (double) tot : 0.0);
        if (n < 0 || n >= (int) sizeof buf) n = 0;
        if (impl_->hot_miss_zero || impl_->cold_active) return buf;
        if (n + 2 < (int) sizeof buf) { buf[n++] = ';'; buf[n++] = ' '; buf[n] = '\0'; }
    }
    const strata::ngram::ReaderStats s = impl_->reader.snapshot();
    int m = std::snprintf(buf + n, sizeof buf - (size_t) n,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (m > 0) n += m;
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
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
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
    }
#endif
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * PLE_HEAD_DIM);
}

}  // namespace strata::kernels
